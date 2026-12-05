"""Supabase Auth with opaque, HttpOnly browser sessions and fresh role lookups.

No client-supplied role, user_metadata, or locally decoded JWT grants access.
"""
import json
import os
import secrets
import threading
import time
import urllib.error
import urllib.request
from http.cookies import SimpleCookie

from .demo_network import local_demo_auth


class AccessError(Exception):
    def __init__(self, message, status=403):
        super().__init__(message)
        self.status = status


class SupabaseAuth:
    cookie_name = 'aeris_session'

    def __init__(self):
        self.url = os.environ.get('SUPABASE_URL', '').rstrip('/')
        self.key = os.environ.get('SUPABASE_PUBLISHABLE_KEY', '')
        self.sessions = {}
        self.attempts = {}
        self.lock = threading.RLock()

    @property
    def configured(self):
        database_url = os.environ.get('AERIS_DATABASE_URL', '')
        return bool(self.key and database_url and (
            self.url.startswith('https://') or local_demo_auth(self.url, database_url)
        ))

    def request(self, path, body=None, token=None):
        headers = {'apikey': self.key, 'Content-Type': 'application/json'}
        if token:
            headers['Authorization'] = 'Bearer ' + token
        request = urllib.request.Request(self.url + path, headers=headers,
            data=json.dumps(body).encode() if body is not None else None)
        try:
            with urllib.request.urlopen(request, timeout=12) as response:
                raw = response.read()
                return json.loads(raw) if raw else {}
        except urllib.error.HTTPError as error:
            if error.code in (400, 401, 403):
                raise AccessError('Sign-in failed or session expired.', 401) from None
            if error.code == 429:
                raise AccessError('Too many sign-in attempts. Try again later.', 429) from None
            raise AccessError('Authentication service is unavailable.', 503) from None
        except (OSError, ValueError):
            raise AccessError('Authentication service is unavailable.', 503) from None

    def identity(self, token):
        user = self.request('/auth/v1/user', token=token)
        # RLS returns only this authenticated user's managed membership.
        rows = self.request('/rest/v1/aeris_memberships?select=user_id,role,area_id&limit=1', token=token)
        if not rows or rows[0]['user_id'] != user['id']:
            raise AccessError('Your account has not been assigned AERIS access.')
        member = rows[0]
        if member['role'] not in ('occupant', 'technician', 'admin'):
            raise AccessError('Your account has no valid AERIS role.')
        return dict(user_id=user['id'], email=user.get('email', ''),
                    role=member['role'], area_id=member['area_id'])

    def login(self, body, address):
        if not self.configured:
            raise AccessError('Supabase setup is not complete. Contact the administrator.', 503)
        if not isinstance(body.get('email'), str) or not isinstance(body.get('password'), str):
            raise AccessError('Email and password are required.', 400)
        now = time.time()
        with self.lock:
            self.attempts = {k: [t for t in v if now-t < 300] for k,v in self.attempts.items()
                             if v and now-v[-1] < 300}
            attempts = self.attempts.setdefault(address, [])
            if len(attempts) >= 10:
                raise AccessError('Too many sign-in attempts. Try again in five minutes.', 429)
            attempts.append(now)
        tokens = self.request('/auth/v1/token?grant_type=password',
                              {'email': body['email'], 'password': body['password']})
        user = self.identity(tokens['access_token'])
        sid = secrets.token_urlsafe(32)
        with self.lock:
            self.sessions = {k:v for k,v in self.sessions.items() if now < v['deadline']}
            self.sessions[sid] = dict(tokens=tokens, expires=now+tokens['expires_in'], deadline=now+28800)
        return sid, user

    def session_id(self, header):
        cookie = SimpleCookie()
        try:
            cookie.load(header or '')
            return cookie[self.cookie_name].value if self.cookie_name in cookie else ''
        except Exception:
            return ''

    def authenticate(self, header):
        sid = self.session_id(header)
        with self.lock:
            session = self.sessions.get(sid)
            if not session or time.time() >= session['deadline']:
                self.sessions.pop(sid, None)
                raise AccessError('Please sign in.', 401)
            if time.time() >= session['expires']-60:
                tokens = self.request('/auth/v1/token?grant_type=refresh_token',
                                     {'refresh_token': session['tokens']['refresh_token']})
                session.update(tokens=tokens, expires=time.time()+tokens['expires_in'])
            # Validate with Supabase and look up roles on EVERY request. Revoking a
            # membership takes effect immediately, without waiting for JWT expiry.
            return self.identity(session['tokens']['access_token'])

    def logout(self, header):
        with self.lock:
            session = self.sessions.pop(self.session_id(header), None)
        if session:
            try:
                self.request('/auth/v1/logout?scope=local', {}, session['tokens']['access_token'])
            except AccessError:
                pass  # The local browser session has already been invalidated.


def require_role(user, *roles):
    if user['role'] not in roles:
        raise AccessError('This action is not available for your account.')

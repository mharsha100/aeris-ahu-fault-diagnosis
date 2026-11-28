"""Temporary loopback browser QA fixture, never the deployment entrypoint.

Uses real trained models and a disposable ledger. Auth identities are simulated;
this does NOT verify Supabase account login. Exits after 15 minutes automatically.
"""
import importlib.util,os,secrets,sys,tempfile,threading
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from aeris.service import Service,start
from aeris.auth import SupabaseAuth,AccessError
spec=importlib.util.spec_from_file_location('restore',ROOT/'scripts/20_restore_demo_registry.py')
restore=importlib.util.module_from_spec(spec);spec.loader.exec_module(restore)

class FixtureAuth(SupabaseAuth):
    configured=True
    def login(self,body,address):
        role=body.get('email','').split('@')[0]
        if role not in ('occupant','technician','admin') or body.get('password')!='browser-qa-only':
            raise AccessError('Use the browser QA identity.',401)
        sid=secrets.token_urlsafe(32)
        user=dict(role=role,user_id={'occupant':'1','technician':'2','admin':'3'}[role],email=role+'@aeris.test',area_id='ahu-01')
        self.sessions[sid]=user
        return sid,user
    def authenticate(self,cookie):
        if self.session_id(cookie) not in self.sessions:raise AccessError('Please sign in.',401)
        return self.sessions[self.session_id(cookie)]
    def logout(self,cookie):self.sessions.pop(self.session_id(cookie),None)

with tempfile.TemporaryDirectory(prefix='aeris-browser-qa-') as temp:
    os.environ['AERIS_DB']=str(Path(temp)/'ledger.sqlite3');os.environ.pop('AERIS_DATABASE_URL',None)
    service=Service(ROOT);restore.restore(service.ledger)
    server,_=start(ROOT,port=8529,service=service,auth=FixtureAuth())
    print('BROWSER QA ONLY http://127.0.0.1:8529 — simulated identities, real model inference',flush=True)
    try:threading.Event().wait(900)
    finally:server.shutdown();server.server_close()

"""Addresses for the opt-in, isolated local Supabase demonstration."""

import os
from urllib.parse import urlsplit

PROJECT = 'aeris-final-demo'
AUTH_URL = f'http://supabase_kong_{PROJECT}:8000'
DB_HOST = f'supabase_db_{PROJECT}'
DB_USER = 'aeris_demo_runtime'


def local_demo_database(url):
    if os.environ.get('AERIS_LOCAL_DEMO') != 'true':
        return False
    try:
        address = urlsplit(url)
        return (address.scheme == 'postgresql' and address.hostname == DB_HOST
                and address.port == 5432 and address.username == DB_USER
                and address.path == '/postgres' and not address.query and not address.fragment)
    except ValueError:
        return False


def local_demo_auth(url, database_url):
    return url == AUTH_URL and local_demo_database(database_url)

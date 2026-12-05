"""Small SQL compatibility layer for the existing ledger and learning worker.

Production uses Supabase Postgres. SQLite remains for isolated offline tests and
historical ledgers; the web sign-in cannot enable itself without Supabase config.
"""
import re

from .demo_network import local_demo_database


class Row(dict):
    def __getitem__(self, key):
        return tuple(self.values())[key] if isinstance(key, int) else super().__getitem__(key)


def row_factory(cursor):
    names = [col.name for col in cursor.description] if cursor.description else []
    return lambda values: Row(zip(names, values))


class PostgresConnection:
    def __init__(self, connection):
        self.connection = connection

    def execute(self, query, params=()):
        if query.strip().upper() == 'BEGIN IMMEDIATE':
            # Serialize worker claim/promotion, including across app processes.
            return self.connection.execute('SELECT pg_advisory_xact_lock(6216001)')
        query = query.replace('?', '%s')
        if 'INSERT OR IGNORE' in query:
            query = query.replace('INSERT OR IGNORE', 'INSERT') + ' ON CONFLICT DO NOTHING'
        return self.connection.execute(query, params)

    def executescript(self, sql):
        # Schema is installed once through the versioned migration, never at
        # runtime with application credentials. Check expected tables instead.
        for table in re.findall(r'CREATE TABLE IF NOT EXISTS\s+(\w+)', sql, re.I):
            self.connection.execute('SELECT 1 FROM ' + table + ' LIMIT 0')


def make_pool(url):
    from psycopg_pool import ConnectionPool
    sslmode = 'disable' if local_demo_database(url) else 'require'
    return ConnectionPool(url, min_size=1, max_size=4, timeout=15,
        kwargs={'sslmode': sslmode, 'connect_timeout': 10, 'prepare_threshold': None,
                'row_factory': row_factory}, open=True)

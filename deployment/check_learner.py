"""Check the heartbeat in the database actually used by the worker."""
import os
import sqlite3
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
url = os.getenv("AERIS_DATABASE_URL")
if url:
    import psycopg
    from aeris.demo_network import local_demo_database
    db = psycopg.connect(url, sslmode="disable" if local_demo_database(url) else "require", connect_timeout=4)
    table = "aeris_private.learning_control"
else:
    db = sqlite3.connect(os.getenv("AERIS_DB", "/state/ledger.sqlite3"))
    table = "learning_control"
with db:
    row = db.execute("SELECT value FROM " + table + " WHERE key='heartbeat'").fetchone()
raise SystemExit(0 if row and time.time() - float(row[0]) < 90 else 1)

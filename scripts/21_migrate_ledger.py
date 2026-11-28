"""Explicit, transactional SQLite -> Supabase copy. Source is never modified.

Usage: python scripts/21_migrate_ledger.py --source /path/to/ledger.sqlite3
Requires the schema migration and AERIS_DATABASE_URL in .env. Conflicting rows
abort the entire import rather than silently overwriting history.
"""
import argparse,json,os,sqlite3,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from dotenv import load_dotenv
load_dotenv(ROOT/'.env')
from aeris.database import make_pool
TABLES=['predictions','feedback','feedback_history','learning_samples','learning_jobs','learning_registry','learning_control','app_cases','case_comparisons']

def migrate(source,url):
    db=sqlite3.connect(Path(source).resolve().as_uri()+'?mode=ro',uri=True)
    db.row_factory=sqlite3.Row
    available={r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    pool=make_pool(url);counts={}
    try:
        with pool.connection() as c:
            with c.transaction():
                c.execute('SET LOCAL search_path TO aeris_private,public')
                for table in TABLES:
                    if table not in available:continue
                    rows=db.execute('SELECT * FROM '+table).fetchall();counts[table]=len(rows)
                    for row in rows:
                        columns=list(row.keys())
                        # Historical integer identity IDs are preserved.
                        from psycopg import sql
                        query=sql.SQL('INSERT INTO {} ({}) VALUES ({})').format(sql.Identifier(table),
                            sql.SQL(',').join(map(sql.Identifier,columns)),sql.SQL(',').join(sql.Placeholder()*len(columns)))
                        c.execute(query,tuple(row))
                if counts.get('feedback_history'):
                    c.execute("SELECT setval(pg_get_serial_sequence('aeris_private.feedback_history','id'),(SELECT max(id) FROM feedback_history))")
    finally:db.close();pool.close()
    return counts

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--source',required=True);args=parser.parse_args()
    if not os.environ.get('AERIS_DATABASE_URL'):raise SystemExit('AERIS_DATABASE_URL is required; no data were changed.')
    print(json.dumps(migrate(args.source,os.environ['AERIS_DATABASE_URL']),indent=2))

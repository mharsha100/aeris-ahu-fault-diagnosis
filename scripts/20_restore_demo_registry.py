"""Restore published, promoted demonstration stages; genuine registry is untouched.

Use after mounting the preserved final package's data directory. Every selected
bundle is integrity checked before a registry record is inserted. Idempotent;
never overwrites an existing registry or learning job.
"""
import json,os,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from dotenv import load_dotenv
load_dotenv(ROOT/'.env')
from aeris.operations import Ledger
from aeris.learning import Learning
from aeris.modeling import load_hybrid

def restore(ledger):
    learning=Learning(ROOT,ledger)
    saved=json.loads((ROOT/'experiments/adaptive_lifecycle_20261117/final_learning_state.json').read_text())
    jobs=[j for j in saved['jobs'] if j['cohort']=='test' and j['status']=='promoted']
    for job in jobs:
        load_hybrid(learning.data/'aeris_models'/job['bundle'])
    with ledger.db() as c:
        for j in jobs:
            c.execute('INSERT INTO learning_jobs VALUES(?,?,?,?,?,?,?,?,?,?) ON CONFLICT(id) DO NOTHING',
              (j['id'],j['cohort'],j['stage'],j['parent'],j['status'],j['created'],j['finished'],j['bundle'],json.dumps(j['report']),j.get('error')))
        a=saved['active']['test']
        c.execute('INSERT INTO learning_registry VALUES(?,?,?,?,?) ON CONFLICT(cohort) DO NOTHING',
                  ('test',a['stage'],a['bundle'],a['job_id'],a['updated']))
    return learning.status()['active']

if __name__=='__main__':
    ledger=Ledger(os.environ.get('AERIS_DB',str(ROOT/'data/operator_feedback/ledger.sqlite3')))
    print(json.dumps(restore(ledger),indent=2))
    if ledger.pool:ledger.pool.close()

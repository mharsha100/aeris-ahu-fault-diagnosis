"""Integration checks use the preserved trained bundles, never mock scores."""
import importlib.util,json,os,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from aeris.service import Service
from aeris.workspace import Workspace
ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('restore',ROOT/'scripts/20_restore_demo_registry.py')
restore=importlib.util.module_from_spec(spec);spec.loader.exec_module(restore)
ADMIN=dict(user_id='00000000-0000-0000-0000-000000000003',email='admin@example.invalid',role='admin',area_id='ahu-01')

class LiveComparisonTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp=tempfile.TemporaryDirectory();cls.env=patch.dict(os.environ,{'AERIS_DB':str(Path(cls.temp.name)/'ledger.sqlite3'),'AERIS_DATABASE_URL':''});cls.env.start()
        cls.service=Service(ROOT);restore.restore(cls.service.ledger);cls.ws=Workspace(cls.service)

    @classmethod
    def tearDownClass(cls):cls.env.stop();cls.temp.cleanup()

    def test_fresh_window_all_stages_idempotency_and_feedback(self):
        body=dict(request_id='live-1',raw=[[16,30,25,24,1,.6,.3,.4,0,1]]*15,
                  timestamps=list(range(0,900,60)),cohort='test',setting='CoolingSeason',input_kind='simulated_window')
        first=self.ws.infer(ADMIN,body)
        self.assertIn('class_id',first['record']['result'])
        self.assertEqual(first['record']['model_version'],'v2')
        self.assertEqual([r['stage'] for r in first['comparisons']],['v0','v1','v2'])
        self.assertTrue(all(r['available'] for r in first['comparisons']))
        again=self.ws.infer(ADMIN,body)
        self.assertEqual(first['record']['prediction_id'],again['record']['prediction_id'])
        self.assertEqual(first['comparisons'],again['comparisons'])
        body['raw']=[list(row) for row in body['raw']];body['raw'][-1][0]=18
        with self.assertRaisesRegex(ValueError,'different input'):self.ws.infer(ADMIN,body)
        body['request_id']='live-2';second=self.ws.infer(ADMIN,body)
        self.assertNotEqual(first['record']['prediction_id'],second['record']['prediction_id'])
        pid=first['record']['prediction_id']
        self.ws.feedback(ADMIN,dict(prediction_id=pid,feedback=dict(corrected_class='normal',provenance='Explicit simulated QA label')))
        summary=self.ws.cases(ADMIN,'test')
        self.assertTrue(all(r['labelled_cases']==1 for r in summary['aggregate']))
        self.assertTrue(all(r['accuracy'] is not None for r in summary['aggregate']))
        self.assertEqual(self.service.learning.active('genuine')['stage'],'v0')
        # Restart reloads the same audit and comparison records from persistence.
        restarted=Workspace(Service(ROOT));saved=restarted.cases(ADMIN,'test')['cases']
        self.assertEqual(len(saved),2)
        self.assertEqual(next(c for c in saved if c['record']['prediction_id']==pid)['comparisons'],first['comparisons'])

    def test_unpromoted_genuine_stages_are_unavailable_not_copied(self):
        rows=self.ws.compare([[16,30,25,24,1,.6,.3,.4,0,1]]*15,list(range(0,900,60)),
                             'CoolingSeason','genuine',False)
        self.assertTrue(rows[0]['available']);self.assertFalse(rows[1]['available']);self.assertFalse(rows[2]['available'])

if __name__=='__main__':unittest.main()

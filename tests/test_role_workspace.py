import json
import os
import tempfile
import threading
import unittest
import urllib.request
import urllib.error
from pathlib import Path
from unittest.mock import patch
from aeris.auth import AccessError, SupabaseAuth
from aeris.service import Service, start
from aeris.workspace import Workspace, general_view, measured_metrics

ROOT = Path(__file__).resolve().parents[1]
ADMIN = dict(user_id='00000000-0000-0000-0000-000000000003', email='admin@example.invalid',role='admin',area_id='ahu-01')
TECH = dict(ADMIN, user_id='00000000-0000-0000-0000-000000000002',role='technician')
OCCUPANT = dict(ADMIN,user_id='00000000-0000-0000-0000-000000000001',role='occupant')


class TestAuth:
    configured = True
    def authenticate(self, cookie):
        role=(cookie or '').replace('test-role=','')
        if role not in ('occupant','technician','admin'):
            raise AccessError('Please sign in.',401)
        return dict(ADMIN,role=role)


class RoleWorkspaceTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.env=patch.dict(os.environ,{'AERIS_DB':str(Path(self.temp.name)/'ledger.sqlite3'),'AERIS_DATABASE_URL':''})
        self.env.start()
        self.service=Service(ROOT)
        self.workspace=Workspace(self.service)
        self.server,_=start(ROOT,port=0,service=self.service,auth=TestAuth())
        self.base='http://127.0.0.1:'+str(self.server.server_port)
        r=self.service.ledger.save('saved','hash','test','CoolingSeason','secret_bundle',
            {'model_version':'v2','learning_stage':'technician_feedback'},
            {'class_id':2,'class_name':'cooling_valve_fault','confidence':.987,'probabilities':[.001,.001,.987,.011],
             'status':'review_required','reasons':['secret reason'],'adaptation_eligible':False},
            [[16,30,25,24,1,.6,.3,.4,0,1]]*15,.04)
        self.pid=r['prediction_id']
        with self.service.ledger.db() as c:
            c.execute('INSERT INTO app_cases VALUES(?,?,?,?,?)',(self.pid,'ahu-01',ADMIN['user_id'],'[]','manual_window'))

    def tearDown(self):
        self.server.shutdown();self.server.server_close();self.env.stop();self.temp.cleanup()

    def request(self,path,role=None,body=None):
        headers={'Content-Type':'application/json'}
        if role: headers['Cookie']='test-role='+role
        r=urllib.request.Request(self.base+path,headers=headers,data=json.dumps(body).encode() if body is not None else None)
        try:
            with urllib.request.urlopen(r) as response:return response.status,json.load(response)
        except urllib.error.HTTPError as error:return error.code,json.load(error)

    def test_all_internal_endpoints_block_occupants_and_technicians(self):
        for role in ('occupant','technician'):
            for path in ('/readyz','/metrics','/learning','/catalog','/window','/evidence','/summary','/monitoring','/admin/cases','/admin/benchmarks','/admin/input-schema'):
                with self.subTest(role=role,path=path):self.assertEqual(self.request(path,role)[0],403)
            for path in ('/infer','/admin/infer','/recorded','/explain'):
                with self.subTest(role=role,path=path):self.assertEqual(self.request(path,role,{'role':'admin'})[0],403)

    def test_unauthenticated_requests_are_denied(self):
        for path in ('/area','/readyz','/metrics','/admin/cases','/auth/me'):
            self.assertEqual(self.request(path)[0],401)
        self.assertEqual(self.request('/feedback',body={})[0],401)

    def test_general_view_does_not_leak_metrics_or_model_metadata(self):
        for role in ('occupant','technician'):
            status,data=self.request('/area?cohort=test',role)
            self.assertEqual(status,200)
            text=json.dumps(data)
            for hidden in ('confidence','probabilities','secret_bundle','secret reason','learning','seconds','model_version'):
                self.assertNotIn(hidden,text)
            self.assertEqual(data['latest']['assessment'],'cooling_valve_fault')
        self.assertEqual(self.request('/area?cohort=test','occupant')[1]['cases'],[])

    def test_feedback_permission_and_inspector_are_server_controlled(self):
        body={'prediction_id':self.pid,'role':'admin','feedback':{'agreement':'agree','inspector':'spoofed'}}
        self.assertEqual(self.request('/feedback','occupant',body)[0],403)
        status,result=self.request('/feedback','technician',body)
        self.assertEqual(status,200);self.assertEqual(set(result),{'saved','prediction_id'})
        with self.service.ledger.db() as c:
            saved=json.loads(c.execute('SELECT body FROM feedback WHERE prediction_id=?',(self.pid,)).fetchone()[0])
        self.assertEqual(saved['inspector'],ADMIN['email'])

    def test_cross_area_access_is_denied(self):
        outsider=dict(TECH,area_id='other-area')
        self.assertIsNone(self.workspace.area(outsider)['latest'])
        with self.assertRaises(AccessError):self.workspace.feedback(outsider,{'prediction_id':self.pid,'feedback':{}})

    def test_admin_can_read_benchmarks_and_cases(self):
        status,data=self.request('/admin/benchmarks','admin')
        self.assertEqual(status,200);self.assertEqual(len(data['rows']),9)
        v2=next(r for r in data['rows'] if r['stage']=='v2' and r['partition']=='source_validation')
        self.assertAlmostEqual(v2['macro_f1'],.7075366454490185)
        self.assertIsNotNone(v2['macro_precision'])
        status,data=self.request('/admin/cases?cohort=test','admin')
        self.assertEqual(status,200);self.assertEqual(data['cases'][0]['record']['prediction_id'],self.pid)
        self.assertTrue(all(r['accuracy'] is None for r in data['aggregate']))

    def test_simulated_input_cannot_enter_genuine_cohort(self):
        body=dict(request_id='new',raw=[[16,30,25,24,1,.6,.3,.4,0,1]]*15,timestamps=list(range(0,900,60)),
                  input_kind='simulated_window',cohort='genuine')
        with self.assertRaisesRegex(ValueError,'demonstration'):self.workspace.infer(ADMIN,body)

    def test_signin_is_fail_closed_without_supabase(self):
        with patch.dict(os.environ,{'SUPABASE_URL':'','SUPABASE_PUBLISHABLE_KEY':'','AERIS_DATABASE_URL':''}):
            auth=SupabaseAuth();self.assertFalse(auth.configured)
            with self.assertRaises(AccessError):auth.login({'email':'x','password':'x'},'127.0.0.1')

    def test_user_metadata_cannot_assign_admin(self):
        auth=SupabaseAuth()
        user=dict(id='u',email='x',user_metadata={'role':'admin'})
        with patch.object(auth,'request',side_effect=[user,[dict(user_id='u',role='occupant',area_id='ahu-01')]]):
            self.assertEqual(auth.identity('token')['role'],'occupant')
        with patch.object(auth,'request',side_effect=[user,[]]):
            with self.assertRaises(AccessError):auth.identity('token')

    def test_metrics_distinguish_absent_labels_from_wrong_predictions(self):
        self.assertIsNone(measured_metrics([],[])['accuracy'])
        self.assertEqual(measured_metrics(['normal'],['damper_fault'])['accuracy'],0)


if __name__=='__main__':unittest.main()

"""Role-safe views and immutable comparisons of the exact submitted window."""
import json
import time
from pathlib import Path
import numpy as np
from .auth import AccessError, require_role
from .workflow import diagnose
from .modeling import CLASS_NAMES

FEATURES = ['supply_temp_c', 'outdoor_temp_c', 'mixed_temp_c', 'return_temp_c',
            'fan_status', 'fan_speed_cmd', 'oa_damper_cmd', 'cooling_valve_cmd',
            'heating_valve_cmd', 'occupied']


def general_view(record):
    result = record['result']
    state = result.get('status')
    if state in ('error', 'blocked'):
        status, message = 'unavailable', 'No valid assessment is available for this input.'
    elif state == 'review_required':
        status, message = 'review_required', 'A technician should inspect the unit before drawing a conclusion.'
    elif result.get('class_name') == 'normal':
        status, message = 'normal', 'The latest assessment indicates normal operation.'
    else:
        status, message = 'attention', 'The latest assessment indicates that the unit needs attention.'
    # Deliberate allowlist: never send probabilities, model identity, raw readings,
    # queue status, evidence, model reasons, timings or metrics to these views.
    return dict(prediction_id=record['prediction_id'], created=record['created'],
                cohort=record['cohort'], status=status, message=message,
                assessment=result.get('class_name') if 'class_id' in result else None)


def measured_metrics(truth, predicted):
    if not truth:
        return dict(labelled_cases=0, accuracy=None, macro_precision=None, macro_recall=None, macro_f1=None)
    precision, recall, f1 = [], [], []
    for label in CLASS_NAMES:
        tp = sum(t == label and p == label for t,p in zip(truth,predicted))
        fp = sum(t != label and p == label for t,p in zip(truth,predicted))
        fn = sum(t == label and p != label for t,p in zip(truth,predicted))
        pr = tp/(tp+fp) if tp+fp else 0.0
        re = tp/(tp+fn) if tp+fn else 0.0
        precision.append(pr); recall.append(re); f1.append(2*pr*re/(pr+re) if pr+re else 0.0)
    return dict(labelled_cases=len(truth), accuracy=sum(t==p for t,p in zip(truth,predicted))/len(truth),
                macro_precision=sum(precision)/4, macro_recall=sum(recall)/4, macro_f1=sum(f1)/4)


class Workspace:
    def __init__(self, service):
        self.service = service
        self.ledger = service.ledger
        with self.ledger.db() as c:
            c.executescript('''
            CREATE TABLE IF NOT EXISTS app_cases(
                prediction_id TEXT PRIMARY KEY REFERENCES predictions(id),
                area_id TEXT NOT NULL, submitted_by TEXT NOT NULL,
                timestamps TEXT NOT NULL, input_kind TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS case_comparisons(
                prediction_id TEXT PRIMARY KEY REFERENCES predictions(id), body TEXT NOT NULL);
            CREATE INDEX IF NOT EXISTS app_cases_area_idx ON app_cases(area_id);
            ''')

    def rows(self, user, cohort):
        if cohort not in ('test','genuine'):
            raise ValueError('Choose test or genuine cohort.')
        with self.ledger.db() as c:
            return c.execute('''SELECT p.*, a.area_id, a.input_kind, a.timestamps,
                f.body AS feedback_body, x.body AS comparison_body
                FROM app_cases a JOIN predictions p ON p.id=a.prediction_id
                LEFT JOIN feedback f ON f.prediction_id=p.id
                LEFT JOIN case_comparisons x ON x.prediction_id=p.id
                WHERE a.area_id=? AND p.cohort=? ORDER BY p.created DESC LIMIT 200''',
                (user['area_id'], cohort)).fetchall()

    def area(self, user, cohort='test'):
        records = [general_view(self.ledger.decode(row)) for row in self.rows(user, cohort)[:30]]
        return dict(area_id=user['area_id'], cohort=cohort,
                    latest=records[0] if records else None,
                    cases=records if user['role'] in ('technician','admin') else [],
                    refreshed_at=time.time())

    def check_case(self, user, pid):
        with self.ledger.db() as c:
            row = c.execute('SELECT area_id FROM app_cases WHERE prediction_id=?',(pid,)).fetchone()
        if not row or row['area_id'] != user['area_id']:
            raise AccessError('This case is not available in your assigned area.', 404)

    def feedback(self, user, body):
        require_role(user, 'technician', 'admin')
        pid = body.get('prediction_id')
        self.check_case(user, pid)
        feedback = body.get('feedback')
        if not isinstance(feedback, dict):
            raise ValueError('Feedback must be an object.')
        feedback = dict(feedback, inspector=user['email'] or user['user_id'])
        clean = self.service.learning.feedback(pid, feedback)
        # Learning eligibility and queue internals belong to the admin view only.
        return clean if user['role'] == 'admin' else {'saved': True, 'prediction_id': pid}

    def stages(self, cohort):
        selected = {'v0': self.service.learning.source()}
        with self.ledger.db() as c:
            rows = c.execute("SELECT stage,bundle FROM learning_jobs WHERE cohort=? AND status='promoted' ORDER BY finished", (cohort,)).fetchall()
        for row in rows:
            selected[row['stage']] = row['bundle']
        return selected

    def compare(self, raw, timestamps, setting, cohort, eligible):
        selected = self.stages(cohort)
        rows = []
        for stage in ('v0','v1','v2'):
            bundle = selected.get(stage)
            if not bundle:
                rows.append(dict(stage=stage, available=False, reason='No promoted model for this cohort.'))
                continue
            try:
                start = time.perf_counter()
                model = self.service.load(bundle, cohort, historical=True)
                result = diagnose(model, raw, setting=setting, timestamps=timestamps,
                                  validated_adaptation_context=eligible)
                rows.append(dict(stage=stage, bundle=bundle, available='class_id' in result,
                                 result=result, seconds=time.perf_counter()-start))
            except Exception:
                rows.append(dict(stage=stage, bundle=bundle, available=False,
                                 reason='Trained artifacts are unavailable or failed integrity checks.'))
        return rows

    def infer(self, user, body):
        require_role(user, 'admin')
        raw = np.asarray(body.get('raw'), dtype='float32')
        timestamps = np.asarray(body.get('timestamps'), dtype='float64')
        if raw.shape != (15,10) or not np.isfinite(raw).all():
            raise ValueError('Enter all ten sensor values for each of the fifteen minutes.')
        if timestamps.shape != (15,) or not np.isfinite(timestamps).all() or not np.allclose(np.diff(timestamps),60,rtol=0,atol=1e-6):
            raise ValueError('Readings must have fifteen consecutive one-minute timestamps.')
        key = body.get('request_id')
        if not isinstance(key,str) or not 1 <= len(key) <= 80:
            raise ValueError('A stable request ID is required.')
        if body.get('input_kind') not in ('manual_window','live_samples','simulated_window'):
            raise ValueError('Select an input method.')
        if body['input_kind'] == 'simulated_window' and body.get('cohort') != 'test':
            raise ValueError('A simulated window must stay in the demonstration cohort.')
        clean = dict(request_id=user['user_id']+':'+key, raw=raw.tolist(),
            timestamps=timestamps.tolist(), setting=body.get('setting','Unknown'),
            cohort=body.get('cohort','test'), context_verified=body.get('context_verified') is True,
            input_kind=body['input_kind'], area_id=user['area_id'])
        with self.service.lock:
            record = self.service.infer(clean)
            pid = record['prediction_id']
            with self.ledger.db() as c:
                c.execute('''INSERT INTO app_cases VALUES(?,?,?,?,?) ON CONFLICT(prediction_id) DO NOTHING''',
                    (pid,user['area_id'],user['user_id'],json.dumps(clean['timestamps']),clean['input_kind']))
                prior = c.execute('SELECT body FROM case_comparisons WHERE prediction_id=?',(pid,)).fetchone()
            if prior:
                comparisons = json.loads(prior['body'])
            else:
                comparisons = self.compare(raw,timestamps,record['setting'],record['cohort'],
                    record['result'].get('adaptation_eligible',False)) if 'class_id' in record['result'] else []
                with self.ledger.db() as c:
                    c.execute('INSERT INTO case_comparisons VALUES(?,?) ON CONFLICT(prediction_id) DO NOTHING',
                              (pid,json.dumps(comparisons)))
        return dict(record=record, comparisons=comparisons)

    def cases(self, user, cohort):
        require_role(user, 'admin')
        rows = self.rows(user, cohort)
        cases = []
        for row in rows:
            feedback = json.loads(row['feedback_body']) if row['feedback_body'] else {}
            label = feedback.get('verified_class') or (feedback.get('corrected_class') if cohort=='test' else None)
            cases.append(dict(record=self.ledger.decode(row), raw=json.loads(row['raw']),
                timestamps=json.loads(row['timestamps']), input_kind=row['input_kind'],
                comparisons=json.loads(row['comparison_body']) if row['comparison_body'] else [],
                reference_label=label, reference_provenance=feedback.get('provenance')))
        aggregate = []
        # Matched labelled cases only: each version must have answered that exact
        # case. Do not compare metrics computed from different case populations.
        matched = [case for case in cases if case['reference_label'] and
            {r['stage'] for r in case['comparisons'] if r.get('available')} == {'v0','v1','v2'}]
        for stage in ('v0','v1','v2'):
            truth = [case['reference_label'] for case in matched]
            predicted = [next(r['result']['class_name'] for r in case['comparisons'] if r['stage']==stage) for case in matched]
            aggregate.append(dict(stage=stage, **measured_metrics(truth,predicted)))
        return dict(cases=cases, aggregate=aggregate,
            scope='Latest 200 cases in this area and cohort; aggregate uses only labelled cases answered by all three stages. Macro averages include all four classes. Test labels are demonstration labels, not field validation.')

    def benchmarks(self, user):
        require_role(user, 'admin')
        path = self.service.root/'experiments/adaptive_lifecycle_20261117/final_learning_state.json'
        if not path.exists():
            return {'rows': [], 'scope': 'No recorded lifecycle evaluation is available.'}
        saved = json.loads(path.read_text(encoding='utf-8'))
        jobs = [j for j in saved['jobs'] if j['status']=='promoted' and j.get('report')]
        by_stage = {j['stage']:j for j in sorted(jobs,key=lambda j:j['finished'])}
        rows = []
        def add(stage, partition, metrics, bundle):
            macro = metrics.get('per_class',{}).get('macro avg',{})
            rows.append(dict(stage=stage, partition=partition, bundle=bundle,
                accuracy=metrics.get('accuracy'), macro_f1=metrics.get('macro_f1'),
                macro_precision=macro.get('precision'), macro_recall=macro.get('recall'),
                windows=metrics.get('windows'), ece=metrics.get('ece_10_bins')))
        first = by_stage.get('v1')
        if first:
            add('v0','source_validation',first['report']['source_v0'],first['parent'])
            for partition, values in first['report'].get('evaluation',{}).items():
                add('v0',partition,values['parent'],first['parent'])
        for stage in ('v1','v2'):
            if stage in by_stage:
                job = by_stage[stage]
                add(stage,'source_validation',job['report']['source_candidate'],job['bundle'])
                for partition, values in job['report'].get('evaluation',{}).items():
                    add(stage,partition,values['candidate'],job['bundle'])
        return dict(rows=rows, measured_at='2026-11-17',
            scope='Recorded learning-stage evaluation, separate from live cases. Target results are retrospective; V2 demonstration labels were simulated. Historical architecture V0/V1/V2 experiments are not these learning stages.')

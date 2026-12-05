"""Start and verify the November 28 workspace with local Supabase on Docker Desktop."""

import argparse
import base64
import ipaddress
from urllib.parse import urlsplit
import csv
import http.cookiejar
import json
import os
import re
import secrets
import shutil
import subprocess
import sys
import time
import uuid
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import HTTPCookieProcessor, Request, build_opener


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from aeris.demo_network import AUTH_URL, DB_HOST, DB_USER, PROJECT

APP = 'http://127.0.0.1:8510'
PROM = 'http://127.0.0.1:9091'
ROLES = ('admin', 'technician', 'occupant')
NETWORK = f'supabase_network_{PROJECT}'
LOOPBACK_OPTION = 'com.docker.network.bridge.host_binding_ipv4'


def run(args, cwd=ROOT, *, capture=False, input_text=None):
    process = subprocess.run([str(arg) for arg in args], cwd=cwd, text=True,
                             input=input_text, stdout=subprocess.PIPE if capture else None,
                             check=True, encoding='utf-8')
    return process.stdout.strip() if capture else None


def request(base, path, *, body=None, headers=None, opener=None):
    request_headers = {'Content-Type': 'application/json', **(headers or {})}
    data = None if body is None else json.dumps(body).encode()
    with (opener or build_opener()).open(Request(base + path, data, request_headers), timeout=45) as response:
        return json.load(response)


def wait_for(check, description, seconds=90):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        try:
            if check():
                return
        except (URLError, TimeoutError):
            pass
        time.sleep(2)
    raise RuntimeError(f'Timed out waiting for {description}. Check Docker Compose logs.')


def state_secrets(state):
    path = state / 'credentials.json'
    if path.is_file():
        return json.loads(path.read_text(encoding='utf-8'))
    keys = {name: secrets.token_hex(20) for name in (*ROLES, 'database', 'grafana', 'metrics')}
    path.write_text(json.dumps(keys, indent=2), encoding='utf-8')
    return keys


def configure_supabase_project(state, command):
    folder = state / 'supabase'
    formats = {
        'config.jsonc': r'^(\s*"project_id"[ \t]*:[ \t]*)"[^"\r\n]*"',
        'config.json': r'("project_id"\s*:\s*)"[^"\r\n]*"',
        'config.toml': r'^([ \t]*project_id[ \t]*=[ \t]*)["\'][^"\'\r\n]*["\']',
    }
    if not any((folder / name).is_file() for name in formats):
        run([*command, 'init'], state)
    if (folder / 'config.jsonc').is_file() and (folder / 'config.json').is_file():
        raise RuntimeError('The demo folder has both Supabase JSON config formats. Keep one active config.')
    config = next((folder / name for name in formats if (folder / name).is_file()), None)
    if config is None:
        raise RuntimeError(f'Supabase did not create a configuration file under {folder}.')
    original = config.read_text(encoding='utf-8')
    updated, count = re.subn(formats[config.name], lambda m: f'{m[1]}"{PROJECT}"', original, flags=re.M)
    if count != 1:
        raise RuntimeError(f'Could not set the local Supabase project ID in {config}.')
    if updated != original:
        config.write_text(updated, encoding='utf-8')
    return config


def prepare_supabase(state):
    cli = shutil.which('supabase')
    command = [cli] if cli else [shutil.which('npx.cmd') or 'npx', '--yes', 'supabase@3.4.0']
    migration_dir = configure_supabase_project(state, command).parent / 'migrations'
    migration_dir.mkdir(exist_ok=True)
    for migration in (ROOT / 'supabase' / 'migrations').glob('*.sql'):
        shutil.copyfile(migration, migration_dir / migration.name)
    existing_networks = run(['docker', 'network', 'ls', '--format', '{{.Name}}'], capture=True).splitlines()
    if NETWORK not in existing_networks:
        run(['docker', 'network', 'create', '--opt', f'{LOOPBACK_OPTION}=127.0.0.1', NETWORK])
    options = run(['docker', 'network', 'inspect', '--format', '{{json .Options}}', NETWORK], capture=True)
    if (json.loads(options) or {}).get(LOOPBACK_OPTION) != '127.0.0.1':
        raise RuntimeError(f'The existing {NETWORK} network does not bind local services to loopback.')
    run([*command, 'start', '--network-id', NETWORK], state, capture=True)
    result = run([*command, 'status', '-o', 'env'], state, capture=True)
    settings = dict(re.findall(r'^([A-Z][A-Z0-9_]+)="([^"\r\n]*)"$', result, flags=re.M))
    if not {'API_URL', 'ANON_KEY', 'SERVICE_ROLE_KEY'} <= settings.keys():
        raise RuntimeError('Supabase CLI did not return the local API URL and keys.')
    return settings


def provision_accounts(settings, keys):
    psql = ['docker', 'exec', '-i', DB_HOST, 'psql', '-U', 'postgres', '-d', 'postgres',
            '-v', 'ON_ERROR_STOP=1', '-At']
    database_password = keys['database']
    if not re.fullmatch('[0-9a-f]{40}', database_password):
        raise RuntimeError('Invalid local demo database credential.')
    sql = f"""
    BEGIN;
    DO $$ BEGIN
      IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = '{DB_USER}') THEN
        CREATE ROLE {DB_USER} LOGIN;
      END IF;
    END $$;
    ALTER ROLE {DB_USER} LOGIN PASSWORD '{database_password}';
    GRANT aeris_backend TO {DB_USER};
    COMMIT;
    """
    run(psql, capture=True, input_text=sql)
    service_key = settings['SERVICE_ROLE_KEY']
    headers = {'apikey': service_key, 'Authorization': f'Bearer {service_key}'}
    for role in ROLES:
        email = login_email(role)
        existing = run(psql, capture=True, input_text=f"SELECT id FROM auth.users WHERE email = '{email}';")
        if existing:
            user_id = str(uuid.UUID(existing))
        else:
            user = request(settings['API_URL'], '/auth/v1/admin/users', headers=headers,
                           body={'email': email, 'password': keys[role], 'email_confirm': True})
            user_id = str(uuid.UUID(user['id']))
        sql = (f"INSERT INTO public.aeris_memberships (user_id, role, area_id) "
               f"VALUES ('{user_id}', '{role}', 'ahu-01') ON CONFLICT (user_id) DO NOTHING;")
        run(psql, capture=True, input_text=sql)


def login_email(role):
    return f'{role}@aeris-demo.example.com'


def compose_command(state, data, settings, keys):
    env_file = state / 'aeris.env'
    compose_env = state / 'compose.env'
    token_file = state / 'metrics_token'
    token_file.write_text(keys['metrics'], encoding='ascii')
    values = {
        'AERIS_LOCAL_DEMO': 'true',
        'AERIS_COOKIE_SECURE': 'false',
        'AERIS_METRICS_TOKEN': keys['metrics'],
        'SUPABASE_URL': AUTH_URL,
        'SUPABASE_PUBLISHABLE_KEY': settings['ANON_KEY'],
        'AERIS_DATABASE_URL': f"postgresql://{DB_USER}:{keys['database']}@{DB_HOST}:5432/postgres",
    }
    options = {
        'AERIS_ENV_FILE': env_file.as_posix(),
        'AERIS_HOST_DATA_DIR': data.as_posix(),
        'AERIS_METRICS_TOKEN_FILE': token_file.as_posix(),
        'AERIS_GRAFANA_ADMIN_PASSWORD': keys['grafana'],
    }
    for path, entries in ((env_file, values), (compose_env, options)):
        path.write_text(''.join(f"{name}='{value}'\n" for name, value in entries.items()), encoding='utf-8')
    return ['docker', 'compose', '-p', PROJECT, '--env-file', compose_env, '-f', ROOT / 'compose.yaml',
            '-f', ROOT / 'deployment' / 'compose.final-demo.yaml', '--profile', 'admin-monitoring']


def save_csv(state, name, window, invalid=False):
    with (state / name).open('w', encoding='utf-8', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(['time_s', *window['features']])
        rows = [[t, *values] for t, values in zip(window['timestamps'], window['raw'], strict=True)]
        writer.writerows(rows[:-1] if invalid else rows)


def verify_workspace(state, keys):
    wait_for(lambda: request(APP, '/healthz')['status'] == 'up', 'the AERIS application')
    sessions = {}
    for role in ROLES:
        opener = build_opener(HTTPCookieProcessor(http.cookiejar.CookieJar()))
        identity = request(APP, '/auth/login', opener=opener,
                           body={'email': login_email(role), 'password': keys[role]})
        if identity['role'] != role or identity['area_id'] != 'ahu-01':
            raise RuntimeError(f'Unexpected membership for the {role} account.')
        sessions[role] = opener
    admin = sessions['admin']
    if not request(APP, '/readyz', opener=admin)['model_ready']:
        raise RuntimeError('The AERIS model did not pass readiness.')
    try:
        request(APP, '/admin/benchmarks', opener=sessions['occupant'])
    except HTTPError as error:
        if error.code != 403:
            raise
    else:
        raise RuntimeError('An occupant could open administrator benchmarks.')
    window = request(APP, '/window?role=target_adapt&index=27', opener=admin)
    review_window = request(APP, '/window?role=target_feedback&index=759', opener=admin)
    save_csv(state, 'AERIS_Recorded_Window_27.csv', window)
    save_csv(state, 'AERIS_Recorded_Window_759.csv', review_window)
    save_csv(state, 'AERIS_Invalid_14_Rows.csv', window, invalid=True)
    prediction = request(APP, '/admin/infer', opener=admin, body={
        'request_id': str(uuid.uuid4()), 'cohort': 'test', 'input_kind': 'manual_window',
        'setting': window['setting'], 'raw': window['raw'], 'timestamps': window['timestamps'],
        'context_verified': False,
    })
    if {row['stage'] for row in prediction['comparisons'] if row['available']} != {'v0', 'v1', 'v2'}:
        raise RuntimeError('The recorded input did not return all three model comparisons.')
    prediction_id = prediction['record']['prediction_id']
    request(APP, '/feedback', opener=sessions['technician'], body={
        'prediction_id': prediction_id,
        'feedback': {'agreement': 'unsure', 'note': 'Local startup smoke test. No confirmed condition.'},
    })
    area = request(APP, '/area?cohort=test', opener=sessions['occupant'])
    if not area['latest']:
        raise RuntimeError('The occupant did not receive the recorded area assessment.')
    wait_for(lambda: any(t['health'] == 'up' and t['labels'].get('job') == 'aeris'
                         for t in request(PROM, '/api/v1/targets')['data']['activeTargets']),
             'Prometheus to scrape the authenticated AERIS exporter')
    wait_for(lambda: request('http://127.0.0.1:3001', '/api/health')['database'] == 'ok',
             'Grafana database readiness')
    print('Verified: three role logins, occupant access boundary, V0/V1/V2 inference, '
          'technician review, occupant assessment, Prometheus and Grafana.', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=ROOT / 'data')
    parser.add_argument('--state-dir', type=Path,
                        default=Path(os.environ.get('LOCALAPPDATA', Path.home())) / 'AERIS-Final-Demo')
    args = parser.parse_args()
    data, state = args.data_dir.resolve(), args.state_dir.resolve()
    if state == ROOT or ROOT in state.parents:
        raise RuntimeError('Choose a runtime folder outside the Git checkout for local demo credentials.')
    for relative in ('aeris_windows_v1/READY.json', 'aeris_models/boosted_v2_s42/READY.json',
                     'aeris_models/adaptive_test_v1_41511bc50554/READY.json',
                     'aeris_models/adaptive_test_v2_87a6cefdf52d/READY.json'):
        if not (data / relative).is_file():
            raise RuntimeError(f'Missing {relative}. Point --data-dir at the existing AERIS data folder.')
    run(['docker', 'info', '--format', '{{.ServerVersion}}'])
    state.mkdir(parents=True, exist_ok=True)
    if not (state / 'credentials.json').exists():
        existing = run(['docker', 'ps', '-a', '--format', '{{.Names}}'], capture=True).splitlines()
        if DB_HOST in existing:
            raise RuntimeError('Existing demo database detected. Use its original --state-dir to preserve credentials.')
    keys = state_secrets(state)
    print('Starting the isolated local Supabase stack. The first run may download Docker images.', flush=True)
    settings = prepare_supabase(state)
    provision_accounts(settings, keys)
    logins = '\n'.join(f'{role.title()}: {login_email(role)}  {keys[role]}' for role in ROLES)
    (state / 'Demo_Logins.txt').write_text(f"{logins}\nGrafana: admin  {keys['grafana']}\n", encoding='utf-8')
    compose = compose_command(state, data, settings, keys)
    # Docker Desktop sometimes fails to resolve the Supabase service aliases.
    # Resolve current private addresses on every launch, never commit host IPs.
    addresses = {}
    for host in (DB_HOST, urlsplit(AUTH_URL).hostname):
        def networks():
            return json.loads(run(['docker', 'inspect', '--format',
                                   '{{json .NetworkSettings.Networks}}', host], capture=True))
        if NETWORK not in networks():
            run(['docker', 'network', 'connect', '--alias', host, NETWORK, host])
        addresses[host] = str(ipaddress.IPv4Address(networks()[NETWORK]['IPAddress']))
    override = state / 'compose.ready.json'
    override.write_text(json.dumps({'services': {name: {'extra_hosts': addresses}
                                                for name in ('app', 'learner')}}), encoding='utf-8')
    compose.extend(['-f', override])
    run([*compose, 'build', 'app'])
    run([*compose, 'run', '--rm', '--no-deps', 'app', 'python', 'scripts/20_restore_demo_registry.py'])
    run([*compose, 'up', '-d', 'app', 'learner', 'prometheus', 'grafana'])
    verify_workspace(state, keys)
    token = base64.b64encode(('admin:' + keys['grafana']).encode()).decode()
    for uid in ('aeris-operations', 'aeris-feedback', 'aeris-learning'):
        board = request('http://127.0.0.1:3001', '/api/dashboards/uid/' + uid,
                        headers={'Authorization': 'Basic ' + token})
        if board['dashboard']['uid'] != uid:
            raise RuntimeError('Dashboard verification failed: ' + uid)
    def heartbeat():
        samples = request(PROM, '/api/v1/query?query=aeris_learning_worker_up')['data']['result']
        return any(float(sample['value'][1]) == 1 for sample in samples)
    wait_for(heartbeat, 'the learning worker heartbeat', seconds=150)
    print('Verified all three dashboards and the learner heartbeat.')
    print(f'Demo logins and recorded CSVs: {state}')
    print(f'AERIS {APP} | Prometheus {PROM} | Grafana http://127.0.0.1:3001')


if __name__ == '__main__':
    try:
        main()
    except (RuntimeError, OSError, ValueError, subprocess.CalledProcessError) as error:
        sys.exit(f'AERIS demo startup stopped: {error}')

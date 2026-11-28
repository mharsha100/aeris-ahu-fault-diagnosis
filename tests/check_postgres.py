"""Run migration and adversarial SQL checks in the isolated QA container only."""
import subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
CONTAINER='aeris-db-verification'

def sql(query):
    result=subprocess.run(['docker','exec','-i',CONTAINER,'psql','-U','postgres','-v','ON_ERROR_STOP=1'],
                          input=query,text=True,capture_output=True)
    if result.returncode:raise RuntimeError(result.stderr)
    return result.stdout

bootstrap="""
create role anon; create role authenticated;
create schema auth;
create table auth.users(id uuid primary key);
create function auth.uid() returns uuid language sql stable as
  'select nullif(current_setting(''request.jwt.claim.sub'',true),'''')::uuid';
grant usage on schema auth to authenticated;
insert into auth.users values
('00000000-0000-0000-0000-000000000001'),
('00000000-0000-0000-0000-000000000002'),
('00000000-0000-0000-0000-000000000003'),
('00000000-0000-0000-0000-000000000004');
"""
sql(bootstrap)
sql((ROOT/'supabase/migrations/20261128171645_aeris_roles_and_ledger.sql').read_text())
sql('''insert into public.aeris_areas values ('other','Other area');
insert into public.aeris_memberships(user_id,role,area_id) values
('00000000-0000-0000-0000-000000000001','occupant','ahu-01'),
('00000000-0000-0000-0000-000000000002','technician','ahu-01'),
('00000000-0000-0000-0000-000000000003','admin','ahu-01'),
('00000000-0000-0000-0000-000000000004','occupant','other');''')
for n in range(1,5):
    uid=f'00000000-0000-0000-0000-{n:012d}'
    sql(f'''begin; set local role authenticated;
select set_config('request.jwt.claim.sub','{uid}',true);
do $$ begin
 if (select count(*) from public.aeris_memberships) <> 1 then raise exception 'membership isolation failed'; end if;
 if (select count(*) from public.aeris_areas) <> 1 then raise exception 'area isolation failed'; end if;
 begin
   update public.aeris_memberships set role='admin';
   raise exception 'self escalation permitted';
 exception when insufficient_privilege then null; end;
 begin
   perform * from aeris_private.predictions;
   raise exception 'private predictions exposed';
 exception when insufficient_privilege then null; end;
end $$; rollback;''')
sql('''begin; set local role anon;
do $$ begin
 begin perform * from public.aeris_memberships; raise exception 'anon read permitted';
 exception when insufficient_privilege then null; end;
end $$; rollback;''')
sql('''begin; set local role aeris_backend; set local search_path to aeris_private,public;
insert into predictions values ('qa','qa','hash','2026-11-28','test','CoolingSeason','v0','v0','source','{}','[]',0.1);
insert into app_cases values ('qa','ahu-01','qa-user','[]','manual_window');
insert into feedback values ('qa','2026-11-28','{}');
insert into feedback_history(prediction_id,updated,body) values ('qa','2026-11-28','{}');
insert into case_comparisons values ('qa','[]');
do $$ begin
 if (select count(*) from predictions where id='qa') <> 1 then raise exception 'backend write failed'; end if;
 begin update public.aeris_memberships set role='admin'; raise exception 'backend can reassign roles';
 exception when insufficient_privilege then null; end;
end $$; rollback;''')
print('PASS: PostgreSQL migration; 4 identities; area isolation; no self-escalation; no anonymous/private-table access; backend ledger writes; backend cannot change roles.')

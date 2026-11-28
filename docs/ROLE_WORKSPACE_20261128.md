# AERIS authenticated live workspace

The November 28 implementation adds Supabase Auth, a Supabase PostgreSQL ledger,
three managed roles, fresh sensor input and immutable model comparisons.

## Access model

| Capability | Occupant | Technician | Admin |
|---|---|---|---|
| Assigned area's latest general assessment | Yes | Yes | Yes |
| Submit technician feedback | No | Yes | Yes |
| Submit live/manual sensor windows | No | No | Yes |
| Probabilities, model internals, metrics and evidence | No | No | Yes |
| General V0/V1/V2 benchmark table | No | No | Yes |
| Saved per-case V0/V1/V2 comparisons and reviewed-case metrics | No | No | Yes |

One sign-in form authenticates three separate Supabase accounts. There is no
client-side role selector. Roles and area assignments are managed in
`public.aeris_memberships`. Every protected request verifies the Supabase user and
reads their current membership using their access token. User metadata cannot
assign a role. Browser sessions are opaque, HttpOnly, SameSite=Strict cookies;
Supabase access and refresh tokens stay in server memory. Sessions last up to
eight hours and a server restart requires sign-in again.

The public membership tables have explicit grants and row-level security.
Diagnostic tables live in the unexposed `aeris_private` schema with RLS, and no
anonymous/authenticated client grants. Only the backend database role writes
them. The Python API separately enforces the role and area boundary and sends
allowlisted general responses to occupants and technicians.

## Database setup status and completion

At implementation verification, the Supabase account and free AERIS organization
were created. The `aeris-ahu` project creation form was prepared with automatic RLS
enabled. Cloud project creation is awaiting the owner's database-password step.
No live Supabase database connection or real app accounts have been claimed as
verified. Local SQL verification used an isolated PostgreSQL 16 container.

After project creation:

1. Apply `supabase/migrations/20261128171645_aeris_roles_and_ledger.sql` to the new
   project with an authorized migration connection. The file was created using
   Supabase CLI 3.4.0. Do not expose `aeris_private` in Data API settings.
2. Provision a dedicated `aeris_runtime` LOGIN role with a strong unique secret,
   and grant it membership in `aeris_backend`. It must not be superuser, create
   roles, create databases, or bypass RLS. Use the project's session pooler with
   this login for the application. Administrative migration credentials must not
   be used as the normal runtime connection.
3. Create the three intended Supabase Auth users, then insert their verified user
   UUIDs into `public.aeris_memberships` with `occupant`, `technician`, and `admin`
   roles and `ahu-01` as their area. Assignments are made through the privileged
   setup connection, never user-editable metadata. The public app has no signup
   or self-promotion endpoint. Do not send unsolicited invitations.
4. Populate ignored `.env` from `.env.example`: Supabase URL and publishable key,
   backend pooler connection, source data location, and adaptation artifact path.
   No service-role key is needed by the application. Use Secure cookies behind
   HTTPS; the supplied false setting is only for loopback HTTP.
5. Preserve the existing ledger with SQLite's online backup API. Import it once
   with `scripts/21_migrate_ledger.py --source <backup>`. The source is read-only;
   conflicting destination rows abort the entire import. The existing Docker
   volume `aeris_feedback` held 709 predictions, 29 feedback rows and 4 learning
   jobs when inspected. Keep the volume and adaptation model files intact.
6. For a new empty demonstration database, `scripts/20_restore_demo_registry.py`
   restores only the already-promoted, checksum-verified demonstration stages.
   Do not run it before importing an existing ledger. It never overwrites the
   genuine registry or an existing demonstration registry.
7. Set a random `AERIS_METRICS_TOKEN` and put the same value in ignored
   `deployment/secrets/metrics_token` for Prometheus. Compose does not expose
   Prometheus or Grafana on host ports. Grafana anonymous access is disabled.
8. Verify all three real Supabase sign-ins, rejected direct access, an actual
   prediction, technician feedback, restart persistence, token refresh and
   revocation. Run Supabase security advisors. These hosted checks remain pending.

## Live demo

Start the authenticated server with `python deployment/serve.py` after loading
the runtime configuration. The host default is `http://127.0.0.1:8001`; Compose
maps it to `http://127.0.0.1:8510`. The old unauthenticated Streamlit workspace is
not started or published.

Sign in as admin and open **Live input & prediction**. Enter all 15 rows or build
a clearly labelled demonstration window from editable current values. Modify
individual readings, then choose **Run prediction now**. The browser submits the
new values to Python inference and saves the result. CSV accepts the exact
canonical header and 15 complete, one-minute samples. **Capture current readings**
collects the manually entered instrument values once per minute. This is not a
hardware telemetry connection. There is no invented 15-minute history for a
single genuine reading. Simulated inputs cannot be submitted as genuine data.

The occupant view updates every 10 seconds. The technician can select the case
and save a review; the server supplies their authenticated identity. Admins see
the same case's three saved model results plus aggregate metrics once labels
exist. Per-case confidence is not accuracy; a single case has a reference match,
not a fabricated per-case F1 score. Aggregates use the same labelled cases for
all three stages, include all four classes in macro averages, and state their
200-case reporting window. Demonstration and genuine cohorts remain separate.

V0 means source-trained; V1 means confident pseudo-label adaptation; V2 means
technician-label adaptation. The benchmark table reads the actual November 17
lifecycle evidence. Historical architecture experiments retain their original
records. Missing or unpromoted stage artifacts are explicitly unavailable and
are never replaced with a copy of another model. Comparison inference does not
enqueue three extra training examples. Reusing the same request ID and payload
returns the saved run; changing the payload under that ID is rejected.

## Executed verification

- 19 access-control, ledger and review-policy tests passed.
- 6 real-model comparison and service tests passed with restored package models.
- PostgreSQL migration applied successfully to an isolated PostgreSQL 16 server.
  Four identities passed membership/area isolation checks; anonymous reads,
  role escalation, and direct private-table reads were denied. The backend role
  could persist prediction, case, comparison and feedback records but could not
  change memberships.
- Browser verification used disposable test identities (not Supabase accounts)
  and actual trained model inference: edited a fresh input, ran V0/V1/V2, checked
  benchmark/case tables, confirmed occupant-only navigation, saved technician
  feedback and observed updated admin-only labelled-case metrics. No browser
  console errors were reported in the inspected flow.
- JavaScript syntax and changed Python modules passed syntax compilation.

The existing production checkout is
`C:/MSAIS/EGN6216-AI SYSTEMS/AHU_PROJECT/aeris-data-warmup_updated`.
Its data directory and `aeris_feedback` volume are the migration sources.
The project mirror contains the implementation and restored copies for QA;
synced `sources/` files were not modified.

## Official configuration references

- [Supabase Auth](https://supabase.com/docs/guides/auth)
- [Row-level security](https://supabase.com/docs/guides/database/postgres/row-level-security)
- [Postgres connections and pooling](https://supabase.com/docs/guides/database/connecting-to-postgres)

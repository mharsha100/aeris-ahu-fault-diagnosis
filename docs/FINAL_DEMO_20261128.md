# November 28 authenticated live demo

This release runs the November 28 workspace with the existing fitted AERIS models,
local Supabase Auth and PostgreSQL, the learner, Prometheus, and Grafana. It uses
a separate Docker Compose project and a new local database for demo activity.

## Start and check the station

Start Docker Desktop in Linux container mode. From this checkout, run the Python
launcher with the data directory from the AERIS checkout on the laptop:

```powershell
python .\deployment\start_final_demo.py --data-dir 'C:\MSAIS\EGN6216-AI SYSTEMS\AHU_PROJECT\aeris-data-warmup_updated\data'
```

The first setup needs the Supabase CLI (the launcher can use `npx`), access to
download missing dependencies/images, and ports 8510, 9091, 3001 and Supabase's
local development ports. The launcher uses Supabase CLI's loopback-bound Docker
network mode. The AERIS data mount is read-only. The launcher restores the
checksum-verified V1 and V2 test bundles and uses a dedicated runtime database
role. The existing data, historical ledger, and hosted deployment configuration
are separate from this demo. Take the result as ready when the launcher reports
the three authenticated roles, real V0/V1/V2 comparisons, reviewed area case,
Prometheus scrape and Grafana readiness as verified.

Open `%LOCALAPPDATA%\AERIS-Final-Demo\Demo_Logins.txt` privately. This folder
also gets the recorded 15-row windows 27 and 759 and the deliberately invalid
14-row CSV. Supabase Studio exposes the local development database. Keep the
three role sessions in distinct browser profiles or browsers so they have
independent cookies. Ordinary tabs in the same profile share a session.

| Surface | Local address |
|---|---|
| AERIS | <http://127.0.0.1:8510/> |
| Supabase Studio | <http://127.0.0.1:54323/> |
| Supabase API | <http://127.0.0.1:54321/> |
| Local PostgreSQL | `127.0.0.1:54322` |
| Prometheus targets | <http://127.0.0.1:9091/targets> |
| Grafana operations | <http://127.0.0.1:3001/d/aeris-operations> |
| Grafana feedback | <http://127.0.0.1:3001/d/aeris-feedback> |
| Grafana learning | <http://127.0.0.1:3001/d/aeris-learning> |

## Show one case moving through three roles

1. As admin open **Live input & prediction**, retain **Demonstration**, select
   `SZVAV`, select **Paste CSV**, and paste `AERIS_Recorded_Window_27.csv`.
   Click **Run prediction now**. Point to the active model and its review decision,
   then the three saved stages for the identical input.
2. As technician open **Technician feedback**, refresh cases, and open the latest
   assessment. Save **Unsure** with an inspection note for a quick live workflow.
   A target reference such as the heating-valve fault for window 759 can be used
   as a labelled, simulated review, with provenance entered in the demo cohort.
3. As occupant open **Area overview**. The latest general assessment is visible
   for the assigned area. Admin-only model results are visible in the admin session.
4. As admin open **V0 / V1 / V2**, then **Target test · retrospective**. Say
   21.31% V0 and 25.73% V2 macro F1. The prior matched API test measured 1.54 s p95
   during training; it excludes rendering and does not measure this workspace's
   extra same-case comparison work. The browser goal is 95% within five seconds.
5. For extras, paste the 14-row CSV to show validation, then run a valid case and
   query `aeris_requests_total{cohort="test"}` in Prometheus after a scrape.
   Show the same test-cohort activity in Grafana or admin **System details**.

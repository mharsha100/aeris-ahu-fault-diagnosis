# AERIS | Air-handling unit fault diagnosis and technician review

## 1. What AERIS does

A facilities technician sees warm supply air. Should someone inspect the unit, and which component is the most plausible starting point? AERIS reads 15 consecutive minutes of ten sensor and control channels, suggests normal operation or a damper, cooling-valve or heating-valve fault, and records whether review is required. It never controls equipment.

**Start with the [paper](documentation/AERIS_Final_Report.pdf), [five sample files](samples/) or [local setup](#local).** This is a supervised research demonstration. A confidence score describes one prediction. It cannot clear a unit for service.

| Deployed learning stage | Source validation macro F1 | Retrospective target macro F1 |
|---|---:|---:|
| V0, source-trained baseline | 0.7067 | 0.2131 |
| V1, eight eligible pseudo-labels | 0.7078 | 0.2170 |
| V2, twenty additional simulated reviews | 0.7075 | 0.2573 |

The same random forest, temporal convolutional network and CatBoost family underlies all stages. Earlier experiments used version numbers for architectures. The current numbers describe learning history. The 1,136 target windows were previously exposed. Published answers simulated inspection. V2 missed the 0.70 goal and correctly identified zero of 284 heating faults. [Run records](experiments/adaptive_lifecycle_20261117/final_learning_state.json) explain why a source retention check alone cannot validate field transfer.

## 2. Repository map

| Location | Purpose |
|---|---|
| [src/main.py](src/main.py) and [src/aeris](src/aeris/) | Offline CLI and shared model, feature, authorization, database, review, learning and service code |
| [samples](samples/) and [artifacts](artifacts/) | Five small CSVs and the checksum-verified fitted models and derived replay partitions required by the service |
| [frontend](frontend/) | Authenticated browser workspace and CSV validation |
| [deployment](deployment/), [Dockerfile](Dockerfile), [compose.yaml](compose.yaml) | Server, worker, local launcher and container definitions |
| [supabase/migrations](supabase/migrations/) | Membership, private ledger tables, grants and row policies |
| [monitoring](monitoring/) | Metric definitions, actions and links to the deployed configuration |
| [documentation](documentation/), [docs](docs/) | Completed semester document, paper, current instructions and dated engineering notes |
| [videos](videos/) | Demonstration and recording instructions |
| [scripts](scripts/), [tests](tests/) | Preparation, training, evaluation, restoration and regression checks |
| [experiments](experiments/), [milestone3](milestone3/), [milestone4](milestone4/) | Historical experiments, manifests, scores, errors and earlier implementation evidence |
| [playground.ipynb](playground.ipynb), [dist](dist/), [app.py](app.py) | Early exploration, archived browser assets and legacy Streamlit entry. Use the authenticated workspace for the final demo. |

<a id="local"></a>
## 3. Run from a clean clone

Use Windows PowerShell, Git, 64-bit Python 3.11 and internet access for dependency downloads. Use a short writable path. Run the next block once from the parent directory where you want the clone. The bundled models use Python serialization. Only load artifacts from a revision you trust.

~~~powershell
git clone https://github.com/mharsha100/aeris-ahu-fault-diagnosis.git
cd aeris-ahu-fault-diagnosis
py -3.11 scripts/install_runtime.py
~~~

The installer checks SHA-256, creates ignored data/ and refuses to replace different existing files. No private data directory, GPU, API subscription or external model link is required. Choose either path below, or run both in order.

### A. Native Python inference without Docker

~~~powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe src/main.py samples/03_AERIS_Cooling_Valve_Fault.csv --setting CoolingSeason
.\.venv\Scripts\python.exe scripts/check_release.py
~~~

Expect three cooling-valve suggestions with review required. The last command exercises four valid files and a deliberate rejection. No environment variables are needed. This isolated command runs the fitted predictors without saving feedback. On macOS/Linux use Python 3.11 and the corresponding venv executable where the pinned CPU wheels are available. Windows x64 and the Linux container are the intended targets.

### B. Full local browser deployment

Install Docker Desktop with Linux containers, Docker Compose v2 and Node.js 22 with npm/npx. Start Docker Desktop and wait until the engine is ready. Allow time and disk space for the first image downloads. Keep loopback ports 8510, 9091, 3001 and the Supabase development ports including 54321–54323 free of unrelated services. Run these commands from the clone after installing the runtime above.

~~~powershell
docker info --format '{{.ServerVersion}}'
docker compose version
node --version
npx --version
node tests/frontend_contract.cjs
py -3.11 deployment/start_final_demo.py
py -3.11 deployment/demo.py status
py -3.11 deployment/demo.py proof
~~~

The launcher provisions local Supabase, applies the migration on initial database creation, generates private settings, builds the app, restores the test registry, and checks three roles, denial of occupant access, inference, feedback, scraping, dashboards and learner heartbeat. It creates a test case. Existing nonempty databases must already have the migration. Keep the original state directory on repeat launches.

Open the generated **%LOCALAPPDATA%\AERIS-Final-Demo\Demo_Logins.txt privately**. Do not record or commit it. Sign in at [AERIS](http://127.0.0.1:8510/) as admin. In **Live input & prediction**, keep **Demonstration**, select **CoolingSeason**, choose **Upload or paste CSV**, load the cooling example and run the prediction. Leave independent verification unchecked. Compare the three saved outputs. In a separate browser profile sign in as technician and save an Unsure review without a confirmed class. In a third profile check the occupant's area summary. Ordinary tabs share cookies. Use the invalid file to verify rejection.

For regression tests after native installation, use a clean shell without custom AERIS settings. These tests use temporary ledgers and require permission to connect to localhost.

~~~powershell
$env:PYTHONPATH = (Resolve-Path src).Path
.\.venv\Scripts\python.exe -m unittest discover -s tests -p test_role_workspace.py
.\.venv\Scripts\python.exe -m unittest discover -s tests -p test_live_comparison.py
.\.venv\Scripts\python.exe -m unittest discover -s tests -p test_learning_lifecycle.py
~~~

## 4. Video demonstration

<!-- DEMO-START -->
[Watch the narrated AERIS demonstration](<videos/system_demo.mp4>). It covers startup, inference, feedback, backend evidence, monitoring and input rejection.

[Follow the demonstration step by step](videos/README.md).
<!-- DEMO-END -->

## 5. Deployment and maintenance

[Dockerfile](Dockerfile) builds the shared Python image from the repository root. [Base Compose](compose.yaml) and the [demo overlay](deployment/compose.final-demo.yaml) run the API/browser, asynchronous learner, Prometheus and Grafana alongside local Supabase Auth and PostgreSQL. The Python entry for the authenticated server is [deployment/serve.py](deployment/serve.py). Use the launcher so authentication and the database are configured first. Running plain Compose alone omits those steps.

The launcher uses the Supabase CLI on PATH or npx with supabase@3.4.0. It writes aeris.env, compose.env, a network override, generated credentials and a metrics token outside Git. It sets SUPABASE_URL, SUPABASE_PUBLISHABLE_KEY, AERIS_DATABASE_URL, AERIS_LOCAL_DEMO, AERIS_COOKIE_SECURE and AERIS_METRICS_TOKEN for local use. Compose supplies the read-only model path, writable adaptation path and Grafana password. No manual secret entry or hosted account is required. The optional [.env.example](.env.example) is a placeholder for separate configurations. Never expose the development stack to the internet.

Each prediction keeps its original model identity. The learner batches eight eligible additions or corrections, replays source examples and checks recall and macro F1 against both the parent and V0. Failed candidates stay in history. Test and genuine registries are separate. Unverified notes cannot train the model. See the [learning procedure](docs/ADAPTIVE_WORKFLOW_20261117.md).

~~~powershell
py -3.11 deployment/demo.py stop
py -3.11 deployment/demo.py start
~~~

These commands stop and start the four AERIS services while keeping volumes and Supabase. For a complete shutdown, stop AERIS first, then run the following from PowerShell. Restart with the full launcher to refresh addresses. Preserve local state, model files and database volumes. Avoid volume deletion.

~~~powershell
Push-Location "$env:LOCALAPPDATA\AERIS-Final-Demo"
npx --yes supabase@3.4.0 stop
Pop-Location
~~~

If startup fails, check Docker readiness, port conflicts, disk space and the original state directory. If a model fails integrity checks, use a clean clone and reinstall the trusted runtime. For a failed promotion, retain the current parent and investigate the saved job before retrying. The [deployment notes](documentation/README.md) distinguish historical SQLite instructions from the final stack.

## 6. Monitoring and metrics

Open [Prometheus targets](http://127.0.0.1:9091/targets) and [Grafana](http://127.0.0.1:3001/) after startup. Select the test cohort during replay. The [monitoring guide](monitoring/README.md) contains exact queries, threshold denominators, dashboards and responses. Investigate missing scrapes before interpreting empty panels. Check excessive review workload against staffing, inspect range shifts against units and weather, and stop relying on unsupported diagnoses if confirmed errors rise. A healthy service cannot establish model accuracy.

## 7. Project documentation

- [Completed AI System Project template, including the proposal and lifecycle record](documentation/AERIS_Lifecycle.docx)
- [Final IEEE report](documentation/AERIS_Final_Report.pdf)
- [Deployment changes and reproduction notes](documentation/README.md)
- [Dataset provenance, model packaging and reuse](artifacts/README.md)
- [Historical release notes](docs/RELEASE_HISTORY.md)

## 8. Version control and contributions

Harsha Muralidharan is the individual project developer. ChatGPT and Codex assisted with design discussion, code, tests, debugging, documentation and report preparation. Public dataset creators are credited in the artifact notes. The technician and occupant accounts are demonstration roles. Published reference labels stand in for inspections.

History preserves ingestion (ab54b63), hybrid experiments (8bdcbec), milestone implementation (961876a), integration (73a71af), a merge with main (e537ff8) and the role workspace (b0c0270). Work included the aeris-operator-model-20261117 branch. Review used diffs, saved experiment records, regression tests and rehearsal checks. This was individual review without an independent pull-request reviewer. For changes, branch from main, inspect the staged diff, repeat relevant tests, check artifacts for secrets and preserve failed experiment evidence. Use descriptive commits and fast-forward or merge without rewriting the semester history.

## 9. Layout choices and omissions

- Root Dockerfile, Compose and pinned [requirements](requirements.txt) share one build context. Duplicates under deployment or src would drift. Shared utilities live in src/aeris. The monitored configuration stays under deployment where Compose mounts it.
- Fitted models ship in a verified archive instead of src/models. It fits below GitHub's per-file limit. Large original datasets, unrelated checkpoints, secrets and local state remain excluded. Only necessary derived replay partitions and small public examples accompany the models.
- Kubernetes, hosted deployment, automated production promotion and a live building controller are outside this single-host research deployment. Releases are manually reviewed. No production CI/CD service is claimed.
- Historical scripts may require original downloads, older models or development hardware. The two supported entry paths above reproduce inference and the review workflow. Full historical retraining is a separate research task.

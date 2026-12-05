# AERIS project record

Start at the [root README](../README.md) for reproducible launch instructions.

| Document | What it establishes |
|---|---|
| [Completed semester project template](AERIS_Lifecycle.docx) | Proposal, requirements, stakeholders, HCI, risk register, data, models, tests, deployment and maintenance through the November 19 milestone |
| [Final report](AERIS_Final_Report.pdf) | IEEE synthesis, updated architecture, evidence, error analysis and remaining risks |
| [Role workspace](../docs/ROLE_WORKSPACE_20261128.md) | Authenticated roles, private PostgreSQL ledger, permissions and verification scope |
| [Learning evidence](../experiments/adaptive_lifecycle_20261117/) | Saved promotions, rejection, interrupted attempt, simulated review and assurance results |
| [Source and model credits](../artifacts/README.md) | Data releases, modifications, partitions and packaging |
| [Monitoring](../monitoring/README.md) | Live queries, dashboards and response thresholds |

The dated semester document preserves decisions at the time. Its SQLite deployment and older architecture labels are historical. The later local release adds Supabase Auth, PostgreSQL, administrator comparisons, technician review, occupant area views and December file upload. Figure 2 in the paper shows the earlier working interface and identifies its release. The current recording should show the authenticated workspace.

The November learning rehearsal used an isolated test registry. Source-only V0 is the genuine default. The 95% pseudo-label threshold, component checks and source-retention gates constrain promotion. A candidate cannot lose more than 0.02 source macro F1 or 0.05 recall in any class relative to its parent or V0. A rejected attempt lost normal recall despite gaining accuracy. These controls preserve auditability while leaving cross-building accuracy, independent escalation recall and final browser latency unresolved.

For local use keep the runtime on loopback. The launcher creates separate generated accounts, validates current membership, and restricts private tables. Never publish state directories, environment files, database dumps, raw logs containing credentials, or footage of login screens. Hosted deployment would require independent security, backup, usability and site validation.

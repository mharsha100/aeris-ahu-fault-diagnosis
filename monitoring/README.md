# Monitoring and response

The [scrape configuration](../deployment/prometheus.yml), [alert rules](../deployment/alerts.yml), [Grafana provisioning](../deployment/grafana/provisioning/) and [dashboard JSON](../deployment/grafana/dashboards/) are the files mounted by Compose. Keep edits there. The [launcher](../deployment/start_final_demo.py) provisions them. Prometheus scrapes the authenticated /metrics endpoint at app:8001 every five seconds. Dashboard refresh can add another ten seconds.

1. Open [targets](http://127.0.0.1:9091/targets). The aeris job should be UP.
2. In [Prometheus](http://127.0.0.1:9091/query), run **aeris_requests_total{cohort="test"}** in table view. Note the value. Submit a valid window. Wait for a scrape and execute again. Use the same cohort throughout.
3. In Grafana choose the last 15 minutes, test cohort and refresh. Open [operations](http://127.0.0.1:3001/d/aeris-operations), [feedback](http://127.0.0.1:3001/d/aeris-feedback) and [learning](http://127.0.0.1:3001/d/aeris-learning). Startup creates rehearsal traffic. A short idle interval can be empty.
4. Run **python deployment/demo.py proof** for the latest three demonstration cases and selected scrape values. The query omits credentials, identities and free text. It reads the local demonstration database only.

| Signal | Meaning and response |
|---|---|
| up{job="aeris"}, aeris_model_ready, aeris_app_up | Scrape, loaded model and application availability. Any zero for 15 s triggers investigation. Check the service, mount, integrity and token privately. Withhold diagnoses until ready. |
| aeris_requests_total, aeris_errors_total, aeris_blocked_total | Separate demand, service errors and blocked inputs. Check CSV structure first for rejected files. A browser-side rejection can happen before an API request exists. |
| aeris_inference_seconds_bucket | Service latency distribution. Investigate rising p95 under load. The five-second objective covers complete browser interactions and needs a separate timed test. |
| aeris_review_total | Review share above 80% of at least 20 eligible requests in five minutes for one minute triggers a workload investigation. Check capacity and unsupported contexts. |
| aeris_source_shift_fraction and aeris_shift_support | Above 20% with at least 20 recent observations for 30 s warrants checking units, seasons and sensor changes. Confirm actual degradation with reviewed outcomes. |
| aeris_predictions_with_feedback and aeris_verified_labels | Distinguish a response from eligible evidence. Inspect provenance and sample support before learning. Unsure is a valid review. |
| aeris_learning_worker_up | A zero for two minutes signals stalled learning. Check worker health and database connectivity. Keep the last approved model serving if healthy. |

For a regression, retain the failed job, suspend promotion, verify the previous complete bundle and its registry lineage, then check readiness and a known example. Back up the database together with the adaptation volume before changes. A full hosted recovery rehearsal remains outstanding. Never substitute test traffic for independently reviewed field labels.

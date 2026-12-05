"""Recording-safe controls for an already provisioned local demonstration."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time
from urllib.parse import urlencode
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
PROJECT = "aeris-final-demo"
STATE = Path(os.environ.get("LOCALAPPDATA", Path.home())) / "AERIS-Final-Demo"


def get(url):
    with urlopen(url, timeout=5) as response:
        return json.load(response)


def compose(*args):
    subprocess.run(["docker", "compose", "-p", PROJECT, "--env-file", STATE / "compose.env",
        "-f", ROOT / "compose.yaml", "-f", ROOT / "deployment/compose.final-demo.yaml",
        "-f", STATE / "compose.ready.json", "--profile", "admin-monitoring", *args], check=True)


def proof():
    # Allowlist only operational fields. Never print raw records or connection settings.
    sql = """
    SELECT left(p.id,8) AS case_id, p.model_version AS model, p.setting,
           p.result::json->>'class_name' AS suggestion,
           p.result::json->>'status' AS decision,
           json_array_length(c.body::json) AS stages,
           (f.prediction_id IS NOT NULL) AS reviewed
    FROM aeris_private.predictions p
    JOIN aeris_private.case_comparisons c ON c.prediction_id=p.id
    LEFT JOIN aeris_private.feedback f ON f.prediction_id=p.id
    WHERE p.cohort='test' ORDER BY p.created DESC LIMIT 3;
    """
    print("PostgreSQL | latest demonstration cases", flush=True)
    subprocess.run(["docker", "exec", "-i", "supabase_db_" + PROJECT, "psql", "-X",
                    "-U", "postgres", "-d", "postgres", "-v", "ON_ERROR_STOP=1"],
                   input=sql, text=True, check=True)
    print("Prometheus | latest scraped values")
    for q in ['up{job="aeris"}', 'aeris_model_ready', 'aeris_learning_worker_up',
              'aeris_requests_total{cohort="test"}', 'aeris_review_total{cohort="test"}',
              'aeris_predictions_with_feedback{cohort="test"}']:
        rows = get("http://127.0.0.1:9091/api/v1/query?" + urlencode({"query":q}))["data"]["result"]
        print(q, ", ".join(x["value"][1] for x in rows) or "no sample yet")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["pause-app","start","proof","stop","status"])
    action = parser.parse_args().action
    if action == "proof":
        proof()
    elif action == "pause-app":
        compose("stop","app")
    elif action == "stop":
        compose("stop")
    elif action == "status":
        compose("ps","--format","table {{.Service}}\t{{.Status}}")
    else:
        compose("start","app","learner","prometheus","grafana")
        for _ in range(60):
            try:
                if get("http://127.0.0.1:8510/healthz").get("status") == "up":
                    print("AERIS started at http://127.0.0.1:8510/")
                    return
            except OSError:
                pass
            time.sleep(2)
        raise SystemExit("Application did not become healthy. Check Docker Desktop privately.")


if __name__ == "__main__":
    main()

"""Exercise the same CSV and prediction path on the four public examples."""
import csv
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
cases = [("CoolingSeason", "normal"), ("CoolingSeason", "damper_fault"),
         ("CoolingSeason", "cooling_valve_fault"), ("HeatingSeason", "heating_valve_fault")]
files = sorted((ROOT / "samples").glob("*.csv"))
if len(files) != 5:
    raise SystemExit("Expected five example files.")
for path, (setting, expected) in zip(files, cases):
    output = subprocess.check_output([sys.executable, ROOT / "src/main.py", path, "--setting", setting], text=True)
    lines = [line.split() for line in output.splitlines() if line.startswith("V")]
    if [row[0] for row in lines] != ["V0","V1","V2"] or lines[-1][1] != expected:
        raise SystemExit("Unexpected result for " + path.name)
    print(path.name, lines[-1][1], flush=True)
bad = subprocess.run([sys.executable, ROOT / "src/main.py", files[-1]], capture_output=True, text=True)
if not bad.returncode or "15 data rows" not in bad.stderr:
    raise SystemExit("Invalid input did not produce the required validation error.")
print("Four valid comparisons and the 14-row rejection passed.")

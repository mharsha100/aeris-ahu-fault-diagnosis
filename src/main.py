"""Offline inference with the same fitted models as the authenticated demo."""
import argparse
import csv
from pathlib import Path
import numpy as np
from aeris.modeling import load_hybrid
from aeris.workflow import diagnose
from aeris.workspace import FEATURES

ROOT = Path(__file__).resolve().parents[1]
BUNDLES = ("boosted_v2_s42", "adaptive_test_v1_41511bc50554", "adaptive_test_v2_87a6cefdf52d")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--setting", default="Unknown")
    args = parser.parse_args()
    with args.csv.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.reader(f))
    if len(rows) != 16 or rows[0] != ["time_s", *FEATURES]:
        parser.error("Use the exact canonical header and 15 data rows.")
    try:
        a = np.asarray(rows[1:], dtype=float)
    except ValueError:
        parser.error("All rows must contain eleven numeric values.")
    if a.shape != (15, 11) or not np.isfinite(a).all() or not np.all(np.diff(a[:, 0]) == 60):
        parser.error("Expected finite values at one-minute intervals.")
    for i, bundle in enumerate(BUNDLES):
        folder = ROOT / "data/aeris_models" / bundle
        if not folder.is_dir():
            parser.error("Run python scripts/install_runtime.py first.")
        result = diagnose(load_hybrid(folder), a[:, 1:], setting=args.setting, timestamps=a[:, 0])
        if "class_id" not in result:
            parser.error(str(result))
        print(f"V{i}  {result['class_name']:22}  confidence {result['confidence']:.3f}  {result['status']}")
    print("Offline comparison only. No record saved or equipment action taken.")


if __name__ == "__main__":
    main()

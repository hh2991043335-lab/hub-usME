"""Evaluate threshold recalibration using AFQMC labels on a separate half only."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

from data import ROOT, SEED, json_write
from metrics import score_metrics, select_threshold


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, default=ROOT)
    args = parser.parse_args()
    results = args.artifacts / "results"
    scores = json.loads((results / "comparison.json").read_text(encoding="utf-8"))
    with (results / "transfer_scores.csv").open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    labels = np.array([int(row["label"]) for row in rows])
    calibration, held_out = train_test_split(np.arange(len(rows)), test_size=0.5,
                                              random_state=SEED, stratify=labels)
    report = {"seed": SEED, "calibration_rows":len(calibration), "held_out_rows":len(held_out),
              "calibration_lines":[int(rows[i]["source_line"]) for i in calibration],
              "held_out_lines":[int(rows[i]["source_line"]) for i in held_out],
              "methods":{}}
    for name in ("tfidf", "bi", "cross"):
        values = np.array([float(row[name]) for row in rows])
        original = scores["thresholds"][name]
        threshold = select_threshold(labels[calibration], values[calibration])
        report["methods"][name] = {
            "frozen":score_metrics(labels[held_out], values[held_out], original),
            "recalibrated":score_metrics(labels[held_out], values[held_out], threshold),
        }
        old, new = report["methods"][name].values()
        print(f"{name}: threshold {original:.6f} -> {threshold:.6f}, "
              f"held-out F1+ {old['positive_f1']:.4f} -> {new['positive_f1']:.4f}")
    json_write(results / "transfer_recalibration.json", report)


if __name__ == "__main__":
    main()

"""Performance monitoring with real labels.

    python -m churn_ml.performance --predictions logs/predictions.jsonl --labels labels.csv

PSI (monitor.py) shows that the inputs changed. Only labels show that the model became
worse. Send an `ids` list with each API request; the log keeps the id. When the real
outcome is known, give a CSV with the columns `id` and `label` (1 = positive).

Alert rule: the upper end of the 95% interval of the live ROC AUC is lower than
(test ROC AUC - gate.max_auc_drop). So a small or noisy sample does not cause an alert.
Exit code 1 = alert.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from churn_ml import metrics as M


def evaluate(pred: pd.DataFrame, labels: pd.DataFrame, bundle: dict, min_samples: int,
             n_boot: int = 1000, seed: int = 42) -> dict:
    pred = pred.dropna(subset=["id"]).drop_duplicates("id", keep="last")
    joined = pred.merge(labels[["id", "label"]].astype({"id": str}), on="id", how="inner")
    y, p = joined["label"].to_numpy().astype(int), joined["probability"].to_numpy()
    out = {"n_predictions": int(len(pred)), "n_with_label": int(len(joined))}
    if len(joined) < min_samples or len(np.unique(y)) < 2:
        return {**out, "status": "insufficient_data", "min_samples": min_samples}
    live = M.bootstrap_metrics(y, p, float(bundle["threshold"]), n_boot, 0.95, seed)
    reference = bundle["test_summary"]
    limit = reference["roc_auc"] - bundle["gate"]["max_auc_drop"]
    shadow = None
    if "shadow_probability" in joined and joined["shadow_probability"].notna().all():
        ps = joined["shadow_probability"].to_numpy()
        shadow = {   # shadow minus live, on the same rows. No decision threshold is used.
            "n": int(len(ps)),
            "score_correlation": float(np.corrcoef(p, ps)[0, 1]),
            "difference_shadow_minus_live": M.paired_bootstrap_difference(
                y, ps, p, n_boot, 0.95, seed),
        }
    return {
        **out,
        "shadow": shadow,
        "model_version": bundle["metadata"]["model_version"],
        "reference_test": {k: reference[k] for k in ("roc_auc", "log_loss", "ece", "recall")},
        "live": {k: live[k] for k in ("roc_auc", "log_loss", "ece", "precision", "recall")},
        "auc_alert_limit": limit,
        "status": "alert" if live["roc_auc"]["ci_high"] < limit else "ok",
    }


def read_log(path: str | Path) -> pd.DataFrame:
    rows = [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]
    return pd.DataFrame({"id": [r.get("id") for r in rows],
                         "probability": [r["probability"] for r in rows],
                         "shadow_probability": [r.get("shadow_probability") for r in rows],
                         }).astype({"id": object})


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Label-based performance monitor")
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--labels", required=True)
    parser.add_argument("--bundle", default="models/model_bundle.joblib")
    parser.add_argument("--output", default="reports/performance.json")
    args = parser.parse_args(argv)
    bundle = joblib.load(args.bundle)
    pred = read_log(args.predictions)
    pred["id"] = pred["id"].map(lambda v: None if v is None else str(v))
    report = evaluate(pred, pd.read_csv(args.labels), bundle,
                      bundle["monitoring"]["min_samples"])
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    return 1 if report["status"] == "alert" else 0


if __name__ == "__main__":
    sys.exit(main())

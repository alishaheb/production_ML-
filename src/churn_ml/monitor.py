"""Data and score drift with the Population Stability Index (PSI).

PSI = sum((actual - expected) * ln(actual / expected)) over bins.
The usual limits (0.1 = examine, 0.2 = alert) are industry rules of thumb. They have no
statistical basis. With no drift, PSI still has an expected value of approximately
(bins - 1) * (1/n_reference + 1/n_current), so small batches give false alerts. For this
reason the monitor refuses batches smaller than `monitoring.min_samples`.

Usage:
    python -m churn_ml.monitor --current new_batch.csv
    python -m churn_ml.monitor --current logs/predictions.jsonl
Exit code 1 = alert. Use this in a scheduled job.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from churn_ml.data import MISSING

OTHER = "__other__"
EPS = 1e-4


def numeric_reference(values: np.ndarray, bins: int) -> dict:
    finite = values[~np.isnan(values)]
    edges = np.unique(np.quantile(finite, np.linspace(0, 1, bins + 1)[1:-1]))
    return {"type": "numeric", "edges": edges.tolist(),
            "proportions": _numeric_props(values, edges).tolist()}


def _numeric_props(values: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Proportion per bin. The last bin is for missing values."""
    nan = np.isnan(values)
    counts = np.bincount(np.searchsorted(edges, values[~nan], side="right"),
                         minlength=len(edges) + 1)
    return np.append(counts, nan.sum()) / max(len(values), 1)


def categorical_reference(values: pd.Series) -> dict:
    props = values.value_counts(normalize=True)
    return {"type": "categorical", "proportions": {str(k): float(v) for k, v in props.items()}}


def build_reference(X: pd.DataFrame, scores: np.ndarray, numeric: list[str],
                    categorical: list[str], bins: int) -> dict:
    ref = {"n": int(len(X)), "features": {}}
    for col in numeric:
        ref["features"][col] = numeric_reference(X[col].to_numpy(dtype=float), bins)
    for col in categorical:
        ref["features"][col] = categorical_reference(X[col])
    ref["score"] = numeric_reference(np.asarray(scores, dtype=float), bins)
    return ref


def psi(expected: np.ndarray, actual: np.ndarray) -> float:
    e = np.clip(expected, EPS, None)
    a = np.clip(actual, EPS, None)
    return float(np.sum((a - e) * np.log(a / e)))


def feature_psi(spec: dict, values: pd.Series) -> float:
    if spec["type"] == "numeric":
        actual = _numeric_props(values.to_numpy(dtype=float), np.array(spec["edges"]))
        return psi(np.array(spec["proportions"]), actual)
    known = spec["proportions"]
    mapped = values.astype(str).where(values.astype(str).isin(list(known)), OTHER)
    actual = mapped.value_counts(normalize=True)
    keys = list(known) + [OTHER]
    return psi(np.array([known.get(k, 0.0) for k in keys]),
               np.array([float(actual.get(k, 0.0)) for k in keys]))


def drift_report(reference: dict, X: pd.DataFrame, scores: np.ndarray | None,
                 alert: float, min_samples: int) -> dict:
    n = len(X)
    if n < min_samples:
        return {"status": "insufficient_data", "n_current": n, "min_samples": min_samples}
    psis = {c: feature_psi(s, X[c]) for c, s in reference["features"].items()}
    report = {
        "n_reference": reference["n"],
        "n_current": n,
        "alert_threshold": alert,
        "feature_psi": dict(sorted(psis.items(), key=lambda kv: -kv[1])),
    }
    if scores is not None:
        report["score_psi"] = feature_psi(reference["score"], pd.Series(scores))
    all_values = list(psis.values()) + ([report["score_psi"]] if scores is not None else [])
    report["max_psi"] = max(all_values)
    report["drifted"] = [c for c, v in psis.items() if v > alert]
    report["status"] = "alert" if report["max_psi"] > alert else "ok"
    return report


def _read_current(path: Path) -> pd.DataFrame:
    if path.suffix == ".jsonl":
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        frame = pd.DataFrame([r["features"] for r in rows])
        frame["__score__"] = [r["probability"] for r in rows]
        return frame
    return pd.read_csv(path)


def main(argv: list[str] | None = None) -> int:
    from churn_ml.predict import Predictor

    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--current", required=True, help="CSV of new rows or API JSONL log")
    parser.add_argument("--bundle", default="models/model_bundle.joblib")
    parser.add_argument("--output", default="reports/drift.json")
    args = parser.parse_args(argv)

    predictor = Predictor.load(args.bundle)
    current = _read_current(Path(args.current))
    X = predictor.prepare(current)
    scores = (current["__score__"].to_numpy() if "__score__" in current
              else predictor.predict_proba(X))
    mon = predictor.bundle["monitoring"]
    report = drift_report(predictor.bundle["reference"], X, scores,
                          mon["psi_alert"], mon["min_samples"])
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    return 1 if report["status"] == "alert" else 0


__all__ = ["build_reference", "drift_report", "psi", "MISSING"]

if __name__ == "__main__":
    sys.exit(main())

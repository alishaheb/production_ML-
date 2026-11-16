"""Load the model bundle and score rows. The API and the batch job use this class.

Batch scoring:
    python -m churn_ml.predict --input rows.csv --output scored.csv [--explain]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from churn_ml.calibrate import platt_apply, prediction_sets
from churn_ml.config import DataConfig
from churn_ml.data import coerce_features
from churn_ml.explain import ShapExplainer, apply_groups


class Predictor:
    def __init__(self, bundle: dict):
        self.bundle = bundle
        self.pipeline = bundle["pipeline"]
        self.data_cfg = DataConfig.model_validate(bundle["data_config"])
        self.threshold = float(bundle["threshold"])
        self.metadata = bundle["metadata"]
        self.known_categories: dict[str, set[str]] = {
            c: set(spec["proportions"])
            for c, spec in bundle["reference"]["features"].items()
            if spec["type"] == "categorical"
        }
        cal = bundle.get("calibration") or {"a": 1.0, "b": 0.0}
        self.cal_a, self.cal_b = float(cal["a"]), float(cal["b"])
        self.qhat = bundle.get("conformal_qhat")
        self.groups = bundle.get("groups", {})
        self.explainer = ShapExplainer(
            self.pipeline,
            self.data_cfg.numeric_names,
            self.data_cfg.categorical,
            background_mean=bundle.get("background_mean"),
            scale=self.cal_a,
            shift=self.cal_b,
        )

    @classmethod
    def load(cls, path: str | Path) -> Predictor:
        # joblib uses pickle. Load bundles only from a location that you control.
        return cls(joblib.load(path))

    def prepare(self, df: pd.DataFrame) -> pd.DataFrame:
        return coerce_features(df, self.data_cfg)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return platt_apply(self.pipeline.predict_proba(X)[:, 1], self.cal_a, self.cal_b)

    def prediction_sets(self, probs: np.ndarray) -> list[list[int]]:
        """Conformal sets. [0, 1] = the model cannot exclude a class at the target coverage."""
        if self.qhat is None:
            return [[] for _ in probs]
        in0, in1 = prediction_sets(probs, self.qhat)
        return [[c for c, keep in ((0, a), (1, b)) if keep]
                for a, b in zip(in0, in1, strict=True)]

    def input_warnings(self, X: pd.DataFrame) -> list[list[str]]:
        """Per row: values that the model did not see in training, or out-of-range values."""
        out: list[list[str]] = [[] for _ in range(len(X))]
        for col, known in self.known_categories.items():
            for i, v in enumerate(X[col].tolist()):
                if v not in known:
                    out[i].append(f"{col}: unknown category '{v}' (model ignores it)")
        for col, spec in self.data_cfg.numeric.items():
            for i, v in enumerate(X[col].tolist()):
                if np.isnan(v):
                    out[i].append(f"{col}: missing")
                elif spec and (
                    (spec.min is not None and v < spec.min)
                    or (spec.max is not None and v > spec.max)
                ):
                    out[i].append(f"{col}: {v} is out of the permitted range")
        return out

    def explain(self, X: pd.DataFrame, grouped: bool = False) -> tuple[float, pd.DataFrame]:
        contrib = self.explainer.explain(X)
        if grouped:
            contrib = apply_groups(contrib, self.groups)
        return self.explainer.base_value, contrib


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Batch scoring")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--bundle", default="models/model_bundle.joblib")
    parser.add_argument("--explain", action="store_true", help="add SHAP columns (log-odds)")
    args = parser.parse_args(argv)

    predictor = Predictor.load(args.bundle)
    raw = pd.read_csv(args.input)
    X = predictor.prepare(raw)
    out = pd.DataFrame(index=raw.index)
    idc = predictor.data_cfg.id_column
    if idc and idc in raw:
        out[idc] = raw[idc]
    out["probability"] = predictor.predict_proba(X)
    out["prediction"] = (out["probability"] >= predictor.threshold).astype(int)
    out["model_version"] = predictor.metadata["model_version"]
    if args.explain:
        _, contrib = predictor.explain(X)
        out = out.join(contrib.add_prefix("shap_"))
    out.to_csv(args.output, index=False)
    print(f"Wrote {len(out)} rows to {args.output}")


if __name__ == "__main__":
    main()

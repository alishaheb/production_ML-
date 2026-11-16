"""Time-to-event model (Cox proportional hazards, ridge penalty).

    python -m churn_ml.survival

A classifier answers "will this customer leave?". A survival model answers "when?", and it
uses customers who have not left yet in the correct way (they are censored, not negative).

Config: survival.duration = time under observation; the event = the target.
survival.exclude = features that contain the duration (leakage).

Metric: concordance index (C-index) = probability that, of two comparable customers, the
model gives the higher risk to the one who leaves first. 0.5 = random, 1.0 = perfect.
The Cox model assumes proportional hazards. This module does not test that assumption.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sksurv.linear_model import CoxPHSurvivalAnalysis
from sksurv.metrics import concordance_index_censored
from sksurv.util import Surv

from churn_ml.config import Config, apply_overrides, load_config
from churn_ml.data import load_dataset, split_indices


def run(cfg: Config) -> dict:
    sv = cfg.survival
    if not sv.duration:
        raise ValueError("Set survival.duration in the config")
    X, y, raw = load_dataset(cfg)
    duration = np.maximum(   # 0 is not permitted
        pd.to_numeric(raw[sv.duration], errors="coerce").to_numpy(dtype=float), 0.5)
    drop = set(sv.exclude) | {sv.duration}
    numeric = [c for c in cfg.data.numeric_names if c not in drop]
    categorical = [c for c in cfg.data.categorical if c not in drop]
    tr, va, te = split_indices(y, cfg, raw)
    fit_idx = np.concatenate([tr, va])   # no threshold to tune, so validation rows also train

    prep = ColumnTransformer([
        ("num", Pipeline([("impute", SimpleImputer(strategy="median")),
                          ("scale", StandardScaler())]), numeric),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False, drop="first"),
         categorical),
    ])
    model = Pipeline([("prep", prep), ("cox", CoxPHSurvivalAnalysis(alpha=sv.alpha))])
    event = y.astype(bool)
    model.fit(X.iloc[fit_idx], Surv.from_arrays(event[fit_idx], duration[fit_idx]))

    risk = model.predict(X.iloc[te])
    e_te, d_te = event[te], duration[te]
    c_index = concordance_index_censored(e_te, d_te, risk)[0]
    rng = np.random.default_rng(cfg.seed)
    boots = []
    for _ in range(min(cfg.evaluation.n_bootstrap, 1000)):
        i = rng.integers(0, len(te), len(te))
        if e_te[i].any():
            boots.append(concordance_index_censored(e_te[i], d_te[i], risk[i])[0])
    lo, hi = np.percentile(boots, [(1 - cfg.evaluation.ci) / 2 * 100,
                                   (1 + cfg.evaluation.ci) / 2 * 100])

    # Mean predicted survival at each horizon, for risk thirds of the test set
    surv_fns = model.predict_survival_function(X.iloc[te])
    thirds = np.digitize(risk, np.quantile(risk, [1 / 3, 2 / 3]))
    horizons = {}
    for h in sv.horizons:
        s = np.array([fn(min(h, fn.domain[1])) for fn in surv_fns])
        horizons[str(h)] = {
            "mean_survival_all": float(s.mean()),
            "low_risk_third": float(s[thirds == 0].mean()),
            "middle_third": float(s[thirds == 1].mean()),
            "high_risk_third": float(s[thirds == 2].mean()),
        }
    names = model.named_steps["prep"].get_feature_names_out()
    coefs = sorted(zip(names, model.named_steps["cox"].coef_, strict=True),
                   key=lambda kv: -abs(kv[1]))
    return {
        "model": "Cox proportional hazards (ridge)",
        "duration_column": sv.duration,
        "excluded_features": sorted(drop),
        "n_fit": int(len(fit_idx)), "n_test": int(len(te)),
        "event_rate_test": float(e_te.mean()),
        "c_index": {"value": float(c_index), "ci_low": float(lo), "ci_high": float(hi)},
        "survival_at_horizon": horizons,
        "largest_hazard_ratios": [
            {"feature": str(n), "hazard_ratio": float(np.exp(c))} for n, c in coefs[:8]],
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Survival model")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    parser.add_argument("--output", default="reports/survival.json")
    args = parser.parse_args(argv)
    result = run(apply_overrides(load_config(args.config), args.set))
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

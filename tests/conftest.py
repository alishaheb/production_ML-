"""Synthetic data, so tests do not need the real dataset or the network."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from churn_ml.config import Config


def make_frame(n: int = 900, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    age = rng.uniform(18, 80, n)
    spend = rng.gamma(2.0, 30.0, n)
    plan = rng.choice(["basic", "plus", "pro"], n, p=[0.5, 0.3, 0.2])
    region = rng.choice(["north", "south"], n)
    logit = -1.0 + 0.04 * (age - 50) - 0.01 * (spend - 60) + 1.2 * (plan == "basic")
    y = rng.random(n) < 1 / (1 + np.exp(-logit))
    spend[rng.random(n) < 0.02] = np.nan
    months = np.maximum(rng.exponential(30 * np.exp(-0.5 * logit)), 1.0).round()
    return pd.DataFrame({
        "signup_date": pd.date_range("2024-01-01", periods=n, freq="D").astype(str),
        "months": months,
        "id": np.arange(n), "age": age, "spend": spend, "plan": plan, "region": region,
        "label": np.where(y, "yes", "no"),
    })


@pytest.fixture(scope="session")
def cfg(tmp_path_factory) -> Config:
    root = tmp_path_factory.mktemp("run")
    make_frame().to_csv(root / "data.csv", index=False)
    return Config.model_validate({
        "project": "test",
        "data": {
            "path": str(root / "data.csv"), "id_column": "id", "target": "label",
            "positive_label": "yes", "negative_label": "no",
            "numeric": {"age": {"min": 0, "max": 120}, "spend": {"min": 0}},
            "categorical": ["plan", "region"],
        },
        "search": {"cv_folds": 3, "lightgbm_iter": 2, "n_jobs": 1},
        "evaluation": {"n_bootstrap": 50, "slices": ["region"], "shap_sample": 100},
        "monitoring": {"min_samples": 100},
        "explain": {"groups": {"money": ["spend", "plan"]},
                    "actionable": {"plan": ["basic", "plus", "pro"]},
                    "interaction_sample": 60},
        "survival": {"duration": "months"},
        "tracking": {"enabled": False},
        "paths": {"models": str(root / "models"), "reports": str(root / "reports")},
    })


@pytest.fixture(scope="session", params=["logreg", "lightgbm"])
def trained(request, cfg, tmp_path_factory):
    """One full training run per model type. Returns (config, results, bundle path)."""
    from churn_ml.train import run

    root = tmp_path_factory.mktemp(request.param)
    c = cfg.model_copy(deep=True)
    c.selection.rule = request.param
    c.paths.models, c.paths.reports = str(root / "models"), str(root / "reports")
    return c, run(c), root / "models" / "model_bundle.joblib"


@pytest.fixture(scope="session")
def campaign(cfg, tmp_path_factory):
    """Simulated randomised campaign on the synthetic test data. The offer helps only
    customers on the basic plan; it has no effect on the others."""
    from churn_ml.uplift import run

    root = tmp_path_factory.mktemp("campaign")
    df = make_frame(6000, seed=4)
    rng = np.random.default_rng(4)
    churn = (df["label"] == "yes").to_numpy()
    prevent = np.where(df["plan"] == "basic", 0.6, 0.0)
    treated = rng.integers(0, 2, len(df))
    df["treated"] = treated
    df["churned"] = np.where(treated == 1, churn & (rng.random(len(df)) >= prevent),
                             churn).astype(int)
    df["true_effect"] = np.where(churn, prevent, 0.0)
    df.to_csv(root / "campaign.csv", index=False)
    c = cfg.model_copy(deep=True)
    c.uplift.path, c.uplift.true_effect_column = str(root / "campaign.csv"), "true_effect"
    c.business.value_retained, c.business.offer_cost = 100.0, 10.0
    c.evaluation.n_bootstrap = 100
    c.paths.models, c.paths.reports = str(root / "models"), str(root / "reports")
    return c, run(c), root / "models" / "uplift_bundle.joblib"

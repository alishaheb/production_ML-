"""Full training run on synthetic data, for each model type."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit

from churn_ml.models import SearchResult, select_champion
from churn_ml.monitor import drift_report
from churn_ml.predict import Predictor
from tests.conftest import make_frame


def test_training_writes_all_outputs(trained):
    cfg, results, bundle = trained
    reports = Path(cfg.paths.reports)
    assert bundle.exists()
    for name in ["metrics.json", "model_card.md", "roc_pr.png", "calibration.png",
                 "shap_importance.png", "shap_beeswarm.png"]:
        assert (reports / name).stat().st_size > 0
    assert json.loads((reports / "metrics.json").read_text())["champion"]["name"] \
        == cfg.selection.rule


def test_model_is_better_than_chance(trained):
    _, results, _ = trained
    champ = results["champion"]["name"]
    assert results["test"]["models"][champ]["roc_auc"]["ci_low"] > 0.5


def test_shap_local_accuracy(trained):
    """sigmoid(base + sum of SHAP) must be equal to the predicted probability."""
    _, _, bundle = trained
    predictor = Predictor.load(bundle)
    X = predictor.prepare(make_frame(200, seed=7))
    base, contrib = predictor.explain(X)
    assert list(contrib.columns) == predictor.data_cfg.features
    np.testing.assert_allclose(expit(base + contrib.sum(axis=1).to_numpy()),
                               predictor.predict_proba(X), atol=1e-6)


def test_shap_finds_the_real_signal(trained):
    """`region` has no effect in the synthetic data. It must not be the top feature."""
    _, results, _ = trained
    assert results["explainability"]["importance"][0]["feature"] != "region"
    assert results["explainability"]["max_additivity_error"] < 1e-6


def test_unknown_category_and_missing_value_give_warnings(trained):
    _, _, bundle = trained
    predictor = Predictor.load(bundle)
    X = predictor.prepare(pd.DataFrame([{"age": 40, "spend": None, "plan": "ultra",
                                         "region": "north"}]))
    assert 0 <= predictor.predict_proba(X)[0] <= 1
    text = " ".join(predictor.input_warnings(X)[0])
    assert "unknown category 'ultra'" in text and "spend: missing" in text


def test_drift_monitor(trained):
    _, _, bundle = trained
    predictor = Predictor.load(bundle)
    ref, mon = predictor.bundle["reference"], predictor.bundle["monitoring"]

    same = predictor.prepare(make_frame(900, seed=3))
    ok = drift_report(ref, same, predictor.predict_proba(same), 0.2, mon["min_samples"])
    assert ok["status"] == "ok"

    shifted = same.copy()
    shifted["age"] += 25
    shifted["plan"] = "pro"
    bad = drift_report(ref, shifted, predictor.predict_proba(shifted), 0.2, mon["min_samples"])
    assert bad["status"] == "alert" and {"age", "plan"} <= set(bad["drifted"])

    assert drift_report(ref, same.head(10), None, 0.2, mon["min_samples"])["status"] \
        == "insufficient_data"


def test_one_standard_error_rule():
    def r(name, mean, se):
        return SearchResult(name, None, {}, mean, se, 0.8)

    close = {"logreg": r("logreg", 0.415, 0.006), "lightgbm": r("lightgbm", 0.410, 0.006)}
    far = {"logreg": r("logreg", 0.450, 0.006), "lightgbm": r("lightgbm", 0.410, 0.006)}
    assert select_champion(close, "one_se")[0] == "logreg"
    assert select_champion(far, "one_se")[0] == "lightgbm"
    assert select_champion(close, "best")[0] == "lightgbm"
    assert select_champion(far, "logreg")[0] == "logreg"

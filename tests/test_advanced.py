"""Tests for the advanced parts: calibration, conformal sets, constraints, groups,
interactions, counterfactuals, time split, gate, survival, uplift, robustness."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit

from churn_ml.calibrate import (
    conformal_quantile,
    conformal_report,
    platt_apply,
    platt_fit,
    prediction_sets,
)
from churn_ml.config import apply_overrides
from churn_ml.counterfactual import find_counterfactuals
from churn_ml.data import DataValidationError, load_dataset, split_indices
from churn_ml.explain import apply_groups
from churn_ml.gate import compare
from churn_ml.performance import evaluate as evaluate_performance
from churn_ml.predict import Predictor
from tests.conftest import make_frame

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


# ---------- calibration and conformal sets ----------

def test_platt_repairs_overconfident_probabilities():
    rng = np.random.default_rng(0)
    true_p = rng.uniform(0.05, 0.95, 4000)
    y = (rng.random(4000) < true_p).astype(int)
    overconfident = expit(3 * np.log(true_p / (1 - true_p)))
    a, b = platt_fit(overconfident, y)
    assert a == pytest.approx(1 / 3, abs=0.05)
    assert np.abs(platt_apply(overconfident, a, b) - true_p).mean() < 0.03
    assert (platt_apply(overconfident, 1.0, 0.0) == overconfident).all()


def test_conformal_coverage_is_near_the_target():
    rng = np.random.default_rng(1)
    p = rng.uniform(0.02, 0.98, 6000)
    y = (rng.random(6000) < p).astype(int)
    qhat = conformal_quantile(p[:3000], y[:3000], alpha=0.1)
    rep = conformal_report(p[3000:], y[3000:], qhat)
    assert 0.88 <= rep["coverage"] <= 0.93
    assert rep["fraction_single_class"] + rep["fraction_both_classes"] \
        + rep["fraction_empty"] == pytest.approx(1.0)
    in0, in1 = prediction_sets(np.array([0.01, 0.5, 0.99]), 0.7)
    assert in0.tolist() == [True, True, False] and in1.tolist() == [False, True, True]


@pytest.fixture(scope="module")
def advanced(cfg, tmp_path_factory):
    """LightGBM + monotone constraint + Platt calibration."""
    from churn_ml.train import run

    root = tmp_path_factory.mktemp("advanced")
    c = apply_overrides(cfg, ["selection.rule=lightgbm", "calibration=sigmoid",
                              "model.monotone={age: 1}"])
    c.paths.models, c.paths.reports = str(root / "models"), str(root / "reports")
    return c, run(c), Predictor.load(root / "models" / "model_bundle.joblib")


def test_shap_stays_additive_after_calibration(advanced):
    _, results, predictor = advanced
    assert results["model_options"]["calibration"] == "sigmoid"
    assert predictor.cal_a != 1.0
    X = predictor.prepare(make_frame(150, seed=11))
    base, contrib = predictor.explain(X)
    np.testing.assert_allclose(expit(base + contrib.sum(axis=1).to_numpy()),
                               predictor.predict_proba(X), atol=1e-6)


def test_monotone_constraint_holds(advanced):
    _, _, predictor = advanced
    base = predictor.prepare(make_frame(40, seed=5))
    previous = None
    for age in (20, 35, 50, 65, 80):
        probs = predictor.predict_proba(base.assign(age=float(age)))
        if previous is not None:
            assert (probs >= previous - 1e-12).all()
        previous = probs


def test_monotone_on_a_categorical_feature_is_refused(cfg):
    from churn_ml.models import build_pipeline

    with pytest.raises(ValueError, match="numeric"):
        build_pipeline("lightgbm", apply_overrides(cfg, ["model.monotone={plan: 1}"]))


def test_conformal_and_profit_are_in_the_results(advanced):
    _, results, predictor = advanced
    cf = results["test"]["conformal"]
    assert 0.75 <= cf["coverage"] <= 1.0          # small test set: wide tolerance
    assert predictor.prediction_sets(np.array([0.0, 1.0])) == [[0], [1]]
    d = results["test"]["decision"]
    assert set(d["strategies"]) == {"configured_threshold", "profit_threshold", "offer_to_all"}
    assert len(d["curve"]["threshold"]) == 101


# ---------- explanations ----------

def test_groups_keep_the_total(advanced):
    _, _, predictor = advanced
    X = predictor.prepare(make_frame(30, seed=2))
    _, plain = predictor.explain(X)
    _, grouped = predictor.explain(X, grouped=True)
    assert set(grouped.columns) == {"age", "region", "money"}
    np.testing.assert_allclose(grouped.sum(axis=1), plain.sum(axis=1), atol=1e-9)
    np.testing.assert_allclose(grouped["money"], plain["spend"] + plain["plan"], atol=1e-9)
    assert apply_groups(plain, {}).equals(plain)


def test_interactions_tree_and_linear(advanced, trained):
    _, results, predictor = advanced
    X = predictor.prepare(make_frame(40, seed=2))
    inter = predictor.explainer.interactions(X)
    assert inter.shape == (4, 4)
    np.testing.assert_allclose(inter.to_numpy(), inter.to_numpy().T)
    assert results["explainability"]["interactions"]["top_pairs"]
    cfg_t, results_t, _ = trained
    if cfg_t.selection.rule == "logreg":
        assert results_t["explainability"]["interactions"] is None


def test_counterfactual_changes_only_actionable_features(advanced):
    _, _, predictor = advanced
    X = predictor.prepare(make_frame(300, seed=9))
    probs = predictor.predict_proba(X)
    found = 0
    for i in np.where((probs >= predictor.threshold) & (X["plan"] == "basic").to_numpy())[0][:20]:
        out = find_counterfactuals(predictor, X.iloc[[i]])
        for option in out["options"]:
            found += 1
            assert option["probability"] < predictor.threshold
            assert {c["feature"] for c in option["changes"]} <= {"plan"}
    assert found > 0
    low = X.iloc[[int(np.argmin(probs))]]
    assert find_counterfactuals(predictor, low)["options"] == []


# ---------- data ----------

def test_time_split_puts_the_newest_rows_in_test(cfg):
    c = apply_overrides(cfg, ["split.strategy=time", "split.time_column=signup_date"])
    _, y, raw = load_dataset(c)
    tr, va, te = split_indices(y, c, raw)
    dates = pd.to_datetime(raw["signup_date"])
    assert dates.iloc[tr].max() < dates.iloc[va].min() <= dates.iloc[va].max() \
        < dates.iloc[te].min()
    assert len(tr) + len(va) + len(te) == len(y)
    with pytest.raises(DataValidationError, match="time_column"):
        split_indices(y, apply_overrides(cfg, ["split.strategy=time"]), raw)


# ---------- gate, performance monitor ----------

def test_gate():
    gate = {"max_auc_drop": 0.01, "max_log_loss_increase": 0.01, "max_ece": 0.05}
    base = {"roc_auc": 0.85, "log_loss": 0.41, "ece": 0.02}
    assert compare({**base, "roc_auc": 0.845}, base, gate)["passed"]
    assert not compare({**base, "roc_auc": 0.83}, base, gate)["passed"]
    assert not compare({**base, "log_loss": 0.43}, base, gate)["passed"]
    assert not compare({**base, "ece": 0.08}, base, gate)["passed"]
    assert compare(base, None, gate)["passed"]          # first model: no baseline


def test_performance_monitor(advanced):
    _, _, predictor = advanced
    frame = make_frame(800, seed=21)
    probs = predictor.predict_proba(predictor.prepare(frame))
    pred = pd.DataFrame({"id": frame["id"].astype(str), "probability": probs})
    labels = pd.DataFrame({"id": frame["id"], "label": (frame["label"] == "yes").astype(int)})
    ok = evaluate_performance(pred, labels, predictor.bundle, 100, n_boot=100)
    assert ok["status"] == "ok" and ok["n_with_label"] == 800
    broken = evaluate_performance(pred.assign(probability=1 - probs), labels,
                                  predictor.bundle, 100, n_boot=100)
    assert broken["status"] == "alert"
    few = evaluate_performance(pred.head(20), labels, predictor.bundle, 100)
    assert few["status"] == "insufficient_data"


# ---------- survival, uplift, robustness ----------

def test_survival_model_is_better_than_random(cfg):
    from churn_ml.survival import run

    out = run(cfg)
    assert out["c_index"]["ci_low"] > 0.5
    h = out["survival_at_horizon"]["12.0"]
    assert h["low_risk_third"] > h["high_risk_third"]


def test_uplift_finds_the_simulated_effect(campaign):
    _, results, _ = campaign
    ev = results["evaluation"]
    assert ev["qini"]["uplift_model"]["ci_low"] > 0
    assert ev["correlation_with_true_effect"]["uplift_model"] > 0.3
    gains = ev["profit_gain_per_1000_vs_no_offers"]
    assert gains["uplift_profit_rule"]["value"] > gains["offer_to_all"]["value"]
    assert results["gate"]["passed"]


def test_uplift_shap_is_additive_and_finds_the_driver(campaign):
    from churn_ml.uplift import UpliftPredictor

    _, results, bundle = campaign
    predictor = UpliftPredictor.load(bundle)
    X = predictor.prepare(make_frame(120, seed=8))
    base, contrib = predictor.explain(X)
    decided = predictor.decide(X)
    np.testing.assert_allclose(base + contrib.sum(axis=1).to_numpy(), decided["benefit"],
                               atol=1e-5)
    assert (decided["offer"] == (decided["benefit"] * 100.0 > 10.0)).all()
    assert results["explainability"]["importance"][0]["feature"] == "plan"


def test_policy_value_and_gate():
    from churn_ml.uplift import gate, policy_value, qini_coefficient

    rng = np.random.default_rng(0)
    n = 40000
    segment = rng.integers(0, 2, n)                 # the offer helps only segment 1
    t = rng.integers(0, 2, n)
    good = (rng.random(n) < 0.5 + 0.3 * segment * t).astype(int)
    none, everyone = np.zeros(n, int), np.ones(n, int)
    v = {name: policy_value(pi, t, good, 100.0, 10.0, 0.5)
         for name, pi in {"none": none, "all": everyone, "segment": segment}.items()}
    assert v["none"] == pytest.approx(50.0, abs=1.5)
    assert v["all"] == pytest.approx(50.0 + 15.0 - 10.0, abs=1.5)
    assert v["segment"] == pytest.approx(50.0 + 15.0 - 5.0, abs=1.5)
    assert qini_coefficient(segment.astype(float), t, good) > 0.02
    assert abs(qini_coefficient(rng.random(n), t, good)) < 0.01
    bad = {"qini": {"uplift_model": {"ci_low": -0.1}},
           "profit_gain_per_1000_vs_no_offers": {"uplift_profit_rule": {"ci_low": 5.0}}}
    assert not gate(bad)["passed"]


def test_robustness_report(cfg):
    from churn_ml.robustness import run

    out = run(cfg, repeats=2, lightgbm_iter=2, shap_rows=80)
    assert sum(out["champion_counts"].values()) == 2
    for name in ("logreg", "lightgbm"):
        assert out["metrics"][name]["roc_auc"]["mean"] > 0.5
        assert -1 <= out["shap_stability"][name]["mean_pairwise_spearman"] <= 1
        assert {f["feature"] for f in out["shap_stability_grouped"][name]["features"]} \
            == {"age", "region", "money"}

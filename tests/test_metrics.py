import numpy as np

from churn_ml import metrics as M


def _sample(n=2000, seed=1):
    rng = np.random.default_rng(seed)
    p = rng.uniform(0.02, 0.98, n)
    return (rng.random(n) < p).astype(int), p


def test_confusion_counts():
    y = np.array([1, 1, 0, 0])
    p = np.array([0.9, 0.2, 0.8, 0.1])
    assert M.confusion(y, p, 0.5) == {"tp": 1, "fp": 1, "fn": 1, "tn": 1}


def test_ece_is_small_for_calibrated_and_large_for_bad_probabilities():
    y, p = _sample()
    assert M.expected_calibration_error(y, p) < 0.04
    assert M.expected_calibration_error(y, np.clip(p + 0.3, 0, 1)) > 0.15


def test_bootstrap_interval_contains_point_value():
    y, p = _sample(600)
    out = M.bootstrap_metrics(y, p, 0.5, n_boot=200, ci=0.95, seed=0)
    for m in out.values():
        assert m["ci_low"] <= m["value"] <= m["ci_high"]


def test_paired_difference_of_a_model_with_itself_is_zero():
    y, p = _sample(400)
    out = M.paired_bootstrap_difference(y, p, p, n_boot=50, ci=0.95, seed=0)
    assert all(v["value"] == v["ci_low"] == v["ci_high"] == 0 for v in out.values())


def test_min_cost_threshold_is_lower_when_false_negatives_cost_more():
    y, p = _sample()
    high_fn = M.choose_threshold(y, p, "min_cost", fn_cost=10, fp_cost=1)
    high_fp = M.choose_threshold(y, p, "min_cost", fn_cost=1, fp_cost=10)
    assert high_fn < high_fp

"""Probability calibration (Platt scaling) and split conformal prediction sets.

Platt scaling:  logit(p_calibrated) = a * logit(p_raw) + b
It is linear in log-odds, so SHAP values stay exactly additive after calibration:
multiply each SHAP value by a, and use a * base + b as the base value.
Isotonic calibration is not offered because it breaks this property.

Conformal sets: for a new row, the set of classes {0, 1} that we cannot exclude. If the
calibration rows and the new rows are exchangeable, the true class is in the set with
probability >= 1 - alpha ON AVERAGE (marginal coverage). There is no guarantee for one
customer or for one subgroup, and no guarantee after data drift.
"""

from __future__ import annotations

import numpy as np
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression

CLIP = 1e-12


def platt_fit(p_raw: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    z = logit(np.clip(p_raw, CLIP, 1 - CLIP)).reshape(-1, 1)
    lr = LogisticRegression(C=1e6, max_iter=1000).fit(z, y)
    return float(lr.coef_[0, 0]), float(lr.intercept_[0])


def platt_apply(p_raw: np.ndarray, a: float, b: float) -> np.ndarray:
    if a == 1.0 and b == 0.0:
        return np.asarray(p_raw, dtype=float)
    return expit(a * logit(np.clip(p_raw, CLIP, 1 - CLIP)) + b)


def conformal_quantile(p: np.ndarray, y: np.ndarray, alpha: float) -> float:
    """Split conformal threshold on the score s = 1 - p(true class)."""
    scores = np.where(y == 1, 1 - p, p)
    n = len(scores)
    level = min(np.ceil((n + 1) * (1 - alpha)) / n, 1.0)
    return float(np.quantile(scores, level, method="higher"))


def prediction_sets(p: np.ndarray, qhat: float) -> tuple[np.ndarray, np.ndarray]:
    """Return (class 0 is in the set, class 1 is in the set) for each row."""
    p = np.asarray(p, dtype=float)
    return p <= qhat, (1 - p) <= qhat


def conformal_report(p: np.ndarray, y: np.ndarray, qhat: float) -> dict[str, float]:
    in0, in1 = prediction_sets(p, qhat)
    covered = np.where(y == 1, in1, in0)
    size = in0.astype(int) + in1.astype(int)
    n = len(y)
    cov = float(covered.mean())
    half = 1.96 * np.sqrt(max(cov * (1 - cov), 1e-12) / n)
    return {
        "coverage": cov,
        "coverage_ci_low": float(max(cov - half, 0.0)),
        "coverage_ci_high": float(min(cov + half, 1.0)),
        "mean_set_size": float(size.mean()),
        "fraction_single_class": float((size == 1).mean()),
        "fraction_both_classes": float((size == 2).mean()),
        "fraction_empty": float((size == 0).mean()),
        "coverage_class_0": float(covered[y == 0].mean()),
        "coverage_class_1": float(covered[y == 1].mean()),
    }

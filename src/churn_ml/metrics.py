"""Metrics with bootstrap confidence intervals."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
)

EPS = 1e-12


def expected_calibration_error(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> float:
    """ECE with equal-mass bins. This estimator has a positive bias for small samples."""
    order = np.argsort(p, kind="stable")
    ece = 0.0
    for chunk in np.array_split(order, n_bins):
        if len(chunk):
            ece += len(chunk) / len(p) * abs(y[chunk].mean() - p[chunk].mean())
    return float(ece)


def confusion(y: np.ndarray, p: np.ndarray, threshold: float) -> dict[str, int]:
    pred = p >= threshold
    pos = y == 1
    return {
        "tp": int(np.sum(pred & pos)),
        "fp": int(np.sum(pred & ~pos)),
        "fn": int(np.sum(~pred & pos)),
        "tn": int(np.sum(~pred & ~pos)),
    }


def point_metrics(y: np.ndarray, p: np.ndarray, threshold: float) -> dict[str, float]:
    c = confusion(y, p, threshold)
    precision = c["tp"] / max(c["tp"] + c["fp"], 1)
    recall = c["tp"] / max(c["tp"] + c["fn"], 1)
    f1 = 2 * precision * recall / max(precision + recall, EPS)
    return {
        "roc_auc": float(roc_auc_score(y, p)),
        "pr_auc": float(average_precision_score(y, p)),
        "log_loss": float(log_loss(y, np.clip(p, 1e-7, 1 - 1e-7), labels=[0, 1])),
        "brier": float(brier_score_loss(y, p)),
        "ece": expected_calibration_error(y, p),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "accuracy": float((c["tp"] + c["tn"]) / len(y)),
    }


def _boot_indices(y: np.ndarray, n_boot: int, seed: int):
    rng = np.random.default_rng(seed)
    n = len(y)
    done = 0
    while done < n_boot:
        idx = rng.integers(0, n, n)
        if 0 < y[idx].sum() < n:  # both classes are necessary for AUC
            done += 1
            yield idx


def bootstrap_metrics(
    y: np.ndarray, p: np.ndarray, threshold: float, n_boot: int, ci: float, seed: int
) -> dict[str, dict[str, float]]:
    """Point estimate and percentile bootstrap interval for each metric.

    The interval shows sampling error of the test set only. It does not include the
    variance from the train/test split or from model training.
    """
    point = point_metrics(y, p, threshold)
    samples = [point_metrics(y[i], p[i], threshold) for i in _boot_indices(y, n_boot, seed)]
    lo_q, hi_q = (1 - ci) / 2 * 100, (1 + ci) / 2 * 100
    out = {}
    for name, value in point.items():
        vals = np.array([s[name] for s in samples])
        out[name] = {
            "value": value,
            "ci_low": float(np.percentile(vals, lo_q)),
            "ci_high": float(np.percentile(vals, hi_q)),
        }
    return out


def paired_bootstrap_difference(
    y: np.ndarray, p_a: np.ndarray, p_b: np.ndarray, n_boot: int, ci: float, seed: int
) -> dict[str, dict[str, float]]:
    """Difference (A minus B) on the same resamples. An interval that includes 0 means
    that this test set cannot separate the two models."""

    def diff(idx):
        ya, a, b = y[idx], p_a[idx], p_b[idx]
        return {
            "roc_auc": roc_auc_score(ya, a) - roc_auc_score(ya, b),
            "pr_auc": average_precision_score(ya, a) - average_precision_score(ya, b),
            "log_loss": log_loss(ya, np.clip(a, 1e-7, 1 - 1e-7), labels=[0, 1])
            - log_loss(ya, np.clip(b, 1e-7, 1 - 1e-7), labels=[0, 1]),
            "brier": brier_score_loss(ya, a) - brier_score_loss(ya, b),
        }

    point = diff(np.arange(len(y)))
    samples = [diff(i) for i in _boot_indices(y, n_boot, seed)]
    lo_q, hi_q = (1 - ci) / 2 * 100, (1 + ci) / 2 * 100
    return {
        k: {
            "value": float(v),
            "ci_low": float(np.percentile([s[k] for s in samples], lo_q)),
            "ci_high": float(np.percentile([s[k] for s in samples], hi_q)),
        }
        for k, v in point.items()
    }


def profit(c: dict[str, int], value: float, cost: float, success: float) -> float:
    """Profit of a retention offer to all predicted positives, under the stated assumptions:
    the offer keeps `success` of the real churners, and has no effect on other customers."""
    return c["tp"] * (success * value - cost) - c["fp"] * cost


def choose_threshold(
    y: np.ndarray, p: np.ndarray, policy: str, fn_cost: float = 1.0, fp_cost: float = 1.0,
    business: dict | None = None,
) -> float:
    """Select the decision threshold on VALIDATION data. Never call this on test data."""
    candidates = np.unique(np.round(p, 4))
    best_t, best_score = 0.5, -np.inf
    for t in candidates:
        c = confusion(y, p, t)
        if policy == "max_f1":
            score = 2 * c["tp"] / max(2 * c["tp"] + c["fp"] + c["fn"], 1)
        elif policy == "min_cost":
            score = -(fn_cost * c["fn"] + fp_cost * c["fp"])
        elif policy == "max_profit":
            score = profit(c, business["value_retained"], business["offer_cost"],
                           business["offer_success_rate"])
        else:
            raise ValueError(f"Unknown threshold policy: {policy}")
        if score > best_score:
            best_t, best_score = float(t), score
    return best_t

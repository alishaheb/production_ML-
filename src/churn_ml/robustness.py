"""Repeated runs: how much do the results and the SHAP rankings change?

    python -m churn_ml.robustness --repeats 10

Each repeat uses a new seed: a new train/validation/test split, a new hyperparameter
search, and a new model. The spread between repeats includes split variance and training
variance. One run with a bootstrap interval does not include them.

With split.strategy=time the split is fixed, so only the search and the model change.
"""

from __future__ import annotations

import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score

from churn_ml.config import Config, apply_overrides, load_config
from churn_ml.data import load_dataset, split_indices
from churn_ml.explain import ShapExplainer, apply_groups
from churn_ml.models import COMPLEXITY_ORDER, search, select_champion

METRICS = ("roc_auc", "pr_auc", "log_loss", "brier")


def _summary(values) -> dict[str, float]:
    v = np.asarray(values, dtype=float)
    return {"mean": float(v.mean()), "sd": float(v.std(ddof=1)) if len(v) > 1 else 0.0,
            "min": float(v.min()), "max": float(v.max())}


def _rank_stability(importances: list[pd.Series]) -> dict:
    """Importances = one Series per repeat (feature -> mean |SHAP|)."""
    table = pd.DataFrame(importances)
    ranks = table.rank(axis=1, ascending=False)
    rhos = [spearmanr(table.iloc[i], table.iloc[j]).statistic
            for i, j in combinations(range(len(table)), 2)]
    top = ranks.idxmin(axis=1).value_counts()
    order = ranks.mean().sort_values().index
    return {
        "mean_pairwise_spearman": float(np.mean(rhos)) if rhos else 1.0,
        "min_pairwise_spearman": float(np.min(rhos)) if rhos else 1.0,
        "top_feature_counts": {str(k): int(v) for k, v in top.items()},
        "features": [{"feature": f, "mean_rank": float(ranks[f].mean()),
                      "rank_min": int(ranks[f].min()), "rank_max": int(ranks[f].max()),
                      "mean_abs_shap": float(table[f].mean()),
                      "cv_percent": float(100 * table[f].std(ddof=1) / table[f].mean())}
                     for f in order],
    }


def run(cfg: Config, repeats: int, lightgbm_iter: int, shap_rows: int = 500) -> dict:
    X, y, raw = load_dataset(cfg)
    numeric, categorical = cfg.data.numeric_names, cfg.data.categorical
    scores = {n: {m: [] for m in METRICS} for n in COMPLEXITY_ORDER}
    shap_raw = {n: [] for n in COMPLEXITY_ORDER}
    shap_grouped = {n: [] for n in COMPLEXITY_ORDER}
    champions = []
    for r in range(repeats):
        c = cfg.model_copy(deep=True)
        c.seed = cfg.seed + 1 + r
        c.search.lightgbm_iter = lightgbm_iter
        tr, _, te = split_indices(y, c, raw)
        X_tr, X_te = X.iloc[tr], X.iloc[te]
        found = {n: search(n, X_tr, y[tr], c) for n in COMPLEXITY_ORDER}
        champions.append(select_champion(found, c.selection.rule)[0])
        for name, res in found.items():
            p = res.pipeline.predict_proba(X_te)[:, 1]
            scores[name]["roc_auc"].append(roc_auc_score(y[te], p))
            scores[name]["pr_auc"].append(average_precision_score(y[te], p))
            scores[name]["log_loss"].append(log_loss(y[te], p))
            scores[name]["brier"].append(brier_score_loss(y[te], p))
            mean = np.asarray(res.pipeline.named_steps["prep"].transform(X_tr), float).mean(0)
            contrib = ShapExplainer(res.pipeline, numeric, categorical, mean).explain(
                X_te.iloc[:shap_rows])
            shap_raw[name].append(contrib.abs().mean())
            shap_grouped[name].append(apply_groups(contrib, cfg.explain.groups).abs().mean())
        print(f"repeat {r + 1}/{repeats} done", flush=True)
    a, b = COMPLEXITY_ORDER[-1], COMPLEXITY_ORDER[0]
    diff = {m: np.array(scores[a][m]) - np.array(scores[b][m]) for m in METRICS}
    return {
        "repeats": repeats,
        "lightgbm_iter": lightgbm_iter,
        "split_strategy": cfg.split.strategy,
        "metrics": {n: {m: _summary(v) for m, v in ms.items()} for n, ms in scores.items()},
        f"difference_{a}_minus_{b}": {
            m: {**_summary(d), "fraction_positive": float((d > 0).mean())}
            for m, d in diff.items()},
        "champion_counts": {n: champions.count(n) for n in COMPLEXITY_ORDER},
        "shap_stability": {n: _rank_stability(shap_raw[n]) for n in COMPLEXITY_ORDER},
        "shap_stability_grouped": {n: _rank_stability(shap_grouped[n])
                                   for n in COMPLEXITY_ORDER},
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Repeated-run robustness")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--lightgbm-iter", type=int, default=10)
    parser.add_argument("--output", default="reports/robustness.json")
    args = parser.parse_args(argv)
    result = run(apply_overrides(load_config(args.config), args.set), args.repeats,
                 args.lightgbm_iter)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(result, indent=2))
    for name, ms in result["metrics"].items():
        print(name, {m: f"{v['mean']:.4f} (sd {v['sd']:.4f})" for m, v in ms.items()})
    print("champions:", result["champion_counts"])


if __name__ == "__main__":
    main()

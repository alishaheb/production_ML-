"""End-to-end training run.

    python -m churn_ml.train --config configs/config.yaml

Steps: validate data -> split -> search (CV on train) -> select champion -> threshold on
validation -> evaluate ONE time on test -> SHAP -> save bundle, reports, MLflow run.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
from datetime import UTC, datetime
from pathlib import Path

import joblib
import numpy as np
from scipy.special import logit
from scipy.stats import spearmanr
from sklearn.inspection import permutation_importance
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss

from churn_ml import metrics as M
from churn_ml import report
from churn_ml.calibrate import conformal_quantile, conformal_report, platt_apply, platt_fit
from churn_ml.config import Config, apply_overrides, load_config
from churn_ml.data import load_dataset, sha256_of, split_indices
from churn_ml.explain import ShapExplainer, apply_groups
from churn_ml.models import COMPLEXITY_ORDER, search, select_champion
from churn_ml.monitor import build_reference


def _git_commit() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                              text=True, check=True, timeout=5).stdout.strip()
    except Exception:
        return None


def _versions() -> dict[str, str]:
    import lightgbm
    import pandas
    import shap
    import sklearn

    return {"python": platform.python_version(), "numpy": np.__version__,
            "pandas": pandas.__version__, "scikit-learn": sklearn.__version__,
            "lightgbm": lightgbm.__version__, "shap": shap.__version__}


def profit_report(y, p, thresholds: dict[str, float], biz: dict, n_boot: int, ci: float,
                  seed: int) -> dict:
    """Profit per 1,000 customers for each targeting strategy, under the business ASSUMPTIONS."""
    args = (biz["value_retained"], biz["offer_cost"], biz["offer_success_rate"])

    def per_1000(idx, t):
        return M.profit(M.confusion(y[idx], p[idx], t), *args) / len(idx) * 1000

    everything = np.arange(len(y))
    resamples = list(M._boot_indices(y, n_boot, seed))
    lo_q, hi_q = (1 - ci) / 2 * 100, (1 + ci) / 2 * 100
    strategies = {}
    for name, t in {**thresholds, "offer_to_all": 0.0}.items():
        vals = [per_1000(i, t) for i in resamples]
        c = M.confusion(y, p, t)
        strategies[name] = {
            "threshold": t, "value": per_1000(everything, t),
            "ci_low": float(np.percentile(vals, lo_q)),
            "ci_high": float(np.percentile(vals, hi_q)),
            "fraction_targeted": (c["tp"] + c["fp"]) / len(y),
        }
    grid = np.round(np.arange(0.0, 1.0001, 0.01), 2)
    return {
        "assumptions": biz,
        "break_even_probability": biz["offer_cost"]
        / (biz["offer_success_rate"] * biz["value_retained"]),
        "strategies": strategies,
        "curve": {"threshold": grid.tolist(),
                  "profit_per_1000": [per_1000(everything, t) for t in grid]},
    }


def run(cfg: Config) -> dict:
    models_dir, reports_dir = Path(cfg.paths.models), Path(cfg.paths.reports)
    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    ev = cfg.evaluation
    biz = cfg.business.model_dump()

    # 1. Data
    X, y, raw = load_dataset(cfg)
    tr, va, te = split_indices(y, cfg, raw)
    X_tr, X_va, X_te = X.iloc[tr], X.iloc[va], X.iloc[te]
    y_tr, y_va, y_te = y[tr], y[va], y[te]

    # 2. Search and selection (training rows only)
    found = {name: search(name, X_tr, y_tr, cfg) for name in COMPLEXITY_ORDER}
    champion, reason = select_champion(found, cfg.selection.rule)
    pipe = found[champion].pipeline

    # 3. Calibration, threshold, conformal quantile (validation rows only)
    raw_va = {n: r.pipeline.predict_proba(X_va)[:, 1] for n, r in found.items()}
    raw_te = {n: r.pipeline.predict_proba(X_te)[:, 1] for n, r in found.items()}
    cal = {n: (platt_fit(raw_va[n], y_va) if cfg.calibration == "sigmoid" else (1.0, 0.0))
           for n in found}
    p_va = {n: platt_apply(raw_va[n], *cal[n]) for n in found}
    p_te = {n: platt_apply(raw_te[n], *cal[n]) for n in found}
    cal_a, cal_b = cal[champion]
    threshold = M.choose_threshold(y_va, p_va[champion], cfg.threshold.policy,
                                   cfg.threshold.fn_cost, cfg.threshold.fp_cost, biz)
    profit_threshold = M.choose_threshold(y_va, p_va[champion], "max_profit", business=biz)
    qhat = conformal_quantile(p_va[champion], y_va, cfg.conformal.alpha)

    # 4. Test evaluation
    test_models = {name: M.bootstrap_metrics(y_te, p, threshold, ev.n_bootstrap, ev.ci, cfg.seed)
                   for name, p in p_te.items()}
    paired = {
        f"{champion} minus {other}": M.paired_bootstrap_difference(
            y_te, p_te[champion], p_te[other], ev.n_bootstrap, ev.ci, cfg.seed)
        for other in p_te if other != champion
    }
    prev = np.full(len(y_te), y_tr.mean())
    slices = []
    for feature in ev.slices:
        for value in sorted(X_te[feature].unique(), key=str):
            mask = (X_te[feature] == value).to_numpy()
            if mask.sum() < 50 or len(np.unique(y_te[mask])) < 2:
                continue
            m = M.bootstrap_metrics(y_te[mask], p_te[champion][mask], threshold,
                                    min(ev.n_bootstrap, 1000), ev.ci, cfg.seed)
            slices.append({"feature": feature, "value": str(value), "n": int(mask.sum()),
                           "positive_rate": float(y_te[mask].mean()),
                           "roc_auc": m["roc_auc"], "recall": m["recall"]})
    decision = profit_report(
        y_te, p_te[champion],
        {"configured_threshold": threshold, "profit_threshold": profit_threshold},
        biz, min(ev.n_bootstrap, 1000), ev.ci, cfg.seed)
    conformal = {"alpha": cfg.conformal.alpha, "qhat": qhat,
                 **conformal_report(p_te[champion], y_te, qhat)}

    # 5. SHAP on test rows + cross-check with permutation importance
    background_mean = np.asarray(pipe.named_steps["prep"].transform(X_tr), dtype=float).mean(0)
    explainer = ShapExplainer(pipe, cfg.data.numeric_names, cfg.data.categorical,
                              background_mean, scale=cal_a, shift=cal_b)
    X_sh = X_te.iloc[: ev.shap_sample]
    Z, encoded_values = explainer.encoded(X_sh)
    contrib = explainer.explain(X_sh)
    additivity = np.abs(
        logit(np.clip(p_te[champion][: len(X_sh)], 1e-12, 1 - 1e-12))
        - (explainer.base_value + contrib.sum(axis=1).to_numpy())
    ).max()
    shap_importance = contrib.abs().mean()
    perm = permutation_importance(pipe, X_te, y_te, scoring="neg_log_loss", n_repeats=10,
                                  random_state=cfg.seed, n_jobs=cfg.search.n_jobs)
    perm_importance = dict(zip(X_te.columns, perm.importances_mean, strict=True))
    rho = spearmanr(shap_importance.to_numpy(),
                    [perm_importance[c] for c in shap_importance.index]).statistic
    importance = [
        {"feature": f, "mean_abs_shap": float(v),
         "permutation_importance": float(perm_importance[f])}
        for f, v in shap_importance.sort_values(ascending=False).items()
    ]
    grouped_importance = [
        {"feature": f, "mean_abs_shap": float(v)}
        for f, v in apply_groups(contrib, cfg.explain.groups).abs().mean()
        .sort_values(ascending=False).items()
    ]
    inter = explainer.interactions(X_sh.iloc[: cfg.explain.interaction_sample])
    interactions = None
    if inter is not None:
        names = list(inter.index)
        pairs = [(float(inter.loc[a, b]), a, b)
                 for i, a in enumerate(names) for b in names[i + 1:]]
        interactions = {
            "n_rows": int(min(len(X_sh), cfg.explain.interaction_sample)),
            "total_main_effect": float(np.trace(inter.to_numpy())),
            "total_interaction": float(sum(v for v, _, _ in pairs)),
            "top_pairs": [{"features": [a, b], "mean_abs_interaction": v}
                          for v, a, b in sorted(pairs, reverse=True)[:10]],
        }

    # 6. Metadata, bundle, reports
    data_sha = sha256_of(cfg.data.path)
    trained_at = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    fingerprint = hashlib.sha256(
        (data_sha + cfg.model_dump_json() + champion).encode()).hexdigest()[:8]
    metadata = {
        "model_version": f"{cfg.project}-{trained_at[:10].replace('-', '')}-{fingerprint}",
        "trained_at": trained_at,
        "champion": champion,
        "git_commit": _git_commit(),
        "data_sha256": data_sha,
        "versions": _versions(),
    }
    results = {
        "project": cfg.project,
        "seed": cfg.seed,
        "metadata": metadata,
        "data": {"n_rows": int(len(y)), "positive_rate": float(y.mean()), "sha256": data_sha,
                 "n_train": int(len(tr)), "n_val": int(len(va)), "n_test": int(len(te)),
                 "split_strategy": cfg.split.strategy},
        "candidates": {
            n: {"best_params": r.best_params, "cv_log_loss_mean": r.cv_log_loss_mean,
                "cv_log_loss_se": r.cv_log_loss_se, "cv_roc_auc_mean": r.cv_roc_auc_mean}
            for n, r in found.items()
        },
        "champion": {"name": champion, "reason": reason},
        "model_options": {"monotone": cfg.model.monotone, "calibration": cfg.calibration,
                          "platt_a": cal_a, "platt_b": cal_b},
        "threshold": {"value": threshold, "policy": cfg.threshold.policy},
        "evaluation": {"n_bootstrap": ev.n_bootstrap, "ci": ev.ci},
        "test": {
            "models": test_models,
            "paired_difference": paired,
            "prevalence_baseline": {
                "pr_auc": float(average_precision_score(y_te, prev)),
                "log_loss": float(log_loss(y_te, prev, labels=[0, 1])),
                "brier": float(brier_score_loss(y_te, prev)),
            },
            "confusion_at_threshold": M.confusion(y_te, p_te[champion], threshold),
            "slices": slices,
            "conformal": conformal,
            "decision": decision,
        },
        "explainability": {
            "explainer": ("TreeExplainer (tree_path_dependent)" if explainer.kind == "tree"
                          else "LinearExplainer (background = training mean)"),
            "n_rows": int(len(X_sh)),
            "base_value_log_odds": explainer.base_value,
            "max_additivity_error": float(additivity),
            "spearman_vs_permutation": float(rho),
            "importance": importance,
            "grouped_importance": grouped_importance,
            "interactions": interactions,
        },
    }
    test_summary = {k: v["value"] for k, v in test_models[champion].items()}
    bundle = {
        "pipeline": pipe,
        "threshold": threshold,
        "calibration": {"a": cal_a, "b": cal_b},
        "conformal_qhat": qhat,
        "conformal_alpha": cfg.conformal.alpha,
        "groups": cfg.explain.groups,
        "actionable": cfg.explain.actionable,
        "gate": cfg.gate.model_dump(),
        "background_mean": background_mean,
        "data_config": cfg.data.model_dump(),
        "monitoring": cfg.monitoring.model_dump(),
        "reference": build_reference(X_tr, p_va[champion], cfg.data.numeric_names,
                                     cfg.data.categorical, cfg.monitoring.psi_bins),
        "metadata": metadata,
        "test_summary": test_summary,
    }
    bundle_path = models_dir / "model_bundle.joblib"
    joblib.dump(bundle, bundle_path)

    (reports_dir / "metrics.json").write_text(json.dumps(results, indent=2))
    ordered = {champion: p_te[champion], **{n: p for n, p in p_te.items() if n != champion}}
    report.plot_roc_pr(y_te, ordered, reports_dir / "roc_pr.png")
    report.plot_calibration(y_te, ordered, reports_dir / "calibration.png")
    report.plot_shap_importance(shap_importance, reports_dir / "shap_importance.png", champion)
    report.plot_shap_beeswarm(encoded_values, Z, explainer.encoded_names,
                              reports_dir / "shap_beeswarm.png")
    report.plot_profit(decision, reports_dir / "profit_curve.png")
    report.write_model_card(results, reports_dir / "model_card.md")

    if cfg.tracking.enabled:
        from churn_ml.registry import log_run

        log_run(cfg, results, pipe, X_tr, reports_dir, bundle_path)
    return results


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train, evaluate, explain")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                        help="override a config value, e.g. --set selection.rule=lightgbm")
    parser.add_argument("--tag", help="suffix for the models and reports directories")
    args = parser.parse_args(argv)
    cfg = apply_overrides(load_config(args.config), args.set)
    if args.tag:
        cfg.paths.models += f"_{args.tag}"
        cfg.paths.reports += f"_{args.tag}"
    results = run(cfg)
    champ = results["champion"]["name"]
    m = results["test"]["models"][champ]
    print(f"Champion: {champ} ({results['champion']['reason']})")
    print(f"Test ROC AUC {m['roc_auc']['value']:.4f} "
          f"[{m['roc_auc']['ci_low']:.4f}, {m['roc_auc']['ci_high']:.4f}]")
    print(f"Reports: {Path(cfg.paths.reports).resolve()}")


if __name__ == "__main__":
    main()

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
from churn_ml.config import Config, load_config
from churn_ml.data import load_dataset, sha256_of, split_indices
from churn_ml.explain import ShapExplainer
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


def run(cfg: Config) -> dict:
    models_dir, reports_dir = Path(cfg.paths.models), Path(cfg.paths.reports)
    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    ev = cfg.evaluation

    # 1. Data
    X, y, _ = load_dataset(cfg)
    tr, va, te = split_indices(y, cfg)
    X_tr, X_va, X_te = X.iloc[tr], X.iloc[va], X.iloc[te]
    y_tr, y_va, y_te = y[tr], y[va], y[te]

    # 2. Search and selection (training rows only)
    found = {name: search(name, X_tr, y_tr, cfg) for name in COMPLEXITY_ORDER}
    champion, reason = select_champion(found, cfg.selection.rule)
    pipe = found[champion].pipeline

    # 3. Threshold (validation rows only)
    p_va = pipe.predict_proba(X_va)[:, 1]
    threshold = M.choose_threshold(y_va, p_va, cfg.threshold.policy,
                                   cfg.threshold.fn_cost, cfg.threshold.fp_cost)

    # 4. Test evaluation
    p_te = {name: r.pipeline.predict_proba(X_te)[:, 1] for name, r in found.items()}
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

    # 5. SHAP on test rows + cross-check with permutation importance
    background_mean = np.asarray(pipe.named_steps["prep"].transform(X_tr), dtype=float).mean(0)
    explainer = ShapExplainer(pipe, cfg.data.numeric_names, cfg.data.categorical,
                              background_mean)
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
                 "n_train": int(len(tr)), "n_val": int(len(va)), "n_test": int(len(te))},
        "candidates": {
            n: {"best_params": r.best_params, "cv_log_loss_mean": r.cv_log_loss_mean,
                "cv_log_loss_se": r.cv_log_loss_se, "cv_roc_auc_mean": r.cv_roc_auc_mean}
            for n, r in found.items()
        },
        "champion": {"name": champion, "reason": reason},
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
        },
        "explainability": {
            "explainer": ("TreeExplainer (tree_path_dependent)" if explainer.kind == "tree"
                          else "LinearExplainer (background = training mean)"),
            "n_rows": int(len(X_sh)),
            "base_value_log_odds": explainer.base_value,
            "max_additivity_error": float(additivity),
            "spearman_vs_permutation": float(rho),
            "importance": importance,
        },
    }
    bundle = {
        "pipeline": pipe,
        "threshold": threshold,
        "background_mean": background_mean,
        "data_config": cfg.data.model_dump(),
        "monitoring": cfg.monitoring.model_dump(),
        "reference": build_reference(X_tr, p_va, cfg.data.numeric_names, cfg.data.categorical,
                                     cfg.monitoring.psi_bins),
        "metadata": metadata,
        "test_summary": {k: v["value"] for k, v in test_models[champion].items()},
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
    report.write_model_card(results, reports_dir / "model_card.md")

    if cfg.tracking.enabled:
        _log_to_mlflow(cfg, results, pipe, X_tr, reports_dir, bundle_path)
    return results


def _log_to_mlflow(cfg, results, pipe, X_tr, reports_dir, bundle_path):
    import mlflow
    from mlflow.models import infer_signature

    mlflow.set_tracking_uri(cfg.tracking.uri)
    mlflow.set_experiment(cfg.tracking.experiment)
    champion = results["champion"]["name"]
    with mlflow.start_run(run_name=results["metadata"]["model_version"]):
        mlflow.set_tags({"champion": champion, "data_sha256": results["data"]["sha256"],
                         "selection_rule": cfg.selection.rule})
        mlflow.log_params({"seed": cfg.seed, "threshold": results["threshold"]["value"],
                           **{f"{champion}.{k}": v for k, v in
                              results["candidates"][champion]["best_params"].items()}})
        for name, c in results["candidates"].items():
            mlflow.log_metric(f"cv_log_loss.{name}", c["cv_log_loss_mean"])
            mlflow.log_metric(f"cv_roc_auc.{name}", c["cv_roc_auc_mean"])
        for name, m in results["test"]["models"].items():
            for metric, v in m.items():
                mlflow.log_metric(f"test_{metric}.{name}", v["value"])
        mlflow.log_artifacts(str(reports_dir), artifact_path="reports")
        mlflow.log_artifact(str(bundle_path), artifact_path="bundle")
        sample = X_tr.head(5)
        mlflow.sklearn.log_model(
            pipe, name="model", input_example=sample,
            # The default "skops" format refuses LightGBM types. This is a pickle format:
            # load the model only from a tracking store that you control.
            serialization_format=mlflow.sklearn.SERIALIZATION_FORMAT_CLOUDPICKLE,
            signature=infer_signature(sample, pipe.predict_proba(sample)[:, 1]),
        )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train, evaluate, explain")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--champion", help="force a model (logreg / lightgbm)")
    parser.add_argument("--tag", help="suffix for the models and reports directories")
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    if args.champion:
        cfg.selection.rule = args.champion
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

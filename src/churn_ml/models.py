"""Candidate models, hyperparameter search, and champion selection."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from lightgbm import LGBMClassifier
from scipy.stats import loguniform, randint, uniform
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from churn_ml.config import Config

# Order = complexity order for the one-standard-error rule (simplest first).
COMPLEXITY_ORDER = ["logreg", "lightgbm"]


class PaddedLGBMClassifier(LGBMClassifier):
    """LightGBM needs one monotone constraint per encoded column. The number of one-hot
    columns is known only at fit time. Numeric columns come first, so we add zeros (no
    constraint) for the one-hot columns."""

    def fit(self, X, y, **kwargs):
        mc = self.monotone_constraints
        if mc is not None and len(mc) < X.shape[1]:
            self.set_params(monotone_constraints=list(mc) + [0] * (X.shape[1] - len(mc)))
        return super().fit(X, y, **kwargs)


def _one_hot() -> OneHotEncoder:
    return OneHotEncoder(handle_unknown="ignore", sparse_output=False)


def build_pipeline(name: str, cfg: Config) -> Pipeline:
    numeric, categorical = cfg.data.numeric_names, cfg.data.categorical
    if name == "logreg":
        num = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
        model = LogisticRegression(max_iter=5000)
    elif name == "lightgbm":
        num = "passthrough"  # LightGBM uses NaN as it is
        unknown = set(cfg.model.monotone) - set(numeric)
        if unknown:
            raise ValueError(f"model.monotone accepts numeric features only: {sorted(unknown)}")
        constraints = [cfg.model.monotone.get(c, 0) for c in numeric]
        model = PaddedLGBMClassifier(
            monotone_constraints=constraints if any(constraints) else None,
            objective="binary",
            random_state=cfg.seed,
            n_jobs=1,
            deterministic=True,
            force_row_wise=True,
            subsample_freq=1,
            verbose=-1,
        )
    else:
        raise ValueError(f"Unknown model: {name}")
    prep = ColumnTransformer(
        [("num", num, numeric), ("cat", _one_hot(), categorical)],
        remainder="drop",
        sparse_threshold=0.0,
    )
    return Pipeline([("prep", prep), ("model", model)])


@dataclass
class SearchResult:
    name: str
    pipeline: Pipeline          # best configuration, fitted again on all training rows
    best_params: dict
    cv_log_loss_mean: float
    cv_log_loss_se: float
    cv_roc_auc_mean: float


def search(name: str, X, y, cfg: Config) -> SearchResult:
    cv = StratifiedKFold(n_splits=cfg.search.cv_folds, shuffle=True, random_state=cfg.seed)
    common = dict(
        scoring={"nll": "neg_log_loss", "auc": "roc_auc"},
        refit="nll",
        cv=cv,
        n_jobs=cfg.search.n_jobs,
    )
    pipe = build_pipeline(name, cfg)
    if name == "logreg":
        sr = GridSearchCV(pipe, {"model__C": list(np.logspace(-3, 2, 11))}, **common)
    else:
        space = {
            "model__n_estimators": randint(100, 800),
            "model__learning_rate": loguniform(0.01, 0.2),
            "model__num_leaves": randint(4, 48),
            "model__min_child_samples": randint(10, 120),
            "model__subsample": uniform(0.6, 0.4),
            "model__colsample_bytree": uniform(0.5, 0.5),
            "model__reg_lambda": loguniform(1e-2, 30),
        }
        sr = RandomizedSearchCV(
            pipe, space, n_iter=cfg.search.lightgbm_iter, random_state=cfg.seed, **common
        )
    sr.fit(X, y)
    i = sr.best_index_
    return SearchResult(
        name=name,
        pipeline=sr.best_estimator_,
        best_params={k.replace("model__", ""): _py(v) for k, v in sr.best_params_.items()},
        cv_log_loss_mean=float(-sr.cv_results_["mean_test_nll"][i]),
        cv_log_loss_se=float(sr.cv_results_["std_test_nll"][i] / np.sqrt(cfg.search.cv_folds)),
        cv_roc_auc_mean=float(sr.cv_results_["mean_test_auc"][i]),
    )


def _py(v):
    return v.item() if hasattr(v, "item") else v


def select_champion(results: dict[str, SearchResult], rule: str) -> tuple[str, str]:
    """Return (champion name, reason). Selection uses cross-validation only, not test data.

    The fold standard error is a heuristic: folds share training rows, so it is too small.
    """
    if rule in results:
        return rule, f"forced by config (selection.rule={rule})"
    best = min(results.values(), key=lambda r: r.cv_log_loss_mean)
    if rule == "best":
        return best.name, "lowest cross-validated log loss"
    if rule == "one_se":
        limit = best.cv_log_loss_mean + best.cv_log_loss_se
        for name in COMPLEXITY_ORDER:
            if name in results and results[name].cv_log_loss_mean <= limit:
                if name == best.name:
                    return name, "lowest cross-validated log loss"
                return name, (
                    f"simpler model; its CV log loss {results[name].cv_log_loss_mean:.4f} is "
                    f"within 1 SE of the best ({best.name}: {best.cv_log_loss_mean:.4f} "
                    f"+ {best.cv_log_loss_se:.4f})"
                )
    raise ValueError(f"Unknown selection rule: {rule}")

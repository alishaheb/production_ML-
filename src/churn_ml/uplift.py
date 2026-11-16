"""Uplift model and profit-driven decisions.

    python -m churn_ml.uplift --config configs/config.yaml [--gate]

A churn score finds customers who will leave. It does not find customers whom an offer
will keep. That is a causal question. This module needs data from a RANDOMISED campaign:
a random part of the customers got the offer. Without randomisation the results are not
valid, and this module cannot detect that.

Model: T-learner. One LightGBM pipeline for control rows, one for treated rows.
    benefit(x) = change in the probability of the GOOD outcome caused by the offer
    decision   = offer if benefit(x) * value > cost            (profit-driven rule)

Evaluation uses cross-fitting: each row is scored by models that did not see it. Because
treatment was random, we can measure, with no model assumptions:
- Qini coefficient: how much better the ranking is than random targeting (0 = random).
- Policy profit: the profit of a targeting rule, estimated with inverse probability
  weighting. `value` and `cost` are business inputs; the EFFECT is measured.

SHAP: each model is explained in probability units against a background sample
(interventional TreeSHAP). benefit SHAP = difference of the two, so
    benefit(x) = base_value + sum(contributions)        (exactly additive)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.model_selection import StratifiedKFold

from churn_ml.config import Config, DataConfig, apply_overrides, load_config
from churn_ml.data import coerce_features, ensure_file, sha256_of, validate_features
from churn_ml.explain import encoded_feature_groups
from churn_ml.models import build_pipeline


# ---------------------------------------------------------------- model
def _pipeline(cfg: Config):
    pipe = build_pipeline("lightgbm", cfg)
    pipe.set_params(**{f"model__{k}": v for k, v in cfg.uplift.params.items()})
    return pipe


class TLearner:
    def __init__(self, cfg: Config):
        self.control, self.treated = _pipeline(cfg), _pipeline(cfg)
        self.sign = 1.0 if cfg.uplift.outcome_is_good else -1.0

    def fit(self, X: pd.DataFrame, t: np.ndarray, y: np.ndarray) -> TLearner:
        self.control.fit(X[t == 0], y[t == 0])
        self.treated.fit(X[t == 1], y[t == 1])
        return self

    def predict(self, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(P(outcome | no offer), P(outcome | offer), benefit of the offer)."""
        p0 = self.control.predict_proba(X)[:, 1]
        p1 = self.treated.predict_proba(X)[:, 1]
        return p0, p1, self.sign * (p1 - p0)


def load_campaign(cfg: Config):
    up = cfg.uplift
    if not up.path:
        raise ValueError("Set uplift.path in the config")
    raw = pd.read_csv(ensure_file(up.path, up.url, up.sha256))
    X = coerce_features(raw, cfg.data)
    validate_features(X, cfg.data)
    t = (raw[up.treatment].astype(str) == up.treated_value).to_numpy().astype(int)
    y = (raw[up.outcome].astype(str) == up.outcome_positive).to_numpy().astype(int)
    truth = raw[up.true_effect_column].to_numpy(float) if up.true_effect_column else None
    return X, t, y, truth


def cross_fit(cfg: Config, X: pd.DataFrame, t: np.ndarray, y: np.ndarray):
    """Out-of-fold predictions for every row."""
    p0, p1, benefit = (np.zeros(len(X)) for _ in range(3))
    folds = StratifiedKFold(cfg.uplift.folds, shuffle=True, random_state=cfg.seed)
    for fit_idx, pred_idx in folds.split(X, t * 2 + y):
        m = TLearner(cfg).fit(X.iloc[fit_idx], t[fit_idx], y[fit_idx])
        p0[pred_idx], p1[pred_idx], benefit[pred_idx] = m.predict(X.iloc[pred_idx])
    return p0, p1, benefit


# ---------------------------------------------------------------- evaluation
def qini_coefficient(score: np.ndarray, t: np.ndarray, good: np.ndarray) -> float:
    order = np.argsort(-score, kind="stable")
    tt, g = t[order], good[order]
    n_t, n_c = np.cumsum(tt), np.cumsum(1 - tt)
    gain = np.cumsum(g * tt) - np.cumsum(g * (1 - tt)) * np.divide(
        n_t, n_c, out=np.zeros(len(tt)), where=n_c > 0)
    random = gain[-1] * np.arange(1, len(tt) + 1) / len(tt)
    return float((gain - random).sum() / len(tt) / max(tt.sum(), 1))


def policy_value(offer: np.ndarray, t: np.ndarray, good: np.ndarray, value: float,
                 cost: float, p_treat: float) -> float:
    """Mean profit per customer if we follow `offer` (0/1 per row). Hajek IPW estimate."""
    reward = value * good - cost * t
    w = (t == offer) / np.where(t == 1, p_treat, 1 - p_treat)
    return float(np.sum(w * reward) / np.sum(w))


def _top(score: np.ndarray, fraction: float) -> np.ndarray:
    k = int(round(len(score) * fraction))
    out = np.zeros(len(score), dtype=int)
    out[np.argsort(-score, kind="stable")[:k]] = 1
    return out


def _ci(values, level=0.95):
    lo, hi = np.percentile(values, [(1 - level) / 2 * 100, (1 + level) / 2 * 100])
    return float(lo), float(hi)


def evaluate(p0, p1, benefit, t, y, cfg: Config, truth=None, n_boot: int = 1000) -> dict:
    up, biz = cfg.uplift, cfg.business
    good = y if up.outcome_is_good else 1 - y
    naive = p1 if up.outcome_is_good else p0       # response model / churn-risk score
    naive_name = "response_score" if up.outcome_is_good else "churn_risk_score"
    p_treat = float(t.mean())
    value, cost = biz.value_retained, biz.offer_cost
    rng = np.random.default_rng(cfg.seed)
    n = len(t)
    policies = {
        "offer_to_all": np.ones(n, dtype=int),
        f"top_{up.target_fraction:.0%}_by_{naive_name}": _top(naive, up.target_fraction),
        f"top_{up.target_fraction:.0%}_by_uplift": _top(benefit, up.target_fraction),
        "uplift_profit_rule": (benefit * value > cost).astype(int),
    }
    if truth is not None:
        policies["oracle_true_effect"] = (truth * value > cost).astype(int)
    none = np.zeros(n, dtype=int)
    scores = {"uplift_model": benefit, naive_name: naive, "random": rng.random(n)}

    def stats(idx):
        base = policy_value(none[idx], t[idx], good[idx], value, cost, p_treat)
        gains = {k: 1000 * (policy_value(v[idx], t[idx], good[idx], value, cost, p_treat)
                            - base) for k, v in policies.items()}
        q = {k: qini_coefficient(v[idx], t[idx], good[idx]) for k, v in scores.items()}
        return gains, q

    gains, q = stats(np.arange(n))
    boots = [stats(rng.integers(0, n, n)) for _ in range(n_boot)]
    rule, naive_pol = "uplift_profit_rule", f"top_{up.target_fraction:.0%}_by_{naive_name}"
    out = {
        "n": n, "treated_fraction": p_treat,
        "outcome_rate_control": float(y[t == 0].mean()),
        "outcome_rate_treated": float(y[t == 1].mean()),
        "average_benefit": float(good[t == 1].mean() - good[t == 0].mean()),
        "business_inputs": {"value": value, "cost": cost,
                            "break_even_benefit": cost / value},
        "qini": {k: dict(zip(("value", "ci_low", "ci_high"),
                             (v, *_ci([b[1][k] for b in boots])), strict=True))
                 for k, v in q.items()},
        "qini_uplift_minus_naive": dict(zip(
            ("value", "ci_low", "ci_high"),
            (q["uplift_model"] - q[naive_name],
             *_ci([b[1]["uplift_model"] - b[1][naive_name] for b in boots])), strict=True)),
        "profit_gain_per_1000_vs_no_offers": {
            k: {"value": v, "fraction_targeted": float(policies[k].mean()),
                **dict(zip(("ci_low", "ci_high"), _ci([b[0][k] for b in boots]), strict=True))}
            for k, v in gains.items()},
        "profit_rule_minus_naive_per_1000": dict(zip(
            ("value", "ci_low", "ci_high"),
            (gains[rule] - gains[naive_pol],
             *_ci([b[0][rule] - b[0][naive_pol] for b in boots])), strict=True)),
    }
    if truth is not None:
        out["correlation_with_true_effect"] = {
            "uplift_model": float(np.corrcoef(benefit, truth)[0, 1]),
            naive_name: float(np.corrcoef(naive, truth)[0, 1])}
    return out


def gate(evaluation: dict) -> dict:
    """Deploy the decision rule only if the data shows that it is better than no offers
    and that the ranking is better than random (lower interval ends above 0)."""
    checks = [
        {"check": "Qini of uplift model: lower end of interval > 0",
         "value": evaluation["qini"]["uplift_model"]["ci_low"]},
        {"check": "Profit gain of the rule vs no offers: lower end of interval > 0",
         "value": evaluation["profit_gain_per_1000_vs_no_offers"]["uplift_profit_rule"]
         ["ci_low"]},
    ]
    for c in checks:
        c["passed"] = bool(c["value"] > 0)
    return {"passed": all(c["passed"] for c in checks), "checks": checks}


# ---------------------------------------------------------------- serving
class UpliftPredictor:
    def __init__(self, bundle: dict):
        self.bundle = bundle
        self.control, self.treated = bundle["control"], bundle["treated"]
        self.sign = bundle["sign"]
        self.data_cfg = DataConfig.model_validate(bundle["data_config"])
        self.value, self.cost = bundle["business"]["value"], bundle["business"]["cost"]
        self.metadata = bundle["metadata"]
        self.features = self.data_cfg.features
        self._explainers = None

    @classmethod
    def load(cls, path: str | Path) -> UpliftPredictor:
        return cls(joblib.load(path))   # pickle: load only from a store that you control

    def prepare(self, df: pd.DataFrame) -> pd.DataFrame:
        return coerce_features(df, self.data_cfg)

    def decide(self, X: pd.DataFrame) -> pd.DataFrame:
        p0 = self.control.predict_proba(X)[:, 1]
        p1 = self.treated.predict_proba(X)[:, 1]
        benefit = self.sign * (p1 - p0)
        profit = benefit * self.value - self.cost
        return pd.DataFrame({"probability_without_offer": p0, "probability_with_offer": p1,
                             "benefit": benefit, "expected_profit_of_offer": profit,
                             "offer": profit > 0}, index=X.index)

    def _build_explainers(self):
        out = []
        for pipe in (self.control, self.treated):
            prep, model = pipe.named_steps["prep"], pipe.named_steps["model"]
            # The background rows are stored in the raw feature space; each pipeline has
            # its own encoder.
            bg = np.asarray(prep.transform(self.bundle["background"]), dtype=float)
            ex = shap.TreeExplainer(model.booster_, data=bg, model_output="probability",
                                    feature_perturbation="interventional")
            groups = encoded_feature_groups(prep, self.data_cfg.numeric_names,
                                            self.data_cfg.categorical)
            out.append((prep, ex, groups))
        return out

    def explain(self, X: pd.DataFrame) -> tuple[float, pd.DataFrame]:
        """SHAP of the benefit, per original feature, in probability units."""
        if self._explainers is None:
            self._explainers = self._build_explainers()
        parts, bases = [], []
        for prep, ex, groups in self._explainers:
            Z = np.asarray(prep.transform(X[self.features]), dtype=float)
            values = np.asarray(ex.shap_values(Z, check_additivity=False))
            if values.ndim == 3:
                values = values[:, :, -1]
            parts.append(pd.DataFrame(values, index=X.index).T.groupby(groups, sort=False)
                         .sum().T[self.features])
            bases.append(float(np.ravel(ex.expected_value)[-1]))
        return self.sign * (bases[1] - bases[0]), self.sign * (parts[1] - parts[0])


# ---------------------------------------------------------------- training run
def run(cfg: Config) -> dict:
    up = cfg.uplift
    X, t, y, truth = load_campaign(cfg)
    p0, p1, benefit = cross_fit(cfg, X, t, y)
    evaluation = evaluate(p0, p1, benefit, t, y, cfg, truth,
                          min(cfg.evaluation.n_bootstrap, 1000))
    final = TLearner(cfg).fit(X, t, y)          # all rows, for serving
    rng = np.random.default_rng(cfg.seed)
    background = X.iloc[rng.choice(len(X), min(up.background_rows, len(X)), replace=False)]
    data_sha = sha256_of(up.path)
    trained_at = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    fingerprint = hashlib.sha256((data_sha + cfg.model_dump_json()).encode()).hexdigest()[:8]
    metadata = {"model_version": f"{cfg.project}-uplift-{trained_at[:10].replace('-', '')}-"
                                 f"{fingerprint}",
                "trained_at": trained_at, "data_sha256": data_sha,
                "simulated_effect": up.true_effect_column is not None}
    bundle = {"control": final.control, "treated": final.treated, "sign": final.sign,
              "data_config": cfg.data.model_dump(), "background": background,
              "business": {"value": cfg.business.value_retained,
                           "cost": cfg.business.offer_cost},
              "metadata": metadata}
    predictor = UpliftPredictor(bundle)
    sample = X.iloc[: min(300, len(X))]
    base, contrib = predictor.explain(sample)
    decided = predictor.decide(sample)
    additivity = float(np.abs(decided["benefit"].to_numpy()
                              - (base + contrib.sum(axis=1).to_numpy())).max())
    results = {
        "project": cfg.project, "metadata": metadata,
        "method": f"T-learner (LightGBM), {up.folds}-fold cross-fitting",
        "evaluation": evaluation,
        "gate": gate(evaluation),
        "explainability": {
            "units": "probability", "base_value": base, "n_rows": int(len(sample)),
            "max_additivity_error": additivity,
            "importance": [{"feature": f, "mean_abs_shap": float(v)} for f, v in
                           contrib.abs().mean().sort_values(ascending=False).items()],
        },
    }
    models_dir, reports_dir = Path(cfg.paths.models), Path(cfg.paths.reports)
    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    bundle["summary"] = {"gate_passed": results["gate"]["passed"],
                         "qini": evaluation["qini"]["uplift_model"]["value"]}
    joblib.dump(bundle, models_dir / "uplift_bundle.joblib")
    (reports_dir / "uplift.json").write_text(json.dumps(results, indent=2))
    if cfg.tracking.enabled:
        import mlflow

        mlflow.set_tracking_uri(cfg.tracking.uri)
        mlflow.set_experiment(f"{cfg.tracking.experiment}-uplift")
        with mlflow.start_run(run_name=metadata["model_version"]):
            mlflow.set_tags({"data_sha256": data_sha,
                             "simulated_effect": str(metadata["simulated_effect"]),
                             "gate_passed": str(results["gate"]["passed"])})
            mlflow.log_params(up.params)
            mlflow.log_metric("qini_uplift", evaluation["qini"]["uplift_model"]["value"])
            for k, v in evaluation["profit_gain_per_1000_vs_no_offers"].items():
                mlflow.log_metric("profit_gain." + "".join(
                    c if c.isalnum() or c == "_" else "_" for c in k), v["value"])
            mlflow.log_artifact(str(reports_dir / "uplift.json"))
            mlflow.log_artifact(str(models_dir / "uplift_bundle.joblib"), "bundle")
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Uplift model and profit decisions")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    parser.add_argument("--gate", action="store_true", help="exit code 1 if the gate fails")
    args = parser.parse_args(argv)
    results = run(apply_overrides(load_config(args.config), args.set))
    ev = results["evaluation"]
    print(json.dumps({"qini": ev["qini"], "profit_gain_per_1000_vs_no_offers":
                      ev["profit_gain_per_1000_vs_no_offers"], "gate": results["gate"],
                      "max_additivity_error":
                      results["explainability"]["max_additivity_error"]}, indent=2))
    return 1 if args.gate and not results["gate"]["passed"] else 0


if __name__ == "__main__":
    sys.exit(main())

"""Prediction and explanation API.

    uvicorn churn_ml.serve:create_app --factory --host 0.0.0.0 --port 8000

Environment:
    MODEL_BUNDLE_PATH    default models/model_bundle.joblib
    SHADOW_BUNDLE_PATH   optional second model. It scores each request, and its score goes
                         to the log only. Clients never see it. Use it to compare a new
                         model with the live model on real traffic before promotion.
    UPLIFT_BUNDLE_PATH   optional uplift model. It enables POST /decide (offer or no offer).
    API_KEYS             comma-separated keys. If set, /predict, /explain,
                         /counterfactual and /model-info need the header X-API-Key.
    PREDICTION_LOG_PATH  JSONL log for the drift and performance monitors. Empty = no log.
                         The log contains input features. Apply your data-retention rules.
    MAX_BATCH_SIZE       default 1000
"""
# No `from __future__ import annotations` here: FastAPI must see the real request classes.
import hmac
import json
import os
import threading
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from fastapi import Depends, FastAPI, Header, HTTPException, Request, Response
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Histogram,
    generate_latest,
)
from pydantic import BaseModel, ConfigDict, Field, create_model, model_validator

from churn_ml.counterfactual import find_counterfactuals
from churn_ml.predict import Predictor
from churn_ml.uplift import UpliftPredictor

PROTECTED = {"/predict", "/explain", "/counterfactual", "/decide"}


def _instance_model(predictor: Predictor) -> type[BaseModel]:
    """Request schema generated from the training config, so the API docs show all fields."""
    fields: dict[str, Any] = {}
    for name in predictor.data_cfg.numeric_names:
        fields[name] = (float | None, Field(default=None))
    for name in predictor.data_cfg.categorical:
        known = sorted(predictor.known_categories[name])
        fields[name] = (str | None, Field(default=None, description=f"Known: {known}"))
    return create_model("Instance", __config__=ConfigDict(extra="forbid"), **fields)


def create_app(bundle_path: str | None = None, log_path: str | None = None,
               shadow_path: str | None = None, api_keys: list[str] | None = None,
               uplift_path: str | None = None) -> FastAPI:
    predictor = Predictor.load(bundle_path or os.getenv("MODEL_BUNDLE_PATH",
                                                        "models/model_bundle.joblib"))
    shadow_path = shadow_path if shadow_path is not None else os.getenv("SHADOW_BUNDLE_PATH", "")
    shadow = Predictor.load(shadow_path) if shadow_path else None
    uplift_path = uplift_path if uplift_path is not None else os.getenv("UPLIFT_BUNDLE_PATH", "")
    uplift = UpliftPredictor.load(uplift_path) if uplift_path else None
    if uplift is not None and uplift.features != predictor.data_cfg.features:
        raise RuntimeError("The uplift model and the churn model use different features")
    log_path = log_path if log_path is not None else os.getenv("PREDICTION_LOG_PATH", "")
    if api_keys is None:
        api_keys = [k.strip() for k in os.getenv("API_KEYS", "").split(",") if k.strip()]
    max_batch = int(os.getenv("MAX_BATCH_SIZE", "1000"))
    version = predictor.metadata["model_version"]
    Instance = _instance_model(predictor)

    class PredictRequest(BaseModel):
        instances: list[Instance] = Field(min_length=1, max_length=max_batch)  # type: ignore
        ids: list[str] | None = Field(
            default=None, description="One id per instance. Necessary to join real labels "
                                      "to predictions later (performance monitor).")

        @model_validator(mode="after")
        def _same_length(self):
            if self.ids is not None and len(self.ids) != len(self.instances):
                raise ValueError("ids and instances must have the same length")
            return self

    class ExplainRequest(PredictRequest):
        top_k: int | None = Field(default=None, ge=1,
                                  description="Return only the k largest contributions")
        grouped: bool = Field(default=False,
                              description="Add related features into one group")

    class DecideRequest(PredictRequest):
        top_k: int = Field(default=3, ge=0, description="Number of SHAP drivers of the "
                                                         "benefit to return. 0 = none")

    class CounterfactualRequest(BaseModel):
        instance: Instance  # type: ignore
        max_changes: int = Field(default=2, ge=1, le=3)

    registry = CollectorRegistry()
    requests_total = Counter("http_requests_total", "Requests", ["path", "status"],
                             registry=registry)
    latency = Histogram("http_request_duration_seconds", "Latency", ["path"], registry=registry)
    scores = Histogram("prediction_probability", "Predicted probabilities", registry=registry,
                       buckets=[i / 10 for i in range(1, 11)])
    uncertain = Counter("prediction_set_both_classes_total",
                        "Rows where the conformal set has both classes", registry=registry)
    offers = Counter("decisions_total", "Decisions of /decide", ["decision"],
                     registry=registry)
    shadow_disagree = Counter("shadow_label_disagreement_total",
                              "Rows where the shadow model gives a different label",
                              registry=registry)
    log_lock = threading.Lock()

    def require_key(x_api_key: str | None = Header(default=None)):
        if api_keys and not any(hmac.compare_digest(x_api_key or "", k) for k in api_keys):
            raise HTTPException(status_code=401, detail="Invalid or missing X-API-Key")

    app = FastAPI(title="Model API", version=version)
    auth = [Depends(require_key)]

    @app.middleware("http")
    async def _metrics(request: Request, call_next):
        start = time.perf_counter()
        response = await call_next(request)
        path = request.url.path
        if path in PROTECTED:
            latency.labels(path).observe(time.perf_counter() - start)
        requests_total.labels(path, str(response.status_code)).inc()
        return response

    def _frame(instances) -> pd.DataFrame:
        return predictor.prepare(pd.DataFrame([i.model_dump() for i in instances]))

    def _score(X: pd.DataFrame, ids: list[str] | None):
        probs = predictor.predict_proba(X)
        sets = predictor.prediction_sets(probs)
        for p, s in zip(probs, sets, strict=True):
            scores.observe(float(p))
            if len(s) == 2:
                uncertain.inc()
        shadow_probs = None
        if shadow is not None:
            try:   # a shadow failure must never break the live answer
                shadow_probs = shadow.predict_proba(shadow.prepare(X))
                shadow_disagree.inc(int(np.sum(
                    (probs >= predictor.threshold) != (shadow_probs >= shadow.threshold))))
            except Exception:
                shadow_probs = None
        if log_path:
            now = datetime.now(UTC).isoformat()
            rows = X.astype(object).where(X.notna(), None).to_dict(orient="records")
            lines = []
            for i, (f, p) in enumerate(zip(rows, probs, strict=True)):
                rec = {"ts": now, "model_version": version, "id": ids[i] if ids else None,
                       "features": f, "probability": float(p)}
                if shadow_probs is not None:
                    rec["shadow_model_version"] = shadow.metadata["model_version"]
                    rec["shadow_probability"] = float(shadow_probs[i])
                lines.append(json.dumps(rec))
            Path(log_path).parent.mkdir(parents=True, exist_ok=True)
            with log_lock, open(log_path, "a", encoding="utf-8") as fh:
                fh.write("\n".join(lines) + "\n")
        return probs, sets, predictor.input_warnings(X)

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.get("/model-info", dependencies=auth)
    def model_info():
        return {
            **predictor.metadata,
            "threshold": predictor.threshold,
            "explainer": predictor.explainer.kind,
            "shap_units": "log-odds",
            "conformal_target_coverage": 1 - predictor.bundle.get("conformal_alpha", 0.1),
            "shadow_model_version": shadow.metadata["model_version"] if shadow else None,
            "uplift_model_version": uplift.metadata["model_version"] if uplift else None,
            "uplift_effect_is_simulated": (uplift.metadata.get("simulated_effect")
                                           if uplift else None),
            "features": predictor.data_cfg.features,
            "numeric_features": predictor.data_cfg.numeric_names,
            "feature_groups": predictor.groups,
            "actionable_features": predictor.bundle.get("actionable", {}),
            "test_summary": predictor.bundle["test_summary"],
        }

    # Sync endpoints: FastAPI runs them in a thread pool, so the event loop stays free.
    @app.post("/predict", dependencies=auth)
    def predict(req: PredictRequest):
        X = _frame(req.instances)
        probs, sets, warns = _score(X, req.ids)
        return {
            "model_version": version,
            "threshold": predictor.threshold,
            "predictions": [
                {"probability": float(p), "label": int(p >= predictor.threshold),
                 "prediction_set": s, "warnings": w}
                for p, s, w in zip(probs, sets, warns, strict=True)
            ],
        }

    @app.post("/explain", dependencies=auth)
    def explain(req: ExplainRequest):
        X = _frame(req.instances)
        probs, sets, warns = _score(X, req.ids)
        base, contrib = predictor.explain(X, grouped=req.grouped)
        out = []
        for i, (p, s, w) in enumerate(zip(probs, sets, warns, strict=True)):
            row = contrib.iloc[i]
            order = row.abs().sort_values(ascending=False).index
            if req.top_k:
                order = order[: req.top_k]
            raw = X.iloc[i]
            items = []
            for f in order:
                members = predictor.groups.get(f) if req.grouped else None
                value = ({m: (None if pd.isna(raw[m]) else raw[m]) for m in members}
                         if members else (None if pd.isna(raw[f]) else raw[f]))
                items.append({"feature": f, "value": value, "shap": float(row[f])})
            out.append({
                "probability": float(p),
                "label": int(p >= predictor.threshold),
                "prediction_set": s,
                "base_value": base,
                "contributions": items,
                "other_features_shap": float(row.sum() - row[order].sum()),
                "warnings": w,
            })
        return {
            "model_version": version,
            "units": "log-odds: logit(probability) = base_value + sum(shap) "
                     "+ other_features_shap",
            "explanations": out,
        }

    @app.post("/decide", dependencies=auth)
    def decide(req: DecideRequest):
        """Profit-driven decision: offer if benefit * value > cost."""
        if uplift is None:
            raise HTTPException(status_code=503, detail="No uplift model is loaded "
                                                        "(set UPLIFT_BUNDLE_PATH)")
        X = _frame(req.instances)
        probs, _, warns = _score(X, req.ids)
        decided = uplift.decide(X)
        base, contrib = uplift.explain(X) if req.top_k else (None, None)
        out = []
        for i, (p, w) in enumerate(zip(probs, warns, strict=True)):
            d = decided.iloc[i]
            offers.labels("offer" if d["offer"] else "no_offer").inc()
            item = {
                "decision": "offer" if d["offer"] else "no_offer",
                "expected_profit_of_offer": float(d["expected_profit_of_offer"]),
                "benefit": float(d["benefit"]),
                "probability_without_offer": float(d["probability_without_offer"]),
                "probability_with_offer": float(d["probability_with_offer"]),
                "churn_model_probability": float(p),
                "warnings": w,
            }
            if req.top_k:
                row = contrib.iloc[i]
                order = row.abs().sort_values(ascending=False).index[: req.top_k]
                item["benefit_base_value"] = base
                item["benefit_drivers"] = [
                    {"feature": f, "value": None if pd.isna(X.iloc[i][f]) else X.iloc[i][f],
                     "shap": float(row[f])} for f in order]
                item["other_features_shap"] = float(row.sum() - row[order].sum())
            out.append(item)
        return {
            "model_version": version,
            "uplift_model_version": uplift.metadata["model_version"],
            "rule": f"offer if benefit * {uplift.value:g} > {uplift.cost:g}",
            "units": "benefit = change in the probability of the good outcome caused by the "
                     "offer. benefit = benefit_base_value + sum(shap) + other_features_shap",
            "decisions": out,
        }

    @app.post("/counterfactual", dependencies=auth)
    def counterfactual(req: CounterfactualRequest):
        X = _frame([req.instance])
        return {
            "model_version": version,
            "note": "A statement about the model, not a causal claim about the customer.",
            **find_counterfactuals(predictor, X, req.max_changes),
        }

    @app.get("/metrics")
    def metrics():
        return Response(generate_latest(registry), media_type=CONTENT_TYPE_LATEST)

    return app

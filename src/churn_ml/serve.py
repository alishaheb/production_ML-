"""Prediction and explanation API.

    uvicorn churn_ml.serve:create_app --factory --host 0.0.0.0 --port 8000

Environment:
    MODEL_BUNDLE_PATH    default models/model_bundle.joblib
    PREDICTION_LOG_PATH  JSONL log for the drift monitor. Empty = no log.
                         The log contains input features. Apply your data-retention rules.
    MAX_BATCH_SIZE       default 1000
"""

# No `from __future__ import annotations` here: FastAPI must see the real request classes.
import json
import os
import threading
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from fastapi import FastAPI, Request, Response
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Histogram,
    generate_latest,
)
from pydantic import BaseModel, ConfigDict, Field, create_model

from churn_ml.predict import Predictor


def _instance_model(predictor: Predictor) -> type[BaseModel]:
    """Request schema generated from the training config, so the API docs show all fields."""
    fields: dict[str, Any] = {}
    for name in predictor.data_cfg.numeric_names:
        fields[name] = (float | None, Field(default=None))
    for name in predictor.data_cfg.categorical:
        known = sorted(predictor.known_categories[name])
        fields[name] = (str | None, Field(default=None, description=f"Known: {known}"))
    return create_model("Instance", __config__=ConfigDict(extra="forbid"), **fields)


def create_app(bundle_path: str | None = None, log_path: str | None = None) -> FastAPI:
    predictor = Predictor.load(bundle_path or os.getenv("MODEL_BUNDLE_PATH",
                                                        "models/model_bundle.joblib"))
    log_path = log_path if log_path is not None else os.getenv("PREDICTION_LOG_PATH", "")
    max_batch = int(os.getenv("MAX_BATCH_SIZE", "1000"))
    version = predictor.metadata["model_version"]
    Instance = _instance_model(predictor)

    class PredictRequest(BaseModel):
        instances: list[Instance] = Field(min_length=1, max_length=max_batch)  # type: ignore

    class ExplainRequest(PredictRequest):
        top_k: int | None = Field(default=None, ge=1,
                                  description="Return only the k largest contributions")

    registry = CollectorRegistry()
    requests_total = Counter("http_requests_total", "Requests", ["path", "status"],
                             registry=registry)
    latency = Histogram("http_request_duration_seconds", "Latency", ["path"], registry=registry)
    scores = Histogram("prediction_probability", "Predicted probabilities", registry=registry,
                       buckets=[i / 10 for i in range(1, 11)])
    log_lock = threading.Lock()

    app = FastAPI(title="Model API", version=version)

    @app.middleware("http")
    async def _metrics(request: Request, call_next):
        start = time.perf_counter()
        response = await call_next(request)
        path = request.url.path
        if path in {"/predict", "/explain"}:
            latency.labels(path).observe(time.perf_counter() - start)
        requests_total.labels(path, str(response.status_code)).inc()
        return response

    def _frame(instances) -> pd.DataFrame:
        return predictor.prepare(pd.DataFrame([i.model_dump() for i in instances]))

    def _log(X: pd.DataFrame, probs: np.ndarray) -> None:
        if not log_path:
            return
        now = datetime.now(UTC).isoformat()
        rows = X.astype(object).where(X.notna(), None).to_dict(orient="records")
        lines = [json.dumps({"ts": now, "model_version": version, "features": f,
                             "probability": float(p)}) for f, p in zip(rows, probs, strict=True)]
        Path(log_path).parent.mkdir(parents=True, exist_ok=True)
        with log_lock, open(log_path, "a", encoding="utf-8") as fh:
            fh.write("\n".join(lines) + "\n")

    def _score(X: pd.DataFrame) -> tuple[np.ndarray, list[list[str]]]:
        probs = predictor.predict_proba(X)
        for p in probs:
            scores.observe(float(p))
        _log(X, probs)
        return probs, predictor.input_warnings(X)

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.get("/model-info")
    def model_info():
        return {
            **predictor.metadata,
            "threshold": predictor.threshold,
            "explainer": predictor.explainer.kind,
            "shap_units": "log-odds",
            "features": predictor.data_cfg.features,
            "numeric_features": predictor.data_cfg.numeric_names,
            "test_summary": predictor.bundle["test_summary"],
        }

    # Sync endpoints: FastAPI runs them in a thread pool, so the event loop stays free.
    @app.post("/predict")
    def predict(req: PredictRequest):
        X = _frame(req.instances)
        probs, warns = _score(X)
        return {
            "model_version": version,
            "threshold": predictor.threshold,
            "predictions": [
                {"probability": float(p), "label": int(p >= predictor.threshold), "warnings": w}
                for p, w in zip(probs, warns, strict=True)
            ],
        }

    @app.post("/explain")
    def explain(req: ExplainRequest):
        X = _frame(req.instances)
        probs, warns = _score(X)
        base, contrib = predictor.explain(X)
        out = []
        for i, (p, w) in enumerate(zip(probs, warns, strict=True)):
            row = contrib.iloc[i]
            order = row.abs().sort_values(ascending=False).index
            if req.top_k:
                order = order[: req.top_k]
            raw = X.iloc[i]
            out.append({
                "probability": float(p),
                "label": int(p >= predictor.threshold),
                "base_value": base,
                "contributions": [
                    {"feature": f,
                     "value": None if pd.isna(raw[f]) else raw[f],
                     "shap": float(row[f])}
                    for f in order
                ],
                "other_features_shap": float(row.sum() - row[order].sum()),
                "warnings": w,
            })
        return {
            "model_version": version,
            "units": "log-odds: logit(probability) = base_value + sum(shap) "
                     "+ other_features_shap",
            "explanations": out,
        }

    @app.get("/metrics")
    def metrics():
        return Response(generate_latest(registry), media_type=CONTENT_TYPE_LATEST)

    return app

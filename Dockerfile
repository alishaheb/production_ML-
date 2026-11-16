# Serving image. One image = one model version: the bundles are copied into the image.
# Train first (make train uplift). CI does this before the build.
ARG BASE_IMAGE=python:3.13-slim
FROM ${BASE_IMAGE}

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY pyproject.toml requirements-train.txt ./
COPY src ./src
RUN pip install --no-deps .
COPY models/model_bundle.joblib models/uplift_bundle.joblib ./models/

RUN useradd --create-home --uid 10001 appuser && mkdir -p /app/logs && chown -R appuser /app
USER 10001

ENV MODEL_BUNDLE_PATH=/app/models/model_bundle.joblib \
    UPLIFT_BUNDLE_PATH=/app/models/uplift_bundle.joblib \
    PREDICTION_LOG_PATH=/app/logs/predictions.jsonl
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s --retries=3 \
  CMD python -c "import urllib.request as u; u.urlopen('http://127.0.0.1:8000/health', timeout=2)"
CMD ["uvicorn", "churn_ml.serve:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]

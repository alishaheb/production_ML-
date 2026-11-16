# Serving image. Train first (make train): the image copies models/model_bundle.joblib.
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY pyproject.toml requirements-train.txt ./
COPY src ./src
RUN pip install --no-deps .
COPY models/model_bundle.joblib ./models/model_bundle.joblib

RUN useradd --create-home appuser && mkdir -p /app/logs && chown -R appuser /app
USER appuser

ENV MODEL_BUNDLE_PATH=/app/models/model_bundle.joblib PREDICTION_LOG_PATH=/app/logs/predictions.jsonl
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s --retries=3 \
  CMD python -c "import urllib.request as u; u.urlopen('http://127.0.0.1:8000/health', timeout=2)"
CMD ["uvicorn", "churn_ml.serve:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]

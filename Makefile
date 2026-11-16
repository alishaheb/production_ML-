.PHONY: install train test lint serve monitor mlflow docker benchmark

install:
	pip install -r requirements.txt -r requirements-train.txt && pip install -e . --no-deps

train:        ## validate data, search, evaluate, explain, save bundle + reports
	python -m churn_ml.train --config configs/config.yaml

test:
	pytest -q

lint:
	ruff check .

serve:
	PREDICTION_LOG_PATH=logs/predictions.jsonl \
	uvicorn churn_ml.serve:create_app --factory --host 0.0.0.0 --port 8000

monitor:      ## exit code 1 = drift alert
	python -m churn_ml.monitor --current logs/predictions.jsonl

mlflow:
	mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000

benchmark:    ## needs a running API (make serve)
	python scripts/benchmark_api.py

docker:
	docker build -t churn-ml:latest .

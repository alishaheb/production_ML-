.PHONY: install train test lint serve monitor performance gate promote robustness survival campaign uplift uplift-check rollback smoke mlflow docker loadtest retrain

install:
	pip install -r requirements.txt -r requirements-train.txt && pip install -e . --no-deps

train:        ## validate data, search, evaluate, explain, save bundle + reports
	python -m churn_ml.train --config configs/config.yaml

robustness:   ## 10 repeated runs: spread of metrics and of SHAP rankings
	python -m churn_ml.robustness --repeats 10

survival:     ## time-to-churn model
	python -m churn_ml.survival

campaign:     ## SIMULATED offer effect on the real Telco customers
	python scripts/make_telco_campaign.py

uplift:       ## uplift model + profit policy + its gate (exit code 1 = do not deploy)
	python -m churn_ml.uplift --gate

uplift-check: ## independent check on a public randomised-promotion dataset
	python -m churn_ml.uplift --config configs/uplift_starbucks.yaml

rollback:     ## make rollback VERSION=3
	python -m churn_ml.registry rollback --version $(VERSION)

smoke:        ## needs a running API
	python scripts/smoke_test.py --expect-uplift

gate:         ## exit code 1 = the new model is worse than baselines/metrics.json
	python -m churn_ml.gate

promote:      ## move the MLflow alias "champion" if the gate passes
	python -m churn_ml.registry promote

retrain: train gate campaign uplift promote

test:
	pytest -q

lint:
	ruff check .

serve:
	PREDICTION_LOG_PATH=logs/predictions.jsonl UPLIFT_BUNDLE_PATH=models/uplift_bundle.joblib \
	uvicorn churn_ml.serve:create_app --factory --host 0.0.0.0 --port 8000

monitor:      ## input drift (PSI). Exit code 1 = alert
	python -m churn_ml.monitor --current logs/predictions.jsonl

performance:  ## needs labels.csv with columns id,label. Exit code 1 = alert
	python -m churn_ml.performance --predictions logs/predictions.jsonl --labels labels.csv

mlflow:
	mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000

loadtest:     ## needs a running API (make serve)
	python scripts/load_test.py

docker:
	docker build -t churn-ml:latest .

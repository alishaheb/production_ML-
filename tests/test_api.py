import json

import pytest
from fastapi.testclient import TestClient
from scipy.special import expit

from churn_ml.serve import create_app

ROW = {"age": 44.0, "spend": 55.5, "plan": "basic", "region": "south"}


@pytest.fixture()
def client(trained, tmp_path):
    _, _, bundle = trained
    log = tmp_path / "predictions.jsonl"
    with TestClient(create_app(str(bundle), str(log))) as c:
        c.log_path = log
        yield c


def test_health_and_model_info(client):
    assert client.get("/health").json() == {"status": "ok"}
    info = client.get("/model-info").json()
    assert info["features"] == ["age", "spend", "plan", "region"]
    assert info["shap_units"] == "log-odds"


def test_predict(client):
    body = client.post("/predict", json={"instances": [ROW, {**ROW, "plan": "pro"}]}).json()
    assert len(body["predictions"]) == 2
    for p in body["predictions"]:
        assert 0 <= p["probability"] <= 1
        assert p["label"] == int(p["probability"] >= body["threshold"])


def test_explain_agrees_with_predict(client):
    prob = client.post("/predict", json={"instances": [ROW]}).json()["predictions"][0]
    exp = client.post("/explain", json={"instances": [ROW]}).json()["explanations"][0]
    total = exp["base_value"] + sum(c["shap"] for c in exp["contributions"])
    assert expit(total) == pytest.approx(prob["probability"], abs=1e-6)
    assert [c["feature"] for c in exp["contributions"]] == sorted(
        [c["feature"] for c in exp["contributions"]],
        key=lambda f: -abs(next(c["shap"] for c in exp["contributions"] if c["feature"] == f)))


def test_top_k_keeps_additivity(client):
    exp = client.post("/explain", json={"instances": [ROW], "top_k": 2}).json()["explanations"][0]
    assert len(exp["contributions"]) == 2
    total = exp["base_value"] + sum(c["shap"] for c in exp["contributions"]) \
        + exp["other_features_shap"]
    assert expit(total) == pytest.approx(exp["probability"], abs=1e-6)


def test_bad_input_is_refused(client):
    assert client.post("/predict", json={"instances": []}).status_code == 422
    assert client.post("/predict", json={"instances": [{**ROW, "extra": 1}]}).status_code == 422
    assert client.post("/predict", json={"instances": [{**ROW, "age": "old"}]}).status_code == 422


def test_missing_and_unknown_values_are_accepted_with_warnings(client):
    body = client.post("/predict", json={"instances": [{"age": 30, "plan": "ultra"}]})
    assert body.status_code == 200
    assert len(body.json()["predictions"][0]["warnings"]) >= 2


def test_prediction_log_and_metrics(client):
    client.post("/predict", json={"instances": [ROW, ROW]})
    lines = [json.loads(x) for x in client.log_path.read_text().splitlines()]
    assert len(lines) == 2 and lines[0]["features"]["plan"] == "basic"
    text = client.get("/metrics").text
    assert 'http_requests_total{path="/predict",status="200"}' in text
    assert "prediction_probability_count 2.0" in text

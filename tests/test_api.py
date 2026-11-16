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


def test_prediction_set_and_ids_in_log(client):
    body = client.post("/predict", json={"instances": [ROW], "ids": ["c-1"]}).json()
    assert set(body["predictions"][0]["prediction_set"]) <= {0, 1}
    assert json.loads(client.log_path.read_text().splitlines()[-1])["id"] == "c-1"
    bad = client.post("/predict", json={"instances": [ROW], "ids": ["a", "b"]})
    assert bad.status_code == 422


def test_grouped_explanation(client):
    exp = client.post("/explain", json={"instances": [ROW], "grouped": True}).json()
    item = {c["feature"]: c for c in exp["explanations"][0]["contributions"]}
    assert set(item) == {"age", "region", "money"}
    assert item["money"]["value"] == {"spend": 55.5, "plan": "basic"}
    total = exp["explanations"][0]["base_value"] + sum(c["shap"] for c in item.values())
    assert expit(total) == pytest.approx(exp["explanations"][0]["probability"], abs=1e-6)


def test_counterfactual_endpoint(client):
    body = client.post("/counterfactual", json={"instance": ROW}).json()
    assert {"probability", "threshold", "options", "note"} <= set(body)
    for option in body["options"]:
        assert option["probability"] < body["threshold"]


def test_api_key(trained):
    _, _, bundle = trained
    with TestClient(create_app(str(bundle), "", api_keys=["secret-1", "secret-2"])) as c:
        assert c.get("/health").status_code == 200
        assert c.post("/predict", json={"instances": [ROW]}).status_code == 401
        assert c.post("/predict", json={"instances": [ROW]},
                      headers={"X-API-Key": "wrong"}).status_code == 401
        assert c.get("/model-info").status_code == 401
        assert c.post("/explain", json={"instances": [ROW]},
                      headers={"X-API-Key": "secret-2"}).status_code == 200


def test_shadow_model_is_logged_and_hidden(trained, tmp_path):
    _, _, bundle = trained
    log = tmp_path / "log.jsonl"
    with TestClient(create_app(str(bundle), str(log), shadow_path=str(bundle))) as c:
        body = c.post("/predict", json={"instances": [ROW]})
        assert "shadow" not in body.text
        rec = json.loads(log.read_text().splitlines()[-1])
        assert rec["shadow_probability"] == pytest.approx(rec["probability"])
        assert "shadow_label_disagreement_total 0.0" in c.get("/metrics").text


def test_decide_endpoint(trained, campaign):
    _, _, bundle = trained
    _, _, uplift_bundle = campaign
    with TestClient(create_app(str(bundle), "", uplift_path=str(uplift_bundle))) as c:
        body = c.post("/decide", json={"instances": [ROW, {**ROW, "plan": "pro"}],
                                       "top_k": 4}).json()
        for d in body["decisions"]:
            total = d["benefit_base_value"] + sum(x["shap"] for x in d["benefit_drivers"]) \
                + d["other_features_shap"]
            assert total == pytest.approx(d["benefit"], abs=1e-5)
            assert (d["decision"] == "offer") == (d["expected_profit_of_offer"] > 0)
        basic, pro = body["decisions"]
        assert basic["benefit"] > pro["benefit"]      # the simulated offer helps "basic" only
        assert 'decisions_total{decision=' in c.get("/metrics").text
        assert c.get("/model-info").json()["uplift_effect_is_simulated"] is True


def test_decide_without_uplift_model(client):
    assert client.post("/decide", json={"instances": [ROW]}).status_code == 503

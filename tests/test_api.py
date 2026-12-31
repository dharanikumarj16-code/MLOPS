from fastapi.testclient import TestClient

from app import app

client = TestClient(app)

SAMPLE_PAYLOAD = {
    "num__distance_km": 0.05,
    "num__scheduled_mins": -0.43,
    "num__dep_hour": -0.43,
    "num__day_of_week": 1.41,
    "num__rain_mm": 3.62,
    "num__hist_speed_kmph": -0.62,
    "cat__bus_type_express": 0,
    "cat__bus_type_sleeper": 1,
    "cat__bus_type_standard": 0,
    "cat__route_id_CHN_CBE": 0,
    "cat__route_id_MDU_CBE": 0,
    "cat__route_id_VPM_CBE": 1,
}


def test_health():
    res = client.get("/health")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "ok"
    assert "model" in body


def test_predict_and_metrics():
    before = client.get("/metrics").json()["total_predictions"]

    res = client.post("/predict", json=SAMPLE_PAYLOAD)
    assert res.status_code == 200
    body = res.json()
    assert 0.0 <= body["delayed_prob"] <= 1.0
    assert body["prediction"] in (0, 1)

    after = client.get("/metrics").json()["total_predictions"]
    assert after == before + 1


def test_predict_invalid_payload():
    res = client.post("/predict", json={"num__distance_km": "not-a-number"})
    assert res.status_code == 422

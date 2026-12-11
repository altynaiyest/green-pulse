from fastapi.testclient import TestClient

from greenpulse.api.main import app

client = TestClient(app)

SMOGGY = {"pm25": 220.0, "pm10": 260.0, "so2": 40.0, "no2": 95.0, "co": 3000.0, "o3": 10.0, "temp": -3.0,
          "pres": 1024.0, "dewp": -6.0, "rain": 0.0, "wspm": 0.9, "night_noon_ratio": 1.4}
CLEAN = {"pm25": 12.0, "pm10": 25.0, "so2": 5.0, "no2": 20.0, "co": 400.0, "o3": 60.0, "temp": 2.0,
         "pres": 1030.0, "dewp": -20.0, "rain": 0.0, "wspm": 4.5, "night_noon_ratio": 0.9}


def test_health_ok():
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok" and body["model_loaded"] is True


def test_predict_returns_valid_schema():
    r = client.post("/predict", json=SMOGGY)
    assert r.status_code == 200
    body = r.json()
    assert 0.0 <= body["alert_probability"] <= 1.0
    assert body["level"] in {"low", "elevated", "high"}
    assert "sensor" in body["disclaimer"].lower()


def test_smog_day_scores_higher_than_clean_day():
    p_smog = client.post("/predict", json=SMOGGY).json()["alert_probability"]
    p_clean = client.post("/predict", json=CLEAN).json()["alert_probability"]
    assert p_smog > p_clean
    assert p_clean < 0.2


def test_negative_concentration_rejected():
    bad = {**SMOGGY, "pm25": -5}
    assert client.post("/predict", json=bad).status_code == 422


def test_missing_field_rejected():
    bad = {k: v for k, v in SMOGGY.items() if k != "temp"}
    assert client.post("/predict", json=bad).status_code == 422


def test_unknown_field_rejected():
    assert client.post("/predict", json={**SMOGGY, "station_id": "Dongsi"}).status_code == 422


def test_optional_fields_have_defaults():
    rec = {k: v for k, v in SMOGGY.items() if k not in ("rain", "night_noon_ratio")}
    assert client.post("/predict", json=rec).status_code == 200

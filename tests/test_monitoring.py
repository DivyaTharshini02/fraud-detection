from fastapi.testclient import TestClient
from app.main import app
from tests.test_api import valid_payload


def test_monitoring_endpoint_returns_expected_schema():
    with TestClient(app) as client:
        res = client.get("/monitoring")
        assert res.status_code == 200
        body = res.json()
        for key in (
            "sample_count",
            "recent_proba_mean",
            "train_proba_mean",
            "train_proba_std",
            "std_shifts",
            "tier_counts",
            "siu_rate",
            "alert_rate",
            "alerts",
            "status",
        ):
            assert key in body


def test_monitoring_records_prediction_and_metrics_expose_fraud_series():
    with TestClient(app) as client:
        pred_res = client.post("/predict_fraud?threshold=0.25", json=valid_payload())
        assert pred_res.status_code == 200

        mon_res = client.get("/monitoring")
        assert mon_res.status_code == 200
        assert mon_res.json()["sample_count"] >= 1

        met_res = client.get("/metrics")
        assert met_res.status_code == 200
        assert "fraud_triage_tier_total" in met_res.text
        assert "fraud_probability_distribution" in met_res.text
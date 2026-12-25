import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.main import OPTIMAL_THRESHOLD, app
from app.schemas import ClaimInput, FraudPredictionResponse


def valid_payload(**overrides):
    base = {
        "PolicyNumber": 1001,
        "RepNumber": 7,
        "Month": "Dec",
        "WeekOfMonth": 2,
        "DayOfWeek": "Wednesday",
        "MonthClaimed": "Jan",
        "WeekOfMonthClaimed": 1,
        "DayOfWeekClaimed": "Monday",
        "Year": 1994,
        "Age": 35,
        "Sex": "Male",
        "MaritalStatus": "Married",
        "AgeOfPolicyHolder": "31 to 35",
        "DriverRating": 1,
        "Make": "Honda",
        "VehicleCategory": "Sedan",
        "VehiclePrice": "20000 to 29000",
        "AgeOfVehicle": "3 years",
        "NumberOfCars": "1 vehicle",
        "PolicyType": "Sedan - Collision",
        "BasePolicy": "Collision",
        "Deductible": 400,
        "AccidentArea": "Urban",
        "Fault": "Policy Holder",
        "Days_Policy_Accident": "more than 30",
        "Days_Policy_Claim": "more than 30",
        "PastNumberOfClaims": "none",
        "PoliceReportFiled": "No",
        "WitnessPresent": "No",
        "AgentType": "External",
        "NumberOfSupplements": "none",
        "AddressChange_Claim": "no change",
    }
    base.update(overrides)
    return base


def test_predict_fraud_valid_payload():
    with TestClient(app) as client:
        res = client.post("/predict_fraud", json=valid_payload())
        assert res.status_code == 200, res.json()
        body = res.json()
        assert 0.0 <= body["fraud_probability"] <= 1.0
        assert body["threshold_used"] == OPTIMAL_THRESHOLD
        assert body["requires_review"] is (body["fraud_probability"] >= OPTIMAL_THRESHOLD)
        assert body["details"]["selected_feature_count"] == 35


@pytest.mark.parametrize(
    "overrides,expected_status",
    [
        ({"Age": 16, "AgeOfPolicyHolder": "16 to 17", "DriverRating": 1, "Deductible": 0}, 200),
        ({"Age": 110, "AgeOfPolicyHolder": "over 65", "DriverRating": 4, "Deductible": 5000}, 200),
        ({"Age": 15}, 422),
        ({"DriverRating": 99}, 422),
        ({"Deductible": -1}, 422),
    ],
)
def test_numeric_boundaries(overrides, expected_status):
    with TestClient(app) as client:
        res = client.post("/predict_fraud", json=valid_payload(**overrides))
        assert res.status_code == expected_status


@pytest.mark.parametrize("fault", ["Policy Holder", "Third Party"])
@pytest.mark.parametrize("witness", ["Yes", "No"])
@pytest.mark.parametrize("agent", ["External", "Internal"])
def test_categorical_combinations(fault, witness, agent):
    with TestClient(app) as client:
        res = client.post(
            "/predict_fraud",
            json=valid_payload(Fault=fault, WitnessPresent=witness, AgentType=agent),
        )
        assert res.status_code == 200


def test_days_policy_claim_accepts_1_to_7_and_rejects_invalid():
    with TestClient(app) as client:
        ok_res = client.post("/predict_fraud", json=valid_payload(Days_Policy_Claim="1 to 7"))
        assert ok_res.status_code == 200

    with pytest.raises(ValidationError):
        ClaimInput(**valid_payload(Days_Policy_Claim="2 to 3"))


def test_response_rejects_high_prob_auto_approve():
    with pytest.raises(ValidationError):
        FraudPredictionResponse(
            fraud_probability=0.45,
            requires_review=False,
            threshold_used=0.25,
            risk_tier="auto_approve",
            details={},
        )


def test_missing_required_field_returns_422():
    payload = valid_payload()
    del payload["WitnessPresent"]
    with TestClient(app) as client:
        res = client.post("/predict_fraud", json=payload)
        assert res.status_code == 422


def test_unknown_extra_field_returns_422():
    with TestClient(app) as client:
        res = client.post("/predict_fraud", json=valid_payload(UnexpectedField=123))
        assert res.status_code == 422


def test_root_serves_triage_ui():
    with TestClient(app) as client:
        res = client.get("/")
        assert res.status_code == 200
        assert "Fraud Claim Triage" in res.text


def test_threshold_override_keeps_manual_review_consistent():
    with TestClient(app) as client:
        res = client.post("/predict_fraud?threshold=0.25", json=valid_payload())
        assert res.status_code == 200
        data = res.json()
        assert data["threshold_used"] == 0.25
        assert "base_threshold" not in data["details"]
        if data["risk_tier"] == "auto_approve":
            assert data["requires_review"] is False
        else:
            assert data["requires_review"] is True


def test_predict_fraud_invalid_threshold():
    payload = valid_payload(Age=16, AgeOfPolicyHolder="16 to 17", Deductible=5000)
    with TestClient(app) as client:
        res = client.post("/predict_fraud?threshold=0.60", json=payload)
        assert res.status_code == 422
def test_monitoring_reflects_predictions_and_threshold_drift():
    with TestClient(app) as client:
        for _ in range(3):
            res = client.post(
                "/predict_fraud",
                json=valid_payload(Fault="Third Party", PoliceReportFiled="No", WitnessPresent="No"),
            )
            assert res.status_code == 200

        mon = client.get("/monitoring")
        assert mon.status_code == 200
        body = mon.json()
        assert body["sample_count"] >= 3
        assert "top_features" in body
        assert "threshold_drift" in body
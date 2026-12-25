from fastapi.testclient import TestClient

from app.main import app


def base_claim(**overrides) -> dict:
    claim = {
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
    claim.update(overrides)
    return claim


def test_high_risk_fraud_leaning_claim():
    high_risk_payload = base_claim(
        PolicyNumber=5001,
        Age=22,
        AgeOfPolicyHolder="21 to 25",
        DriverRating=4,
        Fault="Third Party",
        PoliceReportFiled="No",
        WitnessPresent="No",
        AgentType="External",
        PastNumberOfClaims="more than 4",
        NumberOfSupplements="more than 5",
        AddressChange_Claim="under 6 months",
        Days_Policy_Accident="1 to 7",
        Days_Policy_Claim="8 to 15",
    )
    with TestClient(app) as client:
        res = client.post("/predict_fraud", json=high_risk_payload)
        assert res.status_code == 200
        data = res.json()
        assert 0.0 <= data["fraud_probability"] <= 1.0
        assert data["requires_review"] is (data["fraud_probability"] >= data["threshold_used"])


def test_clear_legitimate_claim():
    legit_payload = base_claim(
        PolicyNumber=2002,
        Age=48,
        AgeOfPolicyHolder="41 to 50",
        DriverRating=1,
        Fault="Policy Holder",
        PoliceReportFiled="Yes",
        WitnessPresent="Yes",
        AgentType="Internal",
        PastNumberOfClaims="none",
        NumberOfSupplements="none",
        AddressChange_Claim="no change",
        Days_Policy_Accident="more than 30",
        Days_Policy_Claim="more than 30",
    )
    with TestClient(app) as client:
        res = client.post("/predict_fraud", json=legit_payload)
        assert res.status_code == 200
        data = res.json()
        assert 0.0 <= data["fraud_probability"] <= 1.0
        assert data["requires_review"] is (data["fraud_probability"] >= data["threshold_used"])


def test_exact_threshold_025_boundary():
    boundary_payload = base_claim(PolicyNumber=3003)
    with TestClient(app) as client:
        res = client.post("/predict_fraud?threshold=0.25", json=boundary_payload)
        assert res.status_code == 200
        data = res.json()
        proba = data["fraud_probability"]
        assert data["threshold_used"] == 0.25
        if proba >= 0.25:
            assert data["requires_review"] is True
            assert data["risk_tier"] == "high_priority_siu"
        else:
            assert data["requires_review"] is False
            assert data["risk_tier"] == "auto_approve"
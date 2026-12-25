from collections import deque
import pytest
from fastapi.testclient import TestClient

import app.main as app_main


@pytest.fixture
def client_with_isolated_state(monkeypatch):
    """Provide a fresh deque on app.state.recent_predictions and deterministic baseline stats."""
    test_history: deque[dict] = deque()

    with TestClient(app_main.app) as client:
        monkeypatch.setattr(app_main.app.state, "recent_predictions", test_history)

        bundle = getattr(app_main.app.state, "bundle", None)
        if isinstance(bundle, dict):
            updated_bundle = dict(bundle)
            updated_bundle["monitoring_baseline"] = {
                "proba_mean": 0.2383,
                "proba_std": 0.2267,
            }
            monkeypatch.setattr(app_main.app.state, "bundle", updated_bundle)

        yield client, test_history


def test_monitoring_sd_drift_alert(client_with_isolated_state):
    client, history = client_with_isolated_state
    # Mean = 0.90 vs baseline 0.2383 (std 0.2267) -> ~2.92 SD shifts (> 2.0)
    history.extend(
        {"proba": 0.90, "risk_tier": "auto_approve", "requires_review": False}
        for _ in range(10)
    )

    res = client.get("/monitoring")
    assert res.status_code == 200
    body = res.json()
    assert body["std_shifts"] > 2.0
    assert body["status"] == "alert"
    assert len(body["alerts"]) >= 1


def test_monitoring_siu_rate_alert(client_with_isolated_state):
    client, history = client_with_isolated_state
    # 2 of 10 = 20% high_priority_siu (> 15%), mean = 0.2383 (0.00 SD shift), alert_rate = 20% (<= 60%)
    history.extend(
        [
            {"proba": 0.65, "risk_tier": "high_priority_siu", "requires_review": True},
            {"proba": 0.65, "risk_tier": "high_priority_siu", "requires_review": True},
        ]
        + [
            {"proba": 0.135375, "risk_tier": "auto_approve", "requires_review": False}
            for _ in range(8)
        ]
    )

    res = client.get("/monitoring")
    assert res.status_code == 200
    body = res.json()
    assert body["siu_rate"] > 0.15
    assert body["status"] == "alert"
    assert any("siu" in str(a).lower() for a in body["alerts"])


def test_monitoring_alert_rate_threshold_alert(client_with_isolated_state):
    client, history = client_with_isolated_state
    # 7 of 10 = 70% requires_review (> 60%), 0% SIU (<= 15%), mean = 0.2383 (0.00 SD shift)
    history.extend(
        [{"proba": 0.20, "risk_tier": "manual_review", "requires_review": True} for _ in range(7)]
        + [
            {"proba": 0.327714, "risk_tier": "auto_approve", "requires_review": False}
            for _ in range(3)
        ]
    )

    res = client.get("/monitoring")
    assert res.status_code == 200
    body = res.json()
    assert body["alert_rate"] > 0.60
    assert body["status"] == "alert"
    assert len(body["alerts"]) >= 1
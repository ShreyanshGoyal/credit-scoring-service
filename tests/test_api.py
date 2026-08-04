from fastapi.testclient import TestClient

from src.serving.app import app

# This creates a test client. Notice that it will run lifespan events.
# We need ARTIFACTS_DIR to be correctly set, which defaults to artifacts/

def test_health():
    with TestClient(app) as client:
        response = client.get("/health")
        assert response.status_code == 200
        assert response.json()["status"] == "healthy"
        assert "model_version" in response.json()

def test_score():
    with TestClient(app) as client:
        response = client.post("/score", json={
            "age": 35,
            "duration": 24,
            "credit_amount": 3000,
            "checking_status": "<0",
            "credit_history": "existing paid",
            "purpose": "car (new)",
            "savings_status": "<100",
            "employment": "1<=X<4"
        })
        assert response.status_code == 200
        data = response.json()
        assert 0.0 <= data["probability"] <= 1.0
        assert data["risk_tier"] in ["LOW", "MEDIUM", "HIGH"]
        assert "model_version" in data

def test_score_invalid_input():
    with TestClient(app) as client:
        response = client.post("/score", json={
            "age": 35, # missing other fields
        })
        assert response.status_code == 422 # Validation error

def test_metrics():
    with TestClient(app) as client:
        # Fire a score request to populate metrics
        client.post("/score", json={
            "age": 35,
            "duration": 24,
            "credit_amount": 3000,
            "checking_status": "<0",
            "credit_history": "existing paid",
            "purpose": "car (new)",
            "savings_status": "<100",
            "employment": "1<=X<4"
        })
        
        response = client.get("/metrics")
        assert response.status_code == 200
        data = response.json()
        assert data["request_count"] > 0
        assert data["latency_ms_p50"] >= 0
        assert "feature_drift" in data

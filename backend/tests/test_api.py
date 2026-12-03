import uuid

from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def _auth_headers():
    email = f"api-user-{uuid.uuid4().hex[:8]}@example.com"
    res = client.post(
        "/api/v1/auth/register",
        json={
            "name": "API Test User",
            "email": email,
            "password": "StrongPass123!",
        },
    )
    assert res.status_code == 200, res.text
    return {"Authorization": f"Bearer {res.json()['token']}"}


def test_health_and_root_endpoints():
    health_response = client.get("/health")
    assert health_response.status_code == 200
    body = health_response.json()
    assert body["status"] == "ok"
    assert body["app"] == "Health Insurance AI"

    root_response = client.get("/")
    assert root_response.status_code == 200
    assert "docs" in root_response.json()


def test_predict_quote_endpoint():
    headers = _auth_headers()
    payload = {
        "age": 35,
        "sex": "female",
        "bmi": 28.5,
        "children": 2,
        "smoker": False,
        "region": "southwest",
    }

    response = client.post("/api/v1/predict/quote", headers=headers, json=payload)
    assert response.status_code == 200, response.text
    data = response.json()
    assert data["status"] == "success"
    assert data["premium_estimate"] > 0
    assert 0.0 <= data["risk_score"] <= 1.0
    assert data["rf_premium_estimate"] > 0
    assert data["xgb_premium_estimate"] > 0
    assert "cohort_name" in data["cohort"]
    assert "contributions" in data["shap_explainability"]

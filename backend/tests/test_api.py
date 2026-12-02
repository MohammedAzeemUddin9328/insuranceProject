from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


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
    payload = {
        "age": 35,
        "sex": "female",
        "bmi": 28.5,
        "children": 2,
        "smoker": False,
        "region": "southwest",
    }

    response = client.post("/api/v1/predict/quote", json=payload)
    assert response.status_code == 200, response.text
    data = response.json()
    assert data["status"] == "success"
    assert "premium_estimate" in data
    assert "risk_score" in data
    assert data["premium_estimate"] > 0

import uuid

from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_auth_register_and_login():
    email = f"testuser-{uuid.uuid4().hex[:8]}@example.com"

    register = client.post(
        "/api/v1/auth/register",
        json={
            "name": "Test User",
            "email": email,
            "password": "StrongPass123!",
        },
    )
    assert register.status_code == 200, register.text
    data = register.json()
    assert data["email"] == email
    assert "token" in data

    login = client.post(
        "/api/v1/auth/login",
        json={
            "email": email,
            "password": "StrongPass123!",
        },
    )
    assert login.status_code == 200, login.text
    assert "token" in login.json()

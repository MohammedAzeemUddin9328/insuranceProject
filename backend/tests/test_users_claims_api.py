import uuid

from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_users_and_claims_endpoints():
    email = f"alice-{uuid.uuid4().hex[:8]}@example.com"

    register = client.post(
        "/api/v1/auth/register",
        json={
            "name": "Alice Johnson",
            "email": email,
            "password": "StrongPass123!",
        },
    )
    assert register.status_code == 200, register.text
    token = register.json()["token"]
    headers = {"Authorization": f"Bearer {token}"}

    unauthenticated = client.get("/api/v1/users")
    assert unauthenticated.status_code == 401

    create_user = client.post(
        "/api/v1/users",
        headers=headers,
        json={
            "name": "Alice Johnson",
            "email": email,
            "age": 30,
            "city": "New York",
            "phone": "+1-555-1111",
        },
    )
    assert create_user.status_code == 200, create_user.text
    user = create_user.json()
    assert user["email"] == email

    list_users = client.get("/api/v1/users", headers=headers)
    assert list_users.status_code == 200
    assert len(list_users.json()["items"]) >= 1

    create_claim = client.post(
        "/api/v1/claims",
        headers=headers,
        json={
            "user_id": user["id"],
            "claim_type": "hospitalization",
            "amount": 2500.0,
            "status": "submitted",
            "description": "Emergency care",
        },
    )
    assert create_claim.status_code == 200, create_claim.text
    claim = create_claim.json()
    assert claim["claim_type"] == "hospitalization"

    list_claims = client.get("/api/v1/claims", headers=headers)
    assert list_claims.status_code == 200
    assert len(list_claims.json()["items"]) >= 1

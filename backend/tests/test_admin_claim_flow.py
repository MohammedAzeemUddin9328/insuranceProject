import uuid

from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_admin_claim_approval_flow():
    admin_email = f"admin-{uuid.uuid4().hex[:8]}@example.com"
    user_email = f"member-{uuid.uuid4().hex[:8]}@example.com"

    admin_register = client.post(
        "/api/v1/auth/register",
        json={
            "name": "Admin User",
            "email": admin_email,
            "password": "StrongPass123!",
            "role": "admin",
        },
    )
    assert admin_register.status_code == 200, admin_register.text
    admin_token = admin_register.json()["token"]
    admin_headers = {"Authorization": f"Bearer {admin_token}"}

    user_register = client.post(
        "/api/v1/auth/register",
        json={
            "name": "Member User",
            "email": user_email,
            "password": "StrongPass123!",
        },
    )
    assert user_register.status_code == 200, user_register.text
    user_token = user_register.json()["token"]
    user_headers = {"Authorization": f"Bearer {user_token}"}

    claim = client.post(
        "/api/v1/claims",
        headers=user_headers,
        json={
            "user_id": "user_123",
            "claim_type": "hospitalization",
            "amount": 3200.0,
            "status": "submitted",
            "description": "Emergency care",
        },
    )
    assert claim.status_code == 200, claim.text
    claim_id = claim.json()["id"]

    admin_claims = client.get("/api/v1/admin/claims", headers=admin_headers)
    assert admin_claims.status_code == 200
    assert len(admin_claims.json()["items"]) >= 1

    update = client.patch(
        f"/api/v1/claims/{claim_id}/status",
        headers=admin_headers,
        json={"status": "approved", "reviewer": "Admin User"},
    )
    assert update.status_code == 200, update.text
    assert update.json()["status"] == "approved"

    unauthorized = client.patch(
        f"/api/v1/claims/{claim_id}/status",
        headers=user_headers,
        json={"status": "rejected", "reviewer": "Member User"},
    )
    assert unauthorized.status_code == 403

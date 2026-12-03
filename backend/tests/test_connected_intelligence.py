import uuid

from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def _get_headers():
    email = f"intel-{uuid.uuid4().hex[:8]}@example.com"
    res = client.post(
        "/api/v1/auth/register",
        json={
            "name": "Clinical Test User",
            "email": email,
            "password": "StrongPass123!",
        },
    )
    assert res.status_code == 200, res.text
    return {"Authorization": f"Bearer {res.json()['token']}"}


HIGH_RISK_PROFILE = {
    "age": 54,
    "sex": "male",
    "bmi": 34.2,
    "children": 2,
    "smoker": True,
    "region": "southeast",
    "systolic_bp": 154.0,
    "diastolic_bp": 94.0,
    "fasting_glucose": 156.0,
    "hba1c": 7.4,
    "cholesterol": 265.0,
    "triglycerides": 280.0,
    "physical_activity_level": "sedentary",
    "alcohol_use": "moderate",
    "chronic_conditions": 2,
}

LOW_RISK_PROFILE = {
    "age": 28,
    "sex": "female",
    "bmi": 22.0,
    "children": 0,
    "smoker": False,
    "region": "northwest",
    "systolic_bp": 112.0,
    "diastolic_bp": 72.0,
    "fasting_glucose": 86.0,
    "hba1c": 5.1,
    "cholesterol": 168.0,
    "triglycerides": 95.0,
    "physical_activity_level": "active",
    "alcohol_use": "none",
    "chronic_conditions": 0,
}


def test_connected_assess_and_risk_affects_premium():
    headers = _get_headers()

    high_res = client.post("/assess", headers=headers, json=HIGH_RISK_PROFILE)
    low_res = client.post("/api/v1/predict/assess", headers=headers, json=LOW_RISK_PROFILE)
    assert high_res.status_code == 200, high_res.text
    assert low_res.status_code == 200, low_res.text

    high_data = high_res.json()
    low_data = low_res.json()

    assert high_data["premium_estimate"] > low_data["premium_estimate"]
    assert high_data["risk_score"] > low_data["risk_score"]
    assert high_data["risk_tier"] in {"High", "Very High"}
    assert len(high_data["clinical_flags"]) >= 3
    assert len(high_data["shap_explainability"]["contributions"]) >= 3
    assert len(high_data["scientific_evidence"]) >= 3
    assert len(high_data["sensitivity"]) >= 3
    assert "is_anomaly" in high_data["anomaly"]


def test_what_if_conversational_and_multi_scenario():
    headers = _get_headers()
    res = client.post(
        "/api/v1/predict/what-if",
        headers=headers,
        json={
            "baseline": HIGH_RISK_PROFILE,
            "prompt": "What if I quit smoking, lower BMI to 24, and become active?",
            "scenarios": [
                {"name": "Only Quit Smoking", "overrides": {"smoker": False}},
            ],
        },
    )
    assert res.status_code == 200, res.text
    data = res.json()
    assert len(data["scenarios"]) == 2
    for sc in data["scenarios"]:
        assert sc["annual_savings"] > 0
        assert sc["risk_delta"] < 0


def test_reverse_optimization_preserves_uncontrollables():
    headers = _get_headers()
    res = client.post(
        "/api/v1/predict/reverse-optimize",
        headers=headers,
        json={
            "baseline": HIGH_RISK_PROFILE,
            "target_premium": 6500.0,
        },
    )
    assert res.status_code == 200, res.text
    data = res.json()
    assert "age" in data["uncontrollable_factors_preserved"]
    assert len(data["plans"]) >= 2
    assert data["plans"][-1]["savings"] > 0


def test_cohorts_and_risk_pool_simulator():
    headers = _get_headers()
    cohorts_res = client.get("/api/v1/predict/cohorts", headers=headers)
    assert cohorts_res.status_code == 200, cohorts_res.text
    assert len(cohorts_res.json()["cohorts"]) == 5

    pool_res = client.post(
        "/api/v1/predict/cohort-pool",
        headers=headers,
        json={
            "pool_size": 300,
            "smoker_rate": 0.25,
            "sedentary_rate": 0.40,
            "wellness_adoption_rate": 0.50,
            "expense_loading_pct": 0.15,
        },
    )
    assert pool_res.status_code == 200, pool_res.text
    pool = pool_res.json()
    assert pool["total_claims_savings"] > 0
    assert pool["per_member_premium_savings"] > 0

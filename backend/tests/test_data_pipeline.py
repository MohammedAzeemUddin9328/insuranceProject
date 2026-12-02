from pathlib import Path

import pandas as pd

from app.data.dataset import generate_health_insurance_dataset
from app.services.premium_service import PremiumService


def test_generate_health_insurance_dataset(tmp_path):
    output_path = tmp_path / "insurance.csv"
    df = generate_health_insurance_dataset(n_samples=200, output_path=output_path)

    assert isinstance(df, pd.DataFrame)
    assert len(df) == 200
    assert {"age", "sex", "bmi", "children", "smoker", "region", "charges"}.issubset(df.columns)
    assert output_path.exists()


def test_premium_service_persists_and_reuses_artifact(tmp_path):
    model_path = tmp_path / "premium_model.joblib"
    service = PremiumService(model_path=model_path)

    service.ensure_model()
    assert model_path.exists()

    profile = {
        "age": 35,
        "sex": "female",
        "bmi": 28.5,
        "children": 2,
        "smoker": False,
        "region": "southwest",
    }

    first = service.predict(profile)
    second_service = PremiumService(model_path=model_path)
    second = second_service.predict(profile)

    assert first > 0
    assert second > 0
    assert abs(first - second) < 5

import pandas as pd

from app.ml.premium_model import PremiumModelTrainer
from app.ml.risk_model import RiskModelTrainer


def test_premium_model_training_and_prediction():
    trainer = PremiumModelTrainer()
    df = trainer.build_synthetic_dataset(n_samples=200, seed=42)

    model = trainer.fit(df.drop(columns=["charges"]), df["charges"])
    preds = trainer.predict(df.drop(columns=["charges"]).head(5))

    assert model is not None
    assert len(preds) == 5
    assert (preds >= 0).all()


def test_risk_model_training_and_prediction():
    trainer = RiskModelTrainer()
    df = trainer.build_synthetic_dataset(n_samples=200, seed=42)

    model = trainer.fit(df.drop(columns=["risk_label"]), df["risk_label"])
    preds = trainer.predict(df.drop(columns=["risk_label"]).head(5))

    assert model is not None
    assert len(preds) == 5
    assert set(preds.unique()).issubset({0, 1})

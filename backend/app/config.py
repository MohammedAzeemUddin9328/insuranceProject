"""
App configuration via environment variables.
backend/app/config.py:1
"""
from typing import List

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_name: str = "Health Insurance AI"
    app_env: str = "development"
    app_version: str = "1.0.0"
    mongodb_uri: str = "mongodb://localhost:27017"
    database_name: str = "health_insurance_ai"
    secret_key: str = "change-this-to-a-strong-random-secret-key-min-32-chars"
    algorithm: str = "HS256"
    access_token_expire_minutes: int = 60
    cors_origins: str = "http://localhost:3000,http://127.0.0.1:3000,http://localhost:5173,http://localhost:8501"
    allow_admin_registration: bool = True
    disclaimer: str = "Predictions are decision-support estimates and not actual insurance underwriting decisions."

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="allow",
    )

    def get_cors_origins(self) -> List[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]


settings = Settings()

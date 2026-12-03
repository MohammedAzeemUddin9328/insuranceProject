"""
FastAPI entry point.
backend/app/main.py:1
"""
import logging
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import settings

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description="AI-Driven Intelligent Health Insurance Premium Optimization and Risk Assessment System. "
                "Predictions are decision-support estimates and not actual insurance underwriting decisions.",
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.get_cors_origins(),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health", tags=["Health"])
def health_check():
    """Health-check endpoint required by spec."""
    return {
        "status": "ok",
        "app": settings.app_name,
        "version": settings.app_version,
        "env": settings.app_env,
        "disclaimer": settings.disclaimer,
    }


@app.get("/", tags=["Root"])
def root():
    return {
        "message": f"{settings.app_name} API is running",
        "docs": "/docs",
        "redoc": "/redoc",
        "health": "/health",
        "disclaimer": settings.disclaimer,
    }


from app.api import admin, auth, claims, predictions, users

app.include_router(predictions.router)
app.include_router(predictions.compat_router)
app.include_router(users.router)
app.include_router(claims.router)
app.include_router(admin.router)
app.include_router(auth.router)
app.include_router(auth.compat_router)

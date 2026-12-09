"""Application configuration classes for SmartBiz."""

from __future__ import annotations

import os
from datetime import timedelta
from pathlib import Path
from typing import Any

BASE_DIR = Path(__file__).resolve().parent


def _normalize_database_url(raw_url: str | None) -> str:
    """Normalize PostgreSQL URLs for SQLAlchemy 2.x compatibility."""
    if not raw_url:
        return f"sqlite:///{BASE_DIR / 'instance' / 'smartbiz_dev.db'}"
    if raw_url.startswith("postgres://"):
        return raw_url.replace("postgres://", "postgresql://", 1)
    return raw_url


def _build_engine_options(db_url: str) -> dict[str, Any]:
    """Build SQLAlchemy engine options appropriate for the database backend."""
    if db_url.startswith("sqlite"):
        return {"pool_pre_ping": True, "pool_recycle": 300}

    return {
        "pool_pre_ping": True,
        "pool_recycle": 300,
        "pool_size": int(os.environ.get("DB_POOL_SIZE", "5")),
        "max_overflow": int(os.environ.get("DB_MAX_OVERFLOW", "10")),
        "connect_args": {
            "sslmode": os.environ.get("DB_SSLMODE", "require"),
            "connect_timeout": 10,
        },
    }


class BaseConfig:
    """Shared base configuration across all environments."""

    APP_NAME: str = "SmartBiz"
    SECRET_KEY: str = os.environ.get("SECRET_KEY", "dev-insecure-change-me-in-production")

    # Database
    SQLALCHEMY_DATABASE_URI: str = _normalize_database_url(os.environ.get("DATABASE_URL"))
    SQLALCHEMY_ENGINE_OPTIONS: dict[str, Any] = _build_engine_options(SQLALCHEMY_DATABASE_URI)
    SQLALCHEMY_TRACK_MODIFICATIONS: bool = False

    # Supabase Storage (Private bucket + signed URLs)
    SUPABASE_URL: str = os.environ.get("SUPABASE_URL", "")
    SUPABASE_SERVICE_ROLE_KEY: str = os.environ.get("SUPABASE_SERVICE_ROLE_KEY", "")
    SUPABASE_STORAGE_BUCKET: str = os.environ.get("SUPABASE_STORAGE_BUCKET", "visiting-cards")
    SUPABASE_SIGNED_URL_EXPIRY: int = int(os.environ.get("SUPABASE_SIGNED_URL_EXPIRY", "300"))

    # Upload & Image Constraints
    MAX_CONTENT_LENGTH: int = 12 * 1024 * 1024  # 12 MB total request (front + back + form)
    MAX_IMAGE_SIZE_BYTES: int = 5 * 1024 * 1024  # 5 MB per image
    MAX_IMAGE_DIMENSION: int = 1600
    ALLOWED_IMAGE_EXTENSIONS: set[str] = {"jpg", "jpeg", "png", "webp"}
    ALLOWED_MIME_TYPES: set[str] = {"image/jpeg", "image/png", "image/webp"}

    # OCR Engine Settings
    OCR_ENGINE: str = os.environ.get("OCR_ENGINE", "auto")
    OCR_LANGUAGES: list[str] = ["en"]
    OCR_GPU: bool = False
    OCR_CONFIDENCE_THRESHOLD: float = float(os.environ.get("OCR_CONFIDENCE_THRESHOLD", "0.60"))
    OCR_MODEL_DIR: str = os.environ.get("OCR_MODEL_DIR", str(BASE_DIR / ".ocr_models"))

    # Single-Admin Authentication (loaded from environment variables)
    ADMIN_USERNAME: str = os.environ.get("ADMIN_USERNAME", "")
    ADMIN_PASSWORD_HASH: str = os.environ.get("ADMIN_PASSWORD_HASH", "")
    LOGIN_LOCKOUT_ATTEMPTS: int = int(os.environ.get("LOGIN_LOCKOUT_ATTEMPTS", "5"))
    LOGIN_LOCKOUT_SECONDS: int = int(os.environ.get("LOGIN_LOCKOUT_SECONDS", "300"))

    # Session & Security
    SESSION_COOKIE_HTTPONLY: bool = True
    SESSION_COOKIE_SAMESITE: str = "Lax"
    REMEMBER_COOKIE_HTTPONLY: bool = True
    REMEMBER_COOKIE_DURATION: timedelta = timedelta(days=14)
    WTF_CSRF_ENABLED: bool = True
    WTF_CSRF_TIME_LIMIT: int = 3600

    # Rate Limiting
    RATELIMIT_STORAGE_URI: str = os.environ.get("RATELIMIT_STORAGE_URI", "memory://")
    RATELIMIT_HEADERS_ENABLED: bool = True
    RATELIMIT_DEFAULT: str = "200 per hour"

    # Pagination & Duplicate Detection
    CONTACTS_PER_PAGE: int = 25
    MAX_CONTACTS_PER_PAGE: int = 100
    FUZZY_DUPLICATE_THRESHOLD: float = 0.80

    # Logging
    LOG_LEVEL: str = os.environ.get("LOG_LEVEL", "INFO")


class DevelopmentConfig(BaseConfig):
    """Local development configuration."""

    DEBUG: bool = True
    SESSION_COOKIE_SECURE: bool = False
    REMEMBER_COOKIE_SECURE: bool = False
    LOG_LEVEL: str = os.environ.get("LOG_LEVEL", "DEBUG")


class ProductionConfig(BaseConfig):
    """Production configuration for Render deployment."""

    DEBUG: bool = False
    SESSION_COOKIE_SECURE: bool = True
    REMEMBER_COOKIE_SECURE: bool = True
    PREFERRED_URL_SCHEME: str = "https"

    @classmethod
    def validate(cls) -> None:
        """Fail fast if mandatory production environment variables are missing."""
        required_vars = [
            "SECRET_KEY",
            "DATABASE_URL",
            "SUPABASE_URL",
            "SUPABASE_SERVICE_ROLE_KEY",
            "SUPABASE_STORAGE_BUCKET",
            "ADMIN_USERNAME",
            "ADMIN_PASSWORD_HASH",
        ]
        missing = [var for var in required_vars if not os.environ.get(var)]
        if missing:
            raise RuntimeError(
                f"Missing required production environment variables: {', '.join(missing)}"
            )
        if os.environ.get("SECRET_KEY") == "dev-insecure-change-me-in-production":
            raise RuntimeError("SECRET_KEY must be set to a strong random value in production.")


class TestingConfig(BaseConfig):
    """Automated test suite configuration."""

    TESTING: bool = True
    DEBUG: bool = True
    WTF_CSRF_ENABLED: bool = False
    RATELIMIT_ENABLED: bool = False
    SQLALCHEMY_DATABASE_URI: str = "sqlite:///:memory:"
    SQLALCHEMY_ENGINE_OPTIONS: dict[str, Any] = {"pool_pre_ping": True, "pool_recycle": 300}
    SESSION_COOKIE_SECURE: bool = False


config_by_name: dict[str, type[BaseConfig]] = {
    "development": DevelopmentConfig,
    "production": ProductionConfig,
    "testing": TestingConfig,
}

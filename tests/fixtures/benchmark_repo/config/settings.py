"""Application configuration and environment settings."""

from dataclasses import dataclass


@dataclass
class AppSettings:
    """Core application settings and runtime constants."""
    APP_NAME: str = "AuthEngine"
    ENVIRONMENT: str = "production"
    JWT_SECRET_KEY: str = "test-secret-key-for-jwt-signing"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 60
    DB_POOL_SIZE: int = 10
    SQLITE_PATH: str = "app_data.db"

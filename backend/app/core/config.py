"""
Application configuration loaded from environment variables / .env file.
Looks for .env in the project root (one level above backend/).
"""

from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import Field

# Resolve the project root: backend/app/core/config.py → 3 levels up
_PROJECT_ROOT = Path(__file__).resolve().parents[3]
_ENV_FILE = _PROJECT_ROOT / ".env"


class Settings(BaseSettings):
    # LLM — set whichever key you have; llm_client.py picks the first available
    openai_api_key: str = Field(default="", alias="OPENAI_API_KEY")
    anthropic_api_key: str = Field(default="", alias="ANTHROPIC_API_KEY")
    gemini_api_key: str = Field(default="", alias="GEMINI_API_KEY")
    groq_api_key: str = Field(default="", alias="GROQ_API_KEY")

    # Default model name — each backend in llm_client.py applies its own
    # fallback if this value is not a valid model for that provider.
    llm_model: str = Field(default="gpt-4o-mini", alias="LLM_MODEL")

    # MongoDB
    mongo_uri: str = Field(default="mongodb://localhost:27017", alias="MONGO_URI")
    mongo_db_name: str = Field(default="ieee_paper_generator", alias="MONGO_DB_NAME")

    # Academic APIs
    semantic_scholar_api_key: str = Field(default="", alias="SEMANTIC_SCHOLAR_API_KEY")
    crossref_email: str = Field(default="noreply@example.com", alias="CROSSREF_EMAIL")

    # App
    app_env: str = Field(default="development", alias="APP_ENV")
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")
    auth_secret_key: str = Field(
        default="dev-ieee-paper-auth-secret-change-in-prod",
        alias="AUTH_SECRET_KEY",
    )

    model_config = SettingsConfigDict(
        env_file=str(_ENV_FILE),
        env_file_encoding="utf-8",
        populate_by_name=True,
        extra="ignore",
    )


settings = Settings()

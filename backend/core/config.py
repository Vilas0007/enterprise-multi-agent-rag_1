from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # Application settings
    app_name: str = "Enterprise Multi-Agent RAG Platform"
    app_env: str = "development"

    # Security settings
    secret_key: str = "development-only-change-this-secret"
    access_token_expire_minutes: int = 30

    # Database settings
    database_url: str = "sqlite:///./enterprise_rag.db"

    # Document upload settings
    upload_dir: str = "data/uploads"
    max_upload_size_mb: int = 20

    # Frontend settings
    frontend_api_url: str = "http://127.0.0.1:8000/api/v1"
    cors_origins: str = "http://localhost:8501,http://127.0.0.1:8501"

    # OpenAI settings
    openai_api_key: str | None = None
    embedding_model: str = "text-embedding-3-small"

    # Qdrant settings
    qdrant_path: str = "data/qdrant"
    qdrant_collection_name: str = "enterprise_documents"
    embedding_dimensions: int = 1536

    model_config = SettingsConfigDict(
        env_file=".env",
        extra="ignore",
    )

    @property
    def allowed_origins(self) -> list[str]:
        return [item.strip() for item in self.cors_origins.split(",") if item.strip()]

    @property
    def upload_path(self) -> Path:
        path = Path(self.upload_dir)
        path.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def qdrant_storage_path(self) -> Path:
        path = Path(self.qdrant_path)
        path.mkdir(parents=True, exist_ok=True)
        return path


settings = Settings()

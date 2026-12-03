from pydantic import Field, ValidationInfo, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application configuration loaded from environment variables."""

    app_name: str = "Palm Mind RAG API"
    app_version: str = "1.0.0"
    debug: bool = False

    database_url: str = "sqlite:///./palm_mind.db"

    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: str | None = None
    qdrant_collection: str = "documents"

    redis_url: str = "redis://localhost:6379/0"
    redis_conversation_ttl: int = Field(default=86400, gt=0)

    llm_provider: str = "groq"
    llm_model: str = "openai/gpt-oss-20b"
    llm_api_key: str | None = None
    llm_timeout_seconds: float = Field(default=30.0, gt=0)

    embedding_provider: str = "sentence-transformers"
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_dimension: int = Field(default=384, gt=0)
    retrieval_limit: int = Field(default=5, gt=0)
    chunk_size: int = Field(default=500, gt=0)
    chunk_overlap: int = Field(default=50, ge=0)

    @model_validator(mode="after")
    def validate_chunk_overlap(self) -> "Settings":
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("CHUNK_OVERLAP must be smaller than CHUNK_SIZE.")
        return self

    @field_validator("llm_model", "embedding_provider", "embedding_model", mode="before")
    @classmethod
    def use_defaults_for_blank_values(cls, value: str, info: ValidationInfo) -> str:
        if isinstance(value, str) and value.strip():
            return value.strip()
        defaults = {
            "llm_model": "openai/gpt-oss-20b",
            "embedding_provider": "sentence-transformers",
            "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
        }
        return defaults[info.field_name]

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )


settings = Settings()

from pydantic import computed_field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # -------------------------
    # App
    # -------------------------
    app_name: str
    app_env: str
    debug: bool

    # -------------------------
    # PostgreSQL
    # -------------------------
    postgres_host: str
    postgres_port: int
    postgres_db: str
    postgres_user: str
    postgres_password: str

    # -------------------------
    # Redis
    # -------------------------
    redis_host: str
    redis_port: int

    # -------------------------
    # Gemini
    # -------------------------
    google_api_key: str

    # -------------------------
    # RAG
    # -------------------------
    chunk_size: int
    chunk_overlap: int
    top_k: int
    cache_ttl: int

    # -------------------------
    # Ingestion
    # -------------------------
    uploads_dir: str = "./uploads"
    max_file_size_mb: int = 200

    # -------------------------
    # Langfuse
    # -------------------------
    langfuse_public_key: str = ""
    langfuse_secret_key: str = ""
    langfuse_host: str = "https://cloud.langfuse.com"

    model_config = SettingsConfigDict(
        env_file=".env",
        case_sensitive=False,
        extra="ignore",
    )

    @computed_field
    @property
    def database_url(self) -> str:
        return (
            f"postgresql+psycopg://"
            f"{self.postgres_user}:{self.postgres_password}"
            f"@{self.postgres_host}:{self.postgres_port}"
            f"/{self.postgres_db}"
        )

    @computed_field
    @property
    def redis_url(self) -> str:
        return f"redis://{self.redis_host}:{self.redis_port}"


settings = Settings()
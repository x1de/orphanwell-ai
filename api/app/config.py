from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    database_url: str = "postgresql+psycopg://orphanwell:orphanwell@localhost:5432/orphanwell"
    # Map crops and LiDAR chips live under ASSETS_BASE_URL/{cand_id}/. Today a local
    # folder served by the API; later S3 or R2 with no code change.
    assets_base_url: str = "http://localhost:8000/assets"
    assets_dir: str = "../data/assets"
    refit_debounce_seconds: float = 5.0
    cors_origins: list[str] = ["http://localhost:5173"]


@lru_cache
def get_settings() -> Settings:
    return Settings()

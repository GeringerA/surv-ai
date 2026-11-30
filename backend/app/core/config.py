"""Application configuration via Pydantic BaseSettings."""

from pathlib import Path
from typing import List
from pydantic_settings import BaseSettings, SettingsConfigDict


BACKEND_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """Runtime settings for SURV.AI backend."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    APP_NAME: str = "SURV.AI ML Platform"
    APP_VERSION: str = "1.0.0"

    DATA_DIR: Path = BACKEND_ROOT / "data"
    DATABASE_URL: str = f"sqlite:///{(BACKEND_ROOT / 'data' / 'survai.db').as_posix()}"

    CORS_ORIGINS: str = "http://localhost:3000,http://127.0.0.1:3000"
    USE_CELERY: bool = False
    REDIS_URL: str = "redis://localhost:6379/0"

    @property
    def pointclouds_dir(self) -> Path:
        return self.DATA_DIR / "pointclouds"

    @property
    def labels_dir(self) -> Path:
        return self.DATA_DIR / "labels"

    @property
    def checkpoints_dir(self) -> Path:
        return self.DATA_DIR / "checkpoints"

    @property
    def exports_dir(self) -> Path:
        return self.DATA_DIR / "exports"

    @property
    def cors_origin_list(self) -> List[str]:
        return [o.strip() for o in self.CORS_ORIGINS.split(",") if o.strip()]

    def ensure_dirs(self) -> None:
        """Create required runtime data directories."""
        for p in (
            self.DATA_DIR,
            self.pointclouds_dir,
            self.labels_dir,
            self.checkpoints_dir,
            self.exports_dir,
        ):
            p.mkdir(parents=True, exist_ok=True)


settings = Settings()
settings.ensure_dirs()

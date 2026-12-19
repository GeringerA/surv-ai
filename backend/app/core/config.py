"""Application configuration via Pydantic BaseSettings."""

from pathlib import Path
from typing import List
from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """Runtime settings for SURV.AI backend."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    APP_NAME: str = "SURV.AI ML Platform"
    APP_VERSION: str = "1.3.0"
    SURVAI_ENV: str = "development"
    DATA_DIR: Path = BACKEND_ROOT / "data"
    DATABASE_URL: str = f"sqlite:///{(BACKEND_ROOT / 'data' / 'survai.db').as_posix()}"
    CORS_ORIGINS: str = "http://localhost:3000,http://127.0.0.1:3000"
    API_KEY: str = ""
    AUTH_SECRET: str = ""
    GOOGLE_CLIENT_ID: str = ""
    GOOGLE_ALLOWED_DOMAINS: str = ""
    ALLOW_MODEL_DOWNLOADS: bool = False
    ALLOW_LOCAL_FILE_IMPORT: bool = False
    LOCAL_IMPORT_ALLOWED_DIR: str = ""
    ALLOW_WANDB_CHECKPOINT_UPLOAD: bool = False
    ENABLE_ADMIN_ROUTES: bool = False
    RATE_LIMIT_PER_MINUTE: int = 240
    INFERENCE_RATE_LIMIT_PER_MINUTE: int = 15
    MAX_UPLOAD_MB: int = 500
    USE_CELERY: bool = False
    REDIS_URL: str = "redis://localhost:6379/0"
    WANDB_API_KEY: str = ""
    WANDB_PROJECT: str = "survai-lidar"
    WANDB_ENTITY: str = ""
    WANDB_MODE: str = "online"

    pointclouds_dir = property(lambda self: self.DATA_DIR / "pointclouds")
    labels_dir = property(lambda self: self.DATA_DIR / "labels")
    checkpoints_dir = property(lambda self: self.DATA_DIR / "checkpoints")
    exports_dir = property(lambda self: self.DATA_DIR / "exports")
    wandb_dir = property(lambda self: self.DATA_DIR / "wandb")

    @property
    def is_production(self) -> bool:
        return self.SURVAI_ENV.strip().lower() == "production"

    @property
    def cors_origin_list(self) -> List[str]:
        return [o.strip() for o in self.CORS_ORIGINS.split(",") if o.strip()]

    def ensure_dirs(self) -> None:
        """Create required runtime data directories."""
        for p in (self.DATA_DIR, self.pointclouds_dir, self.labels_dir, self.checkpoints_dir, self.exports_dir, self.wandb_dir):
            p.mkdir(parents=True, exist_ok=True)


settings = Settings()
settings.ensure_dirs()

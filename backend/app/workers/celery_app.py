"""Celery configuration for distributed GPU worker deployment."""

from celery import Celery
from app.core.config import settings

celery_app = Celery(
    "survai_workers",
    broker=settings.REDIS_URL,
    backend=settings.REDIS_URL,
)

celery_app.conf.update(
    task_serializer="json",
    accept_content=["json"],
    result_serializer="json",
    timezone="UTC",
    enable_utc=True,
    task_routes={
        "app.workers.inference_worker.*": {"queue": "gpu"},
        "app.workers.training_worker.*": {"queue": "gpu"},
    },
)

"""FastAPI application entrypoint for SURV.AI ML Platform."""

from contextlib import asynccontextmanager
import threading

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import annotations, auth, collab, datasets, health, inference, pointclouds, projects, training
from app.core.config import settings
from app.core.database import SessionLocal, init_db
from app.core.security import api_key_middleware, rate_limit_middleware, security_headers_middleware
from app.services.interpolator import warmup_cuda_superres
from app.services.seed_demo import seed_initial_data


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    with SessionLocal() as db:
        seed_initial_data(db)
    threading.Thread(target=warmup_cuda_superres, daemon=True).start()
    yield


app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    lifespan=lifespan,
    docs_url=None if settings.is_production else "/docs",
    redoc_url=None if settings.is_production else "/redoc",
    openapi_url=None if settings.is_production else "/openapi.json",
)
app.middleware("http")(api_key_middleware)
app.middleware("http")(rate_limit_middleware)
app.middleware("http")(security_headers_middleware)
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list,
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type", "X-API-Key"],
)
for mod in (health, auth, collab, projects, pointclouds, annotations, datasets, training, inference):
    app.include_router(mod.router)

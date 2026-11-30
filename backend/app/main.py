"""FastAPI application entrypoint for SURV.AI ML Platform."""

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import annotations, datasets, health, inference, pointclouds, projects, training
from app.core.config import settings
from app.core.database import SessionLocal, init_db
from app.services.seed_demo import seed_initial_data


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    db = SessionLocal()
    try:
        seed_initial_data(db)
    finally:
        db.close()
    yield


app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list + ["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(health.router)
app.include_router(projects.router)
app.include_router(pointclouds.router)
app.include_router(annotations.router)
app.include_router(datasets.router)
app.include_router(training.router)
app.include_router(inference.router)

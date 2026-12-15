"""Server-side inference execution and WebSocket streaming routes."""

import time
from pathlib import Path
from typing import List, Optional

import numpy as np
from fastapi import APIRouter, Depends, Query, WebSocket
from sqlalchemy.orm import Session
from starlette.concurrency import run_in_threadpool

from app.api.routes._helpers import get_layer, get_or_404, replace_ai_geometries, save_layer_labels, ws_stream_loop
from app.core.config import settings
from app.core.database import get_db
from app.core.security import verify_ws_api_key
from app.ml.inference.engine import run_cad_vectorization
from app.ml.inference.gen8_bridge import run_gen8_extraction
from app.models.entities import InferenceJob, PointCloud, PointLabelLayer
from app.schemas.api import GeometryOut, InferenceJobOut, InferenceStartRequest
from app.services.pointcloud_io import load_label_array, load_npz_cache
from app.workers.inference_worker import execute_inference_job, run_inference_task
from app.workers.job_manager import job_hub

router = APIRouter(prefix="/api/inference", tags=["inference"])


@router.post("/run", response_model=InferenceJobOut)
def start_inference(payload: InferenceStartRequest, db: Session = Depends(get_db)):
    get_or_404(db, PointCloud, payload.point_cloud_id)
    job = InferenceJob(
        point_cloud_id=payload.point_cloud_id, model_id=payload.model_id,
        status="queued", progress=0.0, stage="Queued", logs=["Queued server-side inference job..."],
    )
    db.add(job)
    db.commit()
    db.refresh(job)

    args = (job.id, payload.point_cloud_id, payload.model_id, payload.run_vectorization, payload.runtime)
    if settings.USE_CELERY:
        run_inference_task.delay(*args)
    else:
        job_hub.submit(execute_inference_job, *args)
    return job


@router.get("/pointcloud/{point_cloud_id}", response_model=List[InferenceJobOut])
def list_pointcloud_inference_jobs(point_cloud_id: str, db: Session = Depends(get_db)):
    return (
        db.query(InferenceJob)
        .filter(InferenceJob.point_cloud_id == point_cloud_id)
        .order_by(InferenceJob.created_at.desc())
        .all()
    )


@router.get("/{job_id}/status", response_model=InferenceJobOut)
def get_inference_status(job_id: str, db: Session = Depends(get_db)):
    return get_or_404(db, InferenceJob, job_id, "Inference job not found")


@router.websocket("/{job_id}/stream")
async def stream_inference(websocket: WebSocket, job_id: str):
    if not await verify_ws_api_key(websocket):
        return
    await ws_stream_loop(websocket, f"inference:{job_id}")


@router.post("/pointcloud/{point_cloud_id}/vectorize")
async def revectorize_pointcloud(
    point_cloud_id: str,
    layer_id: Optional[str] = Query(default=None),
    annotator_id: Optional[str] = Query(default=None),
    db: Session = Depends(get_db),
):
    """Instantly re-run CAD vectorization from saved point labels without re-running GPU inference."""
    pc = get_or_404(db, PointCloud, point_cloud_id)
    t0 = time.perf_counter()
    npz = load_npz_cache(Path(pc.npz_path))
    labels = npz["labels"]

    if layer_id:
        candidates = [
            db.query(PointLabelLayer)
            .filter(PointLabelLayer.point_cloud_id == point_cloud_id, PointLabelLayer.id == layer_id)
            .first()
        ]
    else:
        candidates = [get_layer(db, point_cloud_id, ann) for ann in (annotator_id, "ai", "lead-surveyor") if ann]

    for lyr in candidates:
        if lyr and Path(lyr.labels_path).exists():
            loaded_lbl = load_label_array(Path(lyr.labels_path), pc.point_count)
            if layer_id or int(np.count_nonzero(loaded_lbl)) > 0:
                labels = loaded_lbl
                break

    features, counts = await run_in_threadpool(run_cad_vectorization, npz["positions"], labels, npz["intensity"], npz.get("rgb"))
    created_rows = replace_ai_geometries(db, point_cloud_id, features)
    db.commit()
    for row in created_rows:
        db.refresh(row)

    return {
        "point_cloud_id": point_cloud_id,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        "feature_count": len(created_rows),
        "counts": counts,
        "annotations": [GeometryOut.model_validate(r).model_dump(mode="json") for r in created_rows],
    }


@router.post("/pointcloud/{point_cloud_id}/gen8-extract")
async def gen8_extract_pointcloud(
    point_cloud_id: str,
    include_alta: bool = Query(default=True),
    db: Session = Depends(get_db),
):
    """Run Gen-8 PTv3+DTM semantic extraction + V3 one-sided corner judge (+ ALTA) on the tile."""
    pc = get_or_404(db, PointCloud, point_cloud_id)
    npz = load_npz_cache(Path(pc.npz_path))
    res = await run_in_threadpool(
        run_gen8_extraction,
        npz["positions"],
        npz["rgb"],
        npz["intensity"],
        None,
        include_alta,
    )
    save_layer_labels(db, point_cloud_id, "ai", res["labels"], confidence=res["confidence"])
    save_layer_labels(db, point_cloud_id, "lead-surveyor", res["labels"], confidence=res["confidence"])
    pc.has_labels = True
    created_rows = replace_ai_geometries(db, point_cloud_id, res["features"])
    db.commit()
    for row in created_rows:
        db.refresh(row)

    return {
        "point_cloud_id": point_cloud_id,
        "model_used": "survai-extraction-v1",
        "elapsed_ms": res["elapsed_ms"],
        "feature_count": len(created_rows),
        "annotations": [GeometryOut.model_validate(r).model_dump(mode="json") for r in created_rows],
    }

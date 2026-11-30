"""Server-side inference execution and WebSocket streaming routes."""

import asyncio
import time
from pathlib import Path
from typing import List, Optional

import numpy as np
from fastapi import APIRouter, Depends, HTTPException, Query, WebSocket, WebSocketDisconnect
from sqlalchemy.orm import Session
from starlette.concurrency import run_in_threadpool

from app.core.config import settings
from app.core.database import get_db
from app.ml.inference.engine import run_cad_vectorization
from app.models.entities import GeometricAnnotation, InferenceJob, PointCloud, PointLabelLayer
from app.schemas.api import GeometryOut, InferenceJobOut, InferenceStartRequest
from app.services.pointcloud_io import load_label_array, load_npz_cache
from app.workers.inference_worker import execute_inference_job, run_inference_task
from app.workers.job_manager import job_hub

router = APIRouter(prefix="/api/inference", tags=["inference"])


@router.post("/run", response_model=InferenceJobOut)
def start_inference(payload: InferenceStartRequest, db: Session = Depends(get_db)):
    pc = db.query(PointCloud).filter(PointCloud.id == payload.point_cloud_id).first()
    if not pc:
        raise HTTPException(status_code=404, detail="PointCloud not found")

    job = InferenceJob(
        point_cloud_id=payload.point_cloud_id,
        model_id=payload.model_id,
        status="queued",
        progress=0.0,
        stage="Queued",
        logs=["Queued server-side inference job..."],
    )
    db.add(job)
    db.commit()
    db.refresh(job)

    if settings.USE_CELERY:
        run_inference_task.delay(
            job.id, payload.point_cloud_id, payload.model_id, payload.run_vectorization, payload.runtime
        )
    else:
        job_hub.submit(
            execute_inference_job,
            job.id,
            payload.point_cloud_id,
            payload.model_id,
            payload.run_vectorization,
            payload.runtime,
        )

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
    job = db.query(InferenceJob).filter(InferenceJob.id == job_id).first()
    if not job:
        raise HTTPException(status_code=404, detail="Inference job not found")
    return job


@router.websocket("/{job_id}/stream")
async def stream_inference(websocket: WebSocket, job_id: str):
    await websocket.accept()
    loop = asyncio.get_running_loop()
    channel = f"inference:{job_id}"
    q = job_hub.subscribe(channel, loop)
    try:
        while True:
            try:
                msg = await asyncio.wait_for(q.get(), timeout=20.0)
                await websocket.send_json(msg)
                if msg.get("type") in ("completed", "failed"):
                    break
            except asyncio.TimeoutError:
                await websocket.send_json({"type": "ping"})
    except WebSocketDisconnect:
        pass
    finally:
        job_hub.unsubscribe(channel, q)


@router.post("/pointcloud/{point_cloud_id}/vectorize")
async def revectorize_pointcloud(
    point_cloud_id: str,
    layer_id: Optional[str] = Query(default=None),
    annotator_id: Optional[str] = Query(default=None),
    db: Session = Depends(get_db),
):
    """Instantly re-run CAD vectorization from saved point labels without re-running GPU inference."""
    pc = db.query(PointCloud).filter(PointCloud.id == point_cloud_id).first()
    if not pc:
        raise HTTPException(status_code=404, detail="PointCloud not found")

    t0 = time.perf_counter()
    npz = load_npz_cache(Path(pc.npz_path))
    labels = npz["labels"]

    candidate_layers: List[PointLabelLayer] = []
    if layer_id:
        exact = (
            db.query(PointLabelLayer)
            .filter(PointLabelLayer.point_cloud_id == point_cloud_id, PointLabelLayer.id == layer_id)
            .first()
        )
        if exact:
            candidate_layers.append(exact)
    else:
        search_order = [a for a in (annotator_id, "ai", "lead-surveyor") if a]
        for ann in search_order:
            lyr = (
                db.query(PointLabelLayer)
                .filter(PointLabelLayer.point_cloud_id == point_cloud_id, PointLabelLayer.annotator_id == ann)
                .first()
            )
            if lyr:
                candidate_layers.append(lyr)

    for lyr in candidate_layers:
        lpath = Path(lyr.labels_path)
        if lpath.exists():
            loaded_lbl = load_label_array(lpath, pc.point_count)
            if layer_id or int(np.count_nonzero(loaded_lbl)) > 0:
                labels = loaded_lbl
                break

    features, counts = await run_in_threadpool(
        run_cad_vectorization,
        npz["positions"],
        labels,
        npz["intensity"],
    )

    db.query(GeometricAnnotation).filter(
        GeometricAnnotation.point_cloud_id == point_cloud_id,
        GeometricAnnotation.source == "ai",
    ).delete()

    created_rows: List[GeometricAnnotation] = []
    for feat in features:
        row = GeometricAnnotation(
            point_cloud_id=point_cloud_id,
            annotator_id="ai",
            annotation_type=feat["annotation_type"],
            class_id=feat["class_id"],
            instance_id=feat.get("instance_id", 1),
            label=feat.get("label", ""),
            geometry=feat["geometry"],
            attributes=feat.get("attributes", {}),
            confidence=feat.get("confidence", 0.9),
            source="ai",
            review_status="unreviewed",
            original_geometry=feat["geometry"],
            edit_count=0,
        )
        db.add(row)
        created_rows.append(row)

    db.commit()
    for row in created_rows:
        db.refresh(row)

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    serialized = [GeometryOut.model_validate(r).model_dump(mode="json") for r in created_rows]
    return {
        "point_cloud_id": point_cloud_id,
        "elapsed_ms": elapsed_ms,
        "feature_count": len(created_rows),
        "counts": counts,
        "annotations": serialized,
    }

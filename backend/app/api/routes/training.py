"""PyTorch model training orchestration, WebSocket streaming, and Model Registry routes."""

import asyncio
from datetime import datetime, timezone
from pathlib import Path
from typing import List

from fastapi import APIRouter, Depends, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from sqlalchemy.orm import Session

from app.core.config import settings
from app.core.database import get_db
from app.models.entities import Dataset, TrainedModel
from app.schemas.api import HFModelImportRequest, TrainedModelOut, TrainingStartRequest
from app.workers.job_manager import job_hub
from app.workers.training_worker import execute_training_job, train_model_task

router = APIRouter(prefix="/api", tags=["training-models"])


@router.post("/training/start", response_model=TrainedModelOut)
def start_training(payload: TrainingStartRequest, db: Session = Depends(get_db)):
    ds = db.query(Dataset).filter(Dataset.id == payload.dataset_id).first()
    if not ds:
        raise HTTPException(status_code=404, detail="Dataset not found")

    if payload.architecture not in ("pointnet2", "voxel_unet", "sparse_unet"):
        raise HTTPException(status_code=400, detail="Architecture must be 'pointnet2' or 'voxel_unet'")

    tm = TrainedModel(
        name=payload.name,
        architecture=payload.architecture,
        dataset_id=payload.dataset_id,
        config={
            "epochs": payload.epochs,
            "batch_size": payload.batch_size,
            "learning_rate": payload.learning_rate,
            "num_points": payload.num_points,
            "voxel_size": payload.voxel_size,
            "augmentation": payload.augmentation,
            "annotator_id": payload.annotator_id,
        },
        metrics={"epoch_history": []},
        status="queued",
        total_epochs=payload.epochs,
        current_epoch=0,
        logs=["Queued PyTorch training job..."],
    )
    db.add(tm)
    db.commit()
    db.refresh(tm)

    if settings.USE_CELERY:
        train_model_task.delay(tm.id)
    else:
        job_hub.submit(execute_training_job, tm.id)

    return tm


@router.get("/training/{model_id}/status", response_model=TrainedModelOut)
def get_training_status(model_id: str, db: Session = Depends(get_db)):
    tm = db.query(TrainedModel).filter(TrainedModel.id == model_id).first()
    if not tm:
        raise HTTPException(status_code=404, detail="Training job / model not found")
    return tm


@router.post("/training/{model_id}/stop")
def stop_training(model_id: str, db: Session = Depends(get_db)):
    tm = db.query(TrainedModel).filter(TrainedModel.id == model_id).first()
    if not tm:
        raise HTTPException(status_code=404, detail="Model not found")
    job_hub.request_stop(model_id)
    return {"stopping": model_id}


@router.websocket("/training/{model_id}/stream")
async def stream_training(websocket: WebSocket, model_id: str):
    await websocket.accept()
    loop = asyncio.get_running_loop()
    channel = f"training:{model_id}"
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


@router.get("/models", response_model=List[TrainedModelOut])
def list_models(db: Session = Depends(get_db)):
    return db.query(TrainedModel).order_by(TrainedModel.created_at.desc()).all()


@router.get("/models/hf-catalog")
def get_hf_catalog():
    from app.ml.inference.hf_loader import HF_RECOMMENDED_CATALOG, is_torch_pointcloud_available

    return {
        "installed": is_torch_pointcloud_available(),
        "models": HF_RECOMMENDED_CATALOG,
    }


@router.post("/models/import-hf", response_model=TrainedModelOut)
def import_hf_model(payload: HFModelImportRequest, db: Session = Depends(get_db)):
    from app.ml.inference.hf_loader import inspect_hf_model

    try:
        meta = inspect_hf_model(payload.url_or_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    if payload.class_mapping:
        merged_map = dict(meta["class_mapping"])
        merged_map.update({k: int(v) for k, v in payload.class_mapping.items()})
        meta["class_mapping"] = merged_map
    if payload.refine_ground_surfaces is not None:
        meta["refine_ground_surfaces"] = bool(payload.refine_ground_surfaces)
    if payload.sphere_radius is not None:
        meta["sphere_radius"] = float(payload.sphere_radius)
    if payload.num_votes is not None:
        meta["num_votes"] = float(payload.num_votes)

    display_name = (payload.name or meta["display_name"]).strip()[:200]
    arch_label = f"hf:{meta['architecture']}"[:64]

    existing = None
    for row in db.query(TrainedModel).order_by(TrainedModel.created_at.desc()).all():
        if (row.config or {}).get("hf_repo_id") == meta["hf_repo_id"]:
            existing = row
            break

    now = datetime.now(timezone.utc)
    if existing is not None:
        tm = existing
        tm.name = display_name
        tm.architecture = arch_label
        tm.config = meta
        tm.metrics = meta["metrics"]
        tm.status = "completed"
        tm.current_epoch = 1
        tm.total_epochs = 1
        tm.completed_at = now
        tm.logs = [
            f"Registered Hugging Face Hub checkpoint: {meta['hf_repo_id']}",
            f"Dataset: {meta['dataset']} | Sphere radius: {meta['sphere_radius']}m | Votes: {meta['num_votes']}",
        ]
    else:
        tm = TrainedModel(
            name=display_name,
            architecture=arch_label,
            dataset_id=None,
            checkpoint_path=None,
            onnx_path=None,
            config=meta,
            metrics=meta["metrics"],
            status="completed",
            is_active=False,
            current_epoch=1,
            total_epochs=1,
            logs=[
                f"Registered Hugging Face Hub checkpoint: {meta['hf_repo_id']}",
                f"Dataset: {meta['dataset']} | Sphere radius: {meta['sphere_radius']}m | Votes: {meta['num_votes']}",
            ],
            completed_at=now,
        )
        db.add(tm)

    if payload.activate:
        db.query(TrainedModel).update({TrainedModel.is_active: False})
        tm.is_active = True

    db.commit()
    db.refresh(tm)
    return tm


@router.get("/models/{model_id}", response_model=TrainedModelOut)
def get_model(model_id: str, db: Session = Depends(get_db)):
    tm = db.query(TrainedModel).filter(TrainedModel.id == model_id).first()
    if not tm:
        raise HTTPException(status_code=404, detail="Model not found")
    return tm


@router.post("/models/{model_id}/activate", response_model=TrainedModelOut)
def activate_model(model_id: str, db: Session = Depends(get_db)):
    tm = db.query(TrainedModel).filter(TrainedModel.id == model_id).first()
    if not tm:
        raise HTTPException(status_code=404, detail="Model not found")
    db.query(TrainedModel).update({TrainedModel.is_active: False})
    tm.is_active = True
    db.commit()
    db.refresh(tm)
    return tm


@router.get("/models/{model_id}/download")
def download_model_checkpoint(model_id: str, db: Session = Depends(get_db)):
    tm = db.query(TrainedModel).filter(TrainedModel.id == model_id).first()
    if not tm or not tm.checkpoint_path or not Path(tm.checkpoint_path).exists():
        raise HTTPException(status_code=404, detail="Checkpoint file not found")
    slug = tm.name.lower().replace(" ", "_")
    return FileResponse(tm.checkpoint_path, filename=f"{slug}_{tm.architecture}.pt", media_type="application/octet-stream")


@router.post("/models/{model_id}/export-onnx", response_model=TrainedModelOut)
def export_model_onnx(model_id: str, db: Session = Depends(get_db)):
    from app.ml.inference.onnx_runtime import export_checkpoint_to_onnx

    tm = db.query(TrainedModel).filter(TrainedModel.id == model_id).first()
    if not tm or not tm.checkpoint_path or not Path(tm.checkpoint_path).exists():
        raise HTTPException(status_code=404, detail="Trained checkpoint not found")
    onnx_path = Path(tm.checkpoint_path).with_suffix(".onnx")
    exp = export_checkpoint_to_onnx(Path(tm.checkpoint_path), onnx_path)
    tm.onnx_path = exp["onnx_path"]
    metrics = dict(tm.metrics or {})
    metrics["onnx_size_mb"] = exp["file_size_mb"]
    tm.metrics = metrics
    db.commit()
    db.refresh(tm)
    return tm


@router.get("/models/{model_id}/download-onnx")
def download_model_onnx(model_id: str, db: Session = Depends(get_db)):
    tm = db.query(TrainedModel).filter(TrainedModel.id == model_id).first()
    if not tm or not tm.onnx_path or not Path(tm.onnx_path).exists():
        raise HTTPException(status_code=404, detail="ONNX file not found")
    slug = tm.name.lower().replace(" ", "_")
    return FileResponse(tm.onnx_path, filename=f"{slug}_{tm.architecture}.onnx", media_type="application/octet-stream")


@router.post("/models/{model_id}/benchmark")
def benchmark_model(model_id: str, db: Session = Depends(get_db)):
    from app.ml.inference.onnx_runtime import benchmark_checkpoint

    tm = db.query(TrainedModel).filter(TrainedModel.id == model_id).first()
    if not tm or not tm.checkpoint_path or not Path(tm.checkpoint_path).exists():
        raise HTTPException(status_code=404, detail="Trained checkpoint not found")
    onnx_path = Path(tm.onnx_path) if tm.onnx_path else Path(tm.checkpoint_path).with_suffix(".onnx")
    bench = benchmark_checkpoint(Path(tm.checkpoint_path), onnx_path=onnx_path)
    tm.onnx_path = str(onnx_path)
    metrics = dict(tm.metrics or {})
    metrics["benchmark"] = bench
    metrics["onnx_size_mb"] = bench["onnx_size_mb"]
    tm.metrics = metrics
    db.commit()
    db.refresh(tm)
    return {"model_id": model_id, "benchmark": bench}


@router.delete("/models/{model_id}")
def delete_model(model_id: str, db: Session = Depends(get_db)):
    tm = db.query(TrainedModel).filter(TrainedModel.id == model_id).first()
    if not tm:
        raise HTTPException(status_code=404, detail="Model not found")
    if tm.checkpoint_path:
        Path(tm.checkpoint_path).unlink(missing_ok=True)
    if tm.onnx_path:
        Path(tm.onnx_path).unlink(missing_ok=True)
        Path(tm.onnx_path).with_suffix(".onnx.json").unlink(missing_ok=True)
    db.delete(tm)
    db.commit()
    return {"deleted": model_id}

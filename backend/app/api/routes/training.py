"""PyTorch model training orchestration, WebSocket streaming, and Model Registry routes."""

from datetime import datetime, timezone
from pathlib import Path
from typing import List

from fastapi import APIRouter, Depends, HTTPException, WebSocket
from fastapi.responses import FileResponse
from sqlalchemy.orm import Session

from app.api.routes._helpers import get_or_404, ws_stream_loop
from app.core.config import settings
from app.core.database import get_db
from app.core.security import require_admin_routes, verify_ws_api_key
from app.models.entities import Dataset, TrainedModel
from app.schemas.api import HFModelImportRequest, TrainedModelOut, TrainingStartRequest
from app.workers.job_manager import job_hub
from app.workers.training_worker import execute_training_job, train_model_task

router = APIRouter(prefix="/api", tags=["training-models"])
_VALID_ARCHS = ("pointnet2", "voxel_unet", "sparse_unet")


def _require_ckpt(db: Session, model_id: str) -> TrainedModel:
    tm = db.query(TrainedModel).filter(TrainedModel.id == model_id).first()
    if not tm or not tm.checkpoint_path or not Path(tm.checkpoint_path).exists():
        raise HTTPException(status_code=404, detail="Trained checkpoint not found")
    return tm


def _download_artifact(db: Session, model_id: str, attr: str, ext: str, msg: str) -> FileResponse:
    if not settings.ALLOW_MODEL_DOWNLOADS:
        raise HTTPException(status_code=403, detail="Model weight downloads are disabled.")
    tm = db.query(TrainedModel).filter(TrainedModel.id == model_id).first()
    path = getattr(tm, attr, None) if tm else None
    if not path or not Path(path).exists():
        raise HTTPException(status_code=404, detail=msg)
    return FileResponse(path, filename=f"{tm.name.lower().replace(' ', '_')}_{tm.architecture}.{ext}", media_type="application/octet-stream")


@router.post("/training/start", response_model=TrainedModelOut, dependencies=[Depends(require_admin_routes)])
def start_training(payload: TrainingStartRequest, db: Session = Depends(get_db)):
    get_or_404(db, Dataset, payload.dataset_id)
    arch, base_ckpt, base_name = payload.architecture, None, None
    if payload.base_model_id:
        base_tm = get_or_404(db, TrainedModel, payload.base_model_id, "Base model not found")
        if not base_tm.checkpoint_path or not Path(base_tm.checkpoint_path).exists():
            raise HTTPException(status_code=400, detail="Base model must have a local PyTorch checkpoint (.pt) for transfer learning")
        base_ckpt, base_name = str(base_tm.checkpoint_path), base_tm.name
        if base_tm.architecture in _VALID_ARCHS:
            arch = base_tm.architecture
    if arch not in _VALID_ARCHS:
        raise HTTPException(status_code=400, detail="Architecture must be 'pointnet2' or 'voxel_unet'")

    cfg = {**payload.model_dump(exclude={"name", "architecture", "dataset_id"}), "base_model_name": base_name, "base_checkpoint_path": base_ckpt}
    if not settings.ALLOW_WANDB_CHECKPOINT_UPLOAD:
        cfg["wandb_log_checkpoint"] = False
    init_logs = ["Queued PyTorch training job..."] + ([f"Transfer learning initialized from base checkpoint: {base_name}"] if base_name else [])
    tm = TrainedModel(name=payload.name, architecture=arch, dataset_id=payload.dataset_id, config=cfg, metrics={"epoch_history": [], "transfer_from": base_name, "wandb_enabled": payload.wandb_enabled}, status="queued", total_epochs=payload.epochs, current_epoch=0, logs=init_logs)
    db.add(tm); db.commit(); db.refresh(tm)
    train_model_task.delay(tm.id) if settings.USE_CELERY else job_hub.submit(execute_training_job, tm.id)
    return tm


@router.get("/training/{model_id}/status", response_model=TrainedModelOut)
def get_training_status(model_id: str, db: Session = Depends(get_db)):
    return get_or_404(db, TrainedModel, model_id, "Training job / model not found")


@router.post("/training/{model_id}/stop", dependencies=[Depends(require_admin_routes)])
def stop_training(model_id: str, db: Session = Depends(get_db)):
    get_or_404(db, TrainedModel, model_id, "Model not found")
    job_hub.request_stop(model_id)
    return {"stopping": model_id}


@router.websocket("/training/{model_id}/stream")
async def stream_training(websocket: WebSocket, model_id: str):
    if not await verify_ws_api_key(websocket):
        return
    await ws_stream_loop(websocket, f"training:{model_id}")


@router.get("/models", response_model=List[TrainedModelOut])
def list_models(db: Session = Depends(get_db)):
    return db.query(TrainedModel).order_by(TrainedModel.created_at.desc()).all()


@router.get("/models/hf-catalog")
def get_hf_catalog():
    from app.ml.inference.hf_loader import HF_RECOMMENDED_CATALOG, is_torch_pointcloud_available
    return {"installed": is_torch_pointcloud_available(), "models": HF_RECOMMENDED_CATALOG}


@router.post("/models/import-hf", response_model=TrainedModelOut, dependencies=[Depends(require_admin_routes)])
def import_hf_model(payload: HFModelImportRequest, db: Session = Depends(get_db)):
    from app.ml.inference.hf_loader import inspect_hf_model
    try:
        meta = inspect_hf_model(payload.url_or_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if payload.class_mapping:
        meta["class_mapping"] = {**meta["class_mapping"], **{k: int(v) for k, v in payload.class_mapping.items()}}
    for k, fn in (("refine_ground_surfaces", bool), ("sphere_radius", float), ("num_votes", float)):
        if getattr(payload, k) is not None:
            meta[k] = fn(getattr(payload, k))

    existing = next((r for r in db.query(TrainedModel).order_by(TrainedModel.created_at.desc()).all() if (r.config or {}).get("hf_repo_id") == meta["hf_repo_id"]), None)
    tm = existing or TrainedModel(dataset_id=None, checkpoint_path=None, onnx_path=None, is_active=False)
    tm.name, tm.architecture, tm.config, tm.metrics = (payload.name or meta["display_name"]).strip()[:200], f"hf:{meta['architecture']}"[:64], meta, meta["metrics"]
    tm.status, tm.current_epoch, tm.total_epochs, tm.completed_at = "completed", 1, 1, datetime.now(timezone.utc)
    tm.logs = [f"Registered Hugging Face Hub checkpoint: {meta['hf_repo_id']}", f"Dataset: {meta['dataset']} | Sphere radius: {meta['sphere_radius']}m | Votes: {meta['num_votes']}"]
    if existing is None:
        db.add(tm)
    if payload.activate:
        db.query(TrainedModel).update({TrainedModel.is_active: False})
        tm.is_active = True
    db.commit(); db.refresh(tm)
    return tm


@router.get("/models/{model_id}", response_model=TrainedModelOut)
def get_model(model_id: str, db: Session = Depends(get_db)):
    return get_or_404(db, TrainedModel, model_id, "Model not found")


@router.post("/models/{model_id}/activate", response_model=TrainedModelOut, dependencies=[Depends(require_admin_routes)])
def activate_model(model_id: str, db: Session = Depends(get_db)):
    tm = get_or_404(db, TrainedModel, model_id, "Model not found")
    db.query(TrainedModel).update({TrainedModel.is_active: False})
    tm.is_active = True
    db.commit(); db.refresh(tm)
    return tm


@router.get("/models/{model_id}/download")
def download_model_checkpoint(model_id: str, db: Session = Depends(get_db)):
    return _download_artifact(db, model_id, "checkpoint_path", "pt", "Checkpoint file not found")


@router.post("/models/{model_id}/export-onnx", response_model=TrainedModelOut, dependencies=[Depends(require_admin_routes)])
def export_model_onnx(model_id: str, db: Session = Depends(get_db)):
    from app.ml.inference.onnx_runtime import export_checkpoint_to_onnx
    tm = _require_ckpt(db, model_id)
    exp = export_checkpoint_to_onnx(Path(tm.checkpoint_path), Path(tm.checkpoint_path).with_suffix(".onnx"))
    tm.onnx_path, tm.metrics = exp["onnx_path"], {**(tm.metrics or {}), "onnx_size_mb": exp["file_size_mb"]}
    db.commit(); db.refresh(tm)
    return tm


@router.get("/models/{model_id}/download-onnx")
def download_model_onnx(model_id: str, db: Session = Depends(get_db)):
    return _download_artifact(db, model_id, "onnx_path", "onnx", "ONNX file not found")


@router.post("/models/{model_id}/benchmark", dependencies=[Depends(require_admin_routes)])
def benchmark_model(model_id: str, db: Session = Depends(get_db)):
    from app.ml.inference.onnx_runtime import benchmark_checkpoint
    tm = _require_ckpt(db, model_id)
    onnx_path = Path(tm.onnx_path) if tm.onnx_path else Path(tm.checkpoint_path).with_suffix(".onnx")
    bench = benchmark_checkpoint(Path(tm.checkpoint_path), onnx_path=onnx_path)
    tm.onnx_path, tm.metrics = str(onnx_path), {**(tm.metrics or {}), "benchmark": bench, "onnx_size_mb": bench["onnx_size_mb"]}
    db.commit(); db.refresh(tm)
    return {"model_id": model_id, "benchmark": bench}


@router.delete("/models/{model_id}", dependencies=[Depends(require_admin_routes)])
def delete_model(model_id: str, db: Session = Depends(get_db)):
    tm = get_or_404(db, TrainedModel, model_id, "Model not found")
    for p in (tm.checkpoint_path, tm.onnx_path):
        if p:
            Path(p).unlink(missing_ok=True)
    if tm.onnx_path:
        Path(tm.onnx_path).with_suffix(".onnx.json").unlink(missing_ok=True)
    db.delete(tm); db.commit()
    return {"deleted": model_id}

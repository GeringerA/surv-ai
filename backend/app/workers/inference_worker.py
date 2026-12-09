"""Server-side inference execution pipeline (supports in-process ThreadPool & Celery)."""

from datetime import datetime, timezone
from pathlib import Path

from app.api.routes._helpers import replace_ai_geometries, save_layer_labels
from app.core.database import SessionLocal
from app.ml.inference.engine import InferenceEngine
from app.ml.inference.hf_loader import inspect_hf_model
from app.models.entities import InferenceJob, PointCloud, TrainedModel
from app.services.pointcloud_io import load_npz_cache
from app.workers.celery_app import celery_app
from app.workers.job_manager import job_hub


def _resolve_model_source(db, model_id: str):
    ckpt_path = onnx_path = hf_cfg = resolved_id = None
    tm = None
    if model_id == "active":
        tm = db.query(TrainedModel).filter(TrainedModel.is_active == True, TrainedModel.status == "completed").first()  # noqa: E712
        if tm:
            resolved_id = tm.id
    elif model_id.startswith(("hf:", "hf://", "https://huggingface.co/")):
        hf_cfg = inspect_hf_model(model_id)
    elif model_id != "baseline-geometric":
        tm = db.query(TrainedModel).filter(TrainedModel.id == model_id).first()

    if tm is not None:
        cfg = tm.config or {}
        if cfg.get("source") == "huggingface":
            hf_cfg = cfg
        else:
            ckpt_path = Path(tm.checkpoint_path) if tm.checkpoint_path else None
            onnx_path = Path(tm.onnx_path) if tm.onnx_path else None
    return ckpt_path, onnx_path, hf_cfg, resolved_id


def execute_inference_job(
    job_id: str,
    point_cloud_id: str,
    model_id: str,
    run_vectorization: bool = True,
    runtime: str = "auto",
) -> None:
    """Run inference in background worker, persist AI label layer + extracted vectors, and stream WS events."""
    db = SessionLocal()
    channel, logs = f"inference:{job_id}", []

    try:
        job = db.query(InferenceJob).filter(InferenceJob.id == job_id).first()
        pc = db.query(PointCloud).filter(PointCloud.id == point_cloud_id).first()
        if not job or not pc:
            return

        job.status, job.stage = "running", "Initializing model"
        db.commit()

        ckpt_path, onnx_path, hf_cfg, resolved_id = _resolve_model_source(db, model_id)
        if resolved_id:
            job.model_id = resolved_id

        engine = InferenceEngine(checkpoint_path=ckpt_path, onnx_path=onnx_path, runtime=runtime, hf_model_config=hf_cfg)
        data = load_npz_cache(Path(pc.npz_path))

        def on_event(progress: float, stage: str, log: str | None, scan_x: float | None):
            if log:
                logs.append(log)
            job.progress, job.stage, job.logs = round(float(progress), 3), stage, list(logs)
            db.commit()
            job_hub.publish(channel, {
                "type": "progress", "job_id": job_id, "status": "running", "progress": job.progress,
                "stage": stage, "scan_x": scan_x, "log": log, "logs": list(logs),
            })

        res = engine.predict(
            positions=data["positions"], rgb=data["rgb"], intensity=data["intensity"],
            run_vectorization=run_vectorization, on_event=on_event,
        )

        save_layer_labels(db, point_cloud_id, "ai", res["predictions"], confidence=res["confidence"])
        if run_vectorization:
            replace_ai_geometries(db, point_cloud_id, res["features"])

        job.status, job.progress, job.stage = "completed", 1.0, "Completed"
        job.extracted_feature_count = len(res["features"])
        job.metrics = {
            "duration_sec": res["duration_sec"], "ms_per_block": res.get("ms_per_block", 0.0),
            "runtime_used": res.get("runtime_used", runtime), "architecture": res["architecture"],
            "class_counts": res["class_counts"],
        }
        job.completed_at = datetime.now(timezone.utc)
        db.commit()
        job_hub.publish(channel, {
            "type": "completed", "job_id": job_id, "status": "completed", "progress": 1.0,
            "stage": "Completed", "extracted_feature_count": job.extracted_feature_count,
            "metrics": job.metrics, "logs": list(logs),
        })
    except Exception as exc:
        db.rollback()
        if (job := db.query(InferenceJob).filter(InferenceJob.id == job_id).first()):
            logs.append(f"ERROR: {exc}")
            job.status, job.stage, job.logs = "failed", f"Failed: {exc}", list(logs)
            db.commit()
        job_hub.publish(channel, {"type": "failed", "job_id": job_id, "status": "failed", "error": str(exc), "logs": list(logs)})
    finally:
        db.close()


@celery_app.task(bind=True, queue="gpu")
def run_inference_task(
    self, job_id: str, point_cloud_id: str, model_id: str, run_vectorization: bool = True, runtime: str = "auto",
):
    execute_inference_job(job_id, point_cloud_id, model_id, run_vectorization, runtime)

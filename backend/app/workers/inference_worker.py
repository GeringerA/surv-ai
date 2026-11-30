"""Server-side inference execution pipeline (supports in-process ThreadPool & Celery)."""

from datetime import datetime, timezone
from pathlib import Path

from app.core.config import settings
from app.core.database import SessionLocal
from app.ml.inference.engine import InferenceEngine
from app.ml.inference.hf_loader import inspect_hf_model
from app.models.entities import GeometricAnnotation, InferenceJob, PointCloud, PointLabelLayer, TrainedModel
from app.services.pointcloud_io import load_npz_cache, save_label_array
from app.workers.celery_app import celery_app
from app.workers.job_manager import job_hub


def execute_inference_job(
    job_id: str,
    point_cloud_id: str,
    model_id: str,
    run_vectorization: bool = True,
    runtime: str = "auto",
) -> None:
    """Run inference in background worker, persist AI label layer + extracted vectors, and stream WS events."""
    import numpy as np

    db = SessionLocal()
    channel = f"inference:{job_id}"
    logs: list[str] = []

    try:
        job = db.query(InferenceJob).filter(InferenceJob.id == job_id).first()
        pc = db.query(PointCloud).filter(PointCloud.id == point_cloud_id).first()
        if not job or not pc:
            return

        job.status = "running"
        job.stage = "Initializing model"
        db.commit()

        ckpt_path = None
        onnx_path = None
        hf_model_config = None
        if model_id == "active":
            active_model = db.query(TrainedModel).filter(TrainedModel.is_active == True, TrainedModel.status == "completed").first()  # noqa: E712
            if active_model:
                cfg = active_model.config or {}
                if cfg.get("source") == "huggingface":
                    hf_model_config = cfg
                else:
                    if active_model.checkpoint_path:
                        ckpt_path = Path(active_model.checkpoint_path)
                    if active_model.onnx_path:
                        onnx_path = Path(active_model.onnx_path)
                job.model_id = active_model.id
        elif model_id.startswith("hf:") or model_id.startswith("hf://") or model_id.startswith("https://huggingface.co/"):
            hf_model_config = inspect_hf_model(model_id)
        elif model_id != "baseline-geometric":
            tm = db.query(TrainedModel).filter(TrainedModel.id == model_id).first()
            if tm:
                cfg = tm.config or {}
                if cfg.get("source") == "huggingface":
                    hf_model_config = cfg
                else:
                    if tm.checkpoint_path:
                        ckpt_path = Path(tm.checkpoint_path)
                    if tm.onnx_path:
                        onnx_path = Path(tm.onnx_path)

        engine = InferenceEngine(
            checkpoint_path=ckpt_path,
            onnx_path=onnx_path,
            runtime=runtime,
            hf_model_config=hf_model_config,
        )
        data = load_npz_cache(Path(pc.npz_path))

        def on_event(progress: float, stage: str, log: str | None, scan_x: float | None):
            if log:
                logs.append(log)
            job.progress = round(float(progress), 3)
            job.stage = stage
            job.logs = list(logs)
            db.commit()
            job_hub.publish(
                channel,
                {
                    "type": "progress",
                    "job_id": job_id,
                    "status": "running",
                    "progress": job.progress,
                    "stage": stage,
                    "scan_x": scan_x,
                    "log": log,
                    "logs": list(logs),
                },
            )

        res = engine.predict(
            positions=data["positions"],
            rgb=data["rgb"],
            intensity=data["intensity"],
            run_vectorization=run_vectorization,
            on_event=on_event,
        )

        # Save AI point label layer + confidence array
        ai_lbl_path = settings.labels_dir / f"{point_cloud_id}_ai.npy"
        ai_conf_path = settings.labels_dir / f"{point_cloud_id}_ai_conf.npy"
        num_labeled, class_counts = save_label_array(ai_lbl_path, res["predictions"])
        np.save(ai_conf_path, res["confidence"].astype(np.float32))

        ai_layer = (
            db.query(PointLabelLayer)
            .filter(PointLabelLayer.point_cloud_id == point_cloud_id, PointLabelLayer.annotator_id == "ai")
            .first()
        )
        if not ai_layer:
            ai_layer = PointLabelLayer(
                point_cloud_id=point_cloud_id,
                annotator_id="ai",
                labels_path=str(ai_lbl_path),
                confidence_path=str(ai_conf_path),
            )
            db.add(ai_layer)
        ai_layer.num_labeled = num_labeled
        ai_layer.class_counts = class_counts

        # Replace previous AI geometric features on this point cloud
        if run_vectorization:
            db.query(GeometricAnnotation).filter(
                GeometricAnnotation.point_cloud_id == point_cloud_id,
                GeometricAnnotation.source == "ai",
            ).delete()
            for feat in res["features"]:
                db.add(
                    GeometricAnnotation(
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
                )

        job.status = "completed"
        job.progress = 1.0
        job.stage = "Completed"
        job.extracted_feature_count = len(res["features"])
        job.metrics = {
            "duration_sec": res["duration_sec"],
            "ms_per_block": res.get("ms_per_block", 0.0),
            "runtime_used": res.get("runtime_used", runtime),
            "architecture": res["architecture"],
            "class_counts": res["class_counts"],
        }
        job.completed_at = datetime.now(timezone.utc)
        db.commit()

        job_hub.publish(
            channel,
            {
                "type": "completed",
                "job_id": job_id,
                "status": "completed",
                "progress": 1.0,
                "stage": "Completed",
                "extracted_feature_count": job.extracted_feature_count,
                "metrics": job.metrics,
                "logs": list(logs),
            },
        )
    except Exception as exc:
        db.rollback()
        job = db.query(InferenceJob).filter(InferenceJob.id == job_id).first()
        if job:
            job.status = "failed"
            job.stage = f"Failed: {exc}"
            logs.append(f"ERROR: {exc}")
            job.logs = list(logs)
            db.commit()
        job_hub.publish(channel, {"type": "failed", "job_id": job_id, "status": "failed", "error": str(exc), "logs": list(logs)})
    finally:
        db.close()


@celery_app.task(bind=True, queue="gpu")
def run_inference_task(
    self,
    job_id: str,
    point_cloud_id: str,
    model_id: str,
    run_vectorization: bool = True,
    runtime: str = "auto",
):
    execute_inference_job(job_id, point_cloud_id, model_id, run_vectorization, runtime)

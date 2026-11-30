"""Server-side PyTorch training execution worker (supports in-process ThreadPool & Celery)."""

from datetime import datetime, timezone
from pathlib import Path
from typing import List

from app.core.config import settings
from app.core.database import SessionLocal
from app.ml.datasets.pointcloud_dataset import PointCloudSample
from app.ml.training.trainer import PointCloudTrainer, TrainingConfig
from app.models.entities import Dataset, PointCloud, PointLabelLayer, TrainedModel
from app.services.pointcloud_io import load_label_array, load_npz_cache
from app.workers.celery_app import celery_app
from app.workers.job_manager import job_hub


def execute_training_job(model_id: str) -> None:
    db = SessionLocal()
    channel = f"training:{model_id}"
    logs: List[str] = []

    try:
        tm = db.query(TrainedModel).filter(TrainedModel.id == model_id).first()
        if not tm:
            return

        ds = db.query(Dataset).filter(Dataset.id == tm.dataset_id).first()
        if not ds or not ds.point_cloud_ids:
            tm.status = "failed"
            tm.logs = ["Dataset not found or empty."]
            db.commit()
            return

        tm.status = "training"
        db.commit()

        cfg_dict = tm.config or {}
        annotator_id = cfg_dict.get("annotator_id")
        samples: List[PointCloudSample] = []

        for pc_id in ds.point_cloud_ids:
            pc = db.query(PointCloud).filter(PointCloud.id == pc_id).first()
            if not pc:
                continue
            npz = load_npz_cache(Path(pc.npz_path))
            labels = npz["labels"]

            # Prefer explicit annotator label layer if available
            layer = None
            if annotator_id:
                layer = (
                    db.query(PointLabelLayer)
                    .filter(PointLabelLayer.point_cloud_id == pc_id, PointLabelLayer.annotator_id == annotator_id)
                    .first()
                )
            if not layer:
                layer = (
                    db.query(PointLabelLayer)
                    .filter(PointLabelLayer.point_cloud_id == pc_id, PointLabelLayer.annotator_id != "ai")
                    .first()
                )
            if layer:
                labels = load_label_array(Path(layer.labels_path), pc.point_count)

            samples.append(
                PointCloudSample(
                    positions=npz["positions"],
                    rgb=npz["rgb"],
                    intensity=npz["intensity"],
                    labels=labels,
                )
            )

        if not samples:
            tm.status = "failed"
            tm.logs = ["No valid point cloud samples loaded for dataset."]
            db.commit()
            return

        ckpt_path = settings.checkpoints_dir / f"{model_id}.pt"
        tcfg = TrainingConfig(
            architecture=tm.architecture,
            epochs=int(cfg_dict.get("epochs", tm.total_epochs)),
            batch_size=int(cfg_dict.get("batch_size", 4)),
            learning_rate=float(cfg_dict.get("learning_rate", 0.002)),
            num_points=int(cfg_dict.get("num_points", 2048)),
            voxel_size=float(cfg_dict.get("voxel_size", 0.35)),
            augmentation=bool(cfg_dict.get("augmentation", True)),
        )

        stop_ev = job_hub.get_stop_event(model_id)

        def on_log(msg: str):
            logs.append(msg)
            tm.logs = list(logs)
            db.commit()
            job_hub.publish(channel, {"type": "log", "model_id": model_id, "log": msg, "logs": list(logs)})

        def on_epoch(payload: dict):
            tm.current_epoch = payload["epoch"]
            tm.checkpoint_path = str(ckpt_path)
            tm.metrics = payload["metrics"]
            db.commit()
            job_hub.publish(
                channel,
                {
                    "type": "epoch",
                    "model_id": model_id,
                    "status": "training",
                    "current_epoch": tm.current_epoch,
                    "total_epochs": tm.total_epochs,
                    "metrics": tm.metrics,
                    "logs": list(logs),
                },
            )

        trainer = PointCloudTrainer(
            config=tcfg,
            checkpoint_path=ckpt_path,
            on_epoch=on_epoch,
            on_log=on_log,
            stop_event=stop_ev,
        )
        final_metrics = trainer.fit(samples)

        onnx_path = settings.checkpoints_dir / f"{model_id}.onnx"
        if ckpt_path.exists():
            try:
                from app.ml.inference.onnx_runtime import export_checkpoint_to_onnx

                exp = export_checkpoint_to_onnx(ckpt_path, onnx_path)
                tm.onnx_path = exp["onnx_path"]
                on_log(f"Exported lightweight ONNX model ({exp['file_size_mb']} MB) -> {onnx_path.name}")
            except Exception as exp_exc:
                on_log(f"Warning: ONNX export skipped ({exp_exc})")

        tm.checkpoint_path = str(ckpt_path)
        tm.metrics = final_metrics or tm.metrics
        tm.status = "stopped" if stop_ev.is_set() else "completed"
        tm.completed_at = datetime.now(timezone.utc)
        db.commit()

        job_hub.publish(
            channel,
            {
                "type": "completed",
                "model_id": model_id,
                "status": tm.status,
                "current_epoch": tm.current_epoch,
                "total_epochs": tm.total_epochs,
                "metrics": tm.metrics,
                "logs": list(logs),
            },
        )
    except Exception as exc:
        db.rollback()
        tm = db.query(TrainedModel).filter(TrainedModel.id == model_id).first()
        if tm:
            tm.status = "failed"
            logs.append(f"ERROR: {exc}")
            tm.logs = list(logs)
            db.commit()
        job_hub.publish(channel, {"type": "failed", "model_id": model_id, "status": "failed", "error": str(exc), "logs": list(logs)})
    finally:
        db.close()


@celery_app.task(bind=True, queue="gpu")
def train_model_task(self, model_id: str):
    execute_training_job(model_id)

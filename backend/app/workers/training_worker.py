"""Server-side PyTorch training execution worker (supports in-process ThreadPool & Celery)."""

from datetime import datetime, timezone
from pathlib import Path
from typing import List

from app.api.routes._helpers import resolve_pc_labels
from app.core.config import settings
from app.core.database import SessionLocal
from app.ml.datasets.pointcloud_dataset import PointCloudSample
from app.ml.training.trainer import PointCloudTrainer, TrainingConfig
from app.models.entities import Dataset, PointCloud, TrainedModel
from app.services.pointcloud_io import load_npz_cache
from app.services.wandb_tracker import WandbRunLogger
from app.workers.celery_app import celery_app
from app.workers.job_manager import job_hub


def execute_training_job(model_id: str) -> None:
    db, channel, logs, wb_logger = SessionLocal(), f"training:{model_id}", [], None
    try:
        tm = db.query(TrainedModel).filter(TrainedModel.id == model_id).first()
        if not tm:
            return
        ds = db.query(Dataset).filter(Dataset.id == tm.dataset_id).first()
        if not ds or not ds.point_cloud_ids:
            tm.status, tm.logs = "failed", ["Dataset not found or empty."]; db.commit()
            return
        tm.status = "training"; db.commit()

        cfg_dict = tm.config or {}
        ann_id = cfg_dict.get("annotator_id") or (ds.source_type.split(":", 1)[1] if isinstance(ds.source_type, str) and ds.source_type.startswith("custom:") else None)
        samples: List[PointCloudSample] = []
        for pc_id in ds.point_cloud_ids:
            if (pc := db.query(PointCloud).filter(PointCloud.id == pc_id).first()):
                npz = load_npz_cache(Path(pc.npz_path))
                samples.append(PointCloudSample(npz["positions"], npz["rgb"], npz["intensity"], resolve_pc_labels(db, pc, ann_id or "auto", npz=npz, fallback_to_auto=False)))
        if not samples:
            tm.status, tm.logs = "failed", ["No valid point cloud samples loaded for dataset."]; db.commit()
            return

        ckpt_path = settings.checkpoints_dir / f"{model_id}.pt"
        tcfg = TrainingConfig(
            architecture=tm.architecture, epochs=int(cfg_dict.get("epochs", tm.total_epochs)), batch_size=int(cfg_dict.get("batch_size", 4)),
            learning_rate=float(cfg_dict.get("learning_rate", 0.002)), num_points=int(cfg_dict.get("num_points", 2048)),
            voxel_size=float(cfg_dict.get("voxel_size", 0.35)), augmentation=bool(cfg_dict.get("augmentation", True)),
            base_checkpoint_path=cfg_dict.get("base_checkpoint_path"), freeze_backbone=bool(cfg_dict.get("freeze_backbone", False)),
            freeze_epochs=int(cfg_dict.get("freeze_epochs", 0)), backbone_lr_mult=float(cfg_dict.get("backbone_lr_mult", 0.2)), aug_config=cfg_dict.get("aug_config"),
        )
        stop_ev = job_hub.get_stop_event(model_id)

        def on_log(msg: str):
            logs.append(msg); tm.logs = list(logs); db.commit()
            job_hub.publish(channel, {"type": "log", "model_id": model_id, "log": msg, "logs": list(logs)})

        extra_metrics: dict = {"transfer_from": cfg_dict.get("base_model_name")}
        if cfg_dict.get("wandb_enabled"):
            wb_cfg = {"model_id": model_id, "model_name": tm.name, "architecture": tm.architecture, "dataset_id": ds.id, "dataset_name": ds.name, "dataset_total_points": ds.total_points, "epochs": tcfg.epochs, "batch_size": tcfg.batch_size, "learning_rate": tcfg.learning_rate, "num_points": tcfg.num_points, "voxel_size": tcfg.voxel_size, "augmentation": tcfg.augmentation, "aug_config": tcfg.aug_config, "transfer_from": cfg_dict.get("base_model_name"), "freeze_backbone": tcfg.freeze_backbone, "freeze_epochs": tcfg.freeze_epochs, "backbone_lr_mult": tcfg.backbone_lr_mult}
            wb_logger = WandbRunLogger(project=cfg_dict.get("wandb_project"), entity=cfg_dict.get("wandb_entity"), run_name=cfg_dict.get("wandb_run_name") or tm.name, tags=list(cfg_dict.get("wandb_tags") or [tm.architecture]), mode=cfg_dict.get("wandb_mode"), config=wb_cfg, on_log=on_log)
            extra_metrics.update({"wandb_enabled": True, "wandb_project": wb_logger.project, "wandb_mode": wb_logger.effective_mode, "wandb_run_id": wb_logger.run_id, "wandb_url": wb_logger.run_url, "wandb_run_dir": wb_logger.run_dir})
            tm.metrics = {**(tm.metrics or {}), **extra_metrics}; db.commit()

        def on_epoch(payload: dict):
            tm.current_epoch, tm.checkpoint_path, tm.metrics = payload["epoch"], str(ckpt_path), {**payload["metrics"], **extra_metrics}
            db.commit()
            if wb_logger is not None:
                wb_logger.log_epoch(payload["latest"])
            job_hub.publish(channel, {"type": "epoch", "model_id": model_id, "status": "training", "current_epoch": tm.current_epoch, "total_epochs": tm.total_epochs, "metrics": tm.metrics, "logs": list(logs)})

        final_metrics = PointCloudTrainer(config=tcfg, checkpoint_path=ckpt_path, on_epoch=on_epoch, on_log=on_log, stop_event=stop_ev).fit(samples)
        if ckpt_path.exists():
            try:
                from app.ml.inference.onnx_runtime import export_checkpoint_to_onnx
                exp = export_checkpoint_to_onnx(ckpt_path, settings.checkpoints_dir / f"{model_id}.onnx")
                tm.onnx_path = exp["onnx_path"]
                on_log(f"Exported lightweight ONNX model ({exp['file_size_mb']} MB) -> {model_id}.onnx")
            except Exception as exp_exc:
                on_log(f"Warning: ONNX export skipped ({exp_exc})")

        if wb_logger is not None:
            fm = final_metrics or {}
            wb_logger.log_summary({"best/miou": fm.get("miou"), "best/overall_acc": fm.get("overall_acc"), "param_count": fm.get("param_count"), "stopped_early": bool(stop_ev.is_set())})
            if settings.ALLOW_WANDB_CHECKPOINT_UPLOAD and cfg_dict.get("wandb_log_checkpoint") and ckpt_path.exists():
                wb_logger.log_checkpoint_artifact(ckpt_path, tm.name, metadata={"architecture": tm.architecture, "miou": fm.get("miou"), "overall_acc": fm.get("overall_acc")})

        tm.checkpoint_path, tm.metrics = str(ckpt_path), {**(final_metrics or tm.metrics or {}), **extra_metrics}
        tm.status, tm.completed_at = ("stopped" if stop_ev.is_set() else "completed"), datetime.now(timezone.utc)
        db.commit()
        job_hub.publish(channel, {"type": "completed", "model_id": model_id, "status": tm.status, "current_epoch": tm.current_epoch, "total_epochs": tm.total_epochs, "metrics": tm.metrics, "logs": list(logs)})
    except Exception as exc:
        db.rollback()
        if (tm := db.query(TrainedModel).filter(TrainedModel.id == model_id).first()):
            logs.append(f"ERROR: {exc}"); tm.status, tm.logs = "failed", list(logs); db.commit()
        job_hub.publish(channel, {"type": "failed", "model_id": model_id, "status": "failed", "error": str(exc), "logs": list(logs)})
    finally:
        if wb_logger is not None:
            wb_logger.finish()
        db.close()


@celery_app.task(bind=True, queue="gpu")
def train_model_task(self, model_id: str):
    execute_training_job(model_id)

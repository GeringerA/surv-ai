"""PyTorch Training Pipeline with AMP, Cosine Annealing, Checkpointing, and CLI dry-run."""

import argparse
from dataclasses import asdict, dataclass
from pathlib import Path
import threading
import time
from typing import Callable, Dict, List, Optional

import numpy as np
import torch
from torch.utils.data import DataLoader

from app.core.classes import CLASS_NAMES, NUM_CLASSES
from app.ml.architectures.registry import build_model, count_parameters
from app.ml.datasets.pointcloud_dataset import LabeledPointCloudDataset, PointCloudSample
from app.ml.training.losses import PointCloudSegmentationLoss, compute_segmentation_metrics


@dataclass
class TrainingConfig:
    architecture: str = "pointnet2"; num_classes: int = NUM_CLASSES; in_channels: int = 7; batch_size: int = 4
    learning_rate: float = 0.002; weight_decay: float = 1e-4; epochs: int = 10; num_points: int = 2048; voxel_size: float = 0.35
    augmentation: bool = True; train_samples_per_epoch: int = 32; val_samples_per_epoch: int = 10
    base_checkpoint_path: Optional[str] = None; freeze_backbone: bool = False; freeze_epochs: int = 0; backbone_lr_mult: float = 0.2
    aug_config: Optional[Dict] = None


class PointCloudTrainer:
    """Trains PointNet++ or VoxelUNet3D on labeled LiDAR point clouds."""

    def __init__(self, config: TrainingConfig, checkpoint_path: Path, on_epoch: Optional[Callable[[Dict], None]] = None, on_log: Optional[Callable[[str], None]] = None, stop_event: Optional[threading.Event] = None):
        self.config, self.checkpoint_path = config, Path(checkpoint_path)
        self.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        self.on_epoch, self.on_log, self.stop_event = on_epoch, on_log, stop_event or threading.Event()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def _log(self, msg: str) -> None:
        if self.on_log:
            self.on_log(msg)

    def _run_epoch(self, model, loader, criterion, use_amp: bool, optimizer=None, scaler=None):
        is_train = optimizer is not None
        model.train(is_train)
        losses, preds, targets = [], [], []
        with (torch.enable_grad() if is_train else torch.no_grad()):
            for xyz, feats, lbl in loader:
                xyz, feats, lbl = xyz.to(self.device), feats.to(self.device), lbl.to(self.device)
                if is_train:
                    optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=use_amp):
                    logits = model(xyz, feats)
                    loss = criterion(logits, lbl)
                if is_train and scaler is not None:
                    scaler.scale(loss).backward(); scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    scaler.step(optimizer); scaler.update()
                else:
                    preds.append(logits.argmax(-1).cpu().numpy().ravel()); targets.append(lbl.cpu().numpy().ravel())
                losses.append(float(loss.item()))
        avg_loss = float(np.mean(losses)) if losses else 0.0
        return (avg_loss, 0.0, 0.0, {}) if is_train else (avg_loss, *compute_segmentation_metrics(np.concatenate(preds), np.concatenate(targets), self.config.num_classes))

    def fit(self, train_clouds: List[PointCloudSample], val_clouds: Optional[List[PointCloudSample]] = None) -> Dict:
        cfg, val_clouds = self.config, val_clouds or train_clouds
        train_ds = LabeledPointCloudDataset(train_clouds, cfg.num_points, samples_per_epoch=cfg.train_samples_per_epoch, augment=cfg.augmentation, aug_config=cfg.aug_config, seed=42)
        val_ds = LabeledPointCloudDataset(val_clouds, cfg.num_points, samples_per_epoch=cfg.val_samples_per_epoch, augment=False, seed=101)
        train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True)
        val_loader = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False)

        model_kwargs = {"width_mult": 0.75} if cfg.architecture == "pointnet2" else ({"grid_size": 24, "base_channels": 24} if cfg.architecture in ("voxel_unet", "sparse_unet") else {})
        model = build_model(cfg.architecture, num_classes=cfg.num_classes, in_channels=cfg.in_channels, **model_kwargs).to(self.device)
        params = count_parameters(model)
        self._log(f"Initialized {cfg.architecture} ({params['total']:,} params) on {self.device}")

        is_transfer = False
        if cfg.base_checkpoint_path and Path(cfg.base_checkpoint_path).exists():
            src_sd = torch.load(cfg.base_checkpoint_path, map_location=self.device, weights_only=False).get("model_state_dict") or {}
            dst_sd = model.state_dict()
            matched = {k: v for k, v in src_sd.items() if k in dst_sd and tuple(v.shape) == tuple(dst_sd[k].shape)}
            if matched:
                model.load_state_dict(matched, strict=False); is_transfer = True
            self._log(f"Transfer learning: loaded {len(matched)}/{len(dst_sd)} tensors from {Path(cfg.base_checkpoint_path).name}")

        head_p = [p for n, p in model.named_parameters() if n.startswith(("head.", "classifier.", "fusion."))]
        bb_p = [p for n, p in model.named_parameters() if not n.startswith(("head.", "classifier.", "fusion."))]
        bb_frozen = bool(is_transfer and (cfg.freeze_backbone or cfg.freeze_epochs > 0))
        if bb_frozen and bb_p:
            for p in bb_p:
                p.requires_grad = False
            self._log(f"Backbone {'permanently frozen' if cfg.freeze_backbone else f'frozen for first {cfg.freeze_epochs} epoch(s)'} ({len(bb_p)} tensors); fine-tuning head.")

        criterion = PointCloudSegmentationLoss(class_weights=train_ds.compute_class_weights(cfg.num_classes).to(self.device))
        opt_groups = [{"params": bb_p, "lr": cfg.learning_rate * float(cfg.backbone_lr_mult)}, {"params": head_p, "lr": cfg.learning_rate}] if (is_transfer and bb_p and head_p) else [{"params": model.parameters(), "lr": cfg.learning_rate}]
        optimizer = torch.optim.AdamW(opt_groups, lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, cfg.epochs))
        use_amp = self.device.type == "cuda"
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

        best_miou, best_metrics, history = -1.0, {}, []
        for epoch in range(1, cfg.epochs + 1):
            if self.stop_event.is_set():
                self._log(f"Training stopped early at epoch {epoch - 1}.")
                break
            if bb_frozen and not cfg.freeze_backbone and cfg.freeze_epochs > 0 and epoch == cfg.freeze_epochs + 1:
                for p in bb_p:
                    p.requires_grad = True
                bb_frozen = False
                self._log(f"Unfroze backbone layers at epoch {epoch} for end-to-end fine-tuning (lr mult={cfg.backbone_lr_mult}x).")

            t0 = time.time()
            train_loss, _, _, _ = self._run_epoch(model, train_loader, criterion, use_amp, optimizer, scaler)
            scheduler.step()
            val_loss, acc, miou, per_cls = self._run_epoch(model, val_loader, criterion, use_amp)
            elapsed = time.time() - t0
            rec = {"epoch": epoch, "train_loss": round(train_loss, 4), "val_loss": round(val_loss, 4), "val_acc": acc, "val_miou": miou, "lr": round(float(scheduler.get_last_lr()[0]), 6), "duration_sec": round(elapsed, 2), "per_class_iou": per_cls}
            history.append(rec)
            self._log(f"Epoch {epoch}/{cfg.epochs} | train_loss={train_loss:.4f} val_loss={val_loss:.4f} acc={acc:.3f} mIoU={miou:.3f} ({elapsed:.1f}s)")

            if miou >= best_miou:
                best_miou = miou
                best_metrics = {"miou": miou, "overall_acc": acc, "per_class_iou": per_cls, "param_count": params["total"], "device": str(self.device), "epoch_history": history}
                torch.save({"architecture": cfg.architecture, "model_kwargs": model_kwargs, "config": asdict(cfg), "class_names": CLASS_NAMES, "model_state_dict": model.state_dict(), "metrics": best_metrics}, self.checkpoint_path)
            if self.on_epoch:
                self.on_epoch({"epoch": epoch, "total_epochs": cfg.epochs, "latest": rec, "metrics": {**best_metrics, "epoch_history": history}})

        if best_metrics:
            best_metrics["epoch_history"] = history
        return best_metrics


def run_dry_run() -> None:
    """Smoke-test training loop on a synthetic civil corridor."""
    from app.core.config import settings
    from app.services.synthetic_lidar import generate_civil_corridor
    scan = generate_civil_corridor(num_points=25_000, seed=7)
    cfg = TrainingConfig(architecture="voxel_unet", epochs=2, batch_size=4, num_points=1024, train_samples_per_epoch=12, val_samples_per_epoch=4)
    ckpt = settings.checkpoints_dir / "dry_run_smoke.pt"
    metrics = PointCloudTrainer(cfg, ckpt, on_log=lambda m: print(" ", m)).fit([PointCloudSample(scan["positions"], scan["rgb"], scan["intensity"], scan["labels"])])
    print(f"[SURV.AI Trainer Dry-Run] Completed! Best mIoU={metrics['miou']:.4f}, Checkpoint={ckpt}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="SURV.AI Point Cloud Trainer")
    p.add_argument("--dry-run", action="store_true", help="Run fast 2-epoch smoke test")
    if p.parse_args().dry_run:
        run_dry_run()

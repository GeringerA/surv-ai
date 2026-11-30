"""PyTorch Training Pipeline with AMP, Cosine Annealing, Checkpointing, and CLI dry-run."""

import argparse
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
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
    architecture: str = "pointnet2"
    num_classes: int = NUM_CLASSES
    in_channels: int = 7
    batch_size: int = 4
    learning_rate: float = 0.002
    weight_decay: float = 1e-4
    epochs: int = 10
    num_points: int = 2048
    voxel_size: float = 0.35
    augmentation: bool = True
    train_samples_per_epoch: int = 32
    val_samples_per_epoch: int = 10


class PointCloudTrainer:
    """Trains PointNet++ or VoxelUNet3D on labeled LiDAR point clouds."""

    def __init__(
        self,
        config: TrainingConfig,
        checkpoint_path: Path,
        on_epoch: Optional[Callable[[Dict], None]] = None,
        on_log: Optional[Callable[[str], None]] = None,
        stop_event: Optional[threading.Event] = None,
    ):
        self.config = config
        self.checkpoint_path = Path(checkpoint_path)
        self.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        self.on_epoch = on_epoch
        self.on_log = on_log
        self.stop_event = stop_event or threading.Event()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def _log(self, msg: str) -> None:
        if self.on_log:
            self.on_log(msg)

    def fit(
        self,
        train_clouds: List[PointCloudSample],
        val_clouds: Optional[List[PointCloudSample]] = None,
    ) -> Dict:
        if not val_clouds:
            val_clouds = train_clouds

        train_ds = LabeledPointCloudDataset(
            train_clouds,
            num_points=self.config.num_points,
            samples_per_epoch=self.config.train_samples_per_epoch,
            augment=self.config.augmentation,
            seed=42,
        )
        val_ds = LabeledPointCloudDataset(
            val_clouds,
            num_points=self.config.num_points,
            samples_per_epoch=self.config.val_samples_per_epoch,
            augment=False,
            seed=101,
        )

        train_loader = DataLoader(train_ds, batch_size=self.config.batch_size, shuffle=True, drop_last=False)
        val_loader = DataLoader(val_ds, batch_size=self.config.batch_size, shuffle=False, drop_last=False)

        model_kwargs = {}
        if self.config.architecture == "pointnet2":
            model_kwargs["width_mult"] = 0.75
        elif self.config.architecture in ("voxel_unet", "sparse_unet"):
            model_kwargs["grid_size"] = 24
            model_kwargs["base_channels"] = 24

        model = build_model(
            self.config.architecture,
            num_classes=self.config.num_classes,
            in_channels=self.config.in_channels,
            **model_kwargs,
        ).to(self.device)
        params = count_parameters(model)
        self._log(
            f"Initialized {self.config.architecture} ({params['total']:,} params) on {self.device}"
        )

        weights = train_ds.compute_class_weights(self.config.num_classes).to(self.device)
        criterion = PointCloudSegmentationLoss(class_weights=weights)
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=self.config.learning_rate,
            weight_decay=self.config.weight_decay,
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(1, self.config.epochs)
        )
        use_amp = self.device.type == "cuda"
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

        best_miou = -1.0
        best_metrics: Dict = {}
        history: List[Dict] = []

        for epoch in range(1, self.config.epochs + 1):
            if self.stop_event.is_set():
                self._log(f"Training stopped early at epoch {epoch - 1}.")
                break

            t0 = time.time()
            model.train()
            train_losses = []
            for xyz, feats, lbl in train_loader:
                xyz = xyz.to(self.device)
                feats = feats.to(self.device)
                lbl = lbl.to(self.device)

                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=use_amp):
                    logits = model(xyz, feats)
                    loss = criterion(logits, lbl)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                scaler.step(optimizer)
                scaler.update()
                train_losses.append(float(loss.item()))

            scheduler.step()

            # Validation
            model.eval()
            val_losses = []
            all_preds = []
            all_targets = []
            with torch.no_grad():
                for xyz, feats, lbl in val_loader:
                    xyz = xyz.to(self.device)
                    feats = feats.to(self.device)
                    lbl = lbl.to(self.device)
                    with torch.amp.autocast("cuda", enabled=use_amp):
                        logits = model(xyz, feats)
                        loss = criterion(logits, lbl)
                    val_losses.append(float(loss.item()))
                    all_preds.append(logits.argmax(dim=-1).cpu().numpy().ravel())
                    all_targets.append(lbl.cpu().numpy().ravel())

            train_loss = float(np.mean(train_losses)) if train_losses else 0.0
            val_loss = float(np.mean(val_losses)) if val_losses else 0.0
            acc, miou, per_class_iou = compute_segmentation_metrics(
                np.concatenate(all_preds), np.concatenate(all_targets), self.config.num_classes
            )
            lr_now = float(scheduler.get_last_lr()[0])
            elapsed = time.time() - t0

            epoch_record = {
                "epoch": epoch,
                "train_loss": round(train_loss, 4),
                "val_loss": round(val_loss, 4),
                "val_acc": acc,
                "val_miou": miou,
                "lr": round(lr_now, 6),
                "duration_sec": round(elapsed, 2),
                "per_class_iou": per_class_iou,
            }
            history.append(epoch_record)
            self._log(
                f"Epoch {epoch}/{self.config.epochs} | train_loss={train_loss:.4f} val_loss={val_loss:.4f} acc={acc:.3f} mIoU={miou:.3f} ({elapsed:.1f}s)"
            )

            if miou >= best_miou:
                best_miou = miou
                best_metrics = {
                    "miou": miou,
                    "overall_acc": acc,
                    "per_class_iou": per_class_iou,
                    "param_count": params["total"],
                    "device": str(self.device),
                    "epoch_history": history,
                }
                torch.save(
                    {
                        "architecture": self.config.architecture,
                        "model_kwargs": model_kwargs,
                        "config": asdict(self.config),
                        "class_names": CLASS_NAMES,
                        "model_state_dict": model.state_dict(),
                        "metrics": best_metrics,
                    },
                    self.checkpoint_path,
                )

            if self.on_epoch:
                self.on_epoch(
                    {
                        "epoch": epoch,
                        "total_epochs": self.config.epochs,
                        "latest": epoch_record,
                        "metrics": {
                            **best_metrics,
                            "epoch_history": history,
                        },
                    }
                )

        if best_metrics:
            best_metrics["epoch_history"] = history
        return best_metrics


def run_dry_run() -> None:
    """Smoke-test training loop on a synthetic civil corridor."""
    from app.core.config import settings
    from app.services.synthetic_lidar import generate_civil_corridor

    print("[SURV.AI Trainer Dry-Run] Generating synthetic corridor...")
    scan = generate_civil_corridor(num_points=25_000, seed=7)
    sample = PointCloudSample(
        positions=scan["positions"],
        rgb=scan["rgb"],
        intensity=scan["intensity"],
        labels=scan["labels"],
    )
    cfg = TrainingConfig(
        architecture="voxel_unet",
        epochs=2,
        batch_size=4,
        num_points=1024,
        train_samples_per_epoch=12,
        val_samples_per_epoch=4,
    )
    ckpt = settings.checkpoints_dir / "dry_run_smoke.pt"
    trainer = PointCloudTrainer(cfg, ckpt, on_log=lambda m: print(" ", m))
    metrics = trainer.fit([sample])
    print(f"[SURV.AI Trainer Dry-Run] Completed! Best mIoU={metrics['miou']:.4f}, Checkpoint={ckpt}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SURV.AI Point Cloud Trainer")
    parser.add_argument("--dry-run", action="store_true", help="Run fast 2-epoch smoke test")
    args = parser.parse_args()
    if args.dry_run:
        run_dry_run()

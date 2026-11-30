"""Architecture registry factory for SURV.AI PyTorch models."""

from typing import Any, Dict

import torch.nn as nn

from app.core.classes import NUM_CLASSES
from app.ml.architectures.pointnet2 import PointNet2SemanticSeg
from app.ml.architectures.voxel_unet import VoxelUNet3D


def build_model(
    architecture: str,
    num_classes: int = NUM_CLASSES,
    in_channels: int = 7,
    **kwargs: Any,
) -> nn.Module:
    """Instantiate a point cloud segmentation model by architecture key."""
    arch = architecture.lower().strip()
    if arch == "pointnet2":
        return PointNet2SemanticSeg(
            num_classes=num_classes,
            in_channels=in_channels,
            width_mult=float(kwargs.get("width_mult", 1.0)),
        )
    if arch in ("voxel_unet", "sparse_unet"):
        return VoxelUNet3D(
            num_classes=num_classes,
            in_channels=in_channels,
            grid_size=int(kwargs.get("grid_size", 24)),
            base_channels=int(kwargs.get("base_channels", 24)),
        )
    raise ValueError(f"Unsupported architecture: {architecture}")


def count_parameters(model: nn.Module) -> Dict[str, int]:
    """Return total and trainable parameter counts."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": int(total), "trainable": int(trainable)}

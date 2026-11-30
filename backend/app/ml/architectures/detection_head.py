"""Anchor-free 3D object detection head + 3D IoU NMS for poles, signs, and vehicles."""

from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn


class DetectionHead3D(nn.Module):
    """Predicts per-point 3D oriented bounding box proposals from backbone embeddings."""

    def __init__(self, in_channels: int = 128, num_det_classes: int = 3):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Linear(in_channels, 64),
            nn.LayerNorm(64),
            nn.GELU(),
        )
        self.offset_head = nn.Linear(64, 3)      # center delta (dx, dy, dz)
        self.size_head = nn.Linear(64, 3)        # positive (l, w, h) via softplus
        self.yaw_head = nn.Linear(64, 2)         # (sin(yaw), cos(yaw))
        self.cls_head = nn.Linear(64, num_det_classes + 1)  # +1 for background

    def forward(self, xyz: torch.Tensor, embeddings: torch.Tensor) -> Dict[str, torch.Tensor]:
        h = self.stem(embeddings)
        centers = xyz + self.offset_head(h)
        sizes = torch.nn.functional.softplus(self.size_head(h)) + 0.1
        yaw_vec = self.yaw_head(h)
        yaw = torch.atan2(yaw_vec[..., 0], yaw_vec[..., 1])
        cls_logits = self.cls_head(h)
        return {
            "centers": centers,
            "sizes": sizes,
            "yaw": yaw,
            "cls_logits": cls_logits,
        }


def nms_3d_axis_aligned(
    boxes: np.ndarray, scores: np.ndarray, iou_threshold: float = 0.25
) -> List[int]:
    """Fast 3D axis-aligned NMS on (M, 6) [cx, cy, cz, l, w, h] boxes."""
    if len(boxes) == 0:
        return []
    order = np.argsort(scores)[::-1]
    keep: List[int] = []
    half = boxes[:, 3:6] * 0.5
    bmin = boxes[:, :3] - half
    bmax = boxes[:, :3] + half
    vols = np.prod(boxes[:, 3:6], axis=1).clip(min=1e-6)

    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        inter_min = np.maximum(bmin[i], bmin[rest])
        inter_max = np.minimum(bmax[i], bmax[rest])
        inter_dims = np.maximum(0.0, inter_max - inter_min)
        inter_vol = np.prod(inter_dims, axis=1)
        union_vol = vols[i] + vols[rest] - inter_vol
        iou = inter_vol / np.maximum(union_vol, 1e-6)
        order = rest[iou <= iou_threshold]
    return keep

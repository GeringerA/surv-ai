"""Loss functions and IoU evaluation metrics for imbalanced 3D point cloud segmentation."""

from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from app.core.classes import CLASS_NAMES, NUM_CLASSES


class PointCloudSegmentationLoss(nn.Module):
    """Combined weighted Cross-Entropy + Multi-Class Soft Dice Loss (IoU proxy)."""

    def __init__(self, class_weights: Optional[torch.Tensor] = None, dice_weight: float = 0.35, ignore_index: int = -1):
        super().__init__()
        self.dice_weight, self.ignore_index = dice_weight, ignore_index
        self.ce = nn.CrossEntropyLoss(weight=class_weights, ignore_index=ignore_index)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        c = logits.shape[-1]
        flat_logits, flat_targets = logits.reshape(-1, c), targets.reshape(-1)
        ce_loss = self.ce(flat_logits, flat_targets)
        valid_mask = flat_targets != self.ignore_index
        if not valid_mask.any():
            return ce_loss
        probs_v = F.softmax(flat_logits[valid_mask], dim=-1)
        one_hot = F.one_hot(flat_targets[valid_mask].clamp(0, c - 1), num_classes=c).float()
        dice = (2.0 * (probs_v * one_hot).sum(dim=0) + 1e-6) / (probs_v.sum(dim=0) + one_hot.sum(dim=0) + 1e-6)
        present = one_hot.sum(dim=0) > 0
        dice_loss = 1.0 - dice[present].mean() if present.any() else torch.tensor(0.0, device=logits.device)
        return (1.0 - self.dice_weight) * ce_loss + self.dice_weight * dice_loss


def compute_segmentation_metrics(
    preds: np.ndarray, targets: np.ndarray, num_classes: int = NUM_CLASSES
) -> Tuple[float, float, Dict[str, float]]:
    """Compute overall accuracy, mIoU across present classes, and per-class IoU dict."""
    valid = (targets >= 0) & (targets < num_classes)
    if not np.any(valid):
        return 0.0, 0.0, {}
    p, t = preds[valid], targets[valid]
    overall_acc = float(np.mean(p == t))
    per_class_iou: Dict[str, float] = {}
    ious = []
    for cid in range(num_classes):
        pm, tm = p == cid, t == cid
        inter = int(np.sum(pm & tm))
        union = int(np.sum(pm | tm))
        if union > 0:
            iou = inter / union
            per_class_iou[CLASS_NAMES[cid]] = round(iou, 4)
            if cid > 0:
                ious.append(iou)
    miou = float(np.mean(ious)) if ious else overall_acc
    return round(overall_acc, 4), round(miou, 4), per_class_iou

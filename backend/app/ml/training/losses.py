"""Loss functions and IoU evaluation metrics for imbalanced 3D point cloud segmentation."""

from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from app.core.classes import CLASS_NAMES, NUM_CLASSES


class PointCloudSegmentationLoss(nn.Module):
    """Combined weighted Cross-Entropy + Multi-Class Soft Dice Loss (IoU proxy)."""

    def __init__(
        self,
        class_weights: Optional[torch.Tensor] = None,
        dice_weight: float = 0.35,
        ignore_index: int = -1,
    ):
        super().__init__()
        self.dice_weight = dice_weight
        self.ignore_index = ignore_index
        self.ce = nn.CrossEntropyLoss(weight=class_weights, ignore_index=ignore_index)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        # logits: (B, N, C), targets: (B, N)
        b, n, c = logits.shape
        flat_logits = logits.reshape(b * n, c)
        flat_targets = targets.reshape(b * n)
        ce_loss = self.ce(flat_logits, flat_targets)

        # Soft Dice over present classes
        probs = F.softmax(flat_logits, dim=-1)
        valid_mask = flat_targets != self.ignore_index
        if valid_mask.sum() == 0:
            return ce_loss

        probs_v = probs[valid_mask]
        targets_v = flat_targets[valid_mask].clamp(0, c - 1)
        one_hot = F.one_hot(targets_v, num_classes=c).float()

        intersection = (probs_v * one_hot).sum(dim=0)
        denom = probs_v.sum(dim=0) + one_hot.sum(dim=0) + 1e-6
        dice_per_class = (2.0 * intersection + 1e-6) / denom
        present = one_hot.sum(dim=0) > 0
        dice_loss = 1.0 - dice_per_class[present].mean() if present.any() else torch.tensor(0.0, device=logits.device)

        return (1.0 - self.dice_weight) * ce_loss + self.dice_weight * dice_loss


def compute_segmentation_metrics(
    preds: np.ndarray, targets: np.ndarray, num_classes: int = NUM_CLASSES
) -> Tuple[float, float, Dict[str, float]]:
    """Compute overall accuracy, mIoU across present classes, and per-class IoU dict."""
    valid = (targets >= 0) & (targets < num_classes)
    if not np.any(valid):
        return 0.0, 0.0, {}

    p = preds[valid]
    t = targets[valid]
    overall_acc = float(np.mean(p == t))

    per_class_iou: Dict[str, float] = {}
    ious = []
    for cid in range(num_classes):
        tp = int(np.sum((p == cid) & (t == cid)))
        fp = int(np.sum((p == cid) & (t != cid)))
        fn = int(np.sum((p != cid) & (t == cid)))
        union = tp + fp + fn
        if union > 0:
            iou = float(tp / union)
            per_class_iou[CLASS_NAMES[cid]] = round(iou, 4)
            if cid > 0:  # exclude class 0 Unclassified from mIoU if other classes exist
                ious.append(iou)
    miou = float(np.mean(ious)) if ious else overall_acc
    return round(overall_acc, 4), round(miou, 4), per_class_iou

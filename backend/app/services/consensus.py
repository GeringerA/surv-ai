"""Multi-annotator consensus & inter-annotator agreement (Cohen's Kappa & per-class IoU)."""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
from sklearn.metrics import cohen_kappa_score

from app.core.classes import CLASS_NAMES, NUM_CLASSES


def compute_consensus_metrics(layers: List[Tuple[str, str, np.ndarray]]) -> Dict:
    """Compute agreement statistics across 2+ annotator label arrays."""
    if len(layers) < 2:
        n = layers[0][2].shape[0] if layers else 0
        return {
            "annotator_count": len(layers),
            "compared_points": 0,
            "agreement_rate": 1.0,
            "cohens_kappa": 1.0,
            "disagreement_count": 0,
            "per_class_iou": {},
            "disagreement_mask": np.zeros(n, dtype=np.uint8),
        }

    (id_a, name_a, lbl_a), (id_b, name_b, lbl_b) = layers[0], layers[1]
    both = (lbl_a > 0) & (lbl_b > 0)
    mask = np.zeros(lbl_a.shape[0], dtype=np.uint8)
    mask[(lbl_a > 0) | (lbl_b > 0)] = 1
    disagree = both & (lbl_a != lbl_b)
    mask[disagree] = 2

    compared = int(np.sum(both))
    base = {
        "annotator_count": len(layers),
        "annotator_a": {"id": id_a, "name": name_a},
        "annotator_b": {"id": id_b, "name": name_b},
        "compared_points": compared,
        "disagreement_mask": mask,
    }
    if compared == 0:
        return {**base, "agreement_rate": 1.0, "cohens_kappa": 1.0, "disagreement_count": 0, "per_class_iou": {}}

    a_v, b_v = lbl_a[both], lbl_b[both]
    agree_rate = float(np.mean(a_v == b_v))
    try:
        kappa = float(cohen_kappa_score(a_v, b_v))
        if np.isnan(kappa):
            kappa = 1.0
    except Exception:
        kappa = agree_rate

    per_class_iou: Dict[str, float] = {}
    for cid in range(1, NUM_CLASSES):
        inter = int(np.sum((a_v == cid) & (b_v == cid)))
        union = int(np.sum((a_v == cid) | (b_v == cid)))
        if union > 0:
            per_class_iou[CLASS_NAMES[cid]] = round(float(inter / union), 4)

    return {
        **base,
        "agreement_rate": round(agree_rate, 4),
        "cohens_kappa": round(kappa, 4),
        "disagreement_count": int(np.sum(disagree)),
        "per_class_iou": per_class_iou,
    }


def resolve_consensus_labels(arrays: List[np.ndarray], strategy: str = "majority") -> np.ndarray:
    """Resolve conflicts across label arrays via majority vote, accept_a, or accept_b."""
    if not arrays:
        return np.zeros(0, dtype=np.uint8)
    if strategy == "accept_a" or len(arrays) == 1:
        return arrays[0].copy()
    if strategy == "accept_b" and len(arrays) >= 2:
        return arrays[1].copy()

    out = arrays[0].copy()
    if len(arrays) >= 3:
        stacked = np.stack(arrays, axis=0)
        thresh = len(arrays) / 2.0
        for cid in range(1, NUM_CLASSES):
            out = np.where(np.sum(stacked == cid, axis=0) > thresh, cid, out)
    else:
        out = np.where((arrays[0] == 0) & (arrays[1] > 0), arrays[1], arrays[0])
    return out.astype(np.uint8)

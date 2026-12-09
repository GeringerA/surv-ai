"""Unsupervised 3D point cloud clustering (DBSCAN & MiniBatchKMeans) with sensitivity tuning."""

from __future__ import annotations

import colorsys
import json
import struct
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.spatial import cKDTree
from sklearn.cluster import DBSCAN, MiniBatchKMeans

from app.core.classes import CLASS_NAMES

CLUSTER_MAGIC = 0x53434C55  # "SCLU"


def _cluster_hex_color(cid: int) -> str:
    r, g, b = colorsys.hsv_to_rgb((cid * 0.61803398875) % 1.0, 0.78, 0.94)
    return f"#{int(r * 255):02x}{int(g * 255):02x}{int(b * 255):02x}"


def cluster_pointcloud(
    positions: np.ndarray, rgb: np.ndarray, intensity: np.ndarray, labels: Optional[np.ndarray] = None,
    algorithm: str = "dbscan", sensitivity: float = 0.5, z_weight: float = 1.5,
    color_weight: float = 0.35, intensity_weight: float = 0.30, exclude_ground: bool = False,
    min_cluster_size: int = 25, bounds_min: Optional[Sequence[float]] = None, bounds_max: Optional[Sequence[float]] = None,
) -> Tuple[bytes, Dict[str, Any]]:
    """Run fast unsupervised spatial+feature clustering on a point cloud or Limit Box ROI."""
    t0 = time.perf_counter()
    n_total = int(positions.shape[0])
    if n_total == 0:
        raise ValueError("Point cloud has zero points.")

    mask = np.ones(n_total, dtype=bool)
    if bounds_min is not None and bounds_max is not None and len(bounds_min) == 3 and len(bounds_max) == 3:
        lo, hi = np.asarray(bounds_min, dtype=np.float32), np.asarray(bounds_max, dtype=np.float32)
        mask &= np.all((positions >= lo) & (positions <= hi), axis=1)

    if exclude_ground:
        cand_tmp = np.flatnonzero(mask)
        if cand_tmp.size > 0:
            if labels is not None and int(np.count_nonzero(np.isin(labels[cand_tmp], [1, 2]))) >= 20:
                mask &= ~np.isin(labels, [1, 2])
            elif float(np.ptp(positions[cand_tmp, 2])) > 0.45:
                mask &= positions[:, 2] > (float(np.percentile(positions[cand_tmp, 2], 15)) + 0.22)

    cand_idx = np.flatnonzero(mask)
    if cand_idx.size < max(10, min(int(min_cluster_size), 50)):
        raise ValueError(f"Too few points ({cand_idx.size}) after filtering for clustering.")

    sens = float(np.clip(sensitivity, 0.05, 1.0))
    rep_idx = cand_idx[:: max(1, cand_idx.size // 45_000)][:45_000] if cand_idx.size > 45_000 else cand_idx
    rep_pos = positions[rep_idx].astype(np.float32)
    xyz_local = rep_pos - rep_pos.mean(axis=0, keepdims=True)
    rep_rgb = rgb[rep_idx].astype(np.float32) / 255.0
    rep_int = intensity[rep_idx].astype(np.float32).reshape(-1, 1)

    alg = (algorithm or "dbscan").strip().lower()
    eps_used: Optional[float] = None
    k_used: Optional[int] = None

    if alg == "kmeans":
        k_used = min(max(2, min(48, int(round(4 + sens * 36)))), max(2, rep_idx.size // 4))
        std_xyz = np.maximum(xyz_local.std(axis=0, keepdims=True), 1e-3)
        feats = [xyz_local[:, :2] / std_xyz[:, :2], (xyz_local[:, 2:3] / std_xyz[:, 2:3]) * float(z_weight)]
        if color_weight > 0.0:
            feats.append((rep_rgb - rep_rgb.mean(axis=0, keepdims=True)) * (float(color_weight) * 1.5))
        if intensity_weight > 0.0:
            feats.append((rep_int - rep_int.mean(axis=0, keepdims=True)) * (float(intensity_weight) * 2.0))
        rep_raw = MiniBatchKMeans(n_clusters=k_used, random_state=42, batch_size=4096, n_init="auto").fit_predict(np.hstack(feats).astype(np.float32))
    else:
        alg = "dbscan"
        eps_used = float(2.2 * (0.08 ** sens))
        eff_min = max(4, int(round(float(min_cluster_size) * (rep_idx.size / cand_idx.size) * (1.35 - 0.75 * sens))))
        feats = [xyz_local[:, :2], xyz_local[:, 2:3] * float(z_weight)]
        if color_weight > 0.0:
            feats.append(rep_rgb * (float(color_weight) * eps_used * 0.65))
        if intensity_weight > 0.0:
            feats.append(rep_int * (float(intensity_weight) * eps_used * 0.65))
        rep_raw = DBSCAN(eps=eps_used, min_samples=eff_min, n_jobs=-1).fit_predict(np.hstack(feats).astype(np.float32))

    if rep_idx.size == cand_idx.size:
        cand_raw = rep_raw.astype(np.int32)
    else:
        _, nn = cKDTree(rep_pos).query(positions[cand_idx].astype(np.float32), k=1, workers=-1)
        cand_raw = rep_raw[nn].astype(np.int32)

    valid_mask = cand_raw >= 0
    cluster_u16 = np.zeros(n_total, dtype=np.uint16)
    summaries: List[Dict[str, Any]] = []
    if np.any(valid_mask):
        u_ids, u_counts = np.unique(cand_raw[valid_mask], return_counts=True)
        min_keep = max(5, int(min_cluster_size)) if alg == "dbscan" else 1
        kept = [int(u_ids[i]) for i in np.argsort(-u_counts) if int(u_counts[i]) >= min_keep][:65534]
        remap = np.zeros(int(u_ids.max()) + 1, dtype=np.uint16)
        for rank, old_id in enumerate(kept, start=1):
            remap[old_id] = rank
        cand_mapped = np.zeros(cand_idx.size, dtype=np.uint16)
        cand_mapped[valid_mask] = remap[cand_raw[valid_mask]]
        cluster_u16[cand_idx] = cand_mapped

        nz_local = np.flatnonzero(cand_mapped > 0)
        if nz_local.size > 0:
            s_order = np.argsort(cand_mapped[nz_local], kind="mergesort")
            s_cids, s_pts = cand_mapped[nz_local][s_order], cand_idx[nz_local][s_order]
            starts = np.flatnonzero(np.concatenate([[True], s_cids[1:] != s_cids[:-1]]))
            ends = np.concatenate([starts[1:], [len(s_cids)]])
            for st, en in zip(starts[:150], ends[:150]):
                cid, pt_idx = int(s_cids[st]), s_pts[st:en]
                c_pos = positions[pt_idx]
                bmin, bmax, cent = c_pos.min(axis=0), c_pos.max(axis=0), c_pos.mean(axis=0)
                sz = np.maximum(bmax - bmin, 0.01)
                dom_name = "Unclassified"
                if labels is not None and pt_idx.size > 0:
                    lu, lc = np.unique(labels[pt_idx], return_counts=True)
                    dom_id = int(lu[int(np.argmax(lc))])
                    if 0 <= dom_id < len(CLASS_NAMES):
                        dom_name = CLASS_NAMES[dom_id]
                summaries.append({
                    "id": cid, "point_count": int(pt_idx.size),
                    "centroid": [round(float(v), 3) for v in cent],
                    "bounds_min": [round(float(v), 3) for v in bmin],
                    "bounds_max": [round(float(v), 3) for v in bmax],
                    "size_xyz": [round(float(v), 2) for v in sz],
                    "dominant_class": dom_name, "color_hex": _cluster_hex_color(cid),
                })

    clustered_pts = int(np.count_nonzero(cluster_u16 > 0))
    meta: Dict[str, Any] = {
        "algorithm": alg, "sensitivity": round(sens, 3),
        "eps_m": round(eps_used, 3) if eps_used is not None else None, "k_clusters": k_used,
        "cluster_count": int(cluster_u16.max()), "candidate_points": int(cand_idx.size),
        "clustered_points": clustered_pts, "noise_points": int(cand_idx.size - clustered_pts),
        "duration_sec": round(time.perf_counter() - t0, 3), "clusters": summaries,
    }
    json_bytes = json.dumps(meta, separators=(",", ":")).encode("utf-8")
    return struct.pack("<4I", CLUSTER_MAGIC, 1, n_total, len(json_bytes)) + json_bytes + np.ascontiguousarray(cluster_u16, dtype="<u2").tobytes(), meta

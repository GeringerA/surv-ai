"""Utility pole, traffic sign, and vehicle OBB detector via DBSCAN + PCA/cylinder fitting."""

from typing import Dict, List

import numpy as np
from sklearn.cluster import DBSCAN

from app.ml.vectorization.fit_metrics import cap_points, compute_obb_fit_metrics


def _fit_vertical_structure_obb(pts: np.ndarray, class_id: int, idx: int) -> Dict:
    bmin, bmax = pts.min(axis=0), pts.max(axis=0)
    center = ((bmin + bmax) * 0.5).round(3).tolist()
    dims = np.maximum(bmax - bmin, 0.25)
    centered = pts - pts.mean(axis=0)
    axis = np.linalg.svd(centered, full_matrices=False)[2][0]
    lean_deg = float(np.degrees(np.arccos(np.clip(abs(float(axis[2])), -1.0, 1.0))))

    prefix = {7: "Utility Pole", 9: "Traffic Sign"}.get(class_id, "Vehicle")
    if class_id == 7:
        dims[:2] = np.clip(dims[:2], 0.3, 2.2)

    eigvals, eigvecs = np.linalg.eigh(np.cov(centered[:, :2].T) if pts.shape[0] > 3 else np.eye(2))
    major_xy = eigvecs[:, int(np.argmax(eigvals))]
    yaw = float(np.arctan2(major_xy[1], major_xy[0]))
    size_list = [round(float(v), 3) for v in dims]
    fit = compute_obb_fit_metrics(np.array(center), np.array(size_list), yaw, pts, class_id=class_id)
    attrs = {"height_m": round(float(bmax[2] - bmin[2]), 2), "base_z_m": round(float(bmin[2]), 3), "lean_deg": round(lean_deg, 2), "point_count": int(pts.shape[0]), "fit": fit}
    if "radius_mean_m" in fit:
        attrs["radius_mean_m"] = fit["radius_mean_m"]
    return {
        "annotation_type": "obb", "class_id": class_id, "instance_id": idx, "label": f"{prefix} #{idx}",
        "geometry": {"center": center, "size": size_list, "yaw": round(yaw, 4)},
        "attributes": attrs,
        "confidence": round(float(np.clip(0.55 + 0.42 * fit["inlier_ratio"] - 0.5 * fit["rmse_3d_m"], 0.45, 0.99)), 2),
    }


def extract_object_obbs(positions: np.ndarray, labels: np.ndarray) -> List[Dict]:
    """Cluster utility poles (7), traffic signs (9), and vehicles (10) into 3D OBBs."""
    results: List[Dict] = []
    for class_id, eps, min_samples in ((7, 1.2, 20), (9, 1.0, 12), (10, 1.4, 30)):
        pts = cap_points(positions[labels == class_id], 35_000)
        if pts.shape[0] < min_samples:
            continue
        db_labels = DBSCAN(eps=eps, min_samples=min_samples, n_jobs=-1).fit(pts[:, :2]).labels_
        inst = 1
        for cid in sorted(c for c in set(db_labels) if c != -1):
            c_pts = pts[db_labels == cid]
            if c_pts.shape[0] < min_samples or (class_id == 7 and float(np.ptp(c_pts[:, 2])) < 4.0):
                continue
            results.append(_fit_vertical_structure_obb(c_pts, class_id, inst))
            inst += 1
    return results

"""Utility pole, traffic sign, and vehicle OBB detector via DBSCAN + PCA/cylinder fitting."""

from typing import Dict, List

import numpy as np
from sklearn.cluster import DBSCAN

from app.ml.vectorization.fit_metrics import compute_obb_fit_metrics


def _fit_vertical_structure_obb(pts: np.ndarray, class_id: int, idx: int) -> Dict:
    bmin = pts.min(axis=0)
    bmax = pts.max(axis=0)
    center = ((bmin + bmax) * 0.5).round(3).tolist()
    dims = np.maximum(bmax - bmin, 0.25)

    # Estimate lean angle relative to +Z vertical axis via SVD principal eigenvector
    centered = pts - pts.mean(axis=0)
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    axis = vt[0]
    if axis[2] < 0:
        axis = -axis
    lean_deg = float(np.degrees(np.arccos(np.clip(axis[2], -1.0, 1.0))))

    if class_id == 7:
        prefix = "Utility Pole"
        dims[0] = float(np.clip(dims[0], 0.3, 2.2))
        dims[1] = float(np.clip(dims[1], 0.3, 2.2))
    elif class_id == 9:
        prefix = "Traffic Sign"
    else:
        prefix = "Vehicle"

    # Estimate yaw from XY covariance
    xy_cov = np.cov(centered[:, :2].T) if pts.shape[0] > 3 else np.eye(2)
    eigvals, eigvecs = np.linalg.eigh(xy_cov)
    major_xy = eigvecs[:, int(np.argmax(eigvals))]
    yaw = float(np.arctan2(major_xy[1], major_xy[0]))

    size_list = [round(float(dims[0]), 3), round(float(dims[1]), 3), round(float(dims[2]), 3)]
    fit = compute_obb_fit_metrics(np.array(center), np.array(size_list), yaw, pts, class_id=class_id)
    conf = round(float(np.clip(0.55 + 0.42 * fit["inlier_ratio"] - 0.5 * fit["rmse_3d_m"], 0.45, 0.99)), 2)

    attrs = {
        "height_m": round(float(bmax[2] - bmin[2]), 2),
        "base_z_m": round(float(bmin[2]), 3),
        "lean_deg": round(lean_deg, 2),
        "point_count": int(pts.shape[0]),
        "fit": fit,
    }
    if "radius_mean_m" in fit:
        attrs["radius_mean_m"] = fit["radius_mean_m"]

    return {
        "annotation_type": "obb",
        "class_id": class_id,
        "instance_id": idx,
        "label": f"{prefix} #{idx}",
        "geometry": {
            "center": center,
            "size": size_list,
            "yaw": round(yaw, 4),
        },
        "attributes": attrs,
        "confidence": conf,
    }


def extract_object_obbs(positions: np.ndarray, labels: np.ndarray) -> List[Dict]:
    """Cluster utility poles (7), traffic signs (9), and vehicles (10) into 3D OBBs."""
    results: List[Dict] = []
    specs = [
        (7, 1.2, 20),   # Utility poles
        (9, 1.0, 12),   # Traffic signs
        (10, 1.4, 30),  # Vehicles
    ]
    for class_id, eps, min_samples in specs:
        pts = positions[labels == class_id]
        if pts.shape[0] < min_samples:
            continue
        if pts.shape[0] > 35_000:
            stride = max(1, pts.shape[0] // 35_000)
            pts = pts[::stride][:35_000]
        clustering = DBSCAN(eps=eps, min_samples=min_samples, n_jobs=-1).fit(pts[:, :2])
        inst = 1
        for cid in sorted(set(clustering.labels_)):
            if cid == -1:
                continue
            c_pts = pts[clustering.labels_ == cid]
            if c_pts.shape[0] < min_samples:
                continue
            height_m = float(c_pts[:, 2].max() - c_pts[:, 2].min())
            if class_id == 7 and height_m < 4.0:
                continue
            results.append(_fit_vertical_structure_obb(c_pts, class_id, inst))
            inst += 1
    return results

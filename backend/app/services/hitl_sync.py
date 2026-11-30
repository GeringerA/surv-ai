"""Human-in-the-Loop (HITL) CAD correction metrics & CAD-to-PointCloud label projection."""

import math
from typing import Any, Dict, List, Tuple

import numpy as np


def compute_geometry_shift_metrics(
    orig_geom: Dict[str, Any], new_geom: Dict[str, Any], annotation_type: str
) -> Dict[str, float]:
    """Measure geometric displacement between original AI prediction and human correction."""
    if annotation_type in ("polyline", "polygon"):
        v_orig = np.asarray(orig_geom.get("vertices") or [], dtype=np.float32)
        v_new = np.asarray(new_geom.get("vertices") or [], dtype=np.float32)
        if v_orig.size == 0 or v_new.size == 0:
            return {"mean_vertex_shift_m": 0.0, "max_vertex_shift_m": 0.0}

        if len(v_orig) == len(v_new):
            dists = np.linalg.norm(v_new - v_orig, axis=1)
        else:
            dmat = np.linalg.norm(v_new[:, None, :] - v_orig[None, :, :], axis=2)
            dists = np.concatenate([dmat.min(axis=1), dmat.min(axis=0)])

        return {
            "mean_vertex_shift_m": round(float(np.mean(dists)), 4),
            "max_vertex_shift_m": round(float(np.max(dists)), 4),
            "orig_vertex_count": int(len(v_orig)),
            "new_vertex_count": int(len(v_new)),
        }

    if annotation_type == "obb":
        c0 = np.asarray(orig_geom.get("center") or [0.0, 0.0, 0.0], dtype=np.float32)
        c1 = np.asarray(new_geom.get("center") or [0.0, 0.0, 0.0], dtype=np.float32)
        s0 = np.asarray(orig_geom.get("size") or [1.0, 1.0, 1.0], dtype=np.float32)
        s1 = np.asarray(new_geom.get("size") or [1.0, 1.0, 1.0], dtype=np.float32)
        y0 = float(orig_geom.get("yaw", 0.0))
        y1 = float(new_geom.get("yaw", 0.0))
        dyaw = abs(math.degrees((y1 - y0 + math.pi) % (2 * math.pi) - math.pi))
        center_shift = float(np.linalg.norm(c1 - c0))
        size_delta = float(np.linalg.norm(s1 - s0))
        return {
            "mean_vertex_shift_m": round(center_shift, 4),
            "center_shift_m": round(center_shift, 4),
            "yaw_delta_deg": round(dyaw, 2),
            "size_delta_m": round(size_delta, 4),
        }

    return {"mean_vertex_shift_m": 0.0}


def _points_in_polygon_2d(xy: np.ndarray, poly_xy: np.ndarray) -> np.ndarray:
    """Vectorized ray-casting point-in-polygon test in 2D."""
    n_pts = xy.shape[0]
    inside = np.zeros(n_pts, dtype=bool)
    px = xy[:, 0]
    py = xy[:, 1]
    m = len(poly_xy)
    for i in range(m):
        j = (i - 1) % m
        xi, yi = poly_xy[i, 0], poly_xy[i, 1]
        xj, yj = poly_xy[j, 0], poly_xy[j, 1]
        intersect = ((yi > py) != (yj > py)) & (px < (xj - xi) * (py - yi) / (yj - yi + 1e-9) + xi)
        inside ^= intersect
    return inside


def project_cad_geometries_to_point_labels(
    positions: np.ndarray,
    current_labels: np.ndarray,
    geometries: List[Any],
    tolerance_m: float = 0.55,
) -> Tuple[np.ndarray, int]:
    """Project verified/corrected CAD geometries back onto point cloud classification labels."""
    updated = current_labels.copy()
    n = positions.shape[0]
    if n == 0 or not geometries:
        return updated, 0

    for g in geometries:
        geom = g.geometry or {}
        cid = int(g.class_id)
        gtype = g.annotation_type

        if gtype == "polyline":
            verts = np.asarray(geom.get("vertices") or [], dtype=np.float32)
            if verts.shape[0] < 2:
                continue
            mask = np.zeros(n, dtype=bool)
            tol2 = tolerance_m * tolerance_m
            for i in range(len(verts) - 1):
                a = verts[i]
                b = verts[i + 1]
                ab = b - a
                ab2 = float(np.dot(ab, ab))
                if ab2 < 1e-8:
                    d2 = np.sum((positions - a) ** 2, axis=1)
                    mask |= d2 <= tol2
                else:
                    smin = np.minimum(a, b) - tolerance_m
                    smax = np.maximum(a, b) + tolerance_m
                    cand = np.all((positions >= smin) & (positions <= smax), axis=1)
                    if not np.any(cand):
                        continue
                    sub = positions[cand]
                    t = np.clip(((sub - a) @ ab) / ab2, 0.0, 1.0)
                    proj = a + t[:, None] * ab[None, :]
                    d2 = np.sum((sub - proj) ** 2, axis=1)
                    cand_idx = np.where(cand)[0]
                    mask[cand_idx[d2 <= tol2]] = True
            updated[mask] = cid

        elif gtype == "polygon":
            verts = np.asarray(geom.get("vertices") or [], dtype=np.float32)
            if verts.shape[0] < 3:
                continue
            xy_poly = verts[:, :2]
            xmin, ymin = xy_poly.min(axis=0) - 0.35
            xmax, ymax = xy_poly.max(axis=0) + 0.35
            cand = (
                (positions[:, 0] >= xmin)
                & (positions[:, 0] <= xmax)
                & (positions[:, 1] >= ymin)
                & (positions[:, 1] <= ymax)
                & (positions[:, 2] >= float(positions[:, 2].min()) + 0.35)
            )
            if np.any(cand):
                cand_idx = np.where(cand)[0]
                inside = _points_in_polygon_2d(positions[cand_idx, :2], xy_poly)
                updated[cand_idx[inside]] = cid

        elif gtype == "obb":
            c = np.asarray(geom.get("center") or [0.0, 0.0, 0.0], dtype=np.float32)
            s = np.asarray(geom.get("size") or [1.0, 1.0, 1.0], dtype=np.float32)
            yaw = float(geom.get("yaw", 0.0))
            half = (s * 0.5) + 0.15
            max_r = float(np.linalg.norm(half[:2]))
            cand = (
                (np.abs(positions[:, 0] - c[0]) <= max_r)
                & (np.abs(positions[:, 1] - c[1]) <= max_r)
                & (np.abs(positions[:, 2] - c[2]) <= half[2])
            )
            if np.any(cand):
                cand_idx = np.where(cand)[0]
                rel = positions[cand_idx] - c
                ca, sa = math.cos(-yaw), math.sin(-yaw)
                lx = rel[:, 0] * ca - rel[:, 1] * sa
                ly = rel[:, 0] * sa + rel[:, 1] * ca
                inside = (np.abs(lx) <= half[0]) & (np.abs(ly) <= half[1]) & (np.abs(rel[:, 2]) <= half[2])
                updated[cand_idx[inside]] = cid

    num_changed = int(np.sum(updated != current_labels))
    return updated, num_changed

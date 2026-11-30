"""Survey-grade residual and fit-accuracy metrics for vectorized/edited CAD geometries."""

import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


def _quality_grade(rmse_3d_m: float, support_points: int) -> str:
    if support_points < 3:
        return "unverified"
    if rmse_3d_m <= 0.05:
        return "tight"
    if rmse_3d_m <= 0.15:
        return "acceptable"
    return "loose"


def polyline_length_m(verts: np.ndarray, closed: bool = False) -> float:
    """Total 3D length of a polyline (or closed polygon perimeter) in meters."""
    if len(verts) < 2:
        return 0.0
    if closed and len(verts) >= 3:
        next_v = np.roll(verts, -1, axis=0)
        return float(np.sum(np.linalg.norm(next_v - verts, axis=1)))
    return float(np.sum(np.linalg.norm(verts[1:] - verts[:-1], axis=1)))


def _point_to_segments_errors(
    pts: np.ndarray, verts: np.ndarray, closed: bool = False
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute nearest-segment 3D/XY/Z residuals for each point against a 3D polyline/polygon.

    Returns (d_3d, d_xy, d_z, best_seg_idx, seg_lengths).
    """
    n_pts = pts.shape[0]
    n_verts = verts.shape[0]
    if closed and n_verts >= 3:
        starts = verts
        ends = np.roll(verts, -1, axis=0)
    else:
        starts = verts[:-1]
        ends = verts[1:]

    n_seg = starts.shape[0]
    seg_lengths = np.linalg.norm(ends - starts, axis=1)

    if n_pts == 0 or n_seg == 0:
        empty_f = np.zeros(n_pts, dtype=np.float32)
        empty_i = np.zeros(n_pts, dtype=np.int32)
        return empty_f, empty_f, empty_f, empty_i, seg_lengths

    best_d3 = np.full(n_pts, np.inf, dtype=np.float64)
    best_dxy = np.zeros(n_pts, dtype=np.float64)
    best_dz = np.zeros(n_pts, dtype=np.float64)
    best_seg = np.zeros(n_pts, dtype=np.int32)

    pts64 = pts.astype(np.float64)
    for idx in range(n_seg):
        a = starts[idx].astype(np.float64)
        b = ends[idx].astype(np.float64)
        ab = b - a
        ab2 = float(np.dot(ab, ab))
        if ab2 < 1e-10:
            proj = np.broadcast_to(a, pts64.shape)
        else:
            t = np.clip(((pts64 - a) @ ab) / ab2, 0.0, 1.0)
            proj = a + t[:, None] * ab[None, :]
        diff = pts64 - proj
        d3 = np.linalg.norm(diff, axis=1)
        better = d3 < best_d3
        if np.any(better):
            best_d3[better] = d3[better]
            best_dxy[better] = np.hypot(diff[better, 0], diff[better, 1])
            best_dz[better] = np.abs(diff[better, 2])
            best_seg[better] = idx

    return best_d3, best_dxy, best_dz, best_seg, seg_lengths


def compute_polyline_fit_metrics(
    verts: np.ndarray,
    pts: np.ndarray,
    fit_model: str = "polyline_3d",
    inlier_tol_m: float = 0.08,
    r_squared: Optional[float] = None,
) -> Dict[str, Any]:
    """Compute RMSE, percentiles, inlier ratio, and per-segment residuals for a 3D polyline fit."""
    verts_arr = np.asarray(verts, dtype=np.float32)
    pts_arr = np.asarray(pts, dtype=np.float32)

    if len(verts_arr) < 2 or pts_arr.shape[0] == 0:
        out: Dict[str, Any] = {
            "fit_model": fit_model,
            "rmse_3d_m": 0.0,
            "rmse_xy_m": 0.0,
            "rmse_z_m": 0.0,
            "mean_err_m": 0.0,
            "p95_err_m": 0.0,
            "max_err_m": 0.0,
            "inlier_ratio": 0.0,
            "inlier_tol_m": round(float(inlier_tol_m), 4),
            "support_points": int(pts_arr.shape[0]),
            "quality_grade": "unverified",
            "segment_errors": [],
        }
        if r_squared is not None:
            out["r_squared"] = round(float(r_squared), 4)
        return out

    d3, dxy, dz, best_seg, seg_lengths = _point_to_segments_errors(pts_arr, verts_arr, closed=False)

    rmse_3d = float(np.sqrt(np.mean(d3 ** 2)))
    rmse_xy = float(np.sqrt(np.mean(dxy ** 2)))
    rmse_z = float(np.sqrt(np.mean(dz ** 2)))
    mean_err = float(np.mean(d3))
    p95_err = float(np.percentile(d3, 95))
    max_err = float(np.max(d3))
    inlier_ratio = float(np.mean(d3 <= inlier_tol_m))

    seg_errors: List[Dict[str, Any]] = []
    for s_idx in range(len(seg_lengths)):
        m = best_seg == s_idx
        cnt = int(np.sum(m))
        seg_errors.append(
            {
                "seg_index": s_idx,
                "length_m": round(float(seg_lengths[s_idx]), 3),
                "rmse_3d_m": round(float(np.sqrt(np.mean(d3[m] ** 2))), 4) if cnt > 0 else 0.0,
                "max_err_m": round(float(np.max(d3[m])), 4) if cnt > 0 else 0.0,
                "point_count": cnt,
            }
        )

    out = {
        "fit_model": fit_model,
        "rmse_3d_m": round(rmse_3d, 4),
        "rmse_xy_m": round(rmse_xy, 4),
        "rmse_z_m": round(rmse_z, 4),
        "mean_err_m": round(mean_err, 4),
        "p95_err_m": round(p95_err, 4),
        "max_err_m": round(max_err, 4),
        "inlier_ratio": round(inlier_ratio, 4),
        "inlier_tol_m": round(float(inlier_tol_m), 4),
        "support_points": int(pts_arr.shape[0]),
        "quality_grade": _quality_grade(rmse_3d, int(pts_arr.shape[0])),
        "segment_errors": seg_errors,
    }
    if r_squared is not None:
        out["r_squared"] = round(float(r_squared), 4)
    return out


def _shoelace_area_2d(xy: np.ndarray) -> float:
    if len(xy) < 3:
        return 0.0
    x = xy[:, 0]
    y = xy[:, 1]
    return float(0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def compute_polygon_fit_metrics(
    verts: np.ndarray,
    pts: np.ndarray,
    rectangularity: Optional[float] = None,
    inlier_tol_m: float = 0.15,
    feature_type: str = "building_footprint",
) -> Dict[str, Any]:
    """Compute XY edge & Z residuals for a 3D building footprint (wall base) or roofline/eave."""
    verts_arr = np.asarray(verts, dtype=np.float32)
    pts_arr = np.asarray(pts, dtype=np.float32)

    fit_model = "roof_eave_polygon" if feature_type == "building_roofline" else "wall_footprint_polygon"
    area_m2 = _shoelace_area_2d(verts_arr[:, :2]) if len(verts_arr) >= 3 else 0.0
    perim_m = polyline_length_m(verts_arr, closed=True) if len(verts_arr) >= 3 else 0.0

    if len(verts_arr) < 3 or pts_arr.shape[0] == 0:
        out: Dict[str, Any] = {
            "fit_model": fit_model,
            "rmse_3d_m": 0.0,
            "rmse_xy_m": 0.0,
            "rmse_z_m": 0.0,
            "mean_err_m": 0.0,
            "p95_err_m": 0.0,
            "max_err_m": 0.0,
            "inlier_ratio": 0.0,
            "inlier_tol_m": round(float(inlier_tol_m), 4),
            "area_m2": round(area_m2, 2),
            "perimeter_m": round(perim_m, 2),
            "support_points": int(pts_arr.shape[0]),
            "quality_grade": "unverified",
            "segment_errors": [],
        }
        if rectangularity is not None:
            out["rectangularity"] = round(float(rectangularity), 4)
        return out

    _, dxy_all, _, best_seg_all, seg_lengths = _point_to_segments_errors(pts_arr, verts_arr, closed=True)

    poly_z = float(np.median(verts_arr[:, 2]))
    z_top = float(np.percentile(pts_arr[:, 2], 95))

    if feature_type == "building_roofline":
        # Roof/eave boundary: evaluate XY edge residual near roof perimeter and Z planarity across roof points
        roof_mask = pts_arr[:, 2] >= (poly_z - 0.65)
        edge_mask = (roof_mask & (dxy_all <= 1.0)) if int(np.sum(roof_mask & (dxy_all <= 1.0))) >= 8 else (dxy_all <= 0.85)
        if int(np.sum(edge_mask)) < 5:
            edge_mask = np.ones(pts_arr.shape[0], dtype=bool)
        z_band = np.abs(pts_arr[:, 2] - poly_z) <= 0.65
        dz = np.abs(pts_arr[z_band, 2] - poly_z) if int(np.sum(z_band)) >= 5 else np.abs(pts_arr[:, 2] - poly_z)
    else:
        # Wall footprint at ground/base elevation: evaluate XY residual strictly against vertical wall returns (below roof overhang)
        wall_mask = (pts_arr[:, 2] > (poly_z + 0.25)) & (pts_arr[:, 2] < (z_top - 0.55))
        if int(np.sum(wall_mask)) < 10:
            wall_mask = pts_arr[:, 2] < (z_top - 0.35)
        if int(np.sum(wall_mask)) >= 10:
            edge_mask = wall_mask & (dxy_all <= 1.0)
            if int(np.sum(edge_mask)) < 10:
                edge_mask = wall_mask
        else:
            edge_mask = dxy_all <= 0.85
            if int(np.sum(edge_mask)) < 5:
                edge_mask = np.ones(pts_arr.shape[0], dtype=bool)
        base_band = np.abs(pts_arr[:, 2] - poly_z) <= 0.65
        dz = np.abs(pts_arr[base_band, 2] - poly_z) if int(np.sum(base_band)) >= 5 else np.zeros(1, dtype=np.float32)

    dxy = dxy_all[edge_mask]
    best_seg = best_seg_all[edge_mask]

    rmse_xy = float(np.sqrt(np.mean(dxy ** 2)))
    rmse_z = float(np.sqrt(np.mean(dz ** 2))) if dz.size > 0 else 0.0
    rmse_3d = float(math.hypot(rmse_xy, rmse_z))
    mean_err = float(np.mean(dxy))
    p95_err = float(np.percentile(dxy, 95))
    max_err = float(np.max(dxy))
    inlier_ratio = float(np.mean(dxy <= inlier_tol_m))

    seg_errors: List[Dict[str, Any]] = []
    for s_idx in range(len(seg_lengths)):
        m = best_seg == s_idx
        cnt = int(np.sum(m))
        seg_errors.append(
            {
                "seg_index": s_idx,
                "length_m": round(float(seg_lengths[s_idx]), 3),
                "rmse_3d_m": round(float(np.sqrt(np.mean(dxy[m] ** 2))), 4) if cnt > 0 else 0.0,
                "max_err_m": round(float(np.max(dxy[m])), 4) if cnt > 0 else 0.0,
                "point_count": cnt,
            }
        )

    out = {
        "fit_model": fit_model,
        "rmse_3d_m": round(rmse_3d, 4),
        "rmse_xy_m": round(rmse_xy, 4),
        "rmse_z_m": round(rmse_z, 4),
        "mean_err_m": round(mean_err, 4),
        "p95_err_m": round(p95_err, 4),
        "max_err_m": round(max_err, 4),
        "inlier_ratio": round(inlier_ratio, 4),
        "inlier_tol_m": round(float(inlier_tol_m), 4),
        "area_m2": round(area_m2, 2),
        "perimeter_m": round(perim_m, 2),
        "support_points": int(pts_arr.shape[0]),
        "quality_grade": _quality_grade(rmse_3d, int(pts_arr.shape[0])),
        "segment_errors": seg_errors,
    }
    if rectangularity is not None:
        out["rectangularity"] = round(float(rectangularity), 4)
    return out


def compute_obb_fit_metrics(
    center: np.ndarray,
    size: np.ndarray,
    yaw: float,
    pts: np.ndarray,
    class_id: int,
) -> Dict[str, Any]:
    """Compute cylinder radial residuals (poles) or OBB surface residuals (signs/vehicles)."""
    pts_arr = np.asarray(pts, dtype=np.float32)
    c = np.asarray(center, dtype=np.float64)
    s = np.asarray(size, dtype=np.float64)

    if pts_arr.shape[0] < 3:
        return {
            "fit_model": "vertical_cylinder" if class_id == 7 else "oriented_bbox",
            "rmse_3d_m": 0.0,
            "rmse_xy_m": 0.0,
            "rmse_z_m": 0.0,
            "mean_err_m": 0.0,
            "p95_err_m": 0.0,
            "max_err_m": 0.0,
            "inlier_ratio": 0.0,
            "inlier_tol_m": 0.08 if class_id == 7 else 0.12,
            "support_points": int(pts_arr.shape[0]),
            "quality_grade": "unverified",
            "segment_errors": [],
        }

    if class_id == 7:
        # Fit cylinder axis via SVD on cluster points and measure radial consistency
        pts64 = pts_arr.astype(np.float64)
        mean_p = pts64.mean(axis=0)
        centered = pts64 - mean_p
        _, _, vt = np.linalg.svd(centered, full_matrices=False)
        axis = vt[0]
        proj = centered @ axis
        perp_vec = centered - np.outer(proj, axis)
        radii = np.linalg.norm(perp_vec, axis=1)
        radius_mean = float(np.mean(radii))
        dr = np.abs(radii - radius_mean)
        tol = 0.08
        rmse_xy = float(np.sqrt(np.mean(dr ** 2)))
        z_top = float(c[2] + s[2] * 0.5)
        z_bot = float(c[2] - s[2] * 0.5)
        dz_out = np.maximum(0.0, np.maximum(z_bot - pts64[:, 2], pts64[:, 2] - z_top))
        rmse_z = float(np.sqrt(np.mean(dz_out ** 2)))
        rmse_3d = float(math.hypot(rmse_xy, rmse_z))
        return {
            "fit_model": "vertical_cylinder",
            "radius_mean_m": round(radius_mean, 4),
            "rmse_3d_m": round(rmse_3d, 4),
            "rmse_xy_m": round(rmse_xy, 4),
            "rmse_z_m": round(rmse_z, 4),
            "mean_err_m": round(float(np.mean(dr)), 4),
            "p95_err_m": round(float(np.percentile(dr, 95)), 4),
            "max_err_m": round(float(np.max(dr)), 4),
            "inlier_ratio": round(float(np.mean(dr <= tol)), 4),
            "inlier_tol_m": tol,
            "support_points": int(pts_arr.shape[0]),
            "quality_grade": _quality_grade(rmse_3d, int(pts_arr.shape[0])),
            "segment_errors": [],
        }

    # Oriented bounding box face/containment residual
    rel = pts_arr.astype(np.float64) - c
    ca, sa = math.cos(-yaw), math.sin(-yaw)
    lx = rel[:, 0] * ca - rel[:, 1] * sa
    ly = rel[:, 0] * sa + rel[:, 1] * ca
    lz = rel[:, 2]
    half = np.maximum(s * 0.5, 0.05)

    ex = np.maximum(0.0, np.abs(lx) - half[0])
    ey = np.maximum(0.0, np.abs(ly) - half[1])
    ez = np.maximum(0.0, np.abs(lz) - half[2])
    # If inside box, measure minimum distance to nearest OBB boundary surface
    inside = (ex == 0.0) & (ey == 0.0) & (ez == 0.0)
    surf_dist = np.sqrt(ex ** 2 + ey ** 2 + ez ** 2)
    if np.any(inside):
        dx_in = half[0] - np.abs(lx[inside])
        dy_in = half[1] - np.abs(ly[inside])
        dz_in = half[2] - np.abs(lz[inside])
        surf_dist[inside] = np.minimum(dx_in, np.minimum(dy_in, dz_in))

    tol = 0.12
    dxy = np.hypot(ex, ey)
    if np.any(inside):
        dxy[inside] = np.minimum(half[0] - np.abs(lx[inside]), half[1] - np.abs(ly[inside]))
    dz = ez.copy()
    if np.any(inside):
        dz[inside] = half[2] - np.abs(lz[inside])

    rmse_3d = float(np.sqrt(np.mean(surf_dist ** 2)))
    rmse_xy = float(np.sqrt(np.mean(dxy ** 2)))
    rmse_z = float(np.sqrt(np.mean(dz ** 2)))
    return {
        "fit_model": "oriented_bbox",
        "rmse_3d_m": round(rmse_3d, 4),
        "rmse_xy_m": round(rmse_xy, 4),
        "rmse_z_m": round(rmse_z, 4),
        "mean_err_m": round(float(np.mean(surf_dist)), 4),
        "p95_err_m": round(float(np.percentile(surf_dist, 95)), 4),
        "max_err_m": round(float(np.max(surf_dist)), 4),
        "inlier_ratio": round(float(np.mean(surf_dist <= tol)), 4),
        "inlier_tol_m": tol,
        "support_points": int(pts_arr.shape[0]),
        "quality_grade": _quality_grade(rmse_3d, int(pts_arr.shape[0])),
        "segment_errors": [],
    }


def evaluate_geometry_against_cloud(
    geom_dict: Dict[str, Any],
    annotation_type: str,
    class_id: int,
    positions: np.ndarray,
    labels: Optional[np.ndarray] = None,
    search_radius_m: float = 0.65,
) -> Dict[str, Any]:
    """Evaluate how tightly a CAD geometry fits nearby points in the point cloud."""
    if positions.shape[0] == 0:
        return {
            "fit_model": "unverified",
            "rmse_3d_m": 0.0,
            "rmse_xy_m": 0.0,
            "rmse_z_m": 0.0,
            "mean_err_m": 0.0,
            "p95_err_m": 0.0,
            "max_err_m": 0.0,
            "inlier_ratio": 0.0,
            "inlier_tol_m": 0.08,
            "support_points": 0,
            "quality_grade": "unverified",
            "segment_errors": [],
        }

    ftype = (geom_dict or {}).get("feature_type", "")

    if annotation_type == "polyline":
        verts = np.asarray((geom_dict or {}).get("vertices") or [], dtype=np.float32)
        if verts.shape[0] < 2:
            return compute_polyline_fit_metrics(verts, np.empty((0, 3), dtype=np.float32))
        bmin = verts.min(axis=0) - search_radius_m
        bmax = verts.max(axis=0) + search_radius_m
        cand_mask = np.all((positions >= bmin) & (positions <= bmax), axis=1)
        if labels is not None:
            cls_mask = cand_mask & (labels == class_id)
            if int(np.sum(cls_mask)) >= 5:
                cand_mask = cls_mask
        cand_pts = positions[cand_mask]
        if cand_pts.shape[0] > 0:
            d3, _, dz, _, _ = _point_to_segments_errors(cand_pts, verts, closed=False)
            near = d3 <= search_radius_m
            if ftype in ("curb_top", "curb_bottom") and int(np.sum(near & (dz <= 0.18))) >= 5:
                near = near & (dz <= 0.18)
            cand_pts = cand_pts[near]

        model_name = "catenary_parabola" if (class_id == 8 or ftype == "wire") else "polyline_3d"
        tol = 0.08 if class_id in (3, 8) else 0.12
        return compute_polyline_fit_metrics(verts, cand_pts, fit_model=model_name, inlier_tol_m=tol)

    if annotation_type == "polygon":
        verts = np.asarray((geom_dict or {}).get("vertices") or [], dtype=np.float32)
        if verts.shape[0] < 3:
            return compute_polygon_fit_metrics(verts, np.empty((0, 3), dtype=np.float32))
        xy = verts[:, :2]
        pad = max(search_radius_m, 0.85)
        xmin, ymin = xy.min(axis=0) - pad
        xmax, ymax = xy.max(axis=0) + pad
        cand_mask = (
            (positions[:, 0] >= xmin)
            & (positions[:, 0] <= xmax)
            & (positions[:, 1] >= ymin)
            & (positions[:, 1] <= ymax)
        )
        if labels is not None:
            cls_mask = cand_mask & (labels == class_id)
            if int(np.sum(cls_mask)) >= 10:
                cand_mask = cls_mask
        cand_pts = positions[cand_mask]
        return compute_polygon_fit_metrics(verts, cand_pts, feature_type=ftype or "building_footprint")

    if annotation_type == "obb":
        c = np.asarray((geom_dict or {}).get("center") or [0.0, 0.0, 0.0], dtype=np.float32)
        s = np.asarray((geom_dict or {}).get("size") or [1.0, 1.0, 1.0], dtype=np.float32)
        yaw = float((geom_dict or {}).get("yaw", 0.0))
        half = (s * 0.5) + 0.35
        max_r = float(math.hypot(half[0], half[1]))
        cand_mask = (
            (np.abs(positions[:, 0] - c[0]) <= max_r)
            & (np.abs(positions[:, 1] - c[1]) <= max_r)
            & (np.abs(positions[:, 2] - c[2]) <= half[2])
        )
        if labels is not None:
            cls_mask = cand_mask & (labels == class_id)
            if int(np.sum(cls_mask)) >= 5:
                cand_mask = cls_mask
        cand_pts = positions[cand_mask]
        return compute_obb_fit_metrics(c, s, yaw, cand_pts, class_id=class_id)

    return compute_polyline_fit_metrics(np.empty((0, 3)), np.empty((0, 3)))

"""Survey-grade residual and fit-accuracy metrics for vectorized/edited CAD geometries."""

import math
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

_rmse = lambda x: float(np.sqrt(np.mean(x ** 2))) if x.size > 0 else 0.0


def cap_points(pts: np.ndarray, max_n: int = 35_000) -> np.ndarray:
    """Stride-downsample point array deterministically when exceeding max_n."""
    return pts if pts.shape[0] <= max_n else pts[:: max(1, pts.shape[0] // max_n)][:max_n]


def polyline_length_m(verts: np.ndarray, closed: bool = False) -> float:
    """Total 3D length of a polyline (or closed polygon perimeter) in meters."""
    if len(verts) < 2:
        return 0.0
    diffs = (np.roll(verts, -1, axis=0) - verts) if (closed and len(verts) >= 3) else (verts[1:] - verts[:-1])
    return float(np.sum(np.linalg.norm(diffs, axis=1)))


def _point_to_segments_errors(pts: np.ndarray, verts: np.ndarray, closed: bool = False) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n_pts = pts.shape[0]
    starts, ends = (verts, np.roll(verts, -1, axis=0)) if (closed and verts.shape[0] >= 3) else (verts[:-1], verts[1:])
    seg_lengths = np.linalg.norm(ends - starts, axis=1)
    if n_pts == 0 or starts.shape[0] == 0:
        zf = np.zeros(n_pts, dtype=np.float32)
        return zf, zf, zf, np.zeros(n_pts, dtype=np.int32), seg_lengths

    best_d3, best_dxy, best_dz, best_seg = np.full(n_pts, np.inf), np.zeros(n_pts), np.zeros(n_pts), np.zeros(n_pts, dtype=np.int32)
    pts64 = pts.astype(np.float64)
    for idx, (a, b) in enumerate(zip(starts.astype(np.float64), ends.astype(np.float64))):
        ab = b - a
        ab2 = float(np.dot(ab, ab))
        diff = pts64 - (a if ab2 < 1e-10 else a + np.clip(((pts64 - a) @ ab) / ab2, 0.0, 1.0)[:, None] * ab[None, :])
        d3 = np.linalg.norm(diff, axis=1)
        if np.any(better := d3 < best_d3):
            best_d3[better], best_dxy[better], best_dz[better], best_seg[better] = d3[better], np.hypot(diff[better, 0], diff[better, 1]), np.abs(diff[better, 2]), idx
    return best_d3, best_dxy, best_dz, best_seg, seg_lengths


def _seg_errors_list(dists: np.ndarray, best_seg: np.ndarray, seg_lengths: np.ndarray) -> List[Dict[str, Any]]:
    return [
        {
            "seg_index": i, "length_m": round(float(sl), 3), "point_count": int(cnt),
            "rmse_3d_m": round(_rmse(dists[m]), 4) if cnt > 0 else 0.0,
            "max_err_m": round(float(np.max(dists[m])), 4) if cnt > 0 else 0.0,
        }
        for i, sl in enumerate(seg_lengths) for m in [best_seg == i] for cnt in [int(np.sum(m))]
    ]


def _fit_dict(fit_model: str, err: Optional[np.ndarray], rmse_3d: float, rmse_xy: float, rmse_z: float, tol: float, support: int, seg_errors=None, **extra: Any) -> Dict[str, Any]:
    empty = err is None or err.size == 0
    grade = "unverified" if (empty or support < 3) else ("tight" if rmse_3d <= 0.05 else ("acceptable" if rmse_3d <= 0.15 else "loose"))
    return {
        "fit_model": fit_model, "rmse_3d_m": round(rmse_3d, 4), "rmse_xy_m": round(rmse_xy, 4), "rmse_z_m": round(rmse_z, 4),
        "mean_err_m": 0.0 if empty else round(float(np.mean(err)), 4),
        "p95_err_m": 0.0 if empty else round(float(np.percentile(err, 95)), 4),
        "max_err_m": 0.0 if empty else round(float(np.max(err)), 4),
        "inlier_ratio": 0.0 if empty else round(float(np.mean(err <= tol)), 4),
        "inlier_tol_m": round(float(tol), 4), "support_points": int(support), "quality_grade": grade,
        "segment_errors": seg_errors or [], **extra,
    }


def compute_polyline_fit_metrics(verts: np.ndarray, pts: np.ndarray, fit_model: str = "polyline_3d", inlier_tol_m: float = 0.08, r_squared: Optional[float] = None) -> Dict[str, Any]:
    """Compute RMSE, percentiles, inlier ratio, and per-segment residuals for a 3D polyline fit."""
    v, p = np.asarray(verts, np.float32), np.asarray(pts, np.float32)
    extra = {"r_squared": round(float(r_squared), 4)} if r_squared is not None else {}
    if len(v) < 2 or p.shape[0] == 0:
        return _fit_dict(fit_model, None, 0.0, 0.0, 0.0, inlier_tol_m, p.shape[0], **extra)
    d3, dxy, dz, best_seg, seg_lengths = _point_to_segments_errors(p, v, closed=False)
    return _fit_dict(fit_model, d3, _rmse(d3), _rmse(dxy), _rmse(dz), inlier_tol_m, p.shape[0], _seg_errors_list(d3, best_seg, seg_lengths), **extra)


def compute_polygon_fit_metrics(verts: np.ndarray, pts: np.ndarray, rectangularity: Optional[float] = None, inlier_tol_m: float = 0.15, feature_type: str = "building_footprint") -> Dict[str, Any]:
    """Compute XY edge & Z residuals for a 3D building footprint (wall base) or roofline/eave."""
    v, p = np.asarray(verts, np.float32), np.asarray(pts, np.float32)
    fit_model = "roof_eave_polygon" if feature_type == "building_roofline" else "wall_footprint_polygon"
    xy = v[:, :2] if len(v) >= 3 else np.empty((0, 2), np.float32)
    area_m2 = float(0.5 * abs(np.dot(xy[:, 0], np.roll(xy[:, 1], -1)) - np.dot(xy[:, 1], np.roll(xy[:, 0], -1)))) if len(xy) >= 3 else 0.0
    extra: Dict[str, Any] = {"area_m2": round(area_m2, 2), "perimeter_m": round(polyline_length_m(v, closed=True) if len(v) >= 3 else 0.0, 2)}
    if rectangularity is not None:
        extra["rectangularity"] = round(float(rectangularity), 4)
    if len(v) < 3 or p.shape[0] == 0:
        return _fit_dict(fit_model, None, 0.0, 0.0, 0.0, inlier_tol_m, p.shape[0], **extra)

    _, dxy_all, _, best_seg_all, seg_lengths = _point_to_segments_errors(p, v, closed=True)
    poly_z, z_top = float(np.median(v[:, 2])), float(np.percentile(p[:, 2], 95))
    z_band = np.abs(p[:, 2] - poly_z) <= 0.65
    if feature_type == "building_roofline":
        edge_mask = (p[:, 2] >= poly_z - 0.65) & (dxy_all <= 1.0)
        if int(np.sum(edge_mask)) < 8:
            edge_mask = (dxy_all <= 0.85) if int(np.sum(dxy_all <= 0.85)) >= 5 else np.ones(p.shape[0], dtype=bool)
        dz = np.abs(p[z_band, 2] - poly_z) if int(np.sum(z_band)) >= 5 else np.abs(p[:, 2] - poly_z)
    else:
        wm = (p[:, 2] > poly_z + 0.25) & (p[:, 2] < z_top - 0.55)
        if int(np.sum(wm)) < 10:
            wm = p[:, 2] < z_top - 0.35
        edge_mask = (wm & (dxy_all <= 1.0)) if int(np.sum(wm & (dxy_all <= 1.0))) >= 10 else (wm if int(np.sum(wm)) >= 10 else ((dxy_all <= 0.85) if int(np.sum(dxy_all <= 0.85)) >= 5 else np.ones(p.shape[0], dtype=bool)))
        dz = np.abs(p[z_band, 2] - poly_z) if int(np.sum(z_band)) >= 5 else np.zeros(1, dtype=np.float32)

    dxy, best_seg = dxy_all[edge_mask], best_seg_all[edge_mask]
    rxy, rz = _rmse(dxy), _rmse(dz)
    return _fit_dict(fit_model, dxy, math.hypot(rxy, rz), rxy, rz, inlier_tol_m, p.shape[0], _seg_errors_list(dxy, best_seg, seg_lengths), **extra)


def compute_obb_fit_metrics(center: np.ndarray, size: np.ndarray, yaw: float, pts: np.ndarray, class_id: int) -> Dict[str, Any]:
    """Compute cylinder radial residuals (poles) or OBB surface residuals (signs/vehicles)."""
    pts_arr, c, s = np.asarray(pts, np.float32), np.asarray(center, np.float64), np.asarray(size, np.float64)
    fit_model, tol = ("vertical_cylinder", 0.08) if class_id == 7 else ("oriented_bbox", 0.12)
    if pts_arr.shape[0] < 3:
        return _fit_dict(fit_model, None, 0.0, 0.0, 0.0, tol, pts_arr.shape[0])
    pts64 = pts_arr.astype(np.float64)
    if class_id == 7:
        cen = pts64 - pts64.mean(axis=0)
        axis = np.linalg.svd(cen, full_matrices=False)[2][0]
        radii = np.linalg.norm(cen - np.outer(cen @ axis, axis), axis=1)
        rm = float(np.mean(radii))
        dr = np.abs(radii - rm)
        rxy, rz = _rmse(dr), _rmse(np.maximum(0.0, np.maximum(c[2] - s[2] * 0.5 - pts64[:, 2], pts64[:, 2] - (c[2] + s[2] * 0.5))))
        return _fit_dict(fit_model, dr, math.hypot(rxy, rz), rxy, rz, tol, pts_arr.shape[0], radius_mean_m=round(rm, 4))

    rel, ca, sa = pts64 - c, math.cos(-yaw), math.sin(-yaw)
    lx, ly, lz, half = rel[:, 0] * ca - rel[:, 1] * sa, rel[:, 0] * sa + rel[:, 1] * ca, rel[:, 2], np.maximum(s * 0.5, 0.05)
    ex, ey, ez = np.maximum(0.0, np.abs(lx) - half[0]), np.maximum(0.0, np.abs(ly) - half[1]), np.maximum(0.0, np.abs(lz) - half[2])
    sd, dxy, dz = np.sqrt(ex ** 2 + ey ** 2 + ez ** 2), np.hypot(ex, ey), ez.copy()
    if np.any(ins := (ex == 0.0) & (ey == 0.0) & (ez == 0.0)):
        dx_i, dy_i, dz_i = half[0] - np.abs(lx[ins]), half[1] - np.abs(ly[ins]), half[2] - np.abs(lz[ins])
        sd[ins], dxy[ins], dz[ins] = np.minimum(dx_i, np.minimum(dy_i, dz_i)), np.minimum(dx_i, dy_i), dz_i
    return _fit_dict(fit_model, sd, _rmse(sd), _rmse(dxy), _rmse(dz), tol, pts_arr.shape[0])


def evaluate_geometry_against_cloud(geom_dict: Dict[str, Any], annotation_type: str, class_id: int, positions: np.ndarray, labels: Optional[np.ndarray] = None, search_radius_m: float = 0.65) -> Dict[str, Any]:
    """Evaluate how tightly a CAD geometry fits nearby points in the point cloud."""
    if positions.shape[0] == 0:
        return _fit_dict("unverified", None, 0.0, 0.0, 0.0, 0.08, 0)
    gd, ftype = geom_dict or {}, (geom_dict or {}).get("feature_type", "")
    fcls = lambda m, mp: positions[cm] if (labels is not None and int(np.sum(cm := m & (labels == class_id))) >= mp) else positions[m]

    if annotation_type == "polyline":
        v = np.asarray(gd.get("vertices") or [], np.float32)
        if v.shape[0] < 2:
            return compute_polyline_fit_metrics(v, np.empty((0, 3), np.float32))
        pts = fcls(np.all((positions >= v.min(0) - search_radius_m) & (positions <= v.max(0) + search_radius_m), axis=1), 5)
        if pts.shape[0] > 0:
            d3, _, dz, _, _ = _point_to_segments_errors(pts, v, closed=False)
            near = d3 <= search_radius_m
            if ftype in ("curb_top", "curb_bottom") and int(np.sum(near & (dz <= 0.18))) >= 5:
                near &= dz <= 0.18
            pts = pts[near]
        return compute_polyline_fit_metrics(v, pts, fit_model="catenary_parabola" if (class_id == 8 or ftype == "wire") else "polyline_3d", inlier_tol_m=0.08 if class_id in (3, 8) else 0.12)
    if annotation_type == "polygon":
        v = np.asarray(gd.get("vertices") or [], np.float32)
        if v.shape[0] < 3:
            return compute_polygon_fit_metrics(v, np.empty((0, 3), np.float32))
        lo, hi = v[:, :2].min(0) - max(search_radius_m, 0.85), v[:, :2].max(0) + max(search_radius_m, 0.85)
        return compute_polygon_fit_metrics(v, fcls((positions[:, 0] >= lo[0]) & (positions[:, 0] <= hi[0]) & (positions[:, 1] >= lo[1]) & (positions[:, 1] <= hi[1]), 10), feature_type=ftype or "building_footprint")
    if annotation_type == "obb":
        c, s = np.asarray(gd.get("center") or [0, 0, 0], np.float32), np.asarray(gd.get("size") or [1, 1, 1], np.float32)
        half = (s * 0.5) + 0.35
        mr = float(math.hypot(half[0], half[1]))
        return compute_obb_fit_metrics(c, s, float(gd.get("yaw", 0.0)), fcls((np.abs(positions[:, 0] - c[0]) <= mr) & (np.abs(positions[:, 1] - c[1]) <= mr) & (np.abs(positions[:, 2] - c[2]) <= half[2]), 5), class_id=class_id)
    return compute_polyline_fit_metrics(np.empty((0, 3)), np.empty((0, 3)))

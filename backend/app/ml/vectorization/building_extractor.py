"""Building extractor: Manhattan orthogonalization, partial L-facade extraction, and footprint/roofline split."""

from typing import Dict, List, Optional, Tuple
import numpy as np
from scipy.ndimage import binary_closing, binary_fill_holes
from scipy.spatial import ConvexHull, cKDTree
from sklearn.cluster import DBSCAN

from app.ml.vectorization.fit_metrics import _point_to_segments_errors, cap_points, compute_polygon_fit_metrics, compute_polyline_fit_metrics, polyline_length_m

_rot_matrix = lambda a: np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]], dtype=np.float64)


def _min_area_rect_angle(pts_xy: np.ndarray) -> float:
    try:
        hull_pts = pts_xy[ConvexHull(pts_xy).vertices]
    except Exception:
        hull_pts = pts_xy
    best_area, best_angle, m = float("inf"), 0.0, len(hull_pts)
    for i in range(m if m >= 3 else 0):
        d = hull_pts[(i + 1) % m] - hull_pts[i]
        if float(np.hypot(d[0], d[1])) >= 1e-6:
            ang = float(np.arctan2(d[1], d[0]))
            local = hull_pts @ _rot_matrix(ang)
            if (area := float(np.prod(local.max(0) - local.min(0)))) < best_area:
                best_area, best_angle = area, ang
    return float(best_angle % (np.pi * 0.5))


def _dominant_manhattan_angle(pts_xy: np.ndarray) -> float:
    if len(pts_xy) < 25:
        return _min_area_rect_angle(pts_xy)
    gx, gy = np.floor((pts_xy[:, 0] - float(pts_xy[:, 0].min())) / 0.50).astype(np.int64), np.floor((pts_xy[:, 1] - float(pts_xy[:, 1].min())) / 0.50).astype(np.int64)
    _, inv, cnts = np.unique((gx << 32) | (gy & 0xFFFFFFFF), return_inverse=True, return_counts=True)
    vox_xy = np.column_stack([np.bincount(inv, weights=pts_xy[:, 0].astype(np.float64)) / cnts, np.bincount(inv, weights=pts_xy[:, 1].astype(np.float64)) / cnts])
    if len(vox_xy) < 10:
        return _min_area_rect_angle(pts_xy)

    k = min(8, len(vox_xy))
    _, nbrs = cKDTree(vox_xy).query(vox_xy, k=k)
    c = vox_xy[nbrs[:, None] if nbrs.ndim == 1 else nbrs]
    c = c - c.mean(axis=1, keepdims=True)
    evals, evecs = np.linalg.eigh(np.einsum("mni,mnj->mij", c, c) / max(1, k))
    l1, l0 = evals[:, 1], evals[:, 0]
    lin = np.where(l1 > 1e-6, (l1 - l0) / np.maximum(l1, 1e-6), 0.0)
    if int(np.sum(keep := (l1 > 1e-6) & (lin > 0.55))) < 6:
        return _min_area_rect_angle(pts_xy)

    half_pi = float(np.pi * 0.5)
    ang, wt = np.mod(np.arctan2(evecs[keep, 1, 1], evecs[keep, 0, 1]), half_pi), lin[keep]
    hist = np.bincount(np.mod(np.floor((ang / half_pi) * 90.0).astype(np.int64), 90), weights=wt, minlength=90).astype(np.float64)
    peak = ((int(np.argmax(np.roll(hist, -1) + hist * 2.0 + np.roll(hist, 1))) + 0.5) / 90.0) * half_pi
    in_peak = np.abs(np.arctan2(np.sin(4.0 * (ang - peak)), np.cos(4.0 * (ang - peak)))) / 4.0 <= np.deg2rad(4.0)
    return float((np.arctan2(float(np.sum(wt[in_peak] * np.sin(4.0 * ang[in_peak]))), float(np.sum(wt[in_peak] * np.cos(4.0 * ang[in_peak])))) / 4.0) % half_pi) if np.any(in_peak) else float(peak)


def _oriented_bbox(pts_xy: np.ndarray, angle: float) -> np.ndarray:
    rot = _rot_matrix(angle)
    local = pts_xy @ rot
    l0, l1 = local.min(0), local.max(0)
    return np.array([[l0[0], l0[1]], [l1[0], l0[1]], [l1[0], l1[1]], [l0[0], l1[1]]], dtype=np.float64) @ rot.T


def _analyze_manhattan_occupancy(pts_xy: np.ndarray, angle: float) -> Tuple[np.ndarray, np.ndarray, Dict[str, float], int, float]:
    rot = _rot_matrix(angle)
    uv = pts_xy @ rot
    (umin, vmin), (umax, vmax) = uv.min(0), uv.max(0)
    nu, nv = max(3, int(np.ceil((umax - umin) / 0.60)) + 1), max(3, int(np.ceil((vmax - vmin) / 0.60)) + 1)
    occ = np.zeros((nu, nv), dtype=bool)
    occ[np.clip(np.floor((uv[:, 0] - umin) / 0.60).astype(np.int32), 0, nu - 1), np.clip(np.floor((uv[:, 1] - vmin) / 0.60).astype(np.int32), 0, nv - 1)] = True
    supports = {"u_lo": float(np.mean(np.any(occ[: min(2, nu), :], 0))), "u_hi": float(np.mean(np.any(occ[max(0, nu - 2) :, :], 0))), "v_lo": float(np.mean(np.any(occ[:, : min(2, nv)], 1))), "v_hi": float(np.mean(np.any(occ[:, max(0, nv - 2) :], 1)))}
    fill = float(binary_fill_holes(binary_closing(occ, structure=np.ones((3, 3), dtype=bool))).sum()) / float(max(1, occ.size))
    return uv, rot, supports, sum(1 for v in supports.values() if v >= 0.35), fill


def _extract_partial_facade_xy(uv: np.ndarray, rot: np.ndarray, supports: Dict[str, float]) -> Optional[np.ndarray]:
    (umin, vmin), (umax, vmax) = uv.min(0), uv.max(0)
    bu, bv = ("u_lo" if supports["u_lo"] >= supports["u_hi"] else "u_hi"), ("v_lo" if supports["v_lo"] >= supports["v_hi"] else "v_hi")
    ub, vb = (uv[uv[:, 0] <= umin + 1.0] if bu == "u_lo" else uv[uv[:, 0] >= umax - 1.0]), (uv[uv[:, 1] <= vmin + 1.0] if bv == "v_lo" else uv[uv[:, 1] >= vmax - 1.0])
    if supports[bu] >= 0.30 and supports[bv] >= 0.30:
        if ub.shape[0] < 5 or vb.shape[0] < 5:
            return None
        ul, vl = float(np.median(ub[:, 0])), float(np.median(vb[:, 1]))
        v0, v1, u0, u1 = float(np.percentile(ub[:, 1], 2)), float(np.percentile(ub[:, 1], 98)), float(np.percentile(vb[:, 0], 2)), float(np.percentile(vb[:, 0], 98))
        ev, eu = (v1 if abs(v1 - vl) >= abs(v0 - vl) else v0), (u1 if abs(u1 - ul) >= abs(u0 - ul) else u0)
        poly_uv = np.array([[ul, v0], [ul, v1]] if abs(v1 - v0) >= abs(u1 - u0) else [[u0, vl], [u1, vl]]) if (abs(ev - vl) < 2.0 or abs(eu - ul) < 2.0) else np.array([[ul, ev], [ul, vl], [eu, vl]])
        return poly_uv @ rot.T
    use_u = supports[bu] >= 0.30 or supports[bu] >= supports[bv]
    band, al, as_ = (ub, 0, 1) if use_u else (vb, 1, 0)
    if band.shape[0] < 5:
        return None
    lc, s0, s1 = float(np.median(band[:, al])), float(np.percentile(band[:, as_], 2)), float(np.percentile(band[:, as_], 98))
    return (np.array([[lc, s0], [lc, s1]] if use_u else [[s0, lc], [s1, lc]], dtype=np.float64)) @ rot.T


def extract_building_polygons(positions: np.ndarray, labels: np.ndarray) -> List[Dict]:
    """Extract orthogonal 3D building footprints/rooflines or clean partial street-facing facades."""
    bldg_pts = cap_points(positions[labels == 5], 35_000)
    if bldg_pts.shape[0] < 45:
        return []
    ground_pts = cap_points(positions[np.isin(labels, [1, 2, 4])], 50_000)
    labels_db = DBSCAN(eps=1.5, min_samples=45, n_jobs=-1).fit(bldg_pts[:, :2]).labels_
    results, b_idx = [], 1

    for cid in sorted(c for c in set(labels_db) if c != -1):
        pts = bldg_pts[labels_db == cid]
        if pts.shape[0] < 45:
            continue
        roof_z, foot_z = float(np.percentile(pts[:, 2], 95)), float(np.percentile(pts[:, 2], 3))
        if ground_pts.shape[0] > 0:
            lo, hi = pts[:, :2].min(0) - 3.0, pts[:, :2].max(0) + 3.0
            if (g_near := ground_pts[(ground_pts[:, 0] >= lo[0]) & (ground_pts[:, 0] <= hi[0]) & (ground_pts[:, 1] >= lo[1]) & (ground_pts[:, 1] <= hi[1])]).shape[0] >= 10:
                foot_z = float(np.median(g_near[:, 2]))
        if (height := roof_z - foot_z) < 2.2:
            continue

        roof_pts, wall_pts = pts[pts[:, 2] >= (roof_z - 0.65)], pts[pts[:, 2] < (roof_z - 0.65)]
        angle = _dominant_manhattan_angle((wall_pts if wall_pts.shape[0] >= 25 else pts)[:, :2])
        uv, rot, supports, active_sides, fill_ratio = _analyze_manhattan_occupancy(pts[:, :2], angle)

        if active_sides <= 2 and fill_ratio < 0.42:
            fsrc = wall_pts if wall_pts.shape[0] >= 25 else pts
            uv_f, rot_f, supp_f, _, _ = _analyze_manhattan_occupancy(fsrc[:, :2], angle)
            facade_xy = _extract_partial_facade_xy(uv_f, rot_f, supp_f)
            if facade_xy is None:
                facade_xy = _extract_partial_facade_xy(uv, rot, supports)
            if facade_xy is None or len(facade_xy) < 2:
                continue
            fverts = [[round(float(x), 3), round(float(y), 3), round(foot_z, 3)] for x, y in facade_xy]
            if (flen := round(polyline_length_m(np.array(fverts, np.float64)), 2)) < 3.5:
                continue
            fit_f = compute_polyline_fit_metrics(np.array(fverts, np.float64), fsrc, fit_model="building_facade_ortho", inlier_tol_m=0.15)
            results.append({"annotation_type": "polyline", "class_id": 5, "instance_id": b_idx, "label": f"Building Facade #{b_idx}", "geometry": {"vertices": fverts, "feature_type": "building_facade"}, "attributes": {"length_m": flen, "eave_height_m": round(height, 2), "base_z_m": round(foot_z, 2), "roof_z_m": round(roof_z, 2), "partial_facade": True, "point_count": int(fsrc.shape[0]), "fit": fit_f}, "confidence": round(float(np.clip(0.58 + 0.40 * fit_f["inlier_ratio"] - 0.35 * fit_f["rmse_xy_m"], 0.45, 0.99)), 2)})
            b_idx += 1
            continue

        roof_xy = _oriented_bbox((roof_pts if roof_pts.shape[0] >= 25 else pts)[:, :2], angle)
        rx, ry = float(np.ptp(roof_xy[:, 0])), float(np.ptp(roof_xy[:, 1]))
        if rx * ry < 15.0 or rx > 120.0 or ry > 120.0:
            continue

        overhang_m = 0.0
        if wall_pts.shape[0] >= 25 and float(np.ptp(wall_pts[:, 2])) >= 1.0:
            wall_xy = _oriented_bbox(wall_pts[:, :2], angle)
            _, dxy, _, _, _ = _point_to_segments_errors(np.column_stack([roof_xy, np.zeros(len(roof_xy))]), np.column_stack([wall_xy, np.zeros(len(wall_xy))]), closed=True)
            overhang_m = round(float(dxy.max()), 3) if dxy.size else 0.0
            wverts = [[round(float(x), 3), round(float(y), 3), round(foot_z, 3)] for x, y in wall_xy]
            wfit = compute_polygon_fit_metrics(np.array(wverts, np.float32), pts, feature_type="building_footprint")
            results.append({"annotation_type": "polygon", "class_id": 5, "instance_id": b_idx, "label": f"Building Footprint #{b_idx}", "geometry": {"vertices": wverts, "feature_type": "building_footprint"}, "attributes": {"eave_height_m": round(height, 2), "base_z_m": round(foot_z, 2), "roof_z_m": round(roof_z, 2), "area_m2": wfit.get("area_m2", 0.0), "point_count": int(wall_pts.shape[0]), "fit": wfit}, "confidence": round(float(np.clip(0.55 + 0.42 * wfit["inlier_ratio"] - 0.35 * wfit["rmse_3d_m"], 0.45, 0.99)), 2)})

        rverts = [[round(float(x), 3), round(float(y), 3), round(roof_z, 3)] for x, y in roof_xy]
        rfit = compute_polygon_fit_metrics(np.array(rverts, np.float32), pts, feature_type="building_roofline")
        results.append({"annotation_type": "polygon", "class_id": 5, "instance_id": b_idx, "label": f"Roofline / Eave #{b_idx}", "geometry": {"vertices": rverts, "feature_type": "building_roofline"}, "attributes": {"eave_height_m": round(height, 2), "roof_z_m": round(roof_z, 2), "overhang_max_m": overhang_m, "area_m2": rfit.get("area_m2", 0.0), "point_count": int(roof_pts.shape[0]), "fit": rfit}, "confidence": round(float(np.clip(0.55 + 0.42 * rfit["inlier_ratio"] - 0.35 * rfit["rmse_3d_m"], 0.45, 0.99)), 2)})
        b_idx += 1
    return results

"""Building extractor: Manhattan orthogonalization, partial L-facade extraction, and footprint/roofline split."""

from typing import Dict, List, Tuple

import numpy as np
from scipy.ndimage import binary_closing, binary_fill_holes
from scipy.spatial import ConvexHull, cKDTree
from sklearn.cluster import DBSCAN

from app.ml.vectorization.fit_metrics import (
    compute_polygon_fit_metrics,
    compute_polyline_fit_metrics,
    polyline_length_m,
)


def _rot_matrix(angle: float) -> np.ndarray:
    """2x2 matrix R(angle) where pts @ R rotates world XY into local (u, v) by -angle."""
    c, s = float(np.cos(angle)), float(np.sin(angle))
    return np.array([[c, -s], [s, c]], dtype=np.float64)


def _min_area_rect_angle(pts_xy: np.ndarray) -> float:
    """Fallback dominant orientation [0, pi/2) from ConvexHull rotating calipers."""
    try:
        hull = ConvexHull(pts_xy)
        hull_pts = pts_xy[hull.vertices]
    except Exception:
        hull_pts = pts_xy

    best_area = float("inf")
    best_angle = 0.0
    m = len(hull_pts)
    if m >= 3:
        for i in range(m):
            p0 = hull_pts[i]
            p1 = hull_pts[(i + 1) % m]
            dx = float(p1[0] - p0[0])
            dy = float(p1[1] - p0[1])
            elen = float(np.hypot(dx, dy))
            if elen < 1e-6:
                continue
            ang = float(np.arctan2(dy, dx))
            local = hull_pts @ _rot_matrix(ang)
            lmin = local.min(axis=0)
            lmax = local.max(axis=0)
            area = float((lmax[0] - lmin[0]) * (lmax[1] - lmin[1]))
            if area < best_area:
                best_area = area
                best_angle = ang

    return float(best_angle % (np.pi * 0.5))


def _dominant_manhattan_angle(pts_xy: np.ndarray) -> float:
    """Estimate dominant Manhattan building axis in [0, pi/2) from voxelized 2D PCA wall tangents."""
    if len(pts_xy) < 25:
        return _min_area_rect_angle(pts_xy)

    cell = 0.50
    x0, y0 = float(pts_xy[:, 0].min()), float(pts_xy[:, 1].min())
    gx = np.floor((pts_xy[:, 0] - x0) / cell).astype(np.int64)
    gy = np.floor((pts_xy[:, 1] - y0) / cell).astype(np.int64)
    keys = (gx << 32) | (gy & 0xFFFFFFFF)
    _, inv, counts = np.unique(keys, return_inverse=True, return_counts=True)
    vx = np.bincount(inv, weights=pts_xy[:, 0].astype(np.float64)) / counts
    vy = np.bincount(inv, weights=pts_xy[:, 1].astype(np.float64)) / counts
    vox_xy = np.column_stack([vx, vy])

    if len(vox_xy) < 10:
        return _min_area_rect_angle(pts_xy)

    k = min(8, len(vox_xy))
    tree = cKDTree(vox_xy)
    _, nbrs = tree.query(vox_xy, k=k)
    if nbrs.ndim == 1:
        nbrs = nbrs[:, None]

    nb = vox_xy[nbrs]  # (M, k, 2)
    c = nb - nb.mean(axis=1, keepdims=True)
    covs = np.einsum("mni,mnj->mij", c, c) / max(1, k)
    evals, evecs = np.linalg.eigh(covs)  # ascending eigenvalues per matrix

    l1 = evals[:, 1]
    l0 = evals[:, 0]
    valid = l1 > 1e-6
    linearity = np.zeros_like(l1)
    linearity[valid] = (l1[valid] - l0[valid]) / l1[valid]
    keep = valid & (linearity > 0.55)

    if int(np.sum(keep)) < 6:
        return _min_area_rect_angle(pts_xy)

    half_pi = float(np.pi * 0.5)
    vec_x = evecs[keep, 0, 1]
    vec_y = evecs[keep, 1, 1]
    ang_arr = np.mod(np.arctan2(vec_y, vec_x), half_pi)
    wt_arr = linearity[keep]
    bins = np.mod(np.floor((ang_arr / half_pi) * 90.0).astype(np.int64), 90)
    hist = np.bincount(bins, weights=wt_arr, minlength=90).astype(np.float64)

    # Circular 3-bin smoothing
    smoothed = np.roll(hist, -1) + hist * 2.0 + np.roll(hist, 1)
    peak_bin = int(np.argmax(smoothed))
    peak_center = ((peak_bin + 0.5) / 90.0) * half_pi

    # Refine peak angle using circular weighted average of 4*theta (mod 2*pi) within ±4 degrees
    diff = np.abs(np.arctan2(np.sin(4.0 * (ang_arr - peak_center)), np.cos(4.0 * (ang_arr - peak_center)))) / 4.0
    in_peak = diff <= np.deg2rad(4.0)
    if np.any(in_peak):
        c4 = float(np.sum(wt_arr[in_peak] * np.cos(4.0 * ang_arr[in_peak])))
        s4 = float(np.sum(wt_arr[in_peak] * np.sin(4.0 * ang_arr[in_peak])))
        return float((np.arctan2(s4, c4) / 4.0) % half_pi)

    return float(peak_center)


def _oriented_bbox(pts_xy: np.ndarray, angle: float) -> np.ndarray:
    """Return crisp 4-corner 90-degree oriented bounding rectangle aligned to angle."""
    rot = _rot_matrix(angle)
    local = pts_xy @ rot
    lmin = local.min(axis=0)
    lmax = local.max(axis=0)
    corners_local = np.array(
        [
            [lmin[0], lmin[1]],
            [lmax[0], lmin[1]],
            [lmax[0], lmax[1]],
            [lmin[0], lmax[1]],
        ],
        dtype=np.float64,
    )
    return corners_local @ rot.T


def _analyze_manhattan_occupancy(
    pts_xy: np.ndarray, angle: float
) -> Tuple[np.ndarray, np.ndarray, Dict[str, float], int, float]:
    """Rotate into (u, v) space, build 0.6m occupancy grid, measure perimeter side support & fill."""
    rot = _rot_matrix(angle)
    uv = pts_xy @ rot
    u_min, v_min = uv.min(axis=0)
    u_max, v_max = uv.max(axis=0)

    cell = 0.60
    nu = max(3, int(np.ceil((u_max - u_min) / cell)) + 1)
    nv = max(3, int(np.ceil((v_max - v_min) / cell)) + 1)

    iu = np.clip(np.floor((uv[:, 0] - u_min) / cell).astype(np.int32), 0, nu - 1)
    iv = np.clip(np.floor((uv[:, 1] - v_min) / cell).astype(np.int32), 0, nv - 1)

    occ = np.zeros((nu, nv), dtype=bool)
    occ[iu, iv] = True

    band = 2  # ~1.2m edge band
    u_lo_supp = float(np.mean(np.any(occ[: min(band, nu), :], axis=0)))
    u_hi_supp = float(np.mean(np.any(occ[max(0, nu - band) :, :], axis=0)))
    v_lo_supp = float(np.mean(np.any(occ[:, : min(band, nv)], axis=1)))
    v_hi_supp = float(np.mean(np.any(occ[:, max(0, nv - band) :], axis=1)))

    supports = {
        "u_lo": u_lo_supp,
        "u_hi": u_hi_supp,
        "v_lo": v_lo_supp,
        "v_hi": v_hi_supp,
    }
    active_sides = sum(1 for val in supports.values() if val >= 0.35)

    closed = binary_fill_holes(binary_closing(occ, structure=np.ones((3, 3), dtype=bool)))
    fill_ratio = float(closed.sum()) / float(max(1, occ.size))
    return uv, rot, supports, active_sides, fill_ratio


def _extract_partial_facade_xy(
    uv: np.ndarray,
    rot: np.ndarray,
    supports: Dict[str, float],
) -> np.ndarray | None:
    """Fit 90-degree L-corner (3 pts) or straight facade (2 pts) from visible street-facing walls."""
    u_min, v_min = uv.min(axis=0)
    u_max, v_max = uv.max(axis=0)

    best_u_key = "u_lo" if supports["u_lo"] >= supports["u_hi"] else "u_hi"
    best_v_key = "v_lo" if supports["v_lo"] >= supports["v_hi"] else "v_hi"
    u_supp = supports[best_u_key]
    v_supp = supports[best_v_key]

    has_u = u_supp >= 0.30
    has_v = v_supp >= 0.30

    if has_u and has_v:
        if best_u_key == "u_lo":
            u_band = uv[uv[:, 0] <= u_min + 1.0]
        else:
            u_band = uv[uv[:, 0] >= u_max - 1.0]

        if best_v_key == "v_lo":
            v_band = uv[uv[:, 1] <= v_min + 1.0]
        else:
            v_band = uv[uv[:, 1] >= v_max - 1.0]

        if u_band.shape[0] < 5 or v_band.shape[0] < 5:
            return None

        u_line = float(np.median(u_band[:, 0]))
        v_line = float(np.median(v_band[:, 1]))

        v_span_lo = float(np.percentile(u_band[:, 1], 2))
        v_span_hi = float(np.percentile(u_band[:, 1], 98))
        u_span_lo = float(np.percentile(v_band[:, 0], 2))
        u_span_hi = float(np.percentile(v_band[:, 0], 98))

        end_v = v_span_hi if abs(v_span_hi - v_line) >= abs(v_span_lo - v_line) else v_span_lo
        end_u = u_span_hi if abs(u_span_hi - u_line) >= abs(u_span_lo - u_line) else u_span_lo

        if abs(end_v - v_line) < 2.0 or abs(end_u - u_line) < 2.0:
            # One arm too short; emit clean single wall
            if abs(v_span_hi - v_span_lo) >= abs(u_span_hi - u_span_lo):
                poly_uv = np.array([[u_line, v_span_lo], [u_line, v_span_hi]], dtype=np.float64)
            else:
                poly_uv = np.array([[u_span_lo, v_line], [u_span_hi, v_line]], dtype=np.float64)
        else:
            poly_uv = np.array(
                [
                    [u_line, end_v],
                    [u_line, v_line],
                    [end_u, v_line],
                ],
                dtype=np.float64,
            )
        return poly_uv @ rot.T

    if has_u or u_supp >= v_supp:
        band = uv[uv[:, 0] <= u_min + 1.0] if best_u_key == "u_lo" else uv[uv[:, 0] >= u_max - 1.0]
        if band.shape[0] < 5:
            return None
        u_line = float(np.median(band[:, 0]))
        v0 = float(np.percentile(band[:, 1], 2))
        v1 = float(np.percentile(band[:, 1], 98))
        return np.array([[u_line, v0], [u_line, v1]], dtype=np.float64) @ rot.T

    band = uv[uv[:, 1] <= v_min + 1.0] if best_v_key == "v_lo" else uv[uv[:, 1] >= v_max - 1.0]
    if band.shape[0] < 5:
        return None
    v_line = float(np.median(band[:, 1]))
    u0 = float(np.percentile(band[:, 0], 2))
    u1 = float(np.percentile(band[:, 0], 98))
    return np.array([[u0, v_line], [u1, v_line]], dtype=np.float64) @ rot.T


def _max_xy_edge_offset(outer_xy: np.ndarray, inner_xy: np.ndarray) -> float:
    """Max horizontal distance from outer_xy vertices to the closed polygon boundary inner_xy."""
    if len(outer_xy) == 0 or len(inner_xy) < 3:
        return 0.0
    max_d = 0.0
    m = len(inner_xy)
    for vx, vy in outer_xy:
        p = np.array([vx, vy], dtype=np.float64)
        best = float("inf")
        for i in range(m):
            a = inner_xy[i].astype(np.float64)
            b = inner_xy[(i + 1) % m].astype(np.float64)
            ab = b - a
            ab2 = float(np.dot(ab, ab))
            t = float(np.clip(np.dot(p - a, ab) / ab2, 0.0, 1.0)) if ab2 > 1e-10 else 0.0
            d = float(np.linalg.norm(p - (a + t * ab)))
            if d < best:
                best = d
        if best > max_d:
            max_d = best
    return round(max_d, 3)


def extract_building_polygons(positions: np.ndarray, labels: np.ndarray) -> List[Dict]:
    """Extract orthogonal 3D building footprints/rooflines or clean partial street-facing facades."""
    bldg_pts = positions[labels == 5]
    if bldg_pts.shape[0] < 45:
        return []

    if bldg_pts.shape[0] > 35_000:
        stride = max(1, bldg_pts.shape[0] // 35_000)
        bldg_pts = bldg_pts[::stride][:35_000]

    ground_pts = positions[np.isin(labels, [1, 2, 4])]
    if ground_pts.shape[0] > 50_000:
        ground_pts = ground_pts[:: max(1, ground_pts.shape[0] // 50_000)][:50_000]

    clustering = DBSCAN(eps=1.5, min_samples=45, n_jobs=-1).fit(bldg_pts[:, :2])
    results: List[Dict] = []
    b_idx = 1

    for cid in sorted(set(clustering.labels_)):
        if cid == -1:
            continue
        pts = bldg_pts[clustering.labels_ == cid]
        if pts.shape[0] < 45:
            continue

        roof_z = float(np.percentile(pts[:, 2], 95))
        base_z_raw = float(np.percentile(pts[:, 2], 3))

        if ground_pts.shape[0] > 0:
            xmin, ymin = float(pts[:, 0].min()) - 3.0, float(pts[:, 1].min()) - 3.0
            xmax, ymax = float(pts[:, 0].max()) + 3.0, float(pts[:, 1].max()) + 3.0
            g_near = ground_pts[
                (ground_pts[:, 0] >= xmin)
                & (ground_pts[:, 0] <= xmax)
                & (ground_pts[:, 1] >= ymin)
                & (ground_pts[:, 1] <= ymax)
            ]
            foot_z = float(np.median(g_near[:, 2])) if g_near.shape[0] >= 10 else base_z_raw
        else:
            foot_z = base_z_raw

        height = roof_z - foot_z
        if height < 2.2:
            continue

        roof_pts = pts[pts[:, 2] >= (roof_z - 0.65)]
        wall_pts = pts[pts[:, 2] < (roof_z - 0.65)]

        angle = _dominant_manhattan_angle(wall_pts[:, :2] if wall_pts.shape[0] >= 25 else pts[:, :2])
        uv, rot, supports, active_sides, fill_ratio = _analyze_manhattan_occupancy(pts[:, :2], angle)

        # Partial mobile-LiDAR facade: only 1 or 2 street-facing walls visible (no back walls/roof interior)
        if active_sides <= 2 and fill_ratio < 0.42:
            facade_src = wall_pts if wall_pts.shape[0] >= 25 else pts
            uv_fac, rot_fac, supp_fac, _, _ = _analyze_manhattan_occupancy(facade_src[:, :2], angle)
            facade_xy = _extract_partial_facade_xy(uv_fac, rot_fac, supp_fac)
            if facade_xy is None:
                facade_xy = _extract_partial_facade_xy(uv, rot, supports)
            if facade_xy is None or len(facade_xy) < 2:
                continue

            facade_verts = [
                [round(float(x), 3), round(float(y), 3), round(foot_z, 3)]
                for x, y in facade_xy
            ]
            facade_arr = np.array(facade_verts, dtype=np.float64)
            flen = round(polyline_length_m(facade_arr), 2)
            if flen < 3.5:
                continue

            fit_facade = compute_polyline_fit_metrics(
                facade_arr,
                facade_src,
                fit_model="building_facade_ortho",
                inlier_tol_m=0.15,
            )
            conf_f = round(float(np.clip(0.58 + 0.40 * fit_facade["inlier_ratio"] - 0.35 * fit_facade["rmse_xy_m"], 0.45, 0.99)), 2)
            results.append(
                {
                    "annotation_type": "polyline",
                    "class_id": 5,
                    "instance_id": b_idx,
                    "label": f"Building Facade #{b_idx}",
                    "geometry": {"vertices": facade_verts, "feature_type": "building_facade"},
                    "attributes": {
                        "length_m": flen,
                        "eave_height_m": round(height, 2),
                        "base_z_m": round(foot_z, 2),
                        "roof_z_m": round(roof_z, 2),
                        "partial_facade": True,
                        "point_count": int(facade_src.shape[0]),
                        "fit": fit_facade,
                    },
                    "confidence": conf_f,
                }
            )
            b_idx += 1
            continue

        # Complete or near-complete building: always emit crisp 90-degree oriented bounding rectangles
        roof_poly_xy = _oriented_bbox(roof_pts[:, :2] if roof_pts.shape[0] >= 25 else pts[:, :2], angle)
        rx_span = float(roof_poly_xy[:, 0].max() - roof_poly_xy[:, 0].min())
        ry_span = float(roof_poly_xy[:, 1].max() - roof_poly_xy[:, 1].min())
        if rx_span * ry_span < 15.0 or rx_span > 120.0 or ry_span > 120.0:
            continue

        overhang_m = 0.0
        has_walls = wall_pts.shape[0] >= 25 and (float(wall_pts[:, 2].max() - wall_pts[:, 2].min()) >= 1.0)
        if has_walls:
            wall_poly_xy = _oriented_bbox(wall_pts[:, :2], angle)
            overhang_m = _max_xy_edge_offset(roof_poly_xy, wall_poly_xy)
            wall_verts = [
                [round(float(x), 3), round(float(y), 3), round(foot_z, 3)]
                for x, y in wall_poly_xy
            ]
            wall_fit = compute_polygon_fit_metrics(
                np.array(wall_verts, dtype=np.float32),
                pts,
                feature_type="building_footprint",
            )
            wall_conf = round(float(np.clip(0.55 + 0.42 * wall_fit["inlier_ratio"] - 0.35 * wall_fit["rmse_3d_m"], 0.45, 0.99)), 2)
            results.append(
                {
                    "annotation_type": "polygon",
                    "class_id": 5,
                    "instance_id": b_idx,
                    "label": f"Building Footprint #{b_idx}",
                    "geometry": {"vertices": wall_verts, "feature_type": "building_footprint"},
                    "attributes": {
                        "eave_height_m": round(height, 2),
                        "base_z_m": round(foot_z, 2),
                        "roof_z_m": round(roof_z, 2),
                        "area_m2": wall_fit.get("area_m2", 0.0),
                        "point_count": int(wall_pts.shape[0]),
                        "fit": wall_fit,
                    },
                    "confidence": wall_conf,
                }
            )

        roof_verts = [
            [round(float(x), 3), round(float(y), 3), round(roof_z, 3)]
            for x, y in roof_poly_xy
        ]
        roof_fit = compute_polygon_fit_metrics(
            np.array(roof_verts, dtype=np.float32),
            pts,
            feature_type="building_roofline",
        )
        roof_conf = round(float(np.clip(0.55 + 0.42 * roof_fit["inlier_ratio"] - 0.35 * roof_fit["rmse_3d_m"], 0.45, 0.99)), 2)
        results.append(
            {
                "annotation_type": "polygon",
                "class_id": 5,
                "instance_id": b_idx,
                "label": f"Roofline / Eave #{b_idx}",
                "geometry": {"vertices": roof_verts, "feature_type": "building_roofline"},
                "attributes": {
                    "eave_height_m": round(height, 2),
                    "roof_z_m": round(roof_z, 2),
                    "overhang_max_m": overhang_m,
                    "area_m2": roof_fit.get("area_m2", 0.0),
                    "point_count": int(roof_pts.shape[0]),
                    "fit": roof_fit,
                },
                "confidence": roof_conf,
            }
        )
        b_idx += 1

    return results

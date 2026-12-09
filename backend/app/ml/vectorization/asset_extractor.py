"""Full-height street furniture, luminaire, traffic signal, sign & utility asset extractor."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy import ndimage
from scipy.ndimage import gaussian_filter, maximum_filter, uniform_filter
from scipy.spatial import cKDTree

from app.ml.vectorization.fit_metrics import (
    compute_polygon_fit_metrics,
    compute_polyline_fit_metrics,
    polyline_length_m,
)
from app.ml.vectorization.paint_extractor import (
    _compute_dtm_and_roughness,
    _normalize_intensity01,
    _normalize_rgb01,
)
from app.ml.vectorization.wire_tracer import extract_wire_polylines


def _pca_3d(pts: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    ctr = pts.mean(axis=0)
    centered = pts - ctr
    if len(pts) < 3:
        return np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0])
    cov = np.cov(centered.T)
    vals, vecs = np.linalg.eigh(cov)
    ord_e = np.argsort(-vals)
    vals = np.maximum(vals[ord_e], 1e-8)
    vecs = vecs[:, ord_e]
    return vals / vals.sum(), vecs[:, 0]


def _build_building_wall_mask(
    xyz: np.ndarray,
    hag: np.ndarray,
    is_green: np.ndarray,
    labels: Optional[np.ndarray],
) -> np.ndarray:
    """Identify points belonging to large multi-meter building walls/facades to protect pole detection."""
    n = len(xyz)
    wall_mask = np.zeros(n, dtype=bool)
    if labels is not None and len(labels) == n and np.any(labels == 5):
        # Only treat lower building facades (1.2..4.0m HAG) as wall clusters so high overhead luminaire/signal arms aren't absorbed
        cand = (labels == 5) & (hag >= 1.2) & (hag <= 4.0) & (~is_green)
    else:
        cand = (hag >= 1.2) & (hag <= 4.0) & (~is_green)
    if int(np.sum(cand)) < 60:
        return wall_mask

    c_pts = xyz[cand]
    cell = 0.35
    x0, y0 = float(c_pts[:, 0].min()) - cell, float(c_pts[:, 1].min()) - cell
    x1, y1 = float(c_pts[:, 0].max()) + cell, float(c_pts[:, 1].max()) + cell
    nx = max(4, int(np.ceil((x1 - x0) / cell)) + 1)
    ny = max(4, int(np.ceil((y1 - y0) / cell)) + 1)
    if nx * ny > 4_000_000:
        return wall_mask

    ix = np.clip(np.floor((c_pts[:, 0] - x0) / cell).astype(np.int32), 0, nx - 1)
    iy = np.clip(np.floor((c_pts[:, 1] - y0) / cell).astype(np.int32), 0, ny - 1)
    cnt = np.zeros((ny, nx), dtype=np.int32)
    np.add.at(cnt, (iy, ix), 1)
    occ = ndimage.binary_closing(cnt >= 2, structure=np.ones((3, 3), dtype=bool))
    lbl, n_c = ndimage.label(occ, structure=np.ones((3, 3), dtype=int))
    bldg_grid = np.zeros((ny, nx), dtype=bool)
    sizes = np.bincount(lbl.ravel())

    pt_lbl = lbl[iy, ix]
    for cid in range(1, n_c + 1):
        area = float(sizes[cid]) * (cell * cell)
        if area < 3.5:
            continue
        pm = pt_lbl == cid
        if int(np.sum(pm)) < 120:
            continue
        pts_c = c_pts[pm, :2]
        span = float(np.hypot(np.ptp(pts_c[:, 0]), np.ptp(pts_c[:, 1])))
        if area >= 6.5 or span >= 4.5:
            bldg_grid |= lbl == cid

    if not np.any(bldg_grid):
        return wall_mask
    # Dilate slightly (0.7m) so adjacent wall trim isn't mistaken for attached poles
    bldg_dil = ndimage.binary_dilation(bldg_grid, structure=np.ones((5, 5), dtype=bool))
    wix = np.clip(np.floor((xyz[:, 0] - x0) / cell).astype(np.int32), 0, nx - 1)
    wiy = np.clip(np.floor((xyz[:, 1] - y0) / cell).astype(np.int32), 0, ny - 1)
    return bldg_dil[wiy, wix] & (hag >= 0.4)


def _analyze_cantilever_arm(
    pts: np.ndarray,
    hag: np.ndarray,
    ctx_green: np.ndarray,
    ctx_wall: np.ndarray,
    ctr_xy: np.ndarray,
    h_top: float,
) -> Dict[str, Any]:
    """Detect single- or dual-arm horizontal luminaire / traffic signal cantilevers above shaft."""
    h_arm_min = max(2.8, h_top - 2.8)
    dxy = pts[:, :2] - ctr_xy
    r = np.hypot(dxy[:, 0], dxy[:, 1])
    arm_m = (hag >= h_arm_min) & (r >= 0.35) & (r <= 10.5) & (~ctx_green) & (~ctx_wall)
    empty = {"has_arm": False, "arm_len": 0.0, "tip_xy": ctr_xy, "z_tip": 0.0, "z_attach": 0.0, "secondary_tip_xy": None, "conc": 0.0, "az_deg": 0.0}
    if int(np.sum(arm_m)) < 6:
        return empty

    a_dxy, a_r, a_z = dxy[arm_m], r[arm_m], pts[arm_m, 2]
    ang = (np.degrees(np.arctan2(a_dxy[:, 1], a_dxy[:, 0])) + 360.0) % 360.0
    bins = np.clip((ang // 18.0).astype(np.int32), 0, 19)
    hist = np.bincount(bins, minlength=20).astype(np.float64)
    pair_sum = hist + np.roll(hist, -1)
    best_b = int(np.argmax(pair_sum))
    conc1 = float(pair_sum[best_b] / max(1.0, hist.sum()))

    # Also locate strongest non-adjacent 36-deg sector for dual-arm median streetlights / 2-arm signal poles
    best_b2, best_p2 = -1, 0.0
    for b2 in range(20):
        d_bin = min(abs(b2 - best_b), 20 - abs(b2 - best_b))
        if d_bin >= 3 and pair_sum[b2] > best_p2:
            best_b2, best_p2 = b2, float(pair_sum[b2])
    conc2 = best_p2 / max(1.0, hist.sum())

    sec_mask = (bins == best_b) | (bins == ((best_b + 1) % 20))
    is_dual = (conc1 < 0.48) and (conc1 >= 0.32) and ((conc1 + conc2) >= 0.65)
    if (conc1 < 0.48 and not is_dual) or int(np.sum(sec_mask)) < 4:
        return empty

    def _extract_sector(mask_s: np.ndarray) -> Optional[Tuple[float, np.ndarray, float, float, float]]:
        s_dxy, s_z, s_r = a_dxy[mask_s], a_z[mask_s], a_r[mask_s]
        if len(s_dxy) < 3:
            return None
        # Enforce radial continuity along the arm so a neighbor pole across the street isn't absorbed
        ord_r = np.argsort(s_r)
        sr_sorted = s_r[ord_r]
        if float(sr_sorted[0]) > 1.45:
            return None
        gaps = np.flatnonzero(np.diff(sr_sorted) > 1.35)
        if len(gaps) > 0:
            ord_r = ord_r[: int(gaps[0]) + 1]
        s_dxy, s_z, s_r = s_dxy[ord_r], s_z[ord_r], s_r[ord_r]
        alen = float(np.percentile(s_r, 95))
        if alen < 0.48 or len(s_dxy) < 3:
            return None
        mdir = np.mean(s_dxy / np.maximum(s_r[:, None], 1e-4), axis=0)
        u_arm = mdir / max(1e-6, float(np.hypot(mdir[0], mdir[1])))
        u_perp = np.array([-u_arm[1], u_arm[0]])
        if len(s_dxy) >= 4 and float(np.ptp(s_dxy @ u_perp)) > 1.40:
            return None
        tip = ctr_xy + alen * u_arm
        far = s_r >= max(0.35, 0.72 * alen)
        ztip = float(np.median(s_z[far])) if np.any(far) else float(np.percentile(s_z, 85))
        zatt = float(np.percentile(s_z[~far], 50)) if np.any(~far) else ztip
        az = round(float(np.degrees(np.arctan2(u_arm[1], u_arm[0]))) % 360.0, 1)
        return alen, tip, ztip, zatt, az

    p1 = _extract_sector(sec_mask)
    if p1 is None:
        return empty
    arm_len, tip_xy, z_tip, z_attach, az_deg = p1
    sec_tip = None
    if is_dual and best_b2 >= 0:
        sec_mask2 = (bins == best_b2) | (bins == ((best_b2 + 1) % 20))
        p2 = _extract_sector(sec_mask2)
        if p2 is not None and p2[0] >= 0.48:
            sec_tip = [round(float(p2[1][0]), 3), round(float(p2[1][1]), 3), round(p2[2], 3)]

    return {
        "has_arm": True,
        "arm_len": arm_len,
        "tip_xy": tip_xy,
        "z_tip": z_tip,
        "z_attach": z_attach,
        "secondary_tip_xy": sec_tip,
        "conc": conc1,
        "az_deg": az_deg,
    }


def _detect_vertical_poles_lights_signs(
    xyz: np.ndarray,
    rgb01: Optional[np.ndarray],
    inten01: Optional[np.ndarray],
    hag: np.ndarray,
    zg: np.ndarray,
    is_green: np.ndarray,
    is_wall: np.ndarray,
    road_int_med: float,
    inst_start: int,
) -> Tuple[List[Dict[str, Any]], List[Tuple[float, float]], int]:
    """Detect streetlights, lampposts, traffic signals, utility poles & traffic signs from full-height shafts."""
    results: List[Dict[str, Any]] = []
    pole_centers: List[Tuple[float, float]] = []
    inst = inst_start

    # Dual height-band detection so obscured bases (parked car) OR truncated poles are still recovered
    shaft_mask = (~is_wall) & (
        ((hag >= 1.1) & (hag <= 2.6) & (~is_green))
        | ((hag >= 2.6) & (hag <= 4.8) & (~is_green))
    )
    if int(np.sum(shaft_mask)) < 12:
        return results, pole_centers, inst

    s_xyz = xyz[shaft_mask]
    cell = 0.14
    x0, y0 = float(s_xyz[:, 0].min()) - 0.3, float(s_xyz[:, 1].min()) - 0.3
    x1, y1 = float(s_xyz[:, 0].max()) + 0.3, float(s_xyz[:, 1].max()) + 0.3
    nx = max(6, int(np.ceil((x1 - x0) / cell)) + 1)
    ny = max(6, int(np.ceil((y1 - y0) / cell)) + 1)
    if nx * ny > 6_000_000:
        return results, pole_centers, inst

    ix = np.clip(np.floor((s_xyz[:, 0] - x0) / cell).astype(np.int32), 0, nx - 1)
    iy = np.clip(np.floor((s_xyz[:, 1] - y0) / cell).astype(np.int32), 0, ny - 1)
    cnt = np.zeros((ny, nx), dtype=np.int32)
    np.add.at(cnt, (iy, ix), 1)
    occ = ndimage.binary_closing(cnt >= 2, structure=np.ones((3, 3), dtype=bool))
    lbl, n_c = ndimage.label(occ, structure=np.ones((3, 3), dtype=int))
    pt_lbl = lbl[iy, ix]

    tree_xy = cKDTree(xyz[:, :2])
    cand_records: List[Tuple[np.ndarray, int, np.ndarray, float]] = []

    for cid in range(1, n_c + 1):
        pm = pt_lbl == cid
        if int(np.sum(pm)) < 10:
            continue
        p_c = s_xyz[pm]
        sx = float(np.ptp(p_c[:, 0]))
        sy = float(np.ptp(p_c[:, 1]))
        diam = float(np.hypot(sx, sy))
        # Allow attached pedestrian signals/signs/hardware in 1.1..4.8m band; inner core diameter (core_r50) checked below
        if diam > 2.85 or max(sx, sy) > 2.35:
            continue
        ctr = np.median(p_c[:, :2], axis=0)
        cand_records.append((ctr, int(np.sum(pm)), p_c, diam))

    # Sort descending by shaft density for spatial deduplication within 0.85m
    cand_records.sort(key=lambda r: -r[1])
    for ctr, _, p_c, shaft_diam in cand_records:
        if any(math.hypot(ctr[0] - qx, ctr[1] - qy) < 1.10 for qx, qy in pole_centers):
            continue

        # Local column points (0.72m radius so heavy traffic signal bases & arms are captured)
        col_ids = np.asarray(tree_xy.query_ball_point(ctr, r=0.72), dtype=np.int64)
        if len(col_ids) < 12:
            continue
        col_xyz = xyz[col_ids]
        col_hag = hag[col_ids]
        # Reject heavy green foliage columns (trees handled separately)
        if float(np.mean(is_green[col_ids])) > 0.25:
            continue
        # Reject columns attached directly to building facades
        if float(np.mean(is_wall[col_ids])) > 0.35:
            continue

        above = col_hag >= 0.45
        if int(np.sum(above)) < 10:
            continue
        h_top = float(np.percentile(col_hag[above], 98.5))
        if h_top < 1.45:
            continue

        # Vertical PCA linearity and continuity check on shaft points (0.5m .. min(h_top, 4.8m))
        shaft_col = col_xyz[(col_hag >= 0.5) & (col_hag <= min(h_top, 4.8))]
        if len(shaft_col) < 8:
            continue
        eig_frac, axis_v = _pca_3d(shaft_col)
        vert_lin = float(eig_frac[0])
        axis_cos_z = abs(float(axis_v[2]))
        if vert_lin < 0.68 or axis_cos_z < 0.85:
            continue
        z_slices = np.unique(np.floor(col_hag[(col_hag >= 0.4) & (col_hag <= h_top)] / 0.25).astype(np.int32))
        if len(z_slices) < 4:
            continue

        # Ground base Z from low points within 0.72m
        g_col = col_xyz[np.abs(col_hag) <= 0.20]
        z_base = float(np.median(g_col[:, 2])) if len(g_col) >= 3 else float(np.median(zg[col_ids]))
        # Refine shaft center from tightly clustered 1.0..4.5m core & enforce cylindrical core <= 0.78m
        tight = col_xyz[(col_hag >= 1.0) & (col_hag <= min(4.5, h_top))]
        if len(tight) >= 5:
            cx, cy = float(np.median(tight[:, 0])), float(np.median(tight[:, 1]))
            core_r50 = float(np.median(np.hypot(tight[:, 0] - cx, tight[:, 1] - cy)))
            if core_r50 > 0.38:
                continue
            refined_diam = float(np.clip(2.0 * core_r50, 0.08, 0.72))
        else:
            cx, cy = float(ctr[0]), float(ctr[1])
            refined_diam = float(np.clip(shaft_diam, 0.08, 0.72))

        ctx_ids = np.asarray(tree_xy.query_ball_point([cx, cy], r=10.5), dtype=np.int64)
        arm = _analyze_cantilever_arm(xyz[ctx_ids], hag[ctx_ids], is_green[ctx_ids], is_wall[ctx_ids], np.array([cx, cy]), h_top)

        pole_centers.append((cx, cy))
        base_xyz = [round(cx, 3), round(cy, 3), round(z_base, 3)]
        z_top = z_base + h_top

        # Check top head geometry (for signs vs lampposts)
        top_band = col_xyz[(col_hag >= max(1.2, h_top - 1.1)) & (col_hag <= h_top + 0.15)]
        top_int95 = float(np.percentile(inten01[col_ids][(col_hag >= 1.3)], 95)) if (inten01 is not None and np.any(col_hag >= 1.3)) else 0.0
        panel_w = 0.0
        panel_thick = 1.0
        panel_yaw = 0.0
        if len(top_band) >= 6:
            t_ctr = top_band[:, :2].mean(axis=0)
            evals2, evecs2 = np.linalg.eigh(np.cov((top_band[:, :2] - t_ctr).T))
            panel_w = float(np.ptp((top_band[:, :2] - t_ctr) @ evecs2[:, 1]))
            panel_thick = float(np.ptp((top_band[:, :2] - t_ctr) @ evecs2[:, 0]))
            panel_yaw = float(np.arctan2(evecs2[1, 1], evecs2[0, 1]))

        if h_top >= 4.8 and arm["has_arm"] and arm["arm_len"] >= 2.6:
            ftype, prefix, cls_id, lyr = "traffic_signal", "Traffic Signal", 7, "V-ROAD-SGNL"
            verts = [base_xyz, [round(cx, 3), round(cy, 3), round(arm["z_attach"], 3)], [round(float(arm["tip_xy"][0]), 3), round(float(arm["tip_xy"][1]), 3), round(arm["z_tip"], 3)]]
            extra = {"arm_length_m": round(arm["arm_len"], 2), "arm_azimuth_deg": arm["az_deg"], "luminaire_xyz": verts[-1]}
            if arm.get("secondary_tip_xy") is not None:
                extra["secondary_tip_xyz"] = arm["secondary_tip_xy"]
        elif h_top >= 3.8 and arm["has_arm"] and arm["arm_len"] >= 0.45:
            ftype, prefix, cls_id, lyr = "streetlight", "Streetlight", 7, "V-LITE-POLE"
            verts = [base_xyz, [round(cx, 3), round(cy, 3), round(arm["z_attach"], 3)], [round(float(arm["tip_xy"][0]), 3), round(float(arm["tip_xy"][1]), 3), round(arm["z_tip"], 3)]]
            extra = {"arm_length_m": round(arm["arm_len"], 2), "arm_azimuth_deg": arm["az_deg"], "luminaire_xyz": verts[-1]}
            if arm.get("secondary_tip_xy") is not None:
                extra["secondary_tip_xyz"] = arm["secondary_tip_xy"]
        elif (
            1.4 <= h_top <= 4.3
            and refined_diam <= 0.34
            and (
                (inten01 is not None and top_int95 >= max(0.32, 3.0 * max(0.03, road_int_med)))
                or (0.28 <= panel_w <= 1.65 and panel_thick <= 0.22 and panel_w >= 2.0 * panel_thick)
            )
        ):
            ftype, prefix, cls_id, lyr = "traffic_sign", "Traffic Sign", 9, "V-ROAD-SIGN"
            top_pt = [round(cx, 3), round(cy, 3), round(z_top, 3)]
            verts = [base_xyz, top_pt]
            extra = {
                "panel_width_m": round(max(0.35, panel_w), 2),
                "panel_yaw": round(panel_yaw, 4),
                "retroreflective": bool(inten01 is not None and top_int95 >= max(0.32, 3.0 * max(0.03, road_int_med))),
                "top_xyz": top_pt,
            }
        elif 2.4 <= h_top <= 6.2 and refined_diam <= 0.38:
            ftype, prefix, cls_id, lyr = "lamppost", "Lamppost", 7, "V-LITE-POLE"
            top_pt = [round(cx, 3), round(cy, 3), round(z_top, 3)]
            verts = [base_xyz, top_pt]
            extra = {"luminaire_xyz": top_pt, "radius_mean_m": round(0.5 * refined_diam, 3)}
        elif h_top >= 4.5:
            ftype, prefix, cls_id, lyr = "utility_pole", "Utility Pole", 7, "V-UTIL-POLE"
            top_pt = [round(cx, 3), round(cy, 3), round(z_top, 3)]
            verts = [base_xyz, top_pt]
            extra = {"radius_mean_m": round(0.5 * refined_diam, 3)}
        else:
            # Post without clear sign panel fallback
            ftype, prefix, cls_id, lyr = "traffic_sign", "Roadside Post", 9, "V-ROAD-SIGN"
            top_pt = [round(cx, 3), round(cy, 3), round(z_top, 3)]
            verts = [base_xyz, top_pt]
            extra = {"panel_width_m": round(max(0.30, panel_w), 2), "panel_yaw": round(panel_yaw, 4), "top_xyz": top_pt}

        fit = compute_polyline_fit_metrics(np.asarray(verts, dtype=np.float32), col_xyz, fit_model="vertical_pole_mast", inlier_tol_m=0.25)
        results.append({
            "annotation_type": "polyline",
            "class_id": cls_id,
            "instance_id": inst,
            "label": f"{prefix} #{inst}",
            "geometry": {"vertices": verts, "feature_type": ftype},
            "attributes": {
                "height_m": round(h_top, 2),
                "base_z_m": round(z_base, 3),
                "base_xyz": base_xyz,
                "shaft_diam_m": round(refined_diam, 3),
                "vertical_linearity": round(vert_lin, 3),
                "length_m": round(polyline_length_m(np.asarray(verts, dtype=np.float32)), 2),
                "layer": lyr,
                "provenance": "SURV.AI Automated 3D Asset Extraction",
                "point_count": int(len(col_xyz)),
                "fit": fit,
                **extra,
            },
            "confidence": round(float(np.clip(0.68 + 0.25 * vert_lin + 0.05 * axis_cos_z, 0.72, 0.98)), 2),
        })
        inst += 1

    return results, pole_centers, inst


def _detect_low_street_furniture(
    xyz: np.ndarray,
    rgb01: Optional[np.ndarray],
    hag: np.ndarray,
    zg: np.ndarray,
    is_green: np.ndarray,
    is_wall: np.ndarray,
    pole_centers: List[Tuple[float, float]],
    inst_start: int,
) -> Tuple[List[Dict[str, Any]], int]:
    """Detect fire hydrants, bollards & utility cabinets in 0.45-1.85m HAG near curbs."""
    results: List[Dict[str, Any]] = []
    inst = inst_start
    low_m = (hag >= 0.42) & (hag <= 1.85) & (~is_green) & (~is_wall)
    if int(np.sum(low_m)) < 15:
        return results, inst

    l_xyz = xyz[low_m]
    cell = 0.14
    x0, y0 = float(l_xyz[:, 0].min()) - 0.3, float(l_xyz[:, 1].min()) - 0.3
    x1, y1 = float(l_xyz[:, 0].max()) + 0.3, float(l_xyz[:, 1].max()) + 0.3
    nx = max(6, int(np.ceil((x1 - x0) / cell)) + 1)
    ny = max(6, int(np.ceil((y1 - y0) / cell)) + 1)
    if nx * ny > 6_000_000:
        return results, inst

    ix = np.clip(np.floor((l_xyz[:, 0] - x0) / cell).astype(np.int32), 0, nx - 1)
    iy = np.clip(np.floor((l_xyz[:, 1] - y0) / cell).astype(np.int32), 0, ny - 1)
    cnt = np.zeros((ny, nx), dtype=np.int32)
    np.add.at(cnt, (iy, ix), 1)
    lbl, n_c = ndimage.label(ndimage.binary_closing(cnt >= 2, structure=np.ones((3, 3), dtype=bool)), structure=np.ones((3, 3), dtype=int))
    pt_lbl = lbl[iy, ix]

    tree_xy = cKDTree(xyz[:, :2])
    l_rgb = rgb01[low_m] if rgb01 is not None else None

    for cid in range(1, n_c + 1):
        pm = pt_lbl == cid
        if int(np.sum(pm)) < 14:
            continue
        p_c = l_xyz[pm]
        ctr = np.mean(p_c[:, :2], axis=0)
        if any(math.hypot(ctr[0] - qx, ctr[1] - qy) < 0.75 for qx, qy in pole_centers):
            continue

        col_ids = np.asarray(tree_xy.query_ball_point(ctr, r=0.85), dtype=np.int64)
        if len(col_ids) < 12 or float(np.mean(is_wall[col_ids])) > 0.25:
            continue
        h_full = float(np.percentile(hag[col_ids], 98))
        # Reject parked cars (>1.5m span) & anything taller than 2.0m
        cov = np.cov((p_c[:, :2] - ctr).T)
        vals, vecs = np.linalg.eigh(cov)
        ord_e = np.argsort(-vals)
        u_maj, u_min = vecs[:, ord_e[0]], vecs[:, ord_e[1]]
        len_m = float(np.ptp((p_c[:, :2] - ctr) @ u_maj)) + cell
        wid_m = float(np.ptp((p_c[:, :2] - ctr) @ u_min)) + cell
        if h_full > 2.0 or len_m > 1.75 or wid_m > 1.35:
            continue

        z_base = float(np.median(zg[col_ids]))
        base_xyz = [round(float(ctr[0]), 3), round(float(ctr[1]), 3), round(z_base, 3)]

        # Check hydrant chromaticity (red or bright safety yellow)
        is_hydrant_color = False
        if l_rgb is not None:
            rgb_c = l_rgb[pm]
            red_ex = float(np.mean(rgb_c[:, 0] - np.maximum(rgb_c[:, 1], rgb_c[:, 2])))
            yel_ex = float(np.mean(0.5 * (rgb_c[:, 0] + rgb_c[:, 1]) - rgb_c[:, 2]))
            is_hydrant_color = (red_ex >= 0.09) or (yel_ex >= 0.14)

        if 0.50 <= h_full <= 1.20 and 0.16 <= len_m <= 0.62 and wid_m <= 0.55 and is_hydrant_color:
            verts = [base_xyz, [base_xyz[0], base_xyz[1], round(z_base + h_full, 3)]]
            fit = compute_polyline_fit_metrics(np.asarray(verts, dtype=np.float32), p_c, fit_model="vertical_hydrant", inlier_tol_m=0.18)
            results.append({
                "annotation_type": "polyline",
                "class_id": 7,
                "instance_id": inst,
                "label": f"Fire Hydrant #{inst}",
                "geometry": {"vertices": verts, "feature_type": "fire_hydrant"},
                "attributes": {
                    "height_m": round(h_full, 2),
                    "base_z_m": round(z_base, 3),
                    "base_xyz": base_xyz,
                    "layer": "V-UTIL-HYDR",
                    "provenance": "SURV.AI Automated 3D Asset Extraction",
                    "point_count": int(len(p_c)),
                    "fit": fit,
                },
                "confidence": 0.86,
            })
            pole_centers.append((float(ctr[0]), float(ctr[1])))
            inst += 1
        elif 0.55 <= h_full <= 1.40 and 0.08 <= len_m <= 0.34 and (len_m / max(0.05, wid_m)) <= 1.65:
            eig_frac, axis_v = _pca_3d(p_c)
            if eig_frac[0] >= 0.65 and abs(float(axis_v[2])) >= 0.86:
                verts = [base_xyz, [base_xyz[0], base_xyz[1], round(z_base + h_full, 3)]]
                fit = compute_polyline_fit_metrics(np.asarray(verts, dtype=np.float32), p_c, fit_model="vertical_bollard", inlier_tol_m=0.15)
                results.append({
                    "annotation_type": "polyline",
                    "class_id": 7,
                    "instance_id": inst,
                    "label": f"Bollard #{inst}",
                    "geometry": {"vertices": verts, "feature_type": "bollard"},
                    "attributes": {
                        "height_m": round(h_full, 2),
                        "base_z_m": round(z_base, 3),
                        "base_xyz": base_xyz,
                        "layer": "V-SITE-BLRD",
                        "provenance": "SURV.AI Automated 3D Asset Extraction",
                        "point_count": int(len(p_c)),
                        "fit": fit,
                    },
                    "confidence": 0.82,
                })
                pole_centers.append((float(ctr[0]), float(ctr[1])))
                inst += 1
        elif 0.65 <= h_full <= 1.90 and 0.42 <= len_m <= 1.65 and 0.32 <= wid_m <= 1.30 and len(p_c) >= 35:
            rect = np.vstack([
                ctr - 0.5 * len_m * u_maj - 0.5 * wid_m * u_min,
                ctr + 0.5 * len_m * u_maj - 0.5 * wid_m * u_min,
                ctr + 0.5 * len_m * u_maj + 0.5 * wid_m * u_min,
                ctr - 0.5 * len_m * u_maj + 0.5 * wid_m * u_min,
            ])
            verts = [[round(float(x), 3), round(float(y), 3), round(z_base, 3)] for x, y in rect]
            fit = compute_polygon_fit_metrics(np.asarray(verts, dtype=np.float32), p_c, feature_type="utility_cabinet")
            results.append({
                "annotation_type": "polygon",
                "class_id": 5,
                "instance_id": inst,
                "label": f"Utility Cabinet #{inst}",
                "geometry": {"vertices": verts, "feature_type": "utility_cabinet"},
                "attributes": {
                    "height_m": round(h_full, 2),
                    "base_z_m": round(z_base, 3),
                    "base_xyz": base_xyz,
                    "layer": "V-UTIL-CABT",
                    "provenance": "SURV.AI Automated 3D Asset Extraction",
                    "point_count": int(len(p_c)),
                    "fit": fit,
                },
                "confidence": 0.84,
            })
            inst += 1

    return results, inst


def _detect_manholes_inlets_trees(
    xyz: np.ndarray,
    rgb01: Optional[np.ndarray],
    inten01: Optional[np.ndarray],
    hag: np.ndarray,
    zg: np.ndarray,
    rough: np.ndarray,
    is_green: np.ndarray,
    curb_polylines: Optional[List[Dict[str, Any]]],
    inst_start: int,
    labels: Optional[np.ndarray] = None,
) -> Tuple[List[Dict[str, Any]], int]:
    """Detect circular roadway manholes, storm curb inlets, and discrete tree trunks."""
    results: List[Dict[str, Any]] = []
    inst = inst_start

    # 1) Manholes (circular intensity anomaly 0.50-0.98m on flat asphalt, excluding grass/voids)
    road_m = (np.abs(hag) <= 0.08) & (rough <= 0.035) & (~is_green)
    if labels is not None and len(labels) == len(xyz) and np.any(labels == 2):
        road_m &= (labels == 2)
    if inten01 is not None and int(np.sum(road_m)) >= 120:
        r_xyz = xyz[road_m]
        r_int = inten01[road_m]
        cmh = 0.10
        gx0, gy0 = float(r_xyz[:, 0].min()) - 0.3, float(r_xyz[:, 1].min()) - 0.3
        gx1, gy1 = float(r_xyz[:, 0].max()) + 0.3, float(r_xyz[:, 1].max()) + 0.3
        nx = max(8, int(np.ceil((gx1 - gx0) / cmh)) + 1)
        ny = max(8, int(np.ceil((gy1 - gy0) / cmh)) + 1)
        if nx * ny <= 4_000_000:
            ix = np.clip(np.floor((r_xyz[:, 0] - gx0) / cmh).astype(np.int32), 0, nx - 1)
            iy = np.clip(np.floor((r_xyz[:, 1] - gy0) / cmh).astype(np.int32), 0, ny - 1)
            cnt = np.zeros((ny, nx), dtype=np.float32)
            iacc = np.zeros((ny, nx), dtype=np.float32)
            fl = iy * nx + ix
            np.add.at(cnt.ravel(), fl, 1.0)
            np.add.at(iacc.ravel(), fl, r_int)
            occ = cnt > 0
            ig = np.where(occ, iacc / np.maximum(cnt, 1.0), float(np.median(r_int)))
            wf = occ.astype(np.float32)
            den = np.maximum(uniform_filter(wf, size=25, mode="nearest"), 1e-4)
            i_bg = uniform_filter(ig * wf, size=25, mode="nearest") / den
            dbg = ig - i_bg
            mad_m = max(0.008, float(np.median(np.abs(dbg[occ] - np.median(dbg[occ])))) * 1.4826)
            thr_m = max(0.045, 4.5 * mad_m)
            g_tree = cKDTree(r_xyz[:, :2])
            seen_mh: list[np.ndarray] = []
            for mh_cand in (occ & (dbg >= thr_m), occ & (dbg <= -thr_m)):
                lbl, n_mh = ndimage.label(ndimage.binary_closing(mh_cand, structure=np.ones((3, 3), dtype=bool)))
                sz = np.bincount(lbl.ravel())
                for cid in range(1, n_mh + 1):
                    area = float(sz[cid]) * (cmh * cmh)
                    if not (0.18 <= area <= 0.96):
                        continue
                    rs, cs = np.where(lbl == cid)
                    pts_c = np.column_stack([gx0 + (cs + 0.5) * cmh, gy0 + (rs + 0.5) * cmh])
                    dx = float(np.ptp(pts_c[:, 0])) + cmh
                    dy = float(np.ptp(pts_c[:, 1])) + cmh
                    aspect = max(dx, dy) / max(0.05, min(dx, dy))
                    if aspect <= 1.45 and 0.48 <= max(dx, dy) <= 1.06:
                        ctr = pts_c.mean(axis=0)
                        if any(float(np.linalg.norm(ctr - prev)) < 0.8 for prev in seen_mh):
                            continue
                        rad = round(0.25 * (dx + dy), 3)
                        # Require full road coverage around ring (avoid void/grass edges)
                        nbs = g_tree.query_ball_point(ctr, r=rad + 0.35)
                        if len(nbs) < 16:
                            continue
                        rel_nbs = r_xyz[nbs, :2] - ctr
                        q_cov = (
                            np.any((rel_nbs[:, 0] > 0.15) & (rel_nbs[:, 1] > 0.15))
                            and np.any((rel_nbs[:, 0] < -0.15) & (rel_nbs[:, 1] > 0.15))
                            and np.any((rel_nbs[:, 0] > 0.15) & (rel_nbs[:, 1] < -0.15))
                            and np.any((rel_nbs[:, 0] < -0.15) & (rel_nbs[:, 1] < -0.15))
                        )
                        if not q_cov:
                            continue
                        _, nn = g_tree.query(ctr, k=1)
                        z0 = float(r_xyz[nn, 2])
                        theta = np.linspace(0.0, 2.0 * math.pi, 12, endpoint=False)
                        ring = [[round(float(ctr[0] + rad * math.cos(t)), 3), round(float(ctr[1] + rad * math.sin(t)), 3), round(z0, 3)] for t in theta]
                        nbs = g_tree.query_ball_point(ctr, r=rad + 0.25)
                        sup = r_xyz[nbs[:1200]] if len(nbs) >= 4 else r_xyz[:300]
                        fit = compute_polygon_fit_metrics(np.asarray(ring, dtype=np.float32), sup, feature_type="manhole")
                        results.append({
                            "annotation_type": "polygon",
                            "class_id": 2,
                            "instance_id": inst,
                            "label": f"Manhole #{inst}",
                            "geometry": {"vertices": ring, "feature_type": "manhole"},
                            "attributes": {
                                "radius_m": rad,
                                "base_xyz": [round(float(ctr[0]), 3), round(float(ctr[1]), 3), round(z0, 3)],
                                "layer": "V-UTIL-MHOL",
                                "provenance": "SURV.AI Automated 3D Asset Extraction",
                                "point_count": int(len(sup)),
                                "fit": fit,
                            },
                            "confidence": 0.83,
                        })
                        seen_mh.append(ctr)
                        inst += 1

    # 2) Storm Inlets along Curb Flowlines (localized vertical depression >= 3.5cm)
    fl_pts = []
    for seg in curb_polylines or []:
        geom = seg.get("geometry") or {}
        ft = str(geom.get("feature_type") or "")
        if ft in ("curb_flowline", "FL"):
            verts = geom.get("vertices") or seg.get("points_3d") or []
            if len(verts) >= 2:
                fl_pts.extend(verts)
    if fl_pts and int(np.sum(road_m)) >= 60:
        r_xyz = xyz[road_m]
        r_tree = cKDTree(r_xyz[:, :2])
        seen_xy: List[np.ndarray] = []
        for fp in fl_pts:
            p2 = np.asarray(fp[:2], dtype=np.float64)
            nb = r_tree.query_ball_point(p2, r=0.45)
            wd = r_tree.query_ball_point(p2, r=2.0)
            if len(nb) >= 4 and len(wd) >= 12:
                z_loc = float(np.percentile(r_xyz[nb, 2], 15))
                z_ref = float(np.median(r_xyz[wd, 2]))
                if z_ref - z_loc >= 0.036 and not any(np.hypot(*(p2 - q)) < 2.2 for q in seen_xy):
                    seen_xy.append(p2.copy())
                    grate = [
                        [round(float(p2[0] - 0.35), 3), round(float(p2[1] - 0.25), 3), round(z_loc, 3)],
                        [round(float(p2[0] + 0.35), 3), round(float(p2[1] - 0.25), 3), round(z_loc, 3)],
                        [round(float(p2[0] + 0.35), 3), round(float(p2[1] + 0.25), 3), round(z_loc, 3)],
                        [round(float(p2[0] - 0.35), 3), round(float(p2[1] + 0.25), 3), round(z_loc, 3)],
                    ]
                    fit = compute_polygon_fit_metrics(np.asarray(grate, dtype=np.float32), r_xyz[nb], feature_type="storm_inlet")
                    results.append({
                        "annotation_type": "polygon",
                        "class_id": 3,
                        "instance_id": inst,
                        "label": f"Storm Inlet #{inst}",
                        "geometry": {"vertices": grate, "feature_type": "storm_inlet"},
                        "attributes": {
                            "base_xyz": [round(float(p2[0]), 3), round(float(p2[1]), 3), round(z_loc, 3)],
                            "layer": "V-STRM-INLT",
                            "provenance": "SURV.AI Automated 3D Asset Extraction",
                            "point_count": int(len(nb)),
                            "fit": fit,
                        },
                        "confidence": 0.80,
                    })
                    inst += 1

    # 3) Tree trunks & crowns from leafy green canopy peaks (hag >= 2.2m)
    veg_tall = is_green & (hag >= 1.8)
    if int(np.sum(veg_tall)) >= 30:
        v_xyz = xyz[veg_tall]
        v_h = hag[veg_tall]
        c_chm = 0.28
        gx0, gy0 = float(v_xyz[:, 0].min()) - 0.5, float(v_xyz[:, 1].min()) - 0.5
        gx1, gy1 = float(v_xyz[:, 0].max()) + 0.5, float(v_xyz[:, 1].max()) + 0.5
        nx = max(6, int(np.ceil((gx1 - gx0) / c_chm)) + 1)
        ny = max(6, int(np.ceil((gy1 - gy0) / c_chm)) + 1)
        if nx * ny <= 3_000_000:
            ix = np.clip(np.floor((v_xyz[:, 0] - gx0) / c_chm).astype(np.int32), 0, nx - 1)
            iy = np.clip(np.floor((v_xyz[:, 1] - gy0) / c_chm).astype(np.int32), 0, ny - 1)
            chm = np.zeros((ny, nx), dtype=np.float32)
            np.maximum.at(chm, (iy, ix), v_h.astype(np.float32))
            chm_sm = gaussian_filter(chm, sigma=1.1)
            pr, pc = np.where((chm >= 2.3) & (chm_sm == maximum_filter(chm_sm, size=11, mode="nearest")))
            peaks: List[Tuple[float, float, float]] = []
            for r, c in zip(pr, pc):
                px, py = gx0 + (c + 0.5) * c_chm, gy0 + (r + 0.5) * c_chm
                if not any(math.hypot(px - qx, py - qy) < 2.6 for qx, qy, _ in peaks):
                    peaks.append((px, py, float(chm[r, c])))
            if peaks:
                pk_tree = cKDTree(np.array([[p[0], p[1]] for p in peaks]))
                d_pk, nn_pk = pk_tree.query(v_xyz[:, :2], k=1)
                z_tree = cKDTree(xyz[:, :2])
                for ti, (px, py, h_pk) in enumerate(peaks):
                    tm = (nn_pk == ti) & (d_pk <= 4.5)
                    if int(np.sum(tm)) < 15:
                        continue
                    c_pts = v_xyz[tm]
                    crown_r = round(float(np.percentile(np.hypot(c_pts[:, 0] - px, c_pts[:, 1] - py), 88)), 2)
                    if crown_r < 0.75:
                        continue
                    nb = z_tree.query_ball_point([px, py], r=0.9)
                    z_base = float(np.median(zg[nb])) if nb else float(np.min(c_pts[:, 2]) - 1.5)
                    trunk_top = z_base + max(1.6, min(h_pk * 0.55, 4.0))
                    verts = [[round(px, 3), round(py, 3), round(z_base, 3)], [round(px, 3), round(py, 3), round(trunk_top, 3)]]
                    fit = compute_polyline_fit_metrics(np.asarray(verts, dtype=np.float32), c_pts, fit_model="tree_trunk", inlier_tol_m=0.8)
                    results.append({
                        "annotation_type": "polyline",
                        "class_id": 6,
                        "instance_id": inst,
                        "label": f"Tree #{inst}",
                        "geometry": {"vertices": verts, "feature_type": "tree_trunk"},
                        "attributes": {
                            "height_m": round(h_full if (h_full := h_pk) else h_pk, 1),
                            "crown_radius_m": crown_r,
                            "base_z_m": round(z_base, 3),
                            "base_xyz": verts[0],
                            "layer": "V-VEG-TREE-TRNK",
                            "provenance": "SURV.AI Automated 3D Asset Extraction",
                            "point_count": int(len(c_pts)),
                            "fit": fit,
                        },
                        "confidence": 0.85,
                    })
                    inst += 1

    return results, inst


def _detect_overhead_wires(
    xyz: np.ndarray,
    hag: np.ndarray,
    is_green: np.ndarray,
    is_wall: np.ndarray,
    labels: Optional[np.ndarray],
) -> List[Dict[str, Any]]:
    """Extract elevated overhead catenary wires even if class 8 labels were not pre-predicted."""
    if labels is not None and len(labels) == len(xyz) and int(np.sum(labels == 8)) >= 20:
        return extract_wire_polylines(xyz.astype(np.float32), labels)

    high = (hag >= 4.2) & (~is_green) & (~is_wall)
    if int(np.sum(high)) < 25:
        return []
    h_idx = np.flatnonzero(high)
    hp = xyz[h_idx]
    cell = 0.65
    x0, y0, z0 = float(hp[:, 0].min()), float(hp[:, 1].min()), float(hp[:, 2].min())
    gx = np.clip(np.floor((hp[:, 0] - x0) / cell).astype(np.int64), 0, (1 << 19) - 1)
    gy = np.clip(np.floor((hp[:, 1] - y0) / cell).astype(np.int64), 0, (1 << 19) - 1)
    gz = np.clip(np.floor((hp[:, 2] - z0) / cell).astype(np.int64), 0, (1 << 19) - 1)
    _, inv, vcnt = np.unique((gx << 40) | (gy << 20) | gz, return_inverse=True, return_counts=True)
    mv = len(vcnt)
    den = np.maximum(vcnt.astype(np.float64), 1.0)
    mx = np.bincount(inv, weights=hp[:, 0], minlength=mv) / den
    my = np.bincount(inv, weights=hp[:, 1], minlength=mv) / den
    mz = np.bincount(inv, weights=hp[:, 2], minlength=mv) / den
    dx, dy, dz = hp[:, 0] - mx[inv], hp[:, 1] - my[inv], hp[:, 2] - mz[inv]
    cov = np.zeros((mv, 3, 3), dtype=np.float64)
    for ic, jc, wc in ((0, 0, dx * dx), (1, 1, dy * dy), (2, 2, dz * dz), (0, 1, dx * dy), (0, 2, dx * dz), (1, 2, dy * dz)):
        cov[:, ic, jc] = cov[:, jc, ic] = np.bincount(inv, weights=wc, minlength=mv) / den
    evals, evecs = np.linalg.eigh(cov)
    l1, l2 = np.maximum(evals[:, 2], 1e-6), np.maximum(evals[:, 1], 0.0)
    lin = (l1 - l2) / l1
    vz = np.abs(evecs[:, 2, 2])
    wire_v = (vcnt >= 4) & (lin >= 0.72) & (vz <= 0.35) & (l2 <= 0.06)
    if not np.any(wire_v[inv]):
        return []
    pseudo_lbl = np.zeros(len(xyz), dtype=np.uint8)
    pseudo_lbl[hag <= 0.25] = 2
    pseudo_lbl[h_idx[wire_v[inv]]] = 8
    wires = extract_wire_polylines(xyz.astype(np.float32), pseudo_lbl)
    for w in wires:
        if "attributes" in w:
            w["attributes"]["layer"] = "V-UTIL-OHWR"
    return wires


def extract_corridor_assets(
    positions: np.ndarray,
    rgb: Optional[np.ndarray] = None,
    intensity: Optional[np.ndarray] = None,
    labels: Optional[np.ndarray] = None,
    curb_polylines: Optional[List[Dict[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    """Extract streetlights, lampposts, traffic signals, signs, utility poles, hydrants, bollards, manholes, inlets, trees & wires."""
    xyz = np.asarray(positions, dtype=np.float64)
    n = len(xyz)
    if n < 60:
        return []

    rgb01 = _normalize_rgb01(rgb, n)
    inten01 = _normalize_intensity01(intensity, n)
    hag, zg, rough = _compute_dtm_and_roughness(xyz, cell=0.25)

    if rgb01 is not None:
        r, g, b = rgb01[:, 0], rgb01[:, 1], rgb01[:, 2]
        g_ex = g - 0.5 * (r + b)
        is_green = (g_ex > 0.04) & (g > r + 0.024) & (g > b + 0.016)
    else:
        is_green = (labels == 6) if (labels is not None and len(labels) == n) else np.zeros(n, dtype=bool)

    is_wall = _build_building_wall_mask(xyz, hag, is_green, labels)
    road_m = np.abs(hag) <= 0.12
    road_int_med = float(np.median(inten01[road_m])) if (inten01 is not None and np.any(road_m)) else 0.1

    poles, pole_centers, next_id = _detect_vertical_poles_lights_signs(
        xyz, rgb01, inten01, hag, zg, is_green, is_wall, road_int_med, inst_start=1
    )
    low_furn, next_id = _detect_low_street_furniture(
        xyz, rgb01, hag, zg, is_green, is_wall, pole_centers, inst_start=next_id
    )
    surf_trees, next_id = _detect_manholes_inlets_trees(
        xyz, rgb01, inten01, hag, zg, rough, is_green, curb_polylines, inst_start=next_id, labels=labels
    )
    wires = _detect_overhead_wires(xyz, hag, is_green, is_wall, labels)
    return poles + low_furn + surf_trees + wires

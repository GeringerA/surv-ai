"""Roadway pavement paint markings extractor: white/yellow lane lines, crosswalks, stop bars, arrows."""

from __future__ import annotations

from collections import deque
import heapq
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy import ndimage
from scipy.ndimage import distance_transform_edt, maximum_filter, minimum_filter, uniform_filter
from scipy.spatial import cKDTree

from app.ml.vectorization.fit_metrics import (
    compute_polygon_fit_metrics,
    compute_polyline_fit_metrics,
    polyline_length_m,
)


def _normalize_rgb01(rgb: Optional[np.ndarray], n: int) -> Optional[np.ndarray]:
    if rgb is None or len(rgb) != n:
        return None
    arr = np.asarray(rgb, dtype=np.float32)
    mx = float(np.max(arr)) if arr.size else 0.0
    if mx > 260.0:
        arr = arr / 65535.0
    elif mx > 1.05:
        arr = arr / 255.0
    return np.clip(arr, 0.0, 1.0)


def _normalize_intensity01(intensity: Optional[np.ndarray], n: int) -> Optional[np.ndarray]:
    if intensity is None or len(intensity) != n:
        return None
    arr = np.asarray(intensity, dtype=np.float32)
    mx = float(np.max(arr)) if arr.size else 0.0
    if mx <= 1e-6:
        return None
    if mx > 260.0:
        return np.clip(arr / 65535.0, 0.0, 1.0)
    if mx > 1.05:
        return np.clip(arr / max(255.0, mx), 0.0, 1.0)
    return np.clip(arr, 0.0, 1.0)


def _compute_dtm_and_roughness(
    xyz: np.ndarray,
    cell: float = 0.25,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute per-point height-above-ground (HAG), local bare-earth Z, and local 0.75m Z-roughness."""
    x0, y0 = float(xyz[:, 0].min()), float(xyz[:, 1].min())
    x1, y1 = float(xyz[:, 0].max()), float(xyz[:, 1].max())
    nx = max(4, int(np.ceil((x1 - x0) / cell)) + 1)
    ny = max(4, int(np.ceil((y1 - y0) / cell)) + 1)
    if nx * ny > 2_500_000:
        cell = max(cell, float(np.sqrt(max(1.0, (x1 - x0) * (y1 - y0)) / 1_600_000.0)))
        nx = max(4, int(np.ceil((x1 - x0) / cell)) + 1)
        ny = max(4, int(np.ceil((y1 - y0) / cell)) + 1)

    ix = np.clip(np.floor((xyz[:, 0] - x0) / cell).astype(np.int64), 0, nx - 1)
    iy = np.clip(np.floor((xyz[:, 1] - y0) / cell).astype(np.int64), 0, ny - 1)
    keys = iy * nx + ix

    order = np.lexsort((xyz[:, 2], keys))
    sk, sz = keys[order], xyz[order, 2]
    uniq = np.flatnonzero(np.concatenate([[True], sk[1:] != sk[:-1]]))
    cnts = np.concatenate([uniq[1:], [len(sk)]]) - uniq
    idx_10 = uniq + np.floor(0.10 * np.maximum(cnts - 1, 0)).astype(np.int64)
    idx_90 = uniq + np.floor(0.90 * np.maximum(cnts - 1, 0)).astype(np.int64)

    z_lo = np.full((ny, nx), np.nan, dtype=np.float32)
    z_span = np.zeros((ny, nx), dtype=np.float32)
    uy, ux = uniq_y, uniq_x = sk[uniq] // nx, sk[uniq] % nx
    z_lo[uy, ux] = sz[idx_10]
    z_span[uy, ux] = np.maximum(0.0, sz[idx_90] - sz[idx_10])

    occ = np.isfinite(z_lo)
    if not np.any(occ):
        z0 = np.full(len(xyz), float(np.median(xyz[:, 2])), dtype=np.float64)
        return xyz[:, 2] - z0, z0, np.zeros(len(xyz), dtype=np.float32)

    _, nidx = distance_transform_edt(~occ, return_distances=True, return_indices=True)
    z_fill = z_lo[nidx[0], nidx[1]]
    dtm = ndimage.grey_opening(z_fill, size=(5, 5))
    rough = maximum_filter(np.where(occ, z_span, 0.0), size=3, mode="nearest")

    zg = dtm[iy, ix].astype(np.float64)
    hag = xyz[:, 2].astype(np.float64) - zg
    return hag, zg, rough[iy, ix]


def _rdp_2d(pts: np.ndarray, eps: float) -> np.ndarray:
    if len(pts) <= 2:
        return pts
    a, b = pts[0], pts[-1]
    ab = b - a
    ll = float(np.hypot(ab[0], ab[1]))
    if ll < 1e-6:
        dists = np.hypot(pts[:, 0] - a[0], pts[:, 1] - a[1])
    else:
        u = ab / ll
        rel = pts - a
        proj = np.outer(rel @ u, u)
        dists = np.hypot(rel[:, 0] - proj[:, 0], rel[:, 1] - proj[:, 1])
    idx = int(np.argmax(dists))
    if float(dists[idx]) > eps:
        left = _rdp_2d(pts[: idx + 1], eps)
        right = _rdp_2d(pts[idx:], eps)
        return np.vstack([left[:-1], right])
    return np.vstack([a, b])


def _skeletonize_binary(mask: np.ndarray) -> np.ndarray:
    """Zhang-Suen binary thinning for tracing curved lane markings."""
    img = mask.astype(np.uint8).copy()
    if img.shape[0] < 3 or img.shape[1] < 3 or int(img.sum()) == 0:
        return mask
    changed = True
    iters = 0
    while changed and iters < 64:
        changed = False
        iters += 1
        for step in (0, 1):
            p2, p3, p4 = img[:-2, 1:-1], img[:-2, 2:], img[1:-1, 2:]
            p5, p6, p7 = img[2:, 2:], img[2:, 1:-1], img[2:, :-2]
            p8, p9, c = img[1:-1, :-2], img[:-2, :-2], img[1:-1, 1:-1]
            neighbors = p2 + p3 + p4 + p5 + p6 + p7 + p8 + p9
            transitions = (
                ((p2 == 0) & (p3 == 1)).astype(np.uint8)
                + ((p3 == 0) & (p4 == 1)).astype(np.uint8)
                + ((p4 == 0) & (p5 == 1)).astype(np.uint8)
                + ((p5 == 0) & (p6 == 1)).astype(np.uint8)
                + ((p6 == 0) & (p7 == 1)).astype(np.uint8)
                + ((p7 == 0) & (p8 == 1)).astype(np.uint8)
                + ((p8 == 0) & (p9 == 1)).astype(np.uint8)
                + ((p9 == 0) & (p2 == 1)).astype(np.uint8)
            )
            cond = ((p2 * p4 * p6 == 0) & (p4 * p6 * p8 == 0)) if step == 0 else ((p2 * p4 * p8 == 0) & (p2 * p6 * p8 == 0))
            delete = (c == 1) & (neighbors >= 2) & (neighbors <= 6) & (transitions == 1) & cond
            if np.any(delete):
                img[1:-1, 1:-1][delete] = 0
                changed = True
    return img.astype(bool)


def _trace_component_centerline(
    comp_mask: np.ndarray,
    gx0: float,
    gy0: float,
    cell: float,
) -> Optional[np.ndarray]:
    """Trace an elongated paint mask into an ordered 2D curved centerline."""
    skel = _skeletonize_binary(comp_mask)
    rs, cs = np.where(skel)
    if len(rs) < 4:
        rs, cs = np.where(comp_mask)
        if len(rs) < 4:
            return None
        pts = np.column_stack([gx0 + (cs + 0.5) * cell, gy0 + (rs + 0.5) * cell])
        ctr = pts.mean(axis=0)
        _, vecs = np.linalg.eigh(np.cov((pts - ctr).T))
        u_maj = vecs[:, 1]
        proj = (pts - ctr) @ u_maj
        return np.vstack([ctr + float(proj.min()) * u_maj, ctr + float(proj.max()) * u_maj])

    coords = [(int(r), int(c)) for r, c in zip(rs, cs)]
    pt_to_idx = {p: i for i, p in enumerate(coords)}
    n = len(coords)
    adj: List[List[Tuple[int, float]]] = [[] for _ in range(n)]
    for i, (r, c) in enumerate(coords):
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if dr == 0 and dc == 0:
                    continue
                j = pt_to_idx.get((r + dr, c + dc))
                if j is not None:
                    adj[i].append((j, 1.41421356 if (dr and dc) else 1.0))

    # Build MST over 8-connected skeleton pixels to prune small spurs
    in_mst = [False] * n
    mst: List[List[Tuple[int, float]]] = [[] for _ in range(n)]
    pq: List[Tuple[float, int, int]] = [(0.0, 0, -1)]
    while pq:
        w, u, par = heapq.heappop(pq)
        if in_mst[u]:
            continue
        in_mst[u] = True
        if par != -1:
            mst[u].append((par, w))
            mst[par].append((u, w))
        for v, w2 in adj[u]:
            if not in_mst[v]:
                heapq.heappush(pq, (w2, v, u))

    def bfs_far(start: int) -> Tuple[int, List[int]]:
        dist = [-1.0] * n
        parent = [-1] * n
        dist[start] = 0.0
        q: deque[int] = deque([start])
        best = start
        while q:
            u = q.popleft()
            if dist[u] > dist[best]:
                best = u
            for v, w in mst[u]:
                if dist[v] < 0.0:
                    dist[v] = dist[u] + w
                    parent[v] = u
                    q.append(v)
        return best, parent

    a, _ = bfs_far(0)
    b, parent = bfs_far(a)
    path_idx: List[int] = []
    cur = b
    while cur != -1:
        path_idx.append(cur)
        cur = parent[cur]
    path_idx.reverse()
    if len(path_idx) < 3:
        return None
    xy = np.array([[gx0 + (coords[i][1] + 0.5) * cell, gy0 + (coords[i][0] + 0.5) * cell] for i in path_idx], dtype=np.float64)
    if len(xy) >= 5:
        xy[1:-1, 0] = np.convolve(np.pad(xy[:, 0], 1, mode="edge"), [0.25, 0.5, 0.25], mode="valid")[1:-1]
        xy[1:-1, 1] = np.convolve(np.pad(xy[:, 1], 1, mode="edge"), [0.25, 0.5, 0.25], mode="valid")[1:-1]
    return _rdp_2d(xy, 0.045)


def _endpoint_tangent(arr: np.ndarray, at_tail: bool, span_m: float = 0.50) -> np.ndarray:
    pts = arr if at_tail else arr[::-1]
    end_pt = pts[-1, :2]
    for idx in range(len(pts) - 2, -1, -1):
        vec = end_pt - pts[idx, :2]
        n = float(np.hypot(vec[0], vec[1]))
        if n >= span_m or idx == 0:
            return vec / max(1e-8, n)
    return np.array([1.0, 0.0], dtype=np.float64)


def _angle_deg(v1: np.ndarray, v2: np.ndarray) -> float:
    n1, n2 = float(np.hypot(v1[0], v1[1])), float(np.hypot(v2[0], v2[1]))
    if n1 < 1e-8 or n2 < 1e-8:
        return 180.0
    c = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
    return float(np.degrees(np.arccos(c)))


def _stitch_stripe_polylines(
    lines_xy: List[np.ndarray],
    max_gap_m: float = 4.2,
    max_angle_deg: float = 18.0,
    max_lat_m: float = 0.30,
) -> List[Tuple[np.ndarray, bool]]:
    """Stitch collinear dashed stripe segments while tracking whether gaps were bridged."""
    if not lines_xy:
        return []
    pool = [[arr.copy(), False] for arr in lines_xy if len(arr) >= 2]
    merged = True
    while merged:
        merged = False
        best: Optional[Tuple[float, int, int, bool, bool, bool]] = None
        for i in range(len(pool)):
            a = pool[i][0]
            da_t, da_h = _endpoint_tangent(a, True), _endpoint_tangent(a, False)
            for j in range(i + 1, len(pool)):
                b = pool[j][0]
                db_h, db_t = -_endpoint_tangent(b, False), -_endpoint_tangent(b, True)
                for pa, da, pb, db, ra, rb in (
                    (a[-1], da_t, b[0], db_h, False, False),
                    (a[-1], da_t, b[-1], db_t, False, True),
                    (a[0], da_h, b[0], db_h, True, False),
                    (a[0], da_h, b[-1], db_t, True, True),
                ):
                    bridge = pb - pa
                    dist = float(np.hypot(bridge[0], bridge[1]))
                    if dist > max_gap_m:
                        continue
                    if _angle_deg(da, db) > max_angle_deg:
                        continue
                    if dist > 0.08:
                        if _angle_deg(da, bridge) > max_angle_deg or _angle_deg(bridge, db) > max_angle_deg:
                            continue
                    lat = abs(float(da[0] * bridge[1] - da[1] * bridge[0]))
                    if lat > max_lat_m:
                        continue
                    if best is None or dist < best[0]:
                        best = (dist, i, j, ra, rb, dist > 0.9)
        if best is not None:
            _, i, j, ra, rb, was_dashed = best
            a = pool[i][0][::-1] if ra else pool[i][0]
            b = pool[j][0][::-1] if rb else pool[j][0]
            pool[i] = [np.vstack([a, b]), bool(pool[i][1] or pool[j][1] or was_dashed)]
            pool.pop(j)
            merged = True
    return [(item[0], item[1]) for item in pool]


def _build_reference_tangent_tree(curb_polylines: Optional[List[Dict[str, Any]]], road_xy: np.ndarray) -> Tuple[Optional[cKDTree], Optional[np.ndarray]]:
    """Build road tangent lookup field from curb polylines (if any) or road point distribution."""
    pts_list: List[np.ndarray] = []
    tang_list: List[np.ndarray] = []
    if curb_polylines:
        for seg in curb_polylines:
            geom = seg.get("geometry") if isinstance(seg.get("geometry"), dict) else {}
            verts = seg.get("points_3d") or geom.get("vertices") or []
            if len(verts) < 2:
                continue
            arr = np.asarray(verts, dtype=np.float64)[:, :2]
            diffs = np.diff(arr, axis=0)
            for k in range(len(diffs)):
                d = float(np.hypot(diffs[k, 0], diffs[k, 1]))
                if d < 1e-4:
                    continue
                u = diffs[k] / d
                m = max(2, int(np.ceil(d / 0.35)))
                ts = np.linspace(0.0, 1.0, m)[:, None]
                seg_pts = arr[k][None, :] * (1.0 - ts) + arr[k + 1][None, :] * ts
                pts_list.append(seg_pts)
                tang_list.append(np.tile(u[None, :], (m, 1)))
    if not pts_list:
        return None, None
    return cKDTree(np.vstack(pts_list)), np.vstack(tang_list)


def _snap_z(xy: np.ndarray, ground_tree: cKDTree, ground_z: np.ndarray, z_offset: float = 0.0) -> np.ndarray:
    _, nn = ground_tree.query(xy[:, :2], k=1)
    zs = ground_z[nn] + z_offset
    return np.column_stack([np.round(xy[:, 0], 4), np.round(xy[:, 1], 4), np.round(zs, 4)])


def extract_paint_markings(
    positions: np.ndarray,
    rgb: Optional[np.ndarray] = None,
    intensity: Optional[np.ndarray] = None,
    labels: Optional[np.ndarray] = None,
    curb_polylines: Optional[List[Dict[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    """Extract painted white/yellow lane stripes, crosswalks, stop bars, parking stalls & lane symbols."""
    xyz = np.asarray(positions, dtype=np.float64)
    n = len(xyz)
    if n < 80:
        return []

    rgb01 = _normalize_rgb01(rgb, n)
    inten01 = _normalize_intensity01(intensity, n)
    if rgb01 is None and inten01 is None:
        return []

    hag, zg, rough = _compute_dtm_and_roughness(xyz, cell=0.25)

    # Identify smooth road surface points
    if labels is not None and len(labels) == n and np.any(labels == 2):
        is_road = (labels == 2) & (np.abs(hag) <= 0.14) & (rough <= 0.06)
        if int(np.sum(is_road)) < 80:
            is_road = np.isin(labels, [1, 2]) & (np.abs(hag) <= 0.12) & (rough <= 0.05)
    else:
        is_road = (np.abs(hag) <= 0.10) & (rough <= 0.045)

    if int(np.sum(is_road)) < 80:
        return []

    r_xyz = xyz[is_road]
    r_z = zg[is_road]
    r_int = inten01[is_road] if inten01 is not None else np.zeros(len(r_xyz), dtype=np.float32)
    if rgb01 is not None:
        r_rgb = rgb01[is_road]
        r_lum = (0.299 * r_rgb[:, 0] + 0.587 * r_rgb[:, 1] + 0.114 * r_rgb[:, 2]).astype(np.float32)
        cmax = np.max(r_rgb, axis=1)
        cmin = np.min(r_rgb, axis=1)
        r_sat = np.where(cmax > 1e-4, (cmax - cmin) / np.maximum(cmax, 1e-4), 0.0).astype(np.float32)
        r_yex = (0.5 * (r_rgb[:, 0] + r_rgb[:, 1]) - r_rgb[:, 2]).astype(np.float32)
    else:
        r_lum = r_int.copy()
        r_sat = np.zeros(len(r_xyz), dtype=np.float32)
        r_yex = np.zeros(len(r_xyz), dtype=np.float32)

    # 0.05m paint grid bounded around road points
    cell = 0.05
    gx0, gy0 = float(r_xyz[:, 0].min()) - 0.5, float(r_xyz[:, 1].min()) - 0.5
    gx1, gy1 = float(r_xyz[:, 0].max()) + 0.5, float(r_xyz[:, 1].max()) + 0.5
    nx = max(12, int(np.ceil((gx1 - gx0) / cell)) + 1)
    ny = max(12, int(np.ceil((gy1 - gy0) / cell)) + 1)
    if nx * ny > 12_000_000:
        cell = max(cell, float(np.sqrt(max(1.0, (gx1 - gx0) * (gy1 - gy0)) / 9_000_000.0)))
        nx = max(12, int(np.ceil((gx1 - gx0) / cell)) + 1)
        ny = max(12, int(np.ceil((gy1 - gy0) / cell)) + 1)

    ix = np.clip(np.floor((r_xyz[:, 0] - gx0) / cell).astype(np.int32), 0, nx - 1)
    iy = np.clip(np.floor((r_xyz[:, 1] - gy0) / cell).astype(np.int32), 0, ny - 1)
    fl = iy * nx + ix

    cnt = np.zeros((ny, nx), dtype=np.float32)
    acc_i = np.zeros((ny, nx), dtype=np.float32)
    acc_l = np.zeros((ny, nx), dtype=np.float32)
    acc_s = np.zeros((ny, nx), dtype=np.float32)
    acc_y = np.zeros((ny, nx), dtype=np.float32)
    np.add.at(cnt.ravel(), fl, 1.0)
    np.add.at(acc_i.ravel(), fl, r_int)
    np.add.at(acc_l.ravel(), fl, r_lum)
    np.add.at(acc_s.ravel(), fl, r_sat)
    np.add.at(acc_y.ravel(), fl, r_yex)

    occ = cnt > 0
    safe = np.maximum(cnt, 1.0)
    g_i = np.where(occ, acc_i / safe, float(np.median(r_int)))
    g_l = np.where(occ, acc_l / safe, float(np.median(r_lum)))
    g_s = np.where(occ, acc_s / safe, float(np.median(r_sat)))
    g_y = np.where(occ, acc_y / safe, float(np.median(r_yex)))

    # Occupancy-weighted 2.25m local asphalt background (45x45 cells at 5cm)
    win_bg = max(15, int(round(2.25 / cell)) | 1)
    wf = occ.astype(np.float32)
    den_bg = np.maximum(uniform_filter(wf, size=win_bg, mode="nearest"), 1e-4)
    i_bg = uniform_filter(g_i * wf, size=win_bg, mode="nearest") / den_bg
    l_bg = uniform_filter(g_l * wf, size=win_bg, mode="nearest") / den_bg
    y_bg = uniform_filter(g_y * wf, size=win_bg, mode="nearest") / den_bg

    i_ex = g_i - i_bg
    l_ex = g_l - l_bg
    y_ex = g_y - y_bg

    def _mad(vals: np.ndarray, floor_v: float) -> float:
        if vals.size == 0:
            return floor_v
        med = float(np.median(vals))
        return max(floor_v, float(np.median(np.abs(vals - med))) * 1.4826)

    mad_i = _mad(i_ex[occ], 0.0035)
    mad_l = _mad(l_ex[occ], 0.012)
    mad_y = _mad(y_ex[occ], 0.008)
    z_i = i_ex / mad_i
    z_l = l_ex / mad_l
    z_y = y_ex / mad_y

    has_i = inten01 is not None and float(np.percentile(r_int, 99) - np.percentile(r_int, 50)) > 0.015
    has_rgb = rgb01 is not None

    if has_rgb:
        yellow_mask = occ & (y_ex >= max(0.032, 2.8 * mad_y)) & (g_y >= 0.04) & ((z_i >= 1.4) | (z_l >= 1.6) | (not has_i))
    else:
        yellow_mask = np.zeros_like(occ)

    if has_i and has_rgb:
        white_mask = occ & (~yellow_mask) & (
            ((z_i >= 2.8) & (l_ex >= 0.020))
            | (z_i >= 4.2)
            | ((z_l >= 3.2) & (g_s <= 0.24) & (z_i >= 1.3))
        )
    elif has_i:
        white_mask = occ & (z_i >= 3.0)
    else:
        white_mask = occ & (~yellow_mask) & (z_l >= 3.2) & (g_s <= 0.24)

    # Suppress roadside edge bleed near curbs (optional when curbs provided)
    paint_any = ndimage.binary_closing(yellow_mask | white_mask, structure=np.ones((3, 3), dtype=bool))
    paint_any = ndimage.binary_opening(paint_any, structure=np.ones((2, 2), dtype=bool))
    if not np.any(paint_any):
        return []

    ground_pts = r_xyz[:: max(1, len(r_xyz) // 180_000)]
    ground_zs = r_z[:: max(1, len(r_z) // 180_000)]
    ground_tree = cKDTree(ground_pts[:, :2])
    road_tree = cKDTree(r_xyz[:, :2])
    ref_tree, ref_tangs = _build_reference_tangent_tree(curb_polylines, r_xyz[:, :2])

    lbl, n_comp = ndimage.label(paint_any, structure=np.ones((3, 3), dtype=int))
    sizes = np.bincount(lbl.ravel())

    yellow_segs: List[np.ndarray] = []
    white_segs: List[np.ndarray] = []
    transverse: List[Dict[str, Any]] = []
    results: List[Dict[str, Any]] = []
    inst_counter = 1

    for cid in range(1, n_comp + 1):
        area = float(sizes[cid]) * (cell * cell)
        if area < 0.12 or area > 25.0:
            continue
        rs, cs = np.where(lbl == cid)
        pts_c = np.column_stack([gx0 + (cs + 0.5) * cell, gy0 + (rs + 0.5) * cell])
        ctr = np.mean(pts_c, axis=0)
        cov = np.cov((pts_c - ctr).T)
        vals, vecs = np.linalg.eigh(cov)
        ord_e = np.argsort(-vals)
        u_maj, u_min = vecs[:, ord_e[0]], vecs[:, ord_e[1]]
        p_maj = (pts_c - ctr) @ u_maj
        p_min = (pts_c - ctr) @ u_min
        len_m = float(np.ptp(p_maj)) + cell
        wid_m = float(np.ptp(p_min)) + cell
        aspect = len_m / max(0.05, wid_m)

        # Reject huge concrete sidewalk slabs / noise blobs
        if wid_m > 1.45:
            continue

        cos_road = 1.0
        if ref_tree is not None and ref_tangs is not None:
            d_ref, nn_r = ref_tree.query(ctr, k=1)
            if d_ref < 0.55 and wid_m > 0.25:
                # Curb lip / joint spillover rather than roadway paint
                continue
            cos_road = abs(float(np.dot(u_maj, ref_tangs[nn_r])))

        paint_hits = int(np.sum(yellow_mask[rs, cs] | white_mask[rs, cs]))
        y_frac = float(np.sum(yellow_mask[rs, cs])) / max(1.0, float(paint_hits))
        mean_z_int = float(np.mean(z_i[rs, cs])) if has_i else float(np.mean(z_l[rs, cs]))

        # 1) White rectangular bar candidates (crosswalks, stop bars, wide lane lines) - checked BEFORE white_segs even without curbs!
        if 0.22 <= wid_m <= 0.90 and 1.1 <= len_m <= 5.8 and aspect >= 1.6 and y_frac < 0.42:
            p0 = ctr + float(p_maj.min()) * u_maj
            p1 = ctr + float(p_maj.max()) * u_maj
            sub_mask = lbl == cid
            rmin, rmax = max(0, int(rs.min()) - 1), min(ny, int(rs.max()) + 2)
            cmin, cmax = max(0, int(cs.min()) - 1), min(nx, int(cs.max()) + 2)
            traced_bar = _trace_component_centerline(sub_mask[rmin:rmax, cmin:cmax], gx0 + cmin * cell, gy0 + rmin * cell, cell)
            transverse.append({
                "center": ctr,
                "u_maj": u_maj,
                "u_min": u_min,
                "line_xy": traced_bar if (traced_bar is not None and len(traced_bar) >= 2) else np.vstack([p0, p1]),
                "len_m": len_m,
                "wid_m": wid_m,
                "p_maj": (float(p_maj.min()), float(p_maj.max())),
                "p_min": (float(p_min.min()), float(p_min.max())),
                "cos_road": cos_road,
                "conf": mean_z_int,
            })
        # 2) Elongated longitudinal stripes -> curved centerline tracing
        elif len_m >= 0.75 and wid_m <= 0.48 and aspect >= 2.2:
            sub_mask = lbl == cid
            rmin, rmax = max(0, int(rs.min()) - 1), min(ny, int(rs.max()) + 2)
            cmin, cmax = max(0, int(cs.min()) - 1), min(nx, int(cs.max()) + 2)
            traced = _trace_component_centerline(sub_mask[rmin:rmax, cmin:cmax], gx0 + cmin * cell, gy0 + rmin * cell, cell)
            if traced is None or len(traced) < 2:
                continue
            if y_frac >= 0.42:
                yellow_segs.append(traced)
            elif cos_road >= 0.62 or len_m >= 2.6 or ref_tree is None:
                white_segs.append(traced)
            else:
                p0 = ctr + float(p_maj.min()) * u_maj
                p1 = ctr + float(p_maj.max()) * u_maj
                transverse.append({
                    "center": ctr,
                    "u_maj": u_maj,
                    "u_min": u_min,
                    "line_xy": np.vstack([p0, p1]),
                    "len_m": len_m,
                    "wid_m": wid_m,
                    "p_maj": (float(p_maj.min()), float(p_maj.max())),
                    "p_min": (float(p_min.min()), float(p_min.max())),
                    "cos_road": cos_road,
                    "conf": mean_z_int,
                })
        # 3) Compact pavement symbol / turn arrow
        elif 0.45 <= area <= 4.2 and mean_z_int >= 3.0 and wid_m <= 1.35:
            poly_xy = np.vstack([
                ctr + float(p_maj.min()) * u_maj + float(p_min.min()) * u_min,
                ctr + float(p_maj.max()) * u_maj + float(p_min.min()) * u_min,
                ctr + float(p_maj.max()) * u_maj + float(p_min.max()) * u_min,
                ctr + float(p_maj.min()) * u_maj + float(p_min.max()) * u_min,
            ])
            verts3 = _snap_z(poly_xy, ground_tree, ground_zs)
            nbs = road_tree.query_ball_point(ctr, r=max(len_m, wid_m))
            sup = r_xyz[nbs[:1500]] if len(nbs) >= 5 else ground_pts[:500]
            fit = compute_polygon_fit_metrics(verts3.astype(np.float32), sup, feature_type="turn_arrow")
            results.append({
                "annotation_type": "polygon",
                "class_id": 2,
                "instance_id": inst_counter,
                "label": f"Lane Symbol #{inst_counter}",
                "geometry": {"vertices": verts3.tolist(), "feature_type": "turn_arrow"},
                "attributes": {
                    "length_m": round(len_m, 2),
                    "width_m": round(wid_m, 2),
                    "paint_color": "white",
                    "layer": "V-ROAD-MRKG-SYMB",
                    "provenance": "LiDAR Retroreflective Paint",
                    "point_count": int(len(sup)),
                    "fit": fit,
                },
                "confidence": round(float(np.clip(0.70 + 0.05 * mean_z_int, 0.72, 0.96)), 2),
            })
            inst_counter += 1

    # Group bar candidates into crosswalk clusters, stop bars, parking stalls, or route narrow longitudinal ones back to white_segs
    long_mid_tangs: List[Tuple[np.ndarray, np.ndarray]] = []
    for seg_arr in white_segs + yellow_segs:
        if len(seg_arr) >= 2:
            d = seg_arr[-1] - seg_arr[0]
            dn = float(np.hypot(d[0], d[1]))
            if dn > 0.2:
                long_mid_tangs.append((seg_arr.mean(axis=0), d / dn))
    if ref_tree is not None and ref_tangs is not None:
        long_tree, long_t_arr = ref_tree, ref_tangs
    elif long_mid_tangs:
        long_tree = cKDTree(np.vstack([m for m, _ in long_mid_tangs]))
        long_t_arr = np.vstack([t for _, t in long_mid_tangs])
    else:
        long_tree, long_t_arr = None, None

    used_tb = [False] * len(transverse)
    for ti, tb in enumerate(transverse):
        if used_tb[ti]:
            continue
        grp = [ti]
        for tj in range(ti + 1, len(transverse)):
            if used_tb[tj]:
                continue
            tb2 = transverse[tj]
            cdist = float(np.hypot(*(tb["center"] - tb2["center"])))
            lat_sep = abs(float(np.dot(tb2["center"] - tb["center"], tb["u_min"])))
            if cdist <= 2.4 and 0.40 <= lat_sep <= 1.85 and abs(float(np.dot(tb["u_maj"], tb2["u_maj"]))) >= 0.88:
                grp.append(tj)
        for idx_g in grp:
            used_tb[idx_g] = True

        is_crosswalk = len(grp) >= 2 and float(np.mean([transverse[g]["wid_m"] for g in grp])) >= 0.22
        if is_crosswalk:
            for idx_g in grp:
                g_tb = transverse[idx_g]
                u_m, u_n = g_tb["u_maj"], g_tb["u_min"]
                a0, a1 = g_tb["p_maj"]
                b0, b1 = g_tb["p_min"]
                c0 = g_tb["center"]
                rect_xy = np.vstack([
                    c0 + a0 * u_m + b0 * u_n,
                    c0 + a1 * u_m + b0 * u_n,
                    c0 + a1 * u_m + b1 * u_n,
                    c0 + a0 * u_m + b1 * u_n,
                ])
                verts3 = _snap_z(rect_xy, ground_tree, ground_zs)
                sup_ids = road_tree.query_ball_point(c0, r=max(g_tb["len_m"], 0.8))
                sup = r_xyz[sup_ids[:1500]] if len(sup_ids) >= 5 else ground_pts[:500]
                fit = compute_polygon_fit_metrics(verts3.astype(np.float32), sup, feature_type="crosswalk")
                results.append({
                    "annotation_type": "polygon",
                    "class_id": 2,
                    "instance_id": inst_counter,
                    "label": f"Crosswalk Bar #{inst_counter}",
                    "geometry": {"vertices": verts3.tolist(), "feature_type": "crosswalk"},
                    "attributes": {
                        "length_m": round(g_tb["len_m"], 2),
                        "width_m": round(g_tb["wid_m"], 2),
                        "paint_color": "white",
                        "layer": "V-ROAD-MRKG-XWLK",
                        "provenance": "LiDAR Retroreflective Paint",
                        "point_count": int(len(sup)),
                        "fit": fit,
                    },
                    "confidence": round(float(np.clip(0.78 + 0.18 * fit["inlier_ratio"], 0.74, 0.98)), 2),
                })
                inst_counter += 1
        else:
            for idx_g in grp:
                g_tb = transverse[idx_g]
                local_cos = g_tb.get("cos_road", 1.0)
                if long_mid_tangs:
                    # Prefer alignment against nearest painted road lane/yellow centerline within 8m
                    nearby_c = [abs(float(np.dot(g_tb["u_maj"], t))) for m, t in long_mid_tangs if np.hypot(*(g_tb["center"] - m)) <= 8.5]
                    if nearby_c:
                        local_cos = max(nearby_c)
                    elif long_tree is not None and long_t_arr is not None:
                        _, nn_l = long_tree.query(g_tb["center"], k=1)
                        local_cos = abs(float(np.dot(g_tb["u_maj"], long_t_arr[nn_l])))
                # If aligned mostly along road direction, treat as longitudinal white stripe!
                if local_cos >= 0.65 and g_tb["wid_m"] <= 0.42:
                    white_segs.append(g_tb["line_xy"])
                    continue
                ftype, lbl_nm, lyr_nm = (
                    ("stop_bar", "Stop Bar", "V-ROAD-MRKG-STOP")
                    if (g_tb["wid_m"] >= 0.25 and g_tb["len_m"] >= 1.5 and local_cos <= 0.55)
                    else ("parking_line", "Parking Stall", "V-ROAD-MRKG-PRKG")
                )
                pts3 = _snap_z(g_tb["line_xy"], ground_tree, ground_zs)
                sup_ids = road_tree.query_ball_point(g_tb["center"], r=max(g_tb["len_m"], 0.8))
                sup = r_xyz[sup_ids[:1500]] if len(sup_ids) >= 5 else ground_pts[:500]
                fit = compute_polyline_fit_metrics(pts3.astype(np.float32), sup, fit_model="pavement_paint_bar", inlier_tol_m=0.06)
                results.append({
                    "annotation_type": "polyline",
                    "class_id": 2,
                    "instance_id": inst_counter,
                    "label": f"{lbl_nm} #{inst_counter}",
                    "geometry": {"vertices": pts3.tolist(), "feature_type": ftype},
                    "attributes": {
                        "length_m": round(g_tb["len_m"], 2),
                        "width_m": round(g_tb["wid_m"], 2),
                        "paint_color": "white",
                        "layer": lyr_nm,
                        "provenance": "LiDAR Retroreflective Paint",
                        "point_count": int(len(sup)),
                        "fit": fit,
                    },
                    "confidence": round(float(np.clip(0.76 + 0.20 * fit["inlier_ratio"], 0.74, 0.97)), 2),
                })
                inst_counter += 1

    # Emit stitched yellow & white longitudinal paint lines
    for ftype, label_prefix, layer_nm, pcolor, seg_list in (
        ("paint_yellow_line", "Yellow Paint Line", "V-ROAD-MRKG-YLW", "yellow", _stitch_stripe_polylines(yellow_segs)),
        ("paint_white_line", "White Lane Line", "V-ROAD-MRKG-WHT", "white", _stitch_stripe_polylines(white_segs)),
    ):
        for seg_xy, is_dashed in seg_list:
            if polyline_length_m(np.column_stack([seg_xy, np.zeros(len(seg_xy))])) < 0.85:
                continue
            pts3 = _snap_z(seg_xy, ground_tree, ground_zs)
            merged_idx = sorted({int(k) for sub in road_tree.query_ball_point(seg_xy, r=0.25) for k in sub})
            sup = r_xyz[merged_idx[:2000]] if len(merged_idx) >= 6 else ground_pts[:500]
            fit = compute_polyline_fit_metrics(pts3.astype(np.float32), sup, fit_model="pavement_paint_stripe", inlier_tol_m=0.06)
            length_m = round(polyline_length_m(pts3, closed=False), 2)
            results.append({
                "annotation_type": "polyline",
                "class_id": 2,
                "instance_id": inst_counter,
                "label": f"{label_prefix} #{inst_counter}",
                "geometry": {"vertices": pts3.tolist(), "feature_type": ftype},
                "attributes": {
                    "length_m": length_m,
                    "paint_color": pcolor,
                    "dashed": is_dashed,
                    "layer": layer_nm,
                    "provenance": "LiDAR Retroreflective Paint",
                    "point_count": int(len(sup)),
                    "fit": fit,
                },
                "confidence": round(float(np.clip(0.74 + 0.22 * fit["inlier_ratio"], 0.72, 0.98)), 2),
            })
            inst_counter += 1

    return results

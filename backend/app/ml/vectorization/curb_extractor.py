"""Survey-grade 3-breakline curb & gutter extractor: Edge of Pavement, Flowline, and Back of Curb."""

from collections import deque
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.ndimage import distance_transform_edt, maximum_filter, median_filter, minimum_filter
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import minimum_spanning_tree
from scipy.spatial import cKDTree
from sklearn.cluster import DBSCAN

from app.ml.vectorization.fit_metrics import compute_polyline_fit_metrics, polyline_length_m


def _rdp(points: np.ndarray, epsilon: float) -> np.ndarray:
    """3D Ramer-Douglas-Peucker polyline simplification."""
    if len(points) <= 2:
        return points
    start, end = points[0], points[-1]
    line_vec = end - start
    line_len = float(np.linalg.norm(line_vec))
    if line_len < 1e-6:
        dists = np.linalg.norm(points - start, axis=1)
    else:
        unit = line_vec / line_len
        proj = np.outer(np.dot(points - start, unit), unit)
        dists = np.linalg.norm((points - start) - proj, axis=1)
    idx = int(np.argmax(dists))
    if dists[idx] > epsilon:
        left = _rdp(points[: idx + 1], epsilon)
        right = _rdp(points[idx:], epsilon)
        return np.vstack([left[:-1], right])
    return np.vstack([start, end])


def _voxelize_xy_cells(pts: np.ndarray, cell_size: float = 0.30) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Bin XY points into voxel cells, dropping isolated 1-pt noise when dense enough."""
    x0 = float(pts[:, 0].min())
    y0 = float(pts[:, 1].min())
    gx = np.floor((pts[:, 0] - x0) / cell_size).astype(np.int64)
    gy = np.floor((pts[:, 1] - y0) / cell_size).astype(np.int64)
    keys = (gx << 32) | (gy & 0xFFFFFFFF)

    order = np.argsort(keys, kind="mergesort")
    sorted_keys = keys[order]
    sorted_pts = pts[order]

    uniq_idx = np.flatnonzero(np.concatenate([[True], sorted_keys[1:] != sorted_keys[:-1]]))
    ends = np.concatenate([uniq_idx[1:], [len(sorted_keys)]])
    counts = ends - uniq_idx

    dense_cells = int(np.sum(counts >= 2))
    min_pts_per_cell = 2 if (pts.shape[0] >= 80 and dense_cells >= 15) else 1

    keep_cell = counts >= min_pts_per_cell
    if not np.any(keep_cell):
        return np.empty((0, 2), dtype=np.float64), np.empty((0, 3), dtype=np.float32), np.empty(0, dtype=np.int32)

    inv_all = np.repeat(np.arange(len(counts), dtype=np.int32), counts)
    pt_keep = keep_cell[inv_all]
    kept_pts = sorted_pts[pt_keep]
    kept_old_ids = inv_all[pt_keep]
    remap = np.full(len(counts), -1, dtype=np.int32)
    remap[keep_cell] = np.arange(int(np.sum(keep_cell)), dtype=np.int32)
    kept_cell_ids = remap[kept_old_ids]
    kept_counts = counts[keep_cell].astype(np.float64)
    cx = np.bincount(kept_cell_ids, weights=kept_pts[:, 0].astype(np.float64)) / kept_counts
    cy = np.bincount(kept_cell_ids, weights=kept_pts[:, 1].astype(np.float64)) / kept_counts
    return np.column_stack([cx, cy]), kept_pts, kept_cell_ids


def _bfs_farthest(adj: List[List[Tuple[int, float]]], start: int, allowed: np.ndarray) -> Tuple[int, np.ndarray, np.ndarray]:
    """BFS on a tree over allowed nodes returning (farthest_node, parent, dist_m)."""
    n = len(adj)
    dist = np.full(n, -1.0, dtype=np.float64)
    parent = np.full(n, -1, dtype=np.int32)
    q: deque[int] = deque([start])
    dist[start] = 0.0
    far = start
    while q:
        u = q.popleft()
        if dist[u] > dist[far]:
            far = u
        for v, w in adj[u]:
            if allowed[v] and dist[v] < 0.0:
                dist[v] = dist[u] + w
                parent[v] = u
                q.append(v)
    return far, parent, dist


def _extract_mst_paths(nodes_xy: np.ndarray, min_branch_len_m: float = 4.5, max_link_m: float = 2.2) -> List[np.ndarray]:
    """Order 2D nodes into smooth non-folding paths via kNN graph + MST diameter & branch peeling."""
    n = len(nodes_xy)
    if n < 2:
        return []

    k = min(8, n)
    tree = cKDTree(nodes_xy)
    dists, nbrs = tree.query(nodes_xy, k=k, distance_upper_bound=max_link_m)
    if k == 1:
        return []

    src = np.repeat(np.arange(n, dtype=np.int32), k - 1)
    dst = nbrs[:, 1:].ravel()
    w_arr = dists[:, 1:].ravel()
    valid_e = (dst < n) & np.isfinite(w_arr) & (w_arr > 1e-6)
    if not np.any(valid_e):
        return []

    graph = csr_matrix((w_arr[valid_e], (src[valid_e], dst[valid_e])), shape=(n, n))
    graph = graph.maximum(graph.T)
    mst = minimum_spanning_tree(graph)
    mst_sym = mst + mst.T
    coo = mst_sym.tocoo()

    adj: List[List[Tuple[int, float]]] = [[] for _ in range(n)]
    for u, v, w in zip(coo.row, coo.col, coo.data):
        adj[int(u)].append((int(v), float(w)))

    visited = np.zeros(n, dtype=bool)
    paths: List[np.ndarray] = []

    while True:
        remaining = np.flatnonzero(~visited)
        if remaining.size < 2:
            break

        allowed = ~visited
        comp_seed = -1
        for seed in remaining:
            if any(allowed[nb] for nb, _ in adj[int(seed)]):
                comp_seed = int(seed)
                break
        if comp_seed == -1:
            break

        end_a, _, _ = _bfs_farthest(adj, comp_seed, allowed)
        end_b, parent, dist_b = _bfs_farthest(adj, end_a, allowed)
        total_len = float(dist_b[end_b])

        path_idx: List[int] = []
        cur = end_b
        while cur != -1:
            path_idx.append(cur)
            cur = int(parent[cur])
        path_idx.reverse()

        for node in path_idx:
            visited[node] = True
            for nb, w in adj[node]:
                if w < 1.2 and len(adj[nb]) <= 1:
                    visited[nb] = True

        if len(path_idx) >= 2 and total_len >= (min_branch_len_m if paths else 3.8):
            paths.append(nodes_xy[np.array(path_idx, dtype=np.int32)])

    return paths


def _resample_and_smooth_xy(path_xy: np.ndarray, spacing_m: float = 1.0) -> np.ndarray:
    """Resample XY polyline at uniform arc-length intervals and apply Gaussian smoothing (pinned ends)."""
    diffs = np.diff(path_xy, axis=0)
    seg_lens = np.linalg.norm(diffs, axis=1)
    keep = np.concatenate([[True], seg_lens > 1e-5])
    pts = path_xy[keep]
    if len(pts) < 2:
        return pts

    seg_lens = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    cum_s = np.concatenate([[0.0], np.cumsum(seg_lens)])
    total_s = float(cum_s[-1])
    if total_s < spacing_m:
        return pts

    n_samples = max(3, int(round(total_s / spacing_m)) + 1)
    s_grid = np.linspace(0.0, total_s, n_samples)
    rx = np.interp(s_grid, cum_s, pts[:, 0])
    ry = np.interp(s_grid, cum_s, pts[:, 1])
    resampled = np.column_stack([rx, ry])

    if len(resampled) <= 3:
        return resampled

    offsets = np.arange(-3, 4, dtype=np.float64)
    kernel = np.exp(-0.5 * (offsets / 1.4) ** 2)
    kernel /= kernel.sum()

    sm = resampled.copy()
    for _ in range(2):
        padded = np.pad(sm, ((3, 3), (0, 0)), mode="edge")
        nxt = np.column_stack([
            np.convolve(padded[:, 0], kernel, mode="valid"),
            np.convolve(padded[:, 1], kernel, mode="valid"),
        ])
        nxt[0] = sm[0]
        nxt[-1] = sm[-1]
        sm = nxt
    return sm


def _smooth_1d(vals: np.ndarray, radius: int = 2) -> np.ndarray:
    if len(vals) <= 2:
        return vals
    padded = np.pad(vals, (radius, radius), mode="edge")
    kernel = np.ones(2 * radius + 1, dtype=np.float64) / (2 * radius + 1)
    out = np.convolve(padded, kernel, mode="valid")
    out[0] = vals[0]
    out[-1] = vals[-1]
    return out


def _station_tangents(pts_xy: np.ndarray) -> np.ndarray:
    """Compute unit tangent vectors along an ordered XY station chain."""
    n = len(pts_xy)
    tangents = np.zeros((n, 2), dtype=np.float64)
    for i in range(n):
        if i == 0:
            v = pts_xy[min(n - 1, 1)] - pts_xy[0]
        elif i == n - 1:
            v = pts_xy[-1] - pts_xy[max(0, n - 2)]
        else:
            v = pts_xy[i + 1] - pts_xy[i - 1]
        norm = float(np.hypot(v[0], v[1]))
        tangents[i] = v / norm if norm > 1e-6 else np.array([1.0, 0.0])
    return tangents


def _fast_q(arr: np.ndarray, q: float) -> float:
    """Fast 1D quantile/median via direct sort, avoiding np.percentile Python dispatch overhead."""
    n = int(arr.size)
    if n == 1:
        return float(arr[0])
    s = np.sort(arr)
    pos = q * (n - 1)
    lo = int(pos)
    hi = min(lo + 1, n - 1)
    frac = pos - lo
    return float(s[lo] * (1.0 - frac) + s[hi] * frac)


def _analyze_station_xsec(
    dxy: np.ndarray,
    dz: np.ndarray,
    loc_int: Optional[np.ndarray],
    tangent: np.ndarray,
    normal_init: np.ndarray,
) -> Optional[Tuple[np.ndarray, float, float, float, float, float, float]]:
    """Extract (normal_out, t_ep, z_ep, t_fl, z_fl, t_bc, z_bc) from a 1.3m x 2.15m cross-section slice."""
    s_along = dxy @ tangent
    slice_mask = np.abs(s_along) <= 0.65
    if int(np.sum(slice_mask)) < 8:
        return None

    dxy_s = dxy[slice_mask]
    z_s = dz[slice_mask]
    int_s = loc_int[slice_mask] if loc_int is not None else None

    normal = normal_init.copy()
    t = dxy_s @ normal
    pos_side = z_s[(t >= 0.30) & (t <= 0.90)]
    neg_side = z_s[(t <= -0.30) & (t >= -0.90)]
    if pos_side.size >= 2 and neg_side.size >= 2:
        if _fast_q(neg_side, 0.5) > _fast_q(pos_side, 0.5):
            normal = -normal
            t = -t

    in_band = (t >= -1.25) & (t <= 0.90)
    if int(np.sum(in_band)) < 8:
        return None
    t = t[in_band]
    z = z_s[in_band]
    iv = int_s[in_band] if int_s is not None else None

    # Bin lateral offset t at 4 cm resolution (zero-loop lexsort + bincount)
    bin_w = 0.04
    t_min = -1.24
    n_bins = 54  # covers [-1.24, +0.92]
    b_idx = np.clip(np.floor((t - t_min) / bin_w).astype(np.int32), 0, n_bins - 1)
    t_centers = t_min + (np.arange(n_bins) + 0.5) * bin_w

    z_bin = np.full(n_bins, np.nan, dtype=np.float64)
    int_bin = np.full(n_bins, np.nan, dtype=np.float64)

    order_b = np.lexsort((z, b_idx))
    sb = b_idx[order_b]
    sz = z[order_b]
    uniq_b = np.flatnonzero(np.concatenate([[True], sb[1:] != sb[:-1]]))
    ends_b = np.concatenate([uniq_b[1:], [len(sb)]])
    cnt_b = ends_b - uniq_b
    pf = 0.25 * (cnt_b - 1)
    lo_b = np.floor(pf).astype(np.int64)
    lo_idx = uniq_b + lo_b
    hi_idx = np.minimum(lo_idx + 1, ends_b - 1)
    fr_b = pf - lo_b
    z_bin[sb[uniq_b]] = sz[lo_idx] * (1.0 - fr_b) + sz[hi_idx] * fr_b

    if iv is not None:
        iv_cnt = np.bincount(b_idx, minlength=n_bins).astype(np.float64)
        iv_occ = iv_cnt > 0
        iv_sum = np.bincount(b_idx, weights=iv.astype(np.float64), minlength=n_bins)
        int_bin[iv_occ] = iv_sum[iv_occ] / iv_cnt[iv_occ]

    valid_b = np.isfinite(z_bin)
    if int(np.sum(valid_b)) < 10:
        return None

    # Fill tiny gaps (< 3 bins) for clean profile step finding
    z_interp = np.interp(np.arange(n_bins), np.flatnonzero(valid_b), z_bin[valid_b])

    # Search for curb face jump within [-0.45, +0.45] around station center
    search_bins = np.flatnonzero((t_centers >= -0.45) & (t_centers <= 0.45))
    best_jump = 0.0
    b_face = -1
    for b in search_bins:
        b_lo = max(0, b - 2)
        b_hi = min(n_bins - 1, b + 2)
        jump = float(z_interp[b_hi] - z_interp[b_lo])
        if jump > best_jump:
            best_jump = jump
            b_face = int(b)

    if b_face < 0 or best_jump < 0.045:
        return None

    t_face = float(t_centers[b_face])

    # Validate global road-to-plateau rise across the curb face
    road_pts = z[t < t_face - 0.14]
    high_pts = z[t > t_face + 0.08]
    if road_pts.size < 3 or high_pts.size < 3:
        return None
    z_road_low = _fast_q(road_pts, 0.35)
    high_sorted = np.sort(high_pts)
    hn = int(high_sorted.size)
    p65 = 0.65 * (hn - 1)
    l65 = int(p65)
    z_high = float(high_sorted[l65] * (1.0 - (p65 - l65)) + high_sorted[min(l65 + 1, hn - 1)] * (p65 - l65))
    curb_rise = z_high - z_road_low
    if curb_rise < 0.065 or curb_rise > 0.32:
        return None

    # Flowline (FL): toe/minimum in [t_face - 0.28, t_face]
    fl_mask = (t_centers >= t_face - 0.28) & (t_centers <= t_face + 0.02) & valid_b
    if np.any(fl_mask):
        fl_cands = np.flatnonzero(fl_mask)
        min_fl_z = float(np.min(z_bin[fl_cands]))
        near_min = fl_cands[z_bin[fl_cands] <= min_fl_z + 0.025]
        # Prefer rightmost toe bin closest to curb face before sharp rise
        b_fl = int(near_min[-1])
        t_fl = float(t_centers[b_fl])
        z_fl = float(z_bin[b_fl])
    else:
        fl_win = np.flatnonzero((t_centers >= t_face - 0.28) & (t_centers <= t_face))
        if fl_win.size == 0:
            return None
        b_fl = int(fl_win[np.argmin(z_interp[fl_win])])
        t_fl = float(t_centers[b_fl])
        z_fl = float(z_interp[b_fl])

    # Back of Curb (BC): curb top shoulder + 0.15m curb width
    bc_mask = (t_centers >= t_face) & (t_centers <= t_face + 0.42)
    bc_bins = np.flatnonzero(bc_mask)
    p55 = 0.55 * (hn - 1)
    l55 = int(p55)
    top_plateau = float(high_sorted[l55] * (1.0 - (p55 - l55)) + high_sorted[min(l55 + 1, hn - 1)] * (p55 - l55))
    reached = bc_bins[z_interp[bc_bins] >= max(z_fl + 0.06, top_plateau - 0.02)]
    t_top_shoulder = float(t_centers[reached[0]]) if reached.size > 0 else float(t_face + 0.10)
    t_bc = min(0.85, t_top_shoulder + 0.15)
    bc_near = z[(t >= t_bc - 0.12) & (t <= t_bc + 0.12)]
    z_bc = _fast_q(bc_near, 0.5) if bc_near.size >= 1 else top_plateau

    # Edge of Pavement (EP): search gutter pan [t_fl - 0.65, t_fl - 0.22] for slope break + intensity transition
    pan_bins = np.flatnonzero((t_centers >= t_fl - 0.65) & (t_centers <= t_fl - 0.22))
    t_ep = t_fl - 0.45
    if pan_bins.size >= 4:
        best_score = -1.0
        for idx_p in pan_bins:
            left_sl = z_interp[idx_p] - z_interp[max(0, idx_p - 2)]
            right_sl = z_interp[min(n_bins - 1, idx_p + 2)] - z_interp[idx_p]
            slope_break = abs(right_sl - left_sl) * 12.0
            int_drop = 0.0
            if iv is not None and np.isfinite(int_bin[max(0, idx_p - 2)]) and np.isfinite(int_bin[min(n_bins - 1, idx_p + 2)]):
                # Brighter concrete gutter on +t side vs darker asphalt on -t side
                int_drop = max(0.0, float(int_bin[min(n_bins - 1, idx_p + 2)] - int_bin[max(0, idx_p - 2)])) * 8.0
            score = slope_break + int_drop
            if score > best_score:
                best_score = score
                if best_score > 0.25:
                    t_ep = float(t_centers[idx_p])

    ep_near = z[(t >= t_ep - 0.12) & (t <= t_ep + 0.12)]
    z_ep = _fast_q(ep_near, 0.5) if ep_near.size >= 1 else float(np.interp(t_ep, t_centers, z_interp))
    z_ep = max(z_ep, z_fl - 0.01)

    return normal, t_ep, z_ep, t_fl, z_fl, t_bc, z_bc


def _emit_breakline_trio(
    pair_num: int,
    ep_pts: np.ndarray,
    fl_pts: np.ndarray,
    bc_pts: np.ndarray,
    support_pts: np.ndarray,
    avg_h: float,
    ep_model: str,
    fl_model: str,
    bc_model: str,
) -> List[Dict]:
    """Build standardized Edge of Pavement, Flowline, and Back of Curb feature dicts."""
    ep_arr = _rdp(ep_pts, epsilon=0.10)
    fl_arr = _rdp(fl_pts, epsilon=0.10)
    bc_arr = _rdp(bc_pts, epsilon=0.10)

    tree_sup = cKDTree(support_pts[:, :2])

    def _local_support(line_arr: np.ndarray, rad: float) -> np.ndarray:
        idx_lists = tree_sup.query_ball_point(line_arr[:, :2], r=rad)
        merged = sorted({int(i) for sub in idx_lists for i in sub})
        return support_pts[merged] if len(merged) >= 8 else support_pts

    ep_sup = _local_support(ep_arr, 0.45)
    fl_sup = _local_support(fl_arr, 0.35)
    bc_sup = _local_support(bc_arr, 0.35)

    fit_ep = compute_polyline_fit_metrics(ep_arr, ep_sup, fit_model=ep_model, inlier_tol_m=0.08)
    fit_fl = compute_polyline_fit_metrics(fl_arr, fl_sup, fit_model=fl_model, inlier_tol_m=0.08)
    fit_bc = compute_polyline_fit_metrics(bc_arr, bc_sup, fit_model=bc_model, inlier_tol_m=0.08)

    if fit_fl["rmse_xy_m"] > 0.40:
        return []

    ep_len = round(polyline_length_m(ep_arr), 2)
    fl_len = round(polyline_length_m(fl_arr), 2)
    bc_len = round(polyline_length_m(bc_arr), 2)
    if fl_len < 4.0:
        return []

    def _conf(fit: Dict) -> float:
        return round(float(np.clip(0.60 + 0.38 * fit["inlier_ratio"] - 0.50 * fit["rmse_xy_m"], 0.45, 0.99)), 2)

    return [
        {
            "annotation_type": "polyline",
            "class_id": 2,
            "label": f"Edge of Pavement #{pair_num}",
            "geometry": {"vertices": ep_arr.round(3).tolist(), "feature_type": "edge_of_pavement"},
            "attributes": {
                "length_m": ep_len,
                "gutter_width_m": 0.45,
                "point_count": int(ep_sup.shape[0]),
                "fit": fit_ep,
            },
            "confidence": _conf(fit_ep),
        },
        {
            "annotation_type": "polyline",
            "class_id": 3,
            "label": f"Flowline #{pair_num}",
            "geometry": {"vertices": fl_arr.round(3).tolist(), "feature_type": "curb_flowline"},
            "attributes": {
                "length_m": fl_len,
                "avg_height_m": round(avg_h, 3),
                "point_count": int(fl_sup.shape[0]),
                "fit": fit_fl,
            },
            "confidence": _conf(fit_fl),
        },
        {
            "annotation_type": "polyline",
            "class_id": 3,
            "label": f"Back of Curb #{pair_num}",
            "geometry": {"vertices": bc_arr.round(3).tolist(), "feature_type": "back_of_curb"},
            "attributes": {
                "length_m": bc_len,
                "avg_height_m": round(avg_h, 3),
                "point_count": int(bc_sup.shape[0]),
                "fit": fit_bc,
            },
            "confidence": _conf(fit_bc),
        },
    ]


def _extract_from_ground_xsec(
    positions: np.ndarray, labels: np.ndarray, intensity: Optional[np.ndarray], step_m: float
) -> List[Dict]:
    """Primary path: 3D curb-face detection on full ground surface + perpendicular EP/FL/BC cross-sections."""
    g_mask = np.isin(labels, [1, 2, 3, 4])
    g_pos = positions[g_mask]
    g_int = intensity[g_mask] if intensity is not None else None
    if g_pos.shape[0] > 250_000:
        stride = max(1, g_pos.shape[0] // 250_000)
        g_pos = g_pos[::stride][:250_000]
        if g_int is not None:
            g_int = g_int[::stride][:250_000]

    cell = 0.25
    x0, y0 = float(g_pos[:, 0].min()), float(g_pos[:, 1].min())
    x1, y1 = float(g_pos[:, 0].max()), float(g_pos[:, 1].max())
    nx = max(4, int(np.floor((x1 - x0) / cell)) + 1)
    ny = max(4, int(np.floor((y1 - y0) / cell)) + 1)
    if nx * ny > 1_600_000:
        cell = max(cell, float(np.sqrt(((x1 - x0) * (y1 - y0)) / 1_200_000.0)))
        nx = max(4, int(np.floor((x1 - x0) / cell)) + 1)
        ny = max(4, int(np.floor((y1 - y0) / cell)) + 1)

    ix = np.clip(np.floor((g_pos[:, 0] - x0) / cell).astype(np.int64), 0, nx - 1)
    iy = np.clip(np.floor((g_pos[:, 1] - y0) / cell).astype(np.int64), 0, ny - 1)
    keys = ix * ny + iy
    order = np.lexsort((g_pos[:, 2], keys))
    sk = keys[order]
    sz = g_pos[order, 2]
    uniq = np.flatnonzero(np.concatenate([[True], sk[1:] != sk[:-1]]))
    ends = np.concatenate([uniq[1:], [len(sk)]])
    counts = ends - uniq
    mid_lo = uniq + (counts - 1) // 2
    mid_hi = uniq + counts // 2

    z_med = np.full((nx, ny), np.nan, dtype=np.float32)
    z_med.ravel()[sk[uniq]] = 0.5 * (sz[mid_lo] + sz[mid_hi])

    valid = np.isfinite(z_med)
    if int(valid.sum()) < 25:
        return []

    edt_dist, nearest = distance_transform_edt(~valid, return_distances=True, return_indices=True)
    z_fill = z_med[nearest[0], nearest[1]]
    valid_fill = valid | (edt_dist <= 2.0)

    z_max_safe = np.where(valid_fill, z_fill, -1e6)
    z_min_safe = np.where(valid_fill, z_fill, 1e6)
    step_3 = maximum_filter(z_max_safe, size=3) - minimum_filter(z_min_safe, size=3)
    step_5 = maximum_filter(z_max_safe, size=5) - minimum_filter(z_min_safe, size=5)

    z_sm = median_filter(z_fill, size=3)
    grad_x, grad_y = np.gradient(z_sm, cell)
    grad_mag = np.hypot(grad_x, grad_y)
    unit_nx = grad_x / np.maximum(grad_mag, 1e-6)
    unit_ny = grad_y / np.maximum(grad_mag, 1e-6)

    cand = valid & (step_3 >= 0.08) & (step_3 <= 0.32) & (step_5 <= 0.48) & (grad_mag > 0.05)
    ci, cj = np.nonzero(cand)
    if ci.size < 6:
        return []

    nx_c = unit_nx[ci, cj]
    ny_c = unit_ny[ci, cj]

    # Sample road side (-1.0m & -1.75m along -grad) and high curb side (+0.50m along +grad)
    r1x = np.round(ci - nx_c * (1.0 / cell)).astype(np.int32)
    r1y = np.round(cj - ny_c * (1.0 / cell)).astype(np.int32)
    r2x = np.round(ci - nx_c * (1.75 / cell)).astype(np.int32)
    r2y = np.round(cj - ny_c * (1.75 / cell)).astype(np.int32)
    hx = np.round(ci + nx_c * (0.50 / cell)).astype(np.int32)
    hy = np.round(cj + ny_c * (0.50 / cell)).astype(np.int32)

    inb = (
        (r1x >= 0) & (r1x < nx) & (r1y >= 0) & (r1y < ny)
        & (r2x >= 0) & (r2x < nx) & (r2y >= 0) & (r2y < ny)
        & (hx >= 0) & (hx < nx) & (hy >= 0) & (hy < ny)
    )
    ci, cj, r1x, r1y, r2x, r2y, hx, hy = ci[inb], cj[inb], r1x[inb], r1y[inb], r2x[inb], r2y[inb], hx[inb], hy[inb]
    if ci.size < 6:
        return []

    road_ok = (
        valid_fill[r1x, r1y]
        & valid_fill[r2x, r2y]
        & valid_fill[hx, hy]
        & (step_3[r1x, r1y] < 0.085)
        & (step_3[r2x, r2y] < 0.085)
    )
    rise = z_fill[hx, hy] - np.minimum(z_fill[r1x, r1y], z_fill[r2x, r2y])
    keep = road_ok & (rise >= 0.075) & (rise <= 0.30)

    ci, cj = ci[keep], cj[keep]
    if ci.size < 6:
        return []

    curb_cells_xy = np.column_stack([x0 + (ci + 0.5) * cell, y0 + (cj + 0.5) * cell])
    clustering = DBSCAN(eps=1.4, min_samples=6, n_jobs=-1).fit(curb_cells_xy)
    cluster_ids = sorted(c for c in set(clustering.labels_) if c != -1)

    g_tree = cKDTree(g_pos[:, :2])
    results: List[Dict] = []

    for cid in cluster_ids:
        c_xy = curb_cells_xy[clustering.labels_ == cid]
        if len(c_xy) < 6:
            continue

        ordered_paths = _extract_mst_paths(c_xy, min_branch_len_m=4.5, max_link_m=2.0)
        for raw_path in ordered_paths:
            stations = _resample_and_smooth_xy(raw_path, spacing_m=step_m)
            if len(stations) < 4:
                continue

            tangents = _station_tangents(stations)
            # Track continuous valid segments (splitting on occlusions > 4.5m)
            records: List[Optional[Tuple[np.ndarray, float, float, float, float, float, float]]] = []
            prev_normal: Optional[np.ndarray] = None
            nbr_lists = g_tree.query_ball_point(stations, r=1.55)

            for i_st, (st, tang, nbs) in enumerate(zip(stations, tangents, nbr_lists)):
                if len(nbs) < 8:
                    records.append(None)
                    continue
                nb_arr = np.asarray(nbs, dtype=np.int32)
                dxy = g_pos[nb_arr, :2] - st
                dz_loc = g_pos[nb_arr, 2]
                loc_int = g_int[nb_arr] if g_int is not None else None
                n0 = np.array([-tang[1], tang[0]], dtype=np.float64)
                if prev_normal is not None and float(np.dot(n0, prev_normal)) < 0.0:
                    n0 = -n0

                parsed = _analyze_station_xsec(dxy, dz_loc, loc_int, tang, n0)
                if parsed is not None:
                    prev_normal = parsed[0]
                records.append(parsed)

            # Group consecutive valid stations bridging tiny 1-3 station gaps (<= 3 misses)
            segments: List[List[int]] = []
            cur_seg: List[int] = []
            miss_run = 0
            for idx_r, rec in enumerate(records):
                if rec is not None:
                    cur_seg.append(idx_r)
                    miss_run = 0
                else:
                    miss_run += 1
                    if miss_run > 3 and cur_seg:
                        segments.append(cur_seg)
                        cur_seg = []
            if cur_seg:
                segments.append(cur_seg)

            for seg_indices in segments:
                if len(seg_indices) < 4:
                    continue

                normals = np.array([records[idx][0] for idx in seg_indices], dtype=np.float64)  # type: ignore[index]
                # Enforce smooth outward normal consistency along the segment
                for k_n in range(1, len(normals)):
                    if float(np.dot(normals[k_n], normals[k_n - 1])) < 0.0:
                        normals[k_n] = -normals[k_n]

                st_sub = stations[seg_indices]
                t_ep = _smooth_1d(np.array([records[idx][1] for idx in seg_indices]), radius=2)  # type: ignore[index]
                z_ep = _smooth_1d(np.array([records[idx][2] for idx in seg_indices]), radius=2)  # type: ignore[index]
                t_fl = _smooth_1d(np.array([records[idx][3] for idx in seg_indices]), radius=2)  # type: ignore[index]
                z_fl = _smooth_1d(np.array([records[idx][4] for idx in seg_indices]), radius=2)  # type: ignore[index]
                t_bc = _smooth_1d(np.array([records[idx][5] for idx in seg_indices]), radius=2)  # type: ignore[index]
                z_bc = _smooth_1d(np.array([records[idx][6] for idx in seg_indices]), radius=2)  # type: ignore[index]

                avg_h = float(np.median(z_bc - z_fl))
                if avg_h < 0.06:
                    continue

                ep_3d = np.column_stack([st_sub + t_ep[:, None] * normals, z_ep])
                fl_3d = np.column_stack([st_sub + t_fl[:, None] * normals, z_fl])
                bc_3d = np.column_stack([st_sub + t_bc[:, None] * normals, z_bc])

                # Gather local support points around this curb run
                run_nbs = g_tree.query_ball_point(fl_3d[:, :2], r=0.90)
                sup_idx = sorted({int(i) for sub in run_nbs for i in sub})
                sup_pts = g_pos[sup_idx] if len(sup_idx) >= 12 else g_pos[:5000]

                pair_num = len(results) // 3 + 1
                trio = _emit_breakline_trio(
                    pair_num=pair_num,
                    ep_pts=ep_3d,
                    fl_pts=fl_3d,
                    bc_pts=bc_3d,
                    support_pts=sup_pts,
                    avg_h=avg_h,
                    ep_model="road_eop_xsec",
                    fl_model="curb_fl_xsec",
                    bc_model="curb_bc_xsec",
                )
                results.extend(trio)

    return results


def _extract_standalone_curb_fallback(positions: np.ndarray, labels: np.ndarray) -> List[Dict]:
    """Fallback when only class 3 (Curb) points exist without surrounding road/ground context."""
    curb_pts = positions[labels == 3]
    if curb_pts.shape[0] < 20:
        return []
    if curb_pts.shape[0] > 35_000:
        stride = max(1, curb_pts.shape[0] // 35_000)
        curb_pts = curb_pts[::stride][:35_000]

    cell_xy, kept_pts, kept_cell_ids = _voxelize_xy_cells(curb_pts, cell_size=0.30)
    if len(cell_xy) < 6:
        return []

    xy_clustering = DBSCAN(eps=1.6, min_samples=6, n_jobs=-1).fit(cell_xy)
    cluster_ids = sorted(c for c in set(xy_clustering.labels_) if c != -1)
    results: List[Dict] = []

    for cid in cluster_ids:
        cell_mask = xy_clustering.labels_ == cid
        c_xy = cell_xy[cell_mask]
        if len(c_xy) < 6:
            continue

        c_indices = np.flatnonzero(cell_mask)
        pts = kept_pts[np.isin(kept_cell_ids, c_indices)]
        if pts.shape[0] < 15:
            continue

        raw_tree = cKDTree(pts[:, :2])
        ordered_paths = _extract_mst_paths(c_xy, min_branch_len_m=4.5)
        for raw_path in ordered_paths:
            smooth_xy = _resample_and_smooth_xy(raw_path, spacing_m=0.5)
            if len(smooth_xy) < 2:
                continue

            tangents = _station_tangents(smooth_xy)
            normals = np.column_stack([-tangents[:, 1], tangents[:, 0]])
            z_tops = np.empty(len(smooth_xy), dtype=np.float64)
            z_bots = np.empty(len(smooth_xy), dtype=np.float64)
            support_set: set[int] = set()

            nbr_lists = raw_tree.query_ball_point(smooth_xy, r=0.80)
            for idx_v, nbs in enumerate(nbr_lists):
                if len(nbs) >= 2:
                    zs = pts[nbs, 2]
                    support_set.update(nbs)
                else:
                    _, nearest_i = raw_tree.query(smooth_xy[idx_v], k=min(4, len(pts)))
                    nearest_arr = np.atleast_1d(nearest_i)
                    zs = pts[nearest_arr, 2]
                    support_set.update(int(x) for x in nearest_arr)
                z_tops[idx_v] = float(np.percentile(zs, 88))
                z_bots[idx_v] = float(np.percentile(zs, 12))

            z_tops = _smooth_1d(z_tops, radius=2)
            z_bots = _smooth_1d(z_bots, radius=2)
            avg_h = max(0.08, float(np.median(z_tops - z_bots)))

            ep_3d = np.column_stack([smooth_xy - 0.45 * normals, z_bots + 0.02])
            fl_3d = np.column_stack([smooth_xy, z_bots])
            bc_3d = np.column_stack([smooth_xy + 0.18 * normals, z_tops])

            branch_pts = pts[sorted(support_set)] if len(support_set) >= 10 else pts
            pair_num = len(results) // 3 + 1
            results.extend(
                _emit_breakline_trio(
                    pair_num=pair_num,
                    ep_pts=ep_3d,
                    fl_pts=fl_3d,
                    bc_pts=bc_3d,
                    support_pts=branch_pts,
                    avg_h=avg_h,
                    ep_model="road_eop_fallback",
                    fl_model="curb_fl_fallback",
                    bc_model="curb_bc_fallback",
                )
            )
    return results


def extract_curb_polylines(
    positions: np.ndarray,
    labels: np.ndarray,
    intensity: Optional[np.ndarray] = None,
    step_m: float = 1.0,
) -> List[Dict]:
    """Extract Edge of Pavement (V-ROAD-EOP), Flowline (V-ROAD-CURB-FL), and Back of Curb (V-ROAD-CURB-BC)."""
    non_curb_ground = int(np.sum(np.isin(labels, [1, 2, 4])))
    if non_curb_ground >= 200 and int(np.sum(np.isin(labels, [1, 2, 3, 4]))) >= 500:
        res = _extract_from_ground_xsec(positions, labels, intensity, step_m=step_m)
        if res:
            return res
    return _extract_standalone_curb_fallback(positions, labels)

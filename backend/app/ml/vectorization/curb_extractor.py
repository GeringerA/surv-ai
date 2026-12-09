"""Survey-grade 3-breakline curb & gutter extractor: Edge of Pavement, Flowline, and Back of Curb."""

from collections import deque
from typing import Dict, List, Optional, Tuple
import numpy as np
from scipy.ndimage import distance_transform_edt, maximum_filter, median_filter, minimum_filter
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import minimum_spanning_tree
from scipy.spatial import cKDTree
from sklearn.cluster import DBSCAN

from app.ml.vectorization.fit_metrics import cap_points, compute_polyline_fit_metrics, polyline_length_m


def _rdp(points: np.ndarray, epsilon: float) -> np.ndarray:
    if len(points) <= 2:
        return points
    start, end = points[0], points[-1]
    ll = float(np.linalg.norm(lv := end - start))
    dists = np.linalg.norm(points - start, axis=1) if ll < 1e-6 else np.linalg.norm((points - start) - np.outer((points - start) @ (lv / ll), lv / ll), axis=1)
    if dists[idx := int(np.argmax(dists))] > epsilon:
        return np.vstack([_rdp(points[: idx + 1], epsilon)[:-1], _rdp(points[idx:], epsilon)])
    return np.vstack([start, end])


def _voxelize_xy_cells(pts: np.ndarray, cell_size: float = 0.30) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    gx, gy = np.floor((pts[:, 0] - float(pts[:, 0].min())) / cell_size).astype(np.int64), np.floor((pts[:, 1] - float(pts[:, 1].min())) / cell_size).astype(np.int64)
    keys = (gx << 32) | (gy & 0xFFFFFFFF)
    order = np.argsort(keys, kind="mergesort")
    sk, sp = keys[order], pts[order]
    uniq = np.flatnonzero(np.concatenate([[True], sk[1:] != sk[:-1]]))
    counts = np.concatenate([uniq[1:], [len(sk)]]) - uniq
    keep_c = counts >= (2 if (pts.shape[0] >= 80 and int(np.sum(counts >= 2)) >= 15) else 1)
    if not np.any(keep_c):
        return np.empty((0, 2), np.float64), np.empty((0, 3), np.float32), np.empty(0, np.int32)
    inv_all = np.repeat(np.arange(len(counts), dtype=np.int32), counts)
    pt_keep = keep_c[inv_all]
    kept_pts, remap = sp[pt_keep], np.full(len(counts), -1, dtype=np.int32)
    remap[keep_c] = np.arange(int(np.sum(keep_c)), dtype=np.int32)
    cids, kc = remap[inv_all[pt_keep]], counts[keep_c].astype(np.float64)
    return np.column_stack([np.bincount(cids, weights=kept_pts[:, 0].astype(np.float64)) / kc, np.bincount(cids, weights=kept_pts[:, 1].astype(np.float64)) / kc]), kept_pts, cids


def _bfs_farthest(adj: List[List[Tuple[int, float]]], start: int, allowed: np.ndarray) -> Tuple[int, np.ndarray, np.ndarray]:
    dist, parent, q, far = np.full(len(adj), -1.0), np.full(len(adj), -1, dtype=np.int32), deque([start]), start
    dist[start] = 0.0
    while q:
        if dist[u := q.popleft()] > dist[far]:
            far = u
        for v, w in adj[u]:
            if allowed[v] and dist[v] < 0.0:
                dist[v], parent[v] = dist[u] + w, u
                q.append(v)
    return far, parent, dist


def _extract_mst_paths(nodes_xy: np.ndarray, min_len_m: float = 4.5, max_link_m: float = 2.2) -> List[np.ndarray]:
    n, k = len(nodes_xy), min(8, len(nodes_xy))
    if n < 2 or k == 1:
        return []
    dists, nbrs = cKDTree(nodes_xy).query(nodes_xy, k=k, distance_upper_bound=max_link_m)
    src, dst, w_arr = np.repeat(np.arange(n, dtype=np.int32), k - 1), nbrs[:, 1:].ravel(), dists[:, 1:].ravel()
    if not np.any(ve := (dst < n) & np.isfinite(w_arr) & (w_arr > 1e-6)):
        return []
    mst = minimum_spanning_tree(csr_matrix((w_arr[ve], (src[ve], dst[ve])), shape=(n, n)).maximum(csr_matrix((w_arr[ve], (dst[ve], src[ve])), shape=(n, n))))
    coo, adj = (mst + mst.T).tocoo(), [[] for _ in range(n)]
    for u, v, w in zip(coo.row, coo.col, coo.data):
        adj[int(u)].append((int(v), float(w)))

    visited, paths = np.zeros(n, dtype=bool), []
    while (rem := np.flatnonzero(~visited)).size >= 2:
        allowed = ~visited
        if (seed := next((int(s) for s in rem if any(allowed[nb] for nb, _ in adj[int(s)])), -1)) == -1:
            break
        end_a, _, _ = _bfs_farthest(adj, seed, allowed)
        end_b, parent, dist_b = _bfs_farthest(adj, end_a, allowed)
        path_idx, cur = [], end_b
        while cur != -1:
            path_idx.append(cur); cur = int(parent[cur])
        path_idx.reverse()
        for node in path_idx:
            visited[node] = True
            for nb, w in adj[node]:
                if w < 1.2 and len(adj[nb]) <= 1:
                    visited[nb] = True
        if len(path_idx) >= 2 and float(dist_b[end_b]) >= (min_len_m if paths else 3.8):
            paths.append(nodes_xy[np.array(path_idx, dtype=np.int32)])
    return paths


def _resample_and_smooth_xy(path_xy: np.ndarray, spacing_m: float = 1.0) -> np.ndarray:
    pts = path_xy[np.concatenate([[True], np.linalg.norm(np.diff(path_xy, axis=0), axis=1) > 1e-5])]
    if len(pts) < 2:
        return pts
    cum_s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
    if (total_s := float(cum_s[-1])) < spacing_m:
        return pts
    sg = np.linspace(0.0, total_s, max(3, int(round(total_s / spacing_m)) + 1))
    sm = np.column_stack([np.interp(sg, cum_s, pts[:, 0]), np.interp(sg, cum_s, pts[:, 1])])
    if len(sm) <= 3:
        return sm
    kernel = np.exp(-0.5 * (np.arange(-3, 4, dtype=np.float64) / 1.4) ** 2); kernel /= kernel.sum()
    for _ in range(2):
        pad = np.pad(sm, ((3, 3), (0, 0)), mode="edge")
        nxt = np.column_stack([np.convolve(pad[:, 0], kernel, mode="valid"), np.convolve(pad[:, 1], kernel, mode="valid")])
        nxt[0], nxt[-1] = sm[0], sm[-1]; sm = nxt
    return sm


def _smooth_1d(vals: np.ndarray, radius: int = 2) -> np.ndarray:
    if len(vals) <= 2:
        return vals
    out = np.convolve(np.pad(vals, (radius, radius), mode="edge"), np.ones(2 * radius + 1) / (2 * radius + 1), mode="valid")
    out[0], out[-1] = vals[0], vals[-1]
    return out


def _station_tangents(pts_xy: np.ndarray) -> np.ndarray:
    n, v = len(pts_xy), np.empty_like(pts_xy, dtype=np.float64)
    v[0], v[-1] = pts_xy[min(n - 1, 1)] - pts_xy[0], pts_xy[-1] - pts_xy[max(0, n - 2)]
    if n > 2:
        v[1:-1] = pts_xy[2:] - pts_xy[:-2]
    norms = np.hypot(v[:, 0], v[:, 1])
    return np.where(norms[:, None] > 1e-6, v / np.maximum(norms[:, None], 1e-6), np.array([1.0, 0.0]))


def _fast_q(arr: np.ndarray, q: float) -> float:
    if (n := int(arr.size)) == 1:
        return float(arr[0])
    s, pos = np.sort(arr), q * (n - 1)
    lo = int(pos)
    return float(s[lo] * (1.0 - (pos - lo)) + s[min(lo + 1, n - 1)] * (pos - lo))


def _analyze_station_xsec(dxy: np.ndarray, dz: np.ndarray, loc_int: Optional[np.ndarray], tangent: np.ndarray, normal_init: np.ndarray):
    if int(np.sum(sm := np.abs(dxy @ tangent) <= 0.65)) < 8:
        return None
    dxy_s, z_s, int_s, normal = dxy[sm], dz[sm], (loc_int[sm] if loc_int is not None else None), normal_init.copy()
    t = dxy_s @ normal
    pos_side, neg_side = z_s[(t >= 0.30) & (t <= 0.90)], z_s[(t <= -0.30) & (t >= -0.90)]
    if pos_side.size >= 2 and neg_side.size >= 2 and _fast_q(neg_side, 0.5) > _fast_q(pos_side, 0.5):
        normal, t = -normal, -t
    if int(np.sum(band := (t >= -1.25) & (t <= 0.90))) < 8:
        return None
    t, z, iv = t[band], z_s[band], (int_s[band] if int_s is not None else None)

    bin_w, t_min, n_bins = 0.04, -1.24, 54
    b_idx, t_c = np.clip(np.floor((t - t_min) / bin_w).astype(np.int32), 0, n_bins - 1), t_min + (np.arange(n_bins) + 0.5) * bin_w
    z_bin, int_bin = np.full(n_bins, np.nan), np.full(n_bins, np.nan)
    ob = np.lexsort((z, b_idx))
    sb, sz = b_idx[ob], z[ob]
    ub = np.flatnonzero(np.concatenate([[True], sb[1:] != sb[:-1]]))
    eb = np.concatenate([ub[1:], [len(sb)]])
    pf = 0.25 * ((eb - ub) - 1)
    lo_b = np.floor(pf).astype(np.int64)
    z_bin[sb[ub]] = sz[ub + lo_b] * (1.0 - (pf - lo_b)) + sz[np.minimum(ub + lo_b + 1, eb - 1)] * (pf - lo_b)
    if iv is not None:
        icnt = np.bincount(b_idx, minlength=n_bins).astype(np.float64)
        iocc = icnt > 0
        int_bin[iocc] = np.bincount(b_idx, weights=iv.astype(np.float64), minlength=n_bins)[iocc] / icnt[iocc]

    if int(np.sum(vb := np.isfinite(z_bin))) < 10:
        return None
    z_i = np.interp(np.arange(n_bins), np.flatnonzero(vb), z_bin[vb])
    sbins = np.flatnonzero((t_c >= -0.45) & (t_c <= 0.45))
    jumps = np.array([z_i[min(n_bins - 1, b + 2)] - z_i[max(0, b - 2)] for b in sbins])
    if jumps.size == 0 or float(jumps.max()) < 0.045:
        return None
    t_face = float(t_c[int(sbins[int(np.argmax(jumps))])])

    rpts, hpts = z[t < t_face - 0.14], z[t > t_face + 0.08]
    if rpts.size < 3 or hpts.size < 3 or not (0.065 <= _fast_q(hpts, 0.65) - _fast_q(rpts, 0.35) <= 0.32):
        return None

    if (fl_c := np.flatnonzero((t_c >= t_face - 0.28) & (t_c <= t_face + 0.02) & vb)).size > 0:
        b_fl = int(fl_c[z_bin[fl_c] <= float(np.min(z_bin[fl_c])) + 0.025][-1])
        t_fl, z_fl = float(t_c[b_fl]), float(z_bin[b_fl])
    elif (fl_w := np.flatnonzero((t_c >= t_face - 0.28) & (t_c <= t_face))).size > 0:
        b_fl = int(fl_w[np.argmin(z_i[fl_w])])
        t_fl, z_fl = float(t_c[b_fl]), float(z_i[b_fl])
    else:
        return None

    bc_bins, top_p = np.flatnonzero((t_c >= t_face) & (t_c <= t_face + 0.42)), _fast_q(hpts, 0.55)
    reached = bc_bins[z_i[bc_bins] >= max(z_fl + 0.06, top_p - 0.02)]
    t_bc = min(0.85, (float(t_c[reached[0]]) if reached.size > 0 else t_face + 0.10) + 0.15)
    z_bc = _fast_q(bn, 0.5) if (bn := z[(t >= t_bc - 0.12) & (t <= t_bc + 0.12)]).size >= 1 else top_p

    t_ep, best_sc = t_fl - 0.45, -1.0
    for idx_p in np.flatnonzero((t_c >= t_fl - 0.65) & (t_c <= t_fl - 0.22)):
        lp, hp = max(0, idx_p - 2), min(n_bins - 1, idx_p + 2)
        sc = abs((z_i[hp] - z_i[idx_p]) - (z_i[idx_p] - z_i[lp])) * 12.0 + (max(0.0, float(int_bin[hp] - int_bin[lp])) * 8.0 if (iv is not None and np.isfinite(int_bin[lp]) and np.isfinite(int_bin[hp])) else 0.0)
        if sc > best_sc:
            best_sc = sc
            if best_sc > 0.25:
                t_ep = float(t_c[idx_p])
    z_ep = max(_fast_q(epn, 0.5) if (epn := z[(t >= t_ep - 0.12) & (t <= t_ep + 0.12)]).size >= 1 else float(np.interp(t_ep, t_c, z_i)), z_fl - 0.01)
    return normal, t_ep, z_ep, t_fl, z_fl, t_bc, z_bc


def _emit_breakline_trio(pair_num: int, ep_pts: np.ndarray, fl_pts: np.ndarray, bc_pts: np.ndarray, support_pts: np.ndarray, avg_h: float, ep_m: str, fl_m: str, bc_m: str) -> List[Dict]:
    tree_sup, out = cKDTree(support_pts[:, :2]), []
    for cid, label, ftype, arr, rad, fmodel, extra in (
        (2, f"Edge of Pavement #{pair_num}", "edge_of_pavement", _rdp(ep_pts, 0.10), 0.45, ep_m, {"gutter_width_m": 0.45}),
        (3, f"Flowline #{pair_num}", "curb_flowline", _rdp(fl_pts, 0.10), 0.35, fl_m, {"avg_height_m": round(avg_h, 3)}),
        (3, f"Back of Curb #{pair_num}", "back_of_curb", _rdp(bc_pts, 0.10), 0.35, bc_m, {"avg_height_m": round(avg_h, 3)}),
    ):
        merged = sorted({int(i) for sub in tree_sup.query_ball_point(arr[:, :2], r=rad) for i in sub})
        sup = support_pts[merged] if len(merged) >= 8 else support_pts
        fit, length = compute_polyline_fit_metrics(arr, sup, fit_model=fmodel, inlier_tol_m=0.08), round(polyline_length_m(arr), 2)
        if ftype == "curb_flowline" and (fit["rmse_xy_m"] > 0.40 or length < 4.0):
            return []
        out.append({"annotation_type": "polyline", "class_id": cid, "label": label, "geometry": {"vertices": arr.round(3).tolist(), "feature_type": ftype}, "attributes": {"length_m": length, **extra, "point_count": int(sup.shape[0]), "fit": fit}, "confidence": round(float(np.clip(0.60 + 0.38 * fit["inlier_ratio"] - 0.50 * fit["rmse_xy_m"], 0.45, 0.99)), 2)})
    return out


def _extract_from_ground_xsec(positions: np.ndarray, labels: np.ndarray, intensity: Optional[np.ndarray], step_m: float) -> List[Dict]:
    g_mask = np.isin(labels, [1, 2, 3, 4])
    g_pos, g_int = positions[g_mask], (intensity[g_mask] if intensity is not None else None)
    if g_pos.shape[0] > 250_000:
        stride = max(1, g_pos.shape[0] // 250_000)
        g_pos, g_int = g_pos[::stride][:250_000], (g_int[::stride][:250_000] if g_int is not None else None)

    cell, x0, y0, x1, y1 = 0.25, float(g_pos[:, 0].min()), float(g_pos[:, 1].min()), float(g_pos[:, 0].max()), float(g_pos[:, 1].max())
    nx, ny = max(4, int(np.floor((x1 - x0) / cell)) + 1), max(4, int(np.floor((y1 - y0) / cell)) + 1)
    if nx * ny > 1_600_000:
        cell = max(cell, float(np.sqrt(((x1 - x0) * (y1 - y0)) / 1_200_000.0)))
        nx, ny = max(4, int(np.floor((x1 - x0) / cell)) + 1), max(4, int(np.floor((y1 - y0) / cell)) + 1)

    keys = np.clip(np.floor((g_pos[:, 0] - x0) / cell).astype(np.int64), 0, nx - 1) * ny + np.clip(np.floor((g_pos[:, 1] - y0) / cell).astype(np.int64), 0, ny - 1)
    order = np.lexsort((g_pos[:, 2], keys)); sk, sz = keys[order], g_pos[order, 2]
    uniq = np.flatnonzero(np.concatenate([[True], sk[1:] != sk[:-1]]))
    cnts = np.concatenate([uniq[1:], [len(sk)]]) - uniq
    z_med = np.full((nx, ny), np.nan, dtype=np.float32)
    z_med.ravel()[sk[uniq]] = 0.5 * (sz[uniq + (cnts - 1) // 2] + sz[uniq + cnts // 2])
    if int((valid := np.isfinite(z_med)).sum()) < 25:
        return []

    edt_d, near = distance_transform_edt(~valid, return_distances=True, return_indices=True)
    z_fill, valid_fill = z_med[near[0], near[1]], valid | (edt_d <= 2.0)
    z_hi_s, z_lo_s = np.where(valid_fill, z_fill, -1e6), np.where(valid_fill, z_fill, 1e6)
    step3, step5 = maximum_filter(z_hi_s, size=3) - minimum_filter(z_lo_s, size=3), maximum_filter(z_hi_s, size=5) - minimum_filter(z_lo_s, size=5)
    gxg, gyg = np.gradient(median_filter(z_fill, size=3), cell)
    gmag = np.hypot(gxg, gyg)
    ci, cj = np.nonzero(valid & (step3 >= 0.08) & (step3 <= 0.32) & (step5 <= 0.48) & (gmag > 0.05))
    if ci.size < 6:
        return []

    nxc, nyc = gxg[ci, cj] / np.maximum(gmag[ci, cj], 1e-6), gyg[ci, cj] / np.maximum(gmag[ci, cj], 1e-6)
    r1x, r1y, r2x, r2y, hx, hy = [np.round(arr).astype(np.int32) for arr in (ci - nxc / cell, cj - nyc / cell, ci - nxc * (1.75 / cell), cj - nyc * (1.75 / cell), ci + nxc * (0.50 / cell), cj + nyc * (0.50 / cell))]
    inb = (r1x >= 0) & (r1x < nx) & (r1y >= 0) & (r1y < ny) & (r2x >= 0) & (r2x < nx) & (r2y >= 0) & (r2y < ny) & (hx >= 0) & (hx < nx) & (hy >= 0) & (hy < ny)
    ci, cj, r1x, r1y, r2x, r2y, hx, hy = ci[inb], cj[inb], r1x[inb], r1y[inb], r2x[inb], r2y[inb], hx[inb], hy[inb]
    if ci.size < 6:
        return []
    rise = z_fill[hx, hy] - np.minimum(z_fill[r1x, r1y], z_fill[r2x, r2y])
    keep = valid_fill[r1x, r1y] & valid_fill[r2x, r2y] & valid_fill[hx, hy] & (step3[r1x, r1y] < 0.085) & (step3[r2x, r2y] < 0.085) & (rise >= 0.075) & (rise <= 0.30)
    if (ci := ci[keep]).size < 6:
        return []

    curb_xy, cj = np.column_stack([x0 + (ci + 0.5) * cell, y0 + (cj[keep] + 0.5) * cell]), cj[keep]
    labels_db, g_tree, results = DBSCAN(eps=1.4, min_samples=6, n_jobs=-1).fit(curb_xy).labels_, cKDTree(g_pos[:, :2]), []

    for cid in sorted(c for c in set(labels_db) if c != -1):
        if len(c_xy := curb_xy[labels_db == cid]) < 6:
            continue
        for raw_path in _extract_mst_paths(c_xy, min_len_m=4.5, max_link_m=2.0):
            if len(stations := _resample_and_smooth_xy(raw_path, spacing_m=step_m)) < 4:
                continue
            tangents, records, prev_n = _station_tangents(stations), [], None
            for st, tang, nbs in zip(stations, tangents, g_tree.query_ball_point(stations, r=1.55)):
                if len(nbs) < 8:
                    records.append(None); continue
                nba = np.asarray(nbs, dtype=np.int32)
                n0 = np.array([-tang[1], tang[0]], dtype=np.float64)
                if prev_n is not None and float(np.dot(n0, prev_n)) < 0.0:
                    n0 = -n0
                if (parsed := _analyze_station_xsec(g_pos[nba, :2] - st, g_pos[nba, 2], g_int[nba] if g_int is not None else None, tang, n0)) is not None:
                    prev_n = parsed[0]
                records.append(parsed)

            segs, cur_seg, miss = [], [], 0
            for idx_r, rec in enumerate(records):
                if rec is not None:
                    cur_seg.append(idx_r); miss = 0
                elif (miss := miss + 1) > 3 and cur_seg:
                    segs.append(cur_seg); cur_seg = []
            if cur_seg:
                segs.append(cur_seg)

            for seg in segs:
                if len(seg) < 4:
                    continue
                normals = np.array([records[i][0] for i in seg], dtype=np.float64)
                for kn in range(1, len(normals)):
                    if float(np.dot(normals[kn], normals[kn - 1])) < 0.0:
                        normals[kn] = -normals[kn]
                t_ep, z_ep, t_fl, z_fl, t_bc, z_bc = [_smooth_1d(np.array([records[i][col] for i in seg]), 2) for col in range(1, 7)]
                if (avg_h := float(np.median(z_bc - z_fl))) < 0.06:
                    continue
                st_sub = stations[seg]
                fl_3d = np.column_stack([st_sub + t_fl[:, None] * normals, z_fl])
                sup_idx = sorted({int(i) for sub in g_tree.query_ball_point(fl_3d[:, :2], r=0.90) for i in sub})
                results.extend(_emit_breakline_trio(len(results) // 3 + 1, np.column_stack([st_sub + t_ep[:, None] * normals, z_ep]), fl_3d, np.column_stack([st_sub + t_bc[:, None] * normals, z_bc]), g_pos[sup_idx] if len(sup_idx) >= 12 else g_pos[:5000], avg_h, "road_eop_xsec", "curb_fl_xsec", "curb_bc_xsec"))
    return results


def _extract_standalone_curb_fallback(positions: np.ndarray, labels: np.ndarray) -> List[Dict]:
    if (curb_pts := cap_points(positions[labels == 3], 35_000)).shape[0] < 20:
        return []
    cell_xy, kept_pts, kept_cids = _voxelize_xy_cells(curb_pts, cell_size=0.30)
    if len(cell_xy) < 6:
        return []
    labels_db, results = DBSCAN(eps=1.6, min_samples=6, n_jobs=-1).fit(cell_xy).labels_, []
    for cid in sorted(c for c in set(labels_db) if c != -1):
        pts = kept_pts[np.isin(kept_cids, np.flatnonzero(labels_db == cid))]
        if len(c_xy := cell_xy[labels_db == cid]) < 6 or pts.shape[0] < 15:
            continue
        raw_tree = cKDTree(pts[:, :2])
        for raw_path in _extract_mst_paths(c_xy, min_len_m=4.5):
            if len(smooth_xy := _resample_and_smooth_xy(raw_path, spacing_m=0.5)) < 2:
                continue
            tangents = _station_tangents(smooth_xy)
            normals = np.column_stack([-tangents[:, 1], tangents[:, 0]])
            z_t, z_b, sup = np.empty(len(smooth_xy)), np.empty(len(smooth_xy)), set()
            for iv, nbs in enumerate(raw_tree.query_ball_point(smooth_xy, r=0.80)):
                ia = nbs if len(nbs) >= 2 else np.atleast_1d(raw_tree.query(smooth_xy[iv], k=min(4, len(pts)))[1]).tolist()
                sup.update(int(x) for x in ia); zs = pts[ia, 2]
                z_t[iv], z_b[iv] = float(np.percentile(zs, 88)), float(np.percentile(zs, 12))
            z_t, z_b = _smooth_1d(z_t, 2), _smooth_1d(z_b, 2)
            results.extend(_emit_breakline_trio(len(results) // 3 + 1, np.column_stack([smooth_xy - 0.45 * normals, z_b + 0.02]), np.column_stack([smooth_xy, z_b]), np.column_stack([smooth_xy + 0.18 * normals, z_t]), pts[sorted(sup)] if len(sup) >= 10 else pts, max(0.08, float(np.median(z_t - z_b))), "road_eop_fallback", "curb_fl_fallback", "curb_bc_fallback"))
    return results


def extract_curb_polylines(positions: np.ndarray, labels: np.ndarray, intensity: Optional[np.ndarray] = None, step_m: float = 1.0) -> List[Dict]:
    """Extract Edge of Pavement (V-ROAD-EOP), Flowline (V-ROAD-CURB-FL), and Back of Curb (V-ROAD-CURB-BC)."""
    if int(np.sum(np.isin(labels, [1, 2, 4]))) >= 200 and int(np.sum(np.isin(labels, [1, 2, 3, 4]))) >= 500:
        if res := _extract_from_ground_xsec(positions, labels, intensity, step_m=step_m):
            return res
    return _extract_standalone_curb_fallback(positions, labels)

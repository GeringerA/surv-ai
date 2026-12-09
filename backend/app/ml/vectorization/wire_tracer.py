"""Overhead catenary wire tracer: iterative 2D RANSAC corridor peeling, span splitting, and sag fitting."""

from typing import Dict, List, Tuple

import numpy as np

from app.ml.vectorization.fit_metrics import cap_points, compute_polyline_fit_metrics


def _fit_2d_ransac_line(xy: np.ndarray, tol: float = 0.28, n_iters: int = 160, seed: int = 42) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    n, rng = xy.shape[0], np.random.default_rng(seed)
    best_mask, best_count = np.zeros(n, dtype=bool), 0
    for _ in range(n_iters):
        i, j = rng.integers(0, n, size=2)
        if i == j:
            continue
        v = xy[j] - xy[i]
        vlen = float(np.linalg.norm(v))
        if vlen < 1.5:
            continue
        u = v / vlen
        mask = np.abs((xy - xy[i]) @ np.array([-u[1], u[0]], dtype=np.float32)) <= tol
        cnt = int(np.sum(mask))
        if cnt > best_count:
            best_count, best_mask = cnt, mask
    if best_count < 15:
        return np.zeros(2, dtype=np.float32), np.array([1.0, 0.0], dtype=np.float32), np.zeros(n, dtype=bool)
    mean_xy = xy[best_mask].mean(axis=0)
    axis = np.linalg.svd(xy[best_mask] - mean_xy, full_matrices=False)[2][0]
    return mean_xy, axis, np.abs((xy - mean_xy) @ np.array([-axis[1], axis[0]], dtype=np.float32)) <= tol


def _split_line_into_spans(s: np.ndarray, z: np.ndarray) -> List[np.ndarray]:
    order = np.argsort(s)
    segments = np.split(order, np.where(np.diff(s[order]) > 2.5)[0] + 1)
    final_spans: List[np.ndarray] = []
    for seg in segments:
        if seg.size < 20:
            continue
        s_seg, z_seg = s[seg], z[seg]
        s_min, s_max = float(s_seg.min()), float(s_seg.max())
        if s_max - s_min < 4.0:
            continue
        if s_max - s_min >= 28.0:
            edges = np.arange(s_min, s_max + 1.5, 1.5)
            bins = [(0.5 * (edges[k] + edges[k + 1]), float(np.percentile(z_seg[(s_seg >= edges[k]) & (s_seg < edges[k + 1])], 90)))
                    for k in range(len(edges) - 1) if np.sum((s_seg >= edges[k]) & (s_seg < edges[k + 1])) >= 2]
            if len(bins) >= 5:
                bc, bz = np.array([b[0] for b in bins]), np.array([b[1] for b in bins])
                splits: List[float] = []
                for k in range(2, len(bz) - 2):
                    if bz[k] >= bz[k - 1] and bz[k] >= bz[k + 1] and bz[k] > bz[k - 2] + 0.08 and bz[k] > bz[k + 2] + 0.08:
                        if not splits or (bc[k] - splits[-1]) >= 12.0:
                            splits.append(float(bc[k]))
                interior = [sp for sp in splits if (sp - s_min) >= 6.0 and (s_max - sp) >= 6.0]
                if interior:
                    cuts = [s_min - 0.1] + interior + [s_max + 0.1]
                    for ci in range(len(cuts) - 1):
                        sub = seg[(s_seg >= cuts[ci]) & (s_seg <= cuts[ci + 1])]
                        if sub.size >= 20:
                            final_spans.append(sub)
                    continue
        final_spans.append(seg)
    return final_spans


def extract_wire_polylines(positions: np.ndarray, labels: np.ndarray, num_vertices: int = 12) -> List[Dict]:
    """Extract 3D catenary polylines from classified overhead wire points (class 8)."""
    wire_pts = cap_points(positions[labels == 8], 35_000)
    if wire_pts.shape[0] < 20:
        return []
    ground_pts = positions[np.isin(labels, [1, 2, 4])]
    ground_z = float(np.median(ground_pts[:, 2])) if ground_pts.shape[0] > 0 else float(positions[:, 2].min())

    remaining, results, span_idx = wire_pts.copy(), [], 1
    for iter_idx in range(16):
        if remaining.shape[0] < 20:
            break
        mean_xy, axis, inlier_mask = _fit_2d_ransac_line(remaining[:, :2], tol=0.28, seed=42 + iter_idx)
        if int(np.sum(inlier_mask)) < 20:
            break
        line_pts, remaining = remaining[inlier_mask], remaining[~inlier_mask]
        for seg_idx in _split_line_into_spans((line_pts[:, :2] - mean_xy) @ axis, line_pts[:, 2]):
            pts = line_pts[seg_idx]
            s = (pts[:, :2] - mean_xy) @ axis
            s_min, s_max = float(s.min()), float(s.max())
            if s_max - s_min < 4.0 or pts.shape[0] < 20:
                continue
            s_mid = 0.5 * (s_min + s_max)
            coeffs = np.polyfit(s - s_mid, pts[:, 2], deg=2)
            z_resid = pts[:, 2] - np.polyval(coeffs, s - s_mid)
            if float(np.mean(np.abs(z_resid))) > 0.35:
                continue
            ss_tot = float(np.sum((pts[:, 2] - np.mean(pts[:, 2])) ** 2))
            r_sq = 1.0 - (float(np.sum(z_resid ** 2)) / max(ss_tot, 1e-6)) if ss_tot > 1e-6 else 1.0

            s_samp = np.linspace(s_min, s_max, num_vertices)
            z_samp = np.polyval(coeffs, s_samp - s_mid)
            xy_samp = mean_xy + np.outer(s_samp, axis)
            vertices = [[round(float(xy_samp[i, 0]), 3), round(float(xy_samp[i, 1]), 3), round(float(z_samp[i]), 3)] for i in range(num_vertices)]
            fit = compute_polyline_fit_metrics(np.array(vertices, dtype=np.float32), pts, fit_model="catenary_parabola", inlier_tol_m=0.08, r_squared=max(0.0, min(1.0, r_sq)))
            results.append({
                "annotation_type": "polyline", "class_id": 8, "instance_id": span_idx, "label": f"Conductor Span #{span_idx}",
                "geometry": {"vertices": vertices, "feature_type": "wire"},
                "attributes": {
                    "span_length_m": round(s_max - s_min, 2), "sag_m": round(max(0.0, float(max(z_samp[0], z_samp[-1]) - z_samp.min())), 3),
                    "min_clearance_m": round(float(z_samp.min() - ground_z), 2), "point_count": int(pts.shape[0]), "fit": fit,
                },
                "confidence": round(float(np.clip(0.55 + 0.43 * fit["inlier_ratio"] - 0.5 * fit["rmse_3d_m"], 0.45, 0.99)), 2),
            })
            span_idx += 1
    return results

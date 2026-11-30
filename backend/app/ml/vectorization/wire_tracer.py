"""Overhead catenary wire tracer: iterative 2D RANSAC corridor peeling, span splitting, and sag fitting."""

from typing import Dict, List, Tuple

import numpy as np

from app.ml.vectorization.fit_metrics import compute_polyline_fit_metrics


def _fit_2d_ransac_line(
    xy: np.ndarray, tol: float = 0.28, n_iters: int = 160, seed: int = 42
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Find dominant 2D straight line in XY points, returning (origin_xy, unit_dir, inlier_mask)."""
    n = xy.shape[0]
    rng = np.random.default_rng(seed)
    best_mask = np.zeros(n, dtype=bool)
    best_count = 0

    for _ in range(n_iters):
        i, j = rng.integers(0, n, size=2)
        if i == j:
            continue
        p0, p1 = xy[i], xy[j]
        v = p1 - p0
        vlen = float(np.linalg.norm(v))
        if vlen < 1.5:
            continue
        u = v / vlen
        perp = np.array([-u[1], u[0]], dtype=np.float32)
        d = np.abs((xy - p0) @ perp)
        mask = d <= tol
        cnt = int(np.sum(mask))
        if cnt > best_count:
            best_count = cnt
            best_mask = mask

    if best_count < 15:
        return np.zeros(2, dtype=np.float32), np.array([1.0, 0.0], dtype=np.float32), np.zeros(n, dtype=bool)

    inliers = xy[best_mask]
    mean_xy = inliers.mean(axis=0)
    _, _, vt = np.linalg.svd(inliers - mean_xy, full_matrices=False)
    axis = vt[0]
    perp = np.array([-axis[1], axis[0]], dtype=np.float32)
    final_mask = np.abs((xy - mean_xy) @ perp) <= tol
    return mean_xy, axis, final_mask


def _split_line_into_spans(s: np.ndarray, z: np.ndarray) -> List[np.ndarray]:
    """Split a straight conductor corridor along parameter s into individual pole-to-pole spans."""
    order = np.argsort(s)
    s_sorted = s[order]
    z_sorted = z[order]

    # 1. Split on spatial gaps > 2.5m
    gaps = np.where(np.diff(s_sorted) > 2.5)[0]
    segments = np.split(order, gaps + 1)

    final_spans: List[np.ndarray] = []
    for seg in segments:
        if seg.size < 20:
            continue
        s_seg = s[seg]
        z_seg = z[seg]
        seg_len = float(s_seg.max() - s_seg.min())
        if seg_len < 4.0:
            continue

        # 2. If a continuous run spans multiple poles (>= 30m), detect local Z-maxima pole attachments
        if seg_len >= 28.0:
            s_min, s_max = float(s_seg.min()), float(s_seg.max())
            bin_w = 1.5
            edges = np.arange(s_min, s_max + bin_w, bin_w)
            bin_centers, bin_z = [], []
            for k in range(len(edges) - 1):
                m = (s_seg >= edges[k]) & (s_seg < edges[k + 1])
                if np.sum(m) >= 2:
                    bin_centers.append(0.5 * (edges[k] + edges[k + 1]))
                    bin_z.append(float(np.percentile(z_seg[m], 90)))
            if len(bin_z) >= 5:
                bz = np.array(bin_z)
                bc = np.array(bin_centers)
                split_pts: List[float] = []
                for k in range(2, len(bz) - 2):
                    # Local peak higher than neighbors on both sides (pole support)
                    if bz[k] >= bz[k - 1] and bz[k] >= bz[k + 1] and bz[k] > bz[k - 2] + 0.08 and bz[k] > bz[k + 2] + 0.08:
                        if not split_pts or (bc[k] - split_pts[-1]) >= 12.0:
                            split_pts.append(float(bc[k]))
                # Keep interior attachment peaks (away from ends by >= 6m)
                interior = [sp for sp in split_pts if (sp - s_min) >= 6.0 and (s_max - sp) >= 6.0]
                if interior:
                    cuts = [s_min - 0.1] + interior + [s_max + 0.1]
                    for ci in range(len(cuts) - 1):
                        sub_mask = (s_seg >= cuts[ci]) & (s_seg <= cuts[ci + 1])
                        sub_idx = seg[sub_mask]
                        if sub_idx.size >= 20:
                            final_spans.append(sub_idx)
                    continue

        final_spans.append(seg)

    return final_spans


def extract_wire_polylines(positions: np.ndarray, labels: np.ndarray, num_vertices: int = 12) -> List[Dict]:
    """Extract 3D catenary polylines from classified overhead wire points (class 8)."""
    wire_pts = positions[labels == 8]
    if wire_pts.shape[0] < 20:
        return []
    if wire_pts.shape[0] > 35_000:
        stride = max(1, wire_pts.shape[0] // 35_000)
        wire_pts = wire_pts[::stride][:35_000]

    ground_pts = positions[np.isin(labels, [1, 2, 4])]
    ground_z = float(np.median(ground_pts[:, 2])) if ground_pts.shape[0] > 0 else float(positions[:, 2].min())

    remaining = wire_pts.copy()
    results: List[Dict] = []
    span_idx = 1

    # Iteratively peel off straight 2D conductor lines with RANSAC
    for iter_idx in range(16):
        if remaining.shape[0] < 20:
            break
        mean_xy, axis, inlier_mask = _fit_2d_ransac_line(remaining[:, :2], tol=0.28, seed=42 + iter_idx)
        if int(np.sum(inlier_mask)) < 20:
            break

        line_pts = remaining[inlier_mask]
        remaining = remaining[~inlier_mask]

        s_vals = (line_pts[:, :2] - mean_xy) @ axis
        spans = _split_line_into_spans(s_vals, line_pts[:, 2])

        for seg_idx in spans:
            pts = line_pts[seg_idx]
            s = (pts[:, :2] - mean_xy) @ axis
            s_min, s_max = float(s.min()), float(s.max())
            span_len = s_max - s_min
            if span_len < 4.0 or pts.shape[0] < 20:
                continue

            # Fit parabolic catenary z(s) = a*s^2 + b*s + c
            s_centered = s - 0.5 * (s_min + s_max)
            coeffs = np.polyfit(s_centered, pts[:, 2], deg=2)
            z_pred = np.polyval(coeffs, s_centered)
            z_resid = pts[:, 2] - z_pred
            mean_res = float(np.mean(np.abs(z_resid)))
            if mean_res > 0.35:
                continue

            ss_res = float(np.sum(z_resid ** 2))
            ss_tot = float(np.sum((pts[:, 2] - np.mean(pts[:, 2])) ** 2))
            r_squared = 1.0 - (ss_res / max(ss_tot, 1e-6)) if ss_tot > 1e-6 else 1.0

            s_samples = np.linspace(s_min, s_max, num_vertices)
            z_samples = np.polyval(coeffs, s_samples - 0.5 * (s_min + s_max))
            xy_samples = mean_xy + np.outer(s_samples, axis)

            vertices = [
                [round(float(xy_samples[i, 0]), 3), round(float(xy_samples[i, 1]), 3), round(float(z_samples[i]), 3)]
                for i in range(num_vertices)
            ]
            verts_arr = np.array(vertices, dtype=np.float32)
            fit = compute_polyline_fit_metrics(
                verts_arr,
                pts,
                fit_model="catenary_parabola",
                inlier_tol_m=0.08,
                r_squared=max(0.0, min(1.0, r_squared)),
            )
            conf = round(float(np.clip(0.55 + 0.43 * fit["inlier_ratio"] - 0.5 * fit["rmse_3d_m"], 0.45, 0.99)), 2)

            min_clearance = float(z_samples.min() - ground_z)
            sag_m = float(max(z_samples[0], z_samples[-1]) - z_samples.min())

            results.append(
                {
                    "annotation_type": "polyline",
                    "class_id": 8,
                    "instance_id": span_idx,
                    "label": f"Conductor Span #{span_idx}",
                    "geometry": {"vertices": vertices, "feature_type": "wire"},
                    "attributes": {
                        "span_length_m": round(span_len, 2),
                        "sag_m": round(max(0.0, sag_m), 3),
                        "min_clearance_m": round(min_clearance, 2),
                        "point_count": int(pts.shape[0]),
                        "fit": fit,
                    },
                    "confidence": conf,
                }
            )
            span_idx += 1

    return results

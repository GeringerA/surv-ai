"""Hyper-zoom point cloud interpolation and edge-aware GPU super-resolution."""

from collections import OrderedDict
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.spatial import Delaunay, cKDTree

from app.services.pointcloud_io import encode_binary_pointcloud

VALID_INTERP_METHODS = ("superres", "mls", "barycentric", "idw")
_INTERP_CACHE: "OrderedDict[Tuple[Any, ...], Tuple[bytes, Dict[str, Any]]]" = OrderedDict()
_INTERP_CACHE_LOCK = threading.Lock()
_GOLDEN_ANGLE = 2.399963229728653

_BARY_STENCILS = {
    2: np.array([[1 / 3, 1 / 3, 1 / 3]], dtype=np.float32),
    4: np.array([[1 / 3, 1 / 3, 1 / 3], [0.5, 0.5, 0.0], [0.0, 0.5, 0.5], [0.5, 0.0, 0.5]], dtype=np.float32),
    8: np.array([[1 / 3, 1 / 3, 1 / 3], [0.5, 0.5, 0.0], [0.0, 0.5, 0.5], [0.5, 0.0, 0.5], [0.6, 0.2, 0.2], [0.2, 0.6, 0.2], [0.2, 0.2, 0.6]], dtype=np.float32),
}


def _empty_synth() -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    return (np.empty((0, 3), np.float32), np.empty((0, 3), np.uint8), np.empty(0, np.float32), np.empty(0, np.uint8), np.empty(0, np.float32))


def _pack_synth(pos: np.ndarray, rgb_f: np.ndarray, inten: np.ndarray, lbl: np.ndarray, conf: np.ndarray):
    return (
        pos.reshape(-1, 3).astype(np.float32),
        np.round(np.clip(rgb_f.reshape(-1, 3), 0.0, 1.0) * 255.0).astype(np.uint8),
        np.clip(inten.reshape(-1), 0.0, 1.0).astype(np.float32),
        lbl.reshape(-1).astype(np.uint8),
        conf.reshape(-1).astype(np.float32),
    )


def _estimate_mean_spacing_mm(pos: np.ndarray, sample_n: int = 8192) -> float:
    n = int(pos.shape[0])
    if n < 2:
        return 0.0
    local_pos = pos
    if n > 25_000:
        probe = pos[:: max(1, n // 2048), :2]
        cx, cy = float(np.median(probe[:, 0])), float(np.median(probe[:, 1]))
        span = max(0.5, float(max(np.ptp(probe[:, 0]), np.ptp(probe[:, 1]))))
        hw = max(0.25, span * 0.5 * float(np.sqrt(12000.0 / n)))
        for _ in range(3):
            mask = (np.abs(pos[:, 0] - cx) <= hw) & (np.abs(pos[:, 1] - cy) <= hw)
            cnt = int(np.count_nonzero(mask))
            if cnt < 3000 and hw < span:
                hw *= 2.0
            elif cnt > 24000:
                hw *= 0.5
            elif cnt >= 500:
                local_pos = pos[mask]
                break
        local_pos = local_pos[:25_000]
    query_pos = local_pos[:: max(1, local_pos.shape[0] // sample_n)][:sample_n] if local_pos.shape[0] > sample_n else local_pos
    dists, _ = cKDTree(local_pos).query(query_pos, k=2, workers=-1)
    valid = dists[:, 1][np.isfinite(dists[:, 1]) & (dists[:, 1] > 1e-6)]
    return round(float(np.median(valid)) * 1000.0, 2) if valid.size else 0.0


def warmup_cuda_superres() -> None:
    """Pre-initialize PyTorch CUDA & cuSOLVER linear algebra kernels at backend startup."""
    try:
        import torch

        if torch.cuda.is_available():
            dev = torch.device("cuda")
            with torch.no_grad():
                torch.linalg.eigh(torch.eye(3, device=dev, dtype=torch.float32)[None].expand(4, 3, 3).contiguous())
                torch.linalg.solve(torch.eye(6, device=dev, dtype=torch.float32)[None].expand(4, 6, 6).contiguous(), torch.ones((4, 6, 1), device=dev, dtype=torch.float32))
                torch.cuda.synchronize()
    except Exception:
        pass


def _run_tangent_torch(
    pos: np.ndarray, rgb_f: np.ndarray, intensity: np.ndarray, labels: np.ndarray,
    seed_idx: np.ndarray, nn_idx: np.ndarray, nn_dist: np.ndarray,
    per_seed: int, max_gap_m: float, mode: str, edge_preserve: float, device_str: str,
):
    """Batched PyTorch tangent-plane quadratic MLS & bilateral edge-aware super-resolution."""
    import torch

    dev, is_sr = torch.device(device_str), (mode == "superres")
    pos_t = torch.from_numpy(pos).to(dev, dtype=torch.float32)
    rgb_t = torch.from_numpy(rgb_f).to(dev, dtype=torch.float32)
    int_t = torch.from_numpy(intensity).to(dev, dtype=torch.float32)
    lbl_t = torch.from_numpy(labels.astype(np.int64)).to(dev)

    r0, dr = (0.38, 0.24) if is_sr else (0.40, 0.22)
    angles = torch.tensor([j * _GOLDEN_ANGLE for j in range(per_seed)], device=dev, dtype=torch.float32)[None]
    r_frac = torch.tensor([r0 + dr * ((j + 0.5) / max(per_seed, 1)) for j in range(per_seed)], device=dev, dtype=torch.float32)[None]
    cos_a, sin_a = torch.cos(angles), torch.sin(angles)
    eye3, eye6 = torch.eye(3, device=dev, dtype=torch.float32)[None], torch.eye(6, device=dev, dtype=torch.float32)[None]
    sigma_rad = max(0.03, 0.30 - 0.24 * edge_preserve)
    outs: List[List[np.ndarray]] = [[], [], [], [], []]

    with torch.no_grad():
        for start in range(0, int(seed_idx.shape[0]), 16_384):
            end = min(int(seed_idx.shape[0]), start + 16_384)
            s_idx = torch.from_numpy(seed_idx[start:end]).to(dev, dtype=torch.long)
            b_nn = torch.from_numpy(nn_idx[start:end].astype(np.int64)).to(dev, dtype=torch.long)
            b_dist = torch.from_numpy(nn_dist[start:end].astype(np.float32)).to(dev)

            valid = (b_dist[:, 1] if b_dist.shape[1] > 1 else b_dist[:, 0]) <= max_gap_m
            if not torch.any(valid):
                continue
            s_idx, b_nn, b_dist = s_idx[valid], b_nn[valid], b_dist[valid]
            B, k = b_nn.shape
            p0 = pos_t[s_idx]
            rel = pos_t[b_nn] - p0[:, None, :]
            h = torch.clamp(torch.median(b_dist[:, 1:min(5, k)], dim=1).values if k > 1 else b_dist[:, 0], min=1e-4, max=max(1e-4, max_gap_m * 0.55))

            cov_scale = 1.25 if is_sr else 1.1
            w_cov = torch.exp(-(b_dist * b_dist) / (2.0 * (cov_scale * h[:, None]) ** 2))
            cov = torch.nan_to_num(torch.einsum("bk,bki,bkj->bij", w_cov, rel, rel), nan=0.0, posinf=0.0, neginf=0.0) + eye3 * 1e-8
            eigvals, eigvecs = torch.linalg.eigh(cov)
            eigvals = torch.clamp(eigvals, min=0.0)
            n_vec, v_vec, u_vec = eigvecs[:, :, 0], eigvecs[:, :, 1], eigvecs[:, :, 2]
            sigma = torch.clamp(eigvals[:, 0] / eigvals.sum(dim=1).clamp(min=1e-9), 0.0, 1.0)

            un, vn, wn = torch.einsum("bki,bi->bk", rel, u_vec), torch.einsum("bki,bi->bk", rel, v_vec), torch.einsum("bki,bi->bk", rel, n_vec)
            rgb_n, int_n, lbl_n = rgb_t[b_nn], int_t[b_nn], lbl_t[b_nn]
            scale = h[:, None]
            cu, cv = r_frac * scale * cos_a, r_frac * scale * sin_a

            if is_sr:
                sigma_z = torch.clamp(h * (0.45 - 0.30 * edge_preserve), min=0.002)
                d_rad2 = ((rgb_n - rgb_n[:, 0:1, :]) ** 2).mean(dim=-1) + 0.5 * (int_n - int_n[:, 0:1]) ** 2
                w_norm, w_rad = torch.exp(-(wn * wn) / (2.0 * sigma_z[:, None] ** 2)), torch.exp(-d_rad2 / (2.0 * (sigma_rad ** 2)))
                w_seed = w_cov * w_norm * w_rad + 1e-6

                min_uv2, min_k = torch.min((un[:, None, :] - cu[:, :, None]) ** 2 + (vn[:, None, :] - cv[:, :, None]) ** 2, dim=-1)
                dist_near = torch.sqrt(min_uv2.clamp(min=1e-12))
                min_sep = 0.28 * scale
                push = torch.where(dist_near < min_sep, (min_sep - dist_near) / dist_near.clamp(min=1e-6), torch.zeros_like(dist_near))
                cu, cv = cu + (cu - torch.gather(un, 1, min_k)) * push, cv + (cv - torch.gather(vn, 1, min_k)) * push

                d_uv2 = (un[:, None, :] - cu[:, :, None]) ** 2 + (vn[:, None, :] - cv[:, :, None]) ** 2
                w_spatial = torch.exp(-d_uv2 / (2.0 * (0.65 * h[:, None, None]) ** 2))
                w_joint = w_spatial * w_norm[:, None, :] * w_rad[:, None, :]
                w_sum = w_joint.sum(dim=-1, keepdim=True)
                if torch.any(low_w := (w_sum < 1e-7)):
                    w_joint = torch.where(low_w, w_spatial + 1e-6, w_joint)
                    w_sum = w_joint.sum(dim=-1, keepdim=True)
                w_normed = w_joint / w_sum.clamp(min=1e-8)
            else:
                w_seed = w_cov + 1e-6
                d_uv2 = (un[:, None, :] - cu[:, :, None]) ** 2 + (vn[:, None, :] - cv[:, :, None]) ** 2
                w_cand = torch.exp(-d_uv2 / (2.0 * (0.7 * h[:, None, None]) ** 2)) + 1e-6
                w_normed = w_cand / w_cand.sum(dim=-1, keepdim=True).clamp(min=1e-8)

            us, vs = un / scale, vn / scale
            Phi = torch.stack([torch.ones_like(us), us, vs, us * us, us * vs, vs * vs], dim=-1)
            Phi_w = Phi * w_seed[:, :, None]
            try:
                coeffs = torch.linalg.solve(torch.einsum("bki,bkj->bij", Phi_w, Phi) + eye6 * 1e-3, torch.einsum("bki,bk->bi", Phi_w, wn).unsqueeze(-1)).squeeze(-1)
            except RuntimeError:
                coeffs = torch.zeros((B, 6), device=dev, dtype=torch.float32)
                coeffs[:, 0] = (w_seed * wn).sum(dim=1) / w_seed.sum(dim=1).clamp(min=1e-6)
            if torch.any(bad := ~torch.isfinite(coeffs).all(dim=1)):
                coeffs[bad] = 0.0
                coeffs[bad, 0] = (w_seed[bad] * wn[bad]).sum(dim=1) / w_seed[bad].sum(dim=1).clamp(min=1e-6)

            qus, qvs = cu / scale, cv / scale
            wn_min, wn_max = wn.min(dim=1, keepdim=True).values, wn.max(dim=1, keepdim=True).values
            dz_quad = torch.clamp(coeffs[:, 0:1] + coeffs[:, 1:2] * qus + coeffs[:, 2:3] * qvs + coeffs[:, 3:4] * (qus * qus) + coeffs[:, 4:5] * (qus * qvs) + coeffs[:, 5:6] * (qvs * qvs), wn_min, wn_max)
            if is_sr:
                dz_bilat = (w_normed * wn[:, None, :]).sum(dim=-1)
                dz_hat = torch.clamp(dz_bilat + (dz_quad - dz_bilat) * (torch.exp(-6.0 * sigma * edge_preserve)[:, None] * 0.65), wn_min, wn_max)
            else:
                dz_hat = dz_quad

            cand_pos = p0[:, None, :] + cu[:, :, None] * u_vec[:, None, :] + cv[:, :, None] * v_vec[:, None, :] + dz_hat[:, :, None] * n_vec[:, None, :]
            rgb_i, int_i = torch.einsum("bmk,bkc->bmc", w_normed, rgb_n), torch.einsum("bmk,bk->bm", w_normed, int_n)
            if is_sr:
                rgb_i = torch.clamp(rgb_i + (0.12 * edge_preserve) * (rgb_i - rgb_n.mean(dim=1, keepdim=True)), 0.0, 1.0)
                int_i = torch.clamp(int_i + (0.12 * edge_preserve) * (int_i - int_n.mean(dim=1, keepdim=True)), 0.0, 1.0)
            cand_lbl = torch.gather(lbl_n, 1, torch.argmax(w_normed, dim=-1))
            r_dist = torch.sqrt(cu * cu + cv * cv + dz_hat * dz_hat)
            cand_conf = torch.clamp((0.40 + 0.45 * torch.exp(-r_dist / scale) * (1.0 - 0.4 * sigma[:, None])) if is_sr else (0.45 + 0.35 * torch.exp(-r_dist / scale)), 0.40, 0.85)

            for idx_o, arr in enumerate((cand_pos.reshape(-1, 3), (rgb_i.reshape(-1, 3) * 255.0).round().to(torch.uint8), int_i.reshape(-1), cand_lbl.reshape(-1).to(torch.uint8), cand_conf.reshape(-1))):
                outs[idx_o].append(arr.cpu().numpy())

    return _empty_synth() if not outs[0] else (np.vstack(outs[0]).astype(np.float32), np.vstack(outs[1]).astype(np.uint8), np.concatenate(outs[2]).astype(np.float32), np.concatenate(outs[3]).astype(np.uint8), np.concatenate(outs[4]).astype(np.float32))


def _run_idw_numpy(pos: np.ndarray, rgb_f: np.ndarray, intensity: np.ndarray, labels: np.ndarray, seed_idx: np.ndarray, nn_idx: np.ndarray, nn_dist: np.ndarray, per_seed: int, max_gap_m: float):
    B, k = nn_idx.shape
    if k < 2:
        return _empty_synth()
    p0, p_n, cand_l, valid_l = pos[seed_idx], pos[nn_idx], [], []
    for m in range(per_seed):
        c1 = 1 + (m % (k - 1))
        t = 0.38 + 0.27 * ((m // (k - 1)) % 3) * 0.5
        ok = (nn_dist[:, c1] > 1e-6) & (nn_dist[:, c1] <= max_gap_m)
        pt = p0 * (1.0 - t) + p_n[:, c1, :] * t
        if m >= (k - 1):
            c2 = 1 + ((m + 1) % (k - 1))
            pt, ok = 0.55 * p0 + 0.25 * p_n[:, c1, :] + 0.20 * p_n[:, c2, :], ok & (nn_dist[:, c2] <= max_gap_m)
        cand_l.append(pt)
        valid_l.append(ok)
    cand_pos, fm = np.stack(cand_l, axis=1), np.stack(valid_l, axis=1).reshape(-1)
    if not np.any(fm):
        return _empty_synth()
    d2 = np.sum((p_n[:, None, :, :] - cand_pos[:, :, None, :]) ** 2, axis=-1)
    w = 1.0 / (d2 + 1e-6)
    w_n = w / np.maximum(w.sum(axis=-1, keepdims=True), 1e-8)
    cand_pos[:, :, 2] = (w_n * p_n[:, None, :, 2]).sum(axis=-1)
    cand_conf = np.clip(0.40 + 0.35 * np.exp(-np.sqrt(np.min(d2, axis=-1)) / max(max_gap_m * 0.4, 1e-3)), 0.40, 0.75)
    return _pack_synth(cand_pos.reshape(-1, 3)[fm], np.einsum("bmk,bkc->bmc", w_n, rgb_f[nn_idx]).reshape(-1, 3)[fm], np.einsum("bmk,bk->bm", w_n, intensity[nn_idx]).reshape(-1)[fm], labels[nn_idx][np.arange(B)[:, None], np.argmax(w_n, axis=-1)].reshape(-1)[fm], cand_conf.reshape(-1)[fm])


def _run_barycentric_delaunay(pos: np.ndarray, rgb_f: np.ndarray, intensity: np.ndarray, labels: np.ndarray, factor: int, max_gap_m: float, max_synth: int):
    if pos.shape[0] < 4 or max_synth <= 0:
        return None
    try:
        simplices = Delaunay(pos[:, :2].astype(np.float64)).simplices
    except Exception:
        return None
    if simplices.shape[0] == 0:
        return None
    p0, p1, p2 = pos[simplices[:, 0]], pos[simplices[:, 1]], pos[simplices[:, 2]]
    max_e = np.maximum(np.hypot(p1[:, 0] - p0[:, 0], p1[:, 1] - p0[:, 1]), np.maximum(np.hypot(p2[:, 0] - p1[:, 0], p2[:, 1] - p1[:, 1]), np.hypot(p0[:, 0] - p2[:, 0], p0[:, 1] - p2[:, 1])))
    z_vals = np.stack([p0[:, 2], p1[:, 2], p2[:, 2]], axis=1)
    simplices = simplices[(max_e <= max_gap_m) & ((z_vals.max(axis=1) - z_vals.min(axis=1)) <= max_gap_m * 1.5)]
    if simplices.shape[0] == 0:
        return None
    bary = _BARY_STENCILS[2 if factor <= 2 else (4 if factor <= 4 else 8)]
    max_tris = max(1, max_synth // bary.shape[0])
    if simplices.shape[0] > max_tris:
        simplices = simplices[np.linspace(0, simplices.shape[0] - 1, num=max_tris, dtype=np.int64)]
    conf_st = np.clip(0.50 + (np.max(bary, axis=1) - 1.0 / 3.0) * 1.05, 0.50, 0.78).astype(np.float32)
    return _pack_synth(
        np.einsum("mc,tci->tmi", bary, pos[simplices]).reshape(-1, 3)[:max_synth],
        np.einsum("mc,tci->tmi", bary, rgb_f[simplices]).reshape(-1, 3)[:max_synth],
        np.einsum("mc,tc->tm", bary, intensity[simplices]).reshape(-1)[:max_synth],
        labels[simplices][:, np.argmax(bary, axis=1)].reshape(-1)[:max_synth],
        np.tile(conf_st, simplices.shape[0])[:max_synth],
    )


def interpolate_pointcloud_arrays(
    pos: np.ndarray, rgb: np.ndarray, intensity: np.ndarray, labels: np.ndarray,
    method: str = "superres", factor: int = 4, max_gap_m: float = 0.12,
    edge_preserve: float = 0.75, max_output_points: int = 2_500_000, cache_tag: Optional[str] = None,
) -> Tuple[bytes, Dict[str, Any]]:
    """Densify/super-resolve ROI point cloud arrays while preserving original returns verbatim."""
    m = (method or "superres").lower().strip()
    if m not in VALID_INTERP_METHODS:
        raise ValueError(f"Unsupported interpolation method '{method}'. Expected one of {VALID_INTERP_METHODS}.")
    factor_c, max_gap_c, edge_c, max_out_c = max(2, min(8, int(factor))), max(0.01, min(2.0, float(max_gap_m))), max(0.0, min(1.0, float(edge_preserve))), max(100, int(max_output_points))
    cache_key = (cache_tag, m, factor_c, round(max_gap_c, 3), round(edge_c, 2), max_out_c) if cache_tag else None
    if cache_key is not None:
        with _INTERP_CACHE_LOCK:
            if (hit := _INTERP_CACHE.get(cache_key)) is not None:
                _INTERP_CACHE.move_to_end(cache_key)
                return hit[0], {**hit[1], "cached": True, "duration_sec": 0.001}

    t0 = time.perf_counter()
    pos_c, rgb_c, int_c, lbl_c = np.ascontiguousarray(pos, np.float32), np.ascontiguousarray(rgb, np.uint8), np.ascontiguousarray(intensity, np.float32), np.ascontiguousarray(labels, np.uint8)
    n, orig_conf, spacing_before_mm = int(pos_c.shape[0]), np.ones(int(pos_c.shape[0]), np.float32), _estimate_mean_spacing_mm(pos_c)
    max_synth, per_seed, rgb_f, engine, synth = max(0, max_out_c - n), factor_c - 1, rgb_c.astype(np.float32) / 255.0, "cpu", _empty_synth()
    seed_idx = np.empty(0, np.int64) if (n < 16 or n >= max_out_c or per_seed <= 0 or max_synth <= 0) else (np.arange(n, dtype=np.int64) if n <= max(1, max_synth // per_seed) else np.linspace(0, n - 1, num=max(1, max_synth // per_seed), dtype=np.int64))

    if m == "barycentric" and seed_idx.size > 0:
        synth = _run_barycentric_delaunay(pos_c, rgb_f, int_c, lbl_c, factor_c, max_gap_c, max_synth) or synth
    if m != "barycentric" or synth[0].shape[0] == 0:
        if seed_idx.size > 0:
            k = min(12 if m == "superres" else (10 if m == "mls" else 6), n)
            nn_dist, nn_idx = cKDTree(pos_c).query(pos_c[seed_idx], k=k, workers=-1)
            if k == 1:
                nn_dist, nn_idx = nn_dist[:, None], nn_idx[:, None]
            if m in ("superres", "mls"):
                import torch
                use_cuda = m == "superres" and torch.cuda.is_available()
                try:
                    synth = _run_tangent_torch(pos_c, rgb_f, int_c, lbl_c, seed_idx, nn_idx, nn_dist, per_seed, max_gap_c, m, edge_c, "cuda" if use_cuda else "cpu")
                    engine = "cuda" if use_cuda else "cpu"
                except RuntimeError:
                    if use_cuda:
                        torch.cuda.empty_cache()
                    synth = _run_tangent_torch(pos_c, rgb_f, int_c, lbl_c, seed_idx, nn_idx, nn_dist, per_seed, max_gap_c, m, edge_c, "cpu")
            else:
                synth = _run_idw_numpy(pos_c, rgb_f, int_c, lbl_c, seed_idx, nn_idx, nn_dist, per_seed, max_gap_c)

    s_pos, s_rgb, s_int, s_lbl, s_conf = [arr[:max_synth] for arr in synth]
    synth_count = int(s_pos.shape[0])
    out_pos, out_rgb, out_int, out_lbl, out_conf = (
        (np.vstack([pos_c, s_pos]).astype(np.float32), np.vstack([rgb_c, s_rgb]).astype(np.uint8), np.concatenate([int_c, s_int]).astype(np.float32), np.concatenate([lbl_c, s_lbl]).astype(np.uint8), np.concatenate([orig_conf, s_conf]).astype(np.float32))
        if synth_count > 0 else (pos_c, rgb_c, int_c, lbl_c, orig_conf)
    )
    total_count = int(out_pos.shape[0])
    spacing_after_mm = _estimate_mean_spacing_mm(out_pos) if synth_count > 0 else spacing_before_mm
    meta = {
        "method": m, "engine": engine, "original_count": n, "synthesized_count": synth_count, "point_count": total_count,
        "factor": factor_c, "effective_factor": round(total_count / max(n, 1), 2),
        "spacing_before_mm": spacing_before_mm, "spacing_after_mm": spacing_after_mm,
        "duration_sec": round(time.perf_counter() - t0, 3), "cached": False,
    }
    blob = encode_binary_pointcloud(out_pos, out_rgb, out_int, out_lbl, conf=out_conf)
    if cache_key is not None:
        with _INTERP_CACHE_LOCK:
            _INTERP_CACHE[cache_key] = (blob, meta)
            _INTERP_CACHE.move_to_end(cache_key)
            while len(_INTERP_CACHE) > 6:
                _INTERP_CACHE.popitem(last=False)
    return blob, meta

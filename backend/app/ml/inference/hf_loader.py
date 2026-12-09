"""Dynamic Hugging Face point-cloud segmentation loader & GPU inference runner (torch-pointcloud)."""

from __future__ import annotations

import importlib.util
import re
import time
from typing import Any, Callable, Dict, List, Optional, Tuple
from urllib.parse import urlparse

import httpx
import numpy as np
from scipy.ndimage import binary_dilation, binary_erosion, distance_transform_edt, grey_opening, maximum_filter, median_filter, minimum_filter

from app.core.classes import NUM_CLASSES

HF_RECOMMENDED_CATALOG: List[Dict[str, Any]] = [
    {"repo_id": "torch-pointcloud/kpfcnn.toronto3d.open3d", "model_name": "kpfcnn.toronto3d.open3d", "label": "Toronto-3D KP-FCNN", "dataset": "toronto3d", "miou": 0.6277, "oa": 0.9411, "notes": "Mobile LiDAR urban roadway (8 classes, XYZ-only, MIT)"},
    {"repo_id": "torch-pointcloud/randlanet.toronto3d.open3d", "model_name": "randlanet.toronto3d.open3d", "label": "Toronto-3D RandLA-Net", "dataset": "toronto3d", "miou": 0.777, "oa": 0.930, "notes": "Fast mobile LiDAR roadway segmentation (8 classes, MIT)"},
    {"repo_id": "torch-pointcloud/kpfcnn-deform.parislille3d.open3d", "model_name": "kpfcnn-deform.parislille3d.open3d", "label": "Paris-Lille-3D KP-FCNN", "dataset": "parislille3d", "miou": 0.767, "oa": 0.994, "notes": "Urban street MLS (Ground, Building, Pole, Car, Natural)"},
    {"repo_id": "torch-pointcloud/kpfcnn.semantickitti.open3d", "model_name": "kpfcnn.semantickitti.open3d", "label": "SemanticKITTI KP-FCNN", "dataset": "semantickitti", "miou": 0.588, "oa": 0.900, "notes": "19 urban classes incl. Road, Sidewalk, Pole, Traffic Sign"},
]

_UNSUPPORTED_NATIVE_PREFIXES = {"spvcnn": "torchsparse", "minkunet": "MinkowskiEngine/spconv", "cylinder3d": "spconv", "octformer": "ocnn", "ptv3": "spconv/flash_attn", "concerto": "spconv/flash_attn", "lion": "mamba_ssm/spconv"}
_SYNONYM_GROUPS: Dict[int, Tuple[str, ...]] = {
    1: ("ground", "terrain", "floor", "bare_ground", "soil"),
    2: ("road", "road_markings", "road_marking", "lane_marking", "lane_markings", "parking", "other_ground"),
    3: ("curb", "kerb", "curb_edge"),
    4: ("sidewalk", "pavement", "walkway", "footpath"),
    5: ("building", "buildings", "wall", "ceiling", "roof", "beam", "column", "window", "door", "structure", "other_structure", "facade", "man_made", "manmade", "bridge"),
    6: ("natural", "vegetation", "tree", "trees", "trunk", "bush", "grass", "foliage", "plant", "low_vegetation", "high_vegetation"),
    7: ("pole", "poles", "bollard", "lamp", "street_light", "streetlight", "utility_pole", "post"),
    8: ("utility_line", "utility_lines", "wire", "wires", "powerline", "overhead_wire", "cable", "catenary"),
    9: ("traffic_sign", "traffic_signs", "sign", "signs", "traffic_light"),
    10: ("car", "cars", "vehicle", "vehicles", "truck", "bus", "bicycle", "motorcycle", "other_vehicle", "bicyclist", "motorcyclist", "bicycle_rider", "moving_car", "moving_truck", "moving_bus", "moving_other_vehicle"),
}
_CLASS_LUT: Dict[str, int] = {syn: cid for cid, syns in _SYNONYM_GROUPS.items() for syn in syns}
_HF_MODEL_CACHE: Dict[str, Tuple[Any, Dict[str, Any]]] = {}

is_torch_pointcloud_available = lambda: importlib.util.find_spec("torch_pointcloud") is not None
_norm_label = lambda name: re.sub(r"[^a-z0-9]+", "_", name.strip().lower()).strip("_")


def parse_hf_model_ref(raw: str) -> Tuple[str, str]:
    """Normalize a Hugging Face URL, hf:// URI, org/repo, or bare torch-pointcloud model name."""
    if not (text := (raw or "").strip()):
        raise ValueError("Please enter a Hugging Face URL or model repository ID.")
    for pfx in ("hf://", "hf:"):
        if text.startswith(pfx):
            text = text[len(pfx) :]
            break
    if text.startswith(("http://", "https://")):
        if "huggingface.co" not in ((parsed := urlparse(text)).netloc or "").lower():
            raise ValueError(f"Expected a huggingface.co URL or repo ID, got host '{parsed.netloc}'.")
        text = parsed.path
    else:
        text = text.split("?", 1)[0].split("#", 1)[0]
    parts = [p for p in text.strip("/").split("/") if p]
    for marker in ("tree", "blob", "resolve", "raw", "discussions", "commits"):
        if marker in parts:
            parts = parts[: parts.index(marker)]
    if len(parts) == 1:
        return f"torch-pointcloud/{parts[0]}", parts[0]
    if len(parts) >= 2:
        return f"{parts[0]}/{parts[1]}", parts[1]
    raise ValueError(f"Could not parse Hugging Face model reference: '{raw}'")


def build_class_mapping(source_classes: List[str]) -> Dict[str, int]:
    """Map source dataset class names onto SurvAI's 11 surveying classes (0..10)."""
    return {cls_name: _CLASS_LUT.get(_norm_label(cls_name), 0) for cls_name in source_classes}


def _norm_metric_01(val: Any) -> Optional[float]:
    try:
        f = float(val) if val is not None else None
        return round(float(np.clip(f / 100.0 if f > 1.0 else f, 0.0, 1.0)), 4) if f is not None else None
    except (TypeError, ValueError):
        return None


def inspect_hf_model(raw: str) -> Dict[str, Any]:
    """Validate and inspect a Hugging Face point-cloud semantic segmentation checkpoint."""
    if not is_torch_pointcloud_available():
        raise ValueError("The 'torch-pointcloud' package is not installed in the backend environment.")
    import torch_pointcloud as tp

    repo_id, model_name = parse_hf_model_ref(raw)
    arch_prefix = model_name.split(".", 1)[0].lower()
    for bad_pfx, pkg in _UNSUPPORTED_NATIVE_PREFIXES.items():
        if arch_prefix.startswith(bad_pfx) and importlib.util.find_spec(pkg.split("/")[0].lower()) is None:
            raise ValueError(f"Model '{model_name}' requires native sparse-conv dependency '{pkg}', which is not installed on Windows. Supported ready-to-run architectures here are kpfcnn*, randlanet*, pointnet2*, and dgcnn*.")

    reg_seg = set(tp.list_models(task="semantic-segmentation"))
    info: Optional[Dict[str, Any]] = tp.model_info(model_name, task="semantic-segmentation") if model_name in reg_seg else None
    if info is None:
        for t in ("classification", "part-segmentation", "detection", "pretraining"):
            if model_name in set(tp.list_models(task=t)):
                raise ValueError(f"Model '{model_name}' has task '{t}', not 'semantic-segmentation'.")

    hf_cfg: Dict[str, Any] = {}
    try:
        resp = httpx.get(f"https://huggingface.co/{repo_id}/raw/main/config.json", timeout=15.0, follow_redirects=True)
        if resp.status_code == 200:
            hf_cfg = resp.json()
        elif info is None:
            raise ValueError(f"Hugging Face repo '{repo_id}' was not found or has no config.json (HTTP {resp.status_code}).")
    except httpx.HTTPError as exc:
        if info is None:
            raise ValueError(f"Failed to fetch Hugging Face config for '{repo_id}': {exc}") from exc

    if info is None:
        if (task := hf_cfg.get("task", "")) and task != "semantic-segmentation":
            raise ValueError(f"Hugging Face model '{repo_id}' is for task '{task}', not 'semantic-segmentation'.")
        if (cfg_name := hf_cfg.get("name", "")) and cfg_name in reg_seg:
            model_name, info = cfg_name, tp.model_info(cfg_name, task="semantic-segmentation")
        else:
            raise ValueError(f"Model '{repo_id}' (library='{hf_cfg.get('library_name') or 'unknown'}') is not registered in torch-pointcloud semantic-segmentation.")

    wmeta = info.get("weights") or {}
    source_classes = [str(c) for c in (hf_cfg.get("classes") or wmeta.get("classes") or [])] or [f"class_{i}" for i in range(int((hf_cfg.get("hparams") or {}).get("num_classes") or 8))]
    dataset, raw_m = str(hf_cfg.get("dataset") or wmeta.get("dataset") or "pointcloud"), (hf_cfg.get("metrics") or wmeta.get("metrics") or {})
    class_mapping = build_class_mapping(source_classes)
    mapped = set(class_mapping.values())
    return {
        "source": "huggingface", "hf_repo_id": repo_id, "hf_model_name": model_name, "architecture": arch_prefix, "dataset": dataset,
        "display_name": f"{dataset.replace('toronto3d', 'Toronto-3D').replace('parislille3d', 'Paris-Lille-3D').replace('semantickitti', 'SemanticKITTI')} {arch_prefix.upper().replace('KPFCNN', 'KP-FCNN').replace('RANDLANET', 'RandLA-Net')} (HF)",
        "source_classes": source_classes, "class_mapping": class_mapping, "refine_ground_surfaces": bool(mapped & {1, 2}) and not bool(mapped & {3, 4}),
        "sphere_radius": 8.0 if arch_prefix.startswith("randlanet") else 4.0, "num_votes": 1.5,
        "metrics": {"miou": _norm_metric_01(raw_m.get("mIoU") or raw_m.get("miou")) or 0.0, "overall_acc": _norm_metric_01(raw_m.get("OA") or raw_m.get("oa") or raw_m.get("overall_acc")) or 0.0},
        "hf_url": f"https://huggingface.co/{repo_id}",
    }


def _refine_ground_surfaces(positions: np.ndarray, rgb: np.ndarray, intensity: np.ndarray, preds: np.ndarray, raw_src_preds: np.ndarray, source_classes: List[str]) -> np.ndarray:
    """Split neural Ground/Road predictions into Road Surface (2), Curb (3), Sidewalk (4), and Ground (1)."""
    g_idx = np.where((preds == 1) | (preds == 2))[0]
    if g_idx.size < 200:
        return preds
    out, g_pos, g_int, g_rgb = preds.copy(), positions[g_idx], intensity[g_idx], rgb[g_idx].astype(np.float32)
    cell, x0, y0 = 0.30, float(g_pos[:, 0].min()), float(g_pos[:, 1].min())
    gx, gy = np.floor((g_pos[:, 0] - x0) / cell).astype(np.int32), np.floor((g_pos[:, 1] - y0) / cell).astype(np.int32)
    nx, ny = int(gx.max()) + 1, int(gy.max()) + 1
    if nx * ny > 1_400_000:
        cell = max(cell, float(np.sqrt((nx * ny * cell * cell) / 1_000_000.0)))
        gx, gy = np.floor((g_pos[:, 0] - x0) / cell).astype(np.int32), np.floor((g_pos[:, 1] - y0) / cell).astype(np.int32)
        nx, ny = int(gx.max()) + 1, int(gy.max()) + 1

    z_min, z_max = np.full((nx, ny), np.inf, np.float32), np.full((nx, ny), -np.inf, np.float32)
    np.minimum.at(z_min, (gx, gy), g_pos[:, 2]); np.maximum.at(z_max, (gx, gy), g_pos[:, 2])
    valid = np.isfinite(z_min)
    if not np.all(valid):
        edt_d, near = distance_transform_edt(~valid, return_distances=True, return_indices=True)
        dtm, valid_fill = z_min[near[0], near[1]], valid | (edt_d <= 2.0)
    else:
        dtm, valid_fill = z_min.copy(), valid.copy()

    dtm = median_filter(grey_opening(dtm, size=5), size=3)
    hag, local_dz = g_pos[:, 2] - dtm[gx, gy], z_max[gx, gy] - z_min[gx, gy]
    m_ids = [i for i, c in enumerate(source_classes) if _norm_label(c) in ("road_markings", "road_marking", "lane_marking")]
    is_mk = np.isin(raw_src_preds[g_idx], m_ids) if m_ids else np.zeros(g_idx.size, dtype=bool)
    is_green = (g_rgb[:, 1] > g_rgb[:, 0] * 1.07 + 5.0) & (g_rgb[:, 1] > g_rgb[:, 2] * 1.07 + 5.0)
    ip55, ip65 = float(np.percentile(g_int, 55)), float(np.percentile(g_int, 65))

    road_seed = (hag < 0.10) & (local_dz < 0.12) & (~is_green) & (is_mk | (g_int <= ip65))
    road_grid = np.zeros((nx, ny), dtype=bool)
    road_grid[gx[road_seed], gy[road_seed]] = True
    if np.any(is_mk):
        mk_g = np.zeros((nx, ny), dtype=bool)
        mk_g[gx[is_mk], gy[is_mk]] = True
        road_grid |= binary_dilation(mk_g, iterations=max(2, int(round(3.0 / cell)))) & valid

    near_road = binary_dilation(road_grid, iterations=max(2, int(round(1.2 / cell))))
    near_road_w = binary_dilation(road_grid, iterations=max(4, int(round(3.5 / cell))))
    road_int = binary_erosion(road_grid, iterations=max(2, int(round(0.9 / cell))))
    z_hi_s, z_lo_s = np.where(valid_fill, z_max, dtm), np.where(valid_fill, z_min, dtm)
    nstep3, nstep5 = maximum_filter(z_hi_s, size=3) - minimum_filter(z_lo_s, size=3), maximum_filter(z_hi_s, size=5) - minimum_filter(z_lo_s, size=5)

    g_lbl = np.ones(g_idx.size, dtype=np.uint8)
    is_road = road_grid[gx, gy] & (hag < 0.12) & (~is_green)
    is_curb = near_road[gx, gy] & (~road_int[gx, gy]) & (~is_mk) & (~is_green) & (hag >= 0.04) & (hag <= 0.34) & (nstep3[gx, gy] >= 0.08) & (nstep3[gx, gy] <= 0.32) & (nstep5[gx, gy] <= 0.48)
    is_swlk = near_road_w[gx, gy] & (~is_road) & (~is_curb) & (~is_green) & (hag >= 0.07) & (hag <= 0.35) & (local_dz < 0.12) & (g_int >= ip55 * 0.85)
    g_lbl[is_road | is_mk], g_lbl[is_curb], g_lbl[is_swlk] = 2, 3, 4
    out[g_idx] = g_lbl
    return out


def _run_spatial_halo_tiles(model: Any, pos_vox: Any, x_vox: Any, device: str, cuda_ok: bool, tile_core: float = 14.0, halo: float = 1.5, max_tile_pts: int = 36_000, max_batch_tiles: int = 4, emit: Optional[Callable[[float, str, Optional[str], Optional[float]], None]] = None, x_min: float = 0.0, x_max: float = 1.0, device_label: str = "GPU"):
    import torch
    import torch.nn.functional as F
    from scipy.spatial import cKDTree

    n_vox, pos_np = int(pos_vox.shape[0]), pos_vox.detach().cpu().numpy()
    tiles, deferred_core = [], []

    def _collect(pool_idx: np.ndarray, core_mask: np.ndarray, halo_m: float) -> None:
        core_pts = pos_np[pool_idx[core_mask], :2]
        if core_pts.shape[0] == 0:
            return
        (bx0, by0), (bx1, by1), p_xy = core_pts.min(0), core_pts.max(0), pos_np[pool_idx, :2]
        in_h = (p_xy[:, 0] >= bx0 - halo_m) & (p_xy[:, 0] <= bx1 + halo_m) & (p_xy[:, 1] >= by0 - halo_m) & (p_xy[:, 1] <= by1 + halo_m)
        if int(np.sum(in_h)) < 128 and halo_m < 8.0:
            in_h = (p_xy[:, 0] >= bx0 - 8.0) & (p_xy[:, 0] <= bx1 + 8.0) & (p_xy[:, 1] >= by0 - 8.0) & (p_xy[:, 1] <= by1 + 8.0)
        h_idx, h_core = pool_idx[in_h], core_mask[in_h]
        if h_idx.shape[0] > max_tile_pts and max(float(bx1 - bx0), float(by1 - by0)) >= 3.0:
            axis = 0 if (bx1 - bx0) >= (by1 - by0) else 1
            lc = h_core & (pos_np[h_idx, axis] < 0.5 * float(bx0 + bx1 if axis == 0 else by0 + by1))
            if np.any(lc) and np.any(h_core & (~lc)):
                _collect(h_idx, lc, halo_m); _collect(h_idx, h_core & (~lc), halo_m)
                return
        if h_idx.shape[0] < 32:
            deferred_core.append(h_idx[h_core])
        else:
            tiles.append((h_idx, h_core))

    if 32 <= n_vox <= max_tile_pts:
        tiles.append((np.arange(n_vox, dtype=np.int64), np.ones(n_vox, dtype=bool)))
    else:
        tx, ty = np.floor((pos_np[:, 0] - float(pos_np[:, 0].min())) / tile_core).astype(np.int64), np.floor((pos_np[:, 1] - float(pos_np[:, 1].min())) / tile_core).astype(np.int64)
        ty_s = max(int(ty.max()) + 4, 4)
        keys = tx * ty_s + ty
        order = np.argsort(keys, kind="mergesort")
        uk, st, cnts = np.unique(keys[order], return_index=True, return_counts=True)
        cmap = {(int(k // ty_s), int(k % ty_s)): order[s : s + c] for k, s, c in zip(uk.tolist(), st.tolist(), cnts.tolist())}
        for (cx, cy), cidx in cmap.items():
            neighs = [cidx] + [cmap[(cx + dx, cy + dy)] for dx in (-1, 0, 1) for dy in (-1, 0, 1) if (dx or dy) and (cx + dx, cy + dy) in cmap]
            pidx = np.concatenate(neighs) if len(neighs) > 1 else cidx
            pcore = np.zeros(pidx.shape[0], dtype=bool)
            pcore[: cidx.shape[0]] = True
            _collect(pidx, pcore, halo)

    tiles.sort(key=lambda t: int(t[0].shape[0]), reverse=True)
    batches, b_cnts = [], []
    for tile in tiles:
        nt = int(tile[0].shape[0])
        if (bi := next((i for i, b in enumerate(batches) if len(b) < max_batch_tiles and b_cnts[i] + nt <= max_tile_pts), -1)) >= 0:
            batches[bi].append(tile); b_cnts[bi] += nt
        else:
            batches.append([tile]); b_cnts.append(nt)

    probs_cpu, covered, b_times, use_bf16, tot_b = None, np.zeros(n_vox, dtype=bool), [], bool(cuda_ok), max(1, len(batches))

    def _run_batch(btiles):
        nonlocal probs_cpu, use_bf16
        t0 = time.perf_counter()
        try:
            pos_p, x_p, b_p, slices, off = [], ([] if x_vox is not None else None), [], [], 0
            for bi, (hi, cm) in enumerate(btiles):
                ht, nh = torch.from_numpy(hi), int(hi.shape[0])
                pos_p.append(pos_vox[ht])
                if x_p is not None:
                    x_p.append(x_vox[ht])
                b_p.append(torch.full((nh,), bi, dtype=torch.long))
                slices.append((torch.from_numpy(np.flatnonzero(cm) + off), hi[cm]))
                off += nh
            pos_d, x_d, b_d = torch.cat(pos_p).to(device, non_blocking=cuda_ok), (torch.cat(x_p).to(device, non_blocking=cuda_ok) if x_p is not None else None), torch.cat(b_p).to(device, non_blocking=cuda_ok)
            try:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=cuda_ok and use_bf16):
                    logits = model(x_d, pos_d, b_d)
            except (RuntimeError, TypeError) as exc:
                if cuda_ok and use_bf16 and not isinstance(exc, torch.cuda.OutOfMemoryError):
                    use_bf16 = False; torch.cuda.empty_cache()
                    logits = model(x_d, pos_d, b_d)
                else:
                    raise
            if cuda_ok:
                torch.cuda.synchronize()
            b_times.append((time.perf_counter() - t0) * 1000.0)
            logits = logits.float()
            if probs_cpu is None:
                probs_cpu = torch.zeros((n_vox, int(logits.shape[1])), dtype=torch.float32)
            for cl, cg in slices:
                probs_cpu[torch.from_numpy(cg)] = F.softmax(logits[cl.to(logits.device)], dim=-1).detach().cpu()
                covered[cg] = True
        except torch.cuda.OutOfMemoryError:
            if cuda_ok:
                torch.cuda.empty_cache()
            if len(btiles) > 1:
                for s in btiles:
                    _run_batch([s])
                return
            hi, cm = btiles[0]
            if int(np.sum(cm)) >= 64:
                cpts = pos_np[hi[cm], :2]
                ax = 0 if (cpts[:, 0].max() - cpts[:, 0].min()) >= (cpts[:, 1].max() - cpts[:, 1].min()) else 1
                lm = cm & (pos_np[hi, ax] < float(np.median(cpts[:, ax])))
                if np.any(lm) and np.any(cm & (~lm)):
                    _run_batch([(hi, lm)]); _run_batch([(hi, cm & (~lm))])
                    return
            raise

    with torch.inference_mode():
        for bi, btiles in enumerate(batches):
            _run_batch(btiles)
            if emit is not None and (bi == 0 or (bi + 1) % 4 == 0 or bi + 1 == tot_b):
                log_m = f"Tile batch {bi + 1}/{tot_b} ({b_times[-1]:.1f} ms) on {device_label}" if (bi == 0 or bi + 1 == tot_b or (bi + 1) % 8 == 0) else None
                emit(min(0.68, 0.25 + 0.43 * ((bi + 1) / tot_b)), f"HF spatial tile {bi + 1}/{tot_b} ({device})", log_m, x_min + (x_max - x_min) * ((bi + 1) / tot_b))

    if probs_cpu is None:
        raise RuntimeError("Spatial halo-tiling produced no valid point batches.")
    if (deferred_core or not np.all(covered)) and (cov := np.flatnonzero(covered)).size > 0 and (uncov := np.flatnonzero(~covered)).size > 0:
        _, nn = cKDTree(pos_np[cov]).query(pos_np[uncov], k=1, workers=-1)
        probs_cpu[torch.from_numpy(uncov)] = probs_cpu[torch.from_numpy(cov[nn])]
    return probs_cpu, b_times


def run_hf_pointcloud_inference(positions: np.ndarray, rgb: np.ndarray, intensity: np.ndarray, hf_config: Dict[str, Any], on_event: Optional[Callable[[float, str, Optional[str], Optional[float]], None]] = None) -> Tuple[np.ndarray, np.ndarray, float, str]:
    """Run GPU semantic segmentation using a torch-pointcloud Hugging Face model."""
    import torch
    import torch.nn.functional as F
    import torch_pointcloud as tp
    from torch_pointcloud.utils.data import DataKeys, collate

    emit = on_event or (lambda *_: None)
    model_name, repo_id = str(hf_config["hf_model_name"]), str(hf_config.get("hf_repo_id") or f"torch-pointcloud/{hf_config['hf_model_name']}")
    source_classes, class_mapping = list(hf_config.get("source_classes") or []), dict(hf_config.get("class_mapping") or {})
    cuda_ok = torch.cuda.is_available()
    device, device_label = ("cuda" if cuda_ok else "cpu"), (torch.cuda.get_device_name(0) if cuda_ok else "CPU")
    n_pts, x_min, x_max = int(positions.shape[0]), float(positions[:, 0].min()), float(positions[:, 0].max())

    emit(0.10, "Loading Hugging Face checkpoint", f"Loading {repo_id} on {device_label} (first run downloads safetensors weights)...", x_min)
    if model_name not in _HF_MODEL_CACHE:
        _HF_MODEL_CACHE[model_name] = tp.create_model(model_name, task="semantic-segmentation", pretrained=True, return_info=True)
    model, info = _HF_MODEL_CACHE[model_name]
    model.to(device).eval()

    rgb_f32 = rgb.astype(np.float32) * (255.0 if rgb.max() <= 1.01 and rgb.max() > 0.0 else 1.0)
    sample = {DataKeys.POS: torch.from_numpy((positions - positions.min(0)).astype(np.float32)), DataKeys.COLOR: torch.from_numpy(rgb_f32), DataKeys.INTENSITY: torch.from_numpy(intensity.reshape(-1, 1).astype(np.float32)), "gps_time": torch.zeros((n_pts, 1), dtype=torch.float32), DataKeys.SEGMENT: torch.zeros((n_pts,), dtype=torch.long)}
    emit(0.18, "Voxelizing & preparing features", f"Applying {model_name} preprocessing transform...", x_min)
    data = collate([info["transform"](sample) if info.get("transform") is not None else sample])
    n_vox = int(data[DataKeys.POS].shape[0])
    emit(0.24, "Running HF neural inference", f"Prepared {n_vox:,} voxelized points (from {n_pts:,} raw pts) | 14m halo-tiling + batch packing", x_min)

    b_times: List[float] = []
    if DataKeys.INVERSE in data or model_name.startswith(("kpfcnn", "randlanet")) or n_vox > 16384:
        probs, b_times = _run_spatial_halo_tiles(model, data[DataKeys.POS], data.get(DataKeys.X), device, cuda_ok, emit=emit, x_min=x_min, x_max=x_max, device_label=device_label)
    else:
        with torch.inference_mode():
            pos_d, x_d, b_d = data[DataKeys.POS].to(device, non_blocking=cuda_ok), (data[DataKeys.X].to(device, non_blocking=cuda_ok) if DataKeys.X in data else None), (data[DataKeys.BATCH].to(device, non_blocking=cuda_ok) if DataKeys.BATCH in data else torch.zeros(n_vox, dtype=torch.long, device=device))
            t0 = time.perf_counter()
            try:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=cuda_ok):
                    logits = model(x_d, pos_d, b_d)
            except (RuntimeError, TypeError):
                logits = model(x_d, pos_d, b_d)
            if cuda_ok:
                torch.cuda.synchronize()
            b_times.append((time.perf_counter() - t0) * 1000.0)
            probs = F.softmax(logits.float(), dim=-1).detach().cpu()

    if DataKeys.INVERSE in data:
        probs = probs[data[DataKeys.INVERSE]]
    raw_conf, raw_src = probs.max(dim=1)
    raw_src_np, conf_np = raw_src.numpy().astype(np.int32), raw_conf.numpy().astype(np.float32)
    if cuda_ok:
        del data, probs, raw_conf, raw_src; torch.cuda.empty_cache()

    num_src = max(len(source_classes), int(raw_src_np.max()) + 1 if raw_src_np.size else 1)
    lut = np.zeros(num_src, dtype=np.uint8)
    for i, c in enumerate(source_classes):
        lut[i] = int(class_mapping.get(c, 0)) if 0 <= int(class_mapping.get(c, 0)) < NUM_CLASSES else 0
    preds_np = lut[np.clip(raw_src_np, 0, num_src - 1)]
    if np.any(uncov := conf_np <= 1e-6):
        preds_np[uncov], conf_np[uncov] = 0, 0.0
    if bool(hf_config.get("refine_ground_surfaces", True)):
        emit(0.70, "Refining road/curb/sidewalk", "Refining neural ground points into Road, Curb, Sidewalk, and Ground...", x_max)
        preds_np = _refine_ground_surfaces(positions, rgb, intensity, preds_np, raw_src_np, source_classes)

    ms_b = round(float(np.mean(b_times)), 2) if b_times else 0.0
    emit(0.71, "HF neural segmentation complete", f"Finished {len(b_times)} forward pass(es) (avg {ms_b:.1f} ms) via {repo_id}.", x_max)
    return preds_np, conf_np, ms_b, f"torch-pointcloud ({device})"

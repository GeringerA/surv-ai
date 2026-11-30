"""Dynamic Hugging Face point-cloud segmentation loader & GPU inference runner (torch-pointcloud)."""

from __future__ import annotations

import importlib.util
import re
import time
from typing import Any, Callable, Dict, List, Optional, Tuple
from urllib.parse import urlparse

import httpx
import numpy as np
from scipy.ndimage import (
    binary_dilation,
    binary_erosion,
    distance_transform_edt,
    grey_opening,
    maximum_filter,
    median_filter,
    minimum_filter,
)

from app.core.classes import NUM_CLASSES

HF_RECOMMENDED_CATALOG: List[Dict[str, Any]] = [
    {
        "repo_id": "torch-pointcloud/kpfcnn.toronto3d.open3d",
        "model_name": "kpfcnn.toronto3d.open3d",
        "label": "Toronto-3D KP-FCNN",
        "dataset": "toronto3d",
        "miou": 0.6277,
        "oa": 0.9411,
        "notes": "Mobile LiDAR urban roadway (8 classes, XYZ-only, MIT)",
    },
    {
        "repo_id": "torch-pointcloud/randlanet.toronto3d.open3d",
        "model_name": "randlanet.toronto3d.open3d",
        "label": "Toronto-3D RandLA-Net",
        "dataset": "toronto3d",
        "miou": 0.777,
        "oa": 0.930,
        "notes": "Fast mobile LiDAR roadway segmentation (8 classes, MIT)",
    },
    {
        "repo_id": "torch-pointcloud/kpfcnn-deform.parislille3d.open3d",
        "model_name": "kpfcnn-deform.parislille3d.open3d",
        "label": "Paris-Lille-3D KP-FCNN",
        "dataset": "parislille3d",
        "miou": 0.767,
        "oa": 0.994,
        "notes": "Urban street MLS (Ground, Building, Pole, Car, Natural)",
    },
    {
        "repo_id": "torch-pointcloud/kpfcnn.semantickitti.open3d",
        "model_name": "kpfcnn.semantickitti.open3d",
        "label": "SemanticKITTI KP-FCNN",
        "dataset": "semantickitti",
        "miou": 0.588,
        "oa": 0.900,
        "notes": "19 urban classes incl. Road, Sidewalk, Pole, Traffic Sign",
    },
]

_UNSUPPORTED_NATIVE_PREFIXES = {
    "spvcnn": "torchsparse",
    "minkunet": "MinkowskiEngine/spconv",
    "cylinder3d": "spconv",
    "octformer": "ocnn",
    "ptv3": "spconv/flash_attn",
    "concerto": "spconv/flash_attn",
    "lion": "mamba_ssm/spconv",
}

_HF_MODEL_CACHE: Dict[str, Tuple[Any, Dict[str, Any]]] = {}


def is_torch_pointcloud_available() -> bool:
    """Return whether torch_pointcloud is importable in the active Python environment."""
    return importlib.util.find_spec("torch_pointcloud") is not None


def parse_hf_model_ref(raw: str) -> Tuple[str, str]:
    """Normalize a Hugging Face URL, hf:// URI, org/repo, or bare torch-pointcloud model name."""
    text = (raw or "").strip()
    if not text:
        raise ValueError("Please enter a Hugging Face URL or model repository ID.")

    if text.startswith("hf://"):
        text = text[len("hf://") :]
    elif text.startswith("hf:"):
        text = text[len("hf:") :]

    if text.startswith("http://") or text.startswith("https://"):
        parsed = urlparse(text)
        if "huggingface.co" not in (parsed.netloc or "").lower():
            raise ValueError(f"Expected a huggingface.co URL or repo ID, got host '{parsed.netloc}'.")
        text = parsed.path
    else:
        text = text.split("?", 1)[0].split("#", 1)[0]

    parts = [p for p in text.strip("/").split("/") if p]
    for marker in ("tree", "blob", "resolve", "raw", "discussions", "commits"):
        if marker in parts:
            parts = parts[: parts.index(marker)]

    if len(parts) == 1:
        model_name = parts[0]
        return f"torch-pointcloud/{model_name}", model_name

    if len(parts) >= 2:
        org, repo = parts[0], parts[1]
        return f"{org}/{repo}", repo

    raise ValueError(f"Could not parse Hugging Face model reference: '{raw}'")


def _norm_label(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.strip().lower()).strip("_")


def build_class_mapping(source_classes: List[str]) -> Dict[str, int]:
    """Map source dataset class names onto SurvAI's 11 surveying classes (0..10)."""
    mapping: Dict[str, int] = {}
    for cls_name in source_classes:
        key = _norm_label(cls_name)
        if key in ("road", "road_markings", "road_marking", "lane_marking", "lane_markings", "parking", "other_ground"):
            target = 2  # Road Surface
        elif key in ("ground", "terrain", "floor", "bare_ground", "soil"):
            target = 1  # Ground
        elif key in ("sidewalk", "pavement", "walkway", "footpath"):
            target = 4  # Sidewalk
        elif key in ("curb", "kerb", "curb_edge"):
            target = 3  # Curb
        elif key in (
            "building",
            "buildings",
            "wall",
            "ceiling",
            "roof",
            "beam",
            "column",
            "window",
            "door",
            "structure",
            "other_structure",
            "facade",
            "man_made",
            "manmade",
            "bridge",
        ):
            target = 5  # Building
        elif key in (
            "natural",
            "vegetation",
            "tree",
            "trees",
            "trunk",
            "bush",
            "grass",
            "foliage",
            "plant",
            "low_vegetation",
            "high_vegetation",
        ):
            target = 6  # Vegetation
        elif key in ("pole", "poles", "bollard", "lamp", "street_light", "streetlight", "utility_pole", "post"):
            target = 7  # Utility Pole
        elif key in ("utility_line", "utility_lines", "wire", "wires", "powerline", "overhead_wire", "cable", "catenary"):
            target = 8  # Overhead Wire
        elif key in ("traffic_sign", "traffic_signs", "sign", "signs", "traffic_light"):
            target = 9  # Traffic Sign
        elif key in (
            "car",
            "cars",
            "vehicle",
            "vehicles",
            "truck",
            "bus",
            "bicycle",
            "motorcycle",
            "other_vehicle",
            "bicyclist",
            "motorcyclist",
            "bicycle_rider",
            "moving_car",
            "moving_truck",
            "moving_bus",
            "moving_other_vehicle",
        ):
            target = 10  # Vehicle
        else:
            target = 0  # Unclassified
        mapping[cls_name] = target
    return mapping


def _norm_metric_01(val: Any) -> Optional[float]:
    if val is None:
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    if f > 1.0:
        f /= 100.0
    return round(float(np.clip(f, 0.0, 1.0)), 4)


def inspect_hf_model(raw: str) -> Dict[str, Any]:
    """Validate and inspect a Hugging Face point-cloud semantic segmentation checkpoint."""
    if not is_torch_pointcloud_available():
        raise ValueError("The 'torch-pointcloud' package is not installed in the backend environment.")

    import torch_pointcloud as tp

    repo_id, model_name = parse_hf_model_ref(raw)
    arch_prefix = model_name.split(".", 1)[0].lower()

    for bad_prefix, needed_pkg in _UNSUPPORTED_NATIVE_PREFIXES.items():
        if arch_prefix.startswith(bad_prefix):
            if importlib.util.find_spec(needed_pkg.split("/")[0].lower()) is None:
                raise ValueError(
                    f"Model '{model_name}' requires native sparse-conv dependency '{needed_pkg}', "
                    f"which is not installed on Windows. Supported ready-to-run architectures here are "
                    f"kpfcnn*, randlanet*, pointnet2*, and dgcnn* (e.g. torch-pointcloud/kpfcnn.toronto3d.open3d)."
                )

    info: Optional[Dict[str, Any]] = None
    registered_seg = set(tp.list_models(task="semantic-segmentation"))

    if model_name in registered_seg:
        info = tp.model_info(model_name, task="semantic-segmentation")
    else:
        for other_task in ("classification", "part-segmentation", "detection", "pretraining"):
            if model_name in set(tp.list_models(task=other_task)):
                raise ValueError(
                    f"Model '{model_name}' has task '{other_task}', not 'semantic-segmentation'. "
                    f"Pick a per-point segmentation checkpoint such as 'torch-pointcloud/kpfcnn.toronto3d.open3d' "
                    f"or 'torch-pointcloud/randlanet.toronto3d.open3d'."
                )

    hf_cfg: Dict[str, Any] = {}
    try:
        resp = httpx.get(
            f"https://huggingface.co/{repo_id}/raw/main/config.json",
            timeout=15.0,
            follow_redirects=True,
        )
        if resp.status_code == 200:
            hf_cfg = resp.json()
        elif info is None:
            raise ValueError(
                f"Hugging Face repo '{repo_id}' was not found or has no config.json (HTTP {resp.status_code})."
            )
    except httpx.HTTPError as exc:
        if info is None:
            raise ValueError(f"Failed to fetch Hugging Face config for '{repo_id}': {exc}") from exc

    if info is None:
        lib = hf_cfg.get("library_name", "")
        task = hf_cfg.get("task", "")
        if task and task != "semantic-segmentation":
            raise ValueError(
                f"Hugging Face model '{repo_id}' is for task '{task}', not 'semantic-segmentation'."
            )
        cfg_name = hf_cfg.get("name", "")
        if cfg_name and cfg_name in registered_seg:
            model_name = cfg_name
            info = tp.model_info(model_name, task="semantic-segmentation")
        else:
            raise ValueError(
                f"Model '{repo_id}' (library='{lib or 'unknown'}') is not registered in torch-pointcloud "
                f"semantic-segmentation. Paste any torch-pointcloud segmentation repo such as "
                f"torch-pointcloud/kpfcnn.toronto3d.open3d, randlanet.toronto3d.open3d, "
                f"kpfcnn-deform.parislille3d.open3d, or kpfcnn.semantickitti.open3d."
            )

    weights_meta = info.get("weights") or {}
    source_classes_raw = hf_cfg.get("classes") or weights_meta.get("classes") or []
    source_classes = [str(c) for c in source_classes_raw]
    if not source_classes:
        n_cls = int((hf_cfg.get("hparams") or {}).get("num_classes") or 8)
        source_classes = [f"class_{i}" for i in range(n_cls)]

    dataset = str(hf_cfg.get("dataset") or weights_meta.get("dataset") or "pointcloud")
    raw_metrics = hf_cfg.get("metrics") or weights_meta.get("metrics") or {}
    miou = _norm_metric_01(raw_metrics.get("mIoU") or raw_metrics.get("miou"))
    oa = _norm_metric_01(raw_metrics.get("OA") or raw_metrics.get("oa") or raw_metrics.get("overall_acc"))

    class_mapping = build_class_mapping(source_classes)
    mapped_targets = set(class_mapping.values())
    has_ground_or_road = bool(mapped_targets & {1, 2})
    has_curb_or_swlk = bool(mapped_targets & {3, 4})
    refine_ground_surfaces = has_ground_or_road and not has_curb_or_swlk

    is_randla = arch_prefix.startswith("randlanet")
    sphere_radius = 8.0 if is_randla else 4.0
    num_votes = 1.5

    pretty_arch = arch_prefix.upper().replace("KPFCNN", "KP-FCNN").replace("RANDLANET", "RandLA-Net")
    pretty_ds = (
        dataset.replace("toronto3d", "Toronto-3D")
        .replace("parislille3d", "Paris-Lille-3D")
        .replace("semantickitti", "SemanticKITTI")
    )
    display_name = f"{pretty_ds} {pretty_arch} (HF)"

    return {
        "source": "huggingface",
        "hf_repo_id": repo_id,
        "hf_model_name": model_name,
        "display_name": display_name,
        "architecture": arch_prefix,
        "dataset": dataset,
        "source_classes": source_classes,
        "class_mapping": class_mapping,
        "refine_ground_surfaces": refine_ground_surfaces,
        "sphere_radius": sphere_radius,
        "num_votes": num_votes,
        "metrics": {
            "miou": miou if miou is not None else 0.0,
            "overall_acc": oa if oa is not None else 0.0,
        },
        "hf_url": f"https://huggingface.co/{repo_id}",
    }


def _refine_ground_surfaces(
    positions: np.ndarray,
    rgb: np.ndarray,
    intensity: np.ndarray,
    preds: np.ndarray,
    raw_src_preds: np.ndarray,
    source_classes: List[str],
) -> np.ndarray:
    """Split neural Ground/Road predictions into Road Surface (2), Curb (3), Sidewalk (4), and Ground (1)."""
    ground_mask = (preds == 1) | (preds == 2)
    g_idx = np.where(ground_mask)[0]
    if g_idx.size < 200:
        return preds

    out = preds.copy()
    g_pos = positions[g_idx]
    g_int = intensity[g_idx]
    g_rgb = rgb[g_idx].astype(np.float32)

    cell = 0.30
    x0 = float(g_pos[:, 0].min())
    y0 = float(g_pos[:, 1].min())
    gx = np.floor((g_pos[:, 0] - x0) / cell).astype(np.int32)
    gy = np.floor((g_pos[:, 1] - y0) / cell).astype(np.int32)
    nx = int(gx.max()) + 1
    ny = int(gy.max()) + 1
    if nx * ny > 1_400_000:
        cell = max(cell, float(np.sqrt((nx * ny * cell * cell) / 1_000_000.0)))
        gx = np.floor((g_pos[:, 0] - x0) / cell).astype(np.int32)
        gy = np.floor((g_pos[:, 1] - y0) / cell).astype(np.int32)
        nx = int(gx.max()) + 1
        ny = int(gy.max()) + 1

    z_min = np.full((nx, ny), np.inf, dtype=np.float32)
    z_max = np.full((nx, ny), -np.inf, dtype=np.float32)
    np.minimum.at(z_min, (gx, gy), g_pos[:, 2])
    np.maximum.at(z_max, (gx, gy), g_pos[:, 2])
    valid = np.isfinite(z_min)

    if not np.all(valid):
        edt_dist, nearest = distance_transform_edt(~valid, return_distances=True, return_indices=True)
        dtm = z_min[nearest[0], nearest[1]]
        valid_fill = valid | (edt_dist <= 2.0)
    else:
        dtm = z_min.copy()
        valid_fill = valid.copy()

    dtm = grey_opening(dtm, size=5)
    dtm = median_filter(dtm, size=3)

    pt_dtm = dtm[gx, gy]
    hag = g_pos[:, 2] - pt_dtm
    local_dz = z_max[gx, gy] - z_min[gx, gy]

    marking_src_ids = [
        i for i, c in enumerate(source_classes) if _norm_label(c) in ("road_markings", "road_marking", "lane_marking")
    ]
    is_marking = np.isin(raw_src_preds[g_idx], marking_src_ids) if marking_src_ids else np.zeros(g_idx.size, dtype=bool)

    r_f, g_f, b_f = g_rgb[:, 0], g_rgb[:, 1], g_rgb[:, 2]
    is_green = (g_f > r_f * 1.07 + 5.0) & (g_f > b_f * 1.07 + 5.0)
    int_p55 = float(np.percentile(g_int, 55))
    int_p65 = float(np.percentile(g_int, 65))

    # Normalized asphalt intensity check (adaptive to 0..0.15 or 0..1 scanner scales)
    road_seed = (hag < 0.10) & (local_dz < 0.12) & (~is_green) & (is_marking | (g_int <= int_p65))
    road_grid = np.zeros((nx, ny), dtype=bool)
    road_grid[gx[road_seed], gy[road_seed]] = True
    if np.any(is_marking):
        mk_grid = np.zeros((nx, ny), dtype=bool)
        mk_grid[gx[is_marking], gy[is_marking]] = True
        near_marking = binary_dilation(mk_grid, iterations=max(2, int(round(3.0 / cell))))
        road_grid |= near_marking & valid

    near_road = binary_dilation(road_grid, iterations=max(2, int(round(1.2 / cell))))
    near_road_wide = binary_dilation(road_grid, iterations=max(4, int(round(3.5 / cell))))
    road_interior = binary_erosion(road_grid, iterations=max(2, int(round(0.9 / cell))))

    z_max_safe = np.where(valid_fill, z_max, dtm)
    z_min_safe = np.where(valid_fill, z_min, dtm)
    nbr_step_3 = maximum_filter(z_max_safe, size=3) - minimum_filter(z_min_safe, size=3)
    nbr_step_5 = maximum_filter(z_max_safe, size=5) - minimum_filter(z_min_safe, size=5)

    g_labels = np.ones(g_idx.size, dtype=np.uint8)
    is_road = road_grid[gx, gy] & (hag < 0.12) & (~is_green)
    g_labels[is_road | is_marking] = 2

    is_curb = (
        near_road[gx, gy]
        & (~road_interior[gx, gy])
        & (~is_marking)
        & (~is_green)
        & (hag >= 0.04)
        & (hag <= 0.34)
        & (nbr_step_3[gx, gy] >= 0.08)
        & (nbr_step_3[gx, gy] <= 0.32)
        & (nbr_step_5[gx, gy] <= 0.48)
    )
    g_labels[is_curb] = 3

    is_swlk = (
        near_road_wide[gx, gy]
        & (~is_road)
        & (~is_curb)
        & (~is_green)
        & (hag >= 0.07)
        & (hag <= 0.35)
        & (local_dz < 0.12)
        & (g_int >= int_p55 * 0.85)
    )
    g_labels[is_swlk] = 4

    out[g_idx] = g_labels
    return out


def _get_cached_hf_model(model_name: str, device: str) -> Tuple[Any, Dict[str, Any]]:
    import torch_pointcloud as tp

    cached = _HF_MODEL_CACHE.get(model_name)
    if cached is not None:
        model, info = cached
        model.to(device).eval()
        return model, info

    model, info = tp.create_model(
        model_name,
        task="semantic-segmentation",
        pretrained=True,
        return_info=True,
    )
    model.to(device).eval()
    _HF_MODEL_CACHE[model_name] = (model, info)
    return model, info


def _run_spatial_halo_tiles(
    model: Any,
    pos_vox: Any,
    x_vox: Any,
    device: str,
    cuda_ok: bool,
    tile_core: float = 14.0,
    halo: float = 1.5,
    max_tile_pts: int = 36_000,
    max_batch_tiles: int = 4,
    emit: Optional[Callable[[float, str, Optional[str], Optional[float]], None]] = None,
    x_min: float = 0.0,
    x_max: float = 1.0,
    device_label: str = "GPU",
) -> Tuple[Any, List[float]]:
    """Run voxelized inference using XY spatial halo tiles + GPU batch packing."""
    import torch
    import torch.nn.functional as F
    from scipy.spatial import cKDTree

    n_vox = int(pos_vox.shape[0])
    pos_np = pos_vox.detach().cpu().numpy()

    tiles: List[Tuple[np.ndarray, np.ndarray]] = []
    deferred_core: List[np.ndarray] = []

    def _collect_tile_recursive(pool_idx: np.ndarray, pool_core_mask: np.ndarray, halo_m: float) -> None:
        core_pts = pos_np[pool_idx[pool_core_mask], :2]
        if core_pts.shape[0] == 0:
            return
        bx0, by0 = core_pts.min(axis=0)
        bx1, by1 = core_pts.max(axis=0)

        p_xy = pos_np[pool_idx, :2]
        in_halo = (
            (p_xy[:, 0] >= bx0 - halo_m)
            & (p_xy[:, 0] <= bx1 + halo_m)
            & (p_xy[:, 1] >= by0 - halo_m)
            & (p_xy[:, 1] <= by1 + halo_m)
        )
        halo_idx = pool_idx[in_halo]
        halo_core = pool_core_mask[in_halo]

        if halo_idx.shape[0] < 128 and halo_m < 8.0:
            in_halo_wide = (
                (p_xy[:, 0] >= bx0 - 8.0)
                & (p_xy[:, 0] <= bx1 + 8.0)
                & (p_xy[:, 1] >= by0 - 8.0)
                & (p_xy[:, 1] <= by1 + 8.0)
            )
            halo_idx = pool_idx[in_halo_wide]
            halo_core = pool_core_mask[in_halo_wide]

        span = max(float(bx1 - bx0), float(by1 - by0))
        if halo_idx.shape[0] > max_tile_pts and span >= 3.0:
            axis = 0 if (bx1 - bx0) >= (by1 - by0) else 1
            mid = 0.5 * float(bx0 + bx1 if axis == 0 else by0 + by1)
            h_coord = pos_np[halo_idx, axis]
            left_core = halo_core & (h_coord < mid)
            right_core = halo_core & (~left_core)
            if np.any(left_core) and np.any(right_core):
                _collect_tile_recursive(halo_idx, left_core, halo_m)
                _collect_tile_recursive(halo_idx, right_core, halo_m)
                return

        if halo_idx.shape[0] < 32:
            deferred_core.append(halo_idx[halo_core])
            return

        tiles.append((halo_idx, halo_core))

    if n_vox <= max_tile_pts and n_vox >= 32:
        tiles.append((np.arange(n_vox, dtype=np.int64), np.ones(n_vox, dtype=bool)))
    else:
        x0 = float(pos_np[:, 0].min())
        y0 = float(pos_np[:, 1].min())
        tx = np.floor((pos_np[:, 0] - x0) / tile_core).astype(np.int64)
        ty = np.floor((pos_np[:, 1] - y0) / tile_core).astype(np.int64)
        ty_stride = max(int(ty.max()) + 4, 4)
        keys = tx * ty_stride + ty

        order = np.argsort(keys, kind="mergesort")
        s_keys = keys[order]
        uniq_keys, starts, counts = np.unique(s_keys, return_index=True, return_counts=True)

        cell_map: Dict[Tuple[int, int], np.ndarray] = {}
        for k, s, c in zip(uniq_keys.tolist(), starts.tolist(), counts.tolist()):
            cx = int(k // ty_stride)
            cy = int(k % ty_stride)
            cell_map[(cx, cy)] = order[s : s + c]

        for (cx, cy), core_idx in cell_map.items():
            neigh_arrays = [core_idx]
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    if dx == 0 and dy == 0:
                        continue
                    nb = cell_map.get((cx + dx, cy + dy))
                    if nb is not None:
                        neigh_arrays.append(nb)
            pool_idx = np.concatenate(neigh_arrays) if len(neigh_arrays) > 1 else core_idx
            pool_core = np.zeros(pool_idx.shape[0], dtype=bool)
            pool_core[: core_idx.shape[0]] = True
            _collect_tile_recursive(pool_idx, pool_core, halo)

    # Sort descending by tile size for greedy First-Fit Decreasing batch packing
    tiles.sort(key=lambda t: int(t[0].shape[0]), reverse=True)
    batches: List[List[Tuple[np.ndarray, np.ndarray]]] = []
    batch_pt_counts: List[int] = []
    for tile in tiles:
        n_t = int(tile[0].shape[0])
        placed = False
        for bi in range(len(batches)):
            if len(batches[bi]) < max_batch_tiles and batch_pt_counts[bi] + n_t <= max_tile_pts:
                batches[bi].append(tile)
                batch_pt_counts[bi] += n_t
                placed = True
                break
        if not placed:
            batches.append([tile])
            batch_pt_counts.append(n_t)

    probs_cpu: Optional[torch.Tensor] = None
    covered_mask = np.zeros(n_vox, dtype=bool)
    batch_times_ms: List[float] = []
    use_bf16 = bool(cuda_ok)
    total_batches = max(1, len(batches))

    def _forward_batch(batch_tiles: List[Tuple[np.ndarray, np.ndarray]]) -> Tuple[torch.Tensor, List[Tuple[torch.Tensor, np.ndarray]]]:
        nonlocal use_bf16
        pos_parts = []
        x_parts = [] if x_vox is not None else None
        b_parts = []
        slices: List[Tuple[torch.Tensor, np.ndarray]] = []
        offset = 0
        for b_idx, (h_idx, c_mask) in enumerate(batch_tiles):
            h_t = torch.from_numpy(h_idx)
            n_h = int(h_idx.shape[0])
            pos_parts.append(pos_vox[h_t])
            if x_parts is not None:
                x_parts.append(x_vox[h_t])
            b_parts.append(torch.full((n_h,), b_idx, dtype=torch.long))
            c_local = torch.from_numpy(np.flatnonzero(c_mask) + offset)
            slices.append((c_local, h_idx[c_mask]))
            offset += n_h

        pos_cat = torch.cat(pos_parts, dim=0) if len(pos_parts) > 1 else pos_parts[0]
        x_cat = (torch.cat(x_parts, dim=0) if len(x_parts) > 1 else x_parts[0]) if x_parts is not None else None
        b_cat = torch.cat(b_parts, dim=0) if len(b_parts) > 1 else b_parts[0]

        pos_d = pos_cat.to(device, non_blocking=cuda_ok)
        x_d = x_cat.to(device, non_blocking=cuda_ok) if x_cat is not None else None
        b_d = b_cat.to(device, non_blocking=cuda_ok)

        def _invoke() -> torch.Tensor:
            if cuda_ok and use_bf16:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    return model(x_d, pos_d, b_d)
            return model(x_d, pos_d, b_d)

        try:
            logits = _invoke()
        except (RuntimeError, TypeError) as exc:
            if cuda_ok and use_bf16 and not isinstance(exc, torch.cuda.OutOfMemoryError):
                use_bf16 = False
                if cuda_ok:
                    torch.cuda.empty_cache()
                logits = _invoke()
            else:
                raise

        return logits.float(), slices

    def _run_batch_safe(batch_tiles: List[Tuple[np.ndarray, np.ndarray]]) -> None:
        nonlocal probs_cpu
        t0 = time.perf_counter()
        try:
            logits, slices = _forward_batch(batch_tiles)
            if cuda_ok:
                torch.cuda.synchronize()
            batch_times_ms.append((time.perf_counter() - t0) * 1000.0)
            if probs_cpu is None:
                probs_cpu = torch.zeros((n_vox, int(logits.shape[1])), dtype=torch.float32)
            for c_local, c_global in slices:
                c_logits = logits[c_local.to(logits.device)]
                c_probs = F.softmax(c_logits, dim=-1).detach().cpu()
                probs_cpu[torch.from_numpy(c_global)] = c_probs
                covered_mask[c_global] = True
        except torch.cuda.OutOfMemoryError:
            if cuda_ok:
                torch.cuda.empty_cache()
            if len(batch_tiles) > 1:
                for single in batch_tiles:
                    _run_batch_safe([single])
                return
            h_idx, c_mask = batch_tiles[0]
            if int(np.sum(c_mask)) >= 64:
                c_pts = pos_np[h_idx[c_mask], :2]
                span_x = float(c_pts[:, 0].max() - c_pts[:, 0].min())
                span_y = float(c_pts[:, 1].max() - c_pts[:, 1].min())
                axis = 0 if span_x >= span_y else 1
                mid = float(np.median(c_pts[:, axis]))
                left_mask = c_mask & (pos_np[h_idx, axis] < mid)
                right_mask = c_mask & (~left_mask)
                if np.any(left_mask) and np.any(right_mask):
                    _run_batch_safe([(h_idx, left_mask)])
                    _run_batch_safe([(h_idx, right_mask)])
                    return
            raise

    with torch.inference_mode():
        for b_idx, batch_tiles in enumerate(batches):
            _run_batch_safe(batch_tiles)
            if emit is not None and (b_idx == 0 or (b_idx + 1) % 4 == 0 or b_idx + 1 == total_batches):
                frac = min(0.68, 0.25 + 0.43 * ((b_idx + 1) / total_batches))
                sx = x_min + (x_max - x_min) * ((b_idx + 1) / total_batches)
                log_msg = (
                    f"Tile batch {b_idx + 1}/{total_batches} ({batch_times_ms[-1]:.1f} ms) on {device_label}"
                    if (b_idx == 0 or b_idx + 1 == total_batches or (b_idx + 1) % 8 == 0)
                    else None
                )
                emit(frac, f"HF spatial tile {b_idx + 1}/{total_batches} ({device})", log_msg, sx)

    if probs_cpu is None:
        raise RuntimeError("Spatial halo-tiling produced no valid point batches.")

    # Fill any deferred <32-pt isolated fringe clusters from nearest predicted voxel
    if deferred_core or not np.all(covered_mask):
        uncovered_idx = np.flatnonzero(~covered_mask)
        covered_idx = np.flatnonzero(covered_mask)
        if covered_idx.size > 0 and uncovered_idx.size > 0:
            tree = cKDTree(pos_np[covered_idx])
            _, nn = tree.query(pos_np[uncovered_idx], k=1, workers=-1)
            probs_cpu[torch.from_numpy(uncovered_idx)] = probs_cpu[torch.from_numpy(covered_idx[nn])]

    return probs_cpu, batch_times_ms


def run_hf_pointcloud_inference(
    positions: np.ndarray,
    rgb: np.ndarray,
    intensity: np.ndarray,
    hf_config: Dict[str, Any],
    on_event: Optional[Callable[[float, str, Optional[str], Optional[float]], None]] = None,
) -> Tuple[np.ndarray, np.ndarray, float, str]:
    """Run GPU semantic segmentation using a torch-pointcloud Hugging Face model."""
    import torch
    import torch.nn.functional as F
    from torch_pointcloud.utils.data import DataKeys, collate

    def emit(prog: float, stage: str, log: Optional[str] = None, scan_x: Optional[float] = None):
        if on_event:
            on_event(prog, stage, log, scan_x)

    model_name = str(hf_config["hf_model_name"])
    repo_id = str(hf_config.get("hf_repo_id") or f"torch-pointcloud/{model_name}")
    source_classes: List[str] = list(hf_config.get("source_classes") or [])
    class_mapping: Dict[str, int] = dict(hf_config.get("class_mapping") or {})
    refine_ground = bool(hf_config.get("refine_ground_surfaces", True))

    cuda_ok = torch.cuda.is_available()
    device = "cuda" if cuda_ok else "cpu"
    device_label = torch.cuda.get_device_name(0) if cuda_ok else "CPU"
    runtime_label = f"torch-pointcloud ({device})"

    n_pts = int(positions.shape[0])
    x_min = float(positions[:, 0].min())
    x_max = float(positions[:, 0].max())

    emit(
        0.10,
        "Loading Hugging Face checkpoint",
        f"Loading {repo_id} on {device_label} (first run downloads safetensors weights)...",
        x_min,
    )
    model, info = _get_cached_hf_model(model_name, device)

    pos_min = positions.min(axis=0).astype(np.float32)
    pos_local = (positions - pos_min).astype(np.float32)
    rgb_f32 = rgb.astype(np.float32)
    if rgb_f32.max() <= 1.01 and rgb_f32.max() > 0.0:
        rgb_f32 = rgb_f32 * 255.0
    int_f32 = intensity.reshape(-1, 1).astype(np.float32)

    sample: Dict[str, Any] = {
        DataKeys.POS: torch.from_numpy(pos_local),
        DataKeys.COLOR: torch.from_numpy(rgb_f32),
        DataKeys.INTENSITY: torch.from_numpy(int_f32),
        "gps_time": torch.zeros((n_pts, 1), dtype=torch.float32),
        DataKeys.SEGMENT: torch.zeros((n_pts,), dtype=torch.long),
    }

    emit(0.18, "Voxelizing & preparing features", f"Applying {model_name} preprocessing transform...", x_min)
    transform = info.get("transform")
    data = transform(sample) if transform is not None else sample
    data = collate([data])
    n_vox = int(data[DataKeys.POS].shape[0])

    emit(
        0.24,
        "Running HF neural inference",
        f"Prepared {n_vox:,} voxelized points (from {n_pts:,} raw pts) | 14m halo-tiling + batch packing",
        x_min,
    )

    batch_times_ms: List[float] = []
    use_tiled_inferer = (
        DataKeys.INVERSE in data
        or model_name.startswith("kpfcnn")
        or model_name.startswith("randlanet")
        or n_vox > 16384
    )

    if use_tiled_inferer:
        probs, batch_times_ms = _run_spatial_halo_tiles(
            model=model,
            pos_vox=data[DataKeys.POS],
            x_vox=data.get(DataKeys.X),
            device=device,
            cuda_ok=cuda_ok,
            emit=emit,
            x_min=x_min,
            x_max=x_max,
            device_label=device_label,
        )
    else:
        with torch.inference_mode():
            pos_d = data[DataKeys.POS].to(device, non_blocking=cuda_ok)
            x_d = data[DataKeys.X].to(device, non_blocking=cuda_ok) if DataKeys.X in data else None
            b_d = (
                data[DataKeys.BATCH].to(device, non_blocking=cuda_ok)
                if DataKeys.BATCH in data
                else torch.zeros(n_vox, dtype=torch.long, device=device)
            )
            t0 = time.perf_counter()
            if cuda_ok:
                try:
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        logits = model(x_d, pos_d, b_d)
                except (RuntimeError, TypeError):
                    logits = model(x_d, pos_d, b_d)
                torch.cuda.synchronize()
            else:
                logits = model(x_d, pos_d, b_d)
            batch_times_ms.append((time.perf_counter() - t0) * 1000.0)
            probs = F.softmax(logits.float(), dim=-1).detach().cpu()

    if DataKeys.INVERSE in data:
        probs = probs[data[DataKeys.INVERSE]]

    raw_conf, raw_src = probs.max(dim=1)
    raw_src_np = raw_src.numpy().astype(np.int32)
    conf_np = raw_conf.numpy().astype(np.float32)

    if cuda_ok:
        del data, probs, raw_conf, raw_src
        torch.cuda.empty_cache()

    num_src = max(len(source_classes), int(raw_src_np.max()) + 1 if raw_src_np.size else 1)
    lut = np.zeros(num_src, dtype=np.uint8)
    for idx, cls_name in enumerate(source_classes):
        target_id = int(class_mapping.get(cls_name, 0))
        lut[idx] = target_id if 0 <= target_id < NUM_CLASSES else 0

    preds_np = lut[np.clip(raw_src_np, 0, num_src - 1)]

    uncovered = conf_np <= 1e-6
    if np.any(uncovered):
        preds_np[uncovered] = 0
        conf_np[uncovered] = 0.0

    if refine_ground:
        emit(
            0.70,
            "Refining road/curb/sidewalk",
            "Refining neural ground points into Road, Curb, Sidewalk, and Ground...",
            x_max,
        )
        preds_np = _refine_ground_surfaces(positions, rgb, intensity, preds_np, raw_src_np, source_classes)

    ms_per_batch = round(float(np.mean(batch_times_ms)), 2) if batch_times_ms else 0.0
    emit(
        0.71,
        "HF neural segmentation complete",
        f"Finished {len(batch_times_ms)} forward pass(es) (avg {ms_per_batch:.1f} ms) via {repo_id}.",
        x_max,
    )
    return preds_np, conf_np, ms_per_batch, runtime_label

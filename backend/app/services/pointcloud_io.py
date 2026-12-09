"""Point cloud I/O, binary buffer packing, LAS ingestion, and label layer helpers."""

from collections import OrderedDict
import struct
import threading
import time
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple
import numpy as np

from app.core.classes import map_asprs_to_survai
from app.core.units import detect_las_header_linear_unit, normalize_unit, unit_to_meters_factor

BINARY_MAGIC, BINARY_VERSION = 0x53555256, 1
_NPZ_CACHE: "OrderedDict[Tuple[str, int], Dict[str, np.ndarray]]" = OrderedDict()
_ROI_CACHE: "OrderedDict[Tuple[Any, ...], Tuple[bytes, Dict[str, Any]]]" = OrderedDict()
_RAW_ROI_CACHE: "OrderedDict[Tuple[Any, ...], Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]]" = OrderedDict()
_NPZ_LOCK, _ROI_LOCK, _RAW_LOCK = threading.Lock(), threading.Lock(), threading.Lock()
_LAZ_SORT_CACHE: Dict[Tuple[str, int], Optional[str]] = {}


def _lru_get(cache: OrderedDict, lock: threading.Lock, key: Any) -> Any:
    with lock:
        if (val := cache.get(key)) is not None:
            cache.move_to_end(key)
        return val


def _lru_put(cache: OrderedDict, lock: threading.Lock, key: Any, val: Any, cap: int = 6) -> None:
    with lock:
        cache[key] = val
        cache.move_to_end(key)
        while len(cache) > cap:
            cache.popitem(last=False)


def save_npz_cache(npz_path: Path, positions: np.ndarray, rgb: np.ndarray, intensity: np.ndarray, labels: np.ndarray) -> Dict[str, object]:
    """Save normalized point cloud arrays to compressed NPZ and return metadata."""
    np.savez(npz_path, positions=positions.astype(np.float32), rgb=rgb.astype(np.uint8), intensity=intensity.astype(np.float32), labels=labels.astype(np.uint8))
    return {"point_count": int(positions.shape[0]), "bounds_min": positions.min(axis=0).astype(float).tolist(), "bounds_max": positions.max(axis=0).astype(float).tolist()}


def load_npz_cache(npz_path: Path) -> Dict[str, np.ndarray]:
    """Load point cloud arrays from NPZ with an in-memory LRU cache keyed by (path, mtime_ns)."""
    key = (str(npz_path.resolve()), npz_path.stat().st_mtime_ns)
    if (loaded := _lru_get(_NPZ_CACHE, _NPZ_LOCK, key)) is None:
        with np.load(npz_path) as data:
            loaded = {"positions": data["positions"].astype(np.float32), "rgb": data["rgb"].astype(np.uint8), "intensity": data["intensity"].astype(np.float32), "labels": data["labels"].astype(np.uint8)}
        _lru_put(_NPZ_CACHE, _NPZ_LOCK, key, loaded, cap=4)
    return {**loaded, "labels": loaded["labels"].copy()}


def _open_las(las_path: Path):
    import laspy
    backend = next((getattr(laspy.LazBackend, n) for n in ("LazrsParallel", "Lazrs", "Laszip") if hasattr(laspy.LazBackend, n) and getattr(laspy.LazBackend, n).is_available()), None)
    return laspy.open(str(las_path), **({"laz_backend": backend} if backend is not None else {}))


def inspect_las_header(las_path: Path) -> Dict[str, object]:
    """Read only the LAS/LAZ header (O(1) RAM) and return extent, point count, and detected linear unit."""
    with _open_las(las_path) as reader:
        hdr = reader.header
        detected = detect_las_header_linear_unit(hdr)
        to_m = unit_to_meters_factor(detected)
        bmin = [round(float(v) * to_m, 3) for v in (hdr.x_min, hdr.y_min, hdr.z_min)]
        bmax = [round(float(v) * to_m, 3) for v in (hdr.x_max, hdr.y_max, hdr.z_max)]
        dims = set(hdr.point_format.dimension_names)
        return {
            "filename": las_path.name, "file_size_mb": round(las_path.stat().st_size / (1024 * 1024), 2),
            "raw_point_count": int(hdr.point_count), "detected_unit": detected, "bounds_min_m": bmin, "bounds_max_m": bmax,
            "extent_m": [round(bmax[i] - bmin[i], 2) for i in range(3)], "has_rgb": all(c in dims for c in ("red", "green", "blue")),
            "point_format_id": int(hdr.point_format.id), "version": f"{hdr.version.major}.{hdr.version.minor}",
        }


def _append_chunk_attrs(sub: Any, has_rgb: bool, has_int: bool, has_cls: bool, rgb_c: list, int_c: list, lbl_c: list, mask: Optional[np.ndarray] = None) -> None:
    sl = mask if mask is not None else slice(None)
    if has_rgb:
        rgb_c.append(np.stack([np.asarray(getattr(sub, c), dtype=np.float32)[sl] for c in ("red", "green", "blue")], axis=1))
    if has_int:
        int_c.append(np.asarray(sub.intensity, dtype=np.float32)[sl])
    if has_cls:
        lbl_c.append(map_asprs_to_survai(np.asarray(sub.classification, dtype=np.uint8)[sl]))


def _finalize_rgb_intensity(pos: np.ndarray, rgb_c: list, int_c: list, lbl_c: list, has_rgb: bool, has_int: bool, keep: slice = slice(None)) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = int(pos.shape[0])
    rgb_raw = np.vstack(rgb_c)[keep] if rgb_c else None
    int_raw = np.concatenate(int_c)[keep] if int_c else None
    labels = np.concatenate(lbl_c)[keep] if lbl_c else np.zeros(n, dtype=np.uint8)
    if has_rgb and rgb_raw is not None:
        rgb = np.clip(rgb_raw / (256.0 if float(rgb_raw.max(initial=0.0)) > 255.0 else 1.0), 0, 255).astype(np.uint8)
    else:
        z0, z1 = float(pos[:, 2].min()), float(pos[:, 2].max())
        g = np.clip(((pos[:, 2] - z0) / max(1e-5, z1 - z0)) * 160 + 70, 40, 230).astype(np.uint8)
        rgb = np.stack([g, g, g], axis=1)
    if has_int and int_raw is not None:
        imax = float(int_raw.max(initial=1.0))
        intensity = (int_raw / imax).astype(np.float32) if imax > 1.0 else np.clip(int_raw, 0.0, 1.0).astype(np.float32)
    else:
        intensity = np.full(n, 0.5, dtype=np.float32)
    return rgb, intensity, labels


def parse_uploaded_las(las_path: Path, npz_path: Path, unit_override: Optional[str] = None, max_points: int = 1_500_000, crop_xy_world_m: Optional[Tuple[float, float, float, float]] = None) -> Dict[str, object]:
    """Stream a .las/.laz file with laspy+lazrs, normalize units to meters, decimate if huge, and cache to NPZ."""
    with _open_las(las_path) as reader:
        hdr = reader.header
        source_unit = normalize_unit(unit_override) if unit_override in ("m", "us_ft", "intl_ft") else detect_las_header_linear_unit(hdr)
        to_m, raw_count = unit_to_meters_factor(source_unit), int(hdr.point_count)
        if raw_count == 0:
            raise ValueError("LAS/LAZ file contains 0 points")
        dims = set(hdr.point_format.dimension_names)
        has_rgb, has_int, has_cls = all(c in dims for c in ("red", "green", "blue")), "intensity" in dims, "classification" in dims
        stride = 1 if crop_xy_world_m is not None else max(1, (raw_count + max_points - 1) // max_points)
        cx_h, cy_h, cz_h = 0.5 * (float(hdr.x_min) + float(hdr.x_max)) * to_m, 0.5 * (float(hdr.y_min) + float(hdr.y_max)) * to_m, float(hdr.z_min) * to_m
        xyz_c, rgb_c, int_c, lbl_c, seen = [], [], [], [], 0

        for chunk in reader.chunk_iterator(2_000_000):
            nc = len(chunk)
            if crop_xy_world_m is not None:
                wx0, wx1, wy0, wy1 = crop_xy_world_m
                xm, ym = np.asarray(chunk.x, np.float64) * to_m, np.asarray(chunk.y, np.float64) * to_m
                mask = (xm >= wx0) & (xm <= wx1) & (ym >= wy0) & (ym <= wy1)
                seen += nc
                if not np.any(mask):
                    continue
                sub = chunk[mask]
                xyz_c.append(np.stack([xm[mask], ym[mask], np.asarray(sub.z, np.float64) * to_m], axis=1))
            else:
                phase = (stride - (seen % stride)) % stride if stride > 1 else 0
                seen += nc
                if stride > 1 and phase >= nc:
                    continue
                sub = chunk[phase::stride] if stride > 1 else chunk
                xyz_c.append(np.stack([np.asarray(sub.x, np.float64) * to_m - cx_h, np.asarray(sub.y, np.float64) * to_m - cy_h, np.asarray(sub.z, np.float64) * to_m - cz_h], axis=1).astype(np.float32))
            _append_chunk_attrs(sub, has_rgb, has_int, has_cls, rgb_c, int_c, lbl_c)

    if not xyz_c:
        raise ValueError("No points found inside requested region/crop")
    if crop_xy_world_m is not None:
        all_w = np.vstack(xyz_c)
        keep = slice(None, None, max(1, (all_w.shape[0] + max_points - 1) // max_points)) if all_w.shape[0] > max_points else slice(None)
        all_w = all_w[keep]
        cx, cy, cz = float(np.mean(all_w[:, 0])), float(np.mean(all_w[:, 1])), float(np.min(all_w[:, 2]))
        positions = np.stack([all_w[:, 0] - cx, all_w[:, 1] - cy, all_w[:, 2] - cz], axis=1).astype(np.float32)
    else:
        cx, cy, cz, positions, keep = cx_h, cy_h, cz_h, np.vstack(xyz_c).astype(np.float32), slice(None)

    rgb, intensity, labels = _finalize_rgb_intensity(positions, rgb_c, int_c, lbl_c, has_rgb, has_int, keep)
    meta = save_npz_cache(npz_path, positions, rgb, intensity, labels)
    meta.update({"offset": [cx, cy, cz], "raw_point_count": raw_count, "decimation_stride": stride, "source_unit": source_unit, "has_rgb": bool(has_rgb), "has_intensity": bool(has_int), "has_labels": bool(np.any(labels > 0))})
    return meta


def compute_class_counts(labels: np.ndarray) -> Dict[str, int]:
    unique, counts = np.unique(labels, return_counts=True)
    return {str(int(k)): int(v) for k, v in zip(unique, counts)}


def save_label_array(path: Path, labels: np.ndarray) -> Tuple[int, Dict[str, int]]:
    arr = np.asarray(labels, dtype=np.uint8)
    np.save(path, arr)
    return int(np.sum(arr > 0)), compute_class_counts(arr)


def load_label_array(path: Path, expected_count: int) -> np.ndarray:
    if not path.exists():
        return np.zeros(expected_count, dtype=np.uint8)
    arr = np.load(path).astype(np.uint8)
    if arr.shape[0] == expected_count:
        return arr
    out = np.zeros(expected_count, dtype=np.uint8)
    out[: min(expected_count, arr.shape[0])] = arr[: min(expected_count, arr.shape[0])]
    return out


def encode_binary_pointcloud(pos: np.ndarray, rgb: np.ndarray, inten: np.ndarray, cls: np.ndarray, conf: Optional[np.ndarray] = None, disagree: Optional[np.ndarray] = None, has_disagreement: bool = False) -> bytes:
    """Encode contiguous point cloud arrays into the binary SURV format."""
    pos_c, rgb_c, inten_c, cls_c = np.ascontiguousarray(pos, np.float32), np.ascontiguousarray(rgb, np.uint8), np.ascontiguousarray(inten, np.float32), np.ascontiguousarray(cls, np.uint8)
    n = int(pos_c.shape[0])
    conf_c = np.ascontiguousarray(conf, np.float32) if conf is not None else np.ones(n, np.float32)
    dis_c = np.ascontiguousarray(disagree, np.uint8) if disagree is not None else np.zeros(n, np.uint8)
    min_z, max_z = (float(pos_c[:, 2].min()), float(pos_c[:, 2].max())) if n > 0 else (0.0, 1.0)
    return struct.pack("<IIIIff", BINARY_MAGIC, BINARY_VERSION, n, 1 if has_disagreement else 0, min_z, max_z) + pos_c.tobytes() + rgb_c.tobytes() + inten_c.tobytes() + cls_c.tobytes() + conf_c.tobytes() + dis_c.tobytes()


def pack_binary_pointcloud(npz_path: Path, classification_override: Optional[np.ndarray] = None, confidence_override: Optional[np.ndarray] = None, disagreement_mask: Optional[np.ndarray] = None) -> bytes:
    """Pack point cloud arrays into a compact binary stream for direct WebGL mounting."""
    data = load_npz_cache(npz_path)
    return encode_binary_pointcloud(data["positions"], data["rgb"], data["intensity"], classification_override if classification_override is not None else data["labels"], confidence_override, disagreement_mask, disagreement_mask is not None)


def _detect_las_sort_axis(reader: Any, resolved_path: str, mtime_ns: int, to_m: float) -> Optional[str]:
    key = (resolved_path, mtime_ns)
    if key in _LAZ_SORT_CACHE:
        return _LAZ_SORT_CACHE[key]
    n, axis = int(reader.header.point_count), None
    if n >= 100_000:
        xs, ys = [], []
        for idx in (int(i * (n - 1) / 8) for i in range(9)):
            reader.seek(idx)
            pt = reader.read_points(1)
            xs.append(float(pt.x[0]) * to_m); ys.append(float(pt.y[0]) * to_m)
        if all(xs[i] <= xs[i + 1] + 0.05 for i in range(8)) and xs[-1] - xs[0] > 1.0:
            axis = "x"
        elif all(ys[i] <= ys[i + 1] + 0.05 for i in range(8)) and ys[-1] - ys[0] > 1.0:
            axis = "y"
    _LAZ_SORT_CACHE[key] = axis
    return axis


def _roi_cache_key(las_path: Path, bmin: Sequence[float], bmax: Sequence[float], max_points: int) -> Tuple[Any, ...]:
    if len(bmin) != 3 or len(bmax) != 3:
        raise ValueError("bounds_min and bounds_max must each have 3 coordinates")
    return (str(las_path.resolve()), las_path.stat().st_mtime_ns, tuple(round(min(float(bmin[i]), float(bmax[i])), 3) for i in range(3)), tuple(round(max(float(bmin[i]), float(bmax[i])), 3) for i in range(3)), int(max_points))


def extract_raw_roi_arrays(las_path: Path, offset_xyz: Sequence[float], source_unit: str, bounds_min_local: Sequence[float], bounds_max_local: Sequence[float], max_points: int = 2_000_000):
    """Extract 100% native points inside a 3D Limit Box from the source LAS/LAZ as typed arrays."""
    raw_key = _roi_cache_key(las_path, bounds_min_local, bounds_max_local, max_points)
    if (hit := _lru_get(_RAW_ROI_CACHE, _RAW_LOCK, raw_key)) is not None:
        return hit[0], hit[1], hit[2], hit[3], {**hit[4], "cached": True}

    resolved, mtime_ns, bmin_r, bmax_r, _ = raw_key
    ox, oy, oz = (float(offset_xyz[i]) if len(offset_xyz) > i else 0.0 for i in range(3))
    wx0, wx1, wy0, wy1, wz0, wz1 = bmin_r[0] + ox, bmax_r[0] + ox, bmin_r[1] + oy, bmax_r[1] + oy, bmin_r[2] + oz, bmax_r[2] + oz

    with _open_las(las_path) as reader:
        hdr = reader.header
        to_m = unit_to_meters_factor(source_unit if source_unit in ("m", "us_ft", "intl_ft") else detect_las_header_linear_unit(hdr))
        n_raw, dims = int(hdr.point_count), set(hdr.point_format.dimension_names)
        has_rgb, has_int, has_cls = all(c in dims for c in ("red", "green", "blue")), "intensity" in dims, "classification" in dims
        sort_axis = _detect_las_sort_axis(reader, resolved, mtime_ns, to_m)
        start_idx, end_idx = 0, n_raw
        if sort_axis in ("x", "y"):
            t_lo, t_hi = (wx0, wx1) if sort_axis == "x" else (wy0, wy1)
            def _bsearch(target_m: float, upper: bool) -> int:
                lo, hi = 0, n_raw - 1
                while hi - lo > 50_000:
                    mid = (lo + hi) // 2
                    reader.seek(mid)
                    pt = reader.read_points(1)
                    val = float(pt.x[0] if sort_axis == "x" else pt.y[0]) * to_m
                    if (val <= target_m) if upper else (val < target_m):
                        lo = mid
                    else:
                        hi = mid
                return hi if upper else lo
            start_idx, end_idx = max(0, _bsearch(t_lo, False) - 50_000), min(n_raw, _bsearch(t_hi, True) + 50_000)

        reader.seek(start_idx)
        rem, xyz_c, rgb_c, int_c, lbl_c = max(0, end_idx - start_idx), [], [], [], []
        while rem > 0 and len(chunk := reader.read_points(min(2_000_000, rem))) > 0:
            rem -= len(chunk)
            xm, ym, zm = np.asarray(chunk.x, np.float64) * to_m, np.asarray(chunk.y, np.float64) * to_m, np.asarray(chunk.z, np.float64) * to_m
            mask = (xm >= wx0) & (xm <= wx1) & (ym >= wy0) & (ym <= wy1) & (zm >= wz0) & (zm <= wz1)
            if np.any(mask):
                xyz_c.append(np.stack([(xm[mask] - ox).astype(np.float32), (ym[mask] - oy).astype(np.float32), (zm[mask] - oz).astype(np.float32)], axis=1))
                _append_chunk_attrs(chunk, has_rgb, has_int, has_cls, rgb_c, int_c, lbl_c, mask=mask)

    if not xyz_c:
        raise ValueError("No raw points found inside this Limit Box in the source file.")
    pos = np.vstack(xyz_c).astype(np.float32)
    matched_raw = int(pos.shape[0])
    full_density = matched_raw <= max_points
    keep = slice(None) if full_density else slice(None, None, max(1, (matched_raw + max_points - 1) // max_points))
    pos = pos[keep]
    rgb, intensity, labels = _finalize_rgb_intensity(pos, rgb_c, int_c, lbl_c, has_rgb, has_int, keep)
    meta: Dict[str, Any] = {"matched_raw_count": matched_raw, "full_density": full_density, "sort_axis": sort_axis, "cached": False}
    _lru_put(_RAW_ROI_CACHE, _RAW_LOCK, raw_key, (pos, rgb, intensity, labels, meta))
    return pos, rgb, intensity, labels, meta


def extract_fullres_roi_binary(las_path: Path, offset_xyz: Sequence[float], source_unit: str, bounds_min_local: Sequence[float], bounds_max_local: Sequence[float], max_points: int = 2_000_000) -> Tuple[bytes, Dict[str, Any]]:
    """Extract 100% native points inside a 3D Limit Box from the original LAS/LAZ and pack as SURV binary."""
    t0 = time.perf_counter()
    cache_key = _roi_cache_key(las_path, bounds_min_local, bounds_max_local, max_points)
    if (hit := _lru_get(_ROI_CACHE, _ROI_LOCK, cache_key)) is not None:
        return hit[0], {**hit[1], "cached": True, "duration_sec": 0.001}
    pos, rgb, intensity, labels, raw_meta = extract_raw_roi_arrays(las_path, offset_xyz, source_unit, bounds_min_local, bounds_max_local, max_points)
    blob = encode_binary_pointcloud(pos, rgb, intensity, labels)
    meta = {"point_count": int(pos.shape[0]), "matched_raw_count": raw_meta["matched_raw_count"], "full_density": raw_meta["full_density"], "sort_axis": raw_meta["sort_axis"], "duration_sec": round(time.perf_counter() - t0, 3), "cached": False}
    _lru_put(_ROI_CACHE, _ROI_LOCK, cache_key, (blob, meta))
    return blob, meta

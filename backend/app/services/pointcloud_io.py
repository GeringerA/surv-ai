"""Point cloud I/O, binary buffer packing, LAS ingestion, and label layer helpers."""

from collections import OrderedDict
import struct
import threading
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np

from app.core.classes import CLASS_NAMES, map_asprs_to_survai
from app.core.config import settings
from app.core.units import (
    detect_las_header_linear_unit,
    normalize_unit,
    unit_to_meters_factor,
)


BINARY_MAGIC = 0x53555256  # "SURV"
BINARY_VERSION = 1


def save_npz_cache(
    npz_path: Path,
    positions: np.ndarray,
    rgb: np.ndarray,
    intensity: np.ndarray,
    labels: np.ndarray,
) -> Dict[str, object]:
    """Save normalized point cloud arrays to compressed NPZ and return metadata."""
    np.savez(
        npz_path,
        positions=positions.astype(np.float32),
        rgb=rgb.astype(np.uint8),
        intensity=intensity.astype(np.float32),
        labels=labels.astype(np.uint8),
    )
    bmin = positions.min(axis=0).astype(float).tolist()
    bmax = positions.max(axis=0).astype(float).tolist()
    return {
        "point_count": int(positions.shape[0]),
        "bounds_min": bmin,
        "bounds_max": bmax,
    }


_NPZ_CACHE_MAX = 4
_NPZ_CACHE: "OrderedDict[Tuple[str, int], Dict[str, np.ndarray]]" = OrderedDict()
_NPZ_CACHE_LOCK = threading.Lock()


def load_npz_cache(npz_path: Path) -> Dict[str, np.ndarray]:
    """Load point cloud arrays from NPZ with an in-memory LRU cache keyed by (path, mtime_ns)."""
    resolved = str(npz_path.resolve())
    mtime_ns = npz_path.stat().st_mtime_ns
    cache_key = (resolved, mtime_ns)

    with _NPZ_CACHE_LOCK:
        cached = _NPZ_CACHE.get(cache_key)
        if cached is not None:
            _NPZ_CACHE.move_to_end(cache_key)
            return {
                "positions": cached["positions"],
                "rgb": cached["rgb"],
                "intensity": cached["intensity"],
                "labels": cached["labels"].copy(),
            }

    with np.load(npz_path) as data:
        loaded = {
            "positions": data["positions"].astype(np.float32),
            "rgb": data["rgb"].astype(np.uint8),
            "intensity": data["intensity"].astype(np.float32),
            "labels": data["labels"].astype(np.uint8),
        }

    with _NPZ_CACHE_LOCK:
        _NPZ_CACHE[cache_key] = loaded
        _NPZ_CACHE.move_to_end(cache_key)
        while len(_NPZ_CACHE) > _NPZ_CACHE_MAX:
            _NPZ_CACHE.popitem(last=False)

    return {
        "positions": loaded["positions"],
        "rgb": loaded["rgb"],
        "intensity": loaded["intensity"],
        "labels": loaded["labels"].copy(),
    }


def _select_laz_backend():
    """Select the fastest available laspy LAZ decompression backend."""
    import laspy

    if hasattr(laspy.LazBackend, "LazrsParallel") and laspy.LazBackend.LazrsParallel.is_available():
        return laspy.LazBackend.LazrsParallel
    if hasattr(laspy.LazBackend, "Lazrs") and laspy.LazBackend.Lazrs.is_available():
        return laspy.LazBackend.Lazrs
    if hasattr(laspy.LazBackend, "Laszip") and laspy.LazBackend.Laszip.is_available():
        return laspy.LazBackend.Laszip
    return None


def inspect_las_header(las_path: Path) -> Dict[str, object]:
    """Read only the LAS/LAZ header (O(1) RAM) and return extent, point count, and detected linear unit."""
    import laspy

    backend = _select_laz_backend()
    open_kwargs = {"laz_backend": backend} if backend is not None else {}
    with laspy.open(str(las_path), **open_kwargs) as reader:
        hdr = reader.header
        detected = detect_las_header_linear_unit(hdr)
        to_m = unit_to_meters_factor(detected)
        bmin = [round(float(hdr.x_min) * to_m, 3), round(float(hdr.y_min) * to_m, 3), round(float(hdr.z_min) * to_m, 3)]
        bmax = [round(float(hdr.x_max) * to_m, 3), round(float(hdr.y_max) * to_m, 3), round(float(hdr.z_max) * to_m, 3)]
        extent = [round(bmax[i] - bmin[i], 2) for i in range(3)]
        dims = set(hdr.point_format.dimension_names)
        return {
            "filename": las_path.name,
            "file_size_mb": round(las_path.stat().st_size / (1024 * 1024), 2),
            "raw_point_count": int(hdr.point_count),
            "detected_unit": detected,
            "bounds_min_m": bmin,
            "bounds_max_m": bmax,
            "extent_m": extent,
            "has_rgb": all(c in dims for c in ("red", "green", "blue")),
            "point_format_id": int(hdr.point_format.id),
            "version": f"{hdr.version.major}.{hdr.version.minor}",
        }


def parse_uploaded_las(
    las_path: Path,
    npz_path: Path,
    unit_override: Optional[str] = None,
    max_points: int = 1_500_000,
    crop_xy_world_m: Optional[Tuple[float, float, float, float]] = None,
) -> Dict[str, object]:
    """Stream a .las/.laz file with laspy+lazrs, normalize units to meters, decimate if huge, and cache to NPZ."""
    import laspy

    backend = _select_laz_backend()
    open_kwargs = {"laz_backend": backend} if backend is not None else {}

    with laspy.open(str(las_path), **open_kwargs) as reader:
        hdr = reader.header
        source_unit = (
            normalize_unit(unit_override)
            if unit_override in ("m", "us_ft", "intl_ft")
            else detect_las_header_linear_unit(hdr)
        )
        to_m = unit_to_meters_factor(source_unit)
        raw_point_count = int(hdr.point_count)
        dims = set(hdr.point_format.dimension_names)
        has_rgb = all(c in dims for c in ("red", "green", "blue"))
        has_intensity = "intensity" in dims
        has_cls = "classification" in dims

        if raw_point_count == 0:
            raise ValueError("LAS/LAZ file contains 0 points")

        # Full-scan streaming: O(1) header center offset + exact phase-preserving global stride
        stride = 1 if crop_xy_world_m is not None else max(1, (raw_point_count + max_points - 1) // max_points)
        cx_hdr = 0.5 * (float(hdr.x_min) + float(hdr.x_max)) * to_m
        cy_hdr = 0.5 * (float(hdr.y_min) + float(hdr.y_max)) * to_m
        cz_hdr = float(hdr.z_min) * to_m

        xyz_chunks = []
        rgb_chunks = []
        int_chunks = []
        lbl_chunks = []

        seen = 0
        chunk_size = 2_000_000
        for chunk in reader.chunk_iterator(chunk_size):
            n_chunk = len(chunk)
            if crop_xy_world_m is not None:
                wx_min, wx_max, wy_min, wy_max = crop_xy_world_m
                x_m = np.asarray(chunk.x, dtype=np.float64) * to_m
                y_m = np.asarray(chunk.y, dtype=np.float64) * to_m
                mask = (x_m >= wx_min) & (x_m <= wx_max) & (y_m >= wy_min) & (y_m <= wy_max)
                seen += n_chunk
                if not np.any(mask):
                    continue
                sub = chunk[mask]
                sx = x_m[mask]
                sy = y_m[mask]
                sz = np.asarray(sub.z, dtype=np.float64) * to_m
                # Keep world meters temporarily until final AOI centering
                xyz_chunks.append(np.stack([sx, sy, sz], axis=1))
            else:
                if stride > 1:
                    phase = (stride - (seen % stride)) % stride
                    seen += n_chunk
                    if phase >= n_chunk:
                        continue
                    sub = chunk[phase::stride]
                else:
                    seen += n_chunk
                    sub = chunk

                sx = np.asarray(sub.x, dtype=np.float64) * to_m - cx_hdr
                sy = np.asarray(sub.y, dtype=np.float64) * to_m - cy_hdr
                sz = np.asarray(sub.z, dtype=np.float64) * to_m - cz_hdr
                xyz_chunks.append(np.stack([sx, sy, sz], axis=1).astype(np.float32))

            if has_rgb:
                r = np.asarray(sub.red, dtype=np.float32)
                g = np.asarray(sub.green, dtype=np.float32)
                b = np.asarray(sub.blue, dtype=np.float32)
                rgb_chunks.append(np.stack([r, g, b], axis=1))
            if has_intensity:
                int_chunks.append(np.asarray(sub.intensity, dtype=np.float32))
            if has_cls:
                lbl_chunks.append(map_asprs_to_survai(np.asarray(sub.classification, dtype=np.uint8)))

    if not xyz_chunks:
        raise ValueError("No points found inside requested region/crop")

    if crop_xy_world_m is not None:
        all_world = np.vstack(xyz_chunks)
        if all_world.shape[0] > max_points:
            aoi_stride = max(1, (all_world.shape[0] + max_points - 1) // max_points)
            keep = slice(None, None, aoi_stride)
            all_world = all_world[keep]
            rgb_raw = np.vstack(rgb_chunks)[keep] if rgb_chunks else None
            int_raw = np.concatenate(int_chunks)[keep] if int_chunks else None
            labels = np.concatenate(lbl_chunks)[keep] if lbl_chunks else np.zeros(all_world.shape[0], dtype=np.uint8)
        else:
            rgb_raw = np.vstack(rgb_chunks) if rgb_chunks else None
            int_raw = np.concatenate(int_chunks) if int_chunks else None
            labels = np.concatenate(lbl_chunks) if lbl_chunks else np.zeros(all_world.shape[0], dtype=np.uint8)

        cx = float(np.mean(all_world[:, 0]))
        cy = float(np.mean(all_world[:, 1]))
        cz = float(np.min(all_world[:, 2]))
        positions = np.stack(
            [all_world[:, 0] - cx, all_world[:, 1] - cy, all_world[:, 2] - cz],
            axis=1,
        ).astype(np.float32)
    else:
        cx, cy, cz = cx_hdr, cy_hdr, cz_hdr
        positions = np.vstack(xyz_chunks).astype(np.float32)
        rgb_raw = np.vstack(rgb_chunks) if rgb_chunks else None
        int_raw = np.concatenate(int_chunks) if int_chunks else None
        labels = np.concatenate(lbl_chunks) if lbl_chunks else np.zeros(positions.shape[0], dtype=np.uint8)

    if has_rgb and rgb_raw is not None:
        rmax = float(rgb_raw.max(initial=0.0))
        scale = 256.0 if rmax > 255.0 else 1.0
        rgb = np.clip(rgb_raw / scale, 0, 255).astype(np.uint8)
    else:
        z_norm = (positions[:, 2] - positions[:, 2].min()) / max(1e-5, positions[:, 2].max() - positions[:, 2].min())
        gray = np.clip((z_norm * 160 + 70), 40, 230).astype(np.uint8)
        rgb = np.stack([gray, gray, gray], axis=1)

    if has_intensity and int_raw is not None:
        imax = float(int_raw.max(initial=1.0))
        intensity = (int_raw / imax).astype(np.float32) if imax > 1.0 else np.clip(int_raw, 0.0, 1.0).astype(np.float32)
    else:
        intensity = np.full(positions.shape[0], 0.5, dtype=np.float32)

    meta = save_npz_cache(npz_path, positions, rgb, intensity, labels)
    meta["offset"] = [cx, cy, cz]
    meta["raw_point_count"] = raw_point_count
    meta["decimation_stride"] = stride
    meta["source_unit"] = source_unit
    meta["has_rgb"] = bool(has_rgb)
    meta["has_intensity"] = bool(has_intensity)
    meta["has_labels"] = bool(np.any(labels > 0))
    return meta


def compute_class_counts(labels: np.ndarray) -> Dict[str, int]:
    """Return {str(class_id): count} dictionary."""
    unique, counts = np.unique(labels, return_counts=True)
    return {str(int(k)): int(v) for k, v in zip(unique, counts)}


def save_label_array(path: Path, labels: np.ndarray) -> Tuple[int, Dict[str, int]]:
    """Save per-point uint8 classification array and return (num_labeled, class_counts)."""
    arr = np.asarray(labels, dtype=np.uint8)
    np.save(path, arr)
    num_labeled = int(np.sum(arr > 0))
    return num_labeled, compute_class_counts(arr)


def load_label_array(path: Path, expected_count: int) -> np.ndarray:
    """Load per-point uint8 classification array safely."""
    if not path.exists():
        return np.zeros(expected_count, dtype=np.uint8)
    arr = np.load(path).astype(np.uint8)
    if arr.shape[0] != expected_count:
        out = np.zeros(expected_count, dtype=np.uint8)
        n = min(expected_count, arr.shape[0])
        out[:n] = arr[:n]
        return out
    return arr


def pack_binary_pointcloud(
    npz_path: Path,
    classification_override: Optional[np.ndarray] = None,
    confidence_override: Optional[np.ndarray] = None,
    disagreement_mask: Optional[np.ndarray] = None,
) -> bytes:
    """Pack point cloud arrays into a compact binary stream for direct WebGL mounting.

    Header (24 bytes little-endian):
      uint32 magic = 0x53555256 ('SURV')
      uint32 version = 1
      uint32 point_count
      uint32 flags (bit 0: has_disagreement)
      float32 min_z
      float32 max_z

    Payload (contiguous, exact sizes):
      positions:      N * 3 * float32
      rgb:            N * 3 * uint8
      intensity:      N * 1 * float32
      classification: N * 1 * uint8
      confidence:     N * 1 * float32
      disagreement:   N * 1 * uint8  (always included, 0 if not requested)
    """
    data = load_npz_cache(npz_path)
    pos = np.ascontiguousarray(data["positions"], dtype=np.float32)
    rgb = np.ascontiguousarray(data["rgb"], dtype=np.uint8)
    inten = np.ascontiguousarray(data["intensity"], dtype=np.float32)
    n = int(pos.shape[0])

    cls = (
        np.ascontiguousarray(classification_override, dtype=np.uint8)
        if classification_override is not None
        else np.ascontiguousarray(data["labels"], dtype=np.uint8)
    )
    conf = (
        np.ascontiguousarray(confidence_override, dtype=np.float32)
        if confidence_override is not None
        else np.ones(n, dtype=np.float32)
    )
    disagree = (
        np.ascontiguousarray(disagreement_mask, dtype=np.uint8)
        if disagreement_mask is not None
        else np.zeros(n, dtype=np.uint8)
    )

    min_z = float(pos[:, 2].min()) if n > 0 else 0.0
    max_z = float(pos[:, 2].max()) if n > 0 else 1.0
    flags = 1 if disagreement_mask is not None else 0

    header = struct.pack("<IIIIff", BINARY_MAGIC, BINARY_VERSION, n, flags, min_z, max_z)
    return (
        header
        + pos.tobytes()
        + rgb.tobytes()
        + inten.tobytes()
        + cls.tobytes()
        + conf.tobytes()
        + disagree.tobytes()
    )

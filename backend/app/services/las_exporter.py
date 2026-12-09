"""Classified LAS 1.4 exporter preserving RGB, intensity, CRS offset, and ASPRS classes."""

from pathlib import Path
from typing import Sequence

import numpy as np

from app.core.units import meters_to_unit_factor, normalize_unit
from app.services.pointcloud_io import load_npz_cache
from app.services.synthetic_lidar import write_las_file


def export_classified_las(
    out_path: Path,
    npz_path: Path,
    labels: np.ndarray,
    offset: Sequence[float] = (624500.0, 4832100.0, 142.0),
    unit: str = "intl_ft",
) -> Path:
    scale = meters_to_unit_factor(normalize_unit(unit))
    data = load_npz_cache(npz_path)
    write_las_file(
        path=out_path,
        positions=data["positions"] * scale,
        rgb=data["rgb"],
        intensity=data["intensity"],
        labels=labels,
        offset=(float(offset[0]) * scale, float(offset[1]) * scale, float(offset[2]) * scale),
    )
    return out_path

"""Shared ASPRS + Civil Engineering class definitions and dataset mappings."""

from dataclasses import dataclass
from typing import Dict, List


@dataclass(frozen=True)
class ClassDef:
    id: int
    name: str
    shortcut: str
    hex_color: str
    cad_layer: str
    asprs_code: int


CLASS_DEFINITIONS: List[ClassDef] = [
    ClassDef(*row)
    for row in (
        (0, "Unclassified", "0", "#64748b", "V-MISC-UNCL", 1),
        (1, "Ground", "1", "#a16207", "V-TOPO-GRND", 2),
        (2, "Road Surface", "2", "#475569", "V-ROAD-ASPH", 11),
        (3, "Curb", "3", "#f59e0b", "V-ROAD-CURB-FL", 17),
        (4, "Sidewalk", "4", "#94a3b8", "V-ROAD-SWLK", 18),
        (5, "Building", "5", "#06b6d4", "V-BLDG-OTLN", 6),
        (6, "Vegetation", "6", "#22c55e", "V-SITE-VEGE", 5),
        (7, "Utility Pole", "7", "#ec4899", "V-UTIL-POLE", 15),
        (8, "Overhead Wire", "8", "#ef4444", "V-UTIL-OHWR", 14),
        (9, "Traffic Sign", "9", "#eab308", "V-ROAD-SIGN", 16),
        (10, "Vehicle", "-", "#8b5cf6", "V-MISC-VEHC", 19),
    )
]

NUM_CLASSES = len(CLASS_DEFINITIONS)
CLASS_BY_ID: Dict[int, ClassDef] = {c.id: c for c in CLASS_DEFINITIONS}
CLASS_NAMES: List[str] = [c.name for c in CLASS_DEFINITIONS]

ASPRS_TO_SURVAI: Dict[int, int] = {
    0: 0, 1: 0, 2: 1, 3: 6, 4: 6, 5: 6, 6: 5, 7: 0, 9: 1,
    10: 2, 11: 2, 13: 8, 14: 8, 15: 7, 16: 9, 17: 3, 18: 4, 19: 10,
}
SURVAI_TO_ASPRS: Dict[int, int] = {c.id: c.asprs_code for c in CLASS_DEFINITIONS}


def map_asprs_to_survai(raw_codes):
    """Vectorized mapping of ASPRS LAS codes (or 0-10 native IDs) to SURV.AI IDs."""
    import numpy as np

    arr = np.asarray(raw_codes, dtype=np.int32)
    out = np.zeros_like(arr, dtype=np.uint8)
    for k, v in ASPRS_TO_SURVAI.items():
        out[arr == k] = v
    custom = (arr >= 64) & (arr <= 255)
    out[custom] = arr[custom].astype(np.uint8)
    return out


_CATALOG_SPECS = [
    (
        "toronto3d", "Toronto-3D",
        "Large-scale urban mobile laser scanning (MLS) benchmark covering 1 km of Avenue Road in Toronto (~78.3M points, 8 semantic classes).",
        "Teledyne Optech Maverick MLS", "78.3M pts", "CC BY-NC-SA 4.0",
        ["Road", "Road Marking", "Natural", "Building", "Utility Line", "Pole", "Car", "Fence"],
        {"0 (Unclassified)": 0, "1 (Road)": 2, "2 (Road Marking)": 2, "3 (Natural/Veg)": 6, "4 (Building)": 5, "5 (Utility Line)": 8, "6 (Pole)": 7, "7 (Car)": 10, "8 (Fence)": 3},
        "https://github.com/WeikaiTan/Toronto-3D",
    ),
    (
        "semantic3d", "Semantic3D",
        "Terrestrial laser scanning (TLS) benchmark across European urban & rural scenes (>4B points, 8 classes).",
        "Terrestrial Laser Scanner", "4.0B pts", "CC BY-NC-SA 4.0",
        ["Man-made Terrain", "Natural Terrain", "High Veg", "Low Veg", "Buildings", "Hard Scape", "Scanning Artefacts", "Cars"],
        {"1 (Man-made Terrain)": 2, "2 (Natural Terrain)": 1, "3 (High Veg)": 6, "4 (Low Veg)": 6, "5 (Buildings)": 5, "6 (Hard Scape)": 3, "7 (Scanning Artefacts)": 0, "8 (Cars)": 10},
        "https://www.semantic3d.net/",
    ),
    (
        "semantickitti", "SemanticKITTI",
        "360° Velodyne HDL-64E automotive LiDAR sequences across Karlsruhe, Germany (22 sequences, 25 classes).",
        "Velodyne HDL-64E", "4.5B pts", "CC BY-NC-SA 4.0",
        ["Road", "Sidewalk", "Parking", "Building", "Vegetation", "Pole", "Traffic Sign", "Car"],
        {"40 (Road)": 2, "48 (Sidewalk)": 4, "50 (Building)": 5, "70 (Vegetation)": 6, "80 (Pole)": 7, "81 (Traffic Sign)": 9, "10 (Car)": 10, "72 (Terrain)": 1},
        "http://www.semantic-kitti.org/",
    ),
]

PUBLIC_DATASET_CATALOG = [
    dict(
        zip(
            ("id", "name", "description", "sensor", "point_count_label", "license", "classes", "class_mapping", "source_url"),
            spec,
        )
    )
    for spec in _CATALOG_SPECS
]

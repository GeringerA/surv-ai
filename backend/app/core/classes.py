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
    ClassDef(0, "Unclassified", "0", "#64748b", "V-MISC-UNCL", 1),
    ClassDef(1, "Ground", "1", "#a16207", "V-TOPO-GRND", 2),
    ClassDef(2, "Road Surface", "2", "#475569", "V-ROAD-ASPH", 11),
    ClassDef(3, "Curb", "3", "#f59e0b", "V-ROAD-CURB-FL", 17),
    ClassDef(4, "Sidewalk", "4", "#94a3b8", "V-ROAD-SWLK", 18),
    ClassDef(5, "Building", "5", "#06b6d4", "V-BLDG-OTLN", 6),
    ClassDef(6, "Vegetation", "6", "#22c55e", "V-SITE-VEGE", 5),
    ClassDef(7, "Utility Pole", "7", "#ec4899", "V-UTIL-POLE", 15),
    ClassDef(8, "Overhead Wire", "8", "#ef4444", "V-UTIL-OHWR", 14),
    ClassDef(9, "Traffic Sign", "9", "#eab308", "V-ROAD-SIGN", 16),
    ClassDef(10, "Vehicle", "-", "#8b5cf6", "V-MISC-VEHC", 19),
]

NUM_CLASSES = len(CLASS_DEFINITIONS)

CLASS_BY_ID: Dict[int, ClassDef] = {c.id: c for c in CLASS_DEFINITIONS}
CLASS_NAMES: List[str] = [c.name for c in CLASS_DEFINITIONS]

# Standard ASPRS LAS classification -> SURV.AI class ID
ASPRS_TO_SURVAI: Dict[int, int] = {
    0: 0,   # Never classified
    1: 0,   # Unassigned
    2: 1,   # Ground
    3: 6,   # Low Vegetation
    4: 6,   # Medium Vegetation
    5: 6,   # High Vegetation
    6: 5,   # Building
    7: 0,   # Low Point (noise)
    9: 1,   # Water -> Ground-level surface
    10: 2,  # Rail -> Transportation corridor
    11: 2,  # Road Surface
    13: 8,  # Wire - Guard
    14: 8,  # Wire - Conductor
    15: 7,  # Transmission Tower / Pole
    16: 9,  # Wire-structure Connector / Sign
    17: 3,  # Bridge Deck / Curb extension
    18: 4,  # High Noise / Sidewalk custom
    19: 10, # Vehicle custom
}

SURVAI_TO_ASPRS: Dict[int, int] = {c.id: c.asprs_code for c in CLASS_DEFINITIONS}


def map_asprs_to_survai(raw_codes):
    """Vectorized mapping of ASPRS LAS codes (or 0-10 native IDs) to SURV.AI IDs."""
    import numpy as np

    arr = np.asarray(raw_codes, dtype=np.int32)
    out = np.zeros_like(arr, dtype=np.uint8)
    for k, v in ASPRS_TO_SURVAI.items():
        out[arr == k] = v
    # Preserve custom user classes 64-255 if present
    custom_mask = (arr >= 64) & (arr <= 255)
    out[custom_mask] = arr[custom_mask].astype(np.uint8)
    return out


PUBLIC_DATASET_CATALOG = [
    {
        "id": "toronto3d",
        "name": "Toronto-3D",
        "description": "Large-scale urban mobile laser scanning (MLS) benchmark covering 1 km of Avenue Road in Toronto (~78.3M points, 8 semantic classes).",
        "sensor": "Teledyne Optech Maverick MLS",
        "point_count_label": "78.3M pts",
        "license": "CC BY-NC-SA 4.0",
        "classes": ["Road", "Road Marking", "Natural", "Building", "Utility Line", "Pole", "Car", "Fence"],
        "class_mapping": {
            "0 (Unclassified)": 0,
            "1 (Road)": 2,
            "2 (Road Marking)": 2,
            "3 (Natural/Veg)": 6,
            "4 (Building)": 5,
            "5 (Utility Line)": 8,
            "6 (Pole)": 7,
            "7 (Car)": 10,
            "8 (Fence)": 3,
        },
        "source_url": "https://github.com/WeikaiTan/Toronto-3D",
    },
    {
        "id": "semantic3d",
        "name": "Semantic3D",
        "description": "Terrestrial laser scanning (TLS) benchmark across European urban & rural scenes (>4B points, 8 classes).",
        "sensor": "Terrestrial Laser Scanner",
        "point_count_label": "4.0B pts",
        "license": "CC BY-NC-SA 4.0",
        "classes": ["Man-made Terrain", "Natural Terrain", "High Veg", "Low Veg", "Buildings", "Hard Scape", "Scanning Artefacts", "Cars"],
        "class_mapping": {
            "1 (Man-made Terrain)": 2,
            "2 (Natural Terrain)": 1,
            "3 (High Veg)": 6,
            "4 (Low Veg)": 6,
            "5 (Buildings)": 5,
            "6 (Hard Scape)": 3,
            "7 (Scanning Artefacts)": 0,
            "8 (Cars)": 10,
        },
        "source_url": "https://www.semantic3d.net/",
    },
    {
        "id": "semantickitti",
        "name": "SemanticKITTI",
        "description": "360° Velodyne HDL-64E automotive LiDAR sequences across Karlsruhe, Germany (22 sequences, 25 classes).",
        "sensor": "Velodyne HDL-64E",
        "point_count_label": "4.5B pts",
        "license": "CC BY-NC-SA 4.0",
        "classes": ["Road", "Sidewalk", "Parking", "Building", "Vegetation", "Pole", "Traffic Sign", "Car"],
        "class_mapping": {
            "40 (Road)": 2,
            "48 (Sidewalk)": 4,
            "50 (Building)": 5,
            "70 (Vegetation)": 6,
            "80 (Pole)": 7,
            "81 (Traffic Sign)": 9,
            "10 (Car)": 10,
            "72 (Terrain)": 1,
        },
        "source_url": "http://www.semantic-kitti.org/",
    },
]

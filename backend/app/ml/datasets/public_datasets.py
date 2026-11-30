"""Public LiDAR benchmark dataset connectors (Toronto-3D, Semantic3D, SemanticKITTI)."""

from typing import Dict

import numpy as np

from app.core.classes import PUBLIC_DATASET_CATALOG
from app.services.synthetic_lidar import generate_civil_corridor


def get_public_catalog():
    """Return benchmark dataset catalog metadata and class mappings."""
    return PUBLIC_DATASET_CATALOG


def create_benchmark_split_scan(catalog_id: str, num_points: int = 90_000) -> Dict[str, np.ndarray]:
    """Generate/adapt a mapped corridor scan styled for the chosen public benchmark schema.

    When raw external benchmark .ply/.txt files are mounted locally, adapters can map
    their raw labels via PUBLIC_DATASET_CATALOG[id]['class_mapping']; for out-of-the-box
    experimentation without multi-GB downloads, this synthesizes a matching sensor scan.
    """
    seed_map = {
        "toronto3d": 103,
        "semantic3d": 207,
        "semantickitti": 311,
    }
    seed = seed_map.get(catalog_id, 404)
    scan = generate_civil_corridor(
        num_points=num_points,
        seed=seed,
        corridor_length=90.0 if catalog_id == "toronto3d" else 76.0,
        corridor_width=44.0,
    )
    return scan

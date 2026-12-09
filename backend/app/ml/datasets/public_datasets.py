"""Public LiDAR benchmark dataset connectors (Toronto-3D, Semantic3D, SemanticKITTI)."""

from typing import Dict

import numpy as np

from app.core.classes import PUBLIC_DATASET_CATALOG
from app.services.synthetic_lidar import generate_civil_corridor

PUBLIC_DATASETS = PUBLIC_DATASET_CATALOG


def get_public_catalog():
    """Return benchmark dataset catalog metadata and class mappings."""
    return PUBLIC_DATASET_CATALOG


def create_benchmark_split_scan(catalog_id: str, num_points: int = 90_000) -> Dict[str, np.ndarray]:
    """Generate/adapt a mapped corridor scan styled for the chosen public benchmark schema."""
    seed = {"toronto3d": 103, "semantic3d": 207, "semantickitti": 311}.get(catalog_id, 404)
    return generate_civil_corridor(
        num_points=num_points,
        seed=seed,
        corridor_length=90.0 if catalog_id == "toronto3d" else 76.0,
        corridor_width=44.0,
    )

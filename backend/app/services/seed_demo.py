"""Idempotent startup seeding for default annotators, demo LiDAR corridor, and baseline dataset."""

import uuid

import numpy as np
from sqlalchemy.orm import Session

from app.core.config import settings
from app.models.entities import Annotator, Dataset, PointCloud, PointLabelLayer, Project
from app.services.pointcloud_io import compute_class_counts, save_label_array, save_npz_cache
from app.services.synthetic_lidar import generate_civil_corridor, write_las_file


def create_pointcloud_from_arrays(
    db: Session,
    project_id: str,
    name: str,
    filename: str,
    positions: np.ndarray,
    rgb: np.ndarray,
    intensity: np.ndarray,
    labels: np.ndarray,
    seed_consensus_pair: bool = False,
) -> PointCloud:
    pc_id = str(uuid.uuid4())
    las_path = settings.pointclouds_dir / f"{pc_id}.las"
    npz_path = settings.pointclouds_dir / f"{pc_id}.npz"

    write_las_file(las_path, positions, rgb, intensity, labels)
    meta = save_npz_cache(npz_path, positions, rgb, intensity, labels)

    pc = PointCloud(
        id=pc_id,
        project_id=project_id,
        name=name,
        filename=filename,
        file_path=str(las_path),
        npz_path=str(npz_path),
        point_count=meta["point_count"],
        bounds_min=meta["bounds_min"],
        bounds_max=meta["bounds_max"],
        offset=[624500.0, 4832100.0, 142.0],
        has_rgb=True,
        has_intensity=True,
        has_labels=bool(np.any(labels > 0)),
        status="ready",
    )
    db.add(pc)
    db.flush()

    # Primary annotator label layer
    l1_path = settings.labels_dir / f"{pc_id}_lead-surveyor.npy"
    n1, c1 = save_label_array(l1_path, labels)
    db.add(
        PointLabelLayer(
            point_cloud_id=pc_id,
            annotator_id="lead-surveyor",
            labels_path=str(l1_path),
            num_labeled=n1,
            class_counts=c1,
        )
    )

    if seed_consensus_pair:
        # Secondary annotator with ~8% realistic boundary noise for Multi-Annotator Consensus
        rng = np.random.default_rng(99)
        lbl2 = labels.copy()
        noise_mask = rng.random(lbl2.shape[0]) < 0.08
        # Typical human ambiguity: Ground<->Sidewalk, Curb<->Road, Pole<->Sign
        swap_map = {1: 4, 4: 1, 3: 2, 2: 3, 7: 9, 9: 7, 6: 1}
        for k, v in swap_map.items():
            lbl2[noise_mask & (labels == k)] = v
        l2_path = settings.labels_dir / f"{pc_id}_ml-engineer.npy"
        n2, c2 = save_label_array(l2_path, lbl2)
        db.add(
            PointLabelLayer(
                point_cloud_id=pc_id,
                annotator_id="ml-engineer",
                labels_path=str(l2_path),
                num_labeled=n2,
                class_counts=c2,
            )
        )

    return pc


def seed_initial_data(db: Session) -> None:
    """Seed default annotators, Oakridge Corridor Survey project, and starter dataset once."""
    if not db.query(Annotator).filter(Annotator.id == "lead-surveyor").first():
        db.add(Annotator(id="lead-surveyor", name="Lead Surveyor", role="PLS / CAD Lead", color="#06b6d4"))
    if not db.query(Annotator).filter(Annotator.id == "ml-engineer").first():
        db.add(Annotator(id="ml-engineer", name="ML Engineer", role="QA / Reviewer", color="#f59e0b"))
    db.commit()

    if db.query(Project).count() > 0:
        return

    proj = Project(
        name="Oakridge Corridor Survey",
        description="Mobile LiDAR corridor scan with roadway crown, raised curbs, utility poles, catenary spans, and building facades.",
        crs="EPSG:26917 (NAD83 / UTM 17N)",
    )
    db.add(proj)
    db.flush()

    scan = generate_civil_corridor(num_points=90_000, seed=42)
    pc = create_pointcloud_from_arrays(
        db=db,
        project_id=proj.id,
        name="Oakridge Ave - Tile 01",
        filename="oakridge_corridor_tile01.las",
        positions=scan["positions"],
        rgb=scan["rgb"],
        intensity=scan["intensity"],
        labels=scan["labels"],
        seed_consensus_pair=True,
    )

    dist = compute_class_counts(scan["labels"])
    ds = Dataset(
        name="Oakridge Civil Corridor v1",
        description="Starter labeled corridor dataset ready for PointNet++ and Voxel 3D U-Net training.",
        point_cloud_ids=[pc.id],
        train_ratio=0.7,
        val_ratio=0.15,
        test_ratio=0.15,
        class_distribution=dist,
        total_points=pc.point_count,
        source_type="custom",
    )
    db.add(ds)
    db.commit()

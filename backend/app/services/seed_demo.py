"""Idempotent startup seeding for default annotators, demo LiDAR corridor, and baseline dataset."""

from __future__ import annotations

import uuid

import numpy as np
from sqlalchemy.orm import Session

from app.core.auth import ROLE_COLORS, hash_password
from app.core.config import settings
from app.models.entities import Annotator, Dataset, PointCloud, PointLabelLayer, Project, UserAccount
from app.services.pointcloud_io import compute_class_counts, save_label_array, save_npz_cache
from app.services.seed_gen8_gx1 import seed_gen8_gx1_project
from app.services.synthetic_lidar import generate_civil_corridor, write_las_file


def _add_label_layer(db: Session, pc_id: str, annotator_id: str, labels: np.ndarray) -> None:
    path = settings.labels_dir / f"{pc_id}_{annotator_id}.npy"
    n_lbl, counts = save_label_array(path, labels)
    db.add(PointLabelLayer(point_cloud_id=pc_id, annotator_id=annotator_id, labels_path=str(path), num_labeled=n_lbl, class_counts=counts))


def create_pointcloud_from_arrays(
    db: Session, project_id: str, name: str, filename: str,
    positions: np.ndarray, rgb: np.ndarray, intensity: np.ndarray, labels: np.ndarray,
    seed_consensus_pair: bool = False,
) -> PointCloud:
    pc_id = str(uuid.uuid4())
    las_path = settings.pointclouds_dir / f"{pc_id}.las"
    npz_path = settings.pointclouds_dir / f"{pc_id}.npz"
    write_las_file(las_path, positions, rgb, intensity, labels)
    meta = save_npz_cache(npz_path, positions, rgb, intensity, labels)

    pc = PointCloud(
        id=pc_id, project_id=project_id, name=name, filename=filename,
        file_path=str(las_path), npz_path=str(npz_path), point_count=meta["point_count"],
        bounds_min=meta["bounds_min"], bounds_max=meta["bounds_max"],
        offset=[624500.0, 4832100.0, 142.0], has_rgb=True, has_intensity=True,
        has_labels=bool(np.any(labels > 0)), status="ready",
    )
    db.add(pc)
    db.flush()
    _add_label_layer(db, pc_id, "lead-surveyor", labels)

    if seed_consensus_pair:
        rng = np.random.default_rng(99)
        lbl2 = labels.copy()
        noise = rng.random(lbl2.shape[0]) < 0.08
        for k, v in {1: 4, 4: 1, 3: 2, 2: 3, 7: 9, 9: 7, 6: 1}.items():
            lbl2[noise & (labels == k)] = v
        _add_label_layer(db, pc_id, "ml-engineer", lbl2)
    return pc


def seed_initial_data(db: Session) -> None:
    """Seed default annotators, Oakridge Corridor Survey project, and starter dataset once."""
    for aid, name, role, color in (
        ("lead-surveyor", "Lead Surveyor", "PLS / CAD Lead", "#06b6d4"),
        ("ml-engineer", "ML Engineer", "QA / Reviewer", "#f59e0b"),
    ):
        if not db.query(Annotator).filter(Annotator.id == aid).first():
            db.add(Annotator(id=aid, name=name, role=role, color=color))
    # Seed AI labeling agent account idempotently (human owner is assigned to the first registered user)
    if not db.query(UserAccount).filter(UserAccount.email == "gen9-agent@surv.ai").first():
        db.add(UserAccount(
            id="gen9-paint-agent",
            email="gen9-agent@surv.ai",
            display_name="Gen-9 Agent",
            password_hash=hash_password("agent-service-disabled-login"),
            global_role="agent",
            avatar_color=ROLE_COLORS["agent"],
            is_active=True,
            is_agent=True,
        ))
    db.commit()
    seed_gen8_gx1_project(db)
    if db.query(Project).count() > 1:
        return
    if db.query(Project).filter(Project.name == "Oakridge Corridor Survey").first():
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
        db=db, project_id=proj.id, name="Oakridge Ave - Tile 01", filename="oakridge_corridor_tile01.las",
        positions=scan["positions"], rgb=scan["rgb"], intensity=scan["intensity"], labels=scan["labels"],
        seed_consensus_pair=True,
    )
    db.add(Dataset(
        name="Oakridge Civil Corridor v1",
        description="Starter labeled corridor dataset ready for PointNet++ and Voxel 3D U-Net training.",
        point_cloud_ids=[pc.id], train_ratio=0.7, val_ratio=0.15, test_ratio=0.15,
        class_distribution=compute_class_counts(scan["labels"]), total_points=pc.point_count,
        source_type="custom",
    ))
    db.commit()

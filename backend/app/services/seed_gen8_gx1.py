"""Idempotent seeder loading pre-baked Gen-8 GX1 tiles & V3 CAD breaklines into SURV.AI DB."""

from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Optional

import numpy as np
from sqlalchemy.orm import Session

from app.ml.vectorization.fit_metrics import evaluate_geometry_against_cloud, polyline_length_m
from app.models.entities import Dataset, GeometricAnnotation, PointCloud, PointLabelLayer, Project
from app.services.pointcloud_io import compute_class_counts, save_label_array, save_npz_cache
from app.services.synthetic_lidar import write_las_file

DEMO_DIR = Path(r"C:\Users\PC\.gemini\antigravity\scratch\survai\frontend\public\demo")
GX1_PROJECT_NAME = "GX1 Colorado Springs — Gen-8 Survey"


def seed_gen8_gx1_project(db: Session) -> Optional[Project]:
    """Register GX1 X_NW_02 & V_W_03 demo scans + Gen-8 V3 breaklines if not already present."""
    existing = db.query(Project).filter(Project.name == GX1_PROJECT_NAME).first()
    if existing:
        return existing
    demo_files = [DEMO_DIR / "x_nw_02_demo.json", DEMO_DIR / "v_w_03_demo.json"]
    if not all(p.exists() for p in demo_files):
        return None

    proj = Project(
        name=GX1_PROJECT_NAME,
        description="Real mobile/handheld LiDAR tiles from Colorado Springs (Blind Test X_NW_02 & Validation V_W_03) with Gen-8 V3 4-line + ALTA CAD proposals.",
        crs="Local SLAM (m) — Control Verification Pending",
    )
    db.add(proj)
    db.flush()

    created_ids: list[str] = []
    agg_counts: dict[str, int] = {}
    tot_pts = 0
    for dp in demo_files:
        payload = json.loads(dp.read_text(encoding="utf-8"))
        pts = payload["points"]
        arr = np.asarray(pts, dtype=np.float32)
        pos = arr[:, :3].astype(np.float32)
        rgb = np.clip(arr[:, 3:6], 0, 255).astype(np.uint8)
        inten = np.clip(arr[:, 6] / 1000.0, 0.0, 1.0).astype(np.float32)
        labels = arr[:, 7].astype(np.uint8)

        pc_id = str(uuid.uuid4())
        las_path = Path(proj.id)
        from app.core.config import settings
        las_file = settings.pointclouds_dir / f"{pc_id}.las"
        npz_file = settings.pointclouds_dir / f"{pc_id}.npz"
        write_las_file(las_file, pos, rgb, inten, labels)
        meta = save_npz_cache(npz_file, pos, rgb, inten, labels)

        pc = PointCloud(
            id=pc_id,
            project_id=proj.id,
            name=payload["name"],
            filename=f"{payload['tile_id']}.las",
            file_path=str(las_file),
            npz_path=str(npz_file),
            point_count=meta["point_count"],
            bounds_min=meta["bounds_min"],
            bounds_max=meta["bounds_max"],
            offset=payload.get("offset", [0.0, 0.0, 0.0]),
            has_rgb=True,
            has_intensity=True,
            has_labels=bool(np.any(labels > 0)),
            source_unit="m",
            status="ready",
        )
        db.add(pc)
        db.flush()

        for ann_id in ("lead-surveyor", "ai"):
            lbl_path = settings.labels_dir / f"{pc_id}_{ann_id}.npy"
            n_lbl, counts = save_label_array(lbl_path, labels)
            db.add(PointLabelLayer(point_cloud_id=pc_id, annotator_id=ann_id, labels_path=str(lbl_path), num_labeled=n_lbl, class_counts=counts))

        for g in payload.get("geometries", []):
            geom_d = g["geometry"]
            attrs = dict(g.get("attributes") or {})
            attrs["fit"] = evaluate_geometry_against_cloud(geom_d, g["annotation_type"], int(g["class_id"]), pos, labels)
            if g["annotation_type"] == "polyline" and len(geom_d.get("vertices") or []) >= 2:
                attrs["length_m"] = round(polyline_length_m(np.asarray(geom_d["vertices"], dtype=np.float32), closed=False), 2)
            db.add(
                GeometricAnnotation(
                    point_cloud_id=pc_id,
                    annotator_id="ai",
                    annotation_type=g["annotation_type"],
                    class_id=int(g["class_id"]),
                    instance_id=int(g.get("instance_id", 1)),
                    label=g["label"],
                    geometry=geom_d,
                    attributes=attrs,
                    confidence=float(g.get("confidence", 0.78)),
                    source="ai",
                    review_status="unreviewed",
                    original_geometry=geom_d,
                    edit_count=0,
                )
            )
        created_ids.append(pc_id)
        tot_pts += meta["point_count"]
        for k, v in compute_class_counts(labels).items():
            agg_counts[k] = agg_counts.get(k, 0) + v

    db.add(
        Dataset(
            name="GX1 Gen-8 Demo Scans",
            description="Pre-loaded Colorado Springs mobile LiDAR tiles (X_NW_02 & V_W_03).",
            point_cloud_ids=created_ids,
            train_ratio=0.7,
            val_ratio=0.15,
            test_ratio=0.15,
            class_distribution=agg_counts,
            total_points=tot_pts,
            source_type="custom",
        )
    )
    db.commit()
    return proj

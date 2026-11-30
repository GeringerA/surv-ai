"""Dataset management and public LiDAR benchmark import routes."""

from pathlib import Path
from typing import Dict, List

import numpy as np
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app.core.database import get_db
from app.ml.datasets.public_datasets import create_benchmark_split_scan, get_public_catalog
from app.models.entities import Dataset, PointCloud, PointLabelLayer, Project
from app.schemas.api import DatasetCreate, DatasetOut, PublicDatasetImportRequest
from app.services.pointcloud_io import compute_class_counts, load_label_array, load_npz_cache
from app.services.seed_demo import create_pointcloud_from_arrays

router = APIRouter(prefix="/api/datasets", tags=["datasets"])


@router.get("", response_model=List[DatasetOut])
def list_datasets(db: Session = Depends(get_db)):
    return db.query(Dataset).order_by(Dataset.created_at.desc()).all()


@router.get("/public-catalog")
def list_public_catalog():
    return get_public_catalog()


@router.post("", response_model=DatasetOut)
def create_dataset(payload: DatasetCreate, db: Session = Depends(get_db)):
    if not payload.point_cloud_ids:
        raise HTTPException(status_code=400, detail="Select at least one point cloud")

    agg_counts: Dict[str, int] = {}
    total_pts = 0
    for pc_id in payload.point_cloud_ids:
        pc = db.query(PointCloud).filter(PointCloud.id == pc_id).first()
        if not pc:
            raise HTTPException(status_code=404, detail=f"PointCloud {pc_id} not found")
        total_pts += pc.point_count
        layer = (
            db.query(PointLabelLayer)
            .filter(PointLabelLayer.point_cloud_id == pc_id, PointLabelLayer.annotator_id != "ai")
            .first()
        )
        if layer:
            labels = load_label_array(Path(layer.labels_path), pc.point_count)
        else:
            labels = load_npz_cache(Path(pc.npz_path))["labels"]
        for k, v in compute_class_counts(labels).items():
            agg_counts[k] = agg_counts.get(k, 0) + v

    ds = Dataset(
        name=payload.name,
        description=payload.description,
        point_cloud_ids=payload.point_cloud_ids,
        train_ratio=payload.train_ratio,
        val_ratio=payload.val_ratio,
        test_ratio=payload.test_ratio,
        class_distribution=agg_counts,
        total_points=total_pts,
        source_type=payload.source_type,
    )
    db.add(ds)
    db.commit()
    db.refresh(ds)
    return ds


@router.post("/import-public", response_model=DatasetOut)
def import_public_dataset(payload: PublicDatasetImportRequest, db: Session = Depends(get_db)):
    catalog = {item["id"]: item for item in get_public_catalog()}
    if payload.catalog_id not in catalog:
        raise HTTPException(status_code=404, detail="Unknown public dataset catalog ID")

    info = catalog[payload.catalog_id]
    proj = (
        db.query(Project).filter(Project.id == payload.project_id).first()
        if payload.project_id
        else db.query(Project).first()
    )
    if not proj:
        proj = Project(name="Public Benchmarks", description="Imported open-source LiDAR benchmarks")
        db.add(proj)
        db.flush()

    scan = create_benchmark_split_scan(payload.catalog_id, num_points=payload.num_points)
    pc = create_pointcloud_from_arrays(
        db=db,
        project_id=proj.id,
        name=f"{info['name']} Adapted Tile",
        filename=f"{payload.catalog_id}_tile01.las",
        positions=scan["positions"],
        rgb=scan["rgb"],
        intensity=scan["intensity"],
        labels=scan["labels"],
        seed_consensus_pair=False,
    )
    dist = compute_class_counts(scan["labels"])
    ds = Dataset(
        name=f"{info['name']} ({payload.num_points // 1000}k Split)",
        description=f"Imported & mapped from {info['name']} schema to SURV.AI civil classes.",
        point_cloud_ids=[pc.id],
        train_ratio=0.7,
        val_ratio=0.15,
        test_ratio=0.15,
        class_distribution=dist,
        total_points=pc.point_count,
        source_type=payload.catalog_id,
    )
    db.add(ds)
    db.commit()
    db.refresh(ds)
    return ds


@router.delete("/{dataset_id}")
def delete_dataset(dataset_id: str, db: Session = Depends(get_db)):
    ds = db.query(Dataset).filter(Dataset.id == dataset_id).first()
    if not ds:
        raise HTTPException(status_code=404, detail="Dataset not found")
    db.delete(ds)
    db.commit()
    return {"deleted": dataset_id}

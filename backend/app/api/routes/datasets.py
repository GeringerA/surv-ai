"""Dataset management and public LiDAR benchmark import routes."""

from typing import Dict, List

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app.api.routes._helpers import get_or_404, resolve_pc_labels
from app.core.database import get_db
from app.ml.datasets.public_datasets import create_benchmark_split_scan, get_public_catalog
from app.models.entities import Dataset, PointCloud, PointLabelLayer, Project
from app.schemas.api import DatasetCreate, DatasetOut, PublicDatasetImportRequest
from app.services.pointcloud_io import compute_class_counts
from app.services.seed_demo import create_pointcloud_from_arrays

router = APIRouter(prefix="/api/datasets", tags=["datasets"])


@router.get("", response_model=List[DatasetOut])
def list_datasets(db: Session = Depends(get_db)):
    return db.query(Dataset).order_by(Dataset.created_at.desc()).all()


@router.get("/public-catalog")
def list_public_catalog():
    return get_public_catalog()


@router.get("/pointcloud-label-summary")
def list_pointcloud_label_summary(db: Session = Depends(get_db)):
    """Return available label layers and labeled point counts per point cloud."""
    by_pc: Dict[str, List[Dict]] = {}
    for lyr in db.query(PointLabelLayer).all():
        by_pc.setdefault(lyr.point_cloud_id, []).append({
            "annotator_id": lyr.annotator_id,
            "num_labeled": int(lyr.num_labeled or 0),
            "class_counts": lyr.class_counts or {},
        })
    return [{"point_cloud_id": pc.id, "layers": by_pc.get(pc.id, [])} for pc in db.query(PointCloud).all()]


@router.post("", response_model=DatasetOut)
def create_dataset(payload: DatasetCreate, db: Session = Depends(get_db)):
    if not payload.point_cloud_ids:
        raise HTTPException(status_code=400, detail="Select at least one point cloud")

    agg_counts: Dict[str, int] = {}
    total_pts = 0
    for pc_id in payload.point_cloud_ids:
        pc = get_or_404(db, PointCloud, pc_id, f"PointCloud {pc_id} not found")
        total_pts += pc.point_count
        labels = resolve_pc_labels(db, pc, payload.label_source)
        for k, v in compute_class_counts(labels).items():
            agg_counts[k] = agg_counts.get(k, 0) + v

    resolved_src = (
        f"custom:{payload.label_source}"
        if payload.source_type == "custom" and payload.label_source != "auto"
        else payload.source_type
    )
    ds = Dataset(
        name=payload.name, description=payload.description, point_cloud_ids=payload.point_cloud_ids,
        train_ratio=payload.train_ratio, val_ratio=payload.val_ratio, test_ratio=payload.test_ratio,
        class_distribution=agg_counts, total_points=total_pts, source_type=resolved_src,
    )
    db.add(ds)
    db.commit()
    db.refresh(ds)
    return ds


@router.post("/import-public", response_model=DatasetOut)
def import_public_dataset(payload: PublicDatasetImportRequest, db: Session = Depends(get_db)):
    catalog = {item["id"]: item for item in get_public_catalog()}
    info = catalog.get(payload.catalog_id)
    if not info:
        raise HTTPException(status_code=404, detail="Unknown public dataset catalog ID")

    proj = db.query(Project).filter(Project.id == payload.project_id).first() if payload.project_id else db.query(Project).first()
    if not proj:
        proj = Project(name="Public Benchmarks", description="Imported open-source LiDAR benchmarks")
        db.add(proj)
        db.flush()

    scan = create_benchmark_split_scan(payload.catalog_id, num_points=payload.num_points)
    pc = create_pointcloud_from_arrays(
        db=db, project_id=proj.id, name=f"{info['name']} Adapted Tile", filename=f"{payload.catalog_id}_tile01.las",
        positions=scan["positions"], rgb=scan["rgb"], intensity=scan["intensity"], labels=scan["labels"],
        seed_consensus_pair=False,
    )
    ds = Dataset(
        name=f"{info['name']} ({payload.num_points // 1000}k Split)",
        description=f"Imported & mapped from {info['name']} schema to SURV.AI civil classes.",
        point_cloud_ids=[pc.id], train_ratio=0.7, val_ratio=0.15, test_ratio=0.15,
        class_distribution=compute_class_counts(scan["labels"]), total_points=pc.point_count,
        source_type=payload.catalog_id,
    )
    db.add(ds)
    db.commit()
    db.refresh(ds)
    return ds


@router.delete("/{dataset_id}")
def delete_dataset(dataset_id: str, db: Session = Depends(get_db)):
    ds = get_or_404(db, Dataset, dataset_id)
    db.delete(ds)
    db.commit()
    return {"deleted": dataset_id}

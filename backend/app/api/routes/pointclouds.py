"""Point cloud upload, procedural sample generation, metadata, and binary WebGL streaming."""

import shutil
import uuid
from pathlib import Path
from typing import List, Optional

import numpy as np
from fastapi import APIRouter, Depends, File, HTTPException, Query, Response, UploadFile
from sqlalchemy.orm import Session
from starlette.concurrency import run_in_threadpool

from app.core.config import settings
from app.core.database import get_db
from app.models.entities import Annotator, PointCloud, PointLabelLayer, Project
from app.schemas.api import (
    CropAoiRequest,
    GenerateSampleRequest,
    ImportLocalLasRequest,
    InspectLocalLasRequest,
    MeshBuildRequest,
    PointCloudOut,
)
from app.services.consensus import compute_consensus_metrics
from app.services.mesh_builder import (
    build_open3d_3d_mesh,
    build_survey_tin_mesh,
    get_cached_mesh,
    put_cached_mesh,
)
from app.services.pointcloud_io import (
    inspect_las_header,
    load_label_array,
    load_npz_cache,
    pack_binary_pointcloud,
    parse_uploaded_las,
    save_label_array,
)
from app.services.seed_demo import create_pointcloud_from_arrays
from app.services.synthetic_lidar import generate_civil_corridor

router = APIRouter(prefix="/api", tags=["pointclouds"])


@router.get("/projects/{project_id}/pointclouds", response_model=List[PointCloudOut])
def list_project_pointclouds(project_id: str, db: Session = Depends(get_db)):
    return (
        db.query(PointCloud)
        .filter(PointCloud.project_id == project_id)
        .order_by(PointCloud.created_at.desc())
        .all()
    )


@router.get("/pointclouds", response_model=List[PointCloudOut])
def list_all_pointclouds(db: Session = Depends(get_db)):
    return db.query(PointCloud).order_by(PointCloud.created_at.desc()).all()


def _clean_local_path(raw_path: str) -> Path:
    cleaned = raw_path.strip().strip('"').strip("'").strip()
    return Path(cleaned)


def _persist_ingested_pointcloud(
    db: Session,
    project_id: str,
    name: str,
    filename: str,
    las_path: Path,
    npz_path: Path,
    pc_id: str,
    meta: dict,
) -> PointCloud:
    from app.services.pointcloud_io import load_npz_cache

    pc = PointCloud(
        id=pc_id,
        project_id=project_id,
        name=name,
        filename=filename,
        file_path=str(las_path),
        npz_path=str(npz_path),
        point_count=meta["point_count"],
        raw_point_count=meta.get("raw_point_count", meta["point_count"]),
        bounds_min=meta["bounds_min"],
        bounds_max=meta["bounds_max"],
        offset=meta["offset"],
        has_rgb=meta["has_rgb"],
        has_intensity=meta["has_intensity"],
        has_labels=meta["has_labels"],
        source_unit=str(meta.get("source_unit", "m")),
        status="ready",
    )
    db.add(pc)
    db.flush()

    npz = load_npz_cache(npz_path)
    lbl_path = settings.labels_dir / f"{pc_id}_lead-surveyor.npy"
    n_lbl, counts = save_label_array(lbl_path, npz["labels"])
    db.add(
        PointLabelLayer(
            point_cloud_id=pc_id,
            annotator_id="lead-surveyor",
            labels_path=str(lbl_path),
            num_labeled=n_lbl,
            class_counts=counts,
        )
    )
    db.commit()
    db.refresh(pc)
    return pc


@router.post("/projects/{project_id}/pointclouds/upload", response_model=PointCloudOut)
async def upload_pointcloud(
    project_id: str,
    file: UploadFile = File(...),
    source_unit: str = Query(default="auto"),
    max_points: int = Query(default=1_500_000, ge=50_000, le=3_000_000),
    db: Session = Depends(get_db),
):
    proj = db.query(Project).filter(Project.id == project_id).first()
    if not proj:
        raise HTTPException(status_code=404, detail="Project not found")

    filename = file.filename or "upload.las"
    ext = Path(filename).suffix.lower()
    if ext not in (".las", ".laz"):
        raise HTTPException(status_code=400, detail="Only .las or .laz files are supported")

    pc_id = str(uuid.uuid4())
    las_path = settings.pointclouds_dir / f"{pc_id}{ext}"
    npz_path = settings.pointclouds_dir / f"{pc_id}.npz"

    with open(las_path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    try:
        unit_override = None if source_unit == "auto" else source_unit
        meta = await run_in_threadpool(parse_uploaded_las, las_path, npz_path, unit_override, max_points)
    except Exception as exc:
        las_path.unlink(missing_ok=True)
        npz_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=f"Failed to parse LAS/LAZ file: {exc}")

    return _persist_ingested_pointcloud(db, project_id, Path(filename).stem, filename, las_path, npz_path, pc_id, meta)


@router.post("/pointclouds/inspect-local")
async def inspect_local_las(payload: InspectLocalLasRequest):
    las_path = _clean_local_path(payload.file_path)
    if not las_path.exists() or not las_path.is_file():
        raise HTTPException(status_code=404, detail=f"File not found: {las_path}")
    if las_path.suffix.lower() not in (".las", ".laz"):
        raise HTTPException(status_code=400, detail="Only .las or .laz files are supported")
    try:
        return await run_in_threadpool(inspect_las_header, las_path)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to inspect LAS/LAZ header: {exc}")


@router.post("/projects/{project_id}/pointclouds/import-local", response_model=PointCloudOut)
async def import_local_las(
    project_id: str,
    payload: ImportLocalLasRequest,
    db: Session = Depends(get_db),
):
    proj = db.query(Project).filter(Project.id == project_id).first()
    if not proj:
        raise HTTPException(status_code=404, detail="Project not found")

    las_path = _clean_local_path(payload.file_path)
    if not las_path.exists() or not las_path.is_file():
        raise HTTPException(status_code=404, detail=f"File not found: {las_path}")
    if las_path.suffix.lower() not in (".las", ".laz"):
        raise HTTPException(status_code=400, detail="Only .las or .laz files are supported")

    pc_id = str(uuid.uuid4())
    npz_path = settings.pointclouds_dir / f"{pc_id}.npz"
    unit_override = None if payload.source_unit == "auto" else payload.source_unit
    try:
        meta = await run_in_threadpool(parse_uploaded_las, las_path, npz_path, unit_override, payload.max_points)
    except Exception as exc:
        npz_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=f"Failed to import local LAS/LAZ: {exc}")

    scan_name = (payload.name or "").strip() or las_path.stem
    return _persist_ingested_pointcloud(db, project_id, scan_name, las_path.name, las_path, npz_path, pc_id, meta)


@router.post("/pointclouds/{point_cloud_id}/crop-aoi", response_model=PointCloudOut)
async def crop_aoi_pointcloud(
    point_cloud_id: str,
    payload: CropAoiRequest,
    db: Session = Depends(get_db),
):
    src_pc = db.query(PointCloud).filter(PointCloud.id == point_cloud_id).first()
    if not src_pc:
        raise HTTPException(status_code=404, detail="PointCloud not found")
    las_path = Path(src_pc.file_path)
    if not las_path.exists():
        raise HTTPException(status_code=404, detail=f"Source LAS/LAZ missing on disk: {las_path}")

    ox, oy = float((src_pc.offset or [0.0, 0.0, 0.0])[0]), float((src_pc.offset or [0.0, 0.0, 0.0])[1])
    wx_min = min(payload.min_x, payload.max_x) + ox
    wx_max = max(payload.min_x, payload.max_x) + ox
    wy_min = min(payload.min_y, payload.max_y) + oy
    wy_max = max(payload.min_y, payload.max_y) + oy

    pc_id = str(uuid.uuid4())
    npz_path = settings.pointclouds_dir / f"{pc_id}.npz"
    try:
        meta = await run_in_threadpool(
            parse_uploaded_las,
            las_path,
            npz_path,
            src_pc.source_unit or "m",
            payload.max_points,
            (wx_min, wx_max, wy_min, wy_max),
        )
    except Exception as exc:
        npz_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=f"Failed to crop AOI from source LAS/LAZ: {exc}")

    tile_name = (payload.name or "").strip() or f"{src_pc.name} [AOI]"
    return _persist_ingested_pointcloud(
        db,
        src_pc.project_id,
        tile_name,
        src_pc.filename,
        las_path,
        npz_path,
        pc_id,
        meta,
    )


@router.post("/projects/{project_id}/pointclouds/generate-sample", response_model=PointCloudOut)
def generate_sample_pointcloud(
    project_id: str,
    payload: GenerateSampleRequest,
    db: Session = Depends(get_db),
):
    proj = db.query(Project).filter(Project.id == project_id).first()
    if not proj:
        raise HTTPException(status_code=404, detail="Project not found")

    scan = generate_civil_corridor(num_points=payload.num_points, seed=payload.seed)
    slug = payload.name.lower().replace(" ", "_")
    pc = create_pointcloud_from_arrays(
        db=db,
        project_id=project_id,
        name=payload.name,
        filename=f"{slug}_{payload.seed}.las",
        positions=scan["positions"],
        rgb=scan["rgb"],
        intensity=scan["intensity"],
        labels=scan["labels"],
        seed_consensus_pair=True,
    )
    db.commit()
    db.refresh(pc)
    return pc


@router.get("/pointclouds/{point_cloud_id}", response_model=PointCloudOut)
def get_pointcloud(point_cloud_id: str, db: Session = Depends(get_db)):
    pc = db.query(PointCloud).filter(PointCloud.id == point_cloud_id).first()
    if not pc:
        raise HTTPException(status_code=404, detail="PointCloud not found")
    return pc


@router.get("/pointclouds/{point_cloud_id}/binary")
def get_pointcloud_binary(
    point_cloud_id: str,
    annotator_id: Optional[str] = Query(default=None),
    include_consensus: bool = Query(default=False),
    db: Session = Depends(get_db),
):
    pc = db.query(PointCloud).filter(PointCloud.id == point_cloud_id).first()
    if not pc:
        raise HTTPException(status_code=404, detail="PointCloud not found")

    cls_override = None
    conf_override = None
    disagree_mask = None

    if annotator_id:
        layer = (
            db.query(PointLabelLayer)
            .filter(PointLabelLayer.point_cloud_id == point_cloud_id, PointLabelLayer.annotator_id == annotator_id)
            .first()
        )
        if layer:
            cls_override = load_label_array(Path(layer.labels_path), pc.point_count)
            if layer.confidence_path and Path(layer.confidence_path).exists():
                conf_override = np.load(layer.confidence_path).astype(np.float32)

    if include_consensus:
        human_layers = (
            db.query(PointLabelLayer)
            .filter(PointLabelLayer.point_cloud_id == point_cloud_id, PointLabelLayer.annotator_id != "ai")
            .all()
        )
        if len(human_layers) >= 2:
            ann_map = {a.id: a.name for a in db.query(Annotator).all()}
            loaded = [
                (ly.annotator_id, ann_map.get(ly.annotator_id, ly.annotator_id), load_label_array(Path(ly.labels_path), pc.point_count))
                for ly in human_layers
            ]
            c_res = compute_consensus_metrics(loaded)
            disagree_mask = c_res["disagreement_mask"]

    blob = pack_binary_pointcloud(
        npz_path=Path(pc.npz_path),
        classification_override=cls_override,
        confidence_override=conf_override,
        disagreement_mask=disagree_mask,
    )
    return Response(content=blob, media_type="application/octet-stream")


@router.post("/pointclouds/{point_cloud_id}/mesh")
async def build_pointcloud_mesh(
    point_cloud_id: str,
    payload: MeshBuildRequest,
    db: Session = Depends(get_db),
):
    pc = db.query(PointCloud).filter(PointCloud.id == point_cloud_id).first()
    if not pc:
        raise HTTPException(status_code=404, detail="PointCloud not found")

    npz_path = Path(pc.npz_path)
    npz_mtime = npz_path.stat().st_mtime_ns
    layer_path: Optional[Path] = None
    layer_key = ("none", 0)
    if payload.annotator_id:
        layer = (
            db.query(PointLabelLayer)
            .filter(
                PointLabelLayer.point_cloud_id == point_cloud_id,
                PointLabelLayer.annotator_id == payload.annotator_id,
            )
            .first()
        )
        if not layer:
            layer = (
                db.query(PointLabelLayer)
                .filter(
                    PointLabelLayer.point_cloud_id == point_cloud_id,
                    PointLabelLayer.annotator_id == "lead-surveyor",
                )
                .first()
            )
        if layer:
            layer_path = Path(layer.labels_path)
            if layer_path.exists():
                layer_key = (str(layer_path.resolve()), layer_path.stat().st_mtime_ns)

    bounds_key = (
        tuple(round(float(x), 3) for x in payload.bounds_min) if payload.bounds_min else None,
        tuple(round(float(x), 3) for x in payload.bounds_max) if payload.bounds_max else None,
    )
    cache_key = (
        point_cloud_id,
        str(npz_path.resolve()),
        npz_mtime,
        layer_key,
        payload.mode,
        round(float(payload.resolution_m), 4),
        bool(payload.surface_only),
        bool(payload.exclude_vegetation),
        int(payload.poisson_depth),
        int(payload.max_triangles),
        bounds_key,
    )

    cached = get_cached_mesh(cache_key)
    if cached is not None:
        blob, meta = cached
        return Response(
            content=blob,
            media_type="application/octet-stream",
            headers={
                "X-Mesh-Vertices": str(meta["vertex_count"]),
                "X-Mesh-Triangles": str(meta["triangle_count"]),
                "X-Mesh-Mode": str(meta["mode"]),
                "X-Mesh-Duration": str(meta["duration_sec"]),
                "X-Mesh-Cached": "1",
                "Access-Control-Expose-Headers": "X-Mesh-Vertices, X-Mesh-Triangles, X-Mesh-Mode, X-Mesh-Duration, X-Mesh-Cached",
            },
        )

    npz = load_npz_cache(npz_path)
    labels = load_label_array(layer_path, pc.point_count) if (layer_path and layer_path.exists()) else npz["labels"]

    try:
        if payload.mode == "open3d_3d":
            blob, meta = await run_in_threadpool(
                build_open3d_3d_mesh,
                npz["positions"],
                npz["rgb"],
                labels,
                payload.exclude_vegetation,
                payload.poisson_depth,
                payload.max_triangles,
                payload.bounds_min,
                payload.bounds_max,
            )
        else:
            blob, meta = await run_in_threadpool(
                build_survey_tin_mesh,
                npz["positions"],
                npz["rgb"],
                labels,
                payload.resolution_m,
                payload.surface_only,
                payload.bounds_min,
                payload.bounds_max,
            )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    put_cached_mesh(cache_key, blob, meta)

    return Response(
        content=blob,
        media_type="application/octet-stream",
        headers={
            "X-Mesh-Vertices": str(meta["vertex_count"]),
            "X-Mesh-Triangles": str(meta["triangle_count"]),
            "X-Mesh-Mode": str(meta["mode"]),
            "X-Mesh-Duration": str(meta["duration_sec"]),
            "X-Mesh-Cached": "0",
            "Access-Control-Expose-Headers": "X-Mesh-Vertices, X-Mesh-Triangles, X-Mesh-Mode, X-Mesh-Duration, X-Mesh-Cached",
        },
    )

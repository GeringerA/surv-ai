"""Point cloud upload, procedural sample generation, metadata, and binary WebGL streaming."""

import shutil
import uuid
from pathlib import Path
from typing import List, Optional
import numpy as np
from fastapi import APIRouter, Depends, File, HTTPException, Query, Response, UploadFile
from sqlalchemy.orm import Session
from starlette.concurrency import run_in_threadpool

from app.api.routes._helpers import binary_response, get_layer, get_or_404, save_layer_labels
from app.core.config import settings
from app.core.database import get_db
from app.models.entities import Annotator, PointCloud, PointLabelLayer, Project
from app.schemas.api import BinaryRoiRequest, ClusterRequest, CropAoiRequest, GenerateSampleRequest, ImportLocalLasRequest, InspectLocalLasRequest, InterpolateRoiRequest, MagicApplyRequest, MeshBuildRequest, PointCloudOut
from app.services.clustering import cluster_pointcloud
from app.services.consensus import compute_consensus_metrics
from app.services.interpolator import interpolate_pointcloud_arrays
from app.services.mesh_builder import build_open3d_3d_mesh, build_survey_tin_mesh, get_cached_mesh, put_cached_mesh
from app.services.pointcloud_io import extract_fullres_roi_binary, extract_raw_roi_arrays, inspect_las_header, load_label_array, load_npz_cache, pack_binary_pointcloud, parse_uploaded_las, save_label_array, save_npz_cache
from app.services.seed_demo import create_pointcloud_from_arrays
from app.services.synthetic_lidar import generate_civil_corridor

router = APIRouter(prefix="/api", tags=["pointclouds"])


def _validate_local_las(raw_path: str) -> Path:
    if not settings.ALLOW_LOCAL_FILE_IMPORT:
        raise HTTPException(status_code=403, detail="Local filesystem import is disabled.")
    las_path = Path(raw_path.strip().strip('"').strip("'").strip()).resolve()
    if settings.LOCAL_IMPORT_ALLOWED_DIR.strip():
        allowed_root = Path(settings.LOCAL_IMPORT_ALLOWED_DIR.strip()).resolve()
        if not las_path.is_relative_to(allowed_root):
            raise HTTPException(status_code=403, detail="Path is outside the allowed import directory.")
    if not las_path.exists() or not las_path.is_file():
        raise HTTPException(status_code=404, detail="File not found")
    if las_path.suffix.lower() not in (".las", ".laz"):
        raise HTTPException(status_code=400, detail="Only .las or .laz files are supported")
    return las_path


async def _parse_and_persist(db: Session, project_id: str, name: str, filename: str, las_path: Path, pc_id: str, unit_override: Optional[str], max_points: int, crop_bounds: Optional[tuple] = None, unlink_las_on_error: bool = False, err_prefix: str = "Failed to parse LAS/LAZ file") -> PointCloud:
    npz_path = settings.pointclouds_dir / f"{pc_id}.npz"
    try:
        meta = await run_in_threadpool(parse_uploaded_las, *(las_path, npz_path, unit_override, max_points) + ((crop_bounds,) if crop_bounds else ()))
    except Exception as exc:
        if unlink_las_on_error:
            las_path.unlink(missing_ok=True)
        npz_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=f"{err_prefix}: {exc}")
    pc = PointCloud(id=pc_id, project_id=project_id, name=name, filename=filename, file_path=str(las_path), npz_path=str(npz_path), point_count=meta["point_count"], raw_point_count=meta.get("raw_point_count", meta["point_count"]), bounds_min=meta["bounds_min"], bounds_max=meta["bounds_max"], offset=meta["offset"], has_rgb=meta["has_rgb"], has_intensity=meta["has_intensity"], has_labels=meta["has_labels"], source_unit=str(meta.get("source_unit", "m")), status="ready")
    db.add(pc); db.flush()
    save_layer_labels(db, pc_id, "lead-surveyor", load_npz_cache(npz_path)["labels"])
    db.commit(); db.refresh(pc)
    return pc


@router.get("/projects/{project_id}/pointclouds", response_model=List[PointCloudOut])
def list_project_pointclouds(project_id: str, db: Session = Depends(get_db)):
    return db.query(PointCloud).filter(PointCloud.project_id == project_id).order_by(PointCloud.created_at.desc()).all()


@router.get("/pointclouds", response_model=List[PointCloudOut])
def list_all_pointclouds(db: Session = Depends(get_db)):
    return db.query(PointCloud).order_by(PointCloud.created_at.desc()).all()


@router.post("/projects/{project_id}/pointclouds/upload", response_model=PointCloudOut)
async def upload_pointcloud(project_id: str, file: UploadFile = File(...), source_unit: str = Query(default="auto"), max_points: int = Query(default=1_500_000, ge=50_000, le=3_000_000), db: Session = Depends(get_db)):
    get_or_404(db, Project, project_id)
    filename = file.filename or "upload.las"
    if (ext := Path(filename).suffix.lower()) not in (".las", ".laz"):
        raise HTTPException(status_code=400, detail="Only .las or .laz files are supported")
    pc_id = str(uuid.uuid4())
    las_path = settings.pointclouds_dir / f"{pc_id}{ext}"
    max_bytes = settings.MAX_UPLOAD_MB * 1024 * 1024
    written = 0
    try:
        with open(las_path, "wb") as f:
            while chunk := await file.read(1024 * 1024):
                written += len(chunk)
                if written > max_bytes:
                    raise HTTPException(status_code=413, detail=f"Uploaded file exceeds {settings.MAX_UPLOAD_MB} MB limit.")
                f.write(chunk)
    except HTTPException:
        las_path.unlink(missing_ok=True)
        raise
    return await _parse_and_persist(db, project_id, Path(filename).stem, filename, las_path, pc_id, None if source_unit == "auto" else source_unit, max_points, unlink_las_on_error=True)


@router.post("/pointclouds/inspect-local")
async def inspect_local_las(payload: InspectLocalLasRequest):
    try:
        return await run_in_threadpool(inspect_las_header, _validate_local_las(payload.file_path))
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to inspect LAS/LAZ header: {exc}")


@router.post("/projects/{project_id}/pointclouds/import-local", response_model=PointCloudOut)
async def import_local_las(project_id: str, payload: ImportLocalLasRequest, db: Session = Depends(get_db)):
    get_or_404(db, Project, project_id)
    las_path = _validate_local_las(payload.file_path)
    return await _parse_and_persist(db, project_id, (payload.name or "").strip() or las_path.stem, las_path.name, las_path, str(uuid.uuid4()), None if payload.source_unit == "auto" else payload.source_unit, payload.max_points, err_prefix="Failed to import local LAS/LAZ")


@router.post("/pointclouds/{point_cloud_id}/crop-aoi", response_model=PointCloudOut)
async def crop_aoi_pointcloud(point_cloud_id: str, payload: CropAoiRequest, db: Session = Depends(get_db)):
    src = get_or_404(db, PointCloud, point_cloud_id)
    if not (las_path := Path(src.file_path)).exists():
        raise HTTPException(status_code=404, detail="Source LAS/LAZ missing on disk")
    off = src.offset or [0.0, 0.0, 0.0]
    crop = (min(payload.min_x, payload.max_x) + float(off[0]), max(payload.min_x, payload.max_x) + float(off[0]), min(payload.min_y, payload.max_y) + float(off[1]), max(payload.min_y, payload.max_y) + float(off[1]))
    return await _parse_and_persist(db, src.project_id, (payload.name or "").strip() or f"{src.name} [AOI]", src.filename, las_path, str(uuid.uuid4()), src.source_unit or "m", payload.max_points, crop_bounds=crop, err_prefix="Failed to crop AOI from source LAS/LAZ")


@router.post("/projects/{project_id}/pointclouds/generate-sample", response_model=PointCloudOut)
def generate_sample_pointcloud(project_id: str, payload: GenerateSampleRequest, db: Session = Depends(get_db)):
    get_or_404(db, Project, project_id)
    scan = generate_civil_corridor(num_points=payload.num_points, seed=payload.seed)
    pc = create_pointcloud_from_arrays(db=db, project_id=project_id, name=payload.name, filename=f"{payload.name.lower().replace(' ', '_')}_{payload.seed}.las", positions=scan["positions"], rgb=scan["rgb"], intensity=scan["intensity"], labels=scan["labels"], seed_consensus_pair=True)
    db.commit(); db.refresh(pc)
    return pc


@router.get("/pointclouds/{point_cloud_id}", response_model=PointCloudOut)
def get_pointcloud(point_cloud_id: str, db: Session = Depends(get_db)):
    return get_or_404(db, PointCloud, point_cloud_id)


@router.get("/pointclouds/{point_cloud_id}/binary")
def get_pointcloud_binary(point_cloud_id: str, annotator_id: Optional[str] = Query(default=None), include_consensus: bool = Query(default=False), db: Session = Depends(get_db)):
    pc = get_or_404(db, PointCloud, point_cloud_id)
    cls_override = conf_override = disagree_mask = None
    if annotator_id and (layer := get_layer(db, point_cloud_id, annotator_id)):
        cls_override = load_label_array(Path(layer.labels_path), pc.point_count)
        if layer.confidence_path and Path(layer.confidence_path).exists():
            conf_override = np.load(layer.confidence_path).astype(np.float32)
    if include_consensus and len(human_layers := db.query(PointLabelLayer).filter(PointLabelLayer.point_cloud_id == point_cloud_id, PointLabelLayer.annotator_id != "ai").all()) >= 2:
        ann_map = {a.id: a.name for a in db.query(Annotator).all()}
        disagree_mask = compute_consensus_metrics([(ly.annotator_id, ann_map.get(ly.annotator_id, ly.annotator_id), load_label_array(Path(ly.labels_path), pc.point_count)) for ly in human_layers])["disagreement_mask"]
    return Response(content=pack_binary_pointcloud(Path(pc.npz_path), cls_override, conf_override, disagree_mask), media_type="application/octet-stream")


@router.post("/pointclouds/{point_cloud_id}/mesh")
async def build_pointcloud_mesh(point_cloud_id: str, payload: MeshBuildRequest, db: Session = Depends(get_db)):
    pc = get_or_404(db, PointCloud, point_cloud_id)
    npz_path, layer_path, layer_key = Path(pc.npz_path), None, ("none", 0)
    if payload.annotator_id and (layer := get_layer(db, point_cloud_id, payload.annotator_id) or get_layer(db, point_cloud_id, "lead-surveyor")) and (lp := Path(layer.labels_path)).exists():
        layer_path, layer_key = lp, (str(lp.resolve()), lp.stat().st_mtime_ns)
    rb = lambda b: tuple(round(float(x), 3) for x in b) if b else None
    key = (point_cloud_id, str(npz_path.resolve()), npz_path.stat().st_mtime_ns, layer_key, payload.mode, round(float(payload.resolution_m), 4), bool(payload.surface_only), bool(payload.exclude_vegetation), int(payload.poisson_depth), int(payload.max_triangles), (rb(payload.bounds_min), rb(payload.bounds_max)))
    cached_flag = "1"
    if (hit := get_cached_mesh(key)) is not None:
        blob, meta = hit
    else:
        cached_flag = "0"
        npz = load_npz_cache(npz_path)
        labels = load_label_array(layer_path, pc.point_count) if layer_path else npz["labels"]
        try:
            blob, meta = await run_in_threadpool(build_open3d_3d_mesh, npz["positions"], npz["rgb"], labels, payload.exclude_vegetation, payload.poisson_depth, payload.max_triangles, payload.bounds_min, payload.bounds_max) if payload.mode == "open3d_3d" else await run_in_threadpool(build_survey_tin_mesh, npz["positions"], npz["rgb"], labels, payload.resolution_m, payload.surface_only, payload.bounds_min, payload.bounds_max)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        put_cached_mesh(key, blob, meta)
    return binary_response(blob, {"X-Mesh-Vertices": meta["vertex_count"], "X-Mesh-Triangles": meta["triangle_count"], "X-Mesh-Mode": meta["mode"], "X-Mesh-Duration": meta["duration_sec"], "X-Mesh-Cached": cached_flag})


@router.post("/pointclouds/{point_cloud_id}/cluster")
async def cluster_pointcloud_route(point_cloud_id: str, payload: ClusterRequest, db: Session = Depends(get_db)):
    pc = get_or_404(db, PointCloud, point_cloud_id)
    npz = load_npz_cache(Path(pc.npz_path))
    labels = npz["labels"]
    if payload.annotator_id and (layer := get_layer(db, point_cloud_id, payload.annotator_id)) and Path(layer.labels_path).exists():
        if int(np.count_nonzero(arr := load_label_array(Path(layer.labels_path), pc.point_count))) > 0:
            labels = arr
    try:
        blob, meta = await run_in_threadpool(cluster_pointcloud, npz["positions"], npz["rgb"], npz["intensity"], labels, payload.algorithm, payload.sensitivity, payload.z_weight, payload.color_weight, payload.intensity_weight, payload.exclude_ground, payload.min_cluster_size, payload.bounds_min, payload.bounds_max)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return binary_response(blob, {"X-Cluster-Count": meta["cluster_count"], "X-Cluster-Duration": meta["duration_sec"]})


@router.post("/pointclouds/{point_cloud_id}/binary-roi")
async def get_pointcloud_binary_roi(point_cloud_id: str, payload: BinaryRoiRequest, db: Session = Depends(get_db)):
    """Stream 100% native-density points inside a 3D Limit Box directly from the source LAS/LAZ."""
    pc = get_or_404(db, PointCloud, point_cloud_id)
    if not (las_path := Path(pc.file_path)).exists() or not las_path.is_file():
        raise HTTPException(status_code=400, detail="Source LAS/LAZ file not found on disk for full-res ROI streaming")
    try:
        blob, meta = await run_in_threadpool(extract_fullres_roi_binary, las_path, pc.offset or [0.0, 0.0, 0.0], pc.source_unit or "m", payload.bounds_min, payload.bounds_max, payload.max_points)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return binary_response(blob, {"X-Detail-Count": meta["point_count"], "X-Detail-Raw-Count": meta["matched_raw_count"], "X-Detail-Full-Density": "1" if meta["full_density"] else "0", "X-Detail-Duration": meta["duration_sec"]})


@router.post("/pointclouds/{point_cloud_id}/interpolate-roi")
async def interpolate_pointcloud_roi(point_cloud_id: str, payload: InterpolateRoiRequest, db: Session = Depends(get_db)):
    """Densify / super-resolve points inside a 3D Limit Box for hyper-zoom crack inspection."""
    pc = get_or_404(db, PointCloud, point_cloud_id)
    if len(payload.bounds_min) != 3 or len(payload.bounds_max) != 3:
        raise HTTPException(status_code=400, detail="bounds_min and bounds_max must each have 3 coordinates")
    bmin_r = tuple(round(min(float(payload.bounds_min[i]), float(payload.bounds_max[i])), 3) for i in range(3))
    bmax_r = tuple(round(max(float(payload.bounds_min[i]), float(payload.bounds_max[i])), 3) for i in range(3))
    las_path, cache_path = (Path(pc.file_path) if pc.file_path else None), (Path(pc.npz_path) if pc.npz_path else None)

    def _run_job():
        if las_path and las_path.exists() and las_path.is_file() and las_path.suffix.lower() in (".las", ".laz"):
            pos, rgb, intensity, labels, _ = extract_raw_roi_arrays(las_path, pc.offset or [0.0, 0.0, 0.0], pc.source_unit or "m", bmin_r, bmax_r, min(1_500_000, payload.max_output_points))
            src_tag = f"{pc.id}:las:{las_path.stat().st_mtime_ns}:{bmin_r}:{bmax_r}"
        else:
            if not cache_path or not cache_path.exists():
                raise ValueError("Point cloud binary cache missing on disk.")
            npz = load_npz_cache(cache_path)
            pos_all = np.asarray(npz["positions"], dtype=np.float32)
            if not np.any(mask := np.all((pos_all >= bmin_r) & (pos_all <= bmax_r), axis=1)):
                raise ValueError("No points found inside this Limit Box.")
            pos, rgb, intensity, labels = pos_all[mask], np.asarray(npz["rgb"], np.uint8)[mask], np.asarray(npz["intensity"], np.float32)[mask], np.asarray(npz["labels"], np.uint8)[mask]
            src_tag = f"{pc.id}:npz:{cache_path.stat().st_mtime_ns}:{bmin_r}:{bmax_r}"
        return interpolate_pointcloud_arrays(pos, rgb, intensity, labels, payload.method, payload.factor, payload.max_gap_m, payload.edge_preserve, payload.max_output_points, src_tag)

    try:
        blob, meta = await run_in_threadpool(_run_job)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return binary_response(blob, {"X-Interp-Method": meta["method"], "X-Interp-Engine": meta["engine"], "X-Interp-Original-Count": meta["original_count"], "X-Interp-Synthesized-Count": meta["synthesized_count"], "X-Interp-Total-Count": meta["point_count"], "X-Interp-Factor": meta["effective_factor"], "X-Interp-Spacing-Before-Mm": meta["spacing_before_mm"], "X-Interp-Spacing-After-Mm": meta["spacing_after_mm"], "X-Interp-Duration": meta["duration_sec"]})


@router.post("/pointclouds/{point_cloud_id}/magic-apply", response_model=PointCloudOut)
async def apply_magic_edits(point_cloud_id: str, payload: MagicApplyRequest, db: Session = Depends(get_db)):
    """Permanently erase grabbed points and append synthesized ground infill to the cloud cache."""
    pc = get_or_404(db, PointCloud, point_cloud_id)
    if not (npz_path := Path(pc.npz_path) if pc.npz_path else None) or not npz_path.exists():
        raise HTTPException(status_code=400, detail="Point cloud binary cache missing on disk.")
    npz = load_npz_cache(npz_path)
    pos = np.asarray(npz["positions"], dtype=np.float32)
    n, keep = int(pos.shape[0]), np.ones(int(pos.shape[0]), dtype=bool)
    if payload.erase_indices:
        idx = np.asarray(payload.erase_indices, dtype=np.int64)
        keep[idx[(idx >= 0) & (idx < n)]] = False
    new_pos, new_rgb, new_int, new_lbl = pos[keep], np.asarray(npz["rgb"], np.uint8)[keep], np.asarray(npz["intensity"], np.float32)[keep], np.asarray(npz["labels"], np.uint8)[keep]

    infill_n, infill_lbl = len(payload.infill_positions), None
    if infill_n > 0:
        if len(payload.infill_rgb) != infill_n or len(payload.infill_intensity) != infill_n:
            raise HTTPException(status_code=400, detail="Infill arrays must have matching lengths")
        inf_pos = np.asarray(payload.infill_positions, dtype=np.float32)
        if inf_pos.ndim != 2 or inf_pos.shape[1] != 3:
            raise HTTPException(status_code=400, detail="infill_positions must be Nx3")
        infill_lbl = np.asarray(payload.infill_labels, dtype=np.uint8) if len(payload.infill_labels) == infill_n else np.full(infill_n, 2, dtype=np.uint8)
        new_pos, new_rgb = np.vstack([new_pos, inf_pos]).astype(np.float32), np.vstack([new_rgb, np.clip(np.asarray(payload.infill_rgb, np.int32), 0, 255).astype(np.uint8)]).astype(np.uint8)
        new_int, new_lbl = np.concatenate([new_int, np.clip(np.asarray(payload.infill_intensity, np.float32), 0.0, 1.0)]).astype(np.float32), np.concatenate([new_lbl, infill_lbl]).astype(np.uint8)

    meta = save_npz_cache(npz_path, new_pos, new_rgb, new_int, new_lbl)
    for layer in db.query(PointLabelLayer).filter(PointLabelLayer.point_cloud_id == point_cloud_id).all():
        if layer.labels_path and (lpath := Path(layer.labels_path)).exists():
            arr = load_label_array(lpath, n)[keep]
            if infill_lbl is not None:
                arr = np.concatenate([arr, infill_lbl]).astype(np.uint8)
            layer.num_labeled, layer.class_counts = save_label_array(lpath, arr)
        if layer.confidence_path and (cpath := Path(layer.confidence_path)).exists() and (carr := np.load(cpath).astype(np.float32)).shape[0] == n:
            carr = carr[keep]
            if infill_lbl is not None:
                carr = np.concatenate([carr, np.full(infill_n, 0.65, dtype=np.float32)])
            np.save(cpath, carr)

    pc.point_count, pc.bounds_min, pc.bounds_max, pc.has_labels = meta["point_count"], meta["bounds_min"], meta["bounds_max"], bool(np.any(new_lbl > 0))
    db.commit(); db.refresh(pc)
    return pc

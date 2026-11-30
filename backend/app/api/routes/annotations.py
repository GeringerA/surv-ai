"""Annotations, point label layers, multi-annotator consensus, and CAD/LAS/GeoJSON export routes."""

import json
from pathlib import Path
from typing import List, Optional

import numpy as np
from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import FileResponse
from sqlalchemy.orm import Session

from app.core.classes import CLASS_NAMES
from app.core.config import settings
from app.core.database import get_db
from app.core.units import SURVEY_UNITS, normalize_unit
from app.ml.vectorization.fit_metrics import evaluate_geometry_against_cloud, polyline_length_m
from app.models.entities import Annotator, GeometricAnnotation, PointCloud, PointLabelLayer
from app.schemas.api import (
    AnnotatorCreate,
    AnnotatorOut,
    ConsensusResolveRequest,
    FullLabelsUpdate,
    GeometryCreate,
    GeometryOut,
    GeometryUpdate,
    LabelDeltaUpdate,
    SyncCadToLabelsRequest,
)
from app.services.consensus import compute_consensus_metrics, resolve_consensus_labels
from app.services.dxf_exporter import export_geometries_to_dxf
from app.services.geojson_exporter import export_geometries_to_geojson
from app.services.hitl_sync import compute_geometry_shift_metrics, project_cad_geometries_to_point_labels
from app.services.las_exporter import export_classified_las
from app.services.pointcloud_io import load_label_array, load_npz_cache, save_label_array

router = APIRouter(prefix="/api", tags=["annotations"])


@router.get("/annotators", response_model=List[AnnotatorOut])
def list_annotators(db: Session = Depends(get_db)):
    return db.query(Annotator).order_by(Annotator.created_at.asc()).all()


@router.post("/annotators", response_model=AnnotatorOut)
def create_annotator(payload: AnnotatorCreate, db: Session = Depends(get_db)):
    ann = Annotator(name=payload.name, role=payload.role, color=payload.color)
    db.add(ann)
    db.commit()
    db.refresh(ann)
    return ann


@router.get("/pointclouds/{point_cloud_id}/labels")
def get_labels_summary(
    point_cloud_id: str,
    annotator_id: str = Query(default="lead-surveyor"),
    db: Session = Depends(get_db),
):
    pc = db.query(PointCloud).filter(PointCloud.id == point_cloud_id).first()
    if not pc:
        raise HTTPException(status_code=404, detail="PointCloud not found")

    layer = (
        db.query(PointLabelLayer)
        .filter(PointLabelLayer.point_cloud_id == point_cloud_id, PointLabelLayer.annotator_id == annotator_id)
        .first()
    )
    if not layer:
        return {
            "point_cloud_id": point_cloud_id,
            "annotator_id": annotator_id,
            "num_labeled": 0,
            "class_counts": {},
        }
    return {
        "point_cloud_id": point_cloud_id,
        "annotator_id": annotator_id,
        "num_labeled": layer.num_labeled,
        "class_counts": layer.class_counts,
        "updated_at": layer.updated_at,
    }


@router.put("/pointclouds/{point_cloud_id}/labels/delta")
def update_labels_delta(
    point_cloud_id: str,
    payload: LabelDeltaUpdate,
    db: Session = Depends(get_db),
):
    pc = db.query(PointCloud).filter(PointCloud.id == point_cloud_id).first()
    if not pc:
        raise HTTPException(status_code=404, detail="PointCloud not found")

    lbl_path = settings.labels_dir / f"{point_cloud_id}_{payload.annotator_id}.npy"
    layer = (
        db.query(PointLabelLayer)
        .filter(PointLabelLayer.point_cloud_id == point_cloud_id, PointLabelLayer.annotator_id == payload.annotator_id)
        .first()
    )
    if layer:
        arr = load_label_array(Path(layer.labels_path), pc.point_count)
    else:
        arr = np.zeros(pc.point_count, dtype=np.uint8)
        layer = PointLabelLayer(
            point_cloud_id=point_cloud_id,
            annotator_id=payload.annotator_id,
            labels_path=str(lbl_path),
        )
        db.add(layer)

    if len(payload.indices) != len(payload.labels):
        raise HTTPException(status_code=400, detail="indices and labels must have equal length")

    idx = np.asarray(payload.indices, dtype=np.int64)
    vals = np.asarray(payload.labels, dtype=np.uint8)
    valid = (idx >= 0) & (idx < pc.point_count)
    arr[idx[valid]] = vals[valid]

    num_labeled, counts = save_label_array(Path(layer.labels_path), arr)
    layer.num_labeled = num_labeled
    layer.class_counts = counts
    db.commit()
    return {"num_labeled": num_labeled, "class_counts": counts}


@router.put("/pointclouds/{point_cloud_id}/labels")
def replace_full_labels(
    point_cloud_id: str,
    payload: FullLabelsUpdate,
    db: Session = Depends(get_db),
):
    pc = db.query(PointCloud).filter(PointCloud.id == point_cloud_id).first()
    if not pc:
        raise HTTPException(status_code=404, detail="PointCloud not found")

    arr = np.asarray(payload.labels, dtype=np.uint8)
    if arr.shape[0] != pc.point_count:
        raise HTTPException(status_code=400, detail=f"Expected {pc.point_count} labels, got {arr.shape[0]}")

    lbl_path = settings.labels_dir / f"{point_cloud_id}_{payload.annotator_id}.npy"
    layer = (
        db.query(PointLabelLayer)
        .filter(PointLabelLayer.point_cloud_id == point_cloud_id, PointLabelLayer.annotator_id == payload.annotator_id)
        .first()
    )
    if not layer:
        layer = PointLabelLayer(
            point_cloud_id=point_cloud_id,
            annotator_id=payload.annotator_id,
            labels_path=str(lbl_path),
        )
        db.add(layer)

    num_labeled, counts = save_label_array(Path(layer.labels_path), arr)
    layer.num_labeled = num_labeled
    layer.class_counts = counts
    db.commit()
    return {"num_labeled": num_labeled, "class_counts": counts}


@router.get("/pointclouds/{point_cloud_id}/consensus")
def get_consensus_metrics(point_cloud_id: str, db: Session = Depends(get_db)):
    pc = db.query(PointCloud).filter(PointCloud.id == point_cloud_id).first()
    if not pc:
        raise HTTPException(status_code=404, detail="PointCloud not found")

    human_layers = (
        db.query(PointLabelLayer)
        .filter(PointLabelLayer.point_cloud_id == point_cloud_id, PointLabelLayer.annotator_id != "ai")
        .all()
    )
    ann_map = {a.id: a.name for a in db.query(Annotator).all()}
    loaded = [
        (ly.annotator_id, ann_map.get(ly.annotator_id, ly.annotator_id), load_label_array(Path(ly.labels_path), pc.point_count))
        for ly in human_layers
    ]
    res = compute_consensus_metrics(loaded)
    res.pop("disagreement_mask", None)
    return res


@router.post("/pointclouds/{point_cloud_id}/consensus/resolve")
def resolve_consensus(
    point_cloud_id: str,
    payload: ConsensusResolveRequest,
    db: Session = Depends(get_db),
):
    pc = db.query(PointCloud).filter(PointCloud.id == point_cloud_id).first()
    if not pc:
        raise HTTPException(status_code=404, detail="PointCloud not found")

    human_layers = (
        db.query(PointLabelLayer)
        .filter(PointLabelLayer.point_cloud_id == point_cloud_id, PointLabelLayer.annotator_id != "ai")
        .all()
    )
    if not human_layers:
        raise HTTPException(status_code=400, detail="No annotator label layers found")

    arrays = [load_label_array(Path(ly.labels_path), pc.point_count) for ly in human_layers]
    merged = resolve_consensus_labels(arrays, strategy=payload.strategy)

    lbl_path = settings.labels_dir / f"{point_cloud_id}_{payload.target_annotator_id}.npy"
    target_layer = (
        db.query(PointLabelLayer)
        .filter(
            PointLabelLayer.point_cloud_id == point_cloud_id,
            PointLabelLayer.annotator_id == payload.target_annotator_id,
        )
        .first()
    )
    if not target_layer:
        target_layer = PointLabelLayer(
            point_cloud_id=point_cloud_id,
            annotator_id=payload.target_annotator_id,
            labels_path=str(lbl_path),
        )
        db.add(target_layer)

    num_labeled, counts = save_label_array(Path(target_layer.labels_path), merged)
    target_layer.num_labeled = num_labeled
    target_layer.class_counts = counts
    db.commit()
    return {"resolved_annotator_id": payload.target_annotator_id, "num_labeled": num_labeled, "class_counts": counts}


# --- Geometric Annotations (OBBs, Polylines, Polygons) ---

def _load_pc_positions_and_labels(db: Session, pc: PointCloud, annotator_id: Optional[str] = None):
    npz = load_npz_cache(Path(pc.npz_path))
    positions = npz["positions"]
    labels = npz["labels"]
    pref_id = annotator_id or "lead-surveyor"
    layer = (
        db.query(PointLabelLayer)
        .filter(PointLabelLayer.point_cloud_id == pc.id, PointLabelLayer.annotator_id == pref_id)
        .first()
    )
    if layer:
        labels = load_label_array(Path(layer.labels_path), pc.point_count)
    return positions, labels


def _apply_fit_metrics(
    geom: GeometricAnnotation,
    positions: np.ndarray,
    labels: np.ndarray,
) -> dict:
    attrs = dict(geom.attributes or {})
    fit = evaluate_geometry_against_cloud(
        geom_dict=geom.geometry or {},
        annotation_type=geom.annotation_type,
        class_id=int(geom.class_id),
        positions=positions,
        labels=labels,
    )
    attrs["fit"] = fit
    if geom.annotation_type == "polyline":
        verts = np.asarray((geom.geometry or {}).get("vertices") or [], dtype=np.float32)
        if verts.shape[0] >= 2:
            total_len = round(polyline_length_m(verts, closed=False), 2)
            if "span_length_m" in attrs:
                attrs["span_length_m"] = total_len
            else:
                attrs["length_m"] = total_len
    elif geom.annotation_type == "polygon" and "area_m2" in fit:
        attrs["area_m2"] = fit["area_m2"]
    return attrs


@router.get("/pointclouds/{point_cloud_id}/geometries", response_model=List[GeometryOut])
def list_geometries(point_cloud_id: str, db: Session = Depends(get_db)):
    return (
        db.query(GeometricAnnotation)
        .filter(GeometricAnnotation.point_cloud_id == point_cloud_id)
        .order_by(GeometricAnnotation.created_at.desc())
        .all()
    )


@router.post("/pointclouds/{point_cloud_id}/geometries/evaluate-fits", response_model=List[GeometryOut])
def evaluate_all_geometry_fits(point_cloud_id: str, db: Session = Depends(get_db)):
    pc = db.query(PointCloud).filter(PointCloud.id == point_cloud_id).first()
    if not pc:
        raise HTTPException(status_code=404, detail="PointCloud not found")
    geoms = (
        db.query(GeometricAnnotation)
        .filter(GeometricAnnotation.point_cloud_id == point_cloud_id)
        .order_by(GeometricAnnotation.created_at.desc())
        .all()
    )
    if not geoms:
        return []
    positions, labels = _load_pc_positions_and_labels(db, pc)
    for g in geoms:
        g.attributes = _apply_fit_metrics(g, positions, labels)
    db.commit()
    for g in geoms:
        db.refresh(g)
    return geoms


@router.post("/pointclouds/{point_cloud_id}/geometries", response_model=GeometryOut)
def create_geometry(point_cloud_id: str, payload: GeometryCreate, db: Session = Depends(get_db)):
    pc = db.query(PointCloud).filter(PointCloud.id == point_cloud_id).first()
    if not pc:
        raise HTTPException(status_code=404, detail="PointCloud not found")

    geom = GeometricAnnotation(
        point_cloud_id=point_cloud_id,
        annotator_id=payload.annotator_id,
        annotation_type=payload.annotation_type,
        class_id=payload.class_id,
        instance_id=payload.instance_id,
        label=payload.label or f"{payload.annotation_type.upper()}",
        geometry=payload.geometry,
        attributes=payload.attributes,
        confidence=payload.confidence,
        source=payload.source,
        review_status="approved" if payload.source == "manual" else "unreviewed",
        original_geometry=payload.geometry,
        edit_count=0,
    )
    positions, labels = _load_pc_positions_and_labels(db, pc, payload.annotator_id)
    geom.attributes = _apply_fit_metrics(geom, positions, labels)
    db.add(geom)
    db.commit()
    db.refresh(geom)
    return geom


@router.patch("/geometries/{geom_id}", response_model=GeometryOut)
def update_geometry(geom_id: str, payload: GeometryUpdate, db: Session = Depends(get_db)):
    geom = db.query(GeometricAnnotation).filter(GeometricAnnotation.id == geom_id).first()
    if not geom:
        raise HTTPException(status_code=404, detail="Geometry not found")

    attrs = dict(geom.attributes or {})
    if payload.attributes is not None:
        attrs.update(payload.attributes)
    if payload.annotator_id:
        attrs["last_editor"] = payload.annotator_id

    if payload.class_id is not None:
        geom.class_id = payload.class_id
    if payload.label is not None:
        geom.label = payload.label

    if payload.geometry is not None:
        if geom.original_geometry is None:
            geom.original_geometry = geom.geometry
        geom.geometry = payload.geometry
        geom.edit_count = int(geom.edit_count or 0) + 1
        geom.review_status = payload.review_status or "corrected"
        attrs["hitl"] = compute_geometry_shift_metrics(
            geom.original_geometry or payload.geometry, payload.geometry, geom.annotation_type
        )
    elif payload.review_status is not None:
        geom.review_status = payload.review_status

    geom.attributes = attrs
    if payload.geometry is not None or payload.class_id is not None:
        pc = db.query(PointCloud).filter(PointCloud.id == geom.point_cloud_id).first()
        if pc:
            positions, labels = _load_pc_positions_and_labels(db, pc, payload.annotator_id)
            geom.attributes = _apply_fit_metrics(geom, positions, labels)

    db.commit()
    db.refresh(geom)
    return geom


@router.post("/geometries/{geom_id}/revert", response_model=GeometryOut)
def revert_geometry(geom_id: str, db: Session = Depends(get_db)):
    geom = db.query(GeometricAnnotation).filter(GeometricAnnotation.id == geom_id).first()
    if not geom:
        raise HTTPException(status_code=404, detail="Geometry not found")
    if geom.original_geometry is not None:
        geom.geometry = geom.original_geometry
    geom.review_status = "unreviewed" if geom.source == "ai" else "approved"
    attrs = dict(geom.attributes or {})
    attrs.pop("hitl", None)
    geom.attributes = attrs
    pc = db.query(PointCloud).filter(PointCloud.id == geom.point_cloud_id).first()
    if pc:
        positions, labels = _load_pc_positions_and_labels(db, pc)
        geom.attributes = _apply_fit_metrics(geom, positions, labels)
    db.commit()
    db.refresh(geom)
    return geom


@router.get("/pointclouds/{point_cloud_id}/hitl/summary")
def get_hitl_summary(point_cloud_id: str, db: Session = Depends(get_db)):
    geoms = db.query(GeometricAnnotation).filter(GeometricAnnotation.point_cloud_id == point_cloud_id).all()
    unreviewed = sum(1 for g in geoms if (g.review_status or "unreviewed") == "unreviewed")
    approved = sum(1 for g in geoms if g.review_status == "approved")
    corrected = sum(1 for g in geoms if g.review_status == "corrected")
    manual = sum(1 for g in geoms if g.source == "manual")
    total_edits = sum(int(g.edit_count or 0) for g in geoms)
    shifts = [
        float((g.attributes or {}).get("hitl", {}).get("mean_vertex_shift_m", 0.0))
        for g in geoms
        if g.review_status == "corrected"
    ]
    mean_shift = round(float(np.mean(shifts)), 4) if shifts else 0.0
    return {
        "total": len(geoms),
        "unreviewed": unreviewed,
        "approved": approved,
        "corrected": corrected,
        "manual": manual,
        "total_edits": total_edits,
        "mean_shift_m": mean_shift,
    }


@router.post("/pointclouds/{point_cloud_id}/hitl/sync-labels")
def sync_cad_to_labels(
    point_cloud_id: str,
    payload: SyncCadToLabelsRequest,
    db: Session = Depends(get_db),
):
    pc = db.query(PointCloud).filter(PointCloud.id == point_cloud_id).first()
    if not pc:
        raise HTTPException(status_code=404, detail="PointCloud not found")

    q = db.query(GeometricAnnotation).filter(GeometricAnnotation.point_cloud_id == point_cloud_id)
    if payload.geometry_ids:
        q = q.filter(GeometricAnnotation.id.in_(payload.geometry_ids))
    else:
        q = q.filter(GeometricAnnotation.review_status.in_(["approved", "corrected"]))
    geoms = q.all()
    if not geoms:
        geoms = db.query(GeometricAnnotation).filter(GeometricAnnotation.point_cloud_id == point_cloud_id).all()

    npz = load_npz_cache(Path(pc.npz_path))
    lbl_path = settings.labels_dir / f"{point_cloud_id}_{payload.annotator_id}.npy"
    layer = (
        db.query(PointLabelLayer)
        .filter(PointLabelLayer.point_cloud_id == point_cloud_id, PointLabelLayer.annotator_id == payload.annotator_id)
        .first()
    )
    if layer:
        current_labels = load_label_array(Path(layer.labels_path), pc.point_count)
    else:
        current_labels = npz["labels"].copy()
        layer = PointLabelLayer(
            point_cloud_id=point_cloud_id,
            annotator_id=payload.annotator_id,
            labels_path=str(lbl_path),
        )
        db.add(layer)

    updated_labels, num_changed = project_cad_geometries_to_point_labels(
        positions=npz["positions"],
        current_labels=current_labels,
        geometries=geoms,
        tolerance_m=payload.tolerance_m,
    )
    num_labeled, counts = save_label_array(Path(layer.labels_path), updated_labels)
    layer.num_labeled = num_labeled
    layer.class_counts = counts
    db.commit()

    return {
        "annotator_id": payload.annotator_id,
        "geometries_synced": len(geoms),
        "updated_points": num_changed,
        "num_labeled": num_labeled,
        "class_counts": counts,
    }


@router.post("/pointclouds/{point_cloud_id}/export/hitl-corrections")
def export_hitl_corrections(point_cloud_id: str, db: Session = Depends(get_db)):
    pc = db.query(PointCloud).filter(PointCloud.id == point_cloud_id).first()
    if not pc:
        raise HTTPException(status_code=404, detail="PointCloud not found")
    geoms = db.query(GeometricAnnotation).filter(GeometricAnnotation.point_cloud_id == point_cloud_id).all()
    records = [
        {
            "id": g.id,
            "label": g.label,
            "annotation_type": g.annotation_type,
            "class_id": g.class_id,
            "source": g.source,
            "review_status": g.review_status,
            "edit_count": g.edit_count,
            "original_geometry": g.original_geometry,
            "corrected_geometry": g.geometry,
            "hitl_metrics": (g.attributes or {}).get("hitl", {}),
        }
        for g in geoms
    ]
    out_path = settings.exports_dir / f"{point_cloud_id}_hitl_corrections.json"
    out_path.write_text(json.dumps({"point_cloud_id": pc.id, "records": records}, indent=2), encoding="utf-8")
    return FileResponse(out_path, filename=f"{Path(pc.filename).stem}_hitl.json", media_type="application/json")


@router.delete("/geometries/{geom_id}")
def delete_geometry(geom_id: str, db: Session = Depends(get_db)):
    geom = db.query(GeometricAnnotation).filter(GeometricAnnotation.id == geom_id).first()
    if not geom:
        raise HTTPException(status_code=404, detail="Geometry not found")
    db.delete(geom)
    db.commit()
    return {"deleted": geom_id}


# --- Exports (DXF, GeoJSON, Classified LAS, JSON Labels) ---

@router.post("/pointclouds/{point_cloud_id}/export/dxf")
def export_dxf(
    point_cloud_id: str,
    unit: str = Query(default="m"),
    db: Session = Depends(get_db),
):
    pc = db.query(PointCloud).filter(PointCloud.id == point_cloud_id).first()
    if not pc:
        raise HTTPException(status_code=404, detail="PointCloud not found")
    norm_unit = normalize_unit(unit)
    geoms = db.query(GeometricAnnotation).filter(GeometricAnnotation.point_cloud_id == point_cloud_id).all()
    suffix = "" if norm_unit == "m" else f"_{SURVEY_UNITS[norm_unit]['short']}"
    out_path = settings.exports_dir / f"{point_cloud_id}{suffix}.dxf"
    export_geometries_to_dxf(out_path, geoms, offset=pc.offset or [0.0, 0.0, 0.0], unit=norm_unit)
    return FileResponse(out_path, filename=f"{Path(pc.filename).stem}_survai{suffix}.dxf", media_type="application/dxf")


@router.post("/pointclouds/{point_cloud_id}/export/geojson")
def export_geojson(
    point_cloud_id: str,
    unit: str = Query(default="m"),
    db: Session = Depends(get_db),
):
    pc = db.query(PointCloud).filter(PointCloud.id == point_cloud_id).first()
    if not pc:
        raise HTTPException(status_code=404, detail="PointCloud not found")
    norm_unit = normalize_unit(unit)
    geoms = db.query(GeometricAnnotation).filter(GeometricAnnotation.point_cloud_id == point_cloud_id).all()
    suffix = "" if norm_unit == "m" else f"_{SURVEY_UNITS[norm_unit]['short']}"
    out_path = settings.exports_dir / f"{point_cloud_id}{suffix}.geojson"
    export_geometries_to_geojson(out_path, geoms, offset=pc.offset or [0.0, 0.0, 0.0], unit=norm_unit)
    return FileResponse(out_path, filename=f"{Path(pc.filename).stem}_survai{suffix}.geojson", media_type="application/geo+json")


@router.post("/pointclouds/{point_cloud_id}/export/las")
def export_las(
    point_cloud_id: str,
    annotator_id: str = Query(default="lead-surveyor"),
    unit: str = Query(default="m"),
    db: Session = Depends(get_db),
):
    pc = db.query(PointCloud).filter(PointCloud.id == point_cloud_id).first()
    if not pc:
        raise HTTPException(status_code=404, detail="PointCloud not found")
    norm_unit = normalize_unit(unit)
    layer = (
        db.query(PointLabelLayer)
        .filter(PointLabelLayer.point_cloud_id == point_cloud_id, PointLabelLayer.annotator_id == annotator_id)
        .first()
    )
    if layer:
        labels = load_label_array(Path(layer.labels_path), pc.point_count)
    else:
        labels = np.zeros(pc.point_count, dtype=np.uint8)
    suffix = "" if norm_unit == "m" else f"_{SURVEY_UNITS[norm_unit]['short']}"
    out_path = settings.exports_dir / f"{point_cloud_id}_classified{suffix}.las"
    export_classified_las(out_path, Path(pc.npz_path), labels, offset=pc.offset or [0.0, 0.0, 0.0], unit=norm_unit)
    return FileResponse(out_path, filename=f"{Path(pc.filename).stem}_classified{suffix}.las", media_type="application/octet-stream")


@router.post("/pointclouds/{point_cloud_id}/export/json-labels")
def export_json_labels(
    point_cloud_id: str,
    annotator_id: str = Query(default="lead-surveyor"),
    db: Session = Depends(get_db),
):
    pc = db.query(PointCloud).filter(PointCloud.id == point_cloud_id).first()
    if not pc:
        raise HTTPException(status_code=404, detail="PointCloud not found")
    layer = (
        db.query(PointLabelLayer)
        .filter(PointLabelLayer.point_cloud_id == point_cloud_id, PointLabelLayer.annotator_id == annotator_id)
        .first()
    )
    labels = load_label_array(Path(layer.labels_path), pc.point_count).tolist() if layer else []
    geoms = db.query(GeometricAnnotation).filter(GeometricAnnotation.point_cloud_id == point_cloud_id).all()
    payload = {
        "point_cloud_id": pc.id,
        "filename": pc.filename,
        "annotator_id": annotator_id,
        "class_names": CLASS_NAMES,
        "point_labels": labels,
        "geometries": [
            {
                "id": g.id,
                "annotation_type": g.annotation_type,
                "class_id": g.class_id,
                "label": g.label,
                "geometry": g.geometry,
                "attributes": g.attributes,
                "source": g.source,
            }
            for g in geoms
        ],
    }
    out_path = settings.exports_dir / f"{point_cloud_id}_labels.json"
    out_path.write_text(json.dumps(payload), encoding="utf-8")
    return FileResponse(out_path, filename=f"{Path(pc.filename).stem}_labels.json", media_type="application/json")

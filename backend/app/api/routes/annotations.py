"""Annotations, point label layers, multi-annotator consensus, and CAD/LAS/GeoJSON export routes."""

import json
from pathlib import Path
import re
from typing import Callable, List, Optional
import numpy as np
from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import FileResponse
from sqlalchemy.orm import Session

from app.api.routes._helpers import get_layer, get_or_404, save_layer_labels
from app.core.classes import CLASS_DEFINITIONS, CLASS_NAMES
from app.core.config import settings
from app.core.database import get_db
from app.core.units import SURVEY_UNITS, normalize_unit
from app.ml.inference.gen8_bridge import snap_polyline_to_curb_corners
from app.ml.vectorization.fit_metrics import evaluate_geometry_against_cloud, polyline_length_m
from app.models.entities import Annotator, CustomClass, GeometricAnnotation, PointCloud, PointLabelLayer
from app.schemas.api import AnnotatorCreate, AnnotatorOut, ClassDefOut, ConsensusResolveRequest, CustomClassCreate, FullLabelsUpdate, GeometryCreate, GeometryOut, GeometryUpdate, LabelDeltaUpdate, SyncCadToLabelsRequest
from app.services.consensus import compute_consensus_metrics, resolve_consensus_labels
from app.services.dxf_exporter import export_geometries_to_dxf
from app.services.geojson_exporter import export_geometries_to_geojson
from app.services.hitl_sync import compute_geometry_shift_metrics, project_cad_geometries_to_point_labels
from app.services.las_exporter import export_classified_las
from app.services.pointcloud_io import load_label_array, load_npz_cache

router = APIRouter(prefix="/api", tags=["annotations"])
_human_layers = lambda db, pc_id: db.query(PointLabelLayer).filter(PointLabelLayer.point_cloud_id == pc_id, PointLabelLayer.annotator_id != "ai").all()
_pc_geoms = lambda db, pc_id, ordered=False: (db.query(GeometricAnnotation).filter(GeometricAnnotation.point_cloud_id == pc_id).order_by(GeometricAnnotation.created_at.desc()) if ordered else db.query(GeometricAnnotation).filter(GeometricAnnotation.point_cloud_id == pc_id)).all()


@router.get("/classes", response_model=List[ClassDefOut])
def list_classes(db: Session = Depends(get_db)):
    return [ClassDefOut(id=c.id, name=c.name, shortcut=c.shortcut, hex_color=c.hex_color, cad_layer=c.cad_layer, is_custom=False) for c in CLASS_DEFINITIONS] + [ClassDefOut(id=c.id, name=c.name, shortcut=c.shortcut or "", hex_color=c.hex_color, cad_layer=c.cad_layer, is_custom=True) for c in db.query(CustomClass).order_by(CustomClass.id.asc()).all()]


@router.post("/classes", response_model=ClassDefOut)
def create_custom_class(payload: CustomClassCreate, db: Session = Depends(get_db)):
    if not (name := (payload.name or "").strip()):
        raise HTTPException(status_code=400, detail="Class name cannot be empty.")
    used = {row.id for row in db.query(CustomClass).all()}
    if (next_id := next((cid for cid in range(11, 32) if cid not in used), None)) is None:
        raise HTTPException(status_code=400, detail="Maximum of 32 classes reached (11 built-in + 21 custom).")
    hex_color = (payload.hex_color or "#f97316").strip()
    if not re.match(r"^#[0-9a-fA-F]{6}$", hex_color):
        hex_color = "#f97316"
    slug = re.sub(r"[^A-Z0-9]", "", name.upper())[:6] or "CLSS"
    cad_layer = (payload.cad_layer or f"V-CUST-{slug}").strip() or f"V-CUST-{slug}"
    row = CustomClass(id=next_id, name=name[:80], hex_color=hex_color, cad_layer=cad_layer[:64], shortcut=(payload.shortcut or "")[:8])
    db.add(row); db.commit(); db.refresh(row)
    return ClassDefOut(id=row.id, name=row.name, shortcut=row.shortcut, hex_color=row.hex_color, cad_layer=row.cad_layer, is_custom=True)


@router.delete("/classes/{class_id}")
def delete_custom_class(class_id: int, db: Session = Depends(get_db)):
    if class_id < 11:
        raise HTTPException(status_code=400, detail="Built-in ASPRS classes (0-10) cannot be deleted.")
    row = get_or_404(db, CustomClass, class_id, "Custom class not found.")
    db.delete(row); db.commit()
    return {"deleted": class_id}


@router.get("/annotators", response_model=List[AnnotatorOut])
def list_annotators(db: Session = Depends(get_db)):
    return db.query(Annotator).order_by(Annotator.created_at.asc()).all()


@router.post("/annotators", response_model=AnnotatorOut)
def create_annotator(payload: AnnotatorCreate, db: Session = Depends(get_db)):
    ann = Annotator(name=payload.name, role=payload.role, color=payload.color)
    db.add(ann); db.commit(); db.refresh(ann)
    return ann


@router.get("/pointclouds/{point_cloud_id}/labels")
def get_labels_summary(point_cloud_id: str, annotator_id: str = Query(default="lead-surveyor"), db: Session = Depends(get_db)):
    get_or_404(db, PointCloud, point_cloud_id)
    layer = get_layer(db, point_cloud_id, annotator_id)
    return {"point_cloud_id": point_cloud_id, "annotator_id": annotator_id, "num_labeled": layer.num_labeled, "class_counts": layer.class_counts, "updated_at": layer.updated_at} if layer else {"point_cloud_id": point_cloud_id, "annotator_id": annotator_id, "num_labeled": 0, "class_counts": {}}


@router.put("/pointclouds/{point_cloud_id}/labels/delta")
def update_labels_delta(point_cloud_id: str, payload: LabelDeltaUpdate, db: Session = Depends(get_db)):
    pc = get_or_404(db, PointCloud, point_cloud_id)
    if len(payload.indices) != len(payload.labels):
        raise HTTPException(status_code=400, detail="indices and labels must have equal length")
    layer = get_layer(db, point_cloud_id, payload.annotator_id)
    arr = load_label_array(Path(layer.labels_path), pc.point_count) if layer else np.zeros(pc.point_count, dtype=np.uint8)
    idx, vals = np.asarray(payload.indices, dtype=np.int64), np.asarray(payload.labels, dtype=np.uint8)
    valid = (idx >= 0) & (idx < pc.point_count)
    arr[idx[valid]] = vals[valid]
    _, num_labeled, counts = save_layer_labels(db, point_cloud_id, payload.annotator_id, arr)
    db.commit()
    return {"num_labeled": num_labeled, "class_counts": counts}


@router.put("/pointclouds/{point_cloud_id}/labels")
def replace_full_labels(point_cloud_id: str, payload: FullLabelsUpdate, db: Session = Depends(get_db)):
    pc = get_or_404(db, PointCloud, point_cloud_id)
    arr = np.asarray(payload.labels, dtype=np.uint8)
    if arr.shape[0] != pc.point_count:
        raise HTTPException(status_code=400, detail=f"Expected {pc.point_count} labels, got {arr.shape[0]}")
    _, num_labeled, counts = save_layer_labels(db, point_cloud_id, payload.annotator_id, arr)
    db.commit()
    return {"num_labeled": num_labeled, "class_counts": counts}


@router.get("/pointclouds/{point_cloud_id}/consensus")
def get_consensus_metrics(point_cloud_id: str, db: Session = Depends(get_db)):
    pc = get_or_404(db, PointCloud, point_cloud_id)
    ann_map = {a.id: a.name for a in db.query(Annotator).all()}
    res = compute_consensus_metrics([(ly.annotator_id, ann_map.get(ly.annotator_id, ly.annotator_id), load_label_array(Path(ly.labels_path), pc.point_count)) for ly in _human_layers(db, point_cloud_id)])
    res.pop("disagreement_mask", None)
    return res


@router.post("/pointclouds/{point_cloud_id}/consensus/resolve")
def resolve_consensus(point_cloud_id: str, payload: ConsensusResolveRequest, db: Session = Depends(get_db)):
    pc = get_or_404(db, PointCloud, point_cloud_id)
    if not (layers := _human_layers(db, point_cloud_id)):
        raise HTTPException(status_code=400, detail="No annotator label layers found")
    merged = resolve_consensus_labels([load_label_array(Path(ly.labels_path), pc.point_count) for ly in layers], strategy=payload.strategy)
    _, num_labeled, counts = save_layer_labels(db, point_cloud_id, payload.target_annotator_id, merged)
    db.commit()
    return {"resolved_annotator_id": payload.target_annotator_id, "num_labeled": num_labeled, "class_counts": counts}


def _load_pos_lbl(db: Session, pc: PointCloud, annotator_id: Optional[str] = None):
    npz = load_npz_cache(Path(pc.npz_path))
    layer = get_layer(db, pc.id, annotator_id or "lead-surveyor")
    return npz["positions"], (load_label_array(Path(layer.labels_path), pc.point_count) if layer else npz["labels"])


def _apply_fit_metrics(geom: GeometricAnnotation, positions: np.ndarray, labels: np.ndarray) -> dict:
    attrs = dict(geom.attributes or {})
    attrs["fit"] = fit = evaluate_geometry_against_cloud(geom.geometry or {}, geom.annotation_type, int(geom.class_id), positions, labels)
    if geom.annotation_type == "polyline":
        if (verts := np.asarray((geom.geometry or {}).get("vertices") or [], dtype=np.float32)).shape[0] >= 2:
            attrs["span_length_m" if "span_length_m" in attrs else "length_m"] = round(polyline_length_m(verts, closed=False), 2)
    elif geom.annotation_type == "polygon" and "area_m2" in fit:
        attrs["area_m2"] = fit["area_m2"]
    return attrs


@router.get("/pointclouds/{point_cloud_id}/geometries", response_model=List[GeometryOut])
def list_geometries(point_cloud_id: str, db: Session = Depends(get_db)):
    return _pc_geoms(db, point_cloud_id, ordered=True)


@router.post("/pointclouds/{point_cloud_id}/geometries/evaluate-fits", response_model=List[GeometryOut])
def evaluate_all_geometry_fits(point_cloud_id: str, db: Session = Depends(get_db)):
    pc = get_or_404(db, PointCloud, point_cloud_id)
    if not (geoms := _pc_geoms(db, point_cloud_id, ordered=True)):
        return []
    pos, lbl = _load_pos_lbl(db, pc)
    for g in geoms:
        g.attributes = _apply_fit_metrics(g, pos, lbl)
    db.commit()
    for g in geoms:
        db.refresh(g)
    return geoms


@router.post("/pointclouds/{point_cloud_id}/geometries", response_model=GeometryOut)
def create_geometry(point_cloud_id: str, payload: GeometryCreate, db: Session = Depends(get_db)):
    pc = get_or_404(db, PointCloud, point_cloud_id)
    geom = GeometricAnnotation(point_cloud_id=point_cloud_id, annotator_id=payload.annotator_id, annotation_type=payload.annotation_type, class_id=payload.class_id, instance_id=payload.instance_id, label=payload.label or payload.annotation_type.upper(), geometry=payload.geometry, attributes=payload.attributes, confidence=payload.confidence, source=payload.source, review_status="approved" if payload.source == "manual" else "unreviewed", original_geometry=payload.geometry, edit_count=0)
    geom.attributes = _apply_fit_metrics(geom, *_load_pos_lbl(db, pc, payload.annotator_id))
    db.add(geom); db.commit(); db.refresh(geom)
    return geom


@router.patch("/geometries/{geom_id}", response_model=GeometryOut)
def update_geometry(geom_id: str, payload: GeometryUpdate, db: Session = Depends(get_db)):
    geom = get_or_404(db, GeometricAnnotation, geom_id, "Geometry not found")
    attrs = {**(geom.attributes or {}), **(payload.attributes or {})}
    if payload.annotator_id:
        attrs["last_editor"] = payload.annotator_id
    if payload.class_id is not None:
        geom.class_id = payload.class_id
    if payload.label is not None:
        geom.label = payload.label
    if payload.geometry is not None:
        geom.original_geometry = geom.original_geometry or geom.geometry
        geom.geometry, geom.edit_count, geom.review_status = payload.geometry, int(geom.edit_count or 0) + 1, payload.review_status or "corrected"
        attrs["hitl"] = compute_geometry_shift_metrics(geom.original_geometry or payload.geometry, payload.geometry, geom.annotation_type)
    elif payload.review_status is not None:
        geom.review_status = payload.review_status
    geom.attributes = attrs
    if (payload.geometry is not None or payload.class_id is not None) and (pc := db.query(PointCloud).filter(PointCloud.id == geom.point_cloud_id).first()):
        geom.attributes = _apply_fit_metrics(geom, *_load_pos_lbl(db, pc, payload.annotator_id))
    db.commit(); db.refresh(geom)
    return geom


@router.post("/geometries/{geom_id}/revert", response_model=GeometryOut)
def revert_geometry(geom_id: str, db: Session = Depends(get_db)):
    geom = get_or_404(db, GeometricAnnotation, geom_id, "Geometry not found")
    if geom.original_geometry is not None:
        geom.geometry = geom.original_geometry
    geom.review_status = "unreviewed" if geom.source == "ai" else "approved"
    attrs = dict(geom.attributes or {})
    attrs.pop("hitl", None)
    geom.attributes = attrs
    if pc := db.query(PointCloud).filter(PointCloud.id == geom.point_cloud_id).first():
        geom.attributes = _apply_fit_metrics(geom, *_load_pos_lbl(db, pc))
    db.commit(); db.refresh(geom)
    return geom


@router.get("/pointclouds/{point_cloud_id}/hitl/summary")
def get_hitl_summary(point_cloud_id: str, db: Session = Depends(get_db)):
    geoms = _pc_geoms(db, point_cloud_id)
    shifts = [float((g.attributes or {}).get("hitl", {}).get("mean_vertex_shift_m", 0.0)) for g in geoms if g.review_status == "corrected"]
    return {
        "total": len(geoms), "unreviewed": sum(1 for g in geoms if (g.review_status or "unreviewed") == "unreviewed"),
        "approved": sum(1 for g in geoms if g.review_status == "approved"), "corrected": sum(1 for g in geoms if g.review_status == "corrected"),
        "manual": sum(1 for g in geoms if g.source == "manual"), "total_edits": sum(int(g.edit_count or 0) for g in geoms),
        "mean_shift_m": round(float(np.mean(shifts)), 4) if shifts else 0.0,
    }


@router.post("/pointclouds/{point_cloud_id}/hitl/sync-labels")
def sync_cad_to_labels(point_cloud_id: str, payload: SyncCadToLabelsRequest, db: Session = Depends(get_db)):
    pc = get_or_404(db, PointCloud, point_cloud_id)
    q = db.query(GeometricAnnotation).filter(GeometricAnnotation.point_cloud_id == point_cloud_id)
    geoms = (q.filter(GeometricAnnotation.id.in_(payload.geometry_ids)) if payload.geometry_ids else q.filter(GeometricAnnotation.review_status.in_(["approved", "corrected"]))).all() or _pc_geoms(db, point_cloud_id)
    npz = load_npz_cache(Path(pc.npz_path))
    layer = get_layer(db, point_cloud_id, payload.annotator_id)
    cur_lbl = load_label_array(Path(layer.labels_path), pc.point_count) if layer else npz["labels"].copy()
    updated_lbl, num_changed = project_cad_geometries_to_point_labels(npz["positions"], cur_lbl, geoms, payload.tolerance_m)
    _, num_labeled, counts = save_layer_labels(db, point_cloud_id, payload.annotator_id, updated_lbl)
    db.commit()
    return {"annotator_id": payload.annotator_id, "geometries_synced": len(geoms), "updated_points": num_changed, "num_labeled": num_labeled, "class_counts": counts}


@router.post("/pointclouds/{point_cloud_id}/export/hitl-corrections")
def export_hitl_corrections(point_cloud_id: str, db: Session = Depends(get_db)):
    pc = get_or_404(db, PointCloud, point_cloud_id)
    records = [{"id": g.id, "label": g.label, "annotation_type": g.annotation_type, "class_id": g.class_id, "source": g.source, "review_status": g.review_status, "edit_count": g.edit_count, "original_geometry": g.original_geometry, "corrected_geometry": g.geometry, "hitl_metrics": (g.attributes or {}).get("hitl", {})} for g in _pc_geoms(db, point_cloud_id)]
    (out := settings.exports_dir / f"{point_cloud_id}_hitl_corrections.json").write_text(json.dumps({"point_cloud_id": pc.id, "records": records}, indent=2), encoding="utf-8")
    return FileResponse(out, filename=f"{Path(pc.filename).stem}_hitl.json", media_type="application/json")


@router.post("/geometries/{geom_id}/snap-corners")
@router.post("/annotations/{geom_id}/snap-corners")
def snap_geometry_curb_corners(
    geom_id: str,
    derive_boc: bool = Query(default=False),
    db: Session = Depends(get_db),
):
    """Snap a curb polyline (TOC or FL) onto exact 2 cm 3D concrete corners via V3 dual-profile judge."""
    geom = get_or_404(db, GeometricAnnotation, geom_id, "Geometry not found")
    if geom.annotation_type != "polyline" or not (geom.geometry or {}).get("vertices"):
        raise HTTPException(status_code=400, detail="Corner snapping requires a polyline geometry")
    pc = get_or_404(db, PointCloud, geom.point_cloud_id)
    npz = load_npz_cache(Path(pc.npz_path))
    pos, lbl = _load_pos_lbl(db, pc)

    ftype = str((geom.geometry or {}).get("feature_type") or geom.label or "TOC")
    paired_fl = None
    for other in _pc_geoms(db, pc.id):
        if other.id != geom.id and (other.geometry or {}).get("feature_type") in ("curb_flowline", "FL"):
            paired_fl = (other.geometry or {}).get("vertices")
            break

    res = snap_polyline_to_curb_corners(pos, npz.get("rgb"), geom.geometry["vertices"], ftype, paired_fl, derive_boc=derive_boc)
    geom.original_geometry = geom.original_geometry or geom.geometry
    next_geom = {**geom.geometry, "vertices": res["vertices"]}
    attrs = {**(geom.attributes or {}), "snap_mode": "gen8_v3_corner_lock", "snapped_stations": res["snapped_stations"]}
    attrs["hitl"] = compute_geometry_shift_metrics(geom.original_geometry, next_geom, geom.annotation_type)
    geom.geometry = next_geom
    geom.edit_count = int(geom.edit_count or 0) + 1
    geom.review_status = "corrected"
    geom.attributes = attrs
    geom.attributes = _apply_fit_metrics(geom, pos, lbl)

    created_boc = None
    if res.get("boc_vertices"):
        boc_geom_d = {"vertices": res["boc_vertices"], "feature_type": "back_of_curb"}
        created_boc = GeometricAnnotation(
            point_cloud_id=pc.id,
            annotator_id=geom.annotator_id,
            annotation_type="polyline",
            class_id=3,
            instance_id=int(geom.instance_id or 1) + 100,
            label="Back of Curb (Coupled 15cm)",
            geometry=boc_geom_d,
            attributes={"length_m": round(polyline_length_m(np.asarray(res["boc_vertices"], dtype=np.float32)), 2), "provenance": "Gen-8 V3 Coupled BOC", "coordinate_frame": "Local SLAM (m)"},
            confidence=float(geom.confidence or 0.8),
            source=geom.source,
            review_status="corrected",
            original_geometry=boc_geom_d,
            edit_count=0,
        )
        created_boc.attributes = _apply_fit_metrics(created_boc, pos, lbl)
        db.add(created_boc)

    db.commit()
    db.refresh(geom)
    if created_boc is not None:
        db.refresh(created_boc)

    return {
        "updated": GeometryOut.model_validate(geom).model_dump(mode="json"),
        "derived_boc": GeometryOut.model_validate(created_boc).model_dump(mode="json") if created_boc else None,
        "snapped_stations": res["snapped_stations"],
    }


@router.delete("/geometries/{geom_id}")
def delete_geometry(geom_id: str, db: Session = Depends(get_db)):
    geom = get_or_404(db, GeometricAnnotation, geom_id, "Geometry not found")
    db.delete(geom); db.commit()
    return {"deleted": geom_id}


def _export_vector(db: Session, pc_id: str, unit: str, ext: str, media_type: str, exporter: Callable) -> FileResponse:
    pc = get_or_404(db, PointCloud, pc_id)
    norm_unit = normalize_unit(unit)
    sfx = "" if norm_unit == "m" else f"_{SURVEY_UNITS[norm_unit]['short']}"
    exporter(out := settings.exports_dir / f"{pc_id}{sfx}.{ext}", _pc_geoms(db, pc_id), offset=pc.offset or [0.0, 0.0, 0.0], unit=norm_unit)
    return FileResponse(out, filename=f"{Path(pc.filename).stem}_survai{sfx}.{ext}", media_type=media_type)


@router.post("/pointclouds/{point_cloud_id}/export/dxf")
def export_dxf(point_cloud_id: str, unit: str = Query(default="intl_ft"), db: Session = Depends(get_db)):
    return _export_vector(db, point_cloud_id, unit, "dxf", "application/dxf", export_geometries_to_dxf)


@router.post("/pointclouds/{point_cloud_id}/export/geojson")
def export_geojson(point_cloud_id: str, unit: str = Query(default="intl_ft"), db: Session = Depends(get_db)):
    return _export_vector(db, point_cloud_id, unit, "geojson", "application/geo+json", export_geometries_to_geojson)


@router.post("/pointclouds/{point_cloud_id}/export/las")
def export_las(point_cloud_id: str, annotator_id: str = Query(default="lead-surveyor"), unit: str = Query(default="intl_ft"), db: Session = Depends(get_db)):
    pc = get_or_404(db, PointCloud, point_cloud_id)
    norm_unit, layer = normalize_unit(unit), get_layer(db, point_cloud_id, annotator_id)
    labels = load_label_array(Path(layer.labels_path), pc.point_count) if layer else np.zeros(pc.point_count, dtype=np.uint8)
    sfx = "" if norm_unit == "m" else f"_{SURVEY_UNITS[norm_unit]['short']}"
    export_classified_las(out := settings.exports_dir / f"{point_cloud_id}_classified{sfx}.las", Path(pc.npz_path), labels, offset=pc.offset or [0.0, 0.0, 0.0], unit=norm_unit)
    return FileResponse(out, filename=f"{Path(pc.filename).stem}_classified{sfx}.las", media_type="application/octet-stream")


@router.post("/pointclouds/{point_cloud_id}/export/json-labels")
def export_json_labels(point_cloud_id: str, annotator_id: str = Query(default="lead-surveyor"), db: Session = Depends(get_db)):
    pc = get_or_404(db, PointCloud, point_cloud_id)
    layer = get_layer(db, point_cloud_id, annotator_id)
    labels = load_label_array(Path(layer.labels_path), pc.point_count).tolist() if layer else []
    payload = {"point_cloud_id": pc.id, "filename": pc.filename, "annotator_id": annotator_id, "class_names": CLASS_NAMES, "point_labels": labels, "geometries": [{"id": g.id, "annotation_type": g.annotation_type, "class_id": g.class_id, "label": g.label, "geometry": g.geometry, "attributes": g.attributes, "source": g.source} for g in _pc_geoms(db, point_cloud_id)]}
    (out := settings.exports_dir / f"{point_cloud_id}_labels.json").write_text(json.dumps(payload), encoding="utf-8")
    return FileResponse(out, filename=f"{Path(pc.filename).stem}_labels.json", media_type="application/json")

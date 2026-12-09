"""Shared route & worker helpers for DB lookups, label layers, WebSockets, and binary responses."""

import asyncio
from pathlib import Path
from typing import Any, Dict, List, Optional, Type, TypeVar

import numpy as np
from fastapi import HTTPException, Response, WebSocket, WebSocketDisconnect
from sqlalchemy.orm import Session

from app.core.config import settings
from app.models.entities import GeometricAnnotation, PointCloud, PointLabelLayer
from app.services.pointcloud_io import load_label_array, load_npz_cache, save_label_array
from app.workers.job_manager import job_hub

T = TypeVar("T")


def get_or_404(db: Session, model: Type[T], obj_id: str, detail: Optional[str] = None) -> T:
    obj = db.query(model).filter(model.id == obj_id).first()
    if not obj:
        raise HTTPException(status_code=404, detail=detail or f"{model.__name__} not found")
    return obj


def get_layer(db: Session, pc_id: str, annotator_id: str) -> Optional[PointLabelLayer]:
    return (
        db.query(PointLabelLayer)
        .filter(PointLabelLayer.point_cloud_id == pc_id, PointLabelLayer.annotator_id == annotator_id)
        .first()
    )


def save_layer_labels(
    db: Session,
    pc_id: str,
    annotator_id: str,
    labels: np.ndarray,
    confidence: Optional[np.ndarray] = None,
) -> tuple[PointLabelLayer, int, Dict[str, int]]:
    layer = get_layer(db, pc_id, annotator_id)
    if not layer:
        layer = PointLabelLayer(
            point_cloud_id=pc_id,
            annotator_id=annotator_id,
            labels_path=str(settings.labels_dir / f"{pc_id}_{annotator_id}.npy"),
        )
        db.add(layer)
    num_labeled, counts = save_label_array(Path(layer.labels_path), labels)
    layer.num_labeled = num_labeled
    layer.class_counts = counts
    if confidence is not None:
        conf_path = Path(layer.confidence_path) if layer.confidence_path else (settings.labels_dir / f"{pc_id}_{annotator_id}_conf.npy")
        np.save(conf_path, confidence.astype(np.float32))
        layer.confidence_path = str(conf_path)
    return layer, num_labeled, counts


def resolve_pc_labels(
    db: Session,
    pc: PointCloud,
    label_source: str = "auto",
    npz: Optional[dict] = None,
    fallback_to_auto: bool = True,
) -> np.ndarray:
    """Resolve point labels for a PointCloud from explicit layer, priority auto-order, or raw NPZ."""
    raw_npz = lambda: (npz if npz is not None else load_npz_cache(Path(pc.npz_path)))["labels"]
    src = (label_source or "auto").strip().lower()
    if src == "raw_npz":
        return raw_npz()

    layers = db.query(PointLabelLayer).filter(PointLabelLayer.point_cloud_id == pc.id).all()
    by_ann = {lyr.annotator_id: lyr for lyr in layers}

    if src != "auto":
        lyr = by_ann.get(label_source) or by_ann.get(src)
        if lyr and Path(lyr.labels_path).exists():
            arr = load_label_array(Path(lyr.labels_path), pc.point_count)
            if not fallback_to_auto or int(np.count_nonzero(arr)) > 0 or src in ("lead-surveyor", "ai", "consensus"):
                return arr
        if not fallback_to_auto:
            return raw_npz()

    for lyr in [by_ann.get(p) for p in ("lead-surveyor", "consensus", "ai")] + layers:
        if lyr and Path(lyr.labels_path).exists():
            arr = load_label_array(Path(lyr.labels_path), pc.point_count)
            if int(np.count_nonzero(arr)) > 0:
                return arr
    return raw_npz()


def replace_ai_geometries(db: Session, point_cloud_id: str, features: List[dict]) -> List[GeometricAnnotation]:
    db.query(GeometricAnnotation).filter(
        GeometricAnnotation.point_cloud_id == point_cloud_id,
        GeometricAnnotation.source == "ai",
    ).delete()
    rows: List[GeometricAnnotation] = []
    for feat in features:
        row = GeometricAnnotation(
            point_cloud_id=point_cloud_id,
            annotator_id="ai",
            annotation_type=feat["annotation_type"],
            class_id=feat["class_id"],
            instance_id=feat.get("instance_id", 1),
            label=feat.get("label", ""),
            geometry=feat["geometry"],
            attributes=feat.get("attributes", {}),
            confidence=feat.get("confidence", 0.9),
            source="ai",
            review_status="unreviewed",
            original_geometry=feat["geometry"],
            edit_count=0,
        )
        db.add(row)
        rows.append(row)
    return rows


async def ws_stream_loop(websocket: WebSocket, channel: str) -> None:
    await websocket.accept()
    q = job_hub.subscribe(channel, asyncio.get_running_loop())
    try:
        while True:
            try:
                msg = await asyncio.wait_for(q.get(), timeout=20.0)
                await websocket.send_json(msg)
                if msg.get("type") in ("completed", "failed"):
                    break
            except asyncio.TimeoutError:
                await websocket.send_json({"type": "ping"})
    except WebSocketDisconnect:
        pass
    finally:
        job_hub.unsubscribe(channel, q)


def binary_response(blob: bytes, headers: Dict[str, Any]) -> Response:
    hdrs = {k: str(v) for k, v in headers.items()}
    hdrs["Access-Control-Expose-Headers"] = ", ".join(hdrs.keys())
    return Response(content=blob, media_type="application/octet-stream", headers=hdrs)

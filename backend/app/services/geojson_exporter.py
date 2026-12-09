"""GeoJSON RFC 7946 exporter for extracted/annotated 3D vector geometries."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence

from app.core.classes import CLASS_BY_ID
from app.core.units import SURVEY_UNITS, meters_to_unit_factor, normalize_unit
from app.services.dxf_exporter import FEATURE_LAYER_MAP


def export_geometries_to_geojson(
    out_path: Path,
    geometries: Iterable,
    offset: Sequence[float] = (0.0, 0.0, 0.0),
    unit: str = "intl_ft",
) -> Path:
    norm_unit = normalize_unit(unit)
    scale = meters_to_unit_factor(norm_unit)
    unit_info = SURVEY_UNITS[norm_unit]
    ox, oy, oz = float(offset[0]), float(offset[1]), float(offset[2])
    features: List[Dict[str, Any]] = []

    for g in geometries:
        cls_def = CLASS_BY_ID.get(g.class_id)
        geom = g.geometry or {}
        cad_layer = FEATURE_LAYER_MAP.get(geom.get("feature_type", ""), cls_def.cad_layer if cls_def else "V-MISC-UNCL")
        props = {
            "id": g.id, "label": g.label, "class_id": g.class_id,
            "class_name": cls_def.name if cls_def else "Unknown", "cad_layer": cad_layer,
            "annotation_type": g.annotation_type, "source": g.source,
            "confidence": g.confidence, "unit": norm_unit, **(g.attributes or {}),
        }

        if g.annotation_type == "polyline":
            coords = [[(v[0] + ox) * scale, (v[1] + oy) * scale, (v[2] + oz) * scale] for v in geom.get("vertices", [])]
            geo = {"type": "LineString", "coordinates": coords}
        elif g.annotation_type == "polygon":
            coords = [[(v[0] + ox) * scale, (v[1] + oy) * scale, (v[2] + oz) * scale] for v in geom.get("vertices", [])]
            if coords and coords[0] != coords[-1]:
                coords.append(coords[0])
            geo = {"type": "Polygon", "coordinates": [coords]}
        elif g.annotation_type == "obb":
            c, s = geom.get("center", [0.0, 0.0, 0.0]), geom.get("size", [1.0, 1.0, 1.0])
            hl, hw = s[0] * 0.5, s[1] * 0.5
            ca, sa = math.cos(float(geom.get("yaw", 0.0))), math.sin(float(geom.get("yaw", 0.0)))
            ring = [
                [(c[0] + ox + lx * ca - ly * sa) * scale, (c[1] + oy + lx * sa + ly * ca) * scale, (c[2] + oz) * scale]
                for lx, ly in ((-hl, -hw), (hl, -hw), (hl, hw), (-hl, hw), (-hl, -hw))
            ]
            geo = {"type": "Polygon", "coordinates": [ring]}
        else:
            continue
        features.append({"type": "Feature", "geometry": geo, "properties": props})

    out_path.write_text(json.dumps({
        "type": "FeatureCollection", "unit": norm_unit,
        "unit_short": unit_info["short"], "meters_per_unit": unit_info["meters_per_unit"],
        "features": features,
    }, indent=2), encoding="utf-8")
    return out_path

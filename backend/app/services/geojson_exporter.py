"""GeoJSON RFC 7946 exporter for extracted/annotated 3D vector geometries."""

import json
import math
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence

from app.core.classes import CLASS_BY_ID
from app.core.units import SURVEY_UNITS, meters_to_unit_factor, normalize_unit


def export_geometries_to_geojson(
    out_path: Path,
    geometries: Iterable,
    offset: Sequence[float] = (0.0, 0.0, 0.0),
    unit: str = "m",
) -> Path:
    norm_unit = normalize_unit(unit)
    scale = meters_to_unit_factor(norm_unit)
    unit_info = SURVEY_UNITS[norm_unit]
    ox, oy, oz = float(offset[0]), float(offset[1]), float(offset[2])
    features: List[Dict[str, Any]] = []

    for g in geometries:
        cls_def = CLASS_BY_ID.get(g.class_id)
        geom = g.geometry or {}
        ftype = geom.get("feature_type", "")
        cad_layer = cls_def.cad_layer if cls_def else "V-MISC-UNCL"
        if ftype == "edge_of_pavement":
            cad_layer = "V-ROAD-EOP"
        elif ftype in ("curb_flowline", "curb_bottom"):
            cad_layer = "V-ROAD-CURB-FL"
        elif ftype == "back_of_curb":
            cad_layer = "V-ROAD-CURB-BC"
        elif ftype == "building_roofline":
            cad_layer = "V-BLDG-ROOF"
        props = {
            "id": g.id,
            "label": g.label,
            "class_id": g.class_id,
            "class_name": cls_def.name if cls_def else "Unknown",
            "cad_layer": cad_layer,
            "annotation_type": g.annotation_type,
            "source": g.source,
            "confidence": g.confidence,
            "unit": norm_unit,
            **(g.attributes or {}),
        }

        if g.annotation_type == "polyline":
            verts = geom.get("vertices", [])
            coords = [[(v[0] + ox) * scale, (v[1] + oy) * scale, (v[2] + oz) * scale] for v in verts]
            geo = {"type": "LineString", "coordinates": coords}
        elif g.annotation_type == "polygon":
            verts = geom.get("vertices", [])
            coords = [[(v[0] + ox) * scale, (v[1] + oy) * scale, (v[2] + oz) * scale] for v in verts]
            if coords and coords[0] != coords[-1]:
                coords.append(coords[0])
            geo = {"type": "Polygon", "coordinates": [coords]}
        elif g.annotation_type == "obb":
            c = geom.get("center", [0.0, 0.0, 0.0])
            s = geom.get("size", [1.0, 1.0, 1.0])
            yaw = float(geom.get("yaw", 0.0))
            hl, hw = s[0] * 0.5, s[1] * 0.5
            ca, sa = math.cos(yaw), math.sin(yaw)
            corners = [(-hl, -hw), (hl, -hw), (hl, hw), (-hl, hw), (-hl, -hw)]
            ring = [
                [
                    (c[0] + ox + lx * ca - ly * sa) * scale,
                    (c[1] + oy + lx * sa + ly * ca) * scale,
                    (c[2] + oz) * scale,
                ]
                for lx, ly in corners
            ]
            geo = {"type": "Polygon", "coordinates": [ring]}
        else:
            continue

        features.append({"type": "Feature", "geometry": geo, "properties": props})

    fc = {
        "type": "FeatureCollection",
        "unit": norm_unit,
        "unit_short": unit_info["short"],
        "meters_per_unit": unit_info["meters_per_unit"],
        "features": features,
    }
    out_path.write_text(json.dumps(fc, indent=2), encoding="utf-8")
    return out_path

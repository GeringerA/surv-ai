"""Professional Civil CAD DXF exporter using ezdxf (NCS layers, 3D polylines, pole blocks)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Iterable, Sequence

import ezdxf

from app.core.classes import CLASS_BY_ID
from app.core.units import SURVEY_UNITS, meters_to_unit_factor, normalize_unit

LAYER_COLORS = {
    "V-ROAD-EOP": 30, "V-ROAD-CURB-FL": 4, "V-ROAD-CURB-BC": 6,
    "V-ROAD-CURB-TOP": 3, "V-ROAD-CURB-BOT": 32, "V-ROAD-CNTR": 2,
    "V-PVMT-SWLK-EDGE": 5, "V-PVMT-SWLK-BACK": 5, "V-PVMT-DRVW": 30,
    "V-TOPO-MAJR": 30, "V-TOPO-MINR": 22, "V-VEG-TREE-CNPY": 3,
    "V-UTIL-POLE": 6, "V-UTIL-OHWR": 1, "V-BLDG-OTLN": 1, "V-BLDG-ROOF": 140,
    "V-ROAD-SIGN": 2, "V-TOPO-GRND": 34, "V-ROAD-ASPH": 8, "V-MISC-VEHC": 5,
}
FEATURE_LAYER_MAP = {
    "edge_of_pavement": "V-ROAD-EOP",
    "curb_flowline": "V-ROAD-CURB-FL",
    "curb_bottom": "V-ROAD-CURB-FL",
    "top_of_curb": "V-ROAD-CURB-TOP",
    "back_of_curb": "V-ROAD-CURB-BC",
    "road_centerline": "V-ROAD-CNTR",
    "sidewalk_edge": "V-PVMT-SWLK-EDGE",
    "sidewalk_back": "V-PVMT-SWLK-BACK",
    "driveway": "V-PVMT-DRVW",
    "contour_major": "V-TOPO-MAJR",
    "contour_minor": "V-TOPO-MINR",
    "building_footprint": "V-BLDG-OTLN",
    "tree_canopy": "V-VEG-TREE-CNPY",
    "building_roofline": "V-BLDG-ROOF",
}


def export_geometries_to_dxf(
    out_path: Path,
    geometries: Iterable,
    offset: Sequence[float] = (0.0, 0.0, 0.0),
    unit: str = "intl_ft",
) -> Path:
    """Export annotated/extracted OBBs, polylines, and polygons to an R2010 DXF file."""
    norm_unit = normalize_unit(unit)
    scale = meters_to_unit_factor(norm_unit)
    unit_info = SURVEY_UNITS[norm_unit]
    doc = ezdxf.new("R2010")
    doc.header["$INSUNITS"] = unit_info["dxf_insunits"]
    doc.header["$MEASUREMENT"] = unit_info["dxf_measurement"]
    msp = doc.modelspace()

    for layer_name, aci in LAYER_COLORS.items():
        if layer_name not in doc.layers:
            doc.layers.add(layer_name, color=aci)
    if "SURVAI_POLE" not in doc.blocks:
        blk = doc.blocks.new(name="SURVAI_POLE")
        blk.add_circle((0, 0), radius=0.25 * scale)
        blk.add_line((-0.35 * scale, 0), (0.35 * scale, 0))
        blk.add_line((0, -0.35 * scale), (0, 0.35 * scale))

    ox, oy, oz = float(offset[0]), float(offset[1]), float(offset[2])
    for g in geometries:
        cls_def = CLASS_BY_ID.get(g.class_id)
        geom = g.geometry or {}
        layer = FEATURE_LAYER_MAP.get(geom.get("feature_type", ""), cls_def.cad_layer if cls_def else "V-MISC-UNCL")
        if layer not in doc.layers:
            doc.layers.add(layer, color=7)

        if g.annotation_type in ("polyline", "polygon"):
            verts = geom.get("vertices", [])
            if len(verts) >= (3 if g.annotation_type == "polygon" else 2):
                pts = [((v[0] + ox) * scale, (v[1] + oy) * scale, (v[2] + oz) * scale) for v in verts]
                if g.annotation_type == "polygon":
                    pts.append(pts[0])
                msp.add_polyline3d(pts, dxfattribs={"layer": layer})
        elif g.annotation_type == "obb":
            c, s = geom.get("center", [0.0, 0.0, 0.0]), geom.get("size", [1.0, 1.0, 1.0])
            cx, cy, cz = (c[0] + ox) * scale, (c[1] + oy) * scale, (c[2] + oz) * scale
            if g.class_id == 7:
                base_z = (float((g.attributes or {}).get("base_z_m", c[2] - s[2] * 0.5)) + oz) * scale
                msp.add_blockref("SURVAI_POLE", (cx, cy, base_z), dxfattribs={"layer": layer})
            else:
                hl, hw = s[0] * 0.5 * scale, s[1] * 0.5 * scale
                ca, sa = math.cos(float(geom.get("yaw", 0.0))), math.sin(float(geom.get("yaw", 0.0)))
                z_bot = cz - s[2] * 0.5 * scale
                pts = [(cx + lx * ca - ly * sa, cy + lx * sa + ly * ca, z_bot) for lx, ly in ((-hl, -hw), (hl, -hw), (hl, hw), (-hl, hw), (-hl, -hw))]
                msp.add_polyline3d(pts, dxfattribs={"layer": layer})

    doc.saveas(str(out_path))
    return out_path

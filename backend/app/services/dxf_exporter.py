"""Professional Civil CAD DXF exporter using ezdxf (NCS layers, 3D polylines, pole blocks)."""

from pathlib import Path
from typing import Iterable, List, Sequence

import ezdxf

from app.core.classes import CLASS_BY_ID
from app.core.units import SURVEY_UNITS, meters_to_unit_factor, normalize_unit


# AutoCAD Color Index (ACI) approximations per NCS layer
LAYER_COLORS = {
    "V-ROAD-EOP": 4,         # Cyan / Edge of Pavement
    "V-ROAD-CURB-FL": 40,    # Amber / Flowline
    "V-ROAD-CURB-BC": 2,     # Yellow / Back of Curb
    "V-ROAD-CURB-TOP": 40,
    "V-ROAD-CURB-BOT": 32,
    "V-UTIL-POLE": 6,        # Magenta
    "V-UTIL-OHWR": 1,        # Red
    "V-BLDG-OTLN": 4,        # Cyan
    "V-BLDG-ROOF": 140,      # Sky Blue
    "V-ROAD-SIGN": 2,        # Yellow
    "V-TOPO-GRND": 34,       # Brown
    "V-ROAD-ASPH": 8,        # Dark Gray
    "V-MISC-VEHC": 5,        # Blue
}


def export_geometries_to_dxf(
    out_path: Path,
    geometries: Iterable,
    offset: Sequence[float] = (0.0, 0.0, 0.0),
    unit: str = "m",
) -> Path:
    """Export annotated/extracted OBBs, polylines, and polygons to an R2010 DXF file."""
    norm_unit = normalize_unit(unit)
    scale = meters_to_unit_factor(norm_unit)
    unit_info = SURVEY_UNITS[norm_unit]

    doc = ezdxf.new("R2010")
    doc.header["$INSUNITS"] = unit_info["dxf_insunits"]
    doc.header["$MEASUREMENT"] = unit_info["dxf_measurement"]
    msp = doc.modelspace()

    # Define NCS layers
    for layer_name, aci in LAYER_COLORS.items():
        if layer_name not in doc.layers:
            doc.layers.add(layer_name, color=aci)

    # Create reusable Pole symbol block (scaled to output unit)
    if "SURVAI_POLE" not in doc.blocks:
        pole_blk = doc.blocks.new(name="SURVAI_POLE")
        pole_blk.add_circle((0, 0), radius=0.25 * scale)
        pole_blk.add_line((-0.35 * scale, 0), (0.35 * scale, 0))
        pole_blk.add_line((0, -0.35 * scale), (0, 0.35 * scale))

    ox, oy, oz = float(offset[0]), float(offset[1]), float(offset[2])

    for g in geometries:
        cls_def = CLASS_BY_ID.get(g.class_id)
        layer = cls_def.cad_layer if cls_def else "V-MISC-UNCL"
        geom = g.geometry or {}
        ftype = geom.get("feature_type", "")

        if ftype == "edge_of_pavement":
            layer = "V-ROAD-EOP"
        elif ftype in ("curb_flowline", "curb_bottom"):
            layer = "V-ROAD-CURB-FL"
        elif ftype == "back_of_curb":
            layer = "V-ROAD-CURB-BC"
        elif ftype == "building_roofline":
            layer = "V-BLDG-ROOF"
        if layer not in doc.layers:
            doc.layers.add(layer, color=7)

        if g.annotation_type == "polyline":
            verts = geom.get("vertices", [])
            if len(verts) >= 2:
                pts3d = [((v[0] + ox) * scale, (v[1] + oy) * scale, (v[2] + oz) * scale) for v in verts]
                msp.add_polyline3d(pts3d, dxfattribs={"layer": layer})

        elif g.annotation_type == "polygon":
            verts = geom.get("vertices", [])
            if len(verts) >= 3:
                pts3d = [((v[0] + ox) * scale, (v[1] + oy) * scale, (v[2] + oz) * scale) for v in verts]
                pts3d.append(pts3d[0])
                msp.add_polyline3d(pts3d, dxfattribs={"layer": layer})

        elif g.annotation_type == "obb":
            center = geom.get("center", [0.0, 0.0, 0.0])
            size = geom.get("size", [1.0, 1.0, 1.0])
            yaw = float(geom.get("yaw", 0.0))
            cx = (center[0] + ox) * scale
            cy = (center[1] + oy) * scale
            cz = (center[2] + oz) * scale

            if g.class_id == 7:
                # Insert pole block at ground base elevation
                base_z = (float((g.attributes or {}).get("base_z_m", center[2] - size[2] * 0.5)) + oz) * scale
                msp.add_blockref("SURVAI_POLE", (cx, cy, base_z), dxfattribs={"layer": layer})
            else:
                # 2D footprint box of OBB at base Z
                import math
                hl, hw = size[0] * 0.5 * scale, size[1] * 0.5 * scale
                ca, sa = math.cos(yaw), math.sin(yaw)
                corners = [(-hl, -hw), (hl, -hw), (hl, hw), (-hl, hw)]
                pts = [
                    (cx + lx * ca - ly * sa, cy + lx * sa + ly * ca, cz - size[2] * 0.5 * scale)
                    for lx, ly in corners
                ]
                pts.append(pts[0])
                msp.add_polyline3d(pts, dxfattribs={"layer": layer})

    doc.saveas(str(out_path))
    return out_path

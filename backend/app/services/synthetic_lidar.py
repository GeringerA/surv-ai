"""Procedural civil-engineering LiDAR corridor generator.

Generates realistic urban/highway mobile mapping scans containing:
- Crowned asphalt roadway + retroreflective lane markings
- Left/right raised concrete curbs (15cm step) + sidewalks
- Orthogonal buildings (walls + flat/pitched roofs)
- Cylindrical utility poles + overhead catenary power lines
- Traffic signs, parked vehicles, trees, and embankment ground
"""

from pathlib import Path
from typing import Dict, Tuple

import numpy as np

from app.core.classes import CLASS_BY_ID, SURVAI_TO_ASPRS


def _add_points(
    chunks_xyz,
    chunks_rgb,
    chunks_int,
    chunks_lbl,
    xyz: np.ndarray,
    rgb_base: Tuple[int, int, int],
    intensity_base: float,
    class_id: int,
    rng: np.random.Generator,
    rgb_jitter: int = 12,
    int_jitter: float = 0.08,
):
    n = xyz.shape[0]
    if n == 0:
        return
    chunks_xyz.append(xyz.astype(np.float32))
    rgb = np.tile(np.array(rgb_base, dtype=np.int16), (n, 1))
    rgb += rng.integers(-rgb_jitter, rgb_jitter + 1, size=(n, 3), dtype=np.int16)
    chunks_rgb.append(np.clip(rgb, 0, 255).astype(np.uint8))

    inten = np.full(n, intensity_base, dtype=np.float32) + rng.normal(0.0, int_jitter, size=n).astype(np.float32)
    chunks_int.append(np.clip(inten, 0.0, 1.0).astype(np.float32))
    chunks_lbl.append(np.full(n, class_id, dtype=np.uint8))


def generate_civil_corridor(
    num_points: int = 100_000,
    seed: int = 42,
    corridor_length: float = 84.0,
    corridor_width: float = 42.0,
) -> Dict[str, np.ndarray]:
    """Generate a synthetic urban roadway corridor point cloud (Z-up, meters)."""
    rng = np.random.default_rng(seed)

    # Allocate approximate budgets proportional to requested num_points
    scale = num_points / 100_000.0
    n_road = max(5000, int(28_000 * scale))
    n_curb = max(2000, int(7_500 * scale))
    n_sidewalk = max(3000, int(13_000 * scale))
    n_ground = max(4000, int(18_000 * scale))
    n_buildings = max(3000, int(16_000 * scale))
    n_poles = max(800, int(3_200 * scale))
    n_wires = max(800, int(3_000 * scale))
    n_signs = max(400, int(1_400 * scale))
    n_veg = max(2000, int(7_500 * scale))
    n_vehicles = max(600, int(2_400 * scale))

    half_l = corridor_length / 2.0
    half_w = corridor_width / 2.0
    road_half_w = 5.2

    chunks_xyz, chunks_rgb, chunks_int, chunks_lbl = [], [], [], []

    # 1. Crowned Asphalt Roadway (y in [-5.2, 5.2])
    rx = rng.uniform(-half_l, half_l, n_road)
    ry = rng.uniform(-road_half_w, road_half_w, n_road)
    crown = 0.12 * (1.0 - (ry / road_half_w) ** 2)
    rz = crown + rng.normal(0.0, 0.012, n_road)
    road_xyz = np.stack([rx, ry, rz], axis=1)

    # Retroreflective lane markings (center dashed yellow + solid white edge lines)
    center_mask = (np.abs(ry) < 0.14) & ((np.floor((rx + half_l) / 4.5) % 2) == 0)
    edge_mask = (np.abs(np.abs(ry) - 4.75) < 0.11)
    mark_mask = center_mask | edge_mask
    plain_mask = ~mark_mask

    _add_points(chunks_xyz, chunks_rgb, chunks_int, chunks_lbl, road_xyz[plain_mask], (58, 63, 72), 0.24, 2, rng, 10, 0.05)
    _add_points(chunks_xyz, chunks_rgb, chunks_int, chunks_lbl, road_xyz[center_mask], (235, 195, 50), 0.85, 2, rng, 12, 0.06)
    _add_points(chunks_xyz, chunks_rgb, chunks_int, chunks_lbl, road_xyz[edge_mask & ~center_mask], (235, 238, 242), 0.88, 2, rng, 10, 0.06)

    # 2. Raised Concrete Curbs (left y = +5.2..+5.45, right y = -5.45..-5.2)
    n_each_curb = n_curb // 2
    for side in (-1.0, 1.0):
        cx = rng.uniform(-half_l, half_l, n_each_curb)
        # Half points on vertical curb face, half on curb top
        face_n = n_each_curb // 2
        cy_face = side * (road_half_w + rng.normal(0.0, 0.015, face_n))
        cz_face = rng.uniform(0.0, 0.16, face_n)
        cy_top = side * rng.uniform(road_half_w, road_half_w + 0.24, n_each_curb - face_n)
        cz_top = 0.16 + rng.normal(0.0, 0.01, n_each_curb - face_n)
        cxyz = np.stack([cx, np.concatenate([cy_face, cy_top]), np.concatenate([cz_face, cz_top])], axis=1)
        _add_points(chunks_xyz, chunks_rgb, chunks_int, chunks_lbl, cxyz, (192, 188, 178), 0.56, 3, rng, 14, 0.07)

    # 3. Sidewalks (y in [5.45, 7.8] and [-7.8, -5.45])
    n_each_sw = n_sidewalk // 2
    for side in (-1.0, 1.0):
        sx = rng.uniform(-half_l, half_l, n_each_sw)
        sy = side * rng.uniform(5.45, 7.85, n_each_sw)
        sz = 0.16 + 0.02 * ((np.abs(sy) - 5.45) / 2.4) + rng.normal(0.0, 0.012, n_each_sw)
        _add_points(chunks_xyz, chunks_rgb, chunks_int, chunks_lbl, np.stack([sx, sy, sz], axis=1), (168, 172, 178), 0.50, 4, rng, 12, 0.06)

    # 4. Natural Ground Embankment (outside sidewalks)
    n_each_gnd = n_ground // 2
    for side in (-1.0, 1.0):
        gx = rng.uniform(-half_l, half_l, n_each_gnd)
        gy = side * rng.uniform(7.85, half_w, n_each_gnd)
        gz = 0.18 + 0.06 * np.sin(gx * 0.12) + 0.03 * (np.abs(gy) - 7.85) + rng.normal(0.0, 0.04, n_each_gnd)
        _add_points(chunks_xyz, chunks_rgb, chunks_int, chunks_lbl, np.stack([gx, gy, gz], axis=1), (112, 92, 62), 0.34, 1, rng, 18, 0.08)

    # 5. Buildings with Crisp 90-degree Corners (5 buildings)
    buildings = [
        (-28.0, 14.5, 16.0, 9.0, 7.5, (145, 165, 182)),
        (-4.0, 15.0, 18.0, 9.5, 9.2, (162, 150, 138)),
        (24.0, 14.8, 15.0, 8.8, 6.8, (132, 148, 168)),
        (-18.0, -14.8, 19.0, 9.2, 8.0, (156, 144, 132)),
        (16.0, -15.2, 17.5, 9.5, 10.4, (138, 158, 175)),
    ]
    per_bldg = n_buildings // len(buildings)
    for bx, by, bw, bd, bh, brgb in buildings:
        base_z = 0.25
        # Split across 4 walls + roof
        n_roof = int(per_bldg * 0.36)
        n_wall = (per_bldg - n_roof) // 4

        # Front/back walls (parallel to X)
        for wy in (by - bd / 2.0, by + bd / 2.0):
            wx = rng.uniform(bx - bw / 2.0, bx + bw / 2.0, n_wall)
            wyy = np.full(n_wall, wy) + rng.normal(0.0, 0.02, n_wall)
            wz = rng.uniform(base_z, base_z + bh, n_wall)
            _add_points(chunks_xyz, chunks_rgb, chunks_int, chunks_lbl, np.stack([wx, wyy, wz], axis=1), brgb, 0.62, 5, rng, 14, 0.08)
        # Side walls (parallel to Y)
        for wx_edge in (bx - bw / 2.0, bx + bw / 2.0):
            wxx = np.full(n_wall, wx_edge) + rng.normal(0.0, 0.02, n_wall)
            wyy = rng.uniform(by - bd / 2.0, by + bd / 2.0, n_wall)
            wz = rng.uniform(base_z, base_z + bh, n_wall)
            _add_points(chunks_xyz, chunks_rgb, chunks_int, chunks_lbl, np.stack([wxx, wyy, wz], axis=1), brgb, 0.60, 5, rng, 14, 0.08)
        # Flat roof + parapet edge
        rx_b = rng.uniform(bx - bw / 2.0, bx + bw / 2.0, n_roof)
        ry_b = rng.uniform(by - bd / 2.0, by + bd / 2.0, n_roof)
        rz_b = np.full(n_roof, base_z + bh) + rng.normal(0.0, 0.025, n_roof)
        _add_points(chunks_xyz, chunks_rgb, chunks_int, chunks_lbl, np.stack([rx_b, ry_b, rz_b], axis=1), (95, 102, 112), 0.45, 5, rng, 10, 0.06)

    # 6. Utility Poles along both curbs + Overhead Catenary Wires
    pole_xs = [-33.0, -11.0, 11.0, 33.0]
    pole_coords_pos = []
    pole_coords_neg = []
    pole_list = []
    for px in pole_xs:
        pole_list.append((px, 5.85, 0.16, 9.6, 0.17))
        pole_coords_pos.append((px, 5.85, 0.16 + 9.4))
    for px in [-24.0, 0.0, 24.0]:
        pole_list.append((px, -5.85, 0.16, 9.4, 0.16))
        pole_coords_neg.append((px, -5.85, 0.16 + 9.2))

    per_pole = n_poles // len(pole_list)
    for px, py, pz0, ph, pr in pole_list:
        theta = rng.uniform(0, 2 * np.pi, per_pole)
        pz = rng.uniform(pz0, pz0 + ph, per_pole)
        r_taper = pr * (1.0 - 0.22 * (pz - pz0) / ph)
        pxx = px + r_taper * np.cos(theta) + rng.normal(0.0, 0.01, per_pole)
        pyy = py + r_taper * np.sin(theta) + rng.normal(0.0, 0.01, per_pole)
        _add_points(chunks_xyz, chunks_rgb, chunks_int, chunks_lbl, np.stack([pxx, pyy, pz], axis=1), (140, 118, 96), 0.55, 7, rng, 15, 0.08)

        # Crossarm at top of pole
        n_arm = max(40, per_pole // 5)
        ax = np.full(n_arm, px) + rng.normal(0.0, 0.04, n_arm)
        ay = py + rng.uniform(-0.95, 0.95, n_arm)
        az = np.full(n_arm, pz0 + ph - 0.35) + rng.normal(0.0, 0.03, n_arm)
        _add_points(chunks_xyz, chunks_rgb, chunks_int, chunks_lbl, np.stack([ax, ay, az], axis=1), (150, 130, 108), 0.58, 7, rng, 12, 0.06)

    # Overhead Catenary Wires (2 parallel conductors per span)
    spans = []
    for i in range(len(pole_coords_pos) - 1):
        spans.append((pole_coords_pos[i], pole_coords_pos[i + 1]))
    for i in range(len(pole_coords_neg) - 1):
        spans.append((pole_coords_neg[i], pole_coords_neg[i + 1]))
    # Cross-street span
    spans.append((pole_coords_pos[1], pole_coords_neg[1]))

    per_span = n_wires // len(spans)
    for (x1, y1, z1), (x2, y2, z2) in spans:
        for lateral_offset in (-0.55, 0.55):
            n_c = per_span // 2
            t = rng.uniform(0.0, 1.0, n_c)
            # Catenary-like parabolic sag (~0.85m sag at midpoint)
            span_len = float(np.hypot(x2 - x1, y2 - y1))
            sag = 0.038 * span_len * (4.0 * t * (1.0 - t))
            wx = x1 + t * (x2 - x1) + rng.normal(0.0, 0.015, n_c)
            wy = y1 + t * (y2 - y1) + lateral_offset + rng.normal(0.0, 0.015, n_c)
            wz = z1 + t * (z2 - z1) - sag + rng.normal(0.0, 0.018, n_c)
            _add_points(chunks_xyz, chunks_rgb, chunks_int, chunks_lbl, np.stack([wx, wy, wz], axis=1), (42, 46, 52), 0.42, 8, rng, 10, 0.06)

    # 7. Traffic Signs (4 signs along sidewalks)
    signs = [(-20.0, 5.65, 2.8), (18.0, 5.65, 2.8), (-14.0, -5.65, 2.8), (28.0, -5.65, 2.8)]
    per_sign = n_signs // len(signs)
    for sx, sy, sh in signs:
        n_post = per_sign // 2
        n_plate = per_sign - n_post
        pz = rng.uniform(0.16, 0.16 + sh, n_post)
        px = sx + rng.normal(0.0, 0.03, n_post)
        py = sy + rng.normal(0.0, 0.03, n_post)
        _add_points(chunks_xyz, chunks_rgb, chunks_int, chunks_lbl, np.stack([px, py, pz], axis=1), (180, 185, 190), 0.65, 9, rng, 10, 0.06)

        # Sign plate facing X
        plx = np.full(n_plate, sx) + rng.normal(0.0, 0.015, n_plate)
        ply = sy + rng.uniform(-0.42, 0.42, n_plate)
        plz = 0.16 + sh - 0.35 + rng.uniform(-0.42, 0.42, n_plate)
        _add_points(chunks_xyz, chunks_rgb, chunks_int, chunks_lbl, np.stack([plx, ply, plz], axis=1), (235, 205, 45), 0.94, 9, rng, 10, 0.04)

    # 8. Trees / Vegetation Clusters
    trees = [
        (-36.0, 9.2, 2.6, 5.4), (-16.0, 9.4, 2.3, 4.8), (8.0, 9.1, 2.8, 5.8), (34.0, 9.3, 2.4, 5.0),
        (-30.0, -9.3, 2.5, 5.2), (-6.0, -9.2, 2.2, 4.6), (26.0, -9.4, 2.7, 5.6),
    ]
    per_tree = n_veg // len(trees)
    for tx, ty, tr, th in trees:
        n_trunk = per_tree // 5
        n_canopy = per_tree - n_trunk
        tz = rng.uniform(0.2, 0.2 + th * 0.45, n_trunk)
        ta = rng.uniform(0, 2 * np.pi, n_trunk)
        txx = tx + 0.18 * np.cos(ta) + rng.normal(0.0, 0.02, n_trunk)
        tyy = ty + 0.18 * np.sin(ta) + rng.normal(0.0, 0.02, n_trunk)
        _add_points(chunks_xyz, chunks_rgb, chunks_int, chunks_lbl, np.stack([txx, tyy, tz], axis=1), (95, 72, 48), 0.32, 6, rng, 12, 0.06)

        # Canopy sphere-ish point cloud
        phi = rng.uniform(0, 2 * np.pi, n_canopy)
        cos_u = rng.uniform(-1, 1, n_canopy)
        sin_u = np.sqrt(1 - cos_u ** 2)
        rad = tr * (rng.uniform(0.35, 1.0, n_canopy) ** 0.45)
        cx_t = tx + rad * sin_u * np.cos(phi)
        cy_t = ty + rad * sin_u * np.sin(phi)
        cz_t = 0.2 + th * 0.68 + rad * 0.72 * cos_u
        _add_points(chunks_xyz, chunks_rgb, chunks_int, chunks_lbl, np.stack([cx_t, cy_t, cz_t], axis=1), (46, 138, 62), 0.44, 6, rng, 26, 0.10)

    # 9. Parked / Moving Vehicles on Roadway (2 vehicles)
    vehicles = [(-12.0, -2.5, 4.5, 1.9, 1.55, (65, 105, 185)), (19.0, 2.4, 4.8, 2.0, 1.75, (185, 68, 72))]
    per_veh = n_vehicles // len(vehicles)
    for vx, vy, vl, vw, vh, vrgb in vehicles:
        # Box shell + cabin
        n_body = int(per_veh * 0.7)
        n_cab = per_veh - n_body
        bx_v = rng.uniform(vx - vl / 2.0, vx + vl / 2.0, n_body)
        by_v = rng.uniform(vy - vw / 2.0, vy + vw / 2.0, n_body)
        bz_v = rng.uniform(0.25, 0.25 + vh * 0.55, n_body)
        cx_v = rng.uniform(vx - vl * 0.28, vx + vl * 0.24, n_cab)
        cy_v = rng.uniform(vy - vw * 0.42, vy + vw * 0.42, n_cab)
        cz_v = rng.uniform(0.25 + vh * 0.55, 0.25 + vh, n_cab)
        vxyz = np.vstack([np.stack([bx_v, by_v, bz_v], axis=1), np.stack([cx_v, cy_v, cz_v], axis=1)])
        _add_points(chunks_xyz, chunks_rgb, chunks_int, chunks_lbl, vxyz, vrgb, 0.72, 10, rng, 15, 0.08)

    positions = np.vstack(chunks_xyz).astype(np.float32)
    rgb = np.vstack(chunks_rgb).astype(np.uint8)
    intensity = np.concatenate(chunks_int).astype(np.float32)
    labels = np.concatenate(chunks_lbl).astype(np.uint8)

    # Shuffle deterministically so streaming blocks aren't biased by class order
    perm = rng.permutation(positions.shape[0])
    positions = positions[perm]
    rgb = rgb[perm]
    intensity = intensity[perm]
    labels = labels[perm]

    return {
        "positions": positions,
        "rgb": rgb,
        "intensity": intensity,
        "labels": labels,
    }


def write_las_file(
    path: Path,
    positions: np.ndarray,
    rgb: np.ndarray,
    intensity: np.ndarray,
    labels: np.ndarray,
    offset: Tuple[float, float, float] = (624500.0, 4832100.0, 142.0),
) -> None:
    """Persist point cloud as a valid ASPRS LAS 1.4 file (Point Format 7: XYZ + RGB + Class)."""
    import laspy

    header = laspy.LasHeader(point_format=7, version="1.4")
    header.offsets = np.array(offset, dtype=np.float64)
    header.scales = np.array([0.001, 0.001, 0.001], dtype=np.float64)

    las = laspy.LasData(header)
    las.x = positions[:, 0].astype(np.float64) + offset[0]
    las.y = positions[:, 1].astype(np.float64) + offset[1]
    las.z = positions[:, 2].astype(np.float64) + offset[2]
    las.intensity = np.clip(intensity * 65535.0, 0, 65535).astype(np.uint16)

    # LAS RGB channels are 16-bit (0..65535)
    las.red = (rgb[:, 0].astype(np.uint16)) * 257
    las.green = (rgb[:, 1].astype(np.uint16)) * 257
    las.blue = (rgb[:, 2].astype(np.uint16)) * 257

    asprs_codes = np.zeros(labels.shape[0], dtype=np.uint8)
    for survai_id, asprs_id in SURVAI_TO_ASPRS.items():
        asprs_codes[labels == survai_id] = asprs_id
    las.classification = asprs_codes

    las.write(str(path))

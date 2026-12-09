"""Procedural civil-engineering LiDAR corridor generator (road, curbs, buildings, poles, wires, signs, trees, vehicles)."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import numpy as np

from app.core.classes import SURVAI_TO_ASPRS


def _emit(
    chunks: Tuple[list, list, list, list],
    xyz: np.ndarray,
    rgb_base: Tuple[int, int, int],
    int_base: float,
    cid: int,
    rng: np.random.Generator,
    rgb_jit: int = 12,
    int_jit: float = 0.08,
) -> None:
    n = xyz.shape[0]
    if n == 0:
        return
    chunks[0].append(xyz.astype(np.float32))
    rgb = np.array(rgb_base, dtype=np.int16)[None, :] + rng.integers(-rgb_jit, rgb_jit + 1, size=(n, 3), dtype=np.int16)
    chunks[1].append(np.clip(rgb, 0, 255).astype(np.uint8))
    chunks[2].append(np.clip(int_base + rng.normal(0.0, int_jit, size=n), 0.0, 1.0).astype(np.float32))
    chunks[3].append(np.full(n, cid, dtype=np.uint8))


def generate_civil_corridor(
    num_points: int = 100_000, seed: int = 42, corridor_length: float = 84.0, corridor_width: float = 42.0
) -> Dict[str, np.ndarray]:
    """Generate a synthetic urban roadway corridor point cloud (Z-up, meters)."""
    rng = np.random.default_rng(seed)
    sc = num_points / 100_000.0
    n_road, n_curb, n_sw, n_gnd = max(5000, int(28_000 * sc)), max(2000, int(7_500 * sc)), max(3000, int(13_000 * sc)), max(4000, int(18_000 * sc))
    n_bldg, n_pole, n_wire, n_sign = max(3000, int(16_000 * sc)), max(800, int(3_200 * sc)), max(800, int(3_000 * sc)), max(400, int(1_400 * sc))
    n_veg, n_veh = max(2000, int(7_500 * sc)), max(600, int(2_400 * sc))

    hl, hw, rw = corridor_length * 0.5, corridor_width * 0.5, 5.2
    chunks: Tuple[list, list, list, list] = ([], [], [], [])

    # 1. Crowned asphalt road + retroreflective yellow center & white edge markings
    rx, ry = rng.uniform(-hl, hl, n_road), rng.uniform(-rw, rw, n_road)
    road_xyz = np.column_stack([rx, ry, 0.12 * (1.0 - (ry / rw) ** 2) + rng.normal(0.0, 0.012, n_road)])
    c_mask = (np.abs(ry) < 0.14) & ((np.floor((rx + hl) / 4.5) % 2) == 0)
    e_mask = (np.abs(np.abs(ry) - 4.75) < 0.11) & ~c_mask
    _emit(chunks, road_xyz[~(c_mask | e_mask)], (58, 63, 72), 0.24, 2, rng, 10, 0.05)
    _emit(chunks, road_xyz[c_mask], (235, 195, 50), 0.85, 2, rng, 12, 0.06)
    _emit(chunks, road_xyz[e_mask], (235, 238, 242), 0.88, 2, rng, 10, 0.06)

    # 2-4. Raised curbs (face+top), sidewalks & outer ground embankment
    for side in (-1.0, 1.0):
        nf = n_curb // 4
        nt = n_curb // 2 - nf
        cy = np.concatenate([side * (rw + rng.normal(0.0, 0.015, nf)), side * rng.uniform(rw, rw + 0.24, nt)])
        cz = np.concatenate([rng.uniform(0.0, 0.16, nf), 0.16 + rng.normal(0.0, 0.01, nt)])
        _emit(chunks, np.column_stack([rng.uniform(-hl, hl, nf + nt), cy, cz]), (192, 188, 178), 0.56, 3, rng, 14, 0.07)

        sx, sy = rng.uniform(-hl, hl, n_sw // 2), side * rng.uniform(5.45, 7.85, n_sw // 2)
        _emit(chunks, np.column_stack([sx, sy, 0.16 + 0.02 * ((np.abs(sy) - 5.45) / 2.4) + rng.normal(0.0, 0.012, n_sw // 2)]), (168, 172, 178), 0.50, 4, rng, 12, 0.06)

        gx, gy = rng.uniform(-hl, hl, n_gnd // 2), side * rng.uniform(7.85, hw, n_gnd // 2)
        _emit(chunks, np.column_stack([gx, gy, 0.18 + 0.06 * np.sin(gx * 0.12) + 0.03 * (np.abs(gy) - 7.85) + rng.normal(0.0, 0.04, n_gnd // 2)]), (112, 92, 62), 0.34, 1, rng, 18, 0.08)

    # 5. Buildings with crisp 90° corners
    bldgs = [(-28.0, 14.5, 16.0, 9.0, 7.5, (145, 165, 182)), (-4.0, 15.0, 18.0, 9.5, 9.2, (162, 150, 138)),
             (24.0, 14.8, 15.0, 8.8, 6.8, (132, 148, 168)), (-18.0, -14.8, 19.0, 9.2, 8.0, (156, 144, 132)),
             (16.0, -15.2, 17.5, 9.5, 10.4, (138, 158, 175))]
    per_b = n_bldg // len(bldgs)
    for bx, by, bw, bd, bh, brgb in bldgs:
        nr, nw = int(per_b * 0.36), (per_b - int(per_b * 0.36)) // 4
        for wy in (by - bd * 0.5, by + bd * 0.5):
            _emit(chunks, np.column_stack([rng.uniform(bx - bw * 0.5, bx + bw * 0.5, nw), wy + rng.normal(0, 0.02, nw), rng.uniform(0.25, 0.25 + bh, nw)]), brgb, 0.62, 5, rng, 14, 0.08)
        for wx in (bx - bw * 0.5, bx + bw * 0.5):
            _emit(chunks, np.column_stack([wx + rng.normal(0, 0.02, nw), rng.uniform(by - bd * 0.5, by + bd * 0.5, nw), rng.uniform(0.25, 0.25 + bh, nw)]), brgb, 0.60, 5, rng, 14, 0.08)
        _emit(chunks, np.column_stack([rng.uniform(bx - bw * 0.5, bx + bw * 0.5, nr), rng.uniform(by - bd * 0.5, by + bd * 0.5, nr), 0.25 + bh + rng.normal(0, 0.025, nr)]), (95, 102, 112), 0.45, 5, rng, 10, 0.06)

    # 6. Utility poles + overhead catenary wires
    pos_tops = [(px, 5.85, 9.56) for px in (-33.0, -11.0, 11.0, 33.0)]
    neg_tops = [(px, -5.85, 9.36) for px in (-24.0, 0.0, 24.0)]
    poles = [(px, 5.85, 0.16, 9.6, 0.17) for px, _, _ in pos_tops] + [(px, -5.85, 0.16, 9.4, 0.16) for px, _, _ in neg_tops]
    pp = n_pole // len(poles)
    for px, py, pz0, ph, pr in poles:
        th, pz = rng.uniform(0, 2 * np.pi, pp), rng.uniform(pz0, pz0 + ph, pp)
        rt = pr * (1.0 - 0.22 * (pz - pz0) / ph)
        _emit(chunks, np.column_stack([px + rt * np.cos(th) + rng.normal(0, 0.01, pp), py + rt * np.sin(th) + rng.normal(0, 0.01, pp), pz]), (140, 118, 96), 0.55, 7, rng, 15, 0.08)
        na = max(40, pp // 5)
        _emit(chunks, np.column_stack([px + rng.normal(0, 0.04, na), py + rng.uniform(-0.95, 0.95, na), pz0 + ph - 0.35 + rng.normal(0, 0.03, na)]), (150, 130, 108), 0.58, 7, rng, 12, 0.06)

    spans = list(zip(pos_tops[:-1], pos_tops[1:])) + list(zip(neg_tops[:-1], neg_tops[1:])) + [(pos_tops[1], neg_tops[1])]
    ps = n_wire // len(spans)
    for (x1, y1, z1), (x2, y2, z2) in spans:
        slen = float(np.hypot(x2 - x1, y2 - y1))
        for lat in (-0.55, 0.55):
            nc = ps // 2
            t = rng.uniform(0.0, 1.0, nc)
            sag = 0.038 * slen * (4.0 * t * (1.0 - t))
            _emit(chunks, np.column_stack([x1 + t * (x2 - x1) + rng.normal(0, 0.015, nc), y1 + t * (y2 - y1) + lat + rng.normal(0, 0.015, nc), z1 + t * (z2 - z1) - sag + rng.normal(0, 0.018, nc)]), (42, 46, 52), 0.42, 8, rng, 10, 0.06)

    # 7-9. Traffic signs, trees, parked vehicles
    signs = [(-20.0, 5.65, 2.8), (18.0, 5.65, 2.8), (-14.0, -5.65, 2.8), (28.0, -5.65, 2.8)]
    per_s = n_sign // len(signs)
    for sx, sy, sh in signs:
        npst, npl = per_s // 2, per_s - per_s // 2
        _emit(chunks, np.column_stack([sx + rng.normal(0, 0.03, npst), sy + rng.normal(0, 0.03, npst), rng.uniform(0.16, 0.16 + sh, npst)]), (180, 185, 190), 0.65, 9, rng, 10, 0.06)
        _emit(chunks, np.column_stack([sx + rng.normal(0, 0.015, npl), sy + rng.uniform(-0.42, 0.42, npl), 0.16 + sh - 0.35 + rng.uniform(-0.42, 0.42, npl)]), (235, 205, 45), 0.94, 9, rng, 10, 0.04)

    trees = [(-36.0, 9.2, 2.6, 5.4), (-16.0, 9.4, 2.3, 4.8), (8.0, 9.1, 2.8, 5.8), (34.0, 9.3, 2.4, 5.0),
             (-30.0, -9.3, 2.5, 5.2), (-6.0, -9.2, 2.2, 4.6), (26.0, -9.4, 2.7, 5.6)]
    per_t = n_veg // len(trees)
    for tx, ty, tr, th in trees:
        ntk, ncn = per_t // 5, per_t - per_t // 5
        ta = rng.uniform(0, 2 * np.pi, ntk)
        _emit(chunks, np.column_stack([tx + 0.18 * np.cos(ta) + rng.normal(0, 0.02, ntk), ty + 0.18 * np.sin(ta) + rng.normal(0, 0.02, ntk), rng.uniform(0.2, 0.2 + th * 0.45, ntk)]), (95, 72, 48), 0.32, 6, rng, 12, 0.06)
        phi, cos_u = rng.uniform(0, 2 * np.pi, ncn), rng.uniform(-1, 1, ncn)
        sin_u, rad = np.sqrt(1 - cos_u ** 2), tr * (rng.uniform(0.35, 1.0, ncn) ** 0.45)
        _emit(chunks, np.column_stack([tx + rad * sin_u * np.cos(phi), ty + rad * sin_u * np.sin(phi), 0.2 + th * 0.68 + rad * 0.72 * cos_u]), (46, 138, 62), 0.44, 6, rng, 26, 0.10)

    vehs = [(-12.0, -2.5, 4.5, 1.9, 1.55, (65, 105, 185)), (19.0, 2.4, 4.8, 2.0, 1.75, (185, 68, 72))]
    per_v = n_veh // len(vehs)
    for vx, vy, vl, vw, vh, vrgb in vehs:
        nb, nc = int(per_v * 0.7), per_v - int(per_v * 0.7)
        body = np.column_stack([rng.uniform(vx - vl * 0.5, vx + vl * 0.5, nb), rng.uniform(vy - vw * 0.5, vy + vw * 0.5, nb), rng.uniform(0.25, 0.25 + vh * 0.55, nb)])
        cab = np.column_stack([rng.uniform(vx - vl * 0.28, vx + vl * 0.24, nc), rng.uniform(vy - vw * 0.42, vy + vw * 0.42, nc), rng.uniform(0.25 + vh * 0.55, 0.25 + vh, nc)])
        _emit(chunks, np.vstack([body, cab]), vrgb, 0.72, 10, rng, 15, 0.08)

    pos = np.vstack(chunks[0]).astype(np.float32)
    rgb = np.vstack(chunks[1]).astype(np.uint8)
    inten = np.concatenate(chunks[2]).astype(np.float32)
    lbl = np.concatenate(chunks[3]).astype(np.uint8)
    perm = rng.permutation(pos.shape[0])
    return {"positions": pos[perm], "rgb": rgb[perm], "intensity": inten[perm], "labels": lbl[perm]}


def write_las_file(
    path: Path, positions: np.ndarray, rgb: np.ndarray, intensity: np.ndarray, labels: np.ndarray,
    offset: Tuple[float, float, float] = (624500.0, 4832100.0, 142.0),
) -> None:
    """Persist point cloud as a valid ASPRS LAS 1.4 file (Point Format 7: XYZ + RGB + Class)."""
    import laspy

    header = laspy.LasHeader(point_format=7, version="1.4")
    header.offsets = np.array(offset, dtype=np.float64)
    header.scales = np.array([0.001, 0.001, 0.001], dtype=np.float64)
    las = laspy.LasData(header)
    las.x, las.y, las.z = positions[:, 0].astype(np.float64) + offset[0], positions[:, 1].astype(np.float64) + offset[1], positions[:, 2].astype(np.float64) + offset[2]
    las.intensity = np.clip(intensity * 65535.0, 0, 65535).astype(np.uint16)
    las.red, las.green, las.blue = rgb[:, 0].astype(np.uint16) * 257, rgb[:, 1].astype(np.uint16) * 257, rgb[:, 2].astype(np.uint16) * 257
    asprs = np.zeros(labels.shape[0], dtype=np.uint8)
    for sid, aid in SURVAI_TO_ASPRS.items():
        asprs[labels == sid] = aid
    las.classification = asprs
    las.write(str(path))

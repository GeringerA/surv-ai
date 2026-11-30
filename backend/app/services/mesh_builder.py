"""Hybrid point-cloud meshing service: fast 2.5D Survey TIN + high-res Open3D Screened Poisson 3D mesh."""

from __future__ import annotations

import struct
import threading
import time
from collections import OrderedDict
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree

MESH_MAGIC = 0x534D4553  # 'SMES'
_MESH_CACHE_MAX = 12
_MESH_CACHE: "OrderedDict[Tuple[Any, ...], Tuple[bytes, Dict[str, Any]]]" = OrderedDict()
_MESH_CACHE_LOCK = threading.Lock()


def get_cached_mesh(cache_key: Tuple[Any, ...]) -> Optional[Tuple[bytes, Dict[str, Any]]]:
    """Fetch cached SMES mesh payload and metadata if present."""
    with _MESH_CACHE_LOCK:
        hit = _MESH_CACHE.get(cache_key)
        if hit is not None:
            _MESH_CACHE.move_to_end(cache_key)
            return hit
    return None


def put_cached_mesh(cache_key: Tuple[Any, ...], blob: bytes, meta: Dict[str, Any]) -> None:
    """Store encoded SMES mesh payload and metadata in bounded LRU cache."""
    with _MESH_CACHE_LOCK:
        _MESH_CACHE[cache_key] = (blob, meta)
        _MESH_CACHE.move_to_end(cache_key)
        while len(_MESH_CACHE) > _MESH_CACHE_MAX:
            _MESH_CACHE.popitem(last=False)


def pack_binary_mesh(
    positions: np.ndarray,
    normals: np.ndarray,
    colors: np.ndarray,
    indices: np.ndarray,
    mode_flag: int = 0,
) -> bytes:
    """Pack triangle mesh buffers into binary SMES stream for zero-copy WebGL upload."""
    pos_f32 = np.ascontiguousarray(positions, dtype="<f4")
    nrm_f32 = np.ascontiguousarray(normals, dtype="<f4")
    col_u8 = np.ascontiguousarray(colors, dtype=np.uint8)
    idx_u32 = np.ascontiguousarray(indices, dtype="<u4")

    v_cnt = int(pos_f32.shape[0])
    i_cnt = int(idx_u32.size)
    flags = 0x01 | 0x02 | ((1 if mode_flag else 0) << 2)
    header = struct.pack("<6I", MESH_MAGIC, 1, v_cnt, i_cnt, flags, 0)
    return header + pos_f32.tobytes() + nrm_f32.tobytes() + col_u8.tobytes() + idx_u32.tobytes()


def _crop_bounds(
    positions: np.ndarray,
    rgb: np.ndarray,
    labels: Optional[np.ndarray],
    bounds_min: Optional[Sequence[float]],
    bounds_max: Optional[Sequence[float]],
) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
    if bounds_min is None or bounds_max is None or len(bounds_min) < 3 or len(bounds_max) < 3:
        return positions, rgb, labels
    mask = (
        (positions[:, 0] >= float(bounds_min[0]))
        & (positions[:, 0] <= float(bounds_max[0]))
        & (positions[:, 1] >= float(bounds_min[1]))
        & (positions[:, 1] <= float(bounds_max[1]))
        & (positions[:, 2] >= float(bounds_min[2]))
        & (positions[:, 2] <= float(bounds_max[2]))
    )
    return positions[mask], rgb[mask], (labels[mask] if labels is not None else None)


def _compute_vertex_normals(verts: np.ndarray, tris: np.ndarray) -> np.ndarray:
    """Compute area-weighted smooth per-vertex normals vectorized in NumPy."""
    normals = np.zeros_like(verts, dtype=np.float32)
    if tris.shape[0] == 0:
        normals[:, 2] = 1.0
        return normals

    v0 = verts[tris[:, 0]]
    v1 = verts[tris[:, 1]]
    v2 = verts[tris[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0).astype(np.float32)
    # Orient predominantly upward (+Z) for consistent 2.5D terrain shading
    flip = fn[:, 2] < 0
    fn[flip] = -fn[flip]

    np.add.at(normals, tris[:, 0], fn)
    np.add.at(normals, tris[:, 1], fn)
    np.add.at(normals, tris[:, 2], fn)

    lengths = np.linalg.norm(normals, axis=1, keepdims=True)
    zero = lengths[:, 0] < 1e-8
    normals[zero, 2] = 1.0
    lengths[zero, 0] = 1.0
    return (normals / lengths).astype(np.float32)


def build_survey_tin_mesh(
    positions: np.ndarray,
    rgb: np.ndarray,
    labels: Optional[np.ndarray] = None,
    cell_size: float = 0.25,
    surface_only: bool = True,
    bounds_min: Optional[Sequence[float]] = None,
    bounds_max: Optional[Sequence[float]] = None,
) -> Tuple[bytes, Dict[str, Any]]:
    """Build a crisp 2.5D vertex-colored Survey TIN surface mesh from LiDAR points."""
    t0 = time.perf_counter()
    pts, cols, lbl = _crop_bounds(positions, rgb, labels, bounds_min, bounds_max)
    if pts.shape[0] < 25:
        raise ValueError("Selected region has too few points (< 25) to build a surface mesh.")

    if surface_only and lbl is not None:
        surf_mask = np.isin(lbl, [1, 2, 3, 4])
        if int(np.sum(surf_mask)) >= 300:
            pts = pts[surf_mask]
            cols = cols[surf_mask]
    elif surface_only:
        # Unclassified fallback: drop points > 0.65m above local 0.5m cell minimum so trees don't spike terrain
        c_tmp = 0.50
        tx0, ty0 = float(pts[:, 0].min()), float(pts[:, 1].min())
        gx_t = np.floor((pts[:, 0] - tx0) / c_tmp).astype(np.int32)
        gy_t = np.floor((pts[:, 1] - ty0) / c_tmp).astype(np.int32)
        tnx, tny = int(gx_t.max()) + 1, int(gy_t.max()) + 1
        if tnx * tny <= 2_500_000:
            z_min_g = np.full((tnx, tny), np.inf, dtype=np.float32)
            np.minimum.at(z_min_g, (gx_t, gy_t), pts[:, 2])
            low_m = (pts[:, 2] - z_min_g[gx_t, gy_t]) <= 0.65
            if int(np.sum(low_m)) >= 150:
                pts = pts[low_m]
                cols = cols[low_m]

    x0, y0 = float(pts[:, 0].min()), float(pts[:, 1].min())
    x1, y1 = float(pts[:, 0].max()), float(pts[:, 1].max())
    span_x = max(0.5, x1 - x0)
    span_y = max(0.5, y1 - y0)

    eff_cell = float(cell_size)
    nx = max(2, int(np.floor(span_x / eff_cell)) + 1)
    ny = max(2, int(np.floor(span_y / eff_cell)) + 1)
    if nx * ny > 280_000:
        eff_cell = max(eff_cell, float(np.sqrt((span_x * span_y) / 260_000.0)))
        nx = max(2, int(np.floor(span_x / eff_cell)) + 1)
        ny = max(2, int(np.floor(span_y / eff_cell)) + 1)

    ix = np.clip(np.floor((pts[:, 0] - x0) / eff_cell).astype(np.int64), 0, nx - 1)
    iy = np.clip(np.floor((pts[:, 1] - y0) / eff_cell).astype(np.int64), 0, ny - 1)
    flat_idx = ix * ny + iy

    order = np.lexsort((pts[:, 2], flat_idx))
    sk = flat_idx[order]
    sz = pts[order, 2]

    uniq = np.flatnonzero(np.concatenate([[True], sk[1:] != sk[:-1]]))
    ends = np.concatenate([uniq[1:], [len(sk)]])
    cell_counts = ends - uniq

    n_cells = nx * ny
    gx_arr = np.zeros(n_cells, dtype=np.float32)
    gy_arr = np.zeros(n_cells, dtype=np.float32)
    gz_arr = np.full(n_cells, np.nan, dtype=np.float32)
    gc_arr = np.zeros((n_cells, 3), dtype=np.uint8)

    # Aggregate mean XY/RGB and vectorized p35 Z per occupied cell via zero-loop bincount + lexsort
    counts_all = np.bincount(flat_idx, minlength=n_cells).astype(np.float32)
    occ_mask_1d = counts_all > 0
    gx_arr[occ_mask_1d] = np.bincount(flat_idx, weights=pts[:, 0], minlength=n_cells)[occ_mask_1d] / counts_all[occ_mask_1d]
    gy_arr[occ_mask_1d] = np.bincount(flat_idx, weights=pts[:, 1], minlength=n_cells)[occ_mask_1d] / counts_all[occ_mask_1d]
    for ch in range(3):
        c_sum = np.bincount(flat_idx, weights=cols[:, ch].astype(np.float32), minlength=n_cells)
        gc_arr[occ_mask_1d, ch] = np.clip(c_sum[occ_mask_1d] / counts_all[occ_mask_1d], 0, 255).astype(np.uint8)

    pos_f = 0.35 * (cell_counts - 1)
    lo_off = np.floor(pos_f).astype(np.int64)
    lo_idx = uniq + lo_off
    hi_idx = np.minimum(lo_idx + 1, ends - 1)
    frac = (pos_f - lo_off).astype(np.float32)
    cell_z = sz[lo_idx] * (1.0 - frac) + sz[hi_idx] * frac
    is_pair = cell_counts == 2
    if np.any(is_pair):
        u2 = uniq[is_pair]
        cell_z[is_pair] = 0.5 * (sz[u2] + sz[u2 + 1])
    gz_arr[sk[uniq]] = cell_z

    valid = np.isfinite(gz_arr).reshape(nx, ny)
    gx_2d = gx_arr.reshape(nx, ny)
    gy_2d = gy_arr.reshape(nx, ny)
    gz_2d = gz_arr.reshape(nx, ny)
    gc_2d = gc_arr.reshape(nx, ny, 3)

    # Fill 1-cell scanline gaps cleanly without bridging wide empty regions
    if not np.all(valid):
        edt_dist, nearest = distance_transform_edt(~valid, return_distances=True, return_indices=True)
        gap_fill = (~valid) & (edt_dist <= 1.55)
        gi, gj = np.nonzero(gap_fill)
        gx_2d[gi, gj] = x0 + (gi.astype(np.float32) + 0.5) * eff_cell
        gy_2d[gi, gj] = y0 + (gj.astype(np.float32) + 0.5) * eff_cell
        ni, nj = nearest[0, gi, gj], nearest[1, gi, gj]
        gz_2d[gi, gj] = gz_2d[ni, nj]
        gc_2d[gi, gj] = gc_2d[ni, nj]
        valid = valid | gap_fill

    # Map valid grid cells to compact vertex indices
    v_map = np.full((nx, ny), -1, dtype=np.int32)
    vi, vj = np.nonzero(valid)
    v_count = int(vi.size)
    if v_count < 3:
        raise ValueError("Surface mesh produced fewer than 3 valid vertices.")
    v_map[vi, vj] = np.arange(v_count, dtype=np.int32)

    verts = np.column_stack([gx_2d[vi, vj], gy_2d[vi, vj], gz_2d[vi, vj]]).astype(np.float32)
    v_cols = gc_2d[vi, vj].astype(np.uint8)

    # Quad triangulation across (i, j) -> (i+1, j+1)
    q00 = v_map[:-1, :-1]
    q10 = v_map[1:, :-1]
    q01 = v_map[:-1, 1:]
    q11 = v_map[1:, 1:]

    z00 = gz_2d[:-1, :-1]
    z10 = gz_2d[1:, :-1]
    z01 = gz_2d[:-1, 1:]
    z11 = gz_2d[1:, 1:]

    tri_chunks = []
    max_dz = 0.85

    def _add_tris(a, b, c, za, zb, zc):
        ok = (a >= 0) & (b >= 0) & (c >= 0)
        if not np.any(ok):
            return
        ia, ib, ic = a[ok], b[ok], c[ok]
        z_hi = np.maximum(np.maximum(za[ok], zb[ok]), zc[ok])
        z_lo = np.minimum(np.minimum(za[ok], zb[ok]), zc[ok])
        keep = (z_hi - z_lo) <= max_dz
        if np.any(keep):
            tri_chunks.append(np.column_stack([ia[keep], ib[keep], ic[keep]]))

    full_q = (q00 >= 0) & (q10 >= 0) & (q01 >= 0) & (q11 >= 0)
    # Two triangles per full quad + fallback triangles for 3-corner boundary quads
    _add_tris(q00, q10, q11, z00, z10, z11)
    _add_tris(q00, q11, q01, z00, z11, z01)

    q_three_1 = (~full_q) & (q00 >= 0) & (q10 >= 0) & (q01 >= 0) & (q11 < 0)
    _add_tris(np.where(q_three_1, q00, -1), q10, q01, z00, z10, z01)
    q_three_2 = (~full_q) & (q10 >= 0) & (q11 >= 0) & (q01 >= 0) & (q00 < 0)
    _add_tris(np.where(q_three_2, q10, -1), q11, q01, z10, z11, z01)

    if not tri_chunks:
        raise ValueError("No valid surface triangles could be formed in this region.")

    tris = np.vstack(tri_chunks).astype(np.uint32)
    normals = _compute_vertex_normals(verts, tris)
    blob = pack_binary_mesh(verts, normals, v_cols, tris, mode_flag=0)
    duration = round(time.perf_counter() - t0, 3)

    meta = {
        "mode": "tin_25d",
        "vertex_count": int(verts.shape[0]),
        "triangle_count": int(tris.shape[0]),
        "cell_size_m": round(eff_cell, 3),
        "duration_sec": duration,
    }
    return blob, meta


def build_open3d_3d_mesh(
    positions: np.ndarray,
    rgb: np.ndarray,
    labels: Optional[np.ndarray] = None,
    exclude_vegetation: bool = True,
    poisson_depth: int = 9,
    max_triangles: int = 250_000,
    bounds_min: Optional[Sequence[float]] = None,
    bounds_max: Optional[Sequence[float]] = None,
) -> Tuple[bytes, Dict[str, Any]]:
    """Build a solid 3D Open3D Screened Poisson mesh (ideal for Limit Box structures + terrain)."""
    import open3d as o3d

    t0 = time.perf_counter()
    pts, cols, lbl = _crop_bounds(positions, rgb, labels, bounds_min, bounds_max)
    if exclude_vegetation and lbl is not None:
        non_veg = lbl != 6
        if int(np.sum(non_veg)) >= 200:
            pts = pts[non_veg]
            cols = cols[non_veg]

    if pts.shape[0] < 40:
        raise ValueError("Selected region has too few non-vegetation points (< 40) for 3D Poisson meshing.")

    # Locally center coordinates in float64 for maximum Poisson numerical precision
    origin = pts.mean(axis=0).astype(np.float64)
    pts_local = (pts.astype(np.float64) - origin)
    cols_f64 = np.clip(cols.astype(np.float64) / 255.0, 0.0, 1.0)

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pts_local)
    pcd.colors = o3d.utility.Vector3dVector(cols_f64)

    is_cropped = bounds_min is not None and bounds_max is not None
    base_voxel = 0.04 if is_cropped else 0.12
    if pts.shape[0] > 180_000:
        pcd = pcd.voxel_down_sample(voxel_size=base_voxel)
        if len(pcd.points) > 220_000:
            pcd = pcd.voxel_down_sample(voxel_size=base_voxel * 1.6)

    if len(pcd.points) < 30:
        raise ValueError("Too few points after downsampling for 3D reconstruction.")

    diag = float(np.linalg.norm(np.asarray(pcd.get_max_bound()) - np.asarray(pcd.get_min_bound())))
    normal_radius = max(0.25, min(1.5, base_voxel * 4.5, diag * 0.08))
    pcd.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=normal_radius, max_nn=30))
    pcd.orient_normals_to_align_with_direction(np.array([0.0, 0.0, 1.0], dtype=np.float64))

    eff_depth = int(poisson_depth if is_cropped else min(poisson_depth, 8))
    mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(pcd, depth=eff_depth)

    # Remove low-support Poisson boundary extrapolation bubbles
    dens_arr = np.asarray(densities)
    if dens_arr.size > 0:
        thresh = float(np.quantile(dens_arr, 0.06))
        mesh.remove_vertices_by_mask(dens_arr < thresh)

    # Crop strictly to input point cloud bounds (+0.25m) so no inflated envelope remains
    bb_min = pts_local.min(axis=0) - 0.25
    bb_max = pts_local.max(axis=0) + 0.25
    aabb = o3d.geometry.AxisAlignedBoundingBox(min_bound=bb_min, max_bound=bb_max)
    mesh = mesh.crop(aabb)

    if len(mesh.triangles) == 0 or len(mesh.vertices) < 3:
        raise ValueError("Open3D Poisson reconstruction produced an empty mesh for this region.")

    if len(mesh.triangles) > max_triangles:
        mesh = mesh.simplify_quadric_decimation(target_number_of_triangles=int(max_triangles))

    mesh.compute_vertex_normals()

    verts_local = np.asarray(mesh.vertices, dtype=np.float64)
    tris = np.asarray(mesh.triangles, dtype=np.uint32)
    norms = np.asarray(mesh.vertex_normals, dtype=np.float32)

    # Transfer sharp RGB colors directly from the un-downsampled input points
    tree = cKDTree(pts_local)
    _, nn_idx = tree.query(verts_local, k=1, workers=-1)
    v_cols = cols[nn_idx].astype(np.uint8)

    verts_world = (verts_local + origin).astype(np.float32)
    blob = pack_binary_mesh(verts_world, norms, v_cols, tris, mode_flag=1)
    duration = round(time.perf_counter() - t0, 3)

    meta = {
        "mode": "open3d_3d",
        "vertex_count": int(verts_world.shape[0]),
        "triangle_count": int(tris.shape[0]),
        "poisson_depth": eff_depth,
        "duration_sec": duration,
    }
    return blob, meta

"""Hybrid point-cloud meshing service: fast 2.5D Survey TIN + high-res Open3D Screened Poisson 3D mesh."""

from collections import OrderedDict
import struct
import threading
import time
from typing import Any, Dict, Optional, Sequence, Tuple
import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree

MESH_MAGIC = 0x534D4553  # 'SMES'
_MESH_CACHE: "OrderedDict[Tuple[Any, ...], Tuple[bytes, Dict[str, Any]]]" = OrderedDict()
_MESH_LOCK = threading.Lock()


def get_cached_mesh(cache_key: Tuple[Any, ...]) -> Optional[Tuple[bytes, Dict[str, Any]]]:
    with _MESH_LOCK:
        if (hit := _MESH_CACHE.get(cache_key)) is not None:
            _MESH_CACHE.move_to_end(cache_key)
        return hit


def put_cached_mesh(cache_key: Tuple[Any, ...], blob: bytes, meta: Dict[str, Any]) -> None:
    with _MESH_LOCK:
        _MESH_CACHE[cache_key] = (blob, meta)
        _MESH_CACHE.move_to_end(cache_key)
        while len(_MESH_CACHE) > 12:
            _MESH_CACHE.popitem(last=False)


def pack_binary_mesh(positions: np.ndarray, normals: np.ndarray, colors: np.ndarray, indices: np.ndarray, mode_flag: int = 0) -> bytes:
    """Pack triangle mesh buffers into binary SMES stream for zero-copy WebGL upload."""
    p, n, c, i = np.ascontiguousarray(positions, "<f4"), np.ascontiguousarray(normals, "<f4"), np.ascontiguousarray(colors, np.uint8), np.ascontiguousarray(indices, "<u4")
    return struct.pack("<6I", MESH_MAGIC, 1, int(p.shape[0]), int(i.size), 0x03 | ((1 if mode_flag else 0) << 2), 0) + p.tobytes() + n.tobytes() + c.tobytes() + i.tobytes()


def _crop_bounds(pos: np.ndarray, rgb: np.ndarray, lbl: Optional[np.ndarray], bmin: Optional[Sequence[float]], bmax: Optional[Sequence[float]]):
    if bmin is None or bmax is None or len(bmin) < 3 or len(bmax) < 3:
        return pos, rgb, lbl
    mask = np.all((pos >= np.asarray(bmin, np.float32)) & (pos <= np.asarray(bmax, np.float32)), axis=1)
    return pos[mask], rgb[mask], (lbl[mask] if lbl is not None else None)


def _compute_vertex_normals(verts: np.ndarray, tris: np.ndarray) -> np.ndarray:
    normals = np.zeros_like(verts, dtype=np.float32)
    if tris.shape[0] == 0:
        normals[:, 2] = 1.0
        return normals
    fn = np.cross(verts[tris[:, 1]] - verts[tris[:, 0]], verts[tris[:, 2]] - verts[tris[:, 0]]).astype(np.float32)
    fn[fn[:, 2] < 0] *= -1.0
    for k in range(3):
        np.add.at(normals, tris[:, k], fn)
    lengths = np.linalg.norm(normals, axis=1, keepdims=True)
    zero = lengths[:, 0] < 1e-8
    normals[zero, 2], lengths[zero, 0] = 1.0, 1.0
    return (normals / lengths).astype(np.float32)


def build_survey_tin_mesh(positions: np.ndarray, rgb: np.ndarray, labels: Optional[np.ndarray] = None, cell_size: float = 0.25, surface_only: bool = True, bounds_min: Optional[Sequence[float]] = None, bounds_max: Optional[Sequence[float]] = None) -> Tuple[bytes, Dict[str, Any]]:
    """Build a crisp 2.5D vertex-colored Survey TIN surface mesh from LiDAR points."""
    t0 = time.perf_counter()
    pts, cols, lbl = _crop_bounds(positions, rgb, labels, bounds_min, bounds_max)
    if pts.shape[0] < 25:
        raise ValueError("Selected region has too few points (< 25) to build a surface mesh.")

    if surface_only and lbl is not None and int(np.sum(m := np.isin(lbl, [1, 2, 3, 4]))) >= 300:
        pts, cols = pts[m], cols[m]
    elif surface_only:
        gx_t, gy_t = np.floor((pts[:, 0] - float(pts[:, 0].min())) / 0.5).astype(np.int32), np.floor((pts[:, 1] - float(pts[:, 1].min())) / 0.5).astype(np.int32)
        tnx, tny = int(gx_t.max()) + 1, int(gy_t.max()) + 1
        if tnx * tny <= 2_500_000:
            zmin_g = np.full((tnx, tny), np.inf, dtype=np.float32)
            np.minimum.at(zmin_g, (gx_t, gy_t), pts[:, 2])
            if int(np.sum(low_m := (pts[:, 2] - zmin_g[gx_t, gy_t]) <= 0.65)) >= 150:
                pts, cols = pts[low_m], cols[low_m]

    x0, y0 = float(pts[:, 0].min()), float(pts[:, 1].min())
    sx, sy, eff_cell = max(0.5, float(pts[:, 0].max()) - x0), max(0.5, float(pts[:, 1].max()) - y0), float(cell_size)
    nx, ny = max(2, int(np.floor(sx / eff_cell)) + 1), max(2, int(np.floor(sy / eff_cell)) + 1)
    if nx * ny > 280_000:
        eff_cell = max(eff_cell, float(np.sqrt((sx * sy) / 260_000.0)))
        nx, ny = max(2, int(np.floor(sx / eff_cell)) + 1), max(2, int(np.floor(sy / eff_cell)) + 1)

    flat_idx = np.clip(np.floor((pts[:, 0] - x0) / eff_cell).astype(np.int64), 0, nx - 1) * ny + np.clip(np.floor((pts[:, 1] - y0) / eff_cell).astype(np.int64), 0, ny - 1)
    order = np.lexsort((pts[:, 2], flat_idx))
    sk, sz = flat_idx[order], pts[order, 2]
    uniq = np.flatnonzero(np.concatenate([[True], sk[1:] != sk[:-1]]))
    ends = np.concatenate([uniq[1:], [len(sk)]])
    cnts, n_cells = ends - uniq, nx * ny
    cnts_all = np.bincount(flat_idx, minlength=n_cells).astype(np.float32)
    occ = cnts_all > 0

    gx_arr, gy_arr = np.zeros(n_cells, np.float32), np.zeros(n_cells, np.float32)
    gz_arr, gc_arr = np.full(n_cells, np.nan, np.float32), np.zeros((n_cells, 3), np.uint8)
    gx_arr[occ] = np.bincount(flat_idx, weights=pts[:, 0], minlength=n_cells)[occ] / cnts_all[occ]
    gy_arr[occ] = np.bincount(flat_idx, weights=pts[:, 1], minlength=n_cells)[occ] / cnts_all[occ]
    for ch in range(3):
        gc_arr[occ, ch] = np.clip(np.bincount(flat_idx, weights=cols[:, ch].astype(np.float32), minlength=n_cells)[occ] / cnts_all[occ], 0, 255).astype(np.uint8)

    pos_f = 0.35 * (cnts - 1)
    lo_off = np.floor(pos_f).astype(np.int64)
    cell_z = sz[uniq + lo_off] * (1.0 - (pos_f - lo_off).astype(np.float32)) + sz[np.minimum(uniq + lo_off + 1, ends - 1)] * (pos_f - lo_off).astype(np.float32)
    if np.any(pair := cnts == 2):
        cell_z[pair] = 0.5 * (sz[uniq[pair]] + sz[uniq[pair] + 1])
    gz_arr[sk[uniq]] = cell_z

    valid, gx_2d, gy_2d, gz_2d, gc_2d = np.isfinite(gz_arr).reshape(nx, ny), gx_arr.reshape(nx, ny), gy_arr.reshape(nx, ny), gz_arr.reshape(nx, ny), gc_arr.reshape(nx, ny, 3)
    if not np.all(valid):
        edt_dist, nearest = distance_transform_edt(~valid, return_distances=True, return_indices=True)
        gi, gj = np.nonzero((~valid) & (edt_dist <= 1.55))
        gx_2d[gi, gj], gy_2d[gi, gj] = x0 + (gi.astype(np.float32) + 0.5) * eff_cell, y0 + (gj.astype(np.float32) + 0.5) * eff_cell
        ni, nj = nearest[0, gi, gj], nearest[1, gi, gj]
        gz_2d[gi, gj], gc_2d[gi, gj] = gz_2d[ni, nj], gc_2d[ni, nj]
        valid = valid | ((~valid) & (edt_dist <= 1.55))

    vi, vj = np.nonzero(valid)
    if vi.size < 3:
        raise ValueError("Surface mesh produced fewer than 3 valid vertices.")
    v_map = np.full((nx, ny), -1, dtype=np.int32)
    v_map[vi, vj] = np.arange(vi.size, dtype=np.int32)
    verts, v_cols = np.column_stack([gx_2d[vi, vj], gy_2d[vi, vj], gz_2d[vi, vj]]).astype(np.float32), gc_2d[vi, vj].astype(np.uint8)

    q00, q10, q01, q11 = v_map[:-1, :-1], v_map[1:, :-1], v_map[:-1, 1:], v_map[1:, 1:]
    z00, z10, z01, z11 = gz_2d[:-1, :-1], gz_2d[1:, :-1], gz_2d[:-1, 1:], gz_2d[1:, 1:]
    tri_chunks = []

    def _add_tris(a, b, c, za, zb, zc):
        if np.any(ok := (a >= 0) & (b >= 0) & (c >= 0)):
            if np.any(keep := (np.maximum(np.maximum(za[ok], zb[ok]), zc[ok]) - np.minimum(np.minimum(za[ok], zb[ok]), zc[ok])) <= 0.85):
                tri_chunks.append(np.column_stack([a[ok][keep], b[ok][keep], c[ok][keep]]))

    full_q = (q00 >= 0) & (q10 >= 0) & (q01 >= 0) & (q11 >= 0)
    _add_tris(q00, q10, q11, z00, z10, z11); _add_tris(q00, q11, q01, z00, z11, z01)
    _add_tris(np.where((~full_q) & (q00 >= 0) & (q10 >= 0) & (q01 >= 0) & (q11 < 0), q00, -1), q10, q01, z00, z10, z01)
    _add_tris(np.where((~full_q) & (q10 >= 0) & (q11 >= 0) & (q01 >= 0) & (q00 < 0), q10, -1), q11, q01, z10, z11, z01)
    if not tri_chunks:
        raise ValueError("No valid surface triangles could be formed in this region.")

    tris = np.vstack(tri_chunks).astype(np.uint32)
    return pack_binary_mesh(verts, _compute_vertex_normals(verts, tris), v_cols, tris, mode_flag=0), {"mode": "tin_25d", "vertex_count": int(verts.shape[0]), "triangle_count": int(tris.shape[0]), "cell_size_m": round(eff_cell, 3), "duration_sec": round(time.perf_counter() - t0, 3)}


def build_open3d_3d_mesh(positions: np.ndarray, rgb: np.ndarray, labels: Optional[np.ndarray] = None, exclude_vegetation: bool = True, poisson_depth: int = 9, max_triangles: int = 250_000, bounds_min: Optional[Sequence[float]] = None, bounds_max: Optional[Sequence[float]] = None) -> Tuple[bytes, Dict[str, Any]]:
    """Build a solid 3D Open3D Screened Poisson mesh."""
    import open3d as o3d

    t0 = time.perf_counter()
    pts, cols, lbl = _crop_bounds(positions, rgb, labels, bounds_min, bounds_max)
    if exclude_vegetation and lbl is not None and int(np.sum(lbl != 6)) >= 200:
        pts, cols = pts[lbl != 6], cols[lbl != 6]
    if pts.shape[0] < 40:
        raise ValueError("Selected region has too few non-vegetation points (< 40) for 3D Poisson meshing.")

    origin = pts.mean(axis=0).astype(np.float64)
    pts_local = pts.astype(np.float64) - origin
    pcd = o3d.geometry.PointCloud()
    pcd.points, pcd.colors = o3d.utility.Vector3dVector(pts_local), o3d.utility.Vector3dVector(np.clip(cols.astype(np.float64) / 255.0, 0.0, 1.0))

    is_cropped = bounds_min is not None and bounds_max is not None
    base_vox = 0.04 if is_cropped else 0.12
    if pts.shape[0] > 180_000:
        pcd = pcd.voxel_down_sample(voxel_size=base_vox)
        if len(pcd.points) > 220_000:
            pcd = pcd.voxel_down_sample(voxel_size=base_vox * 1.6)
    if len(pcd.points) < 30:
        raise ValueError("Too few points after downsampling for 3D reconstruction.")

    diag = float(np.linalg.norm(np.asarray(pcd.get_max_bound()) - np.asarray(pcd.get_min_bound())))
    pcd.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=max(0.25, min(1.5, base_vox * 4.5, diag * 0.08)), max_nn=30))
    pcd.orient_normals_to_align_with_direction(np.array([0.0, 0.0, 1.0], dtype=np.float64))

    eff_depth = int(poisson_depth if is_cropped else min(poisson_depth, 8))
    mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(pcd, depth=eff_depth)
    if (dens := np.asarray(densities)).size > 0:
        mesh.remove_vertices_by_mask(dens < float(np.quantile(dens, 0.06)))
    mesh = mesh.crop(o3d.geometry.AxisAlignedBoundingBox(min_bound=pts_local.min(0) - 0.25, max_bound=pts_local.max(0) + 0.25))
    if len(mesh.triangles) == 0 or len(mesh.vertices) < 3:
        raise ValueError("Open3D Poisson reconstruction produced an empty mesh for this region.")
    if len(mesh.triangles) > max_triangles:
        mesh = mesh.simplify_quadric_decimation(target_number_of_triangles=int(max_triangles))
    mesh.compute_vertex_normals()

    verts_local, tris, norms = np.asarray(mesh.vertices, np.float64), np.asarray(mesh.triangles, np.uint32), np.asarray(mesh.vertex_normals, np.float32)
    _, nn_idx = cKDTree(pts_local).query(verts_local, k=1, workers=-1)
    verts_world = (verts_local + origin).astype(np.float32)
    return pack_binary_mesh(verts_world, norms, cols[nn_idx].astype(np.uint8), tris, mode_flag=1), {"mode": "open3d_3d", "vertex_count": int(verts_world.shape[0]), "triangle_count": int(tris.shape[0]), "poisson_depth": eff_depth, "duration_sec": round(time.perf_counter() - t0, 3)}

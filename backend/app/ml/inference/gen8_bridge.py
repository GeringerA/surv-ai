"""Bridge connecting SURV.AI backend to GX1 Gen-8 PTv3+DTM + V3 One-Sided Corner Judge & ALTA extractor."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter
from scipy.spatial import cKDTree

from app.ml.vectorization.fit_metrics import evaluate_geometry_against_cloud, polyline_length_m

GX1_ROOT = Path(r"C:\Users\PC\.gemini\antigravity\scratch\gx1-curb-eval")
GX1_PYTHON = GX1_ROOT / ".venv" / "Scripts" / "python.exe"
GX1_SRC = GX1_ROOT / "src"

SEM6_TO_SURVAI = {0: 2, 1: 3, 2: 3, 3: 4, 4: 6, 5: 5}
FT_META: Dict[str, Tuple[str, int, str, str]] = {
    "TOC": ("polyline", 3, "Top of Curb", "top_of_curb"),
    "BOC": ("polyline", 3, "Back of Curb", "back_of_curb"),
    "FL": ("polyline", 3, "Curb Flowline", "curb_flowline"),
    "EOP": ("polyline", 2, "Edge of Pavement", "edge_of_pavement"),
    "CENTERLINE": ("polyline", 2, "Road Centerline", "road_centerline"),
    "PAINT_WHITE": ("polyline", 2, "White Lane Line", "paint_white_line"),
    "PAINT_YELLOW": ("polyline", 2, "Yellow Paint Line", "paint_yellow_line"),
    "CROSSWALK": ("polygon", 2, "Crosswalk Bar", "crosswalk"),
    "STOPBAR": ("polyline", 2, "Stop Bar", "stop_bar"),
    "TURN_ARROW": ("polygon", 2, "Lane Symbol", "turn_arrow"),
    "PARKING": ("polyline", 2, "Parking Stall", "parking_line"),
    "SIDEWALK_EDGE": ("polyline", 4, "Sidewalk Edge", "sidewalk_edge"),
    "SIDEWALK_BACK": ("polyline", 4, "Sidewalk Back", "sidewalk_back"),
    "ADA_RAMP": ("polygon", 4, "ADA Curb Ramp", "ada_ramp"),
    "DRIVEWAY": ("polyline", 4, "Driveway Apron", "driveway"),
    "CONTOUR_MAJOR": ("polyline", 1, "Major Contour", "contour_major"),
    "CONTOUR_MINOR": ("polyline", 1, "Minor Contour", "contour_minor"),
    "BLDG_FOOTPRINT": ("polygon", 5, "Building Outline", "building_footprint"),
    "TREE_CANOPY": ("polygon", 6, "Tree Drip Canopy", "tree_canopy"),
    "TREE_TRUNK": ("polyline", 6, "Tree", "tree_trunk"),
    "STREETLIGHT": ("polyline", 7, "Streetlight", "streetlight"),
    "LAMPPOST": ("polyline", 7, "Lamppost", "lamppost"),
    "TRAFFIC_SIGNAL": ("polyline", 7, "Traffic Signal", "traffic_signal"),
    "UTILITY_POLE": ("polyline", 7, "Utility Pole", "utility_pole"),
    "TRAFFIC_SIGN": ("polyline", 9, "Traffic Sign", "traffic_sign"),
    "FIRE_HYDRANT": ("polyline", 7, "Fire Hydrant", "fire_hydrant"),
    "BOLLARD": ("polyline", 7, "Bollard", "bollard"),
    "MANHOLE": ("polygon", 2, "Manhole", "manhole"),
    "STORM_INLET": ("polygon", 3, "Storm Inlet", "storm_inlet"),
    "UTILITY_CABINET": ("polygon", 5, "Utility Cabinet", "utility_cabinet"),
    "OVERHEAD_WIRE": ("polyline", 8, "Overhead Wire", "overhead_wire"),
}


def resolve_best_gen8_checkpoint() -> Optional[Path]:
    """Return the strongest finished Gen-8 (or Gen-7.2 fallback) PTv3+DTM checkpoint on disk."""
    ledger_p = GX1_ROOT / "runs" / "gen8_24h" / "ledger.json"
    if ledger_p.exists():
        try:
            d = json.loads(ledger_p.read_text(encoding="utf-8"))
            ptv3 = [
                r for r in d.get("results", {}).values()
                if r.get("arch") == "ptv3_semantic_dtm" and r.get("ckpt_path") and Path(r["ckpt_path"]).exists()
            ]
            if ptv3:
                best = max(ptv3, key=lambda r: float(r.get("val_macro_line_f1") or 0.0))
                return Path(best["ckpt_path"])
        except Exception:
            pass
    for rel in ("runs/g8-bayes-110/best_model.pt", "runs/g8-bayes-105/best_model.pt", "runs/g72-bayes-46/best_model.pt"):
        cand = GX1_ROOT / rel
        if cand.exists():
            return cand
    return None


def _resample_line_xy(pts: np.ndarray, step_m: float = 0.25) -> np.ndarray:
    if len(pts) < 2:
        return pts
    diffs = np.diff(pts[:, :2], axis=0)
    seglens = np.hypot(diffs[:, 0], diffs[:, 1])
    cum = np.concatenate([[0.0], np.cumsum(seglens)])
    total = float(cum[-1])
    if total < 1e-4:
        return pts[:1]
    n_pts = max(3, int(round(total / step_m)) + 1)
    s_new = np.linspace(0.0, total, n_pts)
    return np.column_stack([np.interp(s_new, cum, pts[:, c]) for c in range(pts.shape[1])])


def snap_polyline_to_curb_corners(
    positions: np.ndarray,
    rgb: Optional[np.ndarray],
    vertices: List[List[float]],
    feature_type: str,
    paired_fl_vertices: Optional[List[List[float]]] = None,
    derive_boc: bool = False,
) -> Dict[str, Any]:
    """Snap a curb polyline (TOC or FL) to exact 2 cm 3D concrete corners via V3 dual-profile one-sided judge."""
    pts3 = np.asarray(vertices, dtype=np.float64)
    if len(pts3) < 2 or len(positions) < 32:
        return {"vertices": vertices, "snapped_stations": 0, "boc_vertices": None}

    xyz64 = np.asarray(positions, dtype=np.float64)
    if rgb is None:
        lum = np.full(len(xyz64), 0.5, dtype=np.float64)
    else:
        rgb_f = np.asarray(rgb, dtype=np.float64)
        if rgb_f.max() > 1.05:
            rgb_f = rgb_f / 255.0
        lum = 0.299 * rgb_f[:, 0] + 0.587 * rgb_f[:, 1] + 0.114 * rgb_f[:, 2]

    tree_xy = cKDTree(xyz64[:, :2])
    res = _resample_line_xy(pts3, step_m=0.25)
    m = len(res)
    tang = np.zeros((m, 2), dtype=np.float64)
    tang[0] = res[1, :2] - res[0, :2]
    tang[-1] = res[-1, :2] - res[-2, :2]
    if m >= 3:
        tang[1:-1] = res[2:, :2] - res[:-2, :2]
    tang /= np.maximum(1e-8, np.linalg.norm(tang, axis=1, keepdims=True))
    normals = np.column_stack([-tang[:, 1], tang[:, 0]])

    fl_tree = None
    fl_arr = None
    if paired_fl_vertices and len(paired_fl_vertices) >= 2:
        fl_arr = _resample_line_xy(np.asarray(paired_fl_vertices, dtype=np.float64), step_m=0.20)[:, :2]
        fl_tree = cKDTree(fl_arr)

    edges = np.linspace(-0.50, 0.50, 51)
    centers = 0.5 * (edges[:-1] + edges[1:])
    nb = len(centers)
    nbrs = tree_xy.query_ball_point(res[:, :2], r=0.55)

    is_fl = "flow" in feature_type.lower() or feature_type.upper() == "FL"
    s_shift = np.zeros(m, dtype=np.float64)
    z_out = res[:, 2].copy()
    valid = np.zeros(m, dtype=bool)
    high_sign_vec = np.ones(m, dtype=np.float64)

    for k in range(m):
        ids = nbrs[k]
        if len(ids) < 10:
            continue
        id_np = np.asarray(ids, dtype=np.int64)
        dxy = xyz64[id_np, :2] - res[k, :2]
        sl = np.abs(dxy @ tang[k]) <= 0.25
        if int(np.sum(sl)) < 10:
            continue
        sp = dxy[sl] @ normals[k]
        zp = xyz64[id_np[sl], 2]

        hi_m = (sp >= 0.08) & (sp <= 0.48)
        lo_m = (sp <= -0.08) & (sp >= -0.48)
        if int(np.sum(hi_m)) >= 2 and int(np.sum(lo_m)) >= 2:
            high_sign = 1.0 if float(np.median(zp[hi_m])) >= float(np.median(zp[lo_m])) else -1.0
        elif fl_tree is not None and fl_arr is not None:
            _, fi = fl_tree.query(res[k, :2], k=1)
            high_sign = -1.0 if float(np.dot(fl_arr[fi] - res[k, :2], normals[k])) >= 0.0 else 1.0
        else:
            continue
        high_sign_vec[k] = high_sign
        sh = sp * high_sign

        b_idx = np.digitize(sh, edges) - 1
        vb = (b_idx >= 0) & (b_idx < nb)
        if int(np.sum(vb)) < 8:
            continue
        b_v, z_v = b_idx[vb], zp[vb]
        ord_b = np.argsort(b_v)
        bs, zs = b_v[ord_b], z_v[ord_b]
        ub, st, cnt = np.unique(bs, return_index=True, return_counts=True)
        z_lo = np.full(nb, np.nan, dtype=np.float64)
        z_med = np.full(nb, np.nan, dtype=np.float64)
        for bi_u, st_u, cnt_u in zip(ub, st, cnt):
            z_sl = zs[st_u : st_u + cnt_u]
            zl = float(np.percentile(z_sl, 20))
            z_lo[bi_u] = zl
            zc = z_sl[z_sl <= zl + 0.16]
            z_med[bi_u] = float(np.median(zc)) if len(zc) else float(np.median(z_sl))

        occ = np.isfinite(z_med)
        if int(np.sum(occ)) < 8:
            continue
        xi = np.arange(nb)
        z_lo_fill = np.interp(xi, xi[occ], z_lo[occ])
        z_med_fill = np.interp(xi, xi[occ], z_med[occ])

        f_idx = np.where((centers >= -0.30) & (centers <= 0.25))[0]
        best_slp, j_face = -1.0, int(f_idx[len(f_idx) // 2])
        for jf in f_idx:
            j0, j1 = max(0, jf - 1), min(nb - 1, jf + 1)
            slp = float((z_med_fill[j1] - z_med_fill[j0]) / max(1e-4, centers[j1] - centers[j0]))
            if slp > best_slp:
                best_slp, j_face = slp, int(jf)
        if best_slp < 0.42:
            continue
        s_face = float(centers[j_face])

        top_w = (centers >= s_face + 0.03) & (centers <= s_face + 0.13) & occ
        toe_w = (centers >= s_face - 0.15) & (centers <= s_face - 0.02) & occ
        if not np.any(top_w) or not np.any(toe_w):
            continue
        z_lip = float(np.median(z_med_fill[top_w]))
        z_toe = float(np.percentile(z_lo_fill[toe_w], 25))
        curb_h = z_lip - z_toe
        if curb_h < 0.045 or curb_h > 0.36:
            continue

        s_toc = s_face + 0.02
        u_idx = np.where((centers >= s_face - 0.02) & (centers <= min(0.45, s_face + 0.10)))[0]
        for ju in u_idx:
            j2 = min(nb - 1, ju + 2)
            slp_back = float((z_med_fill[j2] - z_med_fill[ju]) / max(1e-4, centers[j2] - centers[ju]))
            if z_med_fill[ju] >= max(z_lip - 0.018, z_toe + 0.85 * curb_h) and abs(slp_back) <= 0.38:
                s_toc = float(centers[ju])
                break
        s_toc = float(np.clip(s_toc, -0.26, 0.26))

        s_fl = s_face - 0.04
        l_idx = np.where((centers >= max(-0.45, s_face - 0.14)) & (centers <= min(s_toc - 0.025, s_face + 0.01)))[0]
        for jl in l_idx[::-1]:
            j0 = max(0, jl - 2)
            slp_road = float((z_lo_fill[jl] - z_lo_fill[j0]) / max(1e-4, centers[jl] - centers[j0]))
            if z_lo_fill[jl] <= z_toe + 0.014 and abs(slp_road) <= 0.28:
                s_fl = float(centers[jl])
                break
        s_fl = float(np.clip(s_fl, s_toc - 0.14, s_toc - 0.025))

        target_s = s_fl if is_fl else s_toc
        s_shift[k] = target_s
        valid[k] = True
        near_pts = zp[np.abs(sh - target_s) <= 0.025]
        if is_fl:
            z_out[k] = float(np.percentile(near_pts, 20)) if len(near_pts) else float(np.interp(target_s, centers, z_lo_fill))
        else:
            clip = near_pts[near_pts <= z_lip + 0.08]
            z_out[k] = float(np.percentile(clip, 65)) if len(clip) else float(np.interp(target_s, centers, z_med_fill))

    snapped_cnt = int(np.sum(valid))
    if snapped_cnt >= 2:
        idx_v = np.where(valid)[0]
        sh_interp = np.interp(np.arange(m), idx_v, s_shift[idx_v])
        sh_smooth = gaussian_filter1d(median_filter(sh_interp, size=min(5, m), mode="nearest"), sigma=1.4, mode="nearest")
        maj_sign = 1.0 if float(np.median(high_sign_vec[valid])) >= 0.0 else -1.0
        new_xy = res[:, :2] + sh_smooth[:, None] * (maj_sign * normals)
        out_verts = [[round(float(x), 4), round(float(y), 4), round(float(z), 4)] for (x, y), z in zip(new_xy, z_out)]
    else:
        maj_sign = 1.0 if float(np.median(high_sign_vec)) >= 0.0 else -1.0
        out_verts = [[round(float(p[0]), 4), round(float(p[1]), 4), round(float(p[2]), 4)] for p in res]

    boc_verts: Optional[List[List[float]]] = None
    if derive_boc and not is_fl and len(out_verts) >= 2:
        ov = np.asarray(out_verts, dtype=np.float64)
        # Back direction = maj_sign * normals (toward higher curb side)
        b_dir = maj_sign * normals
        d_raw = np.full(len(ov), 0.150, dtype=np.float64)
        z_boc = ov[:, 2].copy()
        for k in range(len(ov)):
            idxs = np.asarray(tree_xy.query_ball_point(ov[k, :2], r=0.45), dtype=np.int64)
            if len(idxs) >= 6:
                dxy = xyz64[idxs, :2] - ov[k, :2]
                along = dxy @ tang[k]
                d_back = dxy @ b_dir[k]
                z_rel = xyz64[idxs, 2] - ov[k, 2]
                strip = (np.abs(along) <= 0.22) & (d_back >= 0.115) & (d_back <= 0.195) & (np.abs(z_rel) <= 0.12)
                if np.sum(strip) >= 4:
                    db, lb = d_back[strip], lum[idxs[strip]]
                    ord_s = np.argsort(db)
                    db_s, lb_s = db[ord_s], lb[ord_s]
                    dlum = np.abs(np.gradient(lb_s))
                    prior = np.exp(-0.5 * ((db_s - 0.150) / 0.018) ** 2)
                    score = prior * (0.45 + 0.55 * np.clip(dlum / max(0.03, float(np.percentile(dlum, 90))), 0.0, 1.0))
                    d_raw[k] = float(np.clip(db_s[int(np.argmax(score))], 0.125, 0.180))
        d_sm = np.clip(gaussian_filter1d(median_filter(d_raw, size=min(7, len(ov)), mode="nearest"), sigma=2.0, mode="nearest"), 0.125, 0.180)
        xy_boc = ov[:, :2] + d_sm[:, None] * b_dir
        for k in range(len(xy_boc)):
            idxs = tree_xy.query_ball_point(xy_boc[k], r=0.065) or tree_xy.query_ball_point(xy_boc[k], r=0.10)
            if idxs:
                zs = xyz64[idxs, 2]
                bz = zs[(zs >= ov[k, 2] - 0.04) & (zs <= ov[k, 2] + 0.10)]
                if len(bz) > 0:
                    z_boc[k] = float(np.percentile(bz, 35))
        boc_verts = [[round(float(x), 4), round(float(y), 4), round(float(z), 4)] for (x, y), z in zip(xy_boc, z_boc)]

    return {"vertices": out_verts, "snapped_stations": snapped_cnt, "boc_vertices": boc_verts}


def run_gen8_extraction(
    positions: np.ndarray,
    rgb: np.ndarray,
    intensity: np.ndarray,
    checkpoint_path: Optional[Path] = None,
    include_alta: bool = True,
) -> Dict[str, Any]:
    """Execute Gen-8 PTv3+DTM semantic/breakline extraction + V3 Corner Judge (+ ALTA) via gx1-curb-eval runtime."""
    t0 = time.perf_counter()
    ckpt = checkpoint_path or resolve_best_gen8_checkpoint()
    if ckpt is None or not ckpt.exists():
        raise FileNotFoundError("No Gen-8 PTv3+DTM checkpoint found under gx1-curb-eval/runs.")
    if not GX1_PYTHON.exists():
        raise FileNotFoundError(f"gx1-curb-eval python environment not found at {GX1_PYTHON}")

    with tempfile.TemporaryDirectory(prefix="survai_gen8_") as tmp:
        tmp_dir = Path(tmp)
        in_npz = tmp_dir / "cloud_in.npz"
        out_json = tmp_dir / "gen8_out.json"
        out_lbl = tmp_dir / "labels_out.npy"
        out_conf = tmp_dir / "conf_out.npy"
        np.savez_compressed(in_npz, xyz_local=positions.astype(np.float32), rgb=rgb.astype(np.float32), intensity=intensity.astype(np.float32))

        worker_code = f"""
import json, sys
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, r"{GX1_SRC}")
from gx1_curb.config import default_repo_root, load_experiment_config
from gx1_curb.coords import CoordinateTransform
from gx1_curb.model_gen7 import load_gen7_checkpoint
from gx1_curb.postprocess_gen7_judge import apply_gen7_judge_fusion, extract_gen7_judge_polylines
from gx1_curb.alta_survey import extract_alta_survey_features

d = np.load(r"{in_npz}")
xyz = d["xyz_local"].astype(np.float32)
rgb_u = d["rgb"].astype(np.float32)
rgb01 = rgb_u / 255.0 if rgb_u.max() > 1.05 else rgb_u
inten = d["intensity"].astype(np.float32)
if inten.max() > 1.5:
    inten = np.clip(inten / max(255.0, float(inten.max())), 0.0, 1.0)
in_core = np.ones(len(xyz), dtype=bool)
normals = np.tile(np.array([[0.0, 0.0, 1.0]], dtype=np.float32), (len(xyz), 1))

device = "cuda" if torch.cuda.is_available() else "cpu"
model, ckpt_meta = load_gen7_checkpoint(r"{ckpt}", device=device)
ecfg = load_experiment_config(default_repo_root() / "configs" / "experiment_gen6_4line.yaml")

# Sliding window crops over the tile
from gx1_curb.inference_semantic import predict_tile_semantic
sp, lp, zg = predict_tile_semantic(
    model, xyz, rgb01, inten, normals,
    arch=str(ckpt_meta.get("arch", "ptv3_semantic_dtm")),
    num_points=12288, crop_radius_m=float(ckpt_meta.get("crop_radius_m", 7.0)), device=device,
)
seam_alpha = float(ckpt_meta.get("seam_fusion_alpha", 0.5))
th = ckpt_meta.get("cls_thresholds", {{"TOC": 0.45, "FL": 0.65, "EOP": 0.35}})
sem_lbl, _, _ = apply_gen7_judge_fusion(xyz, rgb01, inten, sp, lp, z_ground=zg, seam_fusion_alpha=seam_alpha)
cad = extract_gen7_judge_polylines(xyz, rgb01, sp, lp, in_core, ecfg.postprocess, th, tile_id="survai", provenance="Gen-8 V3 Judge (AI Proposed — Uncertified)", intensity_01=inten, z_ground=zg, seam_fusion_alpha=seam_alpha)

np.save(r"{out_lbl}", sem_lbl.astype(np.uint8))
np.save(r"{out_conf}", np.max(sp, axis=1).astype(np.float32))

out_segs = []
for ft in ("TOC", "BOC", "FL", "EOP"):
    for seg in cad.get(ft, []):
        out_segs.append({{"feature_type": ft, "type": "polyline", "points_3d": seg["points_3d"], "confidence": float(seg.get("confidence", 0.78)), "provenance": seg.get("provenance", "Gen-8 V3")}})

if {bool(include_alta)}:
    tf = CoordinateTransform((0.0, 0.0, 0.0))
    b = (float(xyz[:, 0].min()), float(xyz[:, 1].min()), float(xyz[:, 0].max()), float(xyz[:, 1].max()))
    alta = extract_alta_survey_features(xyz_local=xyz, rgb_01=rgb01, intensity_01=inten, normals=normals, in_core=in_core, sem_probs_or_labels=sem_lbl, z_ground=zg, curb_4line_dict=cad, tile_id="survai", bounds_local=b, transform=tf)
    layer_ft_map = {{
        "V-ROAD-CNTR": "CENTERLINE",
        "V-ROAD-MRKG-WHT": "PAINT_WHITE",
        "V-ROAD-MRKG-YLW": "PAINT_YELLOW",
        "V-ROAD-MRKG-LANE": "PAINT_WHITE",
        "V-ROAD-MRKG-XWLK": "CROSSWALK",
        "V-ROAD-MRKG-STOP": "STOPBAR",
        "V-ROAD-MRKG-SYMB": "TURN_ARROW",
        "V-ROAD-MRKG-PRKG": "PARKING",
        "V-PVMT-SWLK-EDGE": "SIDEWALK_EDGE",
        "V-PVMT-SWLK-BACK": "SIDEWALK_BACK",
        "V-PVMT-RAMP-ADA": "ADA_RAMP",
        "V-PVMT-DRVW": "DRIVEWAY",
        "V-TOPO-MAJR": "CONTOUR_MAJOR",
        "V-TOPO-MINR": "CONTOUR_MINOR",
        "V-BLDG-OTLN": "BLDG_FOOTPRINT",
        "V-LITE-POLE": "STREETLIGHT",
        "V-ROAD-SGNL": "TRAFFIC_SIGNAL",
        "V-UTIL-OHWR": "OVERHEAD_WIRE",
        "V-VEG-TREE-CNPY": "TREE_CANOPY",
    }}
    seen_arm_bases = set()
    for lyr, plist in alta.get("polylines", {{}}).items():
        if "CURB" in lyr or "ROAD-EOP" in lyr:
            continue
        ft_hint = layer_ft_map.get(lyr)
        if not ft_hint:
            continue
        for p in plist:
            pts_p = p.get("points_3d", [])
            if lyr in ("V-LITE-POLE", "V-ROAD-SGNL") and pts_p:
                seen_arm_bases.add((round(float(pts_p[0][0]), 1), round(float(pts_p[0][1]), 1)))
            is_poly = bool(p.get("closed")) or ft_hint in ("BLDG_FOOTPRINT", "TREE_CANOPY", "ADA_RAMP", "TURN_ARROW")
            out_segs.append({{"feature_type": ft_hint, "type": "polygon" if is_poly else "polyline", "points_3d": pts_p, "confidence": 0.84, "provenance": f"ALTA ({{lyr}})", "layer": lyr, "base_xyz": pts_p[0] if pts_p else None}})

    pt_ft_map = {{
        "V-LITE-POLE": "LAMPPOST",
        "V-ROAD-SGNL": "TRAFFIC_SIGNAL",
        "V-UTIL-POLE": "UTILITY_POLE",
        "V-ROAD-SIGN": "TRAFFIC_SIGN",
        "V-UTIL-HYDR": "FIRE_HYDRANT",
        "V-SITE-BLRD": "BOLLARD",
        "V-STRM-INLT": "STORM_INLET",
        "V-UTIL-MHOL": "MANHOLE",
        "V-UTIL-CABT": "UTILITY_CABINET",
        "V-VEG-TREE-TRNK": "TREE_TRUNK",
    }}
    for lyr, pt_list in alta.get("points", {{}}).items():
        ft_hint = pt_ft_map.get(lyr)
        if not ft_hint:
            continue
        for pt in pt_list:
            bxyz = pt.get("xyz_local")
            if not bxyz or len(bxyz) < 3:
                continue
            bx, by, bz = float(bxyz[0]), float(bxyz[1]), float(bxyz[2])
            if (round(bx, 1), round(by, 1)) in seen_arm_bases:
                continue
            h_v = float(pt.get("height_m") or 2.5)
            rad_v = float(pt.get("radius_m") or 0.30)
            if ft_hint in ("MANHOLE", "STORM_INLET", "UTILITY_CABINET"):
                ring = [[round(bx + rad_v * float(np.cos(a)), 3), round(by + rad_v * float(np.sin(a)), 3), round(bz, 3)] for a in np.linspace(0.0, 2.0 * np.pi, 10, endpoint=False)]
                out_segs.append({{"feature_type": ft_hint, "type": "polygon", "points_3d": ring, "confidence": 0.82, "provenance": f"ALTA ({{lyr}})", "layer": lyr, "base_xyz": [bx, by, bz]}})
            else:
                verts_v = [[round(bx, 3), round(by, 3), round(bz, 3)], [round(bx, 3), round(by, 3), round(bz + h_v, 3)]]
                out_segs.append({{"feature_type": ft_hint, "type": "polyline", "points_3d": verts_v, "confidence": 0.84, "provenance": f"ALTA ({{lyr}})", "layer": lyr, "base_xyz": [bx, by, bz], "height_m": h_v}})

Path(r"{out_json}").write_text(json.dumps(out_segs), encoding="utf-8")
"""
        proc = subprocess.run(
            [str(GX1_PYTHON), "-c", worker_code],
            capture_output=True,
            text=True,
            timeout=240,
            cwd=str(GX1_ROOT),
        )
        if proc.returncode != 0 or not out_json.exists():
            raise RuntimeError(f"Gen-8 bridge execution failed: {proc.stderr[-800:] if proc.stderr else 'unknown error'}")

        sem6 = np.load(out_lbl)
        conf = np.load(out_conf)
        labels = np.array([SEM6_TO_SURVAI.get(int(v), 0) for v in sem6], dtype=np.uint8)
        raw_segs = json.loads(out_json.read_text(encoding="utf-8"))

    features: List[Dict[str, Any]] = []
    for idx, seg in enumerate(raw_segs, start=1):
        pts = seg.get("points_3d") or []
        ft_key = str(seg.get("feature_type", "TOC")).upper()
        ann_type, cls_id, label_nm, ftype = FT_META.get(ft_key, ("polyline", 3, ft_key, ft_key.lower()))
        if len(pts) < (3 if ann_type == "polygon" else 2):
            continue
        geom_dict = {"vertices": pts, "feature_type": ftype}
        fit = evaluate_geometry_against_cloud(geom_dict, ann_type, cls_id, positions, labels)
        attrs: Dict[str, Any] = {
            "length_m": round(polyline_length_m(np.asarray(pts, dtype=np.float32), closed=(ann_type == "polygon")), 2),
            "provenance": seg.get("provenance", "Gen-8 V3 Judge (AI Proposed — Uncertified)"),
            "coordinate_frame": "Local SLAM (m)",
            "fit": fit,
        }
        if seg.get("layer"):
            attrs["layer"] = seg["layer"]
        if seg.get("base_xyz"):
            attrs["base_xyz"] = seg["base_xyz"]
        if seg.get("height_m") is not None:
            attrs["height_m"] = seg["height_m"]
        features.append(
            {
                "annotation_type": ann_type,
                "class_id": cls_id,
                "instance_id": idx,
                "label": label_nm,
                "geometry": geom_dict,
                "attributes": attrs,
                "confidence": float(seg.get("confidence", 0.78)),
            }
        )

    return {
        "labels": labels,
        "confidence": conf,
        "features": features,
        "model_used": str(ckpt),
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
    }

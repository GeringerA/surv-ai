"""Server-side point cloud inference engine: ONNX Runtime (preferred) + PyTorch + geometric baseline."""

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import time
from typing import Callable, Dict, List, Optional, Tuple
import numpy as np

from app.core.classes import CLASS_NAMES, NUM_CLASSES
from app.ml.datasets.pointcloud_dataset import normalize_block_features
from app.ml.inference.hf_loader import run_hf_pointcloud_inference
from app.ml.inference.onnx_runtime import OnnxInferenceSession, export_checkpoint_to_onnx
from app.ml.vectorization.asset_extractor import extract_corridor_assets
from app.ml.vectorization.building_extractor import extract_building_polygons
from app.ml.vectorization.curb_extractor import extract_curb_polylines
from app.ml.vectorization.paint_extractor import extract_paint_markings
from app.ml.vectorization.pole_detector import extract_object_obbs
from app.ml.vectorization.wire_tracer import extract_wire_polylines


class InferenceEngine:
    """Runs block-wise sliding-window ONNX/PyTorch inference + CAD vectorization on point clouds."""

    def __init__(self, checkpoint_path: Optional[Path] = None, onnx_path: Optional[Path] = None, runtime: str = "auto", hf_model_config: Optional[Dict] = None):
        self.checkpoint_path = Path(checkpoint_path) if checkpoint_path else None
        self.onnx_path = Path(onnx_path) if onnx_path else (self.checkpoint_path.with_suffix(".onnx") if self.checkpoint_path else None)
        self.runtime, self.hf_model_config, self.model, self.ort_session = runtime, hf_model_config, None, None
        self.architecture, self.num_points_per_block, self.device_label, self.runtime_used = "baseline-geometric", 2048, "cpu", "baseline-geometric"

        if hf_model_config is not None:
            import torch
            self.architecture = f"hf:{hf_model_config.get('architecture', 'kpfcnn')}"
            self.device_label = "cuda" if torch.cuda.is_available() else "cpu"
            self.runtime_used = f"torch-pointcloud ({self.device_label})"
            return

        if runtime == "onnx" and self.onnx_path and not self.onnx_path.exists() and self.checkpoint_path and self.checkpoint_path.exists():
            export_checkpoint_to_onnx(self.checkpoint_path, self.onnx_path)

        if runtime in ("auto", "onnx") and self.onnx_path and self.onnx_path.exists():
            meta_file, grid_size = self.onnx_path.with_suffix(".onnx.json"), 24
            if meta_file.exists():
                m = json.loads(meta_file.read_text(encoding="utf-8"))
                self.architecture, self.num_points_per_block, grid_size = m.get("architecture", "voxel_unet"), int(m.get("num_points", 2048)), int(m.get("grid_size", 24))
            elif self.checkpoint_path and self.checkpoint_path.exists():
                import torch
                ckpt = torch.load(self.checkpoint_path, map_location="cpu", weights_only=False)
                self.architecture, self.num_points_per_block, grid_size = ckpt.get("architecture", "voxel_unet"), int(ckpt.get("config", {}).get("num_points", 2048)), int(ckpt.get("model_kwargs", {}).get("grid_size", 24))
            self.ort_session = OnnxInferenceSession(self.onnx_path, self.architecture, grid_size, self.num_points_per_block)
            self.device_label = self.ort_session.active_provider
            self.runtime_used = f"onnxruntime ({self.ort_session.active_provider})"
        elif runtime in ("auto", "pytorch") and self.checkpoint_path and self.checkpoint_path.exists():
            import torch
            from app.ml.architectures.registry import build_model
            self.torch_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            ckpt = torch.load(self.checkpoint_path, map_location=self.torch_device, weights_only=False)
            self.architecture, cfg = ckpt.get("architecture", "pointnet2"), ckpt.get("config", {})
            self.num_points_per_block = int(cfg.get("num_points", 2048))
            self.model = build_model(self.architecture, num_classes=int(cfg.get("num_classes", NUM_CLASSES)), in_channels=int(cfg.get("in_channels", 7)), **ckpt.get("model_kwargs", {})).to(self.torch_device)
            self.model.load_state_dict(ckpt["model_state_dict"])
            self.model.eval()
            self.device_label, self.runtime_used = str(self.torch_device), f"pytorch ({self.torch_device})"

    def _geometric_baseline_predict(self, positions: np.ndarray, rgb: np.ndarray, intensity: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Coordinate-agnostic 3D LiDAR classifier using Grid DTM (HAG) + vectorized Voxel PCA."""
        from scipy.ndimage import binary_dilation, distance_transform_edt, grey_opening, maximum_filter, median_filter, minimum_filter

        n = positions.shape[0]
        if n == 0:
            return np.zeros(0, dtype=np.uint8), np.zeros(0, dtype=np.float32)

        x, y, z = positions[:, 0].astype(np.float64), positions[:, 1].astype(np.float64), positions[:, 2].astype(np.float64)
        x0, x1, y0, y1 = float(x.min()), float(x.max()), float(y.min()), float(y.max())
        cell = max(2.0, max(x1 - x0, y1 - y0, 10.0) / 512.0)
        nx, ny = min(512, max(1, int(np.ceil((x1 - x0) / cell)) + 1)), min(512, max(1, int(np.ceil((y1 - y0) / cell)) + 1))
        gx, gy = np.clip(np.floor((x - x0) / cell).astype(np.int32), 0, nx - 1), np.clip(np.floor((y - y0) / cell).astype(np.int32), 0, ny - 1)

        gmin, gmax = np.full((nx, ny), np.inf), np.full((nx, ny), -np.inf)
        np.minimum.at(gmin, (gx, gy), z)
        np.maximum.at(gmax, (gx, gy), z)
        if np.any(occ := np.isfinite(gmin)):
            _, nidx = distance_transform_edt(~occ, return_distances=True, return_indices=True)
            dtm = median_filter(grey_opening(gmin[nidx[0], nidx[1]], size=(3, 3)), size=3)
            span_raw, lstep = np.where(occ, gmax - gmin, 0.0), maximum_filter(dtm, size=3) - minimum_filter(dtm, size=3)
        else:
            dtm = span_raw = lstep = np.zeros((nx, ny))

        hag, pt_span = z - dtm[gx, gy], span_raw[gx, gy]
        rf, gf, bf = rgb[:, 0].astype(np.float32), rgb[:, 1].astype(np.float32), rgb[:, 2].astype(np.float32)
        bright, sat = (rf + gf + bf) / 3.0, (rgb.max(1) - rgb.min(1)).astype(np.float32) / np.maximum(rgb.max(1), 1.0)
        green = (gf > rf + 10.0) & (gf > bf + 6.0)

        preds, conf = np.ones(n, dtype=np.uint8), np.full(n, 0.75, dtype=np.float32)
        low = hag <= 0.30
        road = low & (hag <= 0.17) & (pt_span < 0.45) & (((sat < 0.23) & (bright < 138.0)) | ((intensity > 0.72) & (hag <= 0.14)))
        rg = np.zeros((nx, ny), dtype=bool)
        if np.any(road):
            rg[gx[road], gy[road]] = True
        near_road, road_adj = binary_dilation(rg, iterations=2)[gx, gy], binary_dilation(rg, iterations=1)[gx, gy]
        curb = low & (hag >= 0.025) & (hag <= 0.32) & road_adj & (~road) & ((pt_span >= 0.08) | (lstep[gx, gy] >= 0.06))
        sw = low & (hag >= 0.08) & (hag <= 0.35) & near_road & (~road) & (~curb) & (sat < 0.22) & (bright >= 115.0)
        for m, cid, cf in ((road, 2, 0.87), (sw, 4, 0.82), (curb, 3, 0.85)):
            preds[m], conf[m] = cid, cf

        elev_idx = np.where(hag > 0.30)[0]
        if elev_idx.size > 0:
            ex, ey, ez, ehag, egreen, eint, enear = x[elev_idx], y[elev_idx], z[elev_idx], hag[elev_idx], green[elev_idx], intensity[elev_idx], near_road[elev_idx]
            col_max = np.zeros((nx, ny))
            np.maximum.at(col_max, (gx[elev_idx], gy[elev_idx]), ehag)
            p_colmax = col_max[gx[elev_idx], gy[elev_idx]]

            _, inv, v_cnt = np.unique((np.floor(ex - x0).astype(np.int64) << 40) | (np.floor(ey - y0).astype(np.int64) << 20) | np.clip(np.floor(ez - float(ez.min())).astype(np.int64), 0, (1 << 19) - 1), return_inverse=True, return_counts=True)
            mv, den = v_cnt.shape[0], np.maximum(v_cnt.astype(np.float64), 1.0)
            dx, dy, dz = [c - (np.bincount(inv, weights=c, minlength=mv) / den)[inv] for c in (ex, ey, ez)]
            cov = np.zeros((mv, 3, 3))
            for i_c, j_c, w_c in ((0, 0, dx * dx), (1, 1, dy * dy), (2, 2, dz * dz), (0, 1, dx * dy), (0, 2, dx * dz), (1, 2, dy * dz)):
                cov[:, i_c, j_c] = cov[:, j_c, i_c] = np.bincount(inv, weights=w_c, minlength=mv) / den
            evals, evecs = np.linalg.eigh(cov)
            l1, l2, l3 = np.maximum(evals[:, 2], 1e-6), np.maximum(evals[:, 1], 0.0), np.maximum(evals[:, 0], 0.0)
            pcnt, plin, ppla, psca = v_cnt[inv], ((l1 - l2) / l1)[inv], ((l2 - l3) / l1)[inv], (l3 / l1)[inv]
            pl2, pav, pnv = l2[inv], np.abs(evecs[:, 2, 2])[inv], np.abs(evecs[:, 2, 0])[inv]

            ep, ec = np.full(elev_idx.size, 6, np.uint8), np.full(elev_idx.size, 0.74, np.float32)
            bm = (ehag >= 0.55) & (~egreen) & (pcnt >= 10) & (ppla >= 0.50) & (psca <= 0.15) & (((pnv >= 0.65) & (ehag >= 2.0)) | (pnv <= 0.32))
            vm = (~bm) & (~egreen) & enear & (p_colmax <= 2.7) & (ehag <= 2.55) & (eint < 0.72)
            pm = (~bm) & (~egreen) & (ehag >= 0.45) & (p_colmax >= 3.2) & (pcnt >= 5) & (plin >= 0.55) & (pav >= 0.82) & (pl2 <= 0.12)
            wm = (~bm) & (~pm) & (~egreen) & (ehag >= 4.0) & (pcnt >= 4) & (plin >= 0.68) & (pav <= 0.38) & (pl2 <= 0.08)
            sm = (~bm) & (~wm) & (ehag >= 0.5) & (ehag <= 4.0) & enear & (p_colmax <= 4.2) & (eint > 0.72)
            for m, cid, cf in ((bm, 5, 0.89), (vm, 10, 0.84), (pm, 7, 0.85), (wm, 8, 0.88), (sm, 9, 0.86)):
                ep[m], ec[m] = cid, cf
            preds[elev_idx], conf[elev_idx] = ep, ec
        return preds, conf

    def _sliding_window_predict(self, positions: np.ndarray, rgb: np.ndarray, intensity: np.ndarray, on_progress=None) -> Tuple[np.ndarray, np.ndarray, float]:
        n_total, half, stride, num_pts = positions.shape[0], 11.0, 14.0, self.num_points_per_block
        probs_acc, votes = np.zeros((n_total, NUM_CLASSES), np.float32), np.zeros(n_total, np.float32)
        xs = np.arange(float(positions[:, 0].min()) + half * 0.5, float(positions[:, 0].max()) + stride * 0.5, stride)
        ys = np.arange(float(positions[:, 1].min()) + half * 0.5, float(positions[:, 1].max()) + stride * 0.5, stride)
        centers = [(float(cx), float(cy)) for cx in xs for cy in ys] or [(float(positions[:, 0].mean()), float(positions[:, 1].mean()))]
        rng, b_times = np.random.default_rng(123), []

        torch_mod = f_mod = None
        if self.ort_session is None and self.model is not None:
            import torch
            import torch.nn.functional as F
            torch_mod, f_mod = torch, F

        for b_idx, (cx, cy) in enumerate(centers):
            b_idx_pts = np.where((np.abs(positions[:, 0] - cx) <= half) & (np.abs(positions[:, 1] - cy) <= half))[0]
            if b_idx_pts.size < 16:
                continue
            perm = rng.permutation(b_idx_pts)
            for ch in range(max(1, int(np.ceil(perm.size / num_pts)))):
                c_idx = perm[ch * num_pts : (ch + 1) * num_pts]
                s_idx = c_idx if c_idx.size == num_pts else np.concatenate([c_idx, rng.choice(b_idx_pts, size=num_pts - c_idx.size, replace=True)])
                b_xyz = positions[s_idx].copy()
                b_xyz[:, 0] -= cx; b_xyz[:, 1] -= cy; b_xyz[:, 2] -= float(b_xyz[:, 2].min())
                feats = normalize_block_features(b_xyz, rgb[s_idx], intensity[s_idx], half)
                t0 = time.perf_counter()
                if self.ort_session is not None:
                    probs = self.ort_session.predict_block_probs(b_xyz, feats)
                else:
                    with torch_mod.no_grad(), torch_mod.amp.autocast("cuda", enabled=self.torch_device.type == "cuda"):
                        probs = f_mod.softmax(self.model(torch_mod.from_numpy(b_xyz)[None].to(self.torch_device), torch_mod.from_numpy(feats)[None].to(self.torch_device))[0], dim=-1).cpu().numpy()
                b_times.append((time.perf_counter() - t0) * 1000.0)
                probs_acc[s_idx[: c_idx.size]] += probs[: c_idx.size]
                votes[s_idx[: c_idx.size]] += 1.0
            if on_progress:
                on_progress(0.15 + 0.55 * ((b_idx + 1) / len(centers)), f"Block {b_idx + 1}/{len(centers)} [{self.runtime_used}]", cx)

        preds, conf, cov = np.zeros(n_total, np.uint8), np.zeros(n_total, np.float32), votes > 0
        if np.any(cov):
            avg = probs_acc[cov] / votes[cov, None]
            preds[cov], conf[cov] = avg.argmax(1).astype(np.uint8), avg.max(1).astype(np.float32)
        if np.any(~cov):
            preds[~cov], conf[~cov] = self._geometric_baseline_predict(positions[~cov], rgb[~cov], intensity[~cov])
        return preds, conf, round(float(np.mean(b_times)), 2) if b_times else 0.0

    def predict(self, positions: np.ndarray, rgb: np.ndarray, intensity: np.ndarray, run_vectorization: bool = True, on_event: Optional[Callable[[float, str, Optional[str], Optional[float]], None]] = None) -> Dict:
        """Run full semantic inference + optional CAD vectorization."""
        t0, x_min, x_max = time.time(), float(positions[:, 0].min()), float(positions[:, 0].max())
        emit = on_event or (lambda *_: None)
        emit(0.05, "Loading point buffers", f"Loaded {positions.shape[0]:,} points | runtime={self.runtime_used}", x_min)
        ms_per_block = 0.0
        if self.hf_model_config is not None:
            preds, conf, ms_per_block, self.runtime_used = run_hf_pointcloud_inference(positions, rgb, intensity, self.hf_model_config, on_event=on_event)
        elif self.ort_session is not None or self.model is not None:
            emit(0.12, f"Running {self.architecture}", f"Executing sliding-window inference ({self.runtime_used})...", x_min)
            preds, conf, ms_per_block = self._sliding_window_predict(positions, rgb, intensity, on_progress=lambda p, s, sx: emit(p, s, None, sx))
            emit(0.70, "Block inference complete", f"Avg forward latency: {ms_per_block:.2f} ms/block via {self.runtime_used}", x_max)
        else:
            emit(0.25, "Running geometric baseline classifier", "No neural checkpoint selected; running geometric+radiometric baseline...", x_min)
            preds, conf = self._geometric_baseline_predict(positions, rgb, intensity)

        emit(0.72, "Semantic segmentation complete", f"Classified {positions.shape[0]:,} points across {len(np.unique(preds))} classes.", x_max)
        features: List[Dict] = []
        if run_vectorization:
            emit(0.78, "Vectorizing CAD features in parallel", "Running EP/FL/BC breaklines, paint markings, streetlights/poles/assets, wires, and building facades concurrently...", 0.5 * (x_min + x_max))
            features, vc = run_cad_vectorization(positions, preds, intensity=intensity, rgb=rgb)
            emit(0.98, "Vectorization complete", f"Extracted {len(features)} CAD features ({vc['curbs']} curb breaklines, {vc['paint']} paint markings, {vc['assets']} poles/lights/assets, {vc['obbs']} OBBs, {vc['wires']} wires, {vc['buildings']} buildings).", x_max)

        u, c = np.unique(preds, return_counts=True)
        elapsed = round(time.time() - t0, 2)
        emit(1.0, "Completed", f"Inference pipeline finished in {elapsed}s ({self.runtime_used}).", x_max)
        return {"predictions": preds, "confidence": conf, "features": features, "class_counts": {CLASS_NAMES[int(k)]: int(v) for k, v in zip(u, c) if int(k) < NUM_CLASSES}, "duration_sec": elapsed, "ms_per_block": ms_per_block, "runtime_used": self.runtime_used, "architecture": self.architecture}


def _dedup_against_assets(
    assets: List[Dict],
    obbs: List[Dict],
    wires: List[Dict],
) -> Tuple[List[Dict], List[Dict]]:
    """Drop legacy pole/sign OBBs and class-8 wires already emitted by extract_corridor_assets."""
    asset_xy = []
    has_asset_wire = False
    for a in assets:
        ft = (a.get("geometry") or {}).get("feature_type", "")
        if ft == "wire" or a.get("class_id") == 8:
            has_asset_wire = True
            continue
        if a.get("class_id") in (7, 9):
            base = (a.get("attributes") or {}).get("base_xyz") or ((a.get("geometry") or {}).get("vertices") or [[]])[0]
            if len(base) >= 2:
                asset_xy.append((float(base[0]), float(base[1])))

    clean_obbs = []
    for o in obbs:
        if o.get("class_id") in (7, 9) and asset_xy:
            c = (o.get("geometry") or {}).get("center") or [0.0, 0.0, 0.0]
            if any(((c[0] - ax) ** 2 + (c[1] - ay) ** 2) ** 0.5 < 1.15 for ax, ay in asset_xy):
                continue
        clean_obbs.append(o)

    clean_wires = [] if has_asset_wire else wires
    return clean_obbs, clean_wires


def run_cad_vectorization(
    positions: np.ndarray,
    preds: np.ndarray,
    intensity: Optional[np.ndarray] = None,
    rgb: Optional[np.ndarray] = None,
) -> Tuple[List[Dict], Dict[str, int]]:
    """Run curb, paint, street-asset, OBB, wire & building CAD extractors concurrently."""
    with ThreadPoolExecutor(max_workers=6) as pool:
        f_curb = pool.submit(extract_curb_polylines, positions, preds, intensity)
        f_obb = pool.submit(extract_object_obbs, positions, preds)
        f_wire = pool.submit(extract_wire_polylines, positions, preds)
        f_bldg = pool.submit(extract_building_polygons, positions, preds)
        curbs = f_curb.result()
        f_paint = pool.submit(extract_paint_markings, positions, rgb, intensity, preds, curbs)
        f_asset = pool.submit(extract_corridor_assets, positions, rgb, intensity, preds, curbs)
        paint = f_paint.result()
        assets = f_asset.result()
        obbs = f_obb.result()
        wires = f_wire.result()
        bldgs = f_bldg.result()

    clean_obbs, clean_wires = _dedup_against_assets(assets, obbs, wires)
    combined = curbs + paint + assets + clean_obbs + clean_wires + bldgs
    counts = {
        "curbs": len(curbs),
        "paint": len(paint),
        "assets": len(assets),
        "obbs": len(clean_obbs),
        "wires": len(clean_wires),
        "buildings": len(bldgs),
    }
    return combined, counts

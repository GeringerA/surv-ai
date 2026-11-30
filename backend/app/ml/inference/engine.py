"""Server-side point cloud inference engine: ONNX Runtime (preferred) + PyTorch + geometric baseline."""

import json
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from app.core.classes import CLASS_NAMES, NUM_CLASSES
from app.ml.datasets.pointcloud_dataset import build_point_features
from app.ml.inference.hf_loader import run_hf_pointcloud_inference
from app.ml.inference.onnx_runtime import OnnxInferenceSession, export_checkpoint_to_onnx
from app.ml.vectorization.building_extractor import extract_building_polygons
from app.ml.vectorization.curb_extractor import extract_curb_polylines
from app.ml.vectorization.pole_detector import extract_object_obbs
from app.ml.vectorization.wire_tracer import extract_wire_polylines


class InferenceEngine:
    """Runs block-wise sliding-window ONNX/PyTorch inference + CAD vectorization on point clouds."""

    def __init__(
        self,
        checkpoint_path: Optional[Path] = None,
        onnx_path: Optional[Path] = None,
        runtime: str = "auto",
        hf_model_config: Optional[Dict] = None,
    ):
        self.checkpoint_path = Path(checkpoint_path) if checkpoint_path else None
        self.onnx_path = Path(onnx_path) if onnx_path else (
            self.checkpoint_path.with_suffix(".onnx") if self.checkpoint_path else None
        )
        self.runtime = runtime
        self.hf_model_config = hf_model_config
        self.model = None
        self.ort_session: Optional[OnnxInferenceSession] = None
        self.architecture = "baseline-geometric"
        self.num_points_per_block = 2048
        self.device_label = "cpu"
        self.runtime_used = "baseline-geometric"

        if self.hf_model_config is not None:
            import torch

            cuda_ok = torch.cuda.is_available()
            self.architecture = f"hf:{self.hf_model_config.get('architecture', 'kpfcnn')}"
            self.device_label = "cuda" if cuda_ok else "cpu"
            self.runtime_used = f"torch-pointcloud ({self.device_label})"
            return

        # Auto-export ONNX on demand if requested explicitly and only .pt exists
        if (
            self.runtime == "onnx"
            and self.onnx_path
            and not self.onnx_path.exists()
            and self.checkpoint_path
            and self.checkpoint_path.exists()
        ):
            export_checkpoint_to_onnx(self.checkpoint_path, self.onnx_path)

        # 1. Prefer lightweight ONNX Runtime (zero PyTorch weight loading)
        if self.runtime in ("auto", "onnx") and self.onnx_path and self.onnx_path.exists():
            meta_file = self.onnx_path.with_suffix(".onnx.json")
            grid_size = 24
            if meta_file.exists():
                meta = json.loads(meta_file.read_text(encoding="utf-8"))
                self.architecture = meta.get("architecture", "voxel_unet")
                self.num_points_per_block = int(meta.get("num_points", 2048))
                grid_size = int(meta.get("grid_size", 24))
            elif self.checkpoint_path and self.checkpoint_path.exists():
                import torch
                ckpt = torch.load(self.checkpoint_path, map_location="cpu", weights_only=False)
                self.architecture = ckpt.get("architecture", "voxel_unet")
                self.num_points_per_block = int(ckpt.get("config", {}).get("num_points", 2048))
                grid_size = int(ckpt.get("model_kwargs", {}).get("grid_size", 24))

            self.ort_session = OnnxInferenceSession(
                self.onnx_path,
                architecture=self.architecture,
                grid_size=grid_size,
                num_points=self.num_points_per_block,
            )
            self.device_label = self.ort_session.active_provider
            self.runtime_used = f"onnxruntime ({self.ort_session.active_provider})"
            return

        # 2. Fall back to PyTorch runtime
        if self.runtime in ("auto", "pytorch") and self.checkpoint_path and self.checkpoint_path.exists():
            import torch
            from app.ml.architectures.registry import build_model

            self.torch_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            ckpt = torch.load(self.checkpoint_path, map_location=self.torch_device, weights_only=False)
            self.architecture = ckpt.get("architecture", "pointnet2")
            cfg = ckpt.get("config", {})
            self.num_points_per_block = int(cfg.get("num_points", 2048))
            model_kwargs = ckpt.get("model_kwargs", {})
            self.model = build_model(
                self.architecture,
                num_classes=int(cfg.get("num_classes", NUM_CLASSES)),
                in_channels=int(cfg.get("in_channels", 7)),
                **model_kwargs,
            ).to(self.torch_device)
            self.model.load_state_dict(ckpt["model_state_dict"])
            self.model.eval()
            self.device_label = str(self.torch_device)
            self.runtime_used = f"pytorch ({self.torch_device})"

    def _geometric_baseline_predict(
        self, positions: np.ndarray, rgb: np.ndarray, intensity: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Coordinate-agnostic 3D LiDAR classifier using Grid DTM (HAG) + vectorized Voxel PCA."""
        from scipy.ndimage import (
            binary_dilation,
            distance_transform_edt,
            grey_opening,
            maximum_filter,
            median_filter,
            minimum_filter,
        )

        n = positions.shape[0]
        if n == 0:
            return np.zeros(0, dtype=np.uint8), np.zeros(0, dtype=np.float32)

        x = positions[:, 0].astype(np.float64)
        y = positions[:, 1].astype(np.float64)
        z = positions[:, 2].astype(np.float64)

        x_min, x_max = float(x.min()), float(x.max())
        y_min, y_max = float(y.min()), float(y.max())
        max_span = max(x_max - x_min, y_max - y_min, 10.0)
        cell = max(2.0, max_span / 512.0)

        nx = min(512, max(1, int(np.ceil((x_max - x_min) / cell)) + 1))
        ny = min(512, max(1, int(np.ceil((y_max - y_min) / cell)) + 1))
        gx = np.clip(np.floor((x - x_min) / cell).astype(np.int32), 0, nx - 1)
        gy = np.clip(np.floor((y - y_min) / cell).astype(np.int32), 0, ny - 1)

        # 1. Local Grid DTM (O(N))
        grid_min = np.full((nx, ny), np.inf, dtype=np.float64)
        grid_max = np.full((nx, ny), -np.inf, dtype=np.float64)
        np.minimum.at(grid_min, (gx, gy), z)
        np.maximum.at(grid_max, (gx, gy), z)

        occ = np.isfinite(grid_min)
        if np.any(occ):
            _, nearest_idx = distance_transform_edt(~occ, return_distances=True, return_indices=True)
            filled_min = grid_min[nearest_idx[0], nearest_idx[1]]
            dtm_grid = median_filter(grey_opening(filled_min, size=(3, 3)), size=3)
            cell_span_raw = np.where(occ, grid_max - grid_min, 0.0)
            local_step = maximum_filter(dtm_grid, size=3) - minimum_filter(dtm_grid, size=3)
        else:
            dtm_grid = np.zeros((nx, ny), dtype=np.float64)
            cell_span_raw = np.zeros((nx, ny), dtype=np.float64)
            local_step = np.zeros((nx, ny), dtype=np.float64)

        dtm_z = dtm_grid[gx, gy]
        hag = z - dtm_z
        pt_cell_span = cell_span_raw[gx, gy]

        # Color & radiometric cues
        r_f = rgb[:, 0].astype(np.float32)
        g_f = rgb[:, 1].astype(np.float32)
        b_f = rgb[:, 2].astype(np.float32)
        brightness = (r_f + g_f + b_f) / 3.0
        cmax = np.maximum(r_f, np.maximum(g_f, b_f))
        cmin = np.minimum(r_f, np.minimum(g_f, b_f))
        sat = (cmax - cmin) / np.maximum(cmax, 1.0)
        green_dom = (g_f > r_f + 10.0) & (g_f > b_f + 6.0)

        preds = np.ones(n, dtype=np.uint8)
        conf = np.full(n, 0.75, dtype=np.float32)

        # 2. Ground-level classification (HAG <= 0.30 m)
        is_low = hag <= 0.30
        road_seed = (
            is_low
            & (hag <= 0.17)
            & (pt_cell_span < 0.45)
            & (
                ((sat < 0.23) & (brightness < 138.0))
                | ((intensity > 0.72) & (hag <= 0.14))
            )
        )
        road_grid = np.zeros((nx, ny), dtype=bool)
        if np.any(road_seed):
            road_grid[gx[road_seed], gy[road_seed]] = True
        road_zone_grid = binary_dilation(road_grid, iterations=2)
        near_road = road_zone_grid[gx, gy]
        road_adj = binary_dilation(road_grid, iterations=1)[gx, gy]

        preds[road_seed] = 2
        conf[road_seed] = 0.87

        curb_mask = (
            is_low
            & (hag >= 0.025)
            & (hag <= 0.32)
            & road_adj
            & (~road_seed)
            & ((pt_cell_span >= 0.08) | (local_step[gx, gy] >= 0.06))
        )
        sw_mask = (
            is_low
            & (hag >= 0.08)
            & (hag <= 0.35)
            & near_road
            & (~road_seed)
            & (~curb_mask)
            & (sat < 0.22)
            & (brightness >= 115.0)
        )
        preds[sw_mask] = 4
        conf[sw_mask] = 0.82
        preds[curb_mask] = 3
        conf[curb_mask] = 0.85

        # 3. Vectorized 3D Voxel PCA for elevated points (HAG > 0.30 m)
        elev_idx = np.where(hag > 0.30)[0]
        if elev_idx.size > 0:
            ex = x[elev_idx]
            ey = y[elev_idx]
            ez = z[elev_idx]
            ehag = hag[elev_idx]
            egreen = green_dom[elev_idx]
            eint = intensity[elev_idx]
            enear_road = near_road[elev_idx]

            # Per-2D-cell max HAG so vehicles/signs aren't confused with tall poles/buildings
            col_max_hag = np.zeros((nx, ny), dtype=np.float64)
            np.maximum.at(col_max_hag, (gx[elev_idx], gy[elev_idx]), ehag)
            pt_col_max = col_max_hag[gx[elev_idx], gy[elev_idx]]

            vox = 1.0
            vx = np.floor((ex - x_min) / vox).astype(np.int64)
            vy = np.floor((ey - y_min) / vox).astype(np.int64)
            vz = np.floor((ez - float(ez.min())) / vox).astype(np.int64)
            keys = (vx << 40) | (vy << 20) | np.clip(vz, 0, (1 << 19) - 1)

            _, inv, v_counts = np.unique(keys, return_inverse=True, return_counts=True)
            m_vox = v_counts.shape[0]
            cnt_f = v_counts.astype(np.float64)

            mx = np.bincount(inv, weights=ex, minlength=m_vox) / cnt_f
            my = np.bincount(inv, weights=ey, minlength=m_vox) / cnt_f
            mz = np.bincount(inv, weights=ez, minlength=m_vox) / cnt_f

            dx = ex - mx[inv]
            dy = ey - my[inv]
            dz = ez - mz[inv]

            cov = np.zeros((m_vox, 3, 3), dtype=np.float64)
            denom = np.maximum(cnt_f, 1.0)
            cov[:, 0, 0] = np.bincount(inv, weights=dx * dx, minlength=m_vox) / denom
            cov[:, 1, 1] = np.bincount(inv, weights=dy * dy, minlength=m_vox) / denom
            cov[:, 2, 2] = np.bincount(inv, weights=dz * dz, minlength=m_vox) / denom
            cxy = np.bincount(inv, weights=dx * dy, minlength=m_vox) / denom
            cxz = np.bincount(inv, weights=dx * dz, minlength=m_vox) / denom
            cyz = np.bincount(inv, weights=dy * dz, minlength=m_vox) / denom
            cov[:, 0, 1] = cov[:, 1, 0] = cxy
            cov[:, 0, 2] = cov[:, 2, 0] = cxz
            cov[:, 1, 2] = cov[:, 2, 1] = cyz

            evals, evecs = np.linalg.eigh(cov)  # ascending: 0 <= 1 <= 2
            l1 = np.maximum(evals[:, 2], 1e-6)
            l2 = np.maximum(evals[:, 1], 0.0)
            l3 = np.maximum(evals[:, 0], 0.0)

            lin = (l1 - l2) / l1
            pla = (l2 - l3) / l1
            sca = l3 / l1
            axis_vert = np.abs(evecs[:, 2, 2])  # principal axis |z|
            norm_vert = np.abs(evecs[:, 2, 0])  # surface normal |z|

            p_cnt = v_counts[inv]
            p_lin = lin[inv]
            p_pla = pla[inv]
            p_sca = sca[inv]
            p_l2 = l2[inv]
            p_av = axis_vert[inv]
            p_nv = norm_vert[inv]

            # Default elevated points to Vegetation (prevents irregular tree crowns turning into Buildings)
            epreds = np.full(elev_idx.size, 6, dtype=np.uint8)
            econf = np.full(elev_idx.size, 0.74, dtype=np.float32)

            bldg_m = (
                (ehag >= 0.55)
                & (~egreen)
                & (p_cnt >= 10)
                & (p_pla >= 0.50)
                & (p_sca <= 0.15)
                & (((p_nv >= 0.65) & (ehag >= 2.0)) | (p_nv <= 0.32))
            )
            epreds[bldg_m] = 5
            econf[bldg_m] = 0.89

            veh_m = (
                (~bldg_m)
                & (~egreen)
                & enear_road
                & (pt_col_max <= 2.7)
                & (ehag <= 2.55)
                & (eint < 0.72)
            )
            epreds[veh_m] = 10
            econf[veh_m] = 0.84

            pole_m = (
                (~bldg_m)
                & (~egreen)
                & (ehag >= 0.45)
                & (pt_col_max >= 3.2)
                & (p_cnt >= 5)
                & (p_lin >= 0.55)
                & (p_av >= 0.82)
                & (p_l2 <= 0.12)
            )
            epreds[pole_m] = 7
            econf[pole_m] = 0.85

            wire_m = (
                (~bldg_m)
                & (~pole_m)
                & (~egreen)
                & (ehag >= 4.0)
                & (p_cnt >= 4)
                & (p_lin >= 0.68)
                & (p_av <= 0.38)
                & (p_l2 <= 0.08)
            )
            epreds[wire_m] = 8
            econf[wire_m] = 0.88

            sign_m = (
                (~bldg_m)
                & (~wire_m)
                & (ehag >= 0.5)
                & (ehag <= 4.0)
                & enear_road
                & (pt_col_max <= 4.2)
                & (eint > 0.72)
            )
            epreds[sign_m] = 9
            econf[sign_m] = 0.86

            preds[elev_idx] = epreds
            conf[elev_idx] = econf

        return preds, conf

    def _sliding_window_predict(
        self,
        positions: np.ndarray,
        rgb: np.ndarray,
        intensity: np.ndarray,
        on_progress: Optional[Callable[[float, str, float], None]] = None,
    ) -> Tuple[np.ndarray, np.ndarray, float]:
        """Run spatial sliding-window inference via ONNX Runtime or PyTorch."""
        n_total = positions.shape[0]
        prob_accum = np.zeros((n_total, NUM_CLASSES), dtype=np.float32)
        vote_counts = np.zeros(n_total, dtype=np.float32)

        x_min, x_max = float(positions[:, 0].min()), float(positions[:, 0].max())
        y_min, y_max = float(positions[:, 1].min()), float(positions[:, 1].max())
        block_size = 22.0
        half = block_size * 0.5
        stride = 14.0

        xs = np.arange(x_min + half * 0.5, x_max + stride * 0.5, stride)
        ys = np.arange(y_min + half * 0.5, y_max + stride * 0.5, stride)
        centers = [(float(cx), float(cy)) for cx in xs for cy in ys]
        if not centers:
            centers = [(float(positions[:, 0].mean()), float(positions[:, 1].mean()))]

        num_pts = self.num_points_per_block
        rng = np.random.default_rng(123)
        block_times_ms: List[float] = []

        torch_mod = None
        f_mod = None
        use_amp = False
        if self.ort_session is None and self.model is not None:
            import torch
            import torch.nn.functional as F
            torch_mod = torch
            f_mod = F
            use_amp = self.torch_device.type == "cuda"

        for b_idx, (cx, cy) in enumerate(centers):
            mask = (
                (positions[:, 0] >= cx - half)
                & (positions[:, 0] <= cx + half)
                & (positions[:, 1] >= cy - half)
                & (positions[:, 1] <= cy + half)
            )
            block_indices = np.where(mask)[0]
            if block_indices.size < 16:
                continue

            perm = rng.permutation(block_indices)
            n_chunks = max(1, int(np.ceil(perm.size / num_pts)))
            for ch in range(n_chunks):
                chunk_idx = perm[ch * num_pts : (ch + 1) * num_pts]
                if chunk_idx.size < num_pts:
                    pad = rng.choice(block_indices, size=num_pts - chunk_idx.size, replace=True)
                    sample_idx = np.concatenate([chunk_idx, pad])
                    valid_len = chunk_idx.size
                else:
                    sample_idx = chunk_idx
                    valid_len = num_pts

                b_xyz = positions[sample_idx].copy()
                b_xyz[:, 0] -= cx
                b_xyz[:, 1] -= cy
                b_xyz[:, 2] -= float(b_xyz[:, 2].min())

                xyz_norm = np.stack(
                    [
                        b_xyz[:, 0] / max(half, 1.0),
                        b_xyz[:, 1] / max(half, 1.0),
                        np.clip(b_xyz[:, 2] / 12.0, -1.0, 2.0),
                    ],
                    axis=1,
                )
                feats = build_point_features(xyz_norm, rgb[sample_idx], intensity[sample_idx])

                t0 = time.perf_counter()
                if self.ort_session is not None:
                    probs = self.ort_session.predict_block_probs(b_xyz, feats)
                else:
                    assert torch_mod is not None and f_mod is not None and self.model is not None
                    t_xyz = torch_mod.from_numpy(b_xyz).unsqueeze(0).to(self.torch_device)
                    t_feats = torch_mod.from_numpy(feats).unsqueeze(0).to(self.torch_device)
                    with torch_mod.no_grad():
                        with torch_mod.amp.autocast("cuda", enabled=use_amp):
                            logits = self.model(t_xyz, t_feats)
                        probs = f_mod.softmax(logits[0], dim=-1).cpu().numpy()
                block_times_ms.append((time.perf_counter() - t0) * 1000.0)

                real_idx = sample_idx[:valid_len]
                prob_accum[real_idx] += probs[:valid_len]
                vote_counts[real_idx] += 1.0

            if on_progress:
                frac = 0.15 + 0.55 * ((b_idx + 1) / len(centers))
                on_progress(frac, f"Block {b_idx + 1}/{len(centers)} [{self.runtime_used}]", cx)

        ms_per_block = round(float(np.mean(block_times_ms)), 2) if block_times_ms else 0.0

        uncovered = vote_counts == 0
        if np.any(uncovered):
            geo_p, geo_c = self._geometric_baseline_predict(positions[uncovered], rgb[uncovered], intensity[uncovered])
            preds = np.zeros(n_total, dtype=np.uint8)
            conf = np.zeros(n_total, dtype=np.float32)
            covered = ~uncovered
            if np.any(covered):
                avg_probs = prob_accum[covered] / vote_counts[covered, None]
                preds[covered] = avg_probs.argmax(axis=1).astype(np.uint8)
                conf[covered] = avg_probs.max(axis=1).astype(np.float32)
            preds[uncovered] = geo_p
            conf[uncovered] = geo_c
            return preds, conf, ms_per_block

        avg_probs = prob_accum / vote_counts[:, None]
        preds = avg_probs.argmax(axis=1).astype(np.uint8)
        conf = avg_probs.max(axis=1).astype(np.float32)
        return preds, conf, ms_per_block

    def predict(
        self,
        positions: np.ndarray,
        rgb: np.ndarray,
        intensity: np.ndarray,
        run_vectorization: bool = True,
        on_event: Optional[Callable[[float, str, Optional[str], Optional[float]], None]] = None,
    ) -> Dict:
        """Run full semantic inference + optional CAD vectorization."""
        t_start = time.time()
        x_min, x_max = float(positions[:, 0].min()), float(positions[:, 0].max())

        def emit(prog: float, stage: str, log: Optional[str] = None, scan_x: Optional[float] = None):
            if on_event:
                on_event(prog, stage, log, scan_x)

        emit(0.05, "Loading point buffers", f"Loaded {positions.shape[0]:,} points | runtime={self.runtime_used}", x_min)

        ms_per_block = 0.0
        if self.hf_model_config is not None:
            preds, conf, ms_per_block, self.runtime_used = run_hf_pointcloud_inference(
                positions=positions,
                rgb=rgb,
                intensity=intensity,
                hf_config=self.hf_model_config,
                on_event=on_event,
            )
        elif self.ort_session is not None or self.model is not None:
            emit(0.12, f"Running {self.architecture}", f"Executing sliding-window inference ({self.runtime_used})...", x_min)
            preds, conf, ms_per_block = self._sliding_window_predict(
                positions,
                rgb,
                intensity,
                on_progress=lambda p, s, sx: emit(p, s, None, sx),
            )
            emit(0.70, "Block inference complete", f"Avg forward latency: {ms_per_block:.2f} ms/block via {self.runtime_used}", x_max)
        else:
            emit(0.25, "Running geometric baseline classifier", "No neural checkpoint selected; running geometric+radiometric baseline...", x_min)
            for step in range(4):
                sx = x_min + (x_max - x_min) * ((step + 1) / 4.0)
                emit(0.25 + 0.10 * (step + 1), "Classifying corridor slice", None, sx)
                time.sleep(0.04)
            preds, conf = self._geometric_baseline_predict(positions, rgb, intensity)

        emit(0.72, "Semantic segmentation complete", f"Classified {positions.shape[0]:,} points across {len(np.unique(preds))} classes.", x_max)

        features: List[Dict] = []
        if run_vectorization:
            emit(0.78, "Vectorizing CAD features in parallel", "Running EP/FL/BC breaklines, poles/OBBs, wires, and building facades concurrently...", x_min + (x_max - x_min) * 0.5)
            features, vec_counts = run_cad_vectorization(positions, preds, intensity=intensity)
            emit(
                0.98,
                "Vectorization complete",
                f"Extracted {len(features)} CAD features ({vec_counts['curbs']} road/curb breaklines, {vec_counts['obbs']} OBBs, {vec_counts['wires']} wires, {vec_counts['buildings']} buildings).",
                x_max,
            )

        elapsed = round(time.time() - t_start, 2)
        unique, counts = np.unique(preds, return_counts=True)
        class_counts = {CLASS_NAMES[int(k)]: int(v) for k, v in zip(unique, counts) if int(k) < NUM_CLASSES}

        emit(1.0, "Completed", f"Inference pipeline finished in {elapsed}s ({self.runtime_used}).", x_max)
        return {
            "predictions": preds,
            "confidence": conf,
            "features": features,
            "class_counts": class_counts,
            "duration_sec": elapsed,
            "ms_per_block": ms_per_block,
            "runtime_used": self.runtime_used,
            "architecture": self.architecture,
        }


def run_cad_vectorization(
    positions: np.ndarray,
    preds: np.ndarray,
    intensity: Optional[np.ndarray] = None,
) -> Tuple[List[Dict], Dict[str, int]]:
    """Run all 4 CAD feature extractors concurrently and combine results in deterministic order."""
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=4) as pool:
        f_curbs = pool.submit(extract_curb_polylines, positions, preds, intensity)
        f_obbs = pool.submit(extract_object_obbs, positions, preds)
        f_wires = pool.submit(extract_wire_polylines, positions, preds)
        f_bldgs = pool.submit(extract_building_polygons, positions, preds)

        curbs = f_curbs.result()
        obbs = f_obbs.result()
        wires = f_wires.result()
        bldgs = f_bldgs.result()

    counts = {
        "curbs": len(curbs),
        "obbs": len(obbs),
        "wires": len(wires),
        "buildings": len(bldgs),
    }
    return curbs + obbs + wires + bldgs, counts

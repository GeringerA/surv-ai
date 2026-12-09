"""Lightweight ONNX Runtime inference session, PyTorch->ONNX exporter, and latency benchmarker."""

import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import onnx
import onnxruntime as ort

from app.core.classes import NUM_CLASSES
from app.ml.architectures.registry import build_model
from app.ml.architectures.voxel_unet import VoxelUNet3DOnnxWrapper, voxelize_block_numpy

_DLL_HANDLES: List = []
_DLLS_PREPARED = False


def _prepare_cuda_dlls() -> None:
    """Register PyTorch/NVIDIA CUDA DLL paths on Windows so ONNX Runtime CUDA EP loads smoothly."""
    global _DLLS_PREPARED
    if _DLLS_PREPARED:
        return
    _DLLS_PREPARED = True
    if hasattr(ort, "preload_dlls"):
        try:
            ort.preload_dlls()
        except Exception:
            pass
    if os.name == "nt":
        venv_site = Path(sys.prefix) / "Lib" / "site-packages"
        candidates = [venv_site / "torch" / "lib"]
        if (venv_site / "nvidia").exists():
            candidates.extend((venv_site / "nvidia").glob("*/bin"))
        path_parts = os.environ.get("PATH", "").split(os.pathsep)
        for d in candidates:
            if d.exists():
                s = str(d)
                if s not in path_parts:
                    path_parts.insert(0, s)
                if hasattr(os, "add_dll_directory"):
                    try:
                        _DLL_HANDLES.append(os.add_dll_directory(s))
                    except Exception:
                        pass
        os.environ["PATH"] = os.pathsep.join(path_parts)


def get_onnx_runtime_info() -> Dict:
    _prepare_cuda_dlls()
    return {"onnxruntime_version": ort.__version__, "available_providers": ort.get_available_providers()}


def _softmax_numpy(logits: np.ndarray) -> np.ndarray:
    exp = np.exp(logits - logits.max(axis=-1, keepdims=True))
    return (exp / np.maximum(exp.sum(axis=-1, keepdims=True), 1e-8)).astype(np.float32)


def _load_ckpt(checkpoint_path: Path, device_str: str = "cpu"):
    import torch
    ckpt = torch.load(checkpoint_path, map_location=device_str, weights_only=False)
    arch = ckpt.get("architecture", "voxel_unet")
    cfg, mk = ckpt.get("config", {}), ckpt.get("model_kwargs", {})
    model = build_model(
        arch, num_classes=int(cfg.get("num_classes", NUM_CLASSES)), in_channels=int(cfg.get("in_channels", 7)), **mk
    ).to(device_str)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, arch, int(cfg.get("in_channels", 7)), int(cfg.get("num_points", 2048)), int(mk.get("grid_size", 24))


def export_checkpoint_to_onnx(checkpoint_path: Path, onnx_path: Path) -> Dict:
    """Export a trained SURV.AI PyTorch checkpoint (.pt) into an optimized static-graph .onnx file."""
    import torch

    checkpoint_path, onnx_path = Path(checkpoint_path), Path(onnx_path)
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    model, arch, in_channels, num_points, grid_size = _load_ckpt(checkpoint_path, "cpu")

    if arch in ("voxel_unet", "sparse_unet"):
        export_mod = VoxelUNet3DOnnxWrapper(model).eval()
        inputs = (
            torch.randn(1, in_channels, grid_size, grid_size, grid_size, dtype=torch.float32),
            torch.randn(1, num_points, in_channels, dtype=torch.float32),
            torch.zeros(num_points, dtype=torch.long),
        )
        in_names = ["grid", "features", "linear_idx"]
        dyn_axes = {"features": {0: "batch", 1: "num_points"}, "linear_idx": {0: "num_points"}, "logits": {0: "batch", 1: "num_points"}}
    else:
        if hasattr(model, "set_onnx_export"):
            model.set_onnx_export(True)
        export_mod = model
        inputs = (torch.randn(1, num_points, 3, dtype=torch.float32), torch.randn(1, num_points, in_channels, dtype=torch.float32))
        in_names = ["xyz", "features"]
        dyn_axes = {"xyz": {0: "batch", 1: "num_points"}, "features": {0: "batch", 1: "num_points"}, "logits": {0: "batch", 1: "num_points"}}

    torch.onnx.export(
        export_mod, inputs, str(onnx_path), input_names=in_names, output_names=["logits"],
        dynamic_axes=dyn_axes, opset_version=17, do_constant_folding=True, dynamo=False,
    )
    onnx.checker.check_model(onnx.load(str(onnx_path)))
    meta = {
        "onnx_path": str(onnx_path), "file_size_mb": round(onnx_path.stat().st_size / (1024 * 1024), 3),
        "architecture": arch, "num_points": num_points, "grid_size": grid_size,
    }
    onnx_path.with_suffix(".onnx.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


class OnnxInferenceSession:
    """Zero-PyTorch ONNX Runtime inference wrapper for point cloud spatial blocks."""

    def __init__(self, onnx_path: Path, architecture: str, grid_size: int = 24, num_points: int = 2048):
        _prepare_cuda_dlls()
        self.onnx_path, self.architecture, self.grid_size, self.num_points = Path(onnx_path), architecture, grid_size, num_points
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        preferred = (["CUDAExecutionProvider"] if "CUDAExecutionProvider" in ort.get_available_providers() else []) + ["CPUExecutionProvider"]
        try:
            self.session = ort.InferenceSession(str(self.onnx_path), sess_options=opts, providers=preferred)
        except Exception:
            self.session = ort.InferenceSession(str(self.onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
        self.active_provider = self.session.get_providers()[0]

    def predict_block_probs(self, b_xyz: np.ndarray, feats: np.ndarray) -> np.ndarray:
        """Predict per-point softmax probabilities (N, num_classes) for a spatial block."""
        feats_in = feats[None, ...].astype(np.float32)
        if self.architecture in ("voxel_unet", "sparse_unet"):
            grid, linear_idx = voxelize_block_numpy(b_xyz, feats, grid_size=self.grid_size)
            feed = {"grid": grid, "features": feats_in, "linear_idx": linear_idx}
        else:
            feed = {"xyz": b_xyz[None, ...].astype(np.float32), "features": feats_in}
        return _softmax_numpy(self.session.run(["logits"], feed)[0][0])


def benchmark_checkpoint(checkpoint_path: Path, onnx_path: Optional[Path] = None, num_runs: int = 12) -> Dict:
    """Measure per-block latency in PyTorch vs ONNX Runtime on identical synthetic blocks."""
    import torch

    checkpoint_path = Path(checkpoint_path)
    onnx_path = onnx_path or checkpoint_path.with_suffix(".onnx")
    if not onnx_path.exists():
        export_checkpoint_to_onnx(checkpoint_path, onnx_path)

    device_str = "cuda" if torch.cuda.is_available() else "cpu"
    model, arch, in_channels, num_points, grid_size = _load_ckpt(checkpoint_path, device_str)
    rng = np.random.default_rng(7)
    b_xyz = rng.uniform(-10.0, 10.0, size=(num_points, 3)).astype(np.float32)
    feats = rng.uniform(0.0, 1.0, size=(num_points, in_channels)).astype(np.float32)
    t_xyz = torch.from_numpy(b_xyz).unsqueeze(0).to(device_str)
    t_feats = torch.from_numpy(feats).unsqueeze(0).to(device_str)

    def _time_fn(fn, sync_cuda: bool = False) -> float:
        for _ in range(3):
            fn()
        if sync_cuda:
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(num_runs):
            fn()
        if sync_cuda:
            torch.cuda.synchronize()
        return ((time.perf_counter() - t0) / num_runs) * 1000.0

    with torch.no_grad():
        pt_ms = _time_fn(lambda: model(t_xyz, t_feats), sync_cuda=(device_str == "cuda"))
    ort_sess = OnnxInferenceSession(onnx_path, architecture=arch, grid_size=grid_size, num_points=num_points)
    ort_ms = _time_fn(lambda: ort_sess.predict_block_probs(b_xyz, feats))

    return {
        "pytorch_ms": round(pt_ms, 2),
        "onnx_ms": round(ort_ms, 2),
        "speedup": round(pt_ms / max(ort_ms, 1e-4), 2),
        "onnx_provider": ort_sess.active_provider,
        "pytorch_device": device_str,
        "num_points": num_points,
        "onnx_size_mb": round(onnx_path.stat().st_size / (1024 * 1024), 3),
    }

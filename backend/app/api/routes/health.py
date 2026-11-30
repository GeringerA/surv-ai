"""Health check and GPU capability endpoint."""

import torch
from fastapi import APIRouter

from app.core.classes import CLASS_DEFINITIONS
from app.ml.inference.onnx_runtime import get_onnx_runtime_info

router = APIRouter(prefix="/api", tags=["health"])


@router.get("/health")
def health_check():
    cuda = torch.cuda.is_available()
    gpu_name = torch.cuda.get_device_name(0) if cuda else None
    ort_info = get_onnx_runtime_info()
    return {
        "status": "ok",
        "pytorch_version": torch.__version__,
        "cuda_available": cuda,
        "gpu_name": gpu_name,
        "device": "cuda" if cuda else "cpu",
        "onnxruntime_version": ort_info["onnxruntime_version"],
        "onnx_providers": ort_info["available_providers"],
        "classes": [
            {
                "id": c.id,
                "name": c.name,
                "shortcut": c.shortcut,
                "hex_color": c.hex_color,
                "cad_layer": c.cad_layer,
            }
            for c in CLASS_DEFINITIONS
        ],
    }

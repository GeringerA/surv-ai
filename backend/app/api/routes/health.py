"""Health check, system version/info, GPU capability, and W&B settings endpoints."""

from datetime import datetime, timezone
import importlib.metadata
import os
import platform
import subprocess
import sys
from typing import Any, Dict, Optional

import torch
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app.core.classes import CLASS_DEFINITIONS
from app.core.config import BACKEND_ROOT, settings
from app.core.database import get_db
from app.core.security import require_admin_routes
from app.ml.inference.onnx_runtime import get_onnx_runtime_info
from app.models.entities import Dataset, GeometricAnnotation, InferenceJob, PointCloud, Project, TrainedModel
from app.schemas.api import WandbSettingsUpdate
from app.services.wandb_tracker import get_wandb_status, save_wandb_settings

router = APIRouter(prefix="/api", tags=["health"])
_SERVER_STARTED_AT = datetime.now(timezone.utc).isoformat()
_PACKAGES = (
    ("onnxruntime", None), ("open3d", "open3d"), ("torch_pointcloud", "torch-pointcloud"),
    ("laspy", "laspy"), ("lazrs", "lazrs"), ("scipy", "scipy"),
    ("scikit_learn", "scikit-learn"), ("fastapi", "fastapi"), ("wandb", "wandb"),
)


def _pkg_version(name: str) -> Optional[str]:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _get_git_info() -> Dict[str, Any]:
    repo_root = BACKEND_ROOT.parent
    info: Dict[str, Any] = {
        "commit": "unknown", "branch": "unknown", "dirty": False,
        "uncommitted_count": 0, "last_commit_date": None, "last_commit_message": None,
    }
    if not (repo_root / ".git").exists():
        return info
    run = lambda args: (
        res.stdout.strip()
        if (res := subprocess.run(args, cwd=str(repo_root), capture_output=True, text=True, timeout=2.0, check=False)).returncode == 0
        else ""
    )
    try:
        sha, branch = run(["git", "rev-parse", "--short", "HEAD"]), run(["git", "rev-parse", "--abbrev-ref", "HEAD"])
        log_line, porcelain = run(["git", "log", "-1", "--format=%cI|%s"]), run(["git", "status", "--porcelain"])
        if sha:
            info["commit"] = sha
        if branch:
            info["branch"] = branch
        if "|" in log_line:
            info["last_commit_date"], info["last_commit_message"] = log_line.split("|", 1)
        dirty = [ln for ln in porcelain.splitlines() if ln.strip()]
        info["uncommitted_count"], info["dirty"] = len(dirty), len(dirty) > 0
    except Exception:
        pass
    return info


def _runtime_summary():
    cuda = torch.cuda.is_available()
    gpu_name = torch.cuda.get_device_name(0) if cuda else None
    ort = get_onnx_runtime_info()
    return cuda, gpu_name, ort


@router.get("/health")
def health_check():
    if settings.is_production:
        return {"status": "ok"}
    cuda, gpu_name, ort = _runtime_summary()
    return {
        "status": "ok",
        "app_version": settings.APP_VERSION,
        "git_commit": _get_git_info()["commit"],
        "pytorch_version": torch.__version__,
        "cuda_available": cuda,
        "gpu_name": gpu_name,
        "device": "cuda" if cuda else "cpu",
        "onnxruntime_version": ort["onnxruntime_version"],
        "onnx_providers": ort["available_providers"],
        "classes": [
            {"id": c.id, "name": c.name, "shortcut": c.shortcut, "hex_color": c.hex_color, "cad_layer": c.cad_layer}
            for c in CLASS_DEFINITIONS
        ],
    }


@router.get("/info", dependencies=[Depends(require_admin_routes)])
def system_info(db: Session = Depends(get_db)):
    cuda, gpu_name, ort = _runtime_summary()
    vram = round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 3), 2) if cuda else None
    all_models = db.query(TrainedModel).all()
    hf_count = sum(1 for m in all_models if (m.config or {}).get("source") == "huggingface")
    pkgs = {"torch": torch.__version__, "onnxruntime": ort["onnxruntime_version"]}
    pkgs.update({k: _pkg_version(dist) for k, dist in _PACKAGES if dist})
    return {
        "app_name": settings.APP_NAME,
        "app_version": settings.APP_VERSION,
        "server_started_at": _SERVER_STARTED_AT,
        "git": _get_git_info(),
        "hardware": {
            "device": "cuda" if cuda else "cpu", "cuda_available": cuda, "gpu_name": gpu_name, "gpu_vram_gb": vram,
            "cpu_count": os.cpu_count() or 1, "platform": platform.platform(), "python_version": sys.version.split()[0],
        },
        "packages": pkgs,
        "onnx_providers": ort["available_providers"],
        "workspace": {
            "projects": db.query(Project).count(), "point_clouds": db.query(PointCloud).count(),
            "datasets": db.query(Dataset).count(), "trained_models": len(all_models) - hf_count,
            "hf_models": hf_count, "inference_jobs": db.query(InferenceJob).count(),
            "annotations": db.query(GeometricAnnotation).count(),
        },
        "wandb": get_wandb_status(),
        "capabilities": {
            "gpu_halo_tiling": True, "open3d_3d_meshing": pkgs["open3d"] is not None,
            "survey_tin_meshing": True, "unsupervised_clustering": True,
            "transfer_learning": True, "wandb_tracking": pkgs["wandb"] is not None,
        },
    }


@router.get("/settings/wandb", dependencies=[Depends(require_admin_routes)])
def read_wandb_settings():
    return get_wandb_status()


@router.put("/settings/wandb", dependencies=[Depends(require_admin_routes)])
def update_wandb_settings(payload: WandbSettingsUpdate):
    try:
        return save_wandb_settings(
            api_key=payload.api_key, project=payload.project, entity=payload.entity,
            mode=payload.mode, clear_api_key=payload.clear_api_key,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

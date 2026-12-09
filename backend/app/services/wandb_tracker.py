"""Weights & Biases (W&B) settings store and training experiment logger."""

import importlib.metadata
import importlib.util
import json
import os
import threading
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from app.core.config import settings

_LOCK = threading.Lock()
_VALID_MODES = ("online", "offline", "disabled")
_cfg_path = lambda: settings.DATA_DIR / "wandb_config.json"


def _has_netrc() -> bool:
    for name in (".netrc", "_netrc"):
        try:
            if (p := Path.home() / name).exists() and "api.wandb.ai" in p.read_text(encoding="utf-8", errors="ignore"):
                return True
        except OSError:
            pass
    return False


def get_wandb_config() -> Dict[str, str]:
    """Return effective W&B configuration merged from runtime JSON and env settings."""
    cfg = {
        "api_key": (os.environ.get("WANDB_API_KEY") or settings.WANDB_API_KEY or "").strip(),
        "project": (os.environ.get("WANDB_PROJECT") or settings.WANDB_PROJECT or "survai-lidar").strip(),
        "entity": (os.environ.get("WANDB_ENTITY") or settings.WANDB_ENTITY or "").strip(),
        "mode": (os.environ.get("WANDB_MODE") or settings.WANDB_MODE or "online").strip().lower(),
    }
    with _LOCK:
        if _cfg_path().exists():
            try:
                saved = json.loads(_cfg_path().read_text(encoding="utf-8"))
                if isinstance(saved, dict):
                    for k in cfg:
                        if isinstance(saved.get(k), str) and saved[k].strip():
                            cfg[k] = saved[k].strip()
            except (OSError, json.JSONDecodeError):
                pass
    if cfg["mode"] not in _VALID_MODES:
        cfg["mode"] = "online"
    return cfg


def get_wandb_status() -> Dict[str, Any]:
    """Return non-secret W&B installation and connection status for the API/UI."""
    cfg, installed = get_wandb_config(), importlib.util.find_spec("wandb") is not None
    raw_key, netrc_ok = cfg["api_key"], _has_netrc()
    masked = (f"{'*' * max(4, len(raw_key) - 4)}{raw_key[-4:]}" if len(raw_key) > 4 else "****") if raw_key else ("~/.netrc" if netrc_ok else "")
    ver = None
    if installed:
        try:
            ver = importlib.metadata.version("wandb")
        except importlib.metadata.PackageNotFoundError:
            ver = "installed"
    return {
        "installed": installed, "version": ver, "has_api_key": bool(raw_key) or netrc_ok, "api_key_masked": masked,
        "project": cfg["project"] or "survai-lidar", "entity": cfg["entity"], "mode": cfg["mode"], "wandb_dir": str(settings.wandb_dir),
    }


def save_wandb_settings(api_key: Optional[str] = None, project: Optional[str] = None, entity: Optional[str] = None, mode: Optional[str] = None, clear_api_key: bool = False) -> Dict[str, Any]:
    """Persist W&B settings inside backend/data/wandb_config.json."""
    cur = get_wandb_config()
    if clear_api_key:
        cur["api_key"] = ""
        os.environ.pop("WANDB_API_KEY", None)
    elif api_key and api_key.strip():
        cur["api_key"] = os.environ["WANDB_API_KEY"] = api_key.strip()
    if project is not None:
        cur["project"] = project.strip() or "survai-lidar"
    if entity is not None:
        cur["entity"] = entity.strip()
    if mode is not None:
        if (m := mode.strip().lower()) not in _VALID_MODES:
            raise ValueError(f"W&B mode must be one of {_VALID_MODES}")
        cur["mode"] = m
    with _LOCK:
        _cfg_path().parent.mkdir(parents=True, exist_ok=True)
        _cfg_path().write_text(json.dumps(cur, indent=2), encoding="utf-8")
    return get_wandb_status()


class WandbRunLogger:
    """Safe wrapper around a wandb.Run lifecycle for PyTorch training runs."""

    def __init__(self, project: Optional[str] = None, entity: Optional[str] = None, run_name: Optional[str] = None, tags: Optional[List[str]] = None, mode: Optional[str] = None, config: Optional[Dict[str, Any]] = None, on_log: Optional[Callable[[str], None]] = None):
        self._run = self._wandb = None
        self._on_log, self.run_id, self.run_url, self.run_dir, self.project, self.effective_mode = on_log, None, None, None, "survai-lidar", "disabled"
        if importlib.util.find_spec("wandb") is None:
            return self._emit("W&B package is not installed; skipping experiment tracking.")

        stored = get_wandb_config()
        self.project = (project or stored["project"] or "survai-lidar").strip()
        eff_entity = (entity if entity is not None else stored["entity"]).strip() or None
        eff_mode = (mode or stored["mode"] or "online").strip().lower()
        eff_mode = eff_mode if eff_mode in _VALID_MODES else "online"
        if stored["api_key"]:
            os.environ["WANDB_API_KEY"] = stored["api_key"]
        if eff_mode == "online" and not (os.environ.get("WANDB_API_KEY") or _has_netrc()):
            eff_mode = "offline"
            self._emit("W&B: No API key configured; falling back to local offline run.")
        self.effective_mode = eff_mode
        if eff_mode == "disabled":
            return self._emit("W&B tracking mode is disabled.")

        settings.wandb_dir.mkdir(parents=True, exist_ok=True)
        try:
            import wandb
            self._wandb = wandb
            self._run = wandb.init(project=self.project, entity=eff_entity, name=run_name.strip() if run_name else None, tags=[t.strip() for t in (tags or []) if t.strip()] or None, config=config or {}, dir=str(settings.wandb_dir), mode=eff_mode, reinit="finish_previous")
            self.run_id, self.run_url, self.run_dir = getattr(self._run, "id", None), getattr(self._run, "url", None), getattr(self._run, "dir", None)
            self._emit(f"W&B tracking started [{eff_mode}] -> {self.run_url or self.run_dir or self.run_id}")
        except Exception as exc:
            self._run, self.effective_mode = None, "failed"
            self._emit(f"W&B init warning (continuing training): {exc}")

    def _emit(self, msg: str) -> None:
        if self._on_log:
            self._on_log(msg)

    def log_epoch(self, record: Dict[str, Any]) -> None:
        if self._run is None:
            return
        payload = {"epoch": record.get("epoch"), "train/loss": record.get("train_loss"), "val/loss": record.get("val_loss"), "val/acc": record.get("val_acc"), "val/miou": record.get("val_miou"), "lr": record.get("lr"), "epoch_duration_sec": record.get("duration_sec"), **{f"val/iou_{k.lower().replace(' ', '_')}": v for k, v in (record.get("per_class_iou") or {}).items()}}
        try:
            self._run.log({k: v for k, v in payload.items() if v is not None}, step=record.get("epoch"))
        except Exception as exc:
            self._emit(f"W&B epoch log warning: {exc}")

    def log_summary(self, summary: Dict[str, Any]) -> None:
        if self._run is not None:
            try:
                for k, v in summary.items():
                    if v is not None:
                        self._run.summary[k] = v
            except Exception as exc:
                self._emit(f"W&B summary warning: {exc}")

    def log_checkpoint_artifact(self, ckpt_path: Path, model_name: str, metadata: Optional[Dict[str, Any]] = None) -> None:
        if self._run is None or self._wandb is None or not ckpt_path.exists():
            return
        try:
            slug = "".join(c if c.isalnum() or c in "-_" else "_" for c in model_name.lower()).strip("_") or "survai_model"
            art = self._wandb.Artifact(name=slug, type="model", metadata=metadata or {})
            art.add_file(str(ckpt_path))
            self._run.log_artifact(art)
            self._emit(f"W&B logged checkpoint artifact: {slug}")
        except Exception as exc:
            self._emit(f"W&B artifact warning: {exc}")

    def finish(self) -> None:
        if self._run is not None:
            try:
                self._run.finish()
            except Exception:
                pass
            self._run = None

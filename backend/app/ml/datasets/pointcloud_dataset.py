"""PyTorch Dataset with spatial block cropping, class-balanced weights, and 3D augmentations."""

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

from app.core.classes import NUM_CLASSES

_DEFAULT_AUG: Dict[str, Any] = {
    "enabled": True, "rotate_z": True, "rot_deg": 180.0, "scale_range": 0.12, "flip_xy": True,
    "jitter_sigma": 0.018, "point_dropout": 0.10, "color_jitter": 0.12, "intensity_jitter": 0.10, "z_shift_sigma": 0.05,
}


@dataclass
class PointCloudSample:
    positions: np.ndarray
    rgb: np.ndarray
    intensity: np.ndarray
    labels: np.ndarray


def build_point_features(xyz_norm: np.ndarray, rgb: np.ndarray, intensity: np.ndarray) -> np.ndarray:
    """Build 7-channel feature matrix [x_norm, y_norm, z_norm, r, g, b, intensity]."""
    rgb_f = (rgb.astype(np.float32) / 255.0).clip(0.0, 1.0)
    inten_f = intensity.astype(np.float32).reshape(-1, 1).clip(0.0, 1.0)
    return np.concatenate([xyz_norm.astype(np.float32), rgb_f, inten_f], axis=1)


def normalize_block_features(
    xyz: np.ndarray, rgb: np.ndarray, intensity: np.ndarray, half: float
) -> np.ndarray:
    """Build normalized 7-channel block features from local block-centered XYZ."""
    scale_xy = max(half, 1.0)
    xyz_norm = np.stack([xyz[:, 0] / scale_xy, xyz[:, 1] / scale_xy, np.clip(xyz[:, 2] / 12.0, -1.0, 2.0)], axis=1)
    return build_point_features(xyz_norm, rgb, intensity)


class LabeledPointCloudDataset(Dataset):
    """Spatial-block point cloud dataset for semantic segmentation training/validation."""

    def __init__(
        self,
        clouds: List[PointCloudSample],
        num_points: int = 2048,
        block_size: float = 22.0,
        samples_per_epoch: int = 48,
        augment: bool = True,
        aug_config: Optional[Dict[str, Any]] = None,
        seed: int = 42,
    ):
        self.clouds = [c for c in clouds if c.positions.shape[0] > 0]
        self.num_points = num_points
        self.block_size = block_size
        self.samples_per_epoch = max(1, samples_per_epoch)
        cfg = aug_config or {}
        self.aug_config = {k: type(v)(cfg.get(k, v)) for k, v in _DEFAULT_AUG.items()}
        self.augment = bool(augment and self.aug_config["enabled"])
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return self.samples_per_epoch

    def compute_class_weights(self, num_classes: int = NUM_CLASSES) -> torch.Tensor:
        """Compute smoothed inverse-frequency weights across all loaded clouds."""
        counts = np.zeros(num_classes, dtype=np.float64)
        for c in self.clouds:
            u, cnt = np.unique(c.labels[c.labels < num_classes], return_counts=True)
            counts[u] += cnt
        freq = counts / (counts.sum() + 1e-6)
        weights = np.where(counts > 0, 1.0 / np.sqrt(freq + 0.01), 0.2)
        weights[0] = min(weights[0], 0.35)
        return torch.tensor(weights / np.maximum(weights.mean(), 1e-6), dtype=torch.float32)

    def _augment_block(
        self, xyz: np.ndarray, rgb: np.ndarray, intensity: np.ndarray, lbl: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        cfg = self.aug_config
        if cfg["point_dropout"] > 0.0 and xyz.shape[0] > 32:
            n_keep = max(16, int(round(xyz.shape[0] * (1.0 - float(self.rng.uniform(0.0, cfg["point_dropout"]))))))
            if n_keep < xyz.shape[0]:
                fill = self.rng.choice(self.rng.choice(xyz.shape[0], size=n_keep, replace=False), size=xyz.shape[0], replace=True)
                xyz, rgb, intensity, lbl = xyz[fill], rgb[fill], intensity[fill], lbl[fill]
        if cfg["rotate_z"] and cfg["rot_deg"] > 0.0:
            th = float(self.rng.uniform(-np.deg2rad(cfg["rot_deg"]), np.deg2rad(cfg["rot_deg"])))
            c, s = np.cos(th), np.sin(th)
            xyz = xyz @ np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
        if cfg["scale_range"] > 0.0:
            xyz = xyz * float(self.rng.uniform(max(0.5, 1.0 - cfg["scale_range"]), 1.0 + cfg["scale_range"]))
        if cfg["flip_xy"]:
            for ax in (0, 1):
                if self.rng.random() < 0.5:
                    xyz[:, ax] = -xyz[:, ax]
        if cfg["jitter_sigma"] > 0.0:
            xyz = xyz + self.rng.normal(0.0, cfg["jitter_sigma"], size=xyz.shape).astype(np.float32)
        if cfg["z_shift_sigma"] > 0.0:
            xyz[:, 2] += float(self.rng.normal(0.0, cfg["z_shift_sigma"]))
        if cfg["color_jitter"] > 0.0:
            cj = cfg["color_jitter"]
            gain = float(self.rng.uniform(max(0.4, 1.0 - cj), 1.0 + cj))
            ch_gain = self.rng.uniform(max(0.5, 1.0 - cj * 0.6), 1.0 + cj * 0.6, size=(1, 3)).astype(np.float32)
            rgb = np.clip(rgb.astype(np.float32) * gain * ch_gain, 0.0, 255.0).astype(np.uint8)
        if cfg["intensity_jitter"] > 0.0:
            ij = cfg["intensity_jitter"]
            intensity = np.clip(intensity.astype(np.float32) * float(self.rng.uniform(max(0.4, 1.0 - ij), 1.0 + ij)), 0.0, 1.0)
        return xyz, rgb, intensity, lbl

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        cloud = self.clouds[idx % len(self.clouds)]
        pos = cloud.positions
        rare_idx = np.where(cloud.labels >= 3)[0]
        anchor_i = int(self.rng.choice(rare_idx)) if (rare_idx.size > 0 and self.rng.random() < 0.6) else int(self.rng.integers(0, pos.shape[0]))
        cx, cy = pos[anchor_i, 0], pos[anchor_i, 1]
        half = self.block_size * 0.5
        block_indices = np.where((np.abs(pos[:, 0] - cx) <= half) & (np.abs(pos[:, 1] - cy) <= half))[0]
        if block_indices.size < 64:
            block_indices = np.arange(pos.shape[0])
        chosen = self.rng.choice(block_indices, size=self.num_points, replace=block_indices.size < self.num_points)
        b_xyz = pos[chosen].copy()
        b_xyz[:, 0] -= cx
        b_xyz[:, 1] -= cy
        b_xyz[:, 2] -= float(b_xyz[:, 2].min())
        b_rgb, b_int, b_lbl = cloud.rgb[chosen].copy(), cloud.intensity[chosen].copy(), cloud.labels[chosen].copy()
        if self.augment:
            b_xyz, b_rgb, b_int, b_lbl = self._augment_block(b_xyz, b_rgb, b_int, b_lbl)
        feats = normalize_block_features(b_xyz, b_rgb, b_int, half)
        b_lbl = np.where(b_lbl < NUM_CLASSES, b_lbl, 0).astype(np.int64)
        return torch.from_numpy(b_xyz.astype(np.float32)), torch.from_numpy(feats.astype(np.float32)), torch.from_numpy(b_lbl)

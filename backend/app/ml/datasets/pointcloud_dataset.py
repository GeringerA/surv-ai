"""PyTorch Dataset with spatial block cropping, class-balanced weights, and 3D augmentations."""

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

from app.core.classes import NUM_CLASSES


@dataclass
class PointCloudSample:
    positions: np.ndarray  # (N, 3) float32
    rgb: np.ndarray        # (N, 3) uint8
    intensity: np.ndarray  # (N,) float32
    labels: np.ndarray     # (N,) uint8


def build_point_features(
    xyz_norm: np.ndarray, rgb: np.ndarray, intensity: np.ndarray
) -> np.ndarray:
    """Build 7-channel feature matrix [x_norm, y_norm, z_norm, r, g, b, intensity]."""
    rgb_f = (rgb.astype(np.float32) / 255.0).clip(0.0, 1.0)
    inten_f = intensity.astype(np.float32).reshape(-1, 1).clip(0.0, 1.0)
    return np.concatenate([xyz_norm.astype(np.float32), rgb_f, inten_f], axis=1)


class LabeledPointCloudDataset(Dataset):
    """Spatial-block point cloud dataset for semantic segmentation training/validation."""

    def __init__(
        self,
        clouds: List[PointCloudSample],
        num_points: int = 2048,
        block_size: float = 22.0,
        samples_per_epoch: int = 48,
        augment: bool = True,
        seed: int = 42,
    ):
        self.clouds = [c for c in clouds if c.positions.shape[0] > 0]
        self.num_points = num_points
        self.block_size = block_size
        self.samples_per_epoch = max(1, samples_per_epoch)
        self.augment = augment
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return self.samples_per_epoch

    def compute_class_weights(self, num_classes: int = NUM_CLASSES) -> torch.Tensor:
        """Compute smoothed inverse-frequency weights across all loaded clouds."""
        counts = np.zeros(num_classes, dtype=np.float64)
        for c in self.clouds:
            valid = c.labels[c.labels < num_classes]
            u, cnt = np.unique(valid, return_counts=True)
            counts[u] += cnt
        total = counts.sum() + 1e-6
        freq = counts / total
        weights = np.where(counts > 0, 1.0 / np.sqrt(freq + 0.01), 0.2)
        # Down-weight class 0 (Unclassified) so labeled classes drive gradients
        weights[0] = min(weights[0], 0.35)
        weights = weights / np.maximum(weights.mean(), 1e-6)
        return torch.tensor(weights, dtype=torch.float32)

    def _augment_block(
        self, xyz: np.ndarray, rgb: np.ndarray, intensity: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        # Random Z rotation
        theta = float(self.rng.uniform(0.0, 2.0 * np.pi))
        c, s = np.cos(theta), np.sin(theta)
        rot = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
        xyz = xyz @ rot.T

        # Random scaling
        scale = float(self.rng.uniform(0.88, 1.12))
        xyz = xyz * scale

        # Random XY flip
        if self.rng.random() < 0.5:
            xyz[:, 0] = -xyz[:, 0]
        if self.rng.random() < 0.5:
            xyz[:, 1] = -xyz[:, 1]

        # Gaussian jitter
        xyz = xyz + self.rng.normal(0.0, 0.018, size=xyz.shape).astype(np.float32)

        # Slight brightness jitter
        rgb_j = rgb.astype(np.float32) * float(self.rng.uniform(0.9, 1.1))
        rgb = np.clip(rgb_j, 0.0, 255.0).astype(np.uint8)
        return xyz, rgb, intensity

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        cloud = self.clouds[idx % len(self.clouds)]
        pos = cloud.positions
        n_total = pos.shape[0]

        # Pick a seed point (bias 60% toward rare/non-ground classes so poles/wires/curbs appear)
        rare_idx = np.where(cloud.labels >= 3)[0]
        if rare_idx.size > 0 and self.rng.random() < 0.6:
            anchor_i = int(self.rng.choice(rare_idx))
        else:
            anchor_i = int(self.rng.integers(0, n_total))

        cx, cy = pos[anchor_i, 0], pos[anchor_i, 1]
        half = self.block_size * 0.5
        mask = (
            (pos[:, 0] >= cx - half)
            & (pos[:, 0] <= cx + half)
            & (pos[:, 1] >= cy - half)
            & (pos[:, 1] <= cy + half)
        )
        block_indices = np.where(mask)[0]
        if block_indices.size < 64:
            block_indices = np.arange(n_total)

        replace = block_indices.size < self.num_points
        chosen = self.rng.choice(block_indices, size=self.num_points, replace=replace)

        b_xyz = pos[chosen].copy()
        b_rgb = cloud.rgb[chosen].copy()
        b_int = cloud.intensity[chosen].copy()
        b_lbl = cloud.labels[chosen].copy()

        # Center XY around block centroid, keep Z relative to local ground min
        b_xyz[:, 0] -= cx
        b_xyz[:, 1] -= cy
        b_xyz[:, 2] -= float(b_xyz[:, 2].min())

        if self.augment:
            b_xyz, b_rgb, b_int = self._augment_block(b_xyz, b_rgb, b_int)

        # Normalized coordinates for feature channels
        xyz_norm = np.stack(
            [
                b_xyz[:, 0] / max(half, 1.0),
                b_xyz[:, 1] / max(half, 1.0),
                np.clip(b_xyz[:, 2] / 12.0, -1.0, 2.0),
            ],
            axis=1,
        )
        feats = build_point_features(xyz_norm, b_rgb, b_int)

        # Clamp out-of-range labels safely
        b_lbl = np.where(b_lbl < NUM_CLASSES, b_lbl, 0).astype(np.int64)
        return (
            torch.from_numpy(b_xyz.astype(np.float32)),
            torch.from_numpy(feats.astype(np.float32)),
            torch.from_numpy(b_lbl),
        )

"""3D Voxel U-Net CNN for large-scale volumetric + point-fused LiDAR segmentation."""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import MinkowskiEngine as ME  # type: ignore  # noqa: F401
    MINKOWSKI_AVAILABLE = True
except ImportError:
    MINKOWSKI_AVAILABLE = False


class ResidualBlock3D(nn.Module):
    """3D volumetric residual convolution block."""

    def __init__(self, channels: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv3d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm3d(channels),
            nn.GELU(),
            nn.Conv3d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm3d(channels),
        )
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.block(x))


def _conv_stage(in_c: int, out_c: int, stride: int = 1) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv3d(in_c, out_c, 3, stride=stride, padding=1, bias=False),
        nn.BatchNorm3d(out_c),
        nn.GELU(),
        ResidualBlock3D(out_c),
    )


class VoxelUNet3D(nn.Module):
    """Hybrid Volumetric 3D U-Net + Point-Level Residual Fusion network."""

    def __init__(self, num_classes: int = 11, in_channels: int = 7, grid_size: int = 24, base_channels: int = 24):
        super().__init__()
        self.num_classes = num_classes
        self.in_channels = in_channels
        self.grid_size = grid_size
        self.base_channels = base_channels
        c1, c2, c3 = base_channels, base_channels * 2, base_channels * 4

        self.stem = _conv_stage(in_channels, c1)
        self.down1 = _conv_stage(c1, c2, stride=2)
        self.down2 = _conv_stage(c2, c3, stride=2)
        self.up2 = nn.ConvTranspose3d(c3, c2, 2, stride=2)
        self.dec2 = _conv_stage(c2 * 2, c2)
        self.up1 = nn.ConvTranspose3d(c2, c1, 2, stride=2)
        self.dec1 = _conv_stage(c1 * 2, c1)

        self.point_branch = nn.Sequential(
            nn.Linear(in_channels, 64), nn.LayerNorm(64), nn.GELU(), nn.Linear(64, 64), nn.GELU(),
        )
        self.fusion = nn.Sequential(
            nn.Linear(c1 + 64, 128), nn.LayerNorm(128), nn.GELU(), nn.Dropout(0.25),
        )
        self.classifier = nn.Linear(128, num_classes)

    def _voxelize(self, xyz: torch.Tensor, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        b, n, _ = xyz.shape
        g, c = self.grid_size, features.shape[-1]
        b_min, b_max = xyz.amin(dim=1, keepdim=True), xyz.amax(dim=1, keepdim=True)
        coords = (((xyz - b_min) / (b_max - b_min).clamp(min=1e-4)) * (g - 1e-3)).long().clamp(0, g - 1)
        batch_idx = torch.arange(b, device=xyz.device).view(b, 1).expand(b, n)
        linear_idx = (batch_idx * (g ** 3) + coords[:, :, 0] * (g * g) + coords[:, :, 1] * g + coords[:, :, 2]).reshape(-1)

        voxel_sum = torch.zeros(b * g ** 3, c, device=xyz.device, dtype=features.dtype)
        voxel_cnt = torch.zeros(b * g ** 3, 1, device=xyz.device, dtype=features.dtype)
        voxel_sum.index_add_(0, linear_idx, features.reshape(b * n, c))
        voxel_cnt.index_add_(0, linear_idx, torch.ones(b * n, 1, device=xyz.device, dtype=features.dtype))
        grid = (voxel_sum / voxel_cnt.clamp(min=1.0)).view(b, g, g, g, c).permute(0, 4, 1, 2, 3).contiguous()
        return grid, linear_idx

    def _up_merge(self, up: nn.Module, dec: nn.Module, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        d = up(x)
        if d.shape[2:] != skip.shape[2:]:
            d = F.interpolate(d, size=skip.shape[2:], mode="trilinear", align_corners=False)
        return dec(torch.cat([d, skip], dim=1))

    def decode_grid(self, grid: torch.Tensor, features: torch.Tensor, linear_idx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        b, n, _ = features.shape
        g = self.grid_size
        e1 = self.stem(grid)
        e2 = self.down1(e1)
        d2 = self._up_merge(self.up2, self.dec2, self.down2(e2), e2)
        d1 = self._up_merge(self.up1, self.dec1, d2, e1)
        pt_voxel = d1.permute(0, 2, 3, 4, 1).contiguous().view(b * g ** 3, self.base_channels)[linear_idx].view(b, n, self.base_channels)
        fused = self.fusion(torch.cat([pt_voxel, self.point_branch(features)], dim=-1))
        return self.classifier(fused), fused

    def forward(self, xyz: torch.Tensor, features: torch.Tensor, return_embeddings: bool = False):
        grid, linear_idx = self._voxelize(xyz, features)
        logits, fused = self.decode_grid(grid, features, linear_idx)
        return (logits, fused) if return_embeddings else logits


def voxelize_block_numpy(xyz: np.ndarray, features: np.ndarray, grid_size: int = 24) -> tuple[np.ndarray, np.ndarray]:
    """Pure-NumPy block voxelization returning (grid (1, C, G, G, G), linear_idx (N,)) for ONNX."""
    g, c = grid_size, features.shape[1]
    b_min, b_max = xyz.min(axis=0, keepdims=True), xyz.max(axis=0, keepdims=True)
    coords = np.clip((((xyz - b_min) / np.maximum(b_max - b_min, 1e-4)) * (g - 1e-3)).astype(np.int64), 0, g - 1)
    linear_idx = coords[:, 0] * (g * g) + coords[:, 1] * g + coords[:, 2]

    voxel_sum = np.zeros((g ** 3, c), dtype=np.float32)
    voxel_cnt = np.zeros(g ** 3, dtype=np.float32)
    np.add.at(voxel_sum, linear_idx, features.astype(np.float32))
    np.add.at(voxel_cnt, linear_idx, 1.0)
    grid = (voxel_sum / np.maximum(voxel_cnt[:, None], 1.0)).reshape(g, g, g, c).transpose(3, 0, 1, 2)[None, ...].astype(np.float32)
    return np.ascontiguousarray(grid), np.ascontiguousarray(linear_idx.astype(np.int64))


class VoxelUNet3DOnnxWrapper(nn.Module):
    """Static-graph ONNX wrapper for VoxelUNet3D taking pre-voxelized grid & linear indices."""

    def __init__(self, core: VoxelUNet3D):
        super().__init__()
        self.core = core

    def forward(self, grid: torch.Tensor, features: torch.Tensor, linear_idx: torch.Tensor) -> torch.Tensor:
        return self.core.decode_grid(grid, features, linear_idx)[0]

"""3D Voxel U-Net CNN for large-scale volumetric + point-fused LiDAR segmentation.

Uses pure PyTorch 3D convolutions on dynamically voxelized point blocks with a
per-point residual fusion head, plus an optional MinkowskiEngine availability hook
for sparse multi-GPU cluster scaling.
"""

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
            nn.Conv3d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm3d(channels),
            nn.GELU(),
            nn.Conv3d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm3d(channels),
        )
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.block(x))


class VoxelUNet3D(nn.Module):
    """Hybrid Volumetric 3D U-Net + Point-Level Residual Fusion network."""

    def __init__(
        self,
        num_classes: int = 11,
        in_channels: int = 7,
        grid_size: int = 24,
        base_channels: int = 24,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.in_channels = in_channels
        self.grid_size = grid_size
        self.base_channels = base_channels

        c1 = base_channels
        c2 = base_channels * 2
        c3 = base_channels * 4

        # Voxel stem
        self.stem = nn.Sequential(
            nn.Conv3d(in_channels, c1, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm3d(c1),
            nn.GELU(),
            ResidualBlock3D(c1),
        )
        # Encoder
        self.down1 = nn.Sequential(
            nn.Conv3d(c1, c2, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm3d(c2),
            nn.GELU(),
            ResidualBlock3D(c2),
        )
        self.down2 = nn.Sequential(
            nn.Conv3d(c2, c3, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm3d(c3),
            nn.GELU(),
            ResidualBlock3D(c3),
        )
        # Decoder
        self.up2 = nn.ConvTranspose3d(c3, c2, kernel_size=2, stride=2)
        self.dec2 = nn.Sequential(
            nn.Conv3d(c2 * 2, c2, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm3d(c2),
            nn.GELU(),
            ResidualBlock3D(c2),
        )
        self.up1 = nn.ConvTranspose3d(c2, c1, kernel_size=2, stride=2)
        self.dec1 = nn.Sequential(
            nn.Conv3d(c1 * 2, c1, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm3d(c1),
            nn.GELU(),
            ResidualBlock3D(c1),
        )

        # Fine-grained per-point MLP branch to preserve thin curbs and overhead wires
        self.point_branch = nn.Sequential(
            nn.Linear(in_channels, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Linear(64, 64),
            nn.GELU(),
        )

        # Fused per-point embedding + classification head
        self.fusion = nn.Sequential(
            nn.Linear(c1 + 64, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.25),
        )
        self.classifier = nn.Linear(128, num_classes)

    def _voxelize(
        self, xyz: torch.Tensor, features: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Scatter per-point features into a dense (B, C, G, G, G) voxel grid."""
        b, n, _ = xyz.shape
        g = self.grid_size
        c = features.shape[-1]

        b_min = xyz.amin(dim=1, keepdim=True)
        b_max = xyz.amax(dim=1, keepdim=True)
        span = (b_max - b_min).clamp(min=1e-4)
        norm_xyz = (xyz - b_min) / span  # [0, 1]
        coords = (norm_xyz * (g - 1e-3)).long().clamp(0, g - 1)  # (B, N, 3)

        batch_idx = torch.arange(b, device=xyz.device).view(b, 1).expand(b, n)
        linear_idx = (
            batch_idx * (g * g * g)
            + coords[:, :, 0] * (g * g)
            + coords[:, :, 1] * g
            + coords[:, :, 2]
        ).reshape(-1)  # (B*N,)

        flat_feats = features.reshape(b * n, c)
        voxel_sum = torch.zeros(b * g * g * g, c, device=xyz.device, dtype=features.dtype)
        voxel_cnt = torch.zeros(b * g * g * g, 1, device=xyz.device, dtype=features.dtype)

        voxel_sum.index_add_(0, linear_idx, flat_feats)
        ones = torch.ones(b * n, 1, device=xyz.device, dtype=features.dtype)
        voxel_cnt.index_add_(0, linear_idx, ones)

        voxel_mean = voxel_sum / voxel_cnt.clamp(min=1.0)
        grid = voxel_mean.view(b, g, g, g, c).permute(0, 4, 1, 2, 3).contiguous()
        return grid, linear_idx

    def forward(
        self, xyz: torch.Tensor, features: torch.Tensor, return_embeddings: bool = False
    ):
        b, n, _ = xyz.shape
        g = self.grid_size

        grid, linear_idx = self._voxelize(xyz, features)

        e1 = self.stem(grid)
        e2 = self.down1(e1)
        e3 = self.down2(e2)

        d2 = self.up2(e3)
        if d2.shape[2:] != e2.shape[2:]:
            d2 = F.interpolate(d2, size=e2.shape[2:], mode="trilinear", align_corners=False)
        d2 = self.dec2(torch.cat([d2, e2], dim=1))

        d1 = self.up1(d2)
        if d1.shape[2:] != e1.shape[2:]:
            d1 = F.interpolate(d1, size=e1.shape[2:], mode="trilinear", align_corners=False)
        d1 = self.dec1(torch.cat([d1, e1], dim=1))  # (B, c1, G, G, G)

        # Gather voxel features back to points
        d1_flat = d1.permute(0, 2, 3, 4, 1).contiguous().view(b * g * g * g, self.base_channels)
        pt_voxel_feats = d1_flat[linear_idx].view(b, n, self.base_channels)

        pt_local_feats = self.point_branch(features)
        fused = self.fusion(torch.cat([pt_voxel_feats, pt_local_feats], dim=-1))
        logits = self.classifier(fused)

        if return_embeddings:
            return logits, fused
        return logits


def voxelize_block_numpy(
    xyz: np.ndarray, features: np.ndarray, grid_size: int = 24
) -> tuple[np.ndarray, np.ndarray]:
    """Pure-NumPy block voxelization returning (grid (1, C, G, G, G), linear_idx (N,)) for ONNX."""
    n, c = features.shape
    g = grid_size

    b_min = xyz.min(axis=0, keepdims=True)
    b_max = xyz.max(axis=0, keepdims=True)
    span = np.maximum(b_max - b_min, 1e-4)
    norm_xyz = (xyz - b_min) / span
    coords = np.clip((norm_xyz * (g - 1e-3)).astype(np.int64), 0, g - 1)
    linear_idx = coords[:, 0] * (g * g) + coords[:, 1] * g + coords[:, 2]

    voxel_sum = np.zeros((g * g * g, c), dtype=np.float32)
    voxel_cnt = np.zeros(g * g * g, dtype=np.float32)
    np.add.at(voxel_sum, linear_idx, features.astype(np.float32))
    np.add.at(voxel_cnt, linear_idx, 1.0)

    voxel_mean = voxel_sum / np.maximum(voxel_cnt[:, None], 1.0)
    grid = voxel_mean.reshape(g, g, g, c).transpose(3, 0, 1, 2)[None, ...].astype(np.float32)
    return np.ascontiguousarray(grid), np.ascontiguousarray(linear_idx.astype(np.int64))


class VoxelUNet3DOnnxWrapper(nn.Module):
    """Static-graph ONNX wrapper for VoxelUNet3D taking pre-voxelized grid & linear indices."""

    def __init__(self, core: VoxelUNet3D):
        super().__init__()
        self.core = core

    def forward(
        self, grid: torch.Tensor, features: torch.Tensor, linear_idx: torch.Tensor
    ) -> torch.Tensor:
        b, n, _ = features.shape
        g = self.core.grid_size

        e1 = self.core.stem(grid)
        e2 = self.core.down1(e1)
        e3 = self.core.down2(e2)

        d2 = self.core.up2(e3)
        if d2.shape[2:] != e2.shape[2:]:
            d2 = F.interpolate(d2, size=e2.shape[2:], mode="trilinear", align_corners=False)
        d2 = self.core.dec2(torch.cat([d2, e2], dim=1))

        d1 = self.core.up1(d2)
        if d1.shape[2:] != e1.shape[2:]:
            d1 = F.interpolate(d1, size=e1.shape[2:], mode="trilinear", align_corners=False)
        d1 = self.core.dec1(torch.cat([d1, e1], dim=1))

        d1_flat = d1.permute(0, 2, 3, 4, 1).contiguous().view(b * g * g * g, self.core.base_channels)
        pt_voxel_feats = d1_flat[linear_idx].view(b, n, self.core.base_channels)

        pt_local_feats = self.core.point_branch(features)
        fused = self.core.fusion(torch.cat([pt_voxel_feats, pt_local_feats], dim=-1))
        return self.core.classifier(fused)

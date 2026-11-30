"""Pure PyTorch PointNet++ architecture for semantic segmentation and feature embeddings."""

from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def square_distance(src: torch.Tensor, dst: torch.Tensor) -> torch.Tensor:
    """Compute pairwise squared Euclidean distance: src (B, N, 3), dst (B, M, 3) -> (B, N, M)."""
    b, n, _ = src.shape
    _, m, _ = dst.shape
    dist = -2.0 * torch.matmul(src, dst.permute(0, 2, 1))
    dist += torch.sum(src ** 2, dim=-1).view(b, n, 1)
    dist += torch.sum(dst ** 2, dim=-1).view(b, 1, m)
    return torch.clamp(dist, min=0.0)


def index_points(points: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """Gather points by index tensor idx of shape (B, S) or (B, S, K)."""
    device = points.device
    b = points.shape[0]
    view_shape = list(idx.shape)
    view_shape[1:] = [1] * (len(view_shape) - 1)
    repeat_shape = list(idx.shape)
    repeat_shape[0] = 1
    batch_indices = torch.arange(b, dtype=torch.long, device=device).view(view_shape).repeat(repeat_shape)
    return points[batch_indices, idx, :]


def farthest_point_sample(xyz: torch.Tensor, npoint: int) -> torch.Tensor:
    """Iterative Farthest Point Sampling returning indices of shape (B, npoint)."""
    device = xyz.device
    b, n, _ = xyz.shape
    npoint = min(npoint, n)
    centroids = torch.zeros(b, npoint, dtype=torch.long, device=device)
    distance = torch.ones(b, n, device=device) * 1e10
    farthest = torch.randint(0, n, (b,), dtype=torch.long, device=device)
    batch_indices = torch.arange(b, dtype=torch.long, device=device)
    for i in range(npoint):
        centroids[:, i] = farthest
        centroid = xyz[batch_indices, farthest, :].view(b, 1, 3)
        dist = torch.sum((xyz - centroid) ** 2, dim=-1)
        mask = dist < distance
        distance[mask] = dist[mask]
        farthest = torch.max(distance, dim=-1)[1]
    return centroids


def query_ball_point(radius: float, nsample: int, xyz: torch.Tensor, new_xyz: torch.Tensor) -> torch.Tensor:
    """Ball query grouping returning neighbor indices (B, S, nsample)."""
    device = xyz.device
    b, n, _ = xyz.shape
    _, s, _ = new_xyz.shape
    nsample = min(nsample, n)
    sqrdists = square_distance(new_xyz, xyz)  # (B, S, N)
    # Sort closest points within radius; fall back to nearest neighbor if fewer than nsample in ball
    group_dist, group_idx = torch.topk(sqrdists, k=nsample, dim=-1, largest=False, sorted=True)
    first_idx = group_idx[:, :, 0:1].expand(-1, -1, nsample)
    outside = group_dist > (radius ** 2)
    group_idx = torch.where(outside, first_idx, group_idx)
    return group_idx


class SetAbstraction(nn.Module):
    """PointNet++ Set Abstraction layer with ball query local MLP aggregation."""

    def __init__(self, npoint: int, radius: float, nsample: int, in_channel: int, mlp: List[int]):
        super().__init__()
        self.npoint = npoint
        self.radius = radius
        self.nsample = nsample
        self.onnx_export = False
        self.mlp_convs = nn.ModuleList()
        self.mlp_bns = nn.ModuleList()
        last_channel = in_channel + 3
        for out_channel in mlp:
            self.mlp_convs.append(nn.Conv2d(last_channel, out_channel, 1))
            self.mlp_bns.append(nn.BatchNorm2d(out_channel))
            last_channel = out_channel

    def forward(
        self, xyz: torch.Tensor, points: Optional[torch.Tensor]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        b, n, _ = xyz.shape
        eff_npoint = min(self.npoint, n)
        if self.onnx_export:
            fps_idx = torch.linspace(0, n - 1, eff_npoint, device=xyz.device).long().unsqueeze(0).expand(b, -1)
        else:
            fps_idx = farthest_point_sample(xyz, eff_npoint)
        new_xyz = index_points(xyz, fps_idx)
        idx = query_ball_point(self.radius, self.nsample, xyz, new_xyz)
        grouped_xyz = index_points(xyz, idx) - new_xyz.unsqueeze(2)

        if points is not None:
            grouped_points = index_points(points, idx)
            new_points = torch.cat([grouped_xyz, grouped_points], dim=-1)
        else:
            new_points = grouped_xyz

        # (B, S, K, C) -> (B, C, K, S)
        new_points = new_points.permute(0, 3, 2, 1).contiguous()
        for conv, bn in zip(self.mlp_convs, self.mlp_bns):
            new_points = F.relu(bn(conv(new_points)), inplace=True)

        # Max-pool over local neighborhood K -> (B, C_out, S) -> (B, S, C_out)
        new_points = torch.max(new_points, dim=2)[0].transpose(1, 2).contiguous()
        return new_xyz, new_points


class FeaturePropagation(nn.Module):
    """PointNet++ Feature Propagation layer via inverse-distance 3-NN interpolation."""

    def __init__(self, in_channel: int, mlp: List[int]):
        super().__init__()
        self.mlp_convs = nn.ModuleList()
        self.mlp_bns = nn.ModuleList()
        last_channel = in_channel
        for out_channel in mlp:
            self.mlp_convs.append(nn.Conv1d(last_channel, out_channel, 1))
            self.mlp_bns.append(nn.BatchNorm1d(out_channel))
            last_channel = out_channel

    def forward(
        self,
        xyz1: torch.Tensor,
        xyz2: torch.Tensor,
        points1: Optional[torch.Tensor],
        points2: torch.Tensor,
    ) -> torch.Tensor:
        b, n, _ = xyz1.shape
        _, s, _ = xyz2.shape
        if s == 1:
            interpolated = points2.repeat(1, n, 1)
        else:
            k = min(3, s)
            dists = square_distance(xyz1, xyz2)
            dists, idx = torch.topk(dists, k=k, dim=-1, largest=False, sorted=True)
            dist_recip = 1.0 / (dists + 1e-8)
            norm = torch.sum(dist_recip, dim=-1, keepdim=True)
            weight = dist_recip / norm
            interpolated = torch.sum(index_points(points2, idx) * weight.unsqueeze(-1), dim=2)

        if points1 is not None:
            new_points = torch.cat([points1, interpolated], dim=-1)
        else:
            new_points = interpolated

        new_points = new_points.transpose(1, 2).contiguous()  # (B, C, N)
        for conv, bn in zip(self.mlp_convs, self.mlp_bns):
            new_points = F.relu(bn(conv(new_points)), inplace=True)
        return new_points.transpose(1, 2).contiguous()


class PointNet2SemanticSeg(nn.Module):
    """Hierarchical PointNet++ encoder-decoder for per-point LiDAR classification."""

    def __init__(self, num_classes: int = 11, in_channels: int = 7, width_mult: float = 1.0):
        super().__init__()
        self.num_classes = num_classes
        self.in_channels = in_channels

        c1 = max(16, int(64 * width_mult))
        c2 = max(32, int(128 * width_mult))
        c3 = max(64, int(256 * width_mult))
        c4 = max(128, int(512 * width_mult))

        self.sa1 = SetAbstraction(npoint=1024, radius=1.2, nsample=24, in_channel=in_channels, mlp=[c1 // 2, c1 // 2, c1])
        self.sa2 = SetAbstraction(npoint=256, radius=2.6, nsample=24, in_channel=c1, mlp=[c1, c1, c2])
        self.sa3 = SetAbstraction(npoint=64, radius=5.2, nsample=16, in_channel=c2, mlp=[c2, c2, c3])
        self.sa4 = SetAbstraction(npoint=16, radius=10.5, nsample=16, in_channel=c3, mlp=[c3, c3, c4])

        self.fp4 = FeaturePropagation(in_channel=c4 + c3, mlp=[c3, c3])
        self.fp3 = FeaturePropagation(in_channel=c3 + c2, mlp=[c3, c2])
        self.fp2 = FeaturePropagation(in_channel=c2 + c1, mlp=[c2, c1])
        self.fp1 = FeaturePropagation(in_channel=c1 + in_channels, mlp=[128, 128, 128])

        self.head = nn.Sequential(
            nn.Conv1d(128, 128, 1),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Conv1d(128, num_classes, 1),
        )

    def set_onnx_export(self, enabled: bool = True) -> None:
        """Toggle ONNX-traceable strided sampling in SetAbstraction layers."""
        for layer in (self.sa1, self.sa2, self.sa3, self.sa4):
            layer.onnx_export = enabled

    def forward(
        self, xyz: torch.Tensor, features: torch.Tensor, return_embeddings: bool = False
    ):
        """Run forward pass.

        Args:
            xyz: (B, N, 3) normalized local coordinates
            features: (B, N, in_channels) per-point feature vector
        Returns:
            logits: (B, N, num_classes)
            embeddings (optional): (B, N, 128)
        """
        l1_xyz, l1_points = self.sa1(xyz, features)
        l2_xyz, l2_points = self.sa2(l1_xyz, l1_points)
        l3_xyz, l3_points = self.sa3(l2_xyz, l2_points)
        l4_xyz, l4_points = self.sa4(l3_xyz, l3_points)

        l3_points = self.fp4(l3_xyz, l4_xyz, l3_points, l4_points)
        l2_points = self.fp3(l2_xyz, l3_xyz, l2_points, l3_points)
        l1_points = self.fp2(l1_xyz, l2_xyz, l1_points, l2_points)
        l0_points = self.fp1(xyz, l1_xyz, features, l1_points)  # (B, N, 128)

        logits = self.head(l0_points.transpose(1, 2).contiguous()).transpose(1, 2).contiguous()
        if return_embeddings:
            return logits, l0_points
        return logits

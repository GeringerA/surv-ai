"""Pure PyTorch PointNet++ architecture for semantic segmentation and feature embeddings."""

from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def square_distance(src: torch.Tensor, dst: torch.Tensor) -> torch.Tensor:
    """Compute pairwise squared Euclidean distance: src (B, N, 3), dst (B, M, 3) -> (B, N, M)."""
    dist = -2.0 * torch.matmul(src, dst.permute(0, 2, 1))
    dist = dist + (src ** 2).sum(dim=-1, keepdim=True) + (dst ** 2).sum(dim=-1).unsqueeze(1)
    return torch.clamp(dist, min=0.0)


def index_points(points: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """Gather points by index tensor idx of shape (B, S) or (B, S, K)."""
    b = points.shape[0]
    view_shape = [b] + [1] * (idx.ndim - 1)
    repeat_shape = [1] + list(idx.shape[1:])
    batch_indices = torch.arange(b, dtype=torch.long, device=points.device).view(view_shape).repeat(repeat_shape)
    return points[batch_indices, idx, :]


def farthest_point_sample(xyz: torch.Tensor, npoint: int) -> torch.Tensor:
    """Iterative Farthest Point Sampling returning indices of shape (B, npoint)."""
    device = xyz.device
    b, n, _ = xyz.shape
    npoint = min(npoint, n)
    centroids = torch.zeros(b, npoint, dtype=torch.long, device=device)
    distance = torch.full((b, n), 1e10, device=device)
    farthest = torch.randint(0, n, (b,), dtype=torch.long, device=device)
    batch_indices = torch.arange(b, dtype=torch.long, device=device)
    for i in range(npoint):
        centroids[:, i] = farthest
        dist = ((xyz - xyz[batch_indices, farthest, :].view(b, 1, 3)) ** 2).sum(dim=-1)
        distance = torch.minimum(distance, dist)
        farthest = distance.argmax(dim=-1)
    return centroids


def query_ball_point(radius: float, nsample: int, xyz: torch.Tensor, new_xyz: torch.Tensor) -> torch.Tensor:
    """Ball query grouping returning neighbor indices (B, S, nsample)."""
    nsample = min(nsample, xyz.shape[1])
    group_dist, group_idx = torch.topk(square_distance(new_xyz, xyz), k=nsample, dim=-1, largest=False, sorted=True)
    return torch.where(group_dist > (radius ** 2), group_idx[:, :, 0:1].expand(-1, -1, nsample), group_idx)


def _make_mlp(in_ch: int, mlp: List[int], conv_cls, bn_cls) -> Tuple[nn.ModuleList, nn.ModuleList]:
    convs, bns = nn.ModuleList(), nn.ModuleList()
    last = in_ch
    for out_ch in mlp:
        convs.append(conv_cls(last, out_ch, 1))
        bns.append(bn_cls(out_ch))
        last = out_ch
    return convs, bns


class SetAbstraction(nn.Module):
    """PointNet++ Set Abstraction layer with ball query local MLP aggregation."""

    def __init__(self, npoint: int, radius: float, nsample: int, in_channel: int, mlp: List[int]):
        super().__init__()
        self.npoint, self.radius, self.nsample, self.onnx_export = npoint, radius, nsample, False
        self.mlp_convs, self.mlp_bns = _make_mlp(in_channel + 3, mlp, nn.Conv2d, nn.BatchNorm2d)

    def forward(self, xyz: torch.Tensor, points: Optional[torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        b, n, _ = xyz.shape
        eff_npoint = min(self.npoint, n)
        if self.onnx_export:
            fps_idx = torch.linspace(0, n - 1, eff_npoint, device=xyz.device).long().unsqueeze(0).expand(b, -1)
        else:
            fps_idx = farthest_point_sample(xyz, eff_npoint)
        new_xyz = index_points(xyz, fps_idx)
        idx = query_ball_point(self.radius, self.nsample, xyz, new_xyz)
        grouped_xyz = index_points(xyz, idx) - new_xyz.unsqueeze(2)
        new_points = torch.cat([grouped_xyz, index_points(points, idx)], dim=-1) if points is not None else grouped_xyz
        new_points = new_points.permute(0, 3, 2, 1).contiguous()
        for conv, bn in zip(self.mlp_convs, self.mlp_bns):
            new_points = F.relu(bn(conv(new_points)), inplace=True)
        return new_xyz, new_points.max(dim=2)[0].transpose(1, 2).contiguous()


class FeaturePropagation(nn.Module):
    """PointNet++ Feature Propagation layer via inverse-distance 3-NN interpolation."""

    def __init__(self, in_channel: int, mlp: List[int]):
        super().__init__()
        self.mlp_convs, self.mlp_bns = _make_mlp(in_channel, mlp, nn.Conv1d, nn.BatchNorm1d)

    def forward(
        self, xyz1: torch.Tensor, xyz2: torch.Tensor, points1: Optional[torch.Tensor], points2: torch.Tensor
    ) -> torch.Tensor:
        _, n, _ = xyz1.shape
        _, s, _ = xyz2.shape
        if s == 1:
            interpolated = points2.repeat(1, n, 1)
        else:
            dists, idx = torch.topk(square_distance(xyz1, xyz2), k=min(3, s), dim=-1, largest=False, sorted=True)
            recip = 1.0 / (dists + 1e-8)
            weight = recip / recip.sum(dim=-1, keepdim=True)
            interpolated = (index_points(points2, idx) * weight.unsqueeze(-1)).sum(dim=2)
        new_points = torch.cat([points1, interpolated], dim=-1) if points1 is not None else interpolated
        new_points = new_points.transpose(1, 2).contiguous()
        for conv, bn in zip(self.mlp_convs, self.mlp_bns):
            new_points = F.relu(bn(conv(new_points)), inplace=True)
        return new_points.transpose(1, 2).contiguous()


class PointNet2SemanticSeg(nn.Module):
    """Hierarchical PointNet++ encoder-decoder for per-point LiDAR classification."""

    def __init__(self, num_classes: int = 11, in_channels: int = 7, width_mult: float = 1.0):
        super().__init__()
        self.num_classes, self.in_channels = num_classes, in_channels
        c1, c2, c3, c4 = [max(m, int(base * width_mult)) for m, base in ((16, 64), (32, 128), (64, 256), (128, 512))]

        self.sa1 = SetAbstraction(1024, 1.2, 24, in_channels, [c1 // 2, c1 // 2, c1])
        self.sa2 = SetAbstraction(256, 2.6, 24, c1, [c1, c1, c2])
        self.sa3 = SetAbstraction(64, 5.2, 16, c2, [c2, c2, c3])
        self.sa4 = SetAbstraction(16, 10.5, 16, c3, [c3, c3, c4])

        self.fp4 = FeaturePropagation(c4 + c3, [c3, c3])
        self.fp3 = FeaturePropagation(c3 + c2, [c3, c2])
        self.fp2 = FeaturePropagation(c2 + c1, [c2, c1])
        self.fp1 = FeaturePropagation(c1 + in_channels, [128, 128, 128])
        self.head = nn.Sequential(
            nn.Conv1d(128, 128, 1), nn.BatchNorm1d(128), nn.ReLU(inplace=True), nn.Dropout(0.3), nn.Conv1d(128, num_classes, 1)
        )

    def set_onnx_export(self, enabled: bool = True) -> None:
        """Toggle ONNX-traceable strided sampling in SetAbstraction layers."""
        for layer in (self.sa1, self.sa2, self.sa3, self.sa4):
            layer.onnx_export = enabled

    def forward(self, xyz: torch.Tensor, features: torch.Tensor, return_embeddings: bool = False):
        l1_xyz, l1_pts = self.sa1(xyz, features)
        l2_xyz, l2_pts = self.sa2(l1_xyz, l1_pts)
        l3_xyz, l3_pts = self.sa3(l2_xyz, l2_pts)
        l4_xyz, l4_pts = self.sa4(l3_xyz, l3_pts)

        l3_pts = self.fp4(l3_xyz, l4_xyz, l3_pts, l4_pts)
        l2_pts = self.fp3(l2_xyz, l3_xyz, l2_pts, l3_pts)
        l1_pts = self.fp2(l1_xyz, l2_xyz, l1_pts, l2_pts)
        l0_pts = self.fp1(xyz, l1_xyz, features, l1_pts)
        logits = self.head(l0_pts.transpose(1, 2).contiguous()).transpose(1, 2).contiguous()
        return (logits, l0_pts) if return_embeddings else logits

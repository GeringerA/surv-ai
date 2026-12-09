"""Neural sequence refinement head for ordered 3D CAD polyline vectorization."""

import torch
import torch.nn as nn


class PolylineRefinementHead(nn.Module):
    """Refines noisy ordered 3D polyline vertex sequences using 1D temporal conv + attention."""

    def __init__(self, coord_dim: int = 3, hidden_dim: int = 64):
        super().__init__()
        self.input_proj = nn.Linear(coord_dim, hidden_dim)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim, nhead=4, dim_feedforward=hidden_dim * 2, dropout=0.1, batch_first=True
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=2)
        self.offset_head = nn.Linear(hidden_dim, coord_dim)

    def forward(self, vertices: torch.Tensor) -> torch.Tensor:
        """Predict residual refinement offsets for vertices (B, M, 3)."""
        return vertices + self.offset_head(self.encoder(torch.relu(self.input_proj(vertices))))


def polyline_chamfer_and_smoothness_loss(
    pred: torch.Tensor, target: torch.Tensor, smooth_weight: float = 0.1
) -> torch.Tensor:
    """Bidirectional Chamfer distance + second-order finite-difference smoothness penalty."""
    dist_mat = torch.cdist(pred, target, p=2)
    chamfer = dist_mat.min(dim=2)[0].mean() + dist_mat.min(dim=1)[0].mean()
    smooth = ((pred[:, 2:] - 2.0 * pred[:, 1:-1] + pred[:, :-2]) ** 2).mean() if pred.shape[1] >= 3 else 0.0
    return chamfer + smooth_weight * smooth

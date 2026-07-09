"""
Cross-branch latent alignment + attention fusion.

CrossBranchAligner: projects the temporal trajectory's state at time t and
    the spatial latent z_t^S into a shared embedding space; L_align is the
    distance between them (computed in the loss module, this class just
    produces the two projections).
AttentionFusion: combines the aligned spatial + temporal embeddings for
    frame t into a single spatiotemporal descriptor f_t via multi-head
    attention (spatial and temporal embeddings attend to each other).
"""
from __future__ import annotations

import torch
import torch.nn as nn


class CrossBranchAligner(nn.Module):
    def __init__(self, spatial_dim: int = 256, temporal_dim: int = 256, shared_dim: int = 128):
        super().__init__()
        self.spatial_proj = nn.Sequential(
            nn.Linear(spatial_dim, shared_dim), nn.ReLU(inplace=True),
            nn.Linear(shared_dim, shared_dim),
        )
        self.temporal_proj = nn.Sequential(
            nn.Linear(temporal_dim, shared_dim), nn.ReLU(inplace=True),
            nn.Linear(shared_dim, shared_dim),
        )

    def forward(self, z_spatial_t: torch.Tensor, h_temporal_t: torch.Tensor):
        # both inputs: (B, dim) -- the "current frame" slice of each branch
        return self.spatial_proj(z_spatial_t), self.temporal_proj(h_temporal_t)


class AttentionFusion(nn.Module):
    def __init__(self, spatial_dim: int = 256, temporal_dim: int = 256,
                 fusion_dim: int = 256, num_heads: int = 4):
        super().__init__()
        self.spatial_in = nn.Linear(spatial_dim, fusion_dim)
        self.temporal_in = nn.Linear(temporal_dim, fusion_dim)
        self.mha = nn.MultiheadAttention(
            embed_dim=fusion_dim, num_heads=num_heads, batch_first=True,
        )
        self.norm = nn.LayerNorm(fusion_dim)
        self.ffn = nn.Sequential(
            nn.Linear(fusion_dim, fusion_dim * 2), nn.GELU(),
            nn.Linear(fusion_dim * 2, fusion_dim),
        )
        self.out_norm = nn.LayerNorm(fusion_dim)

    def forward(self, z_spatial_t: torch.Tensor, h_temporal_t: torch.Tensor) -> torch.Tensor:
        # Treat spatial and temporal embeddings as a 2-token sequence and let
        # them attend to each other; take the resulting fused representation.
        s = self.spatial_in(z_spatial_t).unsqueeze(1)   # (B, 1, fusion_dim)
        t = self.temporal_in(h_temporal_t).unsqueeze(1)  # (B, 1, fusion_dim)
        seq = torch.cat([s, t], dim=1)                   # (B, 2, fusion_dim)

        attn_out, _ = self.mha(seq, seq, seq)
        seq = self.norm(seq + attn_out)
        seq = self.out_norm(seq + self.ffn(seq))

        f = seq.mean(dim=1)  # (B, fusion_dim) pooled descriptor
        return f

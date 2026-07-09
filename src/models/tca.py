"""
Top-level Twin Cycle Autoencoder (TCA) model.

Consumes a clip of frames (B, T, 3, H, W) and produces:
  - everything needed to compute L_rec^S, L_cyc^S (per-frame, batched over T)
  - everything needed to compute L_cyc^T
  - the aligned (spatial, temporal) embedding pair for L_align
  - AU logits for the *last* frame in the clip (the prediction target),
    for L_cls
"""
from __future__ import annotations

import torch
import torch.nn as nn

from src.models.spatial import SpatialCycleAutoencoder
from src.models.temporal import TemporalCycleAutoencoder
from src.models.fusion import CrossBranchAligner, AttentionFusion
from src.models.heads import AUClassificationHead


class TCA(nn.Module):
    def __init__(
        self,
        spatial_latent_dim: int = 256,
        id_latent_dim: int = 128,
        temporal_hidden_dim: int = 256,
        temporal_encoder: str = "gru",
        temporal_layers: int = 2,
        transformer_heads: int = 8,
        fusion_heads: int = 4,
        num_aus: int = 12,
        pretrained_backbone: bool = True,
    ):
        super().__init__()
        self.sca = SpatialCycleAutoencoder(
            latent_dim=spatial_latent_dim, id_latent_dim=id_latent_dim,
            num_aus=num_aus, pretrained=pretrained_backbone,
        )
        self.tcae = TemporalCycleAutoencoder(
            latent_dim=spatial_latent_dim, hidden_dim=temporal_hidden_dim,
            encoder_type=temporal_encoder, num_layers=temporal_layers,
            num_heads=transformer_heads,
        )
        self.aligner = CrossBranchAligner(
            spatial_dim=spatial_latent_dim, temporal_dim=temporal_hidden_dim,
        )
        self.fusion = AttentionFusion(
            spatial_dim=spatial_latent_dim, temporal_dim=temporal_hidden_dim,
            num_heads=fusion_heads,
        )
        self.head = AUClassificationHead(
            in_dim=self.fusion.out_norm.normalized_shape[0], num_aus=num_aus,
        )

    def forward(self, clip: torch.Tensor):
        """clip: (B, T, 3, H, W). Returns a dict of everything the loss
        function and evaluator need."""
        B, T, C, H, W = clip.shape
        flat = clip.view(B * T, C, H, W)

        sca_out = self.sca(flat)  # each tensor is (B*T, ...)
        z_seq = sca_out["z_au"].view(B, T, -1)  # (B, T, latent_dim)

        tcae_out = self.tcae(z_seq)
        h_seq = tcae_out["h_seq"]                   # (B, T, hidden_dim)

        z_last = z_seq[:, -1, :]                     # spatial latent, last frame
        h_last = h_seq[:, -1, :]                      # temporal state, last frame

        z_align, h_align = self.aligner(z_last, h_last)
        f_t = self.fusion(z_last, h_last)
        au_logits = self.head(f_t)

        return {
            # spatial reconstruction / cycle (reshape back to (B, T, ...))
            "x_input": flat,
            "x_rec": sca_out["x_rec"],
            "z_au_manip": sca_out["z_au_manip"],
            "z_au_cycle": sca_out["z_au_cycle"],
            # temporal cycle
            "z_rev_pred": tcae_out["z_rev_pred"],
            "z_rev_target": tcae_out["z_rev_target"],
            # alignment
            "z_align": z_align,
            "h_align": h_align,
            # classification
            "au_logits": au_logits,
        }

    @torch.no_grad()
    def predict(self, clip: torch.Tensor) -> torch.Tensor:
        """Inference convenience: returns sigmoid AU probabilities for the
        last frame of each clip, (B, num_aus)."""
        self.eval()
        out = self.forward(clip)
        return torch.sigmoid(out["au_logits"])

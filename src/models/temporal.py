"""
Temporal Cycle Autoencoder (TCAE-T).

E_T: sequence of spatial latents {z_{t-k}^S, ..., z_t^S} -> temporal latent
     trajectory H = {h_{t-k}, ..., h_t}.
D_T: reconstructs the sequence *in reverse order* from H. The discrepancy
     between the reconstruction and the true reversed sequence is the
     temporal cycle-consistency loss L_cyc^T -- this is the forward/backward
     consistency check described in the paper (Section III-B/D).
"""
from __future__ import annotations

import torch
import torch.nn as nn


class GRUTemporalEncoder(nn.Module):
    def __init__(self, latent_dim: int = 256, hidden_dim: int = 256, num_layers: int = 2):
        super().__init__()
        self.gru = nn.GRU(
            input_size=latent_dim, hidden_size=hidden_dim // 2,
            num_layers=num_layers, batch_first=True, bidirectional=True,
        )

    def forward(self, z_seq: torch.Tensor) -> torch.Tensor:
        # z_seq: (B, T, latent_dim) -> (B, T, hidden_dim)
        h, _ = self.gru(z_seq)
        return h


class TransformerTemporalEncoder(nn.Module):
    def __init__(self, latent_dim: int = 256, hidden_dim: int = 256,
                 num_layers: int = 4, num_heads: int = 8, max_len: int = 64):
        super().__init__()
        self.in_proj = nn.Linear(latent_dim, hidden_dim)
        self.pos_embed = nn.Parameter(torch.randn(1, max_len, hidden_dim) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim, nhead=num_heads, dim_feedforward=hidden_dim * 4,
            batch_first=True, activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)

    def forward(self, z_seq: torch.Tensor) -> torch.Tensor:
        B, T, _ = z_seq.shape
        x = self.in_proj(z_seq) + self.pos_embed[:, :T, :]
        return self.encoder(x)


class TemporalDecoder(nn.Module):
    """Reconstructs the *reversed* input sequence from the temporal
    trajectory H, using a GRU that consumes H and autoregressively predicts
    latents in reverse time order."""

    def __init__(self, hidden_dim: int = 256, latent_dim: int = 256, num_layers: int = 2):
        super().__init__()
        self.gru = nn.GRU(
            input_size=hidden_dim, hidden_size=hidden_dim,
            num_layers=num_layers, batch_first=True,
        )
        self.out_proj = nn.Linear(hidden_dim, latent_dim)

    def forward(self, h_seq: torch.Tensor) -> torch.Tensor:
        # h_seq: (B, T, hidden_dim). We feed the trajectory *reversed* as the
        # decoder's driving signal and predict the corresponding reversed
        # target sequence of original latents.
        h_rev = torch.flip(h_seq, dims=[1])
        out, _ = self.gru(h_rev)
        z_rev_pred = self.out_proj(out)   # (B, T, latent_dim), predicts z reversed
        return z_rev_pred


class TemporalCycleAutoencoder(nn.Module):
    def __init__(self, latent_dim: int = 256, hidden_dim: int = 256,
                 encoder_type: str = "gru", num_layers: int = 2,
                 num_heads: int = 8):
        super().__init__()
        if encoder_type == "gru":
            self.encoder = GRUTemporalEncoder(latent_dim, hidden_dim, num_layers)
        elif encoder_type == "transformer":
            self.encoder = TransformerTemporalEncoder(
                latent_dim, hidden_dim, num_layers=max(num_layers, 4), num_heads=num_heads,
            )
        else:
            raise ValueError(f"Unknown temporal_encoder '{encoder_type}'")
        self.decoder = TemporalDecoder(hidden_dim, latent_dim, num_layers)

    def forward(self, z_seq: torch.Tensor):
        """z_seq: (B, T, latent_dim) spatial latents for a clip, ordered
        t-k ... t. Returns trajectory H and the reversed-sequence
        reconstruction used for L_cyc^T."""
        h_seq = self.encoder(z_seq)               # (B, T, hidden_dim)
        z_rev_pred = self.decoder(h_seq)           # (B, T, latent_dim), predicts flip(z_seq)
        return {
            "h_seq": h_seq,
            "z_rev_pred": z_rev_pred,
            "z_rev_target": torch.flip(z_seq, dims=[1]),
        }

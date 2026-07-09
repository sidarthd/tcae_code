"""AU classification head: fused descriptor -> per-AU logits (sigmoid applied
in the loss / at inference, not inside the module, for numerical stability
with BCEWithLogitsLoss)."""
from __future__ import annotations

import torch.nn as nn


class AUClassificationHead(nn.Module):
    def __init__(self, in_dim: int = 256, num_aus: int = 12, hidden_dim: int = 128,
                 dropout: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_aus),
        )

    def forward(self, f):
        return self.net(f)  # (B, num_aus) logits

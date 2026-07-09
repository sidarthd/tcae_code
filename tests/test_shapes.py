"""
Sanity checks that don't require any real data: build the model, push
random tensors through it, and confirm every loss term produces a finite,
differentiable scalar. Run with: pytest tests/test_shapes.py -q

These tests validate the *implementation is wired correctly*, not that the
architecture achieves any particular accuracy -- that requires real data
and real training (see README).
"""
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.models.tca import TCA
from src.losses.losses import TCALoss


@pytest.fixture
def tiny_model():
    # Small dims + no pretrained weights so the test suite doesn't need
    # network access or a GPU.
    return TCA(
        spatial_latent_dim=32, temporal_hidden_dim=32, temporal_encoder="gru",
        temporal_layers=1, num_aus=5, pretrained_backbone=False,
    )


@pytest.mark.parametrize("temporal_encoder", ["gru", "transformer"])
def test_forward_shapes(temporal_encoder):
    model = TCA(
        spatial_latent_dim=32, temporal_hidden_dim=32,
        temporal_encoder=temporal_encoder, temporal_layers=1,
        transformer_heads=4, num_aus=5, pretrained_backbone=False,
    )
    B, T, C, H, W = 2, 4, 3, 224, 224
    clip = torch.randn(B, T, C, H, W)

    out = model(clip)

    assert out["au_logits"].shape == (B, 5)
    assert out["x_rec"].shape == (B * T, C, H, W)
    assert out["z_rev_pred"].shape == (B, T, 32)
    assert out["z_align"].shape[0] == B
    assert out["h_align"].shape[0] == B


def test_loss_is_finite_and_differentiable(tiny_model):
    B, T, C, H, W = 2, 4, 3, 224, 224
    clip = torch.randn(B, T, C, H, W)
    au_targets = torch.randint(0, 2, (B, 5)).float()
    valid_mask = torch.tensor([True, True])

    out = tiny_model(clip)
    loss_fn = TCALoss()
    losses = loss_fn(out, au_targets=au_targets, valid_mask=valid_mask)

    assert torch.isfinite(losses["total"])
    losses["total"].backward()

    # Confirm gradients actually reached the spatial encoder (i.e. the
    # cycle/alignment/classification paths are all connected end-to-end).
    grad_norms = [p.grad.norm().item() for p in tiny_model.sca.encoder.parameters()
                  if p.grad is not None]
    assert len(grad_norms) > 0 and sum(grad_norms) > 0


def test_zero_lambda_ablation_still_backprops(tiny_model):
    """Matches the Table IV ablation pattern: zeroing a loss weight should
    not break the graph for the remaining terms."""
    B, T, C, H, W = 2, 4, 3, 224, 224
    clip = torch.randn(B, T, C, H, W)
    au_targets = torch.randint(0, 2, (B, 5)).float()
    valid_mask = torch.tensor([True, True])

    out = tiny_model(clip)
    loss_fn = TCALoss(lambda_cyc_t=0.0)  # ablate temporal cycle loss
    losses = loss_fn(out, au_targets=au_targets, valid_mask=valid_mask)

    assert torch.isfinite(losses["total"])
    losses["total"].backward()


def test_predict_returns_probabilities(tiny_model):
    B, T, C, H, W = 1, 4, 3, 224, 224
    clip = torch.randn(B, T, C, H, W)
    probs = tiny_model.predict(clip)
    assert probs.shape == (B, 5)
    assert torch.all((probs >= 0) & (probs <= 1))

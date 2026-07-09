"""
Loss terms matching Eq. (III-D) in the paper:

  L = lambda1 * L_rec^S + lambda2 * L_cyc^S + lambda3 * L_cyc^T
      + lambda4 * L_align + lambda5 * L_cls
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def spatial_reconstruction_loss(x_rec: torch.Tensor, x_input: torch.Tensor) -> torch.Tensor:
    """L1 pixel loss. x_input is expected in [-1, 1] to match the decoder's
    Tanh output; make sure your transforms normalize accordingly."""
    return F.l1_loss(x_rec, x_input)


def spatial_cycle_loss(z_au_cycle: torch.Tensor, z_au_manip: torch.Tensor) -> torch.Tensor:
    """Latent-space cycle consistency: re-encoding the manipulated image
    should recover the manipulation target latent."""
    return F.mse_loss(z_au_cycle, z_au_manip)


def temporal_cycle_loss(z_rev_pred: torch.Tensor, z_rev_target: torch.Tensor) -> torch.Tensor:
    """Forward-backward consistency: decoding the trajectory should
    reconstruct the input sequence in reverse order."""
    return F.mse_loss(z_rev_pred, z_rev_target)


def alignment_loss(z_align: torch.Tensor, h_align: torch.Tensor) -> torch.Tensor:
    """Cross-branch latent alignment: pull the projected spatial and
    temporal embeddings together (cosine distance is more stable than L2
    across branches with different native scales)."""
    z_n = F.normalize(z_align, dim=-1)
    h_n = F.normalize(h_align, dim=-1)
    cos_sim = (z_n * h_n).sum(dim=-1)
    return (1.0 - cos_sim).mean()


class WeightedAUClassificationLoss(nn.Module):
    """Weighted BCE to counter AU class imbalance (most AUs are negative
    most of the time in naturalistic driving footage). `pos_weight` should
    be estimated from the training split (see utils.metrics.compute_pos_weight)."""

    def __init__(self, pos_weight: torch.Tensor | None = None):
        super().__init__()
        self.register_buffer("pos_weight", pos_weight if pos_weight is not None else None)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor,
                valid_mask: torch.Tensor | None = None) -> torch.Tensor:
        """targets: (B, num_aus) in {0,1}. valid_mask: (B,) bool, True for
        samples that actually have AU labels (False for unlabeled clips
        mixed into a batch, e.g. during partially-labeled fine-tuning)."""
        loss = F.binary_cross_entropy_with_logits(
            logits, targets.float(), pos_weight=self.pos_weight, reduction="none",
        )  # (B, num_aus)
        loss = loss.mean(dim=1)  # (B,)
        if valid_mask is not None:
            if valid_mask.sum() == 0:
                return torch.zeros((), device=logits.device, requires_grad=True)
            loss = loss[valid_mask]
        return loss.mean()


class TCALoss(nn.Module):
    """Combines all terms with the config-provided lambda weights. Set any
    weight to 0.0 to reproduce the corresponding ablation in Table IV."""

    def __init__(self, lambda_rec_s=1.0, lambda_cyc_s=0.5, lambda_cyc_t=0.5,
                 lambda_align=0.3, lambda_cls=1.0, pos_weight=None):
        super().__init__()
        self.lambda_rec_s = lambda_rec_s
        self.lambda_cyc_s = lambda_cyc_s
        self.lambda_cyc_t = lambda_cyc_t
        self.lambda_align = lambda_align
        self.lambda_cls = lambda_cls
        self.cls_loss_fn = WeightedAUClassificationLoss(pos_weight)

    def forward(self, outputs: dict, au_targets: torch.Tensor | None = None,
                valid_mask: torch.Tensor | None = None) -> dict:
        l_rec_s = spatial_reconstruction_loss(outputs["x_rec"], outputs["x_input"])
        l_cyc_s = spatial_cycle_loss(outputs["z_au_cycle"], outputs["z_au_manip"])
        l_cyc_t = temporal_cycle_loss(outputs["z_rev_pred"], outputs["z_rev_target"])
        l_align = alignment_loss(outputs["z_align"], outputs["h_align"])

        if au_targets is not None and self.lambda_cls > 0:
            l_cls = self.cls_loss_fn(outputs["au_logits"], au_targets, valid_mask)
        else:
            l_cls = torch.zeros((), device=outputs["au_logits"].device)

        total = (
            self.lambda_rec_s * l_rec_s
            + self.lambda_cyc_s * l_cyc_s
            + self.lambda_cyc_t * l_cyc_t
            + self.lambda_align * l_align
            + self.lambda_cls * l_cls
        )
        return {
            "total": total,
            "rec_s": l_rec_s.detach(),
            "cyc_s": l_cyc_s.detach(),
            "cyc_t": l_cyc_t.detach(),
            "align": l_align.detach(),
            "cls": l_cls.detach(),
        }

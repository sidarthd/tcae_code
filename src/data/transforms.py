"""
Transforms applied per-frame.

Design note on normalization: the frame tensors that flow through the model
(and are used as the reconstruction target for the Tanh-activated decoder)
are kept in [-1, 1]. The ResNet encoders internally re-normalize to
ImageNet statistics right before the backbone (see models/spatial.py's
`_to_imagenet_stats`), so pretrained weights still see the distribution
they expect, while `x_rec` and `x_input` stay directly comparable for the
L1 reconstruction loss.

Horizontal flip is deliberately NOT included by default since AU labels are
not symmetric-invariant in general (e.g. unilateral AUs) -- enable it only
if you've verified your label set is flip-safe.
"""
from __future__ import annotations

import torch
import torchvision.transforms as T


def build_train_transform(frame_size: int = 224, is_nir: bool = False) -> T.Compose:
    ops = [
        T.Resize((int(frame_size * 1.1), int(frame_size * 1.1))),
        T.RandomCrop(frame_size),
        T.ColorJitter(brightness=0.3, contrast=0.3),
    ]
    if is_nir:
        # NIR frames are already replicated to 3 channels upstream in the
        # dataset; nothing extra needed here beyond skipping hue/sat jitter
        # (meaningless for near-monochrome imagery).
        pass
    ops += [
        T.ToTensor(),                                  # -> [0, 1]
        T.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # -> [-1, 1]
    ]
    return T.Compose(ops)


def build_eval_transform(frame_size: int = 224) -> T.Compose:
    return T.Compose([
        T.Resize((frame_size, frame_size)),
        T.ToTensor(),
        T.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
    ])


def denormalize(x: torch.Tensor) -> torch.Tensor:
    """[-1, 1] -> [0, 1], for visualizing reconstructions."""
    return (x * 0.5 + 0.5).clamp(0, 1)


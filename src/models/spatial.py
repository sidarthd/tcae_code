"""
Spatial Cycle Autoencoder (SCA).

E_S: frame -> AU-relevant latent z^S (identity info intentionally not
     encoded here; a separate small identity encoder supplies the auxiliary
     code the decoder needs to reconstruct a recognizable face).
D_S: (z^S, identity code) -> reconstructed frame.
AUDirectionManipulator: perturbs z^S along learned per-AU directions and
     re-encodes the decoded image, closing the spatial cycle
     image -> latent -> image -> latent.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torchvision.models as tvm

_IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
_IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def _to_imagenet_stats(x: torch.Tensor) -> torch.Tensor:
    """x is expected in [-1, 1] (see data/transforms.py). Re-normalizes to
    the ImageNet mean/std the pretrained ResNet backbones expect, without
    changing the range `x` itself is used in elsewhere (e.g. as the
    reconstruction-loss target)."""
    x01 = x * 0.5 + 0.5  # [-1,1] -> [0,1]
    mean = _IMAGENET_MEAN.to(x.device, x.dtype)
    std = _IMAGENET_STD.to(x.device, x.dtype)
    return (x01 - mean) / std


class SpatialEncoder(nn.Module):
    """ResNet-18 backbone truncated after the penultimate block, projected
    to a d-dim AU-relevant latent code."""

    def __init__(self, latent_dim: int = 256, pretrained: bool = True):
        super().__init__()
        weights = tvm.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        resnet = tvm.resnet18(weights=weights)
        # Drop the final FC layer; keep everything up to global average pool.
        self.backbone = nn.Sequential(*list(resnet.children())[:-1])  # -> (B, 512, 1, 1)
        self.proj = nn.Linear(512, latent_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, 3, H, W) in [-1, 1]
        feat = self.backbone(_to_imagenet_stats(x)).flatten(1)   # (B, 512)
        z = self.proj(feat)                  # (B, latent_dim)
        return z


class IdentityEncoder(nn.Module):
    """Small auxiliary encoder supplying identity information the AU latent
    is explicitly discouraged from carrying. Lets the decoder reconstruct a
    recognizable face without letting identity leak into z^S."""

    def __init__(self, latent_dim: int = 128, pretrained: bool = True):
        super().__init__()
        weights = tvm.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        resnet = tvm.resnet18(weights=weights)
        self.backbone = nn.Sequential(*list(resnet.children())[:-1])
        self.proj = nn.Linear(512, latent_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.backbone(_to_imagenet_stats(x)).flatten(1)
        return self.proj(feat)


class SpatialDecoder(nn.Module):
    """Decodes (AU latent, identity latent) back to a 224x224 RGB image via
    a small transposed-conv stack."""

    def __init__(self, au_latent_dim: int = 256, id_latent_dim: int = 128):
        super().__init__()
        in_dim = au_latent_dim + id_latent_dim
        self.fc = nn.Linear(in_dim, 512 * 7 * 7)
        self.net = nn.Sequential(
            nn.BatchNorm2d(512), nn.ReLU(inplace=True),
            nn.ConvTranspose2d(512, 256, 4, stride=2, padding=1),  # 14
            nn.BatchNorm2d(256), nn.ReLU(inplace=True),
            nn.ConvTranspose2d(256, 128, 4, stride=2, padding=1),  # 28
            nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.ConvTranspose2d(128, 64, 4, stride=2, padding=1),   # 56
            nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1),    # 112
            nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.ConvTranspose2d(32, 3, 4, stride=2, padding=1),     # 224
            nn.Tanh(),
        )

    def forward(self, z_au: torch.Tensor, z_id: torch.Tensor) -> torch.Tensor:
        z = torch.cat([z_au, z_id], dim=1)
        x = self.fc(z).view(-1, 512, 7, 7)
        return self.net(x)


class AUDirectionManipulator(nn.Module):
    """Learns N_AU "directions" in latent space; perturbing z^S along a
    (random or targeted) combination of these and decoding + re-encoding
    forms the second leg of the spatial cycle. This is what lets the model
    learn AU-disentangled structure without needing labels during SSL
    pretraining: directions are pushed to be mutually informative but not
    tied to specific AU semantics until fine-tuning provides labels."""

    def __init__(self, latent_dim: int = 256, num_directions: int = 12):
        super().__init__()
        self.directions = nn.Parameter(torch.randn(num_directions, latent_dim) * 0.02)

    def forward(self, z: torch.Tensor, strength: float = 1.0) -> torch.Tensor:
        # Random combination of directions per sample (self-supervised regime)
        B = z.size(0)
        coeffs = torch.randn(B, self.directions.size(0), device=z.device) * strength
        delta = coeffs @ self.directions
        return z + delta


class SpatialCycleAutoencoder(nn.Module):
    """Bundles E_S, IdentityEncoder, D_S, and the manipulation module, and
    exposes the tensors needed to compute L_rec^S and L_cyc^S."""

    def __init__(self, latent_dim: int = 256, id_latent_dim: int = 128,
                 num_aus: int = 12, pretrained: bool = True):
        super().__init__()
        self.encoder = SpatialEncoder(latent_dim, pretrained)
        self.id_encoder = IdentityEncoder(id_latent_dim, pretrained)
        self.decoder = SpatialDecoder(latent_dim, id_latent_dim)
        self.manipulator = AUDirectionManipulator(latent_dim, num_aus)

    def forward(self, x: torch.Tensor):
        """x: (B, 3, H, W) a single frame.
        Returns a dict with everything needed for the spatial losses.
        """
        z_au = self.encoder(x)
        z_id = self.id_encoder(x)
        x_rec = self.decoder(z_au, z_id)

        # Spatial cycle: manipulate -> decode -> re-encode
        z_au_manip = self.manipulator(z_au)
        x_manip = self.decoder(z_au_manip, z_id)
        z_au_cycle = self.encoder(x_manip)

        return {
            "z_au": z_au,               # (B, latent_dim) -- fed to temporal branch
            "z_id": z_id,
            "x_rec": x_rec,             # for L_rec^S vs x
            "z_au_manip": z_au_manip,   # target for L_cyc^S
            "z_au_cycle": z_au_cycle,   # prediction for L_cyc^S
        }

    def encode_only(self, x: torch.Tensor) -> torch.Tensor:
        """Fast path used at inference / when only z^S is needed (e.g. for
        the temporal branch input during fine-tuning eval)."""
        return self.encoder(x)

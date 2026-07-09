"""
Config loading. We keep this deliberately simple (a nested dataclass + a thin
YAML loader) rather than pulling in Hydra/OmegaConf, so the whole pipeline
stays easy to read end-to-end.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from typing import Optional

import yaml


@dataclass
class DataConfig:
    dataset_name: str = "driving"          # "disfa" | "bp4d" | "driving"
    manifest_path: str = "data/manifest.csv"
    frame_size: int = 224
    clip_len: int = 16                     # k+1 frames per clip
    fps_sample: int = 10
    num_workers: int = 8
    batch_size: int = 32
    is_nir: bool = False                   # replicate single-channel NIR to 3ch


@dataclass
class ModelConfig:
    backbone: str = "resnet18"
    spatial_latent_dim: int = 256
    temporal_encoder: str = "gru"          # "gru" | "transformer"
    temporal_hidden_dim: int = 256
    temporal_layers: int = 2
    transformer_heads: int = 8
    fusion_heads: int = 4
    num_aus: int = 9


@dataclass
class LossWeights:
    rec_s: float = 1.0     # lambda_1
    cyc_s: float = 0.5     # lambda_2
    cyc_t: float = 0.5     # lambda_3
    align: float = 0.3     # lambda_4
    cls: float = 1.0       # lambda_5 (annealed in during fine-tuning)


@dataclass
class SSLPretrainConfig:
    enabled: bool = True
    epochs: int = 60
    lr: float = 1e-4


@dataclass
class FinetuneConfig:
    epochs: int = 40
    lr: float = 1e-4
    cls_anneal_epochs: int = 5   # linearly ramp lambda_5 from 0 -> target


@dataclass
class TrainConfig:
    optimizer: str = "adam"
    weight_decay: float = 1e-5
    lr_schedule: str = "cosine"
    grad_clip: float = 5.0
    seed: int = 42
    device: str = "cuda"
    checkpoint_dir: str = "checkpoints"
    log_dir: str = "logs"
    run_name: str = "default"
    early_stopping_patience: int = 8


@dataclass
class Config:
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    loss_weights: LossWeights = field(default_factory=LossWeights)
    ssl_pretrain: SSLPretrainConfig = field(default_factory=SSLPretrainConfig)
    finetune: FinetuneConfig = field(default_factory=FinetuneConfig)
    train: TrainConfig = field(default_factory=TrainConfig)


def _merge_dataclass(dc, updates: dict):
    for k, v in updates.items():
        if not hasattr(dc, k):
            raise ValueError(f"Unknown config key '{k}' for {type(dc).__name__}")
        current = getattr(dc, k)
        if dataclasses.is_dataclass(current) and isinstance(v, dict):
            _merge_dataclass(current, v)
        else:
            setattr(dc, k, v)
    return dc


def load_config(path: str, overrides: Optional[dict] = None) -> Config:
    with open(path, "r") as f:
        raw = yaml.safe_load(f) or {}
    cfg = Config()
    _merge_dataclass(cfg, raw)
    if overrides:
        _merge_dataclass(cfg, overrides)
    return cfg

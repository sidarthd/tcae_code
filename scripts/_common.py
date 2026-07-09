"""Shared helpers for building model/data/loss objects from a Config, used
by all scripts in this directory. Keeping this in one place avoids the
pretrain/finetune/evaluate scripts drifting out of sync with each other."""
from __future__ import annotations

import random
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root on path

from src.config import Config
from src.data.au_sets import get_au_set
from src.data.datasets import AUVideoClipDataset, collate_fn
from src.data.transforms import build_train_transform, build_eval_transform
from src.models.tca import TCA
from src.losses.losses import TCALoss
from src.utils.metrics import compute_pos_weight


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_model(cfg: Config) -> TCA:
    return TCA(
        spatial_latent_dim=cfg.model.spatial_latent_dim,
        temporal_hidden_dim=cfg.model.temporal_hidden_dim,
        temporal_encoder=cfg.model.temporal_encoder,
        temporal_layers=cfg.model.temporal_layers,
        transformer_heads=cfg.model.transformer_heads,
        fusion_heads=cfg.model.fusion_heads,
        num_aus=cfg.model.num_aus,
    )


def build_dataloaders(cfg: Config, splits=("train", "val", "test"),
                       require_labels: bool = True):
    loaders = {}
    for split in splits:
        transform = (build_train_transform(cfg.data.frame_size, cfg.data.is_nir)
                     if split == "train" else build_eval_transform(cfg.data.frame_size))
        try:
            ds = AUVideoClipDataset(
                manifest_path=cfg.data.manifest_path,
                split=split,
                dataset_name=cfg.data.dataset_name,
                transform=transform,
                clip_len=cfg.data.clip_len,
                is_nir=cfg.data.is_nir,
                require_labels=require_labels,
            )
        except ValueError as e:
            print(f"[warn] skipping split='{split}': {e}")
            continue
        loaders[split] = DataLoader(
            ds, batch_size=cfg.data.batch_size, shuffle=(split == "train"),
            num_workers=cfg.data.num_workers, collate_fn=collate_fn,
            pin_memory=True, drop_last=(split == "train"),
        )
    return loaders


def build_loss(cfg: Config, train_loader=None) -> TCALoss:
    """Note: pos_weight is computed by reading the manifest CSV directly
    (label columns only), not by iterating the DataLoader -- no need to
    decode a full epoch of images just to get label statistics."""
    import json
    import pandas as pd

    pos_weight = None
    try:
        df = pd.read_csv(cfg.data.manifest_path)
        train_df = df[df["split"] == "train"]
        labels = [json.loads(s) for s in train_df["au_labels"] if isinstance(s, str) and len(json.loads(s)) > 0]
        if labels:
            pos_weight = compute_pos_weight(np.array(labels))
            print(f"[info] computed pos_weight from training split: {pos_weight.tolist()}")
    except (FileNotFoundError, KeyError) as e:
        print(f"[warn] could not compute pos_weight ({e}); using unweighted BCE")

    return TCALoss(
        lambda_rec_s=cfg.loss_weights.rec_s,
        lambda_cyc_s=cfg.loss_weights.cyc_s,
        lambda_cyc_t=cfg.loss_weights.cyc_t,
        lambda_align=cfg.loss_weights.align,
        lambda_cls=cfg.loss_weights.cls,
        pos_weight=pos_weight,
    )


def get_au_names(cfg: Config) -> list:
    return [f"AU{n}" for n in get_au_set(cfg.data.dataset_name)]

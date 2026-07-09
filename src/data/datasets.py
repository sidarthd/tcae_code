"""
Generic clip dataset driven by a manifest CSV (see README "Adapting to your
data"). Works identically for DISFA, BP4D, or a custom driving dataset --
the only thing that differs between them is how you *build* the manifest.
"""
from __future__ import annotations

import ast
import json
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset

from src.data.au_sets import get_au_set


class AUVideoClipDataset(Dataset):
    """
    manifest columns (see README for exact spec):
        clip_id, frame_paths (JSON list[str]), au_labels (JSON list[int] or
        "[]" for unlabeled), split

    Returns per item:
        clip:      (T, 3, H, W) float tensor in [-1, 1]
        au_labels: (num_aus,) float tensor in {0,1}
        has_labels: bool scalar tensor -- False for unlabeled (SSL) clips
    """

    def __init__(
        self,
        manifest_path: str,
        split: str,
        dataset_name: str,
        transform,
        clip_len: int = 16,
        is_nir: bool = False,
        require_labels: bool = False,
    ):
        df = pd.read_csv(manifest_path)
        if "split" not in df.columns:
            raise ValueError("manifest must have a 'split' column (train/val/test)")
        self.df = df[df["split"] == split].reset_index(drop=True)
        if require_labels:
            self.df = self.df[self.df["au_labels"].apply(
                lambda s: len(_safe_parse(s)) > 0
            )].reset_index(drop=True)
        if len(self.df) == 0:
            raise ValueError(
                f"No rows found for split='{split}' in {manifest_path} "
                f"(require_labels={require_labels}). Check your manifest."
            )
        self.transform = transform
        self.clip_len = clip_len
        self.is_nir = is_nir
        self.num_aus = len(get_au_set(dataset_name))

    def __len__(self):
        return len(self.df)

    def _load_frame(self, path: str) -> Image.Image:
        img = Image.open(path)
        if self.is_nir:
            img = img.convert("L").convert("RGB")  # replicate single channel
        else:
            img = img.convert("RGB")
        return img

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        frame_paths = _safe_parse(row["frame_paths"])
        au_labels = _safe_parse(row["au_labels"])

        if len(frame_paths) != self.clip_len:
            # Pad by repeating the first frame, or truncate -- keeps the
            # loader robust to occasional short clips near sequence
            # boundaries rather than crashing a whole training run.
            frame_paths = _fit_length(frame_paths, self.clip_len)

        frames = [self.transform(self._load_frame(p)) for p in frame_paths]
        clip = torch.stack(frames, dim=0)  # (T, 3, H, W)

        has_labels = len(au_labels) == self.num_aus
        if has_labels:
            au_tensor = torch.tensor(au_labels, dtype=torch.float32)
        else:
            au_tensor = torch.zeros(self.num_aus, dtype=torch.float32)

        return {
            "clip": clip,
            "au_labels": au_tensor,
            "has_labels": torch.tensor(has_labels),
            "clip_id": str(row["clip_id"]),
        }


def _safe_parse(cell) -> list:
    if isinstance(cell, list):
        return cell
    if pd.isna(cell):
        return []
    try:
        return json.loads(cell)
    except (json.JSONDecodeError, TypeError):
        return ast.literal_eval(cell)


def _fit_length(paths: list, target_len: int) -> list:
    if len(paths) == 0:
        raise ValueError("Clip has zero frames -- check manifest generation.")
    if len(paths) > target_len:
        return paths[-target_len:]
    # repeat first frame to left-pad
    pad = [paths[0]] * (target_len - len(paths))
    return pad + paths


def collate_fn(batch: list) -> dict:
    return {
        "clip": torch.stack([b["clip"] for b in batch], dim=0),
        "au_labels": torch.stack([b["au_labels"] for b in batch], dim=0),
        "has_labels": torch.stack([b["has_labels"] for b in batch], dim=0),
        "clip_id": [b["clip_id"] for b in batch],
    }

from __future__ import annotations

import os
from pathlib import Path

import torch


def save_checkpoint(state: dict, checkpoint_dir: str, filename: str = "last.pt"):
    Path(checkpoint_dir).mkdir(parents=True, exist_ok=True)
    path = os.path.join(checkpoint_dir, filename)
    torch.save(state, path)
    return path


def load_checkpoint(path: str, map_location: str = "cpu") -> dict:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    return torch.load(path, map_location=map_location)

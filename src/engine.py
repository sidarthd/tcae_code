"""
Shared train/eval loop logic. Kept dataset/loss-agnostic where possible so
`pretrain_ssl.py`, `finetune.py`, and `evaluate.py` can all reuse it.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import torch
from tqdm import tqdm

from src.utils.metrics import compute_au_metrics


def train_one_epoch(model, loader, loss_fn, optimizer, device, grad_clip: float = 5.0,
                     use_labels: bool = True):
    model.train()
    running = {}
    n_batches = 0

    for batch in tqdm(loader, desc="train", leave=False):
        clip = batch["clip"].to(device, non_blocking=True)
        au_labels = batch["au_labels"].to(device, non_blocking=True)
        has_labels = batch["has_labels"].to(device, non_blocking=True)

        outputs = model(clip)
        targets = au_labels if use_labels else None
        mask = has_labels if use_labels else None
        losses = loss_fn(outputs, au_targets=targets, valid_mask=mask)

        optimizer.zero_grad(set_to_none=True)
        losses["total"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()

        for k, v in losses.items():
            running[k] = running.get(k, 0.0) + float(v.detach().cpu())
        n_batches += 1

    return {k: v / max(n_batches, 1) for k, v in running.items()}


@torch.no_grad()
def evaluate(model, loader, device, au_names: Optional[list] = None,
             loss_fn=None) -> dict:
    model.eval()
    all_probs, all_targets = [], []
    running_loss = {}
    n_batches = 0

    for batch in tqdm(loader, desc="eval", leave=False):
        clip = batch["clip"].to(device, non_blocking=True)
        au_labels = batch["au_labels"].to(device, non_blocking=True)
        has_labels = batch["has_labels"].to(device, non_blocking=True)

        outputs = model(clip)
        probs = torch.sigmoid(outputs["au_logits"])

        if has_labels.any():
            all_probs.append(probs[has_labels].cpu().numpy())
            all_targets.append(au_labels[has_labels].cpu().numpy())

        if loss_fn is not None:
            losses = loss_fn(outputs, au_targets=au_labels, valid_mask=has_labels)
            for k, v in losses.items():
                running_loss[k] = running_loss.get(k, 0.0) + float(v.detach().cpu())
            n_batches += 1

    result = {"loss": {k: v / max(n_batches, 1) for k, v in running_loss.items()}}

    if all_probs:
        probs_np = np.concatenate(all_probs, axis=0)
        targets_np = np.concatenate(all_targets, axis=0)
        result["metrics"] = compute_au_metrics(probs_np, targets_np, au_names=au_names)
    else:
        result["metrics"] = None

    return result

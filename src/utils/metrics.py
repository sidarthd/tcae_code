"""
Metrics matching the paper's evaluation protocol: per-AU F1 (at threshold
0.5 by default) and AUC-ROC, plus their means. Also a helper to compute
BCE pos_weight from a training split, for handling AU class imbalance.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import torch
from sklearn.metrics import f1_score, roc_auc_score


def compute_au_metrics(
    probs: np.ndarray, targets: np.ndarray, au_names: Optional[list] = None,
    threshold: float = 0.5,
) -> dict:
    """probs, targets: (N, num_aus). Returns per-AU and mean F1/AUC.

    AUs with a single class present in `targets` (all-0 or all-1) have
    AUC undefined; we report NaN for that AU and exclude it from the mean,
    matching common practice in the AU-detection literature.
    """
    num_aus = probs.shape[1]
    names = au_names if au_names is not None else [f"AU{i}" for i in range(num_aus)]
    preds = (probs >= threshold).astype(int)

    per_au_f1, per_au_auc = {}, {}
    for i, name in enumerate(names):
        y_true, y_pred, y_prob = targets[:, i], preds[:, i], probs[:, i]
        per_au_f1[name] = f1_score(y_true, y_pred, zero_division=0)
        if len(np.unique(y_true)) < 2:
            per_au_auc[name] = float("nan")
        else:
            per_au_auc[name] = roc_auc_score(y_true, y_prob)

    mean_f1 = float(np.mean(list(per_au_f1.values())))
    valid_aucs = [v for v in per_au_auc.values() if not np.isnan(v)]
    mean_auc = float(np.mean(valid_aucs)) if valid_aucs else float("nan")

    return {
        "per_au_f1": per_au_f1,
        "per_au_auc": per_au_auc,
        "mean_f1": mean_f1,
        "mean_auc": mean_auc,
    }


def compute_pos_weight(all_labels: np.ndarray) -> torch.Tensor:
    """all_labels: (N, num_aus) of 0/1. Returns per-AU pos_weight for
    BCEWithLogitsLoss = (#negatives / #positives), clamped to avoid
    exploding weights on extremely rare AUs."""
    pos = all_labels.sum(axis=0)
    neg = all_labels.shape[0] - pos
    pos = np.clip(pos, a_min=1, a_max=None)  # avoid div-by-zero
    weight = neg / pos
    weight = np.clip(weight, a_min=0.1, a_max=50.0)
    return torch.tensor(weight, dtype=torch.float32)

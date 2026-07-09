"""
Standalone evaluation: loads a checkpoint, runs it on the test split, and
prints a per-AU report in the same format as Tables I-III in the paper.
Also writes a CSV so you can drop the numbers straight into a table.
"""
from __future__ import annotations

import argparse
import csv

import torch

from _common import build_model, build_dataloaders, get_au_names
from src.config import load_config
from src.engine import evaluate
from src.utils.checkpoint import load_checkpoint


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split", default="test", choices=["val", "test"])
    parser.add_argument("--out_csv", default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = cfg.train.device if torch.cuda.is_available() else "cpu"

    loaders = build_dataloaders(cfg, splits=(args.split,), require_labels=True)
    if args.split not in loaders:
        raise RuntimeError(f"No labeled clips found for split='{args.split}'.")
    au_names = get_au_names(cfg)

    model = build_model(cfg).to(device)
    ckpt = load_checkpoint(args.checkpoint, map_location=device)
    model.load_state_dict(ckpt["model"])
    print(f"[info] loaded checkpoint from epoch {ckpt.get('epoch', '?')}")

    result = evaluate(model, loaders[args.split], device, au_names=au_names)
    metrics = result["metrics"]
    if metrics is None:
        print("No labeled samples were found in this split -- nothing to report.")
        return

    print(f"\n=== Results on '{args.split}' split ({cfg.data.dataset_name}) ===")
    print(f"Mean F1:  {metrics['mean_f1']:.4f}")
    print(f"Mean AUC: {metrics['mean_auc']:.4f}\n")
    print(f"{'AU':<8}{'F1':>8}{'AUC':>8}")
    for au in au_names:
        f1 = metrics["per_au_f1"][au]
        auc = metrics["per_au_auc"][au]
        auc_str = f"{auc:.4f}" if auc == auc else "n/a"  # NaN check
        print(f"{au:<8}{f1:>8.4f}{auc_str:>8}")

    if args.out_csv:
        with open(args.out_csv, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["AU", "F1", "AUC"])
            for au in au_names:
                writer.writerow([au, metrics["per_au_f1"][au], metrics["per_au_auc"][au]])
            writer.writerow(["MEAN", metrics["mean_f1"], metrics["mean_auc"]])
        print(f"\n[saved] {args.out_csv}")


if __name__ == "__main__":
    main()

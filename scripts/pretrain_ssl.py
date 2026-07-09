"""
Stage 1 -- self-supervised pretraining on D_U (unlabeled clips).

Only L_rec^S, L_cyc^S, L_cyc^T, L_align are active (lambda_cls forced to 0
regardless of the config, per the paper's Section III-D / V-B).
"""
from __future__ import annotations

import argparse

import torch
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR

from _common import set_seed, build_model, build_dataloaders, build_loss
from src.config import load_config
from src.engine import train_one_epoch, evaluate
from src.utils.checkpoint import save_checkpoint
from src.utils.logger import Logger


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--run_name", default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.run_name:
        cfg.train.run_name = args.run_name
    set_seed(cfg.train.seed)

    device = cfg.train.device if torch.cuda.is_available() else "cpu"
    if device != cfg.train.device:
        print(f"[warn] CUDA not available, falling back to {device}")

    if not cfg.ssl_pretrain.enabled:
        print("[info] ssl_pretrain.enabled=False in config -- nothing to do. "
              "Go straight to scripts/finetune.py.")
        return

    # For SSL pretraining we don't require labels; unlabeled clips are used too.
    loaders = build_dataloaders(cfg, splits=("train", "val"), require_labels=False)
    loss_fn = build_loss(cfg).to(device)
    loss_fn.lambda_cls = 0.0  # no labels used during SSL pretraining

    model = build_model(cfg).to(device)
    optimizer = Adam(model.parameters(), lr=cfg.ssl_pretrain.lr,
                      weight_decay=cfg.train.weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=cfg.ssl_pretrain.epochs)
    logger = Logger(cfg.train.log_dir, cfg.train.run_name + "_ssl")

    best_val = float("inf")
    for epoch in range(cfg.ssl_pretrain.epochs):
        train_metrics = train_one_epoch(
            model, loaders["train"], loss_fn, optimizer, device,
            grad_clip=cfg.train.grad_clip, use_labels=False,
        )
        logger.log_scalars(epoch, "ssl_train", train_metrics)

        if "val" in loaders:
            val_result = evaluate(model, loaders["val"], device, loss_fn=loss_fn)
            val_loss = val_result["loss"]["total"]
            logger.log_scalars(epoch, "ssl_val", val_result["loss"])

            if val_loss < best_val:
                best_val = val_loss
                save_checkpoint(
                    {"model": model.state_dict(), "epoch": epoch, "val_loss": val_loss,
                     "config": args.config},
                    cfg.train.checkpoint_dir + "_ssl_pretrain", "best.pt",
                )

        scheduler.step()
        save_checkpoint(
            {"model": model.state_dict(), "epoch": epoch, "config": args.config},
            cfg.train.checkpoint_dir + "_ssl_pretrain", "last.pt",
        )

    print("[done] SSL pretraining complete. Checkpoints in "
          f"{cfg.train.checkpoint_dir}_ssl_pretrain/")


if __name__ == "__main__":
    main()

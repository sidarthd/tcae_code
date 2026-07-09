"""
Stage 2 -- supervised fine-tuning on D_L.

lambda_cls is linearly annealed from 0 to its configured value over
`finetune.cls_anneal_epochs`, per Section III-D / V-B of the paper.

Also doubles as the ablation-running entrypoint: `--disable_loss` zeroes
out one of {rec_s, cyc_s, cyc_t, align} for the whole run (Table IV),
and `--temporal_encoder {gru,transformer}` overrides the config.
"""
from __future__ import annotations

import argparse

import torch
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR

from _common import set_seed, build_model, build_dataloaders, build_loss, get_au_names
from src.config import load_config
from src.engine import train_one_epoch, evaluate
from src.utils.checkpoint import save_checkpoint, load_checkpoint
from src.utils.logger import Logger


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--init_from", default=None,
                         help="Path to an SSL-pretrained checkpoint (last.pt/best.pt)")
    parser.add_argument("--run_name", default=None)
    parser.add_argument("--disable_loss", choices=["rec_s", "cyc_s", "cyc_t", "align"],
                         default=None, help="Zero out one loss term (Table IV ablations)")
    parser.add_argument("--temporal_encoder", choices=["gru", "transformer"], default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.run_name:
        cfg.train.run_name = args.run_name
    if args.temporal_encoder:
        cfg.model.temporal_encoder = args.temporal_encoder
    set_seed(cfg.train.seed)

    device = cfg.train.device if torch.cuda.is_available() else "cpu"

    loaders = build_dataloaders(cfg, splits=("train", "val", "test"), require_labels=True)
    if "train" not in loaders:
        raise RuntimeError(
            "No labeled training clips found. Fine-tuning requires a manifest "
            "with au_labels populated for the 'train' split."
        )
    au_names = get_au_names(cfg)

    loss_fn = build_loss(cfg, loaders["train"]).to(device)
    if args.disable_loss:
        setattr(loss_fn, f"lambda_{args.disable_loss}", 0.0)
        print(f"[ablation] lambda_{args.disable_loss} forced to 0.0")

    target_cls_weight = loss_fn.lambda_cls
    loss_fn.lambda_cls = 0.0  # will be annealed up below

    model = build_model(cfg).to(device)
    if args.init_from:
        ckpt = load_checkpoint(args.init_from, map_location=device)
        missing, unexpected = model.load_state_dict(ckpt["model"], strict=False)
        print(f"[info] loaded SSL init from {args.init_from} "
              f"(missing={len(missing)}, unexpected={len(unexpected)})")

    optimizer = Adam(model.parameters(), lr=cfg.finetune.lr,
                      weight_decay=cfg.train.weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=cfg.finetune.epochs)
    logger = Logger(cfg.train.log_dir, cfg.train.run_name + "_finetune")

    best_val_f1 = -1.0
    patience_counter = 0

    for epoch in range(cfg.finetune.epochs):
        # Linear anneal of lambda_cls over the first cls_anneal_epochs epochs
        anneal_frac = min(1.0, (epoch + 1) / max(cfg.finetune.cls_anneal_epochs, 1))
        loss_fn.lambda_cls = target_cls_weight * anneal_frac

        train_metrics = train_one_epoch(
            model, loaders["train"], loss_fn, optimizer, device,
            grad_clip=cfg.train.grad_clip, use_labels=True,
        )
        logger.log_scalars(epoch, "ft_train", train_metrics)

        if "val" in loaders:
            val_result = evaluate(model, loaders["val"], device, au_names=au_names, loss_fn=loss_fn)
            logger.log_scalars(epoch, "ft_val", val_result["loss"])
            val_f1 = val_result["metrics"]["mean_f1"] if val_result["metrics"] else -1.0
            print(f"[epoch {epoch}] val mean F1 = {val_f1:.4f}")

            if val_f1 > best_val_f1:
                best_val_f1 = val_f1
                patience_counter = 0
                save_checkpoint(
                    {"model": model.state_dict(), "epoch": epoch, "val_f1": val_f1,
                     "config": args.config, "au_names": au_names},
                    cfg.train.checkpoint_dir, "best.pt",
                )
            else:
                patience_counter += 1
                if patience_counter >= cfg.train.early_stopping_patience:
                    print(f"[early stop] no val F1 improvement for "
                          f"{cfg.train.early_stopping_patience} epochs")
                    break

        scheduler.step()
        save_checkpoint(
            {"model": model.state_dict(), "epoch": epoch, "config": args.config,
             "au_names": au_names},
            cfg.train.checkpoint_dir, "last.pt",
        )

    if "test" in loaders:
        test_result = evaluate(model, loaders["test"], device, au_names=au_names)
        print("\n[final test set results]")
        if test_result["metrics"]:
            print(f"Mean F1:  {test_result['metrics']['mean_f1']:.4f}")
            print(f"Mean AUC: {test_result['metrics']['mean_auc']:.4f}")
            for au, f1 in test_result["metrics"]["per_au_f1"].items():
                print(f"  {au}: F1={f1:.4f}  AUC={test_result['metrics']['per_au_auc'][au]:.4f}")

    print(f"[done] Fine-tuning complete. Best val F1 = {best_val_f1:.4f}. "
          f"Checkpoints in {cfg.train.checkpoint_dir}/")


if __name__ == "__main__":
    main()

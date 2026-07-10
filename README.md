[README.md](https://github.com/user-attachments/files/29854971/README.md)
# tcae_code# Spatiotemporal Facial Action Unit Detection using Twin Cycle Autoencoders for Driver Monitoring

Reference implementation accompanying the paper *"Spatiotemporal Facial Action
Unit Detection using Twin Cycle Autoencoders for Driver Monitoring."*

> **Important:** this repository gives you a complete, runnable training/eval
> pipeline and the exact architecture described in the paper. It does **not**
> ship with data or pretrained weights, and the numbers in the paper were
> illustrative placeholders, not measured results. You will need to (a) point
> the dataset loaders at real DISFA / BP4D / driving data on disk and
> implement the small label-parsing hook for your specific file layout, and
> (b) actually run training to get real numbers. See "Adapting to your data"
> below — that is the one part of this codebase that cannot be generic,
> since DISFA and BP4D are distributed with different label file formats
> depending on the version/license you obtained.

## What's implemented

- **Spatial Cycle Autoencoder (SCA)**: ResNet-18 encoder, decoder, AU-direction
  latent manipulation + re-encode, spatial cycle-consistency loss.
- **Temporal Cycle Autoencoder (TCAE-T)**: Bi-GRU or Transformer encoder over
  a clip of spatial latents, forward-backward decoder, temporal
  cycle-consistency loss.
- **Cross-branch latent alignment loss** coupling the two branches.
- **Attention fusion module** + multi-label AU classification head
  (weighted BCE for class imbalance).
- **Two-stage training**: self-supervised pretraining (reconstruction + both
  cycle losses + alignment, no labels) followed by supervised fine-tuning
  (all losses, classification weight annealed in).
- **Metrics**: per-AU and mean F1, AUC-ROC, following standard AU-detection
  evaluation protocol.
- **Ablation switches**: toggle each loss term / temporal encoder type from
  the config file, matching Table IV in the paper.
- **Inference-latency benchmarking script** for embedded deployment analysis
  (Table V in the paper).

## Repository layout

```
tca_codebase/
├── configs/                # YAML configs: one per dataset + ablations
│   ├── disfa.yaml
│   ├── bp4d.yaml
│   ├── driving.yaml
│   └── ablation_template.yaml
├── src/
│   ├── models/
│   │   ├── spatial.py       # E_S, D_S, AU-direction manipulation
│   │   ├── temporal.py      # E_T (GRU/Transformer), D_T
│   │   ├── fusion.py        # cross-branch alignment + attention fusion
│   │   ├── heads.py         # AU classification head
│   │   └── tca.py           # top-level model wiring everything together
│   ├── losses/
│   │   └── losses.py        # reconstruction, cycle (S/T), alignment, cls
│   ├── data/
│   │   ├── datasets.py      # AUVideoClipDataset (generic, label-hook based)
│   │   ├── transforms.py    # face-aware augmentations
│   │   └── au_sets.py       # AU index definitions per dataset
│   ├── utils/
│   │   ├── metrics.py       # F1 / AUC computation
│   │   ├── checkpoint.py    # save/load
│   │   └── logger.py        # simple CSV + console logger
│   ├── engine.py             # train_one_epoch / evaluate loops
│   └── config.py             # config loading + dataclass schema
├── scripts/
│   ├── pretrain_ssl.py       # Stage 1: self-supervised pretraining on D_U
│   ├── finetune.py           # Stage 2: supervised fine-tuning on D_L
│   ├── evaluate.py           # Standalone evaluation + per-AU report
│   ├── bench_latency.py      # Jetson/GPU latency + FLOPs benchmark
│   └── build_manifest_template.py  # stub for turning raw datasets into manifests
├── tests/
│   └── test_shapes.py        # Sanity-check forward passes / tensor shapes
├── requirements.txt
└── README.md
```

## Installation

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Adapting to your data (the part you must fill in)

Every dataset variant (DISFA, BP4D, your own driving corpus) is loaded
through the same `AUVideoClipDataset` class in `src/data/datasets.py`. It
expects, for each sample, a **manifest CSV** with one row per usable clip:

```
clip_id,frame_paths,au_labels,split
0001,"[""/data/disfa/f1/000012.png"", ..., ""/data/disfa/f1/000027.png""]","[0,1,0,0,1,0,0,0,0,0,1,0]",train
```

- `frame_paths`: JSON list of `k+1` frame paths (a clip), already face-cropped
  and aligned.
- `au_labels`: JSON list of 0/1 occurrence labels, ordered per
  `src/data/au_sets.py`. Leave `au_labels` empty (`[]`) for unlabeled clips
  used only in self-supervised pretraining.
- `split`: `train` / `val` / `test`.

**You need to write one small script per raw dataset** that walks the
official DISFA / BP4D directory structure and label files (these differ by
distributor and license terms, so they are intentionally not hardcoded here)
and emits a manifest CSV in the format above. A stub with the expected
interface is in `scripts/build_manifest_template.py`.

## Running the pipeline

```bash
# Stage 1 — self-supervised pretraining (no labels required)
python scripts/pretrain_ssl.py --config configs/driving.yaml

# Stage 2 — supervised fine-tuning from the pretrained checkpoint
python scripts/finetune.py --config configs/driving.yaml \
    --init_from checkpoints/driving_ssl_pretrain/last.pt

# Evaluation (per-AU F1/AUC report, matches Tables I-III in the paper)
python scripts/evaluate.py --config configs/driving.yaml \
    --checkpoint checkpoints/driving_finetune/best.pt

# Ablations (matches Table IV) — toggle flags in the config or on the CLI
python scripts/finetune.py --config configs/driving.yaml \
    --disable_loss cyc_t --run_name no_temporal_cycle

# Latency benchmark (matches Table V)
python scripts/bench_latency.py --config configs/driving.yaml \
    --checkpoint checkpoints/driving_finetune/best.pt --device cuda
```

## Config-driven ablations

`configs/*.yaml` exposes every switch used in the paper's ablation table:

| Config key | Effect |
|---|---|
| `loss_weights.rec_s` (λ1) | spatial reconstruction |
| `loss_weights.cyc_s` (λ2) | spatial cycle-consistency |
| `loss_weights.cyc_t` (λ3) | temporal cycle-consistency |
| `loss_weights.align` (λ4) | cross-branch alignment |
| `loss_weights.cls` (λ5)  | AU classification (annealed during fine-tuning) |
| `model.temporal_encoder` | `gru` or `transformer` |
| `ssl_pretrain.enabled` | turn self-supervised pretraining on/off |

Set any weight to `0.0` to reproduce the corresponding ablation row.

## Honesty note

This code is a faithful, from-scratch implementation of the architecture
*as described*, so you can generate genuine results. Nothing in this
repository fabricates metrics — `scripts/evaluate.py` only prints numbers it
actually computed from model predictions vs. ground truth in your manifest.

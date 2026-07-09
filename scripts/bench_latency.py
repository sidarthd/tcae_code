"""
Benchmarks model size and end-to-end inference latency/throughput, matching
the format of Table V in the paper. Run this on the actual target hardware
(e.g. a Jetson Xavier NX) to get numbers that mean something -- latency on
a workstation GPU is not representative of embedded deployment.
"""
from __future__ import annotations

import argparse
import time

import torch

from _common import build_model
from src.config import load_config
from src.utils.checkpoint import load_checkpoint


def count_params(model) -> float:
    return sum(p.numel() for p in model.parameters()) / 1e6  # millions


@torch.no_grad()
def benchmark(model, device, clip_len, frame_size, num_warmup=10, num_iters=100):
    model.eval()
    dummy = torch.randn(1, clip_len, 3, frame_size, frame_size, device=device)

    for _ in range(num_warmup):
        model(dummy)
    if device == "cuda":
        torch.cuda.synchronize()

    start = time.perf_counter()
    for _ in range(num_iters):
        model(dummy)
    if device == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - start

    latency_ms = (elapsed / num_iters) * 1000
    fps = 1000.0 / latency_ms
    return latency_ms, fps


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--num_iters", type=int, default=100)
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu"
    if device != args.device:
        print(f"[warn] '{args.device}' unavailable, using '{device}'")

    model = build_model(cfg).to(device)
    if args.checkpoint:
        ckpt = load_checkpoint(args.checkpoint, map_location=device)
        model.load_state_dict(ckpt["model"])

    params_m = count_params(model)
    latency_ms, fps = benchmark(
        model, device, cfg.data.clip_len, cfg.data.frame_size, num_iters=args.num_iters,
    )

    print(f"\n=== Latency benchmark ({cfg.model.temporal_encoder} encoder, "
          f"device={device}) ===")
    print(f"Params:        {params_m:.2f} M")
    print(f"Latency:       {latency_ms:.2f} ms / clip  "
          f"(note: excludes face detection/alignment -- add that stage's "
          f"measured cost separately for an end-to-end figure)")
    print(f"Throughput:    {fps:.2f} FPS")


if __name__ == "__main__":
    main()

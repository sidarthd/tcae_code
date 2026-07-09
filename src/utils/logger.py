from __future__ import annotations

import csv
import os
from pathlib import Path
from typing import Optional


class Logger:
    """Minimal CSV + console logger -- avoids pulling in a heavier
    experiment-tracking dependency for a reference implementation. Swap in
    Weights & Biases / TensorBoard if you prefer; `log_scalars` is the only
    method the training loop calls."""

    def __init__(self, log_dir: str, run_name: str):
        self.dir = Path(log_dir) / run_name
        self.dir.mkdir(parents=True, exist_ok=True)
        self.csv_path = self.dir / "metrics.csv"
        self._header_written = self.csv_path.exists()

    def log_scalars(self, step: int, phase: str, scalars: dict):
        row = {"step": step, "phase": phase, **scalars}
        write_header = not self._header_written
        with open(self.csv_path, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(row.keys()))
            if write_header:
                writer.writeheader()
                self._header_written = True
            writer.writerow(row)
        msg = " | ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}"
                          for k, v in row.items())
        print(msg)

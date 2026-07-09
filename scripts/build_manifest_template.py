"""
Template for turning a raw dataset (DISFA / BP4D / your own driving corpus)
into the manifest CSV format `AUVideoClipDataset` expects.

This is intentionally a *stub*, not a working DISFA/BP4D parser: both
datasets are distributed under research licenses with directory layouts
and label file formats that differ by version/source, so hardcoding a
parser here would likely be wrong for your particular copy. Fill in
`load_raw_annotations()` and `enumerate_clips()` for your data, then run
this script once per dataset to produce data/<name>_manifest.csv.

Expected raw-data assumptions you'll adapt below:
  - Frames are already face-cropped/aligned on disk (see the paper's
    Section IV-C for the preprocessing pipeline: RetinaFace detection +
    landmark alignment + 224x224 crop). If not, add that step here before
    writing frame paths into the manifest.
  - You have, per subject/session, a per-frame or per-interval AU
    occurrence label source (DISFA: per-frame intensity CSVs; BP4D: AU
    occurrence label files per task).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from src.data.au_sets import get_au_set


def load_raw_annotations(raw_root: Path, dataset_name: str) -> dict:
    """Return {subject_id: {frame_idx: {au_id: 0/1, ...}}} (or your own
    intermediate structure). REPLACE THIS with parsing logic for your
    specific copy of DISFA / BP4D / your driving corpus.
    """
    raise NotImplementedError(
        "Implement label parsing for your specific dataset distribution. "
        "See the module docstring for what's expected downstream."
    )


def enumerate_clips(raw_root: Path, annotations: dict, dataset_name: str,
                     clip_len: int, fps_sample: int, val_frac: float = 0.15,
                     test_frac: float = 0.15) -> list[dict]:
    """Slide a window of `clip_len` frames (sampled at `fps_sample`) over
    each subject's frame sequence, pairing each window with the AU label of
    its *last* frame (per the paper's problem formulation, Section III-A).
    REPLACE the frame-path construction with your directory layout.
    """
    raise NotImplementedError(
        "Implement clip windowing for your specific frame directory layout."
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw_root", required=True, help="Path to the raw dataset root")
    parser.add_argument("--dataset_name", required=True, choices=["disfa", "bp4d", "driving"])
    parser.add_argument("--out", required=True, help="Output manifest CSV path")
    parser.add_argument("--clip_len", type=int, default=16)
    parser.add_argument("--fps_sample", type=int, default=10)
    args = parser.parse_args()

    au_set = get_au_set(args.dataset_name)
    print(f"[info] building manifest for {args.dataset_name} with AU set {au_set}")

    annotations = load_raw_annotations(Path(args.raw_root), args.dataset_name)
    rows = enumerate_clips(Path(args.raw_root), annotations, args.dataset_name,
                            args.clip_len, args.fps_sample)

    df = pd.DataFrame(rows)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"[done] wrote {len(df)} rows to {args.out}")
    print(df["split"].value_counts())


if __name__ == "__main__":
    main()

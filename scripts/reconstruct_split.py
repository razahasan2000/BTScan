"""Reconstruct the reproducible fixed stratified 85/15 split used by Round 2.

Reads a Kaggle-style `Training/` directory with one subfolder per class using
torchvision.datasets.ImageFolder ordering. Writes `split.json` with `train_idx`,
`val_idx`, `split_seed`, `note`, matching the verified Round 2 artifact.

Example:
    python scripts/reconstruct_split.py /path/to/kaggle/Training split.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np


def stratified_split(targets, val_frac: float = 0.15, seed: int = 12345):
    """Fixed per-class shuffled split; returns sorted train + validation indices."""
    rng = np.random.default_rng(seed)
    targets = np.asarray(targets)
    train, val = [], []
    for cls in np.unique(targets):
        idx = np.where(targets == cls)[0]
        rng.shuffle(idx)
        n_val = int(round(len(idx) * val_frac))
        val.extend(idx[:n_val].tolist())
        train.extend(idx[n_val:].tolist())
    return sorted(train), sorted(val)


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit("usage: python scripts/reconstruct_split.py /path/to/Training [output.json]")
    train_dir = Path(sys.argv[1])
    output = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("split.json")

    try:
        from torchvision import datasets
    except ImportError as exc:  # pragma: no cover
        raise SystemExit("Install torch + torchvision to scan Kaggle ImageFolder data.") from exc

    train_ds = datasets.ImageFolder(str(train_dir))
    train_labels = np.array([y for _, y in train_ds.samples], dtype=np.int64)
    train_idx, val_idx = stratified_split(train_labels, 0.15, 12345)

    output.write_text(
        json.dumps(
            {
                "train_idx": train_idx,
                "val_idx": val_idx,
                "split_seed": 12345,
                "note": "fixed stratified split reused for all cached-feature runs",
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"classes={train_ds.classes}")
    print(f"train/val={len(train_idx)}/{len(val_idx)}; output={output}")


if __name__ == "__main__":
    main()
"""Small shared helpers (kept free of heavy imports)."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np


def set_global_seeds(seed: int) -> None:
    """Seed Python and NumPy RNGs (PyTorch is seeded in ``train.py``)."""
    random.seed(seed)
    np.random.seed(seed % (2**32 - 1))


def write_json(path: str | Path, payload: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False)
        fh.write("\n")


def read_json(path: str | Path) -> Any:
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def rolling_mean(values: Sequence[float] | Iterable[float], window: int) -> np.ndarray:
    """Trailing rolling mean that tolerates windows larger than the data."""
    arr = np.asarray(list(values), dtype=np.float64)
    if arr.size == 0:
        return arr
    window = max(1, int(window))
    csum = np.cumsum(np.insert(arr, 0, 0.0))
    idx = np.arange(arr.size)
    start = np.maximum(0, idx - window + 1)
    counts = idx - start + 1
    return (csum[1:] - csum[start]) / counts

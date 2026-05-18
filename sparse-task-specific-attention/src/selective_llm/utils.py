"""Small helpers: seeding, param counting, sizing rounding."""

from __future__ import annotations
import random
import numpy as np
import torch
from torch import nn


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def count_params(model: nn.Module) -> tuple[int, int]:
    """(total, trainable) counts, dedup'ing tied parameters."""
    seen: set[int] = set()
    total = 0
    trainable = 0
    for p in model.parameters():
        if id(p) in seen:
            continue
        seen.add(id(p))
        total += p.numel()
        if p.requires_grad:
            trainable += p.numel()
    return total, trainable


def round_to_multiple(x: int, k: int) -> int:
    return ((x + k - 1) // k) * k

"""Attention kernels.

Two kernels, both expecting Q/K/V already shaped (B, H, T, D) — with K and V
already repeated to match the Q head count when GQA is used:

  - `causal_sdpa`: F.scaled_dot_product_attention (FlashAttention/efficient
    when supported). Used when Selective Attention is off.

  - `causal_selective`: manual causal attention with the Selective Attention
    log-space bias `F` from arXiv:2410.02703. The bias is computed from one
    head's existing attention logits (default: head 0, "query head 0" under
    GQA — see `docs/selective_attention.md` [INTERP-1]).

The helper `_build_selection_bias` is exposed for unit tests so we can
inspect the intermediate S and F matrices directly.
"""

from __future__ import annotations
import math
from typing import Optional

import torch
import torch.nn.functional as F
from torch import Tensor


# ---------- baseline ----------

def causal_sdpa(q: Tensor, k: Tensor, v: Tensor, dropout_p: float = 0.0) -> Tensor:
    return F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=dropout_p)


# ---------- selective ----------

def _build_selection_bias(logits: Tensor, selector_head: int = 0) -> tuple[Tensor, Tensor]:
    """Compute Selective Attention's S (selection) and F (accumulated mask).

    `logits` must already have the causal mask applied (j > i positions set
    to -inf). We compute, per the paper:

        S = relu(logits[:, head])         # head's logits as selection signal
        S = S * (1 - I)                    # do not let a token mask itself
        S[..., 0] = 0                      # do not mask the BOS column
        S_shifted[i, j] = S[i-1, j]        # F[i] only sees rows < i
        F = cumsum(S_shifted, dim=-2)

    F has shape (B, T, T) and broadcasts across heads when used.

    S and F are returned in fp32 for numerical stability (cumsums over
    long contexts accumulate error in low-precision dtypes).
    """
    T = logits.shape[-1]
    device = logits.device
    s = F.relu(logits[:, selector_head]).float()  # (B, T, T), >= 0; relu(-inf) -> 0
    off_diag = 1.0 - torch.eye(T, dtype=s.dtype, device=device)
    s = s * off_diag
    s[..., 0] = 0.0
    s_shifted = torch.cat([torch.zeros_like(s[..., :1, :]), s[..., :-1, :]], dim=-2)
    f_mat = torch.cumsum(s_shifted, dim=-2)
    return s, f_mat


def causal_selective(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    *,
    dropout_p: float = 0.0,
    force_disabled: bool = False,
    selector_head: int = 0,
    return_F: bool = False,
):
    """Manual causal attention + Selective Attention log-space bias.

    Args:
        q, k, v: (B, H, T, D). For GQA, K/V must already be repeated to H heads.
        force_disabled: if True, skip the F subtraction entirely (parity mode).
        selector_head: which query head supplies the selection signal (default 0).
        return_F: if True, return (out, F) so tests can inspect F directly.
    """
    B, H, T, D = q.shape
    scale = 1.0 / math.sqrt(D)
    logits = (q @ k.transpose(-2, -1)) * scale
    # Causal mask: positions j > i are -inf.
    mask = torch.ones(T, T, dtype=torch.bool, device=q.device).tril()
    logits = logits.masked_fill(~mask, float("-inf"))

    f_mat: Optional[Tensor] = None
    if not force_disabled:
        _, f_mat = _build_selection_bias(logits, selector_head=selector_head)
        logits = logits - f_mat.unsqueeze(1).to(logits.dtype)  # (B,1,T,T) over (B,H,T,T)

    weights = torch.softmax(logits, dim=-1)
    if dropout_p > 0.0:
        weights = F.dropout(weights, p=dropout_p, training=True)
    out = weights @ v
    if return_F:
        return out, f_mat
    return out

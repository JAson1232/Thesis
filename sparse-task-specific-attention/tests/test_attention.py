"""Attention kernel tests.

Covers:
  - SDPA baseline: shape, causality.
  - Selective Attention:
      * Parity with baseline when force_disabled=True.
      * Parity when head-0 logits are engineered to be ≤ 0 (so relu zeros S).
      * Strict causality is preserved.
      * F[:, :, 0] == 0 (BOS column not masked).
      * S diagonal == 0 (a token does not mask itself).
      * F[0, :] == 0 (first row sees no prior tokens).
      * Hand-crafted F from a known S matches cumsum-of-shift.
"""

from __future__ import annotations
import math
import torch

from selective_llm.attention import (
    causal_sdpa,
    causal_selective,
    _build_selection_bias,
)


# ---------- helpers ----------

def _rand_qkv(B=2, H=4, T=16, D=8, seed=0, dtype=torch.float32):
    g = torch.Generator().manual_seed(seed)
    q = torch.randn(B, H, T, D, generator=g, dtype=dtype)
    k = torch.randn(B, H, T, D, generator=g, dtype=dtype)
    v = torch.randn(B, H, T, D, generator=g, dtype=dtype)
    return q, k, v


# ---------- SDPA baseline ----------

def test_causal_sdpa_shape():
    q, k, v = _rand_qkv()
    out = causal_sdpa(q, k, v)
    assert out.shape == q.shape


def test_causal_sdpa_is_causal():
    q, k, v = _rand_qkv(seed=1)
    out_full = causal_sdpa(q, k, v)
    k2, v2 = k.clone(), v.clone()
    k2[..., 8:, :].add_(7.0)
    v2[..., 8:, :].add_(7.0)
    out_corrupt = causal_sdpa(q, k2, v2)
    torch.testing.assert_close(out_full[..., :8, :], out_corrupt[..., :8, :], atol=1e-5, rtol=1e-5)


# ---------- SA parity ----------

def test_selective_force_disabled_matches_baseline():
    """With force_disabled=True, the SA kernel must equal the SDPA path."""
    q, k, v = _rand_qkv(B=2, H=4, T=32, D=16, seed=42)
    out_sdpa = causal_sdpa(q, k, v)
    out_sa   = causal_selective(q, k, v, force_disabled=True)
    torch.testing.assert_close(out_sdpa, out_sa, atol=1e-5, rtol=1e-5)


def test_selective_zero_gates_via_negative_head0_matches_baseline():
    """When head-0 logits are all <= 0, relu zeros S, so F=0 and SA == baseline."""
    q, k, v = _rand_qkv(B=2, H=4, T=16, D=8, seed=7)
    # Make head 0 produce all-negative dot products: q[:,0]=+e0, k[:,0]=-e0.
    q[:, 0] = 0.0; q[:, 0, :, 0] = 1.0
    k[:, 0] = 0.0; k[:, 0, :, 0] = -1.0
    out_sdpa = causal_sdpa(q, k, v)
    out_sa   = causal_selective(q, k, v, force_disabled=False)
    torch.testing.assert_close(out_sdpa, out_sa, atol=1e-5, rtol=1e-5)


# ---------- SA properties of F / S ----------

def test_selective_F_first_column_zero():
    """The BOS column of F must be exactly zero — SA never masks position 0."""
    q, k, v = _rand_qkv(seed=3)
    _, f_mat = causal_selective(q, k, v, return_F=True)
    assert torch.all(f_mat[..., :, 0] == 0.0).item()


def test_selective_F_first_row_zero():
    """Row 0 of F must be zero — position 0 has no prior tokens to accumulate."""
    q, k, v = _rand_qkv(seed=4)
    _, f_mat = causal_selective(q, k, v, return_F=True)
    assert torch.all(f_mat[..., 0, :] == 0.0).item()


def test_selective_F_is_nonnegative():
    q, k, v = _rand_qkv(seed=5)
    _, f_mat = causal_selective(q, k, v, return_F=True)
    assert (f_mat >= 0).all().item()


def test_selective_S_diagonal_zero():
    """S after construction must have zero diagonal (a token doesn't mask itself)."""
    q, k, v = _rand_qkv(B=1, H=2, T=12, D=4, seed=6)
    T = q.shape[-2]
    scale = 1.0 / math.sqrt(q.shape[-1])
    logits = (q @ k.transpose(-2, -1)) * scale
    mask = torch.ones(T, T, dtype=torch.bool).tril()
    logits = logits.masked_fill(~mask, float("-inf"))
    s, _ = _build_selection_bias(logits, selector_head=0)
    # s[..., i, i] must be 0 for all i.
    diag = torch.diagonal(s, dim1=-2, dim2=-1)
    assert torch.all(diag == 0.0).item()


def test_selective_hand_crafted_shift_and_cumsum():
    """Construct a known logits tensor and verify F matches the spec.

    With H=1, T=4, and chosen logits, S after construction should be:
        S = [[0, 0, 0, 0],   # diag=0, col0=0
             [0, 0, 0, 0],
             [0, l21, 0, 0],
             [0, l31, l32, 0]]
    where l_ij comes from logits[0,i,j] passed through relu. Then F is the
    cumsum-of-shifted version:
        F[0] = [0, 0, 0, 0]
        F[1] = S[0] = [0, 0, 0, 0]
        F[2] = S[0] + S[1] = [0, 0, 0, 0]
        F[3] = S[0] + S[1] + S[2] = [0, l21, 0, 0]
    """
    T = 4
    logits = torch.zeros(1, 1, T, T)
    # Pre-causal-mask values (raw); we'll mask below.
    logits[0, 0, 2, 1] = 0.5
    logits[0, 0, 3, 1] = 1.5
    logits[0, 0, 3, 2] = 2.5
    # Apply causal mask: j > i -> -inf.
    mask = torch.ones(T, T, dtype=torch.bool).tril()
    logits = logits.masked_fill(~mask, float("-inf"))
    s, f_mat = _build_selection_bias(logits, selector_head=0)
    expected_F = torch.tensor(
        [[
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.5, 0.0, 0.0],
        ]],
        dtype=torch.float32,
    )
    torch.testing.assert_close(f_mat, expected_F, atol=0, rtol=0)


# ---------- causality under SA ----------

def test_selective_preserves_causality():
    """Corrupting K/V at positions >= k must not change output at positions < k."""
    q, k, v = _rand_qkv(B=1, H=2, T=16, D=8, seed=11)
    out_full = causal_selective(q, k, v)
    k2, v2 = k.clone(), v.clone()
    k2[..., 8:, :].add_(7.0)
    v2[..., 8:, :].add_(7.0)
    out_corrupt = causal_selective(q, k2, v2)
    torch.testing.assert_close(out_full[..., :8, :], out_corrupt[..., :8, :], atol=1e-5, rtol=1e-5)

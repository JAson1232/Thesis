# Selective Attention — Mechanism Notes

Reference: *Selective Attention Improves Transformer*, Leviathan et al., Google,
arXiv:2410.02703 (v2). These notes summarize the mechanism in our own terms
for Phase 1 implementation. Where the paper is ambiguous (or where our
architecture differs from the paper's), the chosen interpretation is flagged
explicitly with **[INTERP]**.

---

## 1. One-line summary

Selective Attention (SA) is a **parameter-free** modification of causal
self-attention. Each layer derives a soft "this token can be ignored from now
on" signal from one of its existing attention heads, accumulates that signal
into a per-token *masking* score, and subtracts it from the attention logits
before softmax. Tokens that have been heavily masked by earlier tokens
contribute less to later attention — and at inference they can be evicted from
the KV cache.

In equation form (Eq. 1 of the paper):

```
SelectiveAttention(Q, K, V) = softmax( Q Kᵀ / √dₖ  −  F ) · V
```

`F` is an `N × N` non-negative matrix (per layer, broadcast across heads) built
from the same attention computation, with no extra parameters.

---

## 2. How `F` is built (step by step)

Standard causal attention computes per-head logits
`L ∈ ℝ^{B × H × N × N}` and then `softmax(L) · V`. Selective attention adds the
following before the softmax:

1. **Pick a selection source.** Take the logits of one head — by default
   head 0 — as the raw selection signal:
   `S = L[:, 0, :, :]   # shape (B, N, N)`
   The same head still participates in attention as usual; we only *read* its
   logits.
2. **Keep only positive masking:** `S = relu(S)`. SA can only suppress, never
   amplify.
3. **Do not mask the BOS column:** `S[..., 0] = 0`. The first position is a
   privileged anchor token.
4. **Do not let a token mask itself:** `S = (1 − I) ⊙ S`.
5. **Shift so each row masks only strictly future tokens:**
   `S = roll(S, shift=1, dim=-2);  S[..., 0, :] = 0`.
   After this shift, `S[i, j]` represents "how much earlier-token *i−1* tells
   us to discount token *j* when computing attention at position *i* or later".
6. **Accumulate along the query axis (cumulative sum over rows):**
   `F = cumsum(S, dim=-2)`.
   So `F[i, j] = Σ_{k ≤ i−1} S[k, j]` (after the shift step), i.e. the sum of
   all prior tokens' "please ignore j" votes.
7. **Subtract `F` from the attention logits before softmax**, broadcasting
   across heads:
   `L′ = L − F.unsqueeze(head_dim)`,
   then `Attn = softmax(L′) · V`.

The causal mask is applied normally; `F` is non-negative, so subtracting it
only ever *reduces* attention to the masked tokens — it never violates
causality and it never re-enables masked-out future positions.

---

## 3. Properties worth remembering

- **Parameter overhead: zero.** No new projections, no new norms.
- **Compute overhead: O(H · N²)** extra ops per layer (a cumsum and an
  elementwise add), which is negligible relative to the standard O(d · N²)
  attention.
- **Per-layer, head-shared.** Each layer has its own `F` derived from its own
  head 0; all heads in that layer share the same `F`.
- **Anchor invariant.** Position 0 (the BOS) is never masked. Tokens at later
  positions can be masked by *earlier* tokens but not by themselves.
- **Strictly causal.** `F[i, j] != 0` only requires data from rows `< i`, so
  causality is preserved.
- **Inference pruning.** Once `F[i, j]` exceeds a threshold τ, the contribution
  of key/value `j` to all positions `≥ i` is bounded above by `exp(−τ)`. The
  paper uses this to evict KV entries (see §5).

---

## 4. Optional auxiliary memory loss

The paper offers an auxiliary loss that pushes the model to mask aggressively
so the KV cache can be pruned more:

```
L_mem = L_LM + ε · ( Σ_l max_i M_i^l ) / (L · n_nonpad)
M_i^l ≈ i − Σ_{k=1}^{i} min(F_{i,k}^l, τ) / τ
```

with `ε = 0.1`, `τ = 1`. This is **optional**; we will not include it in the
first SA toggle. It can be enabled later via config.

---

## 5. Inference-time context pruning (out of scope for Phase 1)

The paper describes a per-layer KV-budget search (Section 4) and an eviction
rule ("when adding a new token, drop the cached token with the largest
`F[i, j]`"). For Phase 1 we **train** with SA; we do not implement KV pruning
or budget search yet. Pruning will be added in a later phase when we are
benchmarking inference quality.

---

## 6. Differences vs. our baseline architecture

The paper uses a *non-Llama* baseline (learned positional embeddings,
multi-head attention with QK-norm, SwiGLU, RMSNorm, no biases). Our Phase 1
baseline is Llama-style: **RoPE**, **Grouped-Query Attention**, RMSNorm,
SwiGLU, tied embeddings. SA does not interact with the FFN or the positional
encoding, so RoPE is a straightforward swap. GQA needs an interpretation
choice — see [INTERP-1] below.

---

## 7. Interpretation choices and open questions

### [INTERP-1] "Head 0" under Grouped-Query Attention

The paper uses standard MHA where every head has its own (Q, K). Under GQA,
there are `H_q` query heads and `H_kv < H_q` key/value heads. We interpret
"head 0" as **query head 0**: the selection logits are

```
S = (Q[:, 0, :, :] · K[:, group_of(0), :, :]ᵀ) / √dₖ
```

i.e. the logits of the first query head, computed against the KV head that
query head 0 is grouped to. This matches the paper's "reuse one head's
existing logits" intent. **Alternative**, if you prefer purity: use all `H_q`
heads in the first KV group and average their logits to form `S`. Default:
the first option; configurable.

### [INTERP-2] Cross-document attention inside a packed sequence

Common pretraining packs multiple short documents into a 2048-token sequence
separated by EOS. The paper trains one document per sample and treats
position 0 as BOS. With packing, "position 0" of the packed sequence is the
only privileged anchor under the paper's rule. We will:

- **Default (Phase 1):** treat the packed sequence as a single stream; only
  the first position is BOS-protected. SA may legitimately mask tokens
  belonging to earlier documents — that is consistent with the paper.
- **Future option:** add a doc-aware reset of `F` at EOS boundaries.

We do **not** add a cross-document attention block-mask in Phase 1 (standard
nanoGPT-style packing), so the baseline and SA see the same data.

### [INTERP-3] What "gates forced to 1" means for the parity test

The user's hard requirement is "SA must be mathematically equivalent to the
baseline when the SA gates are forced to 1". In SA's formulation there are no
explicit multiplicative gates; instead, `F = 0` corresponds to *no masking*,
which is the multiplicative-gate-equal-to-one regime. The parity test will
therefore: take a model with identical weights, run a forward pass with and
without `F` zeroed, and assert that logits match to within fp32 atol.

Concretely we expose a config flag `selective_attention.force_disabled: bool`
that bypasses the `F` subtraction; the parity test toggles this flag with
fixed weights and fixed input.

### [INTERP-4] FlashAttention path

`F.scaled_dot_product_attention` does not allow a custom additive bias matrix
on all backends; the Flash path in particular only takes the causal flag. SA
needs the raw logits before softmax. Phase 1 uses two attention
implementations:

- **Baseline:** `F.scaled_dot_product_attention` (FlashAttention when
  available).
- **Selective:** manual matmul → bias subtract → softmax → matmul. We compile
  it with `torch.compile`; we accept the ~1.5–2× slowdown vs Flash for now.

This split is contained in `src/selective_llm/attention.py`.

### [INTERP-5] Initialization

The paper does not describe any special init. We initialize the standard
transformer normally. Head 0's logits start near zero; after the ReLU/cumsum,
`F` also starts near zero, so SA is *approximately* the baseline at step 0
and learns to mask. No "zero-init" trick is needed.

---

## 8. What the implementation must guarantee

- `F` has shape `(B, 1, N, N)` (head-broadcast) and is non-negative.
- The shift + cumsum is implemented exactly as in §2 (off-by-one matters; we
  test it).
- BOS column and diagonal are zero post-construction.
- With `force_disabled=True` (or `F` manually zeroed), the SA path returns
  bit-exact-ish (fp32 atol < 1e-5) the same logits as the baseline path on
  the same weights.
- Per-layer; head 0 of *that layer* drives `F` of *that layer*.
- Causal mask is still applied.

These are the basis of the tests in `tests/test_attention.py`.

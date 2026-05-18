# Spectral LoRA: Design Notes

Companion to `spectral_lora.py`. This document covers the *why* — the math behind
each spectral metric, the rank-allocation algorithm, the comparison protocol,
and the pitfalls you'll hit during the experiments.

---

## 1. Background: why this matters

Standard LoRA replaces a fine-tuning update `W ← W + ΔW` (where `ΔW ∈ ℝ^{d_out×d_in}`,
~`d² = millions of parameters per layer`) with a low-rank approximation:

```
ΔW = (α / r) · B · A     where A ∈ ℝ^{r × d_in},  B ∈ ℝ^{d_out × r}
```

So per layer, you train `r·(d_in + d_out)` params instead of `d_in·d_out`. With
`r=8` on a 1024-dim Linear that's 16k vs. 1M — a 64× saving.

**The standard practice is to set `r` to the same value (e.g. 4, 8, 16) for every
target layer.** This is the assumption your thesis challenges.

The hypothesis: layers don't all need the same rank. An attention output projection
in layer 23 may be doing something genuinely high-rank (rich semantics), while a
FFN down-projection in layer 2 might be near-rank-deficient (simple linear mixing).
A uniform allocation **wastes budget** on layers that don't need it and **starves**
layers that do.

If we can *measure* the per-layer intrinsic rank from the pretrained weights
themselves — before any fine-tuning — we can allocate the LoRA budget where it'll
actually help.

---

## 2. The spectral metrics

Given a 2-D weight matrix `W ∈ ℝ^{m×n}`, compute the SVD:

```
W = U Σ Vᵀ,    Σ = diag(σ_1, σ_2, ..., σ_min(m,n)),    σ_1 ≥ σ_2 ≥ ...
```

The singular value spectrum tells us how much "information" lives in each
direction. A matrix with one huge singular value and many tiny ones is effectively
low-rank; a matrix with a flat spectrum is full-rank in a meaningful sense.

`compute_spectral` in the code returns four estimators:

### 2.1 Stable rank
```
stable_rank(W) = ‖W‖_F² / σ_max² = Σ σ_i² / σ_1²
```
- Always between 1 and `rank(W)`.
- Robust to noise (uses squared values; the long tail contributes little).
- Cheap.
- Tends to **underestimate** intrinsic rank when there's a heavy head of singulars.

### 2.2 Effective rank (Roy & Vetterli, 2007)
```
p_i = σ_i / Σ_j σ_j
H(p) = −Σ p_i log p_i
effective_rank(W) = exp(H(p))
```
- Information-theoretic: how "spread out" is the singular value mass?
- Ranges from 1 (one nonzero singular) to `rank(W)` (uniform spectrum).
- More sensitive to the long tail than stable rank.

### 2.3 Soft rank (count above threshold)
```
soft_rank(W) = #{ i : σ_i / σ_max > τ }
```
- Just count singulars above a relative threshold (e.g. τ=0.01).
- Simple, interpretable, but threshold is arbitrary — sweep `τ ∈ {0.001, 0.01, 0.05}`.

### 2.4 Energy rank
```
energy_rank_99(W) = min { k : Σ_{i≤k} σ_i² ≥ 0.99 · Σ σ_i² }
```
- "How many singulars carry 99% of the Frobenius energy?"
- Directly answers: how much would I lose by truncating to rank k?
- The closest analog to what LoRA is *actually doing* (a low-rank update
  approximating a fine-tuning delta).

> **Recommendation:** report all four in your thesis. Don't pick one a priori.
> One of your contributions can be: *which spectral metric best predicts where
> LoRA budget should go?* That's a real question, and reporting it costs you
> nothing extra.

### A subtle point — measure the *trained* spectrum

A randomly initialized weight is roughly Gaussian; its singular values follow
a Marchenko–Pastur distribution and the spectrum is uninformative about anything.
**You must compute spectra on the pretrained model**, not at init. If you can,
also compute spectra at *intermediate* checkpoints — the way the spectrum
evolves during pretraining is itself interesting (and arguably the right thing
to predict from).

---

## 3. Rank allocation under a budget

You fix a **total rank budget** `B = Σ_i r_i` (sum of LoRA ranks across all
target layers). This is what makes the comparison fair: standard LoRA at uniform
`r* = B/L` has the same budget. Without this constraint you're just comparing
"more params" vs. "fewer params".

`allocate_ranks` does:

1. Reserve a floor: every layer gets at least `min_rank` (default 1).
2. Distribute the remaining budget proportional to the chosen metric:
   ```
   r_i = min_rank + round( (B − L·min_rank) · s_i / Σ s_j )
   ```
3. Repair rounding so the totals match exactly.

Open design questions worth ablating in the thesis:

- **Linear vs. nonlinear allocation:** does `r_i ∝ s_i` or `r_i ∝ s_i^{0.5}`
  (sqrt — shrinks differences) or `r_i ∝ s_i^2` (sharpens differences) work better?
- **Per-module-type budgets:** do attention layers get one pool and FFN layers
  another? Mixing them assumes they're commensurable; they may not be.
- **Should you exclude the embedding / unembedding?** Standard LoRA usually does;
  worth being explicit.

---

## 4. The training loop (`fine_tune`)

Nothing exotic — once you've injected `LoRALinear` modules and frozen the rest:

```python
optim = AdamW(only the params with requires_grad=True, lr=...)
for step in 1..N:
    x, y = sample_batch(...)
    with autocast(bfloat16):
        _, loss = model(x, y)
    loss.backward()
    clip_grad_norm_(trainable_params, 1.0)
    optim.step()
```

A few things to be deliberate about:

- **Trainable params only.** Pass the filtered list to both AdamW and to
  `clip_grad_norm_`. The frozen base shouldn't see grad clipping or weight decay.
- **Weight decay = 0** on LoRA factors is usually fine; the low rank itself
  is a strong regularizer.
- **LR is much higher than for full fine-tuning.** LoRA factors start near-zero;
  3e-4 to 1e-3 is typical, vs. 5e-5 for full FT.
- **α / r scaling** keeps the magnitude of `ΔW` roughly invariant to your choice
  of `r`. The sketch defaults to `α = r`, so the scaling factor `α/r = 1`. If
  you sweep ranks, you may want to fix `α` instead — that's a deliberate choice,
  not a bug, but document it.

---

## 5. The experimental protocol

This is the critical bit. To make a defensible claim of "Spectral LoRA > standard
LoRA," your comparison has to control for everything *except* the allocation.

### 5.1 Fix the total LoRA parameter budget

Spectral LoRA with `total_rank_budget = L · r*` and standard LoRA with uniform
`r = r*` have the **same number of trainable parameters** (same total rank).
This is the headline comparison.

Sweep multiple budgets: e.g. `B ∈ {L·2, L·4, L·8, L·16, L·32}` so you can plot
val-loss vs. budget for both methods. The per-budget story is more convincing
than a single point.

### 5.2 Match every other hyperparameter

Same LR schedule, same warmup, same weight decay, same dropout, same eval
protocol, same seed (or report mean over ≥3 seeds). The only variable is the
rank allocation.

### 5.3 Measure the right things

Primary:
- Validation loss / BPB (perplexity for non-byte models).
- Convergence rate: val loss at fixed step counts (1k, 5k, 10k, ...).

Secondary:
- Spectrum of the *learned* `BA` per layer — does it confirm the allocation
  was useful? (If you allocated rank 32 to a layer and only 4 singulars are
  nontrivial in the trained adapter, you wasted 28.)
- Allocation correlation with metric: did the "high stable rank" layers actually
  end up using their budget?
- Sensitivity to the choice of metric (stable vs. effective vs. soft vs. energy).

Tertiary (downstream task):
- Whatever your fine-tuning target is (tool calls, domain adaptation, etc.).

### 5.4 Baselines to include

You want at least three points of comparison:

1. **Uniform LoRA** at the matched budget. The headline competitor.
2. **Random allocation** at the matched budget (sample `r_i` from a Dirichlet,
   re-run with several seeds). This is your "is the spectrum signal real, or
   does any non-uniform allocation help?" sanity check. **Skipping this is
   the most common reviewer complaint.**
3. **AdaLoRA / dynamic-rank methods** if you can afford it. AdaLoRA adapts rank
   *during* training using SVD of the LoRA factors themselves; it's the closest
   prior art and an obvious ablation a reviewer will ask about.

---

## 6. What to actually run, and in what order

1. Run `train_runpod.py` to get a base checkpoint.
2. Run `spectral_lora.py --mode spectral` once to dump the analysis. Eyeball
   the per-layer metrics: do they vary meaningfully? If every layer has stable
   rank within 10% of the others, the whole hypothesis is dead in the water
   for this base model — try a deeper model, or be honest about the negative
   result. (This is a *real* outcome and worth reporting.)
3. Pick a budget grid `B ∈ {64, 128, 256, 512}` (or whatever fits your layer
   count), run uniform vs. spectral at each, with 3 seeds each. That's
   `4 budgets × 2 methods × 3 seeds = 24 runs`. Plan for it.
4. Add the random-allocation baseline at one or two budgets.
5. Optional: ablate the spectral metric (stable / effective / soft / energy)
   at one budget.

---

## 7. Pitfalls

- **Spectrum on init ≠ spectrum after pretraining.** Always analyze the trained
  base.
- **Embedding/unembedding matrices** have very different shapes and roles than
  internal Linears; don't mix them into the allocation pool unless you mean to.
- **Bias terms** are not part of LoRA — they're just frozen. Don't accidentally
  count them.
- **Different layer shapes mean equal `r` ≠ equal params.** A LoRA adapter on
  a `4·d × d` FFN matrix has more params than one on a `d × d` projection at
  the same `r`. If you care about *parameter* budget rather than *rank* budget,
  use `B_param = Σ r_i (d_in_i + d_out_i)` as your constraint instead.
- **`α/r` scaling interacts with LR.** When you sweep ranks, decide whether to
  fix `α` or fix `α/r`, and be consistent.
- **`torch.compile` and module surgery don't always play nicely.** The base
  checkpoint may have `_orig_mod.` prefixes; the sketch strips them. If you
  re-`compile` after injection, you may hit recompilations on every eval.
- **Frozen ≠ no grad memory.** Frozen params still flow grads through autograd
  for the activations behind them. Memory savings come from not storing optimizer
  states, not from skipping the backward pass.

---

## 8. What this *isn't*

This sketch deliberately omits things you'd want for a final implementation:

- No checkpoint loading/saving for the LoRA adapters themselves.
- No support for merging the adapter back into the base (`W ← W + (α/r)BA`).
- No multi-GPU.
- No proper logging (W&B / TensorBoard) — just stdout.
- No support for non-`nn.Linear` targets (e.g. Conv1D in HF GPT-2, which is
  transposed relative to nn.Linear and needs a wrapper).
- No quantization (QLoRA-style 4-bit base) — orthogonal but commonly combined.

Add these as needed; the core five components (`LoRALinear`,
`compute_spectral`, `allocate_ranks`, `inject_lora`, `fine_tune`) are the
contribution.

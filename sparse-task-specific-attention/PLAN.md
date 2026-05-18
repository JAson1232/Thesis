# Phase 1 Build Plan

Goal: a clean, hackable codebase that trains a Llama-style ~320M baseline
(target ≤ 350M per user) and the same model with **Selective Attention**
(arXiv:2410.02703) as a config toggle, on FineWeb-Edu, with lm-eval-harness
wired in. Foundations for Phases 2–4 (goal conditioning, MoD, consolidation
memory) should be obvious extension points, but are out of scope.

This plan is the contract for what gets built in this session. It is meant
to be reviewed before any model code is written.

---

## 0. Hardware (read this first)

Two machines in play:

- **Development / smoke tests: NVIDIA GTX 1660, 6 GB, compute capability 7.5
  (Turing).** Used for editing, unit tests, the 10M smoke run, and
  correctness checks on the larger config (param count, single fwd/bwd at
  reduced batch/seq). No bf16 on Turing → smoke config defaults to
  `precision: fp16` (autocast + GradScaler).
- **Training: NVIDIA RTX PRO 6000 (Blackwell, 96 GB).** This is where the
  ~320M run actually trains. Native bf16, fp8 capable, FlashAttention
  available, massive VRAM headroom. The full-size config defaults to
  `precision: bf16` and a single-GPU recipe — no DDP needed unless we want
  multi-GPU later. 96 GB lets us run reasonable per-device batch sizes
  (target ≥ 32 sequences of 2048 tokens for the full config).

The configs are written so the same files work on both machines: precision,
batch size, and `torch.compile` are all in YAML; nothing is hardcoded to a
particular GPU.

---

## 1. Repository layout

```
selective_llm/
├── README.md                       # what, how to run, hardware honesty
├── PLAN.md                         # this file
├── pyproject.toml                  # deps + console scripts
├── configs/
│   ├── smoke_10m.yaml              # ~10M, fits on 6 GB, < 10 min
│   ├── base_320m.yaml              # ~320M Llama-style, target config
│   └── base_320m_sa.yaml           # same model with selective attention on
├── src/selective_llm/
│   ├── __init__.py
│   ├── config.py                   # dataclasses + YAML loader
│   ├── model.py                    # Llama-style decoder
│   ├── attention.py                # baseline (SDPA) + selective variants
│   ├── data.py                     # FineWeb-Edu streaming + token cache
│   ├── train.py                    # AdamW, cosine, DDP, ckpt, wandb/JSONL
│   ├── eval.py                     # lm-eval-harness adapter + perplexity
│   └── utils.py                    # logging, MFU, seeds, etc.
├── docs/
│   └── selective_attention.md      # already written
└── tests/
    ├── test_attention.py           # parity, causality, shape, BOS/diag
    ├── test_model.py               # param count, fwd/bwd shapes
    └── test_data.py                # packing correctness, BOS handling
```

Single-file-readable: `model.py` and `attention.py` are each one file you
can hold in your head, nanoGPT-style.

---

## 2. Architectural choices

Llama-style decoder-only transformer:

- **RMSNorm** (pre-norm).
- **SwiGLU FFN** with hidden multiplier 8/3 rounded to multiple of 64.
- **Rotary positional embedding** on Q and K (no learned PE, no ALiBi).
- **Grouped-Query Attention** (default 4 KV heads).
- **Tied input/output embeddings.**
- **No biases anywhere** (Llama convention).
- **FlashAttention** via `F.scaled_dot_product_attention` for the baseline
  path. SA uses a manual attention path (see [INTERP-4] in
  `docs/selective_attention.md`).
- **`torch.compile`** is opt-in via config (default on for the baseline,
  default off for SA until we confirm cumsum compiles cleanly).

### Param targets

`smoke_10m` (debug):
- d_model = 256, n_layers = 6, n_heads = 8, n_kv_heads = 2,
  vocab = 50,257 (GPT-2 BPE), seq = 1024.
- Embedding (tied) dominates: 50,257 × 256 ≈ 12.9M (tied means one copy).
- Transformer body: ~3–4M.
- **Total: ~15–18M.** Will retune to land near 10M (probably
  d_model=192 with smaller vocab; final numbers go in the config and the
  param-count test).

`base_320m` (target, user confirmed ≤ 350M budget is fine):
- d_model = 1024, n_layers = 24, n_heads = 16, n_kv_heads = 4,
  vocab = 50,257 (GPT-2 BPE), seq = 2048, d_ff_mult = 8/3 rounded to 64
  (d_ff = 2752).
- Per-layer attention: Q 1024² + K 1024×256 + V 1024×256 + O 1024² ≈ 2.62M.
- Per-layer FFN (SwiGLU has 3 mats): 3 × 1024 × 2752 ≈ 8.45M.
- Per-layer norms: 2 × 1024 ≈ 2 K.
- 24 layers ≈ 265.9M.
- Final RMSNorm: 1 K.
- Embedding (tied): 50,257 × 1024 ≈ 51.5M.
- **Total ≈ 317M**, well under the 350M ceiling. The param-count test
  asserts within ±1% of this target.

These numbers are committed only after the model is written and counted.
The configs and tests are the source of truth.

---

## 3. Data pipeline

- **Tokenizer:** `tiktoken` GPT-2 BPE (50,257 tokens). Swappable behind a
  small adapter (`tokenizer.encode`, `tokenizer.decode`, `tokenizer.eot`).
- **Source:** HuggingFace `HuggingFaceFW/fineweb-edu`, the `sample-10BT`
  config (the 10B-token sample). Streamed; no full download.
- **Packing:** Tokenize each document, append EOT (50,256), accumulate into
  a flat buffer, slice into fixed-length `seq_len` examples. Standard
  nanoGPT packing — no cross-doc attention mask (see [INTERP-2] in the SA
  doc).
- **Caching:** Tokenized chunks written to local shards
  (`.bin` files of uint16 token IDs, plus a `.meta.json`). Each shard is
  ~100M tokens. Workers re-read shards round-robin; once enough shards exist
  the streamer stops fetching from HF. Shard path is configurable.
- **DDP:** Each rank reads a different shard offset; shard list is sharded
  by `rank % world_size`.

---

## 4. Training loop

- **Optimizer:** AdamW, β=(0.9, 0.95), weight_decay=0.1, eps=1e-8. Decoupled
  decay (norm/bias-style params excluded from WD).
- **Schedule:** linear warmup (default 1000 steps) → cosine decay to 10% of
  peak LR. Peak LR is in the config.
- **Gradient clipping:** global-norm 1.0.
- **Mixed precision:** controlled by `precision: fp16 | bf16` in config.
  Smoke config defaults to `fp16` (Turing dev box, no bf16). The 320M
  config defaults to `bf16` (RTX PRO 6000 Blackwell, native bf16). fp16
  uses GradScaler; bf16 uses plain autocast.
- **Grad accumulation:** configurable. The 96 GB RTX PRO 6000 lets us run
  large per-device batches without much accumulation; default for the
  320M config targets ~0.5M tokens/step.
- **DDP:** code path is built but Phase 1 runs single-GPU on the
  RTX PRO 6000. DDP support is tested with `world_size=1` locally; full
  multi-GPU is a Phase 2+ concern.
- **Checkpointing:** every N steps (configurable), saves model state, optim
  state, scheduler step, RNG state, and the resolved config. Resume reads
  the same file.
- **Logging:** wandb if `WANDB_API_KEY` is in env, else JSONL to
  `runs/<run-name>/log.jsonl`. Fields: step, loss, lr, grad_norm,
  tokens_per_sec, mfu, gpu_mem.

### MFU

We log model FLOPs utilization (Chinchilla-style 6·N·tokens estimate
divided by GPU peak FLOPs) for sanity. The peak is hardware-specific and
read from a small table; unknown GPUs log `mfu=nan`.

---

## 5. Selective Attention integration

Two attention implementations live in `attention.py`:

1. `causal_sdpa(Q, K, V)` — wraps
   `F.scaled_dot_product_attention(..., is_causal=True)`.
2. `causal_selective(Q, K, V, force_disabled: bool)` — manual attention
   with the SA log-space bias `F` as described in
   `docs/selective_attention.md`. When `force_disabled=True`, `F` is
   skipped and this function returns the same result as `causal_sdpa`
   to within fp32 atol.

The model has one knob: `selective_attention.enabled: bool` (default
False) and `selective_attention.force_disabled: bool` (test/parity only).
When enabled, *all* layers use the selective path; per-layer toggle is a
future option, not Phase 1.

### Tests for SA

`tests/test_attention.py` covers:
- **Parity:** with random weights and `force_disabled=True`, selective ==
  baseline elementwise (fp32, atol=1e-5).
- **Zero gates:** Force `S` to zero by clamping head-0 logits to a large
  negative number pre-ReLU; check selective == baseline.
- **Causality:** Selective attention output for the first `k` positions is
  unchanged when later positions of the input are corrupted.
- **BOS unmasked:** The first key column of `F` is exactly zero.
- **Diagonal:** `F[i, i]` is exactly zero.
- **Shift correctness:** A handcrafted `S` with a known pattern produces
  the exact expected `F` after shift+cumsum.

---

## 6. Evaluation

- **Perplexity** on a held-out FineWeb-Edu slice (computed inline at
  checkpoint time).
- **lm-evaluation-harness** (`eleuther`'s `lm_eval` 0.4+) via a small
  `HFLM`-style wrapper that loads our checkpoint into a thin module
  exposing the harness's expected interface. Benchmarks: `hellaswag`,
  `arc_easy`, `arc_challenge`, `piqa`, `winogrande`. Results written to
  `runs/<name>/eval/<step>.json`.
- We note in the README that **a 250M model trained on a small budget will
  score near random on most of these**; that's expected, the value is the
  numbers being reproducible and the delta SA-vs-baseline being trackable.

---

## 7. Build order

The order is intentional — every step ends with something runnable and
tested.

1. **Repo skeleton:** `pyproject.toml`, package layout, `pytest` set up. No
   model code yet.
2. **Model + baseline attention:** `model.py` + `attention.py` (SDPA path
   only). Tests: param count for `smoke_10m`, forward/backward at small
   shapes.
3. **Smoke training loop:** `train.py` minimal (single GPU, no DDP, no
   wandb), random/synthetic data, prove loss goes down on a memorized tiny
   stream. This is the "does the autograd graph work" test before data.
4. **Data pipeline:** `data.py` with FineWeb-Edu streaming + shard
   caching. Test on a tiny shard. Hook into `train.py`.
5. **Smoke training on real data:** 1000 steps on `smoke_10m`, confirm
   loss decreases sanely. Save a checkpoint.
6. **Selective attention path:** add `causal_selective` to `attention.py`,
   wire `selective_attention.enabled` through `model.py` and config.
   Implement all SA tests. Train smoke_10m with SA enabled for a few
   hundred steps; check loss curve looks reasonable.
7. **Full training infra:** DDP, mixed precision config switch,
   checkpoint/resume, wandb/JSONL logging, MFU.
8. **`base_320m` config:** param count test passes ±1% of 317M; locally
   we confirm it builds and one step runs at small batch/seq. The full
   training run is for the RTX PRO 6000, not done in this session.
9. **Eval harness integration:** `eval.py` with `lm_eval` wrapper; run on
   the smoke checkpoint; confirm a results JSON is produced.
10. **README:** runbook, hardware caveats, how to flip SA on, expected
    smoke-test numbers.

If we hit a wall on any step, stop and surface it.

---

## 8. Things explicitly deferred

- KV-cache pruning at inference (SA paper §4): Phase 1 trains SA but does
  not implement budget search or eviction.
- The SA paper's auxiliary memory loss: optional, not in Phase 1.
- Phases 2–4 (goal conditioning, MoD, consolidation memory).
- FSDP / ZeRO / multi-node.
- Distillation, RLHF, inference serving, web UI.

---

## 9. Resolved decisions (from user, 2026-05-15)

1. **Training hardware: NVIDIA RTX PRO 6000 (Blackwell, 96 GB)** for the
   full-size run; GTX 1660 (6 GB) for development and smoke tests. →
   `smoke_10m.yaml` defaults `precision: fp16`; `base_320m*.yaml` default
   `precision: bf16`.
2. **Param budget: ≤ 350M.** Plan lands at ~317M with d_model=1024,
   n_layers=24, n_heads=16, n_kv_heads=4, GPT-2 vocab, d_ff_mult=8/3. No
   need to shrink layers or FFN.
3. **SA "head 0" under GQA: query head 0 vs its grouped KV head.**
   `S = (Q[:, 0] · K[:, group_of(0)]ᵀ) / √dₖ`. Single implementation, no
   selector config option in Phase 1.
4. **Packing: standard nanoGPT-style.** Docs concatenated with EOS, no
   cross-doc attention block-mask. Only sequence position 0 is BOS-protected.
5. **Tokenizer: GPT-2 BPE via `tiktoken`** (50,257 tokens). Behind a thin
   adapter so it's swappable later.

These are now the committed defaults for Phase 1. They are surfaced in
`docs/selective_attention.md` and in the memory file
`project_sa_interpretation.md`.

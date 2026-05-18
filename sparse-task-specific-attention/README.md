# selective-llm

Phase 1 of a thesis on small language models (~320M) that learn *when* to
attend. The repo trains a Llama-style decoder baseline and the same model
with **Selective Attention** (Leviathan et al., 2024,
[arXiv:2410.02703](https://arxiv.org/abs/2410.02703)) toggled by config,
on FineWeb-Edu, with `lm-evaluation-harness` wired in.

Companion docs:
- `PLAN.md` — what gets built, in what order, with the resolved design
  decisions baked in.
- `docs/selective_attention.md` — paper mechanism re-derived in this
  repo's terms, with five `[INTERP-x]` flags where the paper is silent.

## Status

Phase 1 deliverables are complete (architecture, data pipeline, SA
toggle, eval adapter). What's left is **running it** on a GPU:

- ✅ 26 unit tests pass on CPU (`pytest -q`).
- ✅ Synthetic smoke memorizes a fixed batch (loss 10.88 → 0.02 in 40 steps).
- ⏳ Real training on the RTX PRO 6000 — manual trigger, see below.
- ⏳ lm-eval-harness on a real checkpoint — manual trigger.

---

## Repository layout

```
sparse-task-specific-attention/
├── README.md                       # this file
├── PLAN.md                         # build plan + resolved decisions
├── pyproject.toml                  # deps, console scripts
├── configs/
│   ├── smoke.yaml                  # ~15.7M, GPT-2 vocab dominates
│   ├── base_320m.yaml              # ~317M baseline
│   └── base_320m_sa.yaml           # same model with SA on
├── src/selective_llm/
│   ├── config.py                   # dataclass config + YAML loader
│   ├── model.py                    # Llama-style decoder, single file
│   ├── attention.py                # SDPA + Selective Attention kernels
│   ├── data.py                     # FineWeb-Edu streaming + shard cache
│   ├── train.py                    # AdamW + cosine + AMP + ckpt + DDP
│   ├── eval.py                     # lm-eval-harness adapter
│   └── utils.py                    # seed, param counter, rounding
├── docs/
│   └── selective_attention.md      # SA mechanism notes
└── tests/                          # pytest, lives next to features
```

---

## Hardware reality

- **Dev / smoke box (locally):** NVIDIA GTX 1660, 6 GB. Turing — no bf16,
  no FlashAttention-2 kernel. Good enough for `pytest` and a 10M-scale
  smoke loop. The 320M run will *not* fit here.
- **Training box (RunPod):** NVIDIA RTX PRO 6000, Blackwell, 96 GB.
  Native bf16, FA available, room for batch=16 at seq=2048 on a single
  GPU.

The configs default precision accordingly (`smoke.yaml` → fp16,
`base_320m*.yaml` → bf16). Nothing else is hardware-specific.

---

## Install

```bash
# inside the project root
python -m venv .venv && source .venv/bin/activate
pip install --upgrade pip

# CPU dev (lightweight, for `pytest`):
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e .[dev]

# CUDA on RunPod (the actual training box):
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install -e .[dev,train,eval]
```

`[train]` adds `wandb`. `[eval]` adds `lm-eval` (heavy — pulls
transformers/datasets/sklearn).

---

## RunPod runbook

End-to-end recipe for the 320M run. Estimated wall time on a single
RTX PRO 6000: a 0.5M-tokens/step at ~125 K tok/s (rough; depends on
torch.compile) puts 50 K steps at ~30 hours, ≈ 25 B training tokens.
Tune `optim.max_steps` to your token budget.

### 1. Tokenize FineWeb-Edu into shards (one-time, ~hours)

```bash
python -m selective_llm.data prepare \
    --config configs/base_320m.yaml \
    --tokens 25_000_000_000           # 25B tokens, ~ 50 GB on disk
```

Idempotent: re-running picks up from `data/shards/manifest_train.json`.

### 2. Train the baseline

```bash
python -m selective_llm.train \
    --config configs/base_320m.yaml \
    --data fineweb \
    --peak-tflops 1500                # for MFU logging (Blackwell bf16 ~)
```

Logs go to `runs/base_320m/log.rank0.jsonl`. Checkpoints land at
`runs/base_320m/ckpt_*.pt`. If `WANDB_API_KEY` is set, runs also stream
to wandb under project `selective-llm`.

### 3. Train Selective Attention

Same command, different config. Architecture is identical except the
`selective_attention.enabled: true` flag.

```bash
python -m selective_llm.train \
    --config configs/base_320m_sa.yaml \
    --data fineweb \
    --peak-tflops 1500
```

### 4. Evaluate

```bash
python -m selective_llm.eval \
    --ckpt runs/base_320m/ckpt_050000.pt \
    --tasks hellaswag,arc_easy,arc_challenge,piqa,winogrande \
    --device cuda
```

Writes `runs/base_320m/eval/ckpt_050000.json`. Honest expectation: a
320M model trained on a small budget will score near random on most of
these benchmarks. The deliverable is *reproducible, side-by-side*
numbers for baseline vs SA, not state-of-the-art.

### Resume after a crash / preemption

```bash
python -m selective_llm.train \
    --config configs/base_320m.yaml \
    --data fineweb \
    --resume runs/base_320m/ckpt_026000.pt
```

The optimizer state, grad-scaler state, and step counter are all in the
checkpoint.

### Multi-GPU (optional)

DDP is wired but unused by default. Launch via torchrun:

```bash
torchrun --standalone --nproc-per-node 2 \
    -m selective_llm.train \
    --config configs/base_320m.yaml --data fineweb
```

Each rank reads a disjoint shard stride; rank 0 logs and writes
checkpoints.

---

## Smoke runs (local, no GPU needed)

```bash
# unit tests:
pytest -q

# tiny synthetic memorization (loss should drop near zero):
python -c "
import torch
from selective_llm.config import load_config
from selective_llm.model import SelectiveLM
from selective_llm.utils import set_seed
cfg = load_config('configs/smoke.yaml')
cfg.train.batch_size = 1; cfg.data.seq_len = 32
set_seed(0)
m = SelectiveLM(cfg); opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
g = torch.Generator().manual_seed(0)
x = torch.randint(0, cfg.model.vocab_size, (1, 32), generator=g)
y = torch.roll(x, -1, -1); y[:, -1] = -100
for step in range(40):
    _, loss = m(x, y); opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
    if step % 10 == 0: print(step, float(loss.detach()))
"
```

The full smoke loop (`smoke.yaml`, batch=4, seq=1024) is fine on a small
GPU but will OOM on a CPU sandbox — use the inline snippet above instead.

---

## Selective Attention toggle

SA lives in `attention.py::causal_selective`. It is mathematically the
baseline whenever `F` is zero, which happens in either of two ways:

1. **Config flag**: `selective_attention.force_disabled: true` skips
   the `F` subtraction entirely. This is what the parity test uses.
2. **Engineered inputs**: if every entry of `relu(head0_logits)` is zero
   (e.g. head-0 dot products are non-positive), the cumsum is zero and
   SA reduces to baseline by construction.

Both forms are tested (`tests/test_attention.py`):
`test_selective_force_disabled_matches_baseline` and
`test_selective_zero_gates_via_negative_head0_matches_baseline`.

There is also a model-level parity test
(`tests/test_model.py::test_selective_attention_parity_with_baseline_at_model_level`)
that runs a full forward pass through both branches with identical
weights and asserts the logits match within fp32 atol.

---

## What's intentionally not in Phase 1

- KV-cache pruning and the per-layer budget search from §4 of the SA
  paper.
- The SA paper's auxiliary memory loss (§4 eq. 2).
- Multi-node training, ZeRO/FSDP, fp8.
- Distillation, RLHF, inference serving, web UI.
- Phases 2–4 of the thesis (goal conditioning, MoD, consolidation
  memory). The single-flag SA toggle and the named-tensor selection mask
  are designed so adding goal conditioning later is a small change to
  `_build_selection_bias`, not a rewrite.

---

## References

- Leviathan, Kalman, Matias. *Selective Attention Improves Transformer*.
  Google, 2024. [arXiv:2410.02703](https://arxiv.org/abs/2410.02703).
- Touvron et al. *LLaMA: Open and Efficient Foundation Language Models*.
  2023.
- Karpathy. *nanoGPT*, the inspiration for the single-file readable
  structure.

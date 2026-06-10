"""
lora_memory_sweep.py

Measure GPU memory usage of LoRA fine-tuning on GPT-2 (124M) as a function of
the LoRA rank, and write the results to a CSV.

The four sources of *rank-dependent* memory we care about:
  1. Parameters     - the LoRA A/B factors themselves (fp32).
  2. Gradients      - one gradient tensor per trainable param (same size as 1).
  3. Optimizer state- AdamW keeps two fp32 moments (exp_avg, exp_avg_sq) per param.
  4. Activations    - extra forward activations introduced by the LoRA branch.
                      These scale with rank but also with seq_len * batch_size,
                      which is why we hold seq_len and batch_size FIXED across the
                      whole sweep (they would otherwise dominate and swamp the
                      rank signal we are trying to isolate).

The analytic prediction below covers sources 1-3 exactly (params + grads + 2 Adam
moments = 4 copies, fp32 = 4 bytes each). Activations (source 4) are not included
in the analytic figure, so the measured peak is expected to sit above the
analytic line by a roughly rank-independent offset (fixed base model + activations)
plus a small rank-dependent activation term.
"""

import gc
import csv
import sys

import torch
import torch.nn as nn

from transformers import GPT2LMHeadModel, GPT2TokenizerFast
from transformers.pytorch_utils import Conv1D

# --------------------------------------------------------------------------- #
# Config
# --------------------------------------------------------------------------- #
SEED = 0
RANKS = [1, 2, 4, 8, 16, 32, 64, 128]
SEQ_LEN = 128
BATCH_SIZE = 8
NUM_STEPS = 20
LR = 1e-3
MODEL_NAME = "gpt2"
CSV_PATH = "lora_memory_results.csv"
BYTES_PER_FP32 = 4


# --------------------------------------------------------------------------- #
# LoRA wrapper for GPT-2's Conv1D layers
# --------------------------------------------------------------------------- #
class LoRAConv1D(nn.Module):
    """
    Wraps a HuggingFace GPT-2 `Conv1D` layer with a frozen base and a trainable
    low-rank LoRA update.

    IMPORTANT - weight layout:
      `nn.Linear` stores weight as (out_features, in_features) and computes
      `x @ W.T + b`.
      GPT-2's `Conv1D` instead stores weight as (in_features, out_features) and
      computes `x @ W + b` (i.e. the weight is the *transpose* of the Linear
      convention). We therefore read `nf` (out) and `weight.shape[0]` (in)
      accordingly, and apply the LoRA branch as `(x @ A) @ B` to match Conv1D's
      non-transposed multiply.
    """

    def __init__(self, base: Conv1D, rank: int):
        super().__init__()
        assert isinstance(base, Conv1D), "expected a GPT-2 Conv1D layer"

        # Conv1D: weight is (in_features, out_features), nf == out_features.
        self.in_features = base.weight.shape[0]
        self.out_features = base.nf
        self.rank = rank
        # alpha = rank so the alpha/rank scaling is exactly 1.0
        self.scaling = 1.0

        # Keep the original (frozen) layer.
        self.base = base
        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)

        # LoRA factors. We follow Conv1D's (in, out) orientation:
        #   delta = (x @ A) @ B,  A: (in, r),  B: (r, out)
        self.lora_A = nn.Parameter(torch.empty(self.in_features, rank))
        self.lora_B = nn.Parameter(torch.zeros(rank, self.out_features))
        # Standard LoRA init: A ~ small random, B = 0 so the initial delta is 0.
        nn.init.kaiming_uniform_(self.lora_A, a=5 ** 0.5)

    def forward(self, x):
        base_out = self.base(x)
        delta = (x @ self.lora_A) @ self.lora_B
        return base_out + self.scaling * delta


def inject_lora(model: nn.Module, rank: int) -> int:
    """
    Replace the `c_attn` Conv1D of every transformer block with a LoRA wrapper.
    Returns the number of injected layers.
    """
    count = 0
    for block in model.transformer.h:
        attn = block.attn
        attn.c_attn = LoRAConv1D(attn.c_attn, rank)
        count += 1
    return count


def freeze_base(model: nn.Module):
    """Freeze everything, then re-enable only LoRA factors."""
    for p in model.parameters():
        p.requires_grad_(False)
    for m in model.modules():
        if isinstance(m, LoRAConv1D):
            m.lora_A.requires_grad_(True)
            m.lora_B.requires_grad_(True)


# --------------------------------------------------------------------------- #
# Analytic prediction
# --------------------------------------------------------------------------- #
def analytic_lora_memory_bytes(model: nn.Module) -> tuple[int, int]:
    """
    Sum over injected layers of r*(d_in + d_out) LoRA params, then multiply by 4
    (params + grads + 2 AdamW moments) * 4 bytes (fp32).

    Returns (total_lora_params, analytic_bytes).
    """
    total_lora_params = 0
    for m in model.modules():
        if isinstance(m, LoRAConv1D):
            total_lora_params += m.rank * (m.in_features + m.out_features)
    analytic_bytes = 4 * total_lora_params * BYTES_PER_FP32
    return total_lora_params, analytic_bytes


# --------------------------------------------------------------------------- #
# One sweep step
# --------------------------------------------------------------------------- #
def run_rank(rank: int, tokenizer, input_ids, device):
    # Reset the allocator's peak tracking so the measurement is scoped to this run.
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    model = GPT2LMHeadModel.from_pretrained(MODEL_NAME)
    inject_lora(model, rank)
    freeze_base(model)
    model.to(device)
    model.train()

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    total_lora_params, analytic_bytes = analytic_lora_memory_bytes(model)

    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad), lr=LR
    )

    labels = input_ids.clone()
    for _ in range(NUM_STEPS):
        optimizer.zero_grad(set_to_none=True)
        out = model(input_ids=input_ids, labels=labels)
        out.loss.backward()
        optimizer.step()

    # Make sure all kernels are done before reading memory stats.
    torch.cuda.synchronize()
    max_alloc = torch.cuda.max_memory_allocated()
    max_reserved = torch.cuda.max_memory_reserved()

    # Tear down and free memory before the next rank.
    del optimizer, model, out, labels
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "rank": rank,
        "trainable_params": trainable_params,
        "total_params": total_params,
        "analytic_lora_memory_mb": analytic_bytes / (1024 ** 2),
        "max_memory_allocated_mb": max_alloc / (1024 ** 2),
        "max_memory_reserved_mb": max_reserved / (1024 ** 2),
        "seq_len": SEQ_LEN,
        "batch_size": BATCH_SIZE,
    }


def main():
    if not torch.cuda.is_available():
        print(
            "ERROR: No CUDA device available. This script measures GPU memory "
            "and is meaningless on CPU. Exiting.",
            file=sys.stderr,
        )
        sys.exit(1)

    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    device = torch.device("cuda")

    print(f"Device: {torch.cuda.get_device_name(device)}")
    print(f"seq_len={SEQ_LEN}  batch_size={BATCH_SIZE}  steps={NUM_STEPS}\n")

    tokenizer = GPT2TokenizerFast.from_pretrained(MODEL_NAME)
    tokenizer.pad_token = tokenizer.eos_token

    # Fixed synthetic batch: identical token ids reused every step. The *content*
    # is irrelevant to a memory measurement; what matters is that seq_len and
    # batch_size (hence activation memory) stay constant across all ranks.
    vocab_size = tokenizer.vocab_size
    input_ids = torch.randint(
        0, vocab_size, (BATCH_SIZE, SEQ_LEN), generator=torch.Generator().manual_seed(SEED)
    ).to(device)

    fieldnames = [
        "rank",
        "trainable_params",
        "total_params",
        "analytic_lora_memory_mb",
        "max_memory_allocated_mb",
        "max_memory_reserved_mb",
        "seq_len",
        "batch_size",
    ]

    results = []
    for rank in RANKS:
        row = run_rank(rank, tokenizer, input_ids, device)
        results.append(row)
        print(
            f"rank={row['rank']:>4}  "
            f"trainable={row['trainable_params']:>10,}  "
            f"analytic={row['analytic_lora_memory_mb']:8.2f} MB  "
            f"alloc={row['max_memory_allocated_mb']:8.2f} MB  "
            f"reserved={row['max_memory_reserved_mb']:8.2f} MB"
        )

    with open(CSV_PATH, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in results:
            writer.writerow(row)

    # ----------------------------------------------------------------------- #
    # Readable summary table
    # ----------------------------------------------------------------------- #
    print(f"\nResults written to {CSV_PATH}\n")
    header = (
        f"{'rank':>5} {'trainable':>12} {'total':>14} "
        f"{'analytic_MB':>12} {'alloc_MB':>12} {'reserved_MB':>12}"
    )
    print(header)
    print("-" * len(header))
    for row in results:
        print(
            f"{row['rank']:>5} {row['trainable_params']:>12,} {row['total_params']:>14,} "
            f"{row['analytic_lora_memory_mb']:>12.2f} {row['max_memory_allocated_mb']:>12.2f} "
            f"{row['max_memory_reserved_mb']:>12.2f}"
        )


if __name__ == "__main__":
    main()

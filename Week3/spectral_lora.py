"""
Spectral LoRA: per-layer LoRA rank allocated from the SVD spectrum of the
pretrained base weights, under a fixed total parameter budget.

This is a *sketch* — runnable end-to-end with the byte-level GPT from
train_runpod.py, but the focus is on showing the five moving parts cleanly:

    1. LoRALinear           — low-rank adapter wrapping a frozen nn.Linear
    2. compute_spectral     — SVD-based metrics (stable / effective / soft rank)
    3. allocate_ranks       — distribute a total rank budget across layers
    4. inject_lora          — replace target Linears in any nn.Module
    5. fine_tune            — vanilla training loop on the adapter params

Usage (after running train_runpod.py to get checkpoints/best.pt):

    python spectral_lora.py \
        --base-ckpt checkpoints/best.pt \
        --mode spectral \
        --total-rank-budget 192 \
        --metric stable_rank \
        --num-batches 5000

    python spectral_lora.py \
        --base-ckpt checkpoints/best.pt \
        --mode uniform \
        --uniform-rank 8 \
        --num-batches 5000
"""

import argparse
import math
from typing import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.amp import autocast

# Reuse the model + data from the base-training file.
from train_runpod import GPT, load_wp, sample_batch, lr_schedule, estimate_bpb


# ============================================================================ #
#  1. LoRA module
# ============================================================================ #

class LoRALinear(nn.Module):
    """
    y = W x + (alpha / r) * B (A x)

    The base weight W is frozen. A and B are the trainable low-rank factors.
    A is initialized N(0, 1/r), B initialized to 0, so the adapter starts as
    identity (output is identical to the frozen base on step 0).
    """

    def __init__(self, base: nn.Linear, rank: int, alpha: float | None = None):
        super().__init__()
        assert rank >= 1
        self.in_features = base.in_features
        self.out_features = base.out_features
        self.rank = rank
        self.alpha = alpha if alpha is not None else float(rank)  # α/r = 1
        self.scaling = self.alpha / rank

        # Freeze the base — keep it on the same device/dtype.
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False

        # A: (rank, in)   B: (out, rank)
        self.A = nn.Parameter(torch.empty(rank, self.in_features))
        self.B = nn.Parameter(torch.zeros(self.out_features, rank))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        # (B, T, in) @ (in, rank).T  →  (B, T, rank)  @ (rank, out).T  → (B, T, out)
        delta = F.linear(F.linear(x, self.A), self.B) * self.scaling
        return out + delta

    def extra_repr(self) -> str:
        return (f"in={self.in_features}, out={self.out_features}, "
                f"rank={self.rank}, alpha={self.alpha}")


# ============================================================================ #
#  2. Spectral analysis
# ============================================================================ #

@torch.no_grad()
def compute_spectral(weight: torch.Tensor, soft_threshold: float = 0.01) -> dict:
    """
    Returns several "intrinsic rank" estimators for a 2D weight matrix.

    Definitions (σ_i = singular values, sorted descending):
      stable_rank    = ||W||_F² / σ_max²              (Rudelson–Vershynin)
      effective_rank = exp(H(p))   p_i = σ_i / Σσ     (Roy–Vetterli '07)
      soft_rank      = #{i : σ_i / σ_max > threshold}
      energy_rank_99 = smallest k s.t. Σ_{i≤k} σ_i² ≥ 0.99 Σ σ_i²
    """
    W = weight.detach().float().cpu()  # SVD on GPU is fine but CPU avoids OOM
    if W.ndim != 2:
        W = W.reshape(W.shape[0], -1)
    s = torch.linalg.svdvals(W)               # descending
    s_max = s[0].item()
    fro2 = (s ** 2).sum().item()

    p = s / s.sum()
    entropy = -(p * torch.log(p.clamp_min(1e-12))).sum().item()

    cum_energy = torch.cumsum(s ** 2, dim=0) / fro2
    energy_rank_99 = int((cum_energy < 0.99).sum().item()) + 1

    return {
        "stable_rank": fro2 / (s_max ** 2),
        "effective_rank": math.exp(entropy),
        "soft_rank": int((s / s_max > soft_threshold).sum().item()),
        "energy_rank_99": energy_rank_99,
        "true_rank_max": min(W.shape),
        "sigma_max": s_max,
    }


def analyze_model(model: nn.Module,
                  is_target: Callable[[str, nn.Module], bool]) -> dict[str, dict]:
    """Walk the model; return {qualified_name: spectral_metrics} for targets."""
    out = {}
    for name, module in model.named_modules():
        if is_target(name, module) and isinstance(module, nn.Linear):
            out[name] = compute_spectral(module.weight)
    return out


# ============================================================================ #
#  3. Rank allocation
# ============================================================================ #

def allocate_ranks(metrics: dict[str, dict],
                   total_budget: int,
                   metric: str = "stable_rank",
                   min_rank: int = 1) -> dict[str, int]:
    """
    Distribute `total_budget` (sum of LoRA ranks across layers) proportional
    to the chosen spectral metric, with a per-layer floor of `min_rank`.
    """
    names = list(metrics.keys())
    scores = torch.tensor([metrics[n][metric] for n in names], dtype=torch.float64)
    L = len(names)
    assert total_budget >= L * min_rank, (
        f"budget {total_budget} too small for {L} layers × min_rank {min_rank}"
    )

    floor_total = L * min_rank
    remaining = total_budget - floor_total
    weights = scores / scores.sum()
    extra = (weights * remaining).round().long()

    # Fix rounding so the total matches exactly.
    diff = remaining - extra.sum().item()
    if diff != 0:
        order = torch.argsort(weights, descending=(diff > 0))
        for i in range(abs(int(diff))):
            extra[order[i % L]] += 1 if diff > 0 else -1

    return {n: int(min_rank + extra[i].item()) for i, n in enumerate(names)}


# ============================================================================ #
#  4. Injection
# ============================================================================ #

def _set_submodule(root: nn.Module, qualified_name: str, new_module: nn.Module):
    parts = qualified_name.split(".")
    parent = root
    for p in parts[:-1]:
        parent = getattr(parent, p) if not p.isdigit() else parent[int(p)]
    last = parts[-1]
    if last.isdigit():
        parent[int(last)] = new_module
    else:
        setattr(parent, last, new_module)


def inject_lora(model: nn.Module, rank_map: dict[str, int], alpha: float | None = None):
    """Replace each named Linear with a LoRALinear of the given rank. Freezes everything else."""
    for p in model.parameters():
        p.requires_grad = False
    for name, rank in rank_map.items():
        base = dict(model.named_modules())[name]
        assert isinstance(base, nn.Linear)
        _set_submodule(model, name, LoRALinear(base, rank=rank, alpha=alpha))
    return model


def trainable_param_count(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ============================================================================ #
#  5. Fine-tuning loop (minimal — same shape as train_runpod.py)
# ============================================================================ #

def fine_tune(model, train_data, val_data, args, device):
    decay, no_decay = [], []
    for _, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (no_decay if p.ndim < 2 else decay).append(p)
    optim = torch.optim.AdamW(
        [{"params": decay, "weight_decay": args.weight_decay},
         {"params": no_decay, "weight_decay": 0.0}],
        lr=args.lr_max, betas=(0.9, 0.95), fused=(device.type == "cuda"),
    )

    best = float("inf")
    for step in range(1, args.num_batches + 1):
        lr = lr_schedule(step, args.warmup, args.num_batches, args.lr_max, args.lr_min)
        for g in optim.param_groups:
            g["lr"] = lr

        x, y = sample_batch(train_data, args.batch_size, args.context, device)
        with autocast(device_type=device.type, dtype=torch.bfloat16,
                      enabled=device.type == "cuda"):
            _, loss = model(x, y)

        optim.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            [p for p in model.parameters() if p.requires_grad], args.grad_clip
        )
        optim.step()

        if step % args.log_every == 0:
            print(f"step {step:>6d} | loss {loss.item():.4f} | "
                  f"bpb {loss.item()/math.log(2):.4f} | lr {lr:.2e}", flush=True)

        if step % args.eval_every == 0:
            bpb = estimate_bpb(model, val_data, args.context, args.batch_size,
                               args.eval_batches, device)
            print(f"  >> step {step}: val bpb = {bpb:.4f}", flush=True)
            best = min(best, bpb)
    return best


# ============================================================================ #
#  CLI: load base, choose mode (spectral | uniform), train.
# ============================================================================ #

def default_target(name: str, module: nn.Module) -> bool:
    """Target attention QKV/proj and FFN linears in the byte-level GPT."""
    if not isinstance(module, nn.Linear):
        return False
    return any(suffix in name for suffix in (".attn.qkv", ".attn.proj",
                                              ".ff.0", ".ff.2"))


def build_base_from_ckpt(path: str, device) -> GPT:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    a = ckpt["args"]
    model = GPT(
        vocab=256,
        d_model=a["d_model"], n_heads=a["n_heads"], n_layers=a["n_layers"],
        ff_mult=a.get("ff_mult", 4), dropout=a["dropout"], context=a["context"],
    ).to(device)
    state = ckpt["model"]
    # Strip torch.compile prefix if present.
    state = {k.replace("_orig_mod.", ""): v for k, v in state.items()}
    model.load_state_dict(state)
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-ckpt", required=True)
    ap.add_argument("--mode", choices=["spectral", "uniform"], required=True)
    ap.add_argument("--metric", default="stable_rank",
                    choices=["stable_rank", "effective_rank", "soft_rank",
                             "energy_rank_99"])
    ap.add_argument("--total-rank-budget", type=int, default=192,
                    help="Sum of LoRA ranks across layers (spectral mode)")
    ap.add_argument("--uniform-rank", type=int, default=8,
                    help="Per-layer rank (uniform baseline)")
    ap.add_argument("--alpha", type=float, default=None)
    ap.add_argument("--min-rank", type=int, default=1)
    ap.add_argument("--num-batches", type=int, default=5000)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--context", type=int, default=1024)
    ap.add_argument("--lr-max", type=float, default=3e-4)
    ap.add_argument("--lr-min", type=float, default=3e-5)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--eval-batches", type=int, default=20)
    ap.add_argument("--log-every", type=int, default=50)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_base_from_ckpt(args.base_ckpt, device)

    metrics = analyze_model(model, default_target)
    print(f"Analyzed {len(metrics)} target layers")
    for name, m in metrics.items():
        print(f"  {name:<35s}  stable={m['stable_rank']:6.2f}  "
              f"eff={m['effective_rank']:6.2f}  soft={m['soft_rank']:4d}  "
              f"E99={m['energy_rank_99']:4d}  (max {m['true_rank_max']})")

    if args.mode == "spectral":
        ranks = allocate_ranks(metrics, args.total_rank_budget,
                               metric=args.metric, min_rank=args.min_rank)
    else:
        ranks = {n: args.uniform_rank for n in metrics}
    print("\nRank allocation:")
    for n, r in ranks.items():
        print(f"  {n:<35s}  r={r}")
    print(f"  total rank = {sum(ranks.values())}")

    inject_lora(model, ranks, alpha=args.alpha)
    n_train = trainable_param_count(model)
    n_total = sum(p.numel() for p in model.parameters())
    print(f"\nTrainable: {n_train/1e6:.2f}M  /  Total: {n_total/1e6:.2f}M  "
          f"({100*n_train/n_total:.2f}%)")

    print("\nLoading data...")
    (train, val), _ = load_wp(final=False)
    if device.type == "cuda":
        train, val = train.to(device), val.to(device)

    best = fine_tune(model, train, val, args, device)
    print(f"\nDone. Best val BPB: {best:.4f}")


if __name__ == "__main__":
    main()

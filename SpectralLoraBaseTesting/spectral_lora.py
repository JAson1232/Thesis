"""
spectral_lora.py

Spectrally-allocated LoRA on GPT-2 (124M), compared against uniform LoRA at a
matched budget, now over attention AND FFN targets, with a paired-difference
signal-vs-noise analysis.

Hypothesis under test: pretrained projection matrices differ in their spectral
"complexity" from layer to layer (and module to module), so spending more LoRA
rank where the spectrum is richer should beat spreading the same budget
uniformly. The Random baseline is the control: if a *random* non-uniform
allocation helps as much as the spectral one, the spectrum carries no usable
signal and any gain was just "being non-uniform".

Targets
-------
LoRA can be injected into any subset of {c_attn, c_fc, c_proj} in all 12 blocks.
All three are GPT-2 `Conv1D` layers (weight stored transposed vs nn.Linear), so
the same wrapper handles them; we read d_in/d_out from each actual layer and
never assume a square shape:
    c_attn : 768 -> 2304   (cost d_in+d_out = 3072)
    c_fc   : 768 -> 3072   (cost 3840)
    c_proj : 3072 -> 768   (cost 3840)

Budget types
------------
Once shapes differ, equal rank != equal params. So a "budget" can mean:
  rank  : sum_i r_i = B
  param : sum_i r_i*(d_in_i+d_out_i) = P,  with P = B * mean_i(cost_i)
`param` is the default for multi-target runs (the fair, param-matched setting);
`rank` is the default for single-target runs (where the two coincide).

Modes
-----
  --mode analyze : SVD spectral metrics per layer, grouped by module type,
                   with within-type and pooled coefficient of variation.
  --mode compare : train uniform-rank / uniform-param / spectral / random at
                   matched budgets, with paired Delta analysis vs uniform-rank.
"""

import gc
import csv
import math
import argparse

import numpy as np
import torch
import torch.nn as nn

from transformers import GPT2LMHeadModel, GPT2TokenizerFast
from transformers.pytorch_utils import Conv1D

MODEL_NAME = "gpt2"
N_BLOCKS = 12
ALL_TARGETS = ["c_attn", "c_fc", "c_proj"]
SOFT_RANK_TAUS = [0.001, 0.01, 0.05]
METRIC_NAMES = [
    "stable_rank",
    "effective_rank",
    "soft_rank_0.001",
    "soft_rank_0.01",
    "soft_rank_0.05",
    "energy_rank_99",
]
COMPARE_METHODS = ["uniform_rank", "uniform_param", "spectral", "random"]


# --------------------------------------------------------------------------- #
# LoRA wrapper for GPT-2 Conv1D layers
# --------------------------------------------------------------------------- #
class LoRAConv1D(nn.Module):
    """
    Frozen GPT-2 `Conv1D` base + trainable low-rank update, no adapter bias.

    Conv1D stores weight as (in_features, out_features) and computes `x @ W + b`
    (the transpose of nn.Linear). We read in = weight.shape[0], out = nf, and
    apply the update as (x @ A) @ B. alpha = rank so scaling = alpha/rank = 1.
    Dims come from the actual layer, so non-square modules (c_fc, c_proj) work.
    """

    def __init__(self, base: Conv1D, rank: int):
        super().__init__()
        assert isinstance(base, Conv1D), "expected a GPT-2 Conv1D layer"
        self.in_features = base.weight.shape[0]
        self.out_features = base.nf
        self.rank = int(rank)
        self.scaling = 1.0  # alpha == rank

        self.base = base
        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)

        self.lora_A = nn.Parameter(torch.empty(self.in_features, self.rank))
        self.lora_B = nn.Parameter(torch.zeros(self.rank, self.out_features))
        nn.init.kaiming_uniform_(self.lora_A, a=5 ** 0.5)  # B=0 -> initial delta 0

    def forward(self, x):
        return self.base(x) + self.scaling * ((x @ self.lora_A) @ self.lora_B)


def _get_module(block, name):
    return {"c_attn": block.attn.c_attn,
            "c_fc": block.mlp.c_fc,
            "c_proj": block.mlp.c_proj}[name]


def _set_module(block, name, mod):
    if name == "c_attn":
        block.attn.c_attn = mod
    elif name == "c_fc":
        block.mlp.c_fc = mod
    elif name == "c_proj":
        block.mlp.c_proj = mod
    else:
        raise ValueError(name)


def build_slots(targets):
    """One slot per (block, module). Order is fixed and reused everywhere."""
    return [(li, mod) for li in range(N_BLOCKS) for mod in targets]


def module_cost(base_model, name):
    """d_in + d_out for a module type, read from the actual layer-0 weight."""
    layer = _get_module(base_model.transformer.h[0], name)
    return layer.weight.shape[0] + layer.nf


def count_trainable(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# --------------------------------------------------------------------------- #
# Part 1 - Spectral metrics
# --------------------------------------------------------------------------- #
def spectral_metrics_for_weight(W):
    """Spectral metrics from singular values (transpose-invariant, so the
    Conv1D (in,out) layout needs no special handling)."""
    sv = torch.linalg.svdvals(W.detach().to(torch.float64).cpu())
    sv = torch.clamp(sv, min=0.0)
    smax = sv[0].item()
    fro_sq = torch.sum(sv ** 2).item()

    stable_rank = fro_sq / (smax ** 2)                       # ||W||_F^2 / sigma_max^2
    p = sv / sv.sum()
    p_nz = p[p > 0]
    effective_rank = math.exp(-(p_nz * torch.log(p_nz)).sum().item())  # exp(entropy)
    soft = {t: int((sv / smax > t).sum().item()) for t in SOFT_RANK_TAUS}
    energy = torch.cumsum(sv ** 2, dim=0) / fro_sq
    energy_rank_99 = int(torch.searchsorted(
        energy, torch.tensor(0.99, dtype=energy.dtype)).item()) + 1

    return {
        "stable_rank": stable_rank,
        "effective_rank": effective_rank,
        "soft_rank_0.001": soft[0.001],
        "soft_rank_0.01": soft[0.01],
        "soft_rank_0.05": soft[0.05],
        "energy_rank_99": energy_rank_99,
    }


def compute_metrics(model, targets):
    """dict[(layer, module)] -> metrics dict, for the pretrained weights."""
    out = {}
    for li, block in enumerate(model.transformer.h):
        for mod in targets:
            out[(li, mod)] = spectral_metrics_for_weight(_get_module(block, mod).weight)
    return out


def coeff_var(values):
    """std/mean. Near-zero => flat => no allocation signal to exploit."""
    arr = np.asarray(values, dtype=np.float64)
    mean = arr.mean()
    return float(arr.std() / mean) if mean != 0 else 0.0


def run_analyze(targets):
    print(f"Loading pretrained GPT-2; analyzing targets: {targets}")
    model = GPT2LMHeadModel.from_pretrained(MODEL_NAME)
    metrics = compute_metrics(model, targets)

    # Per-layer table grouped by module type.
    with open("spectral_metrics.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["module", "layer"] + METRIC_NAMES)
        writer.writeheader()
        for mod in targets:
            print(f"\n=== module: {mod} ===")
            header = f"{'layer':>5} " + " ".join(f"{m:>16}" for m in METRIC_NAMES)
            print(header)
            print("-" * len(header))
            for li in range(N_BLOCKS):
                r = metrics[(li, mod)]
                print(f"{li:>5} " + " ".join(f"{r[m]:>16.4f}" for m in METRIC_NAMES))
                writer.writerow({"module": mod, "layer": li, **r})
    print("\nSaved spectral_metrics.csv")

    # Gate check: (a) coefficient of variation WITHIN each module type (across
    # depth), and (b) POOLED across all target slots. Comparing the two tells
    # you whether spectral spread lives mostly between module types or within a
    # type across depth -- i.e. where an allocator could actually find signal.
    print("\nGate check - coefficient of variation (std/mean):")
    print("  (low CV => flat => little allocation signal)")
    print(f"\n  {'metric':>16}  " + "  ".join(f"{mod:>10}" for mod in targets) + f"  {'POOLED':>10}")
    for m in METRIC_NAMES:
        within = [coeff_var([metrics[(li, mod)][m] for li in range(N_BLOCKS)]) for mod in targets]
        pooled = coeff_var([metrics[(li, mod)][m] for li in range(N_BLOCKS) for mod in targets])
        cells = "  ".join(f"{cv:>10.4f}" for cv in within)
        print(f"  {m:>16}  {cells}  {pooled:>10.4f}")
    print("\n  If POOLED >> within-type CVs, the spread is mostly *between* module")
    print("  types; allocating across types (global scope) is where the signal is.")


# --------------------------------------------------------------------------- #
# Part 2 - Rank allocation
# --------------------------------------------------------------------------- #
def _repair_rank_sum(ranks, total, min_rank):
    """Adjust +/-1 on the largest-allocation slots until sum(ranks) == total."""
    ranks = list(ranks)
    diff = total - sum(ranks)
    order = sorted(range(len(ranks)), key=lambda i: -ranks[i])
    i = 0
    while diff != 0:
        idx = order[i % len(ranks)]
        if diff > 0:
            ranks[idx] += 1
            diff -= 1
        elif ranks[idx] > min_rank:
            ranks[idx] -= 1
            diff += 1
        i += 1
    return ranks


def _repair_param(ranks, costs, total_param, min_rank):
    """Greedily apply the single +/-1 rank move that most reduces |sum(r*c) -
    total_param|, until no move improves. Lands within ~one rank-unit of cost."""
    n = len(ranks)

    def cur():
        return sum(r * c for r, c in zip(ranks, costs))

    while True:
        diff = total_param - cur()
        best, best_abs = None, abs(diff)
        for i in range(n):
            for d in (1, -1):
                if d < 0 and ranks[i] <= min_rank:
                    continue
                nd = abs(diff - d * costs[i])
                if nd < best_abs - 1e-9:
                    best_abs, best = nd, (i, d)
        if best is None:
            break
        ranks[best[0]] += best[1]
    return ranks


def allocate_proportional(scores, costs, total, budget_type, gamma=1.0, min_rank=1):
    """
    Allocate per-slot ranks proportional to score**gamma, subject to either:
      rank  : sum r_i = total          (total is an integer rank budget)
      param : sum r_i*cost_i = total   (total is a param budget)

    gamma sharpens (>1) or flattens (<1, e.g. 0.5=sqrt) the proportionality.
    """
    scores = np.asarray(scores, dtype=np.float64)
    costs = np.asarray(costs, dtype=np.float64)
    n = len(scores)
    w = np.power(np.clip(scores, 0.0, None), gamma)
    w = w / w.sum() if w.sum() > 0 else np.full(n, 1.0 / n)

    if budget_type == "rank":
        total = int(round(total))
        assert total >= n * min_rank, f"rank budget {total} < {n} slots * min_rank"
        remaining = total - n * min_rank
        ranks = [min_rank + int(round(remaining * wi)) for wi in w]
        return _repair_rank_sum(ranks, total, min_rank)

    # param budget: spread the *extra* param mass by w, convert to integer ranks.
    base_param = min_rank * costs.sum()
    remaining = total - base_param
    assert remaining >= -1e-6, f"param budget {total:.0f} below floor {base_param:.0f}"
    ranks = [max(min_rank, min_rank + int(round(remaining * wi / ci)))
             for wi, ci in zip(w, costs)]
    return _repair_param(ranks, costs.tolist(), total, min_rank)


def build_allocation(method, slots, costs, scores, B, budget_type,
                     scope, gamma, targets, seed, min_rank=1):
    """
    Produce per-slot ranks (aligned to `slots`) for one comparison method.

    Param target P = B * mean(cost): the param count a uniform rank of B/N would
    use, so `rank` and `param` budgets coincide for single-shape targets.
    """
    n = len(slots)
    costs = np.asarray(costs, dtype=np.float64)
    P = B * costs.mean()
    total = B if budget_type == "rank" else P

    if method == "uniform_rank":
        # Standard-LoRA reference: every slot the SAME rank.
        r = (B // n) if budget_type == "rank" else int(round(P / costs.sum()))
        ranks = [max(min_rank, r)] * n
        return _repair_rank_sum(ranks, B, min_rank) if budget_type == "rank" else ranks

    if method == "uniform_param":
        # Fair param baseline: every slot the SAME param share, ranks backed out.
        if budget_type == "param":
            share = P / n
            return [max(min_rank, int(round(share / c))) for c in costs]
        # rank budget: equal param share K with sum r = B  ->  K = B / sum(1/c)
        K = B / np.sum(1.0 / costs)
        ranks = [max(min_rank, int(round(K / c))) for c in costs]
        return _repair_rank_sum(ranks, B, min_rank)

    # Score-based methods.
    if method == "spectral":
        sc, g = np.asarray(scores, dtype=np.float64), gamma
    elif method == "random":
        sc, g = np.random.default_rng(seed).dirichlet(np.ones(n)), 1.0
    else:
        raise ValueError(method)

    if scope == "global":
        return allocate_proportional(sc, costs, total, budget_type, g, min_rank)

    # per_type: split the budget across module types proportional to layer count
    # (each type has N_BLOCKS layers, so equal shares), then allocate within type.
    ranks = [0] * n
    for t in targets:
        idx = [i for i, (li, mod) in enumerate(slots) if mod == t]
        sub_total = total * len(idx) / n
        sub = allocate_proportional(sc[idx], costs[idx], sub_total, budget_type, g, min_rank)
        for j, i in enumerate(idx):
            ranks[i] = sub[j]
    # Final global repair to hit the exact budget after per-type rounding.
    if budget_type == "rank":
        return _repair_rank_sum(ranks, int(round(total)), min_rank)
    _repair_param(ranks, costs.tolist(), total, min_rank)
    return ranks


# --------------------------------------------------------------------------- #
# Part 3 - Data
# --------------------------------------------------------------------------- #
FALLBACK_TEXT = (
    "The quick brown fox jumps over the lazy dog. " * 400
    + "Machine learning models adapt their weights to data. " * 400
    + "Low rank adaptation injects trainable factors into frozen layers. " * 400
)


def load_text_blocks(tokenizer, seq_len):
    try:
        from datasets import load_dataset
        ds = load_dataset("wikitext", "wikitext-2-raw-v1")
        train_text = "\n".join(t for t in ds["train"]["text"] if t.strip())
        val_text = "\n".join(t for t in ds["validation"]["text"] if t.strip())
        print("Loaded wikitext-2-raw-v1.")
    except Exception as e:
        print(f"Could not load wikitext ({e}); using hardcoded fallback text.")
        train_text, val_text = FALLBACK_TEXT, FALLBACK_TEXT[: len(FALLBACK_TEXT) // 5]

    def to_blocks(text):
        ids = tokenizer(text, return_tensors="pt").input_ids[0]
        n = (ids.numel() // seq_len) * seq_len
        return ids[:n].view(-1, seq_len)

    return to_blocks(train_text), to_blocks(val_text)


# --------------------------------------------------------------------------- #
# Part 3 - Training / evaluation
# --------------------------------------------------------------------------- #
@torch.no_grad()
def evaluate(model, val_ids, batch_size, max_batches=25):
    # val_ids already lives on the GPU, so no host->device copy per batch.
    model.eval()
    total, count = 0.0, 0
    for start in range(0, val_ids.size(0) - batch_size + 1, batch_size):
        if count >= max_batches:
            break
        batch = val_ids[start:start + batch_size]
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            total += model(input_ids=batch, labels=batch).loss.item()
        count += 1
    model.train()
    return total / max(count, 1)


def _wrap_slots(model, originals, slots, ranks):
    """Attach fresh LoRA adapters to a persistent, already-frozen base model."""
    for (li, mod), r in zip(slots, ranks):
        _set_module(model.transformer.h[li], mod, LoRAConv1D(originals[(li, mod)], r))
    for m in model.modules():
        if isinstance(m, LoRAConv1D):
            m.lora_A.requires_grad_(True)
            m.lora_B.requires_grad_(True)
            assert m.lora_A.numel() + m.lora_B.numel() == m.rank * (m.in_features + m.out_features)


def _unwrap_slots(model, originals, slots):
    """Restore the original frozen Conv1D layers, dropping the LoRA adapters."""
    for (li, mod) in slots:
        _set_module(model.transformer.h[li], mod, originals[(li, mod)])


def train_one(model, originals, slots, ranks, train_ids, val_ids, args, device, seed):
    """
    Train one allocation on the *persistent* base model (loaded once, frozen).
    We only attach/detach the tiny LoRA adapters and rebuild the optimizer per
    run, so we never reload the 124M base from disk or re-upload it to the GPU.
    Returns (trainable, rank_sum, checkpoints).
    """
    torch.manual_seed(seed)       # makes LoRA kaiming init reproducible per run
    torch.cuda.manual_seed_all(seed)

    _wrap_slots(model, originals, slots, ranks)
    model.to(device)              # moves only the new (small) LoRA params
    model.train()

    trainable = count_trainable(model)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr)

    eval_steps = set(range(args.eval_every, args.max_steps + 1, args.eval_every))
    eval_steps.add(args.max_steps)
    checkpoints = []

    n_blocks = train_ids.size(0)
    rng = torch.Generator().manual_seed(seed)
    step = 0
    while step < args.max_steps:
        perm = torch.randperm(n_blocks, generator=rng)
        for start in range(0, n_blocks - args.batch_size + 1, args.batch_size):
            if step >= args.max_steps:
                break
            batch = train_ids[perm[start:start + args.batch_size].to(device)]
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                loss = model(input_ids=batch, labels=batch).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)  # clip trainable only
            optimizer.step()
            step += 1
            if step in eval_steps:
                torch.cuda.synchronize()
                checkpoints.append((step, evaluate(model, val_ids, args.batch_size)))

    # Detach adapters and free LoRA + optimizer state; the frozen base stays put.
    _unwrap_slots(model, originals, slots)
    del optimizer, params
    gc.collect()
    torch.cuda.empty_cache()
    return trainable, int(sum(ranks)), checkpoints


# --------------------------------------------------------------------------- #
# Part B - Comparison + paired-difference analysis
# --------------------------------------------------------------------------- #
def assert_budget_matched(runs, budget_type, B, n_slots):
    """
    Budget-matched sanity check at one budget.
      rank  : every method has identical sum(ranks) == B (params differ by design
              once shapes differ -- that's why param is the default for combined).
      param : trainable-param counts agree within a small relative tolerance.
    """
    if budget_type == "rank":
        sums = {r["rank_sum"] for r in runs}
        assert sums == {B}, f"rank-budget mismatch at B={B}: {sums}"
    else:
        tp = [r["trainable"] for r in runs]
        spread = (max(tp) - min(tp)) / (sum(tp) / len(tp))
        assert spread <= 0.06, (
            f"param-budget mismatch at B={B}: trainable spread {spread:.3f} > 0.06. "
            f"Use budgets that are multiples of {n_slots} so uniform_rank lands "
            f"exactly on the param budget.")


def run_compare(args, device):
    targets = args.targets
    slots = build_slots(targets)
    n_slots = len(slots)

    print(f"Targets: {targets} | slots: {n_slots} | scope: {args.allocation_scope} "
          f"| budget_type: {args.budget_type} | metric: {args.metric} | gamma: {args.gamma}")
    print(f"Budgets: {args.budgets} | seeds: {args.seeds} | "
          f"max_steps: {args.max_steps} | eval_every: {args.eval_every}")
    n_runs = len(args.budgets) * len(COMPARE_METHODS) * len(args.seeds)
    print(f"Total training runs: {n_runs}\n")

    tokenizer = GPT2TokenizerFast.from_pretrained(MODEL_NAME)
    train_ids, val_ids = load_text_blocks(tokenizer, args.seq_len)
    train_ids, val_ids = train_ids.to(device), val_ids.to(device)  # resident on GPU
    print(f"train blocks: {train_ids.size(0)}, val blocks: {val_ids.size(0)}")

    # Load the base model ONCE and keep it resident & frozen for the whole sweep.
    # Spectral scores are read from these same (pretrained) weights.
    model = GPT2LMHeadModel.from_pretrained(MODEL_NAME).to(device)
    for p in model.parameters():
        p.requires_grad_(False)
    metrics = compute_metrics(model, targets)
    scores = [metrics[s][args.metric] for s in slots]
    # Module costs (d_in+d_out per type) and aligned per-slot cost vector.
    for mod in targets:
        module_cost_cache[mod] = module_cost(model, mod)
    costs = [module_cost_cache[mod] for (_, mod) in slots]
    print("Module costs (d_in+d_out): " +
          ", ".join(f"{m}={module_cost_cache[m]}" for m in targets))
    # Capture the original Conv1D layers so we can wrap/unwrap LoRA per run.
    originals = {(li, mod): _get_module(model.transformer.h[li], mod) for (li, mod) in slots}

    # results[(B, method, seed)] = {checkpoints, trainable, rank_sum}
    results = {}
    csv_rows = []

    for B in args.budgets:
        assert B >= n_slots, (f"budget {B} < {n_slots} slots (min_rank=1 needs "
                              f">= {n_slots}). Raise the budget for these targets.")
        runs_at_budget = []
        for seed in args.seeds:
            for method in COMPARE_METHODS:
                ranks = build_allocation(method, slots, costs, scores, B,
                                         args.budget_type, args.allocation_scope,
                                         args.gamma, targets, seed)
                metric_label = args.metric if method == "spectral" else (
                    "dirichlet" if method == "random" else "none")
                print(f"[B={B}] {method:>13} seed={seed} ranks={ranks}")
                trainable, rank_sum, ckpts = train_one(
                    model, originals, slots, ranks, train_ids, val_ids, args, device, seed)
                results[(B, method, seed)] = {
                    "checkpoints": ckpts, "trainable": trainable, "rank_sum": rank_sum}
                runs_at_budget.append(results[(B, method, seed)])
                for step, vl in ckpts:
                    csv_rows.append({
                        "target_set": "+".join(targets),
                        "allocation_scope": args.allocation_scope,
                        "budget_type": args.budget_type,
                        "method": method, "metric": metric_label, "budget": B,
                        "seed": seed, "gamma": args.gamma,
                        "trainable_params": trainable, "step": step, "val_loss": vl,
                    })
                print(f"    final val_loss = {ckpts[-1][1]:.4f}  "
                      f"(trainable={trainable:,}, rank_sum={rank_sum})")
        assert_budget_matched(runs_at_budget, args.budget_type, B, n_slots)

    del model
    gc.collect()
    torch.cuda.empty_cache()

    # --- Write the main per-checkpoint CSV ---
    fields = ["target_set", "allocation_scope", "budget_type", "method", "metric",
              "budget", "seed", "gamma", "trainable_params", "step", "val_loss"]
    with open("spectral_comparison.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(csv_rows)
    print("\nSaved spectral_comparison.csv")

    paired_analysis(results, args, targets, n_slots)


def _final_val(results, B, method, seed):
    return results[(B, method, seed)]["checkpoints"][-1][1]


def _val_at_steps(results, B, method, seed):
    return dict(results[(B, method, seed)]["checkpoints"])  # {step: val}


def paired_analysis(results, args, targets, n_slots):
    """
    Paired, per-seed differences vs the uniform_rank reference (same seed):
        Delta_spectral = val(spectral) - val(uniform_rank)
        Delta_random   = val(random)   - val(uniform_rank)
    Pairing by seed removes the large seed-to-seed variance, so a small but
    consistent allocation effect becomes visible. We report descriptive stats
    only (mean, min, max) -- with ~8 seeds, p-values would be noise.

    Headline test: is Delta_spectral reliably negative AND more negative than
    Delta_random? If spectral beats uniform by no more than random does, the
    spectrum signal is indistinguishable from "any non-uniform allocation".
    """
    paired_rows = []
    print("\n" + "=" * 78)
    print("PAIRED DIFFERENCE ANALYSIS  (Delta = method - uniform_rank, per seed)")
    print("negative Delta = better than uniform-rank LoRA")
    print("=" * 78)

    for B in args.budgets:
        d_spec, d_rand = [], []
        for seed in args.seeds:
            ur = _final_val(results, B, "uniform_rank", seed)
            ds = _final_val(results, B, "spectral", seed) - ur
            dr = _final_val(results, B, "random", seed) - ur
            d_spec.append(ds)
            d_rand.append(dr)
            paired_rows.append({
                "target_set": "+".join(targets),
                "allocation_scope": args.allocation_scope,
                "budget_type": args.budget_type, "metric": args.metric,
                "budget": B, "seed": seed, "gamma": args.gamma,
                "val_uniform_rank": ur,
                "val_spectral": _final_val(results, B, "spectral", seed),
                "val_random": _final_val(results, B, "random", seed),
                "delta_spectral": ds, "delta_random": dr,
            })

        d_spec, d_rand = np.array(d_spec), np.array(d_rand)

        # Final val loss per method (all four lines), mean +/- std.
        print(f"\n--- budget B={B} ---")
        for m in COMPARE_METHODS:
            vals = np.array([_final_val(results, B, m, s) for s in args.seeds])
            print(f"  {m:>13} final val: {vals.mean():.4f} +/- {vals.std():.4f}")

        print(f"  Delta_spectral: mean {d_spec.mean():+.4f}  "
              f"[min {d_spec.min():+.4f}, max {d_spec.max():+.4f}]  "
              f"({int((d_spec < 0).sum())}/{len(d_spec)} seeds better)")
        print(f"  Delta_random  : mean {d_rand.mean():+.4f}  "
              f"[min {d_rand.min():+.4f}, max {d_rand.max():+.4f}]  "
              f"({int((d_rand < 0).sum())}/{len(d_rand)} seeds better)")

        # ---- Verdict ----
        verdict = _verdict(d_spec, d_rand)
        print(f"  VERDICT: {verdict}")

        # ---- Convergence proxy: is the seed-mean Delta_spectral(step) curve
        #      still moving over the last few checkpoints? If so, too short. ----
        warn = _convergence_warning(results, B, args.seeds)
        if warn:
            print(f"  [!] {warn}")

    # paired_differences.csv
    pf = ["target_set", "allocation_scope", "budget_type", "metric", "budget",
          "seed", "gamma", "val_uniform_rank", "val_spectral", "val_random",
          "delta_spectral", "delta_random"]
    with open("paired_differences.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=pf)
        w.writeheader()
        w.writerows(paired_rows)
    print("\nSaved paired_differences.csv")


def _verdict(d_spec, d_rand):
    """Tiered descriptive verdict; intentionally no inferential p-values."""
    if d_spec.mean() >= 0:
        return "Spectral does NOT beat uniform-rank on average -> no usable signal."
    # spectral is negative on average; compare to random's effect.
    if d_spec.mean() >= d_rand.mean():
        return ("Spectral beats uniform but NOT more than random does "
                "-> signal indistinguishable from 'any non-uniform allocation'.")
    # spectral more negative than random on average; check the ranges overlap.
    overlap = d_spec.max() >= d_rand.min()
    margin = d_rand.mean() - d_spec.mean()
    tag = "ranges overlap, treat as suggestive" if overlap else "ranges separate"
    return (f"Spectral beats uniform AND beats random by {margin:+.4f} on average "
            f"({tag}) -> evidence of a usable spectral signal.")


def _convergence_warning(results, B, seeds):
    """Compare seed-mean Delta_spectral over the last 3 checkpoints. If it is
    still moving by a non-trivial fraction of its final magnitude, the run is
    likely too short to conclude."""
    steps = sorted(_val_at_steps(results, B, "uniform_rank", seeds[0]).keys())
    if len(steps) < 3:
        return None
    curve = []
    for st in steps:
        ds = [_val_at_steps(results, B, "spectral", s)[st]
              - _val_at_steps(results, B, "uniform_rank", s)[st] for s in seeds]
        curve.append(float(np.mean(ds)))
    last3 = curve[-3:]
    moving = max(last3) - min(last3)
    mag = max(abs(curve[-1]), 0.02)
    if moving > 0.3 * mag:
        return (f"Delta_spectral still moving over last 3 checkpoints "
                f"(range {moving:.4f} vs |final| {abs(curve[-1]):.4f}); "
                f"run may be too short to conclude at B={B}.")
    return None


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #
module_cost_cache = {}  # filled in run_compare from the persistent base model


def main():
    p = argparse.ArgumentParser(description="Spectrally-allocated LoRA on GPT-2")
    p.add_argument("--mode", choices=["analyze", "compare"], required=True)
    p.add_argument("--targets", nargs="+", default=ALL_TARGETS, choices=ALL_TARGETS,
                   help="which Conv1D modules to adapt (default: all three)")
    p.add_argument("--metric", default="effective_rank", choices=METRIC_NAMES)
    p.add_argument("--gamma", type=float, default=1.0,
                   help="proportionality exponent for spectral allocation")
    p.add_argument("--allocation-scope", choices=["global", "per_type"], default="global")
    p.add_argument("--budget-type", choices=["rank", "param"], default=None,
                   help="default: param for multi-target runs, rank for single-target")
    p.add_argument("--budgets", type=int, nargs="+", default=None,
                   help="total budgets; default = n_slots * {2,4,8,16}")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4, 5, 6, 7])
    p.add_argument("--seq-len", type=int, default=128)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--max-steps", type=int, default=2000)
    p.add_argument("--eval-every", type=int, default=200)
    p.add_argument("--lr", type=float, default=1e-3)
    args = p.parse_args()

    # De-duplicate targets but keep canonical order.
    args.targets = [t for t in ALL_TARGETS if t in set(args.targets)]
    n_slots = N_BLOCKS * len(args.targets)

    # Resolve budget-type / budgets defaults that depend on the target set.
    if args.budget_type is None:
        args.budget_type = "param" if len(args.targets) > 1 else "rank"
    if args.budgets is None:
        args.budgets = [n_slots * r for r in (2, 4, 8, 16)]

    if args.mode == "analyze":
        run_analyze(args.targets)
        return

    if not torch.cuda.is_available():
        print("ERROR: compare mode requires a CUDA device. Exiting.")
        raise SystemExit(1)
    device = torch.device("cuda")
    print(f"Device: {torch.cuda.get_device_name(device)}")

    # Enable the fast matmul paths. This workload is launch-bound at this size,
    # but TF32 + cuDNN autotuning (fixed seq_len/batch_size) still help.
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")

    run_compare(args, device)


if __name__ == "__main__":
    main()

"""
spectral_lora_pythia.py

Spectrally-allocated LoRA on EleutherAI Pythia (GPT-NeoX) models, adapted from
spectral_lora.py (the GPT-2 version). Same scientific apparatus -- four spectral
metrics, proportional rank/param allocation, four comparison methods, and a
descriptive paired-difference analysis -- but targeting Pythia and adding the
Pythia-specific experiment: how spectral heterogeneity evolves across the 154
intermediate pretraining checkpoints, and how it scales with model size.

Architecture notes (vs GPT-2)
-----------------------------
Pythia is GPT-NeoX with plain `nn.Linear` layers (weight stored (out, in),
computing `x @ W.T + b`), NOT GPT-2's transposed Conv1D. So the adapter is a
clean `LoRALinear`; no transpose bookkeeping. Per-block target modules:
    query_key_value : attention.query_key_value (fused QKV, out = 3*hidden)
    dense           : attention.dense           (attention output proj)
    dense_h_to_4h   : mlp.dense_h_to_4h          (FFN up)
    dense_4h_to_h   : mlp.dense_4h_to_h          (FFN down)
d_in/d_out are read from each layer's actual weight, so non-square fused-QKV and
the FFN projections work automatically. Layer count comes from
config.num_hidden_layers (70m=6, 160m=12, 410m=24, ...), never a constant.

Modes
-----
  --mode analyze    : SVD metrics per layer + within-type/pooled CV gate check.
                      With --models, also a size sweep -> spectral_scaling.csv.
                      CPU only (no training).
  --mode trajectory : load several Pythia checkpoints (git branches stepN) and
                      track how each metric's across-layer CV evolves during
                      pretraining -> spectral_trajectory.csv. CPU only.
  --mode compare    : train uniform_rank / uniform_param / spectral / random at
                      matched budgets with paired Delta analysis. Requires CUDA.
"""

import os
import gc
import csv
import math
import argparse
import contextlib

import numpy as np
import torch
import torch.nn as nn

from transformers import AutoModelForCausalLM, AutoTokenizer, AutoConfig

DEFAULT_MODEL = "EleutherAI/pythia-160m"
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

# GPT-NeoX module paths, keyed by the short name used in --targets.
# Each value is the (submodule, attribute) path *within one decoder layer*.
ALL_TARGETS = ["query_key_value", "dense", "dense_h_to_4h", "dense_4h_to_h"]
TARGET_PATHS = {
    "query_key_value": ("attention", "query_key_value"),
    "dense": ("attention", "dense"),
    "dense_h_to_4h": ("mlp", "dense_h_to_4h"),
    "dense_4h_to_h": ("mlp", "dense_4h_to_h"),
}


# --------------------------------------------------------------------------- #
# LoRA wrapper for nn.Linear (GPT-NeoX). No Conv1D transpose handling needed.
# --------------------------------------------------------------------------- #
class LoRALinear(nn.Module):
    """
    Frozen `nn.Linear` (or bitsandbytes Linear4bit) base + trainable low-rank
    update, no adapter bias.

    nn.Linear stores weight as (out, in) and computes x @ W.T + b. The LoRA
    branch is (x @ A) @ B with A: (in, r), B: (r, out), so out += x @ (A @ B).
    alpha = rank => scaling = alpha/rank = 1. Dims are read from the base layer
    (its `in_features`/`out_features`, falling back to weight.shape), so fused
    QKV and the FFN projections work without special-casing.

    Init: lora_A ~ N(0, init_std^2) with a SMALL std (default 0.01), lora_B = 0.
    The old kaiming_uniform_(a=sqrt(5)) init produced a large-variance A which,
    once B left zero, drove the (x@A)@B update to explode (grad norms in the
    hundreds-to-thousands). B=0 still makes the adapter a no-op at step 0.
    """

    def __init__(self, base: nn.Module, rank: int, init_std: float = 0.01):
        super().__init__()
        self.in_features, self.out_features = linear_dims(base)
        self.rank = int(rank)
        self.scaling = 1.0  # alpha == rank

        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)

        self.lora_A = nn.Parameter(torch.empty(self.in_features, self.rank))
        self.lora_B = nn.Parameter(torch.zeros(self.rank, self.out_features))
        nn.init.normal_(self.lora_A, std=init_std)  # small; B=0 -> initial delta 0

    def forward(self, x):
        return self.base(x) + self.scaling * ((x @ self.lora_A) @ self.lora_B)


def linear_dims(module):
    """(d_in, d_out) for a linear-like module, robust to quantized layers whose
    packed `weight` no longer has the logical (out, in) shape."""
    din = getattr(module, "in_features", None)
    dout = getattr(module, "out_features", None)
    if din is None or dout is None:
        w = module.weight
        dout, din = int(w.shape[0]), int(w.shape[1])
    return int(din), int(dout)


def get_layers(model):
    """Locate the decoder layer ModuleList. GPT-NeoX uses model.gpt_neox.layers,
    but we verify rather than hardcode, and fall back to a structural search."""
    base = getattr(model, "gpt_neox", None)
    if base is not None and hasattr(base, "layers"):
        return base.layers
    n = model.config.num_hidden_layers
    for _, mod in model.named_modules():
        if isinstance(mod, nn.ModuleList) and len(mod) == n:
            return mod
    raise RuntimeError("Could not locate transformer decoder layers in the model.")


def resolve_in_layer(layer, name):
    sub, attr = TARGET_PATHS[name]
    return getattr(getattr(layer, sub), attr)


def set_in_layer(layer, name, mod):
    sub, attr = TARGET_PATHS[name]
    setattr(getattr(layer, sub), attr, mod)


def verify_targets(layers, targets):
    """Resolve every requested target on layer 0, assert it's linear-like, and
    print the path + dims. NeoX naming can drift across transformers versions,
    so we check against the actual loaded module rather than trusting the map."""
    layer0 = layers[0]
    print("Resolved target modules (layer 0):")
    for name in targets:
        try:
            m = resolve_in_layer(layer0, name)
        except AttributeError:
            sub = TARGET_PATHS[name][0]
            avail = [n for n, _ in getattr(layer0, sub, layer0).named_children()]
            raise RuntimeError(
                f"target '{name}' not found at {sub}.* ; available children: {avail}")
        cls = type(m).__name__
        assert isinstance(m, nn.Linear) or "Linear" in cls, \
            f"target '{name}' resolved to {cls}, expected a Linear-like layer"
        din, dout = linear_dims(m)
        sub, attr = TARGET_PATHS[name]
        print(f"  {name:>16} -> {sub}.{attr:<16} {cls}(in={din}, out={dout})")


def build_slots(targets, n_layers):
    """One slot per (layer, module). Fixed order, reused everywhere."""
    return [(li, mod) for li in range(n_layers) for mod in targets]


def module_cost(layers, name):
    """d_in + d_out for a module type, read from the layer-0 instance."""
    din, dout = linear_dims(resolve_in_layer(layers[0], name))
    return din + dout


def count_trainable(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def resolve_model_name(name, deduped):
    if deduped and not name.endswith("-deduped"):
        return name + "-deduped"
    return name


# --------------------------------------------------------------------------- #
# Spectral metrics (model-agnostic; weight layout is irrelevant to SVD)
# --------------------------------------------------------------------------- #
def spectral_metrics_for_weight(W):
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


def compute_metrics(layers, targets):
    """dict[(layer, module)] -> metrics dict, over the given decoder layers."""
    out = {}
    for li, layer in enumerate(layers):
        for mod in targets:
            out[(li, mod)] = spectral_metrics_for_weight(resolve_in_layer(layer, mod).weight)
    return out


def coeff_var(values):
    """std/mean. Near-zero => flat across layers => no allocation signal."""
    arr = np.asarray(values, dtype=np.float64)
    mean = arr.mean()
    return float(arr.std() / mean) if mean != 0 else 0.0


def qkv_split_weights(W, num_heads, head_size):
    """
    Split a fused GPT-NeoX query_key_value weight into per-projection slabs.

    nn.Linear weight has shape (out=3*hidden, in). GPT-NeoX's attention reshapes
    the linear output to (num_heads, 3*head_size) BEFORE slicing Q/K/V, so the
    output rows are laid out per-head as [head0 Q | head0 K | head0 V | head1 Q | ...],
    NOT three contiguous blocks of size hidden. Correct slicing reshapes the
    output rows to (num_heads, 3, head_size, in) and takes one QKV slab,
    returning a (hidden, in) matrix per projection.
    """
    out_dim, in_dim = W.shape
    assert out_dim == num_heads * 3 * head_size, (
        f"qkv out_dim={out_dim} != num_heads*3*head_size={num_heads*3*head_size}")
    W4 = W.view(num_heads, 3, head_size, in_dim)
    Q = W4[:, 0, :, :].reshape(num_heads * head_size, in_dim).contiguous()
    K = W4[:, 1, :, :].reshape(num_heads * head_size, in_dim).contiguous()
    V = W4[:, 2, :, :].reshape(num_heads * head_size, in_dim).contiguous()
    return Q, K, V


# --------------------------------------------------------------------------- #
# Mode: analyze (single model table + gate check; multi-model scaling sweep)
# --------------------------------------------------------------------------- #
def print_analysis(metrics, targets, n_layers, model_name):
    """Per-layer metric table grouped by module type + within-type/pooled CV."""
    print(f"\n##### {model_name} #####")
    for mod in targets:
        print(f"\n=== module: {mod} ===")
        header = f"{'layer':>5} " + " ".join(f"{m:>16}" for m in METRIC_NAMES)
        print(header)
        print("-" * len(header))
        for li in range(n_layers):
            r = metrics[(li, mod)]
            print(f"{li:>5} " + " ".join(f"{r[m]:>16.4f}" for m in METRIC_NAMES))

    print("\nGate check - coefficient of variation (std/mean):")
    print(f"  {'metric':>16}  " + "  ".join(f"{mod:>14}" for mod in targets) + f"  {'POOLED':>10}")
    for m in METRIC_NAMES:
        within = [coeff_var([metrics[(li, mod)][m] for li in range(n_layers)]) for mod in targets]
        pooled = coeff_var([metrics[(li, mod)][m] for li in range(n_layers) for mod in targets])
        cells = "  ".join(f"{cv:>14.4f}" for cv in within)
        print(f"  {m:>16}  {cells}  {pooled:>10.4f}")


def run_analyze(args):
    """CPU-only. One or more models -> per-model tables + spectral_scaling.csv."""
    models = [resolve_model_name(m, args.deduped) for m in (args.models or [args.model])]
    targets = args.targets

    metrics_rows = []     # spectral_metrics.csv (per-layer, with model column)
    scaling_rows = []     # spectral_scaling.csv (per model/module/metric summary)
    pooled_table = {}     # model -> {metric: pooled CV across all target slots}

    for model_name in models:
        print(f"\nLoading {model_name} (rev={args.revision}) on CPU for SVD...")
        model = AutoModelForCausalLM.from_pretrained(model_name, revision=args.revision)
        n_params = sum(p.numel() for p in model.parameters())
        layers = get_layers(model)
        n_layers = len(layers)
        verify_targets(layers, targets)

        metrics = compute_metrics(layers, targets)
        print_analysis(metrics, targets, n_layers, model_name)

        for mod in targets:
            for li in range(n_layers):
                metrics_rows.append({"model": model_name, "module": mod, "layer": li,
                                     **metrics[(li, mod)]})

        # spectral_scaling.csv rows: per-module CV across depth, plus a pooled
        # ("ALL") row = CV across every target slot, which is what scales with size.
        pooled_table[model_name] = {}
        for metric in METRIC_NAMES:
            for mod in targets:
                vals = [metrics[(li, mod)][metric] for li in range(n_layers)]
                scaling_rows.append({"model": model_name, "n_params": n_params, "module": mod,
                                     "metric": metric, "pooled_cv": coeff_var(vals),
                                     "mean_value": float(np.mean(vals))})
            all_vals = [metrics[(li, mod)][metric] for li in range(n_layers) for mod in targets]
            cv_all = coeff_var(all_vals)
            pooled_table[model_name][metric] = cv_all
            scaling_rows.append({"model": model_name, "n_params": n_params, "module": "ALL",
                                 "metric": metric, "pooled_cv": cv_all,
                                 "mean_value": float(np.mean(all_vals))})
        del model
        gc.collect()

    with open("spectral_metrics.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["model", "module", "layer"] + METRIC_NAMES)
        w.writeheader()
        w.writerows(metrics_rows)
    with open("spectral_scaling.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["model", "n_params", "module", "metric",
                                          "pooled_cv", "mean_value"])
        w.writeheader()
        w.writerows(scaling_rows)
    print("\nSaved spectral_metrics.csv and spectral_scaling.csv")

    # Scaling summary: pooled CV (across all target slots) per metric per model.
    print("\nPooled CV (across all target slots) vs model size:")
    head = f"  {'metric':>16}  " + "  ".join(f"{m.split('/')[-1]:>16}" for m in models)
    print(head)
    print("  " + "-" * (len(head) - 2))
    for metric in METRIC_NAMES:
        cells = "  ".join(f"{pooled_table[m][metric]:>16.4f}" for m in models)
        print(f"  {metric:>16}  {cells}")
    print("\n  Rising pooled CV with size => spectral heterogeneity grows with scale\n"
          "  (more for an allocator to exploit in bigger models).")


# --------------------------------------------------------------------------- #
# Mode: trajectory (spectral heterogeneity across pretraining checkpoints)
# --------------------------------------------------------------------------- #
def parse_step(revision):
    """'step1000' -> 1000. 'main' or non-step branches -> None (final/unknown)."""
    if revision.startswith("step"):
        try:
            return int(revision[len("step"):])
        except ValueError:
            return None
    return None


def run_trajectory(args):
    """
    CPU-only. The headline Pythia experiment: Pythia publishes 154 intermediate
    pretraining checkpoints as git branches (step0,1,2,4,...,512, then every
    1000 up to step143000). We load several, compute the spectral metrics for
    every target layer, and track how the *across-layer* coefficient of
    variation of each metric evolves -- i.e. does the spectrum become more or
    less heterogeneous across depth as pretraining proceeds. This determines
    whether (and when) a spectral allocator would have signal to exploit.
    """
    model_name = resolve_model_name(args.model, args.deduped)
    targets = args.targets
    revisions = args.revisions

    rows = []
    # cv_track[metric] = list of (revision, step, pooled_CV_across_target_slots)
    cv_track = {m: [] for m in METRIC_NAMES}

    for rev in revisions:
        step = parse_step(rev)
        print(f"\nLoading {model_name} @ {rev} (step={step}) on CPU...")
        model = AutoModelForCausalLM.from_pretrained(model_name, revision=rev)
        layers = get_layers(model)
        n_layers = len(layers)
        if rev == revisions[0]:
            verify_targets(layers, targets)

        metrics = compute_metrics(layers, targets)
        for mod in targets:
            for li in range(n_layers):
                rows.append({"model": model_name, "revision": rev,
                             "step": step if step is not None else "",
                             "module": mod, "layer": li, **metrics[(li, mod)]})
        for metric in METRIC_NAMES:
            vals = [metrics[(li, mod)][metric] for li in range(n_layers) for mod in targets]
            cv_track[metric].append((rev, step, coeff_var(vals)))
        del model
        gc.collect()

    with open("spectral_trajectory.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["model", "revision", "step", "module", "layer"]
                           + METRIC_NAMES)
        w.writeheader()
        w.writerows(rows)
    print("\nSaved spectral_trajectory.csv")

    # How does across-layer CV (pooled over target slots) change across training?
    print("\nAcross-layer pooled CV vs pretraining checkpoint:")
    head = f"  {'metric':>16}  " + "  ".join(f"{rev:>12}" for rev in revisions)
    print(head)
    print("  " + "-" * (len(head) - 2))
    for metric in METRIC_NAMES:
        cells = "  ".join(f"{cv:>12.4f}" for (_, _, cv) in cv_track[metric])
        print(f"  {metric:>16}  {cells}")

    # Simple first-vs-last trend verdict per metric.
    print("\n  Trend (first -> last checkpoint):")
    for metric in METRIC_NAMES:
        first_cv = cv_track[metric][0][2]
        last_cv = cv_track[metric][-1][2]
        if last_cv > first_cv * 1.1:
            trend = "GROWS"
        elif last_cv < first_cv * 0.9:
            trend = "SHRINKS"
        else:
            trend = "flat"
        print(f"    {metric:>16}: {first_cv:.4f} -> {last_cv:.4f}  [{trend}]")
    print("\n  Heterogeneity that GROWS during pretraining means a spectral")
    print("  allocator gains signal as the model trains; flat/shrinking means not.")


# --------------------------------------------------------------------------- #
# Allocation (identical math to the GPT-2 version)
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
    total_param| until none improves. (Preserved fix: lands exactly/near-exactly
    on the param target rather than drifting.)"""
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
    """Per-slot ranks proportional to score**gamma under a rank or param budget."""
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

    base_param = min_rank * costs.sum()
    remaining = total - base_param
    assert remaining >= -1e-6, f"param budget {total:.0f} below floor {base_param:.0f}"
    ranks = [max(min_rank, min_rank + int(round(remaining * wi / ci)))
             for wi, ci in zip(w, costs)]
    return _repair_param(ranks, costs.tolist(), total, min_rank)


def _final_repair(ranks, costs, B, budget_type, min_rank):
    """Force a raw allocation onto the exact budget. EVERY method goes through
    this, so no method can silently drift off-budget:
      rank  : repair sum(r_i) == B exactly        (_repair_rank_sum)
      param : repair sum(r_i*cost_i) == P = B*mean(cost)  (_repair_param)
    """
    ranks = list(ranks)
    if budget_type == "rank":
        return _repair_rank_sum(ranks, int(B), min_rank)
    P = B * float(np.mean(costs))
    _repair_param(ranks, list(costs), P, min_rank)
    return ranks


def build_allocation(method, slots, costs, scores, B, budget_type,
                     scope, gamma, targets, seed, min_rank=1):
    """Per-slot ranks for one comparison method. P = B*mean(cost), so rank and
    param budgets coincide when all target shapes are equal.

    Each method computes a *raw* allocation reflecting its intent, then ALL of
    them are forced onto the common budget by `_final_repair`. This is the fix
    for the silent-mismatch bug: previously the two uniform methods returned
    early under a param budget without any param repair and drifted off P."""
    n = len(slots)
    costs = np.asarray(costs, dtype=np.float64)
    P = B * costs.mean()
    total = B if budget_type == "rank" else P

    if method == "uniform_rank":
        # Standard-LoRA reference: every slot the same rank (exact when B is a
        # multiple of n; otherwise the final repair nudges it onto budget).
        r = (B // n) if budget_type == "rank" else int(round(P / costs.sum()))
        ranks = [max(min_rank, r)] * n

    elif method == "uniform_param":
        # Equal param share per slot, ranks backed out per slot's cost.
        if budget_type == "param":
            share = P / n
        else:  # rank budget: equal share K with sum(r) ~ B  ->  K = B / sum(1/c)
            share = B / np.sum(1.0 / costs)
        ranks = [max(min_rank, int(round(share / c))) for c in costs]

    elif method in ("spectral", "random"):
        if method == "spectral":
            sc, g = np.asarray(scores, dtype=np.float64), gamma
        else:
            sc, g = np.random.default_rng(seed).dirichlet(np.ones(n)), 1.0
        if scope == "global":
            ranks = allocate_proportional(sc, costs, total, budget_type, g, min_rank)
        else:
            # per_type: split the budget across module types by layer count
            # (equal, since every type has the same number of layers), allocate
            # within each type, then let the final repair settle global drift.
            ranks = [0] * n
            for t in targets:
                idx = [i for i, (li, mod) in enumerate(slots) if mod == t]
                sub_total = total * len(idx) / n
                sub = allocate_proportional(sc[idx], costs[idx], sub_total,
                                            budget_type, g, min_rank)
                for j, i in enumerate(idx):
                    ranks[i] = sub[j]
    else:
        raise ValueError(method)

    # Unified, mandatory budget repair for every method.
    return _final_repair(ranks, costs, B, budget_type, min_rank)


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
# Datasets for the headroom probe. The tokenization/blocking pipeline below is
# identical for all of them, and seq_len/batch_size are held fixed by the caller,
# so the val-loss numbers are directly comparable across tasks.
DATASETS = ["wikitext2", "code", "math", "german", "japanese", "korean", "chinese", "logic"]

# Per-dataset config that needs to reach load_raw_texts but doesn't fit its
# (dataset,) signature. Set from main() after argparse so we don't have to thread
# args through every existing dataset call site.
_LOGIC_CONFIG = {"hops": 3}


def _task_label(dataset):
    """Human-friendly task name used in artifact filenames."""
    return {"math": "gsm8k"}.get(dataset, dataset)

FALLBACK_TEXT = (
    "The quick brown fox jumps over the lazy dog. " * 400
    + "Machine learning models adapt their weights to data. " * 400
    + "Low rank adaptation injects trainable factors into frozen layers. " * 400
)

# Cap docs read per split so loading/tokenization stays bounded and comparable
# across datasets (a couple million tokens is far more than a 2000-step probe needs).
_MAX_TRAIN_DOCS = 20000
_MAX_VAL_DOCS = 2000


def _join(texts):
    return "\n".join(t for t in texts if t and t.strip())


def _generate_logic_examples(n_examples, n_hops, seed):
    """
    Generate synthetic multi-step relational reasoning examples. Each example is
    a chain of `n_hops` premises whose composition forces a Yes/No answer that
    cannot be guessed from any single premise. The four relation families used:

      taller : transitive ordering (... is taller than ...)
      spatial: 1-D ordering (... is to the left of ...)
      syllog : universal subsumption (all Xs are Ys ; transitive)
      kin    : parent chain (... is ...'s parent ; ancestor titles)

    "No" examples are produced by REVERSING subject/object of the question, so
    the answer is determinate (not merely "cannot conclude") and the deduction
    really is over the full chain. Half the examples are Yes, half No.

    The task is purely deductive over the stated premises -- no world knowledge
    is required (we use made-up syllogism categories like "blickets" to prevent
    pattern-matching against pretrained associations).
    """
    import random
    rng = random.Random(seed)

    NAMES = ["Alice", "Bob", "Carol", "David", "Eve", "Frank", "Grace", "Henry",
             "Ivy", "Jack", "Kate", "Liam", "Maya", "Noah", "Olive", "Paul",
             "Quinn", "Rose", "Sam", "Tom", "Uma", "Vince", "Wendy", "Xander",
             "Yara", "Zoe"]
    OBJECTS = ["box", "cup", "plate", "lamp", "book", "vase", "clock", "chair",
               "table", "bowl", "candle", "phone", "key", "mug", "pen"]
    # Nonce categories so syllogisms are forced to be deductive (no pretrained
    # "cats are mammals" world-knowledge shortcut).
    CATEGORIES = ["blicket", "torg", "wug", "dax", "fep", "lorp", "mip", "ral",
                  "stib", "vob", "zem", "kib", "nax", "garp", "yip", "fim", "plox"]
    KIN_TITLES = {
        1: "parent", 2: "grandparent", 3: "great-grandparent",
        4: "great-great-grandparent", 5: "great-great-great-grandparent",
        6: "great-great-great-great-grandparent",
    }

    if n_hops < 1:
        raise ValueError("--logic-hops must be >= 1")
    n_entities = n_hops + 1
    if n_entities > min(len(NAMES), len(OBJECTS), len(CATEGORIES)):
        raise ValueError(f"--logic-hops {n_hops} needs {n_entities} entities; "
                         f"increase NAMES/OBJECTS/CATEGORIES pools.")

    # --- Anti-shortcut measures ---
    # (1) Each generator SHUFFLES its premise list before joining, so the textual
    #     position of an entity no longer correlates with its chain position.
    #     This kills the "question subject appears earlier in premises => Yes"
    #     leak that an audit caught in the chain-ordered version of this dataset.
    # (2) "No" examples come from TWO distinct sources, not just question reversal:
    #       - reverse        : full chain present, question asks the inverse pair
    #       - missing_link   : an INTERIOR premise is dropped so the chain between
    #                          the two endpoint entities is broken; answer is "No"
    #                          because the relationship cannot be concluded.
    #     The missing-link path needs an interior premise to drop without removing
    #     either endpoint name from the surviving premises, which requires the
    #     chain to have at least 3 hops. For shorter chains we fall back to
    #     reversal-only (the audit should still pass because (1) alone kills the
    #     dominant shortcut; missing-link is the second layer of hardening).
    can_missing = n_hops >= 3
    MISSING_FRACTION_OF_NO = 1.0 / 3.0

    def _shuffled(prem_list):
        rng.shuffle(prem_list)
        return " ".join(prem_list)

    def gen_taller(mode):
        names = rng.sample(NAMES, n_entities)
        prem = [f"{names[i]} is taller than {names[i + 1]}." for i in range(n_hops)]
        if mode == "missing":
            del prem[rng.randint(1, n_hops - 2)]  # interior only -> endpoints survive
            q = f"Is {names[0]} taller than {names[-1]}?"
        else:
            i, j = sorted(rng.sample(range(n_entities), 2))   # i < j -> i is taller
            q = (f"Is {names[i]} taller than {names[j]}?"
                 if mode == "yes" else f"Is {names[j]} taller than {names[i]}?")
        return _shuffled(prem), q

    def gen_spatial(mode):
        items = rng.sample(OBJECTS, n_entities)
        prem = [f"The {items[i]} is to the left of the {items[i + 1]}."
                for i in range(n_hops)]
        if mode == "missing":
            del prem[rng.randint(1, n_hops - 2)]
            q = f"Is the {items[0]} to the left of the {items[-1]}?"
        else:
            i, j = sorted(rng.sample(range(n_entities), 2))
            q = (f"Is the {items[i]} to the left of the {items[j]}?"
                 if mode == "yes"
                 else f"Is the {items[j]} to the left of the {items[i]}?")
        return _shuffled(prem), q

    def gen_syllog(mode):
        cats = rng.sample(CATEGORIES, n_entities)
        prem = [f"All {cats[i]}s are {cats[i + 1]}s." for i in range(n_hops)]
        if mode == "missing":
            del prem[rng.randint(1, n_hops - 2)]
            q = f"Are all {cats[0]}s {cats[-1]}s?"
        elif mode == "yes":
            q = f"Are all {cats[0]}s {cats[-1]}s?"
        else:  # reverse
            q = f"Are all {cats[-1]}s {cats[0]}s?"
        return _shuffled(prem), q

    def gen_kin(mode):
        names = rng.sample(NAMES, n_entities)
        prem = [f"{names[i]} is {names[i + 1]}'s parent." for i in range(n_hops)]
        title = KIN_TITLES.get(n_hops, "ancestor")
        if mode == "missing":
            del prem[rng.randint(1, n_hops - 2)]
            q = f"Is {names[0]} {names[-1]}'s {title}?"
        elif mode == "yes":
            q = f"Is {names[0]} {names[-1]}'s {title}?"
        else:  # reverse
            q = f"Is {names[-1]} {names[0]}'s {title}?"
        return _shuffled(prem), q

    GENS = [gen_taller, gen_spatial, gen_syllog, gen_kin]

    examples = []
    for i in range(n_examples):
        gen = rng.choice(GENS)
        if i % 2 == 0:
            mode, label = "yes", "Yes"
        else:
            label = "No"
            if can_missing and rng.random() < MISSING_FRACTION_OF_NO:
                mode = "missing"
            else:
                mode = "reverse"
        premises, question = gen(mode)
        # Same prompt+answer concatenation style as the GSM8K branch ("q\na").
        examples.append(f"{premises}\n{question}\nAnswer: {label}")
    return examples


def load_raw_texts(dataset):
    """Return (train_text, val_text) for the chosen task. Same downstream
    tokenization/blocking is applied to all, so losses are comparable."""
    from datasets import load_dataset

    if dataset == "wikitext2":
        # General English (low LoRA headroom: base is already competent here).
        ds = load_dataset("wikitext", "wikitext-2-raw-v1")
        return (_join(ds["train"]["text"][:_MAX_TRAIN_DOCS]),
                _join(ds["validation"]["text"][:_MAX_VAL_DOCS]))

    if dataset == "code":
        # Python source (strong domain shift from a text-pretrained base).
        # Stream so we never download the whole corpus for a small probe.
        stream = load_dataset("codeparrot/codeparrot-clean-valid",
                              split="train", streaming=True)
        docs = []
        for i, ex in enumerate(stream):
            if i >= _MAX_TRAIN_DOCS + _MAX_VAL_DOCS:
                break
            docs.append(ex["content"])
        return _join(docs[:_MAX_TRAIN_DOCS]), _join(docs[_MAX_TRAIN_DOCS:])

    if dataset == "math":
        # Grade-school math word problems (GSM8K): structured reasoning + symbols.
        # Newer `datasets` versions require the namespaced id; bare 'gsm8k' is rejected.
        ds = load_dataset("openai/gsm8k", "main")
        def fmt(split, cap):
            return _join([f"{q}\n{a}" for q, a in
                          zip(split["question"][:cap], split["answer"][:cap])])
        return fmt(ds["train"], _MAX_TRAIN_DOCS), fmt(ds["test"], _MAX_VAL_DOCS)

    if dataset == "german":
        # German Wikipedia (the most reliably-ungated German plain-text source).
        # Streamed so we don't pull the full ~6GB for a 4000-step probe. Pythia
        # was pretrained on the (predominantly English) Pile, so German is a
        # genuine lexical/syntactic shift while staying trainable -- the
        # maximally different counterpoint to GSM8K's reasoning task.
        stream = load_dataset("wikimedia/wikipedia", "20231101.de",
                              split="train", streaming=True)
        docs = []
        for i, ex in enumerate(stream):
            if i >= _MAX_TRAIN_DOCS + _MAX_VAL_DOCS:
                break
            docs.append(ex["text"])
        return _join(docs[:_MAX_TRAIN_DOCS]), _join(docs[_MAX_TRAIN_DOCS:])

    if dataset == "japanese":
        # Japanese Wikipedia. Identical preprocessing to the German path; the
        # only difference is the Wikipedia config string. Pythia's BPE tokenizer
        # is English-trained, so non-Latin scripts get fragmented into many
        # tokens per character -- expected and intentionally left alone (no
        # special normalization) so the comparison stays clean.
        stream = load_dataset("wikimedia/wikipedia", "20231101.ja",
                              split="train", streaming=True)
        docs = []
        for i, ex in enumerate(stream):
            if i >= _MAX_TRAIN_DOCS + _MAX_VAL_DOCS:
                break
            docs.append(ex["text"])
        return _join(docs[:_MAX_TRAIN_DOCS]), _join(docs[_MAX_TRAIN_DOCS:])

    if dataset == "korean":
        # Korean Wikipedia. Same preprocessing as German; only the config changes.
        stream = load_dataset("wikimedia/wikipedia", "20231101.ko",
                              split="train", streaming=True)
        docs = []
        for i, ex in enumerate(stream):
            if i >= _MAX_TRAIN_DOCS + _MAX_VAL_DOCS:
                break
            docs.append(ex["text"])
        return _join(docs[:_MAX_TRAIN_DOCS]), _join(docs[_MAX_TRAIN_DOCS:])

    if dataset == "chinese":
        # Chinese Wikipedia. Same preprocessing as German; only the config changes.
        stream = load_dataset("wikimedia/wikipedia", "20231101.zh",
                              split="train", streaming=True)
        docs = []
        for i, ex in enumerate(stream):
            if i >= _MAX_TRAIN_DOCS + _MAX_VAL_DOCS:
                break
            docs.append(ex["text"])
        return _join(docs[:_MAX_TRAIN_DOCS]), _join(docs[_MAX_TRAIN_DOCS:])

    if dataset == "logic":
        # Synthetic multi-step deductive reasoning. Difficulty is tuned by
        # --logic-hops; train/val use disjoint seeds so no example overlaps.
        # Generates plenty of variety (10k/1k) -- the same tokenize/block-pack
        # pipeline below treats it identically to GSM8K text.
        hops = _LOGIC_CONFIG["hops"]
        train = _generate_logic_examples(10000, hops, seed=20251231)
        val = _generate_logic_examples(1000, hops, seed=20240101)
        return _join(train), _join(val)

    raise ValueError(f"unknown dataset '{dataset}' (choices: {DATASETS})")


def load_text_blocks(tokenizer, seq_len, dataset="wikitext2"):
    try:
        train_text, val_text = load_raw_texts(dataset)
        print(f"Loaded dataset '{dataset}'.")
    except Exception as e:
        print(f"Could not load dataset '{dataset}' ({e}); using hardcoded fallback "
              f"text. WARNING: headroom numbers will NOT be meaningful.")
        train_text, val_text = FALLBACK_TEXT, FALLBACK_TEXT[: len(FALLBACK_TEXT) // 5]

    def to_blocks(text):
        ids = tokenizer(text, return_tensors="pt").input_ids[0]
        n = (ids.numel() // seq_len) * seq_len
        return ids[:n].view(-1, seq_len)

    return to_blocks(train_text), to_blocks(val_text)


# --------------------------------------------------------------------------- #
# Optional Weights & Biases logging (opt-in via --wandb)
# --------------------------------------------------------------------------- #
def init_wandb(args, mode, config):
    """Start a W&B run if --wandb is set, wandb is importable, and an API key is
    available in the environment. Never hard-codes the key. Returns the run or
    None (so all logging calls below are no-ops when disabled)."""
    if not getattr(args, "wandb", False):
        return None
    try:
        import wandb
    except ImportError:
        print("  [wandb] not installed (`pip install wandb`); continuing without logging.")
        return None
    if "WANDB_API_KEY" not in os.environ:
        print("  [wandb] WANDB_API_KEY not in env; run `export WANDB_API_KEY=...` "
              "(or `wandb login`) first. Continuing without logging.")
        return None
    # Accept "entity/project" or just "project".
    if "/" in args.wandb_project:
        entity, project = args.wandb_project.split("/", 1)
    else:
        entity, project = None, args.wandb_project
    run = wandb.init(entity=entity, project=project, job_type=mode, config=config,
                     name=f"{mode}-{config.get('dataset', '')}-{config.get('model', '').split('/')[-1]}")
    print(f"  [wandb] logging to {run.url}")
    return run


def wandb_log(run, data, step=None):
    if run is not None:
        run.log(data, step=step)


def wandb_log_table(run, name, rows, columns):
    if run is None:
        return
    import wandb
    table = wandb.Table(columns=list(columns))
    for r in rows:
        table.add_data(*[r.get(c, None) for c in columns])
    run.log({name: table})


# --------------------------------------------------------------------------- #
# Training / evaluation
# --------------------------------------------------------------------------- #
@torch.no_grad()
def evaluate(model, val_ids, batch_size, max_batches=25):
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


def _wrap_slots(model, layers, originals, slots, ranks, device, load_4bit):
    """Attach fresh LoRA adapters to a persistent, already-frozen base model."""
    for (li, mod), r in zip(slots, ranks):
        set_in_layer(layers[li], mod, LoRALinear(originals[(li, mod)], r))
    if load_4bit:
        # A 4-bit base cannot be .to()'d; move only the (small) adapter params.
        for m in model.modules():
            if isinstance(m, LoRALinear):
                m.lora_A.data = m.lora_A.data.to(device)
                m.lora_B.data = m.lora_B.data.to(device)
    else:
        model.to(device)  # base already resident; this moves the new LoRA params
    for m in model.modules():
        if isinstance(m, LoRALinear):
            m.lora_A.requires_grad_(True)
            m.lora_B.requires_grad_(True)
            assert m.lora_A.numel() + m.lora_B.numel() == m.rank * (m.in_features + m.out_features)


def _unwrap_slots(layers, originals, slots):
    for (li, mod) in slots:
        set_in_layer(layers[li], mod, originals[(li, mod)])


def train_one(model, layers, originals, slots, ranks, train_ids, val_ids, args, device, seed):
    """Train one allocation on the persistent frozen base; attach/detach only the
    LoRA adapters per run. Returns (trainable, rank_sum, checkpoints)."""
    torch.manual_seed(seed)        # torch RNG: LoRA init + batch order
    torch.cuda.manual_seed_all(seed)

    _wrap_slots(model, layers, originals, slots, ranks, device, args.load_4bit)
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

    _unwrap_slots(layers, originals, slots)
    del optimizer, params
    gc.collect()
    torch.cuda.empty_cache()
    return trainable, int(sum(ranks)), checkpoints


# --------------------------------------------------------------------------- #
# Mode: compare + paired-difference analysis
# --------------------------------------------------------------------------- #
PARAM_SPREAD_TOL = 0.02  # tight: param budgets must match within 2% across methods


def lora_params(ranks, costs):
    """Trainable LoRA params for an allocation = sum_i r_i*(d_in_i+d_out_i)."""
    return int(sum(int(r) * int(c) for r, c in zip(ranks, costs)))


def preflight_budget_check(plan, budget_type, B, costs):
    """
    Fail-fast budget gate. `plan` maps (method, seed) -> ranks. We derive
    rank_sum and trainable params *without training*, print them, and HALT
    (raise) if the methods are not budget-matched. There is intentionally no
    code path that proceeds to training when this check fails.

      rank  : every method/seed must have sum(ranks) == B exactly. (Params may
              differ across methods when module shapes differ -- that is by
              design under a rank budget; they coincide for a single shape.)
      param : trainable-param spread across all method/seeds must be <= 2%.
    """
    stats = {(m, s): (sum(r), lora_params(r, costs)) for (m, s), r in plan.items()}

    print(f"\n=== Pre-flight budget check  (B={B}, budget_type={budget_type}) ===")
    print(f"  {'method':>13}  {'rank_sum':>20}  {'trainable_params':>24}")
    for method in COMPARE_METHODS:
        rs = sorted({stats[(method, s)][0] for s in {k[1] for k in plan}})
        tp = sorted({stats[(method, s)][1] for s in {k[1] for k in plan}})
        rs_str = str(rs[0]) if len(rs) == 1 else f"{rs} (varies)"
        tp_str = f"{tp[0]:,}" if len(tp) == 1 else f"{[f'{x:,}' for x in tp]} (varies)"
        print(f"  {method:>13}  {rs_str:>20}  {tp_str:>24}")

    rank_sums = [v[0] for v in stats.values()]
    tps = [v[1] for v in stats.values()]
    if budget_type == "rank":
        if set(rank_sums) != {B}:
            bad = {f"{m}/seed{s}": stats[(m, s)][0]
                   for (m, s) in plan if stats[(m, s)][0] != B}
            raise RuntimeError(
                f"BUDGET MISMATCH (rank) at B={B}: not all rank_sums equal {B}. "
                f"Offenders: {bad}. Refusing to train.")
    else:
        mean = sum(tps) / len(tps)
        spread = (max(tps) - min(tps)) / mean
        if spread > PARAM_SPREAD_TOL:
            per = {m: sorted({stats[(m, s)][1] for s in {k[1] for k in plan}})
                   for m in COMPARE_METHODS}
            raise RuntimeError(
                f"BUDGET MISMATCH (param) at B={B}: trainable spread "
                f"{spread:.3%} > {PARAM_SPREAD_TOL:.0%}. Per-method params: {per}. "
                f"Refusing to train.")
    print(f"  -> matched ({'rank_sum==B' if budget_type=='rank' else 'param spread within tol'}); proceeding.")


def load_base_for_compare(model_name, revision, load_4bit, device):
    """Load the frozen base for training: 4-bit (QLoRA-style) if requested and
    bitsandbytes is available, otherwise bf16. The base is always frozen."""
    if load_4bit:
        try:
            import bitsandbytes  # noqa: F401
            from transformers import BitsAndBytesConfig
            bnb = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
            model = AutoModelForCausalLM.from_pretrained(
                model_name, revision=revision, quantization_config=bnb,
                torch_dtype=torch.bfloat16, device_map={"": device.index or 0})
            print("Loaded base in 4-bit (nf4) via bitsandbytes; adapters stay bf16/fp32.")
        except ImportError:
            print("bitsandbytes not available; falling back to bf16 base.")
            load_4bit = False
            model = AutoModelForCausalLM.from_pretrained(
                model_name, revision=revision, torch_dtype=torch.bfloat16).to(device)
    else:
        model = AutoModelForCausalLM.from_pretrained(
            model_name, revision=revision, torch_dtype=torch.bfloat16).to(device)
    for p in model.parameters():
        p.requires_grad_(False)
    return model, load_4bit


def run_compare(args, device):
    model_name = resolve_model_name(args.model, args.deduped)
    targets = args.targets

    run = init_wandb(args, "compare", {
        "model": model_name, "dataset": args.dataset, "targets": targets,
        "metric": args.metric, "gamma": args.gamma, "budget_type": args.budget_type,
        "allocation_scope": args.allocation_scope, "budgets": args.budgets,
        "seeds": args.seeds, "max_steps": args.max_steps, "lr": args.lr,
        "seq_len": args.seq_len, "batch_size": args.batch_size, "revision": args.revision})

    print(f"Model: {model_name} (rev={args.revision}) | targets: {targets}")
    model, args.load_4bit = load_base_for_compare(model_name, args.revision, args.load_4bit, device)
    layers = get_layers(model)
    n_layers = len(layers)
    verify_targets(layers, targets)

    slots = build_slots(targets, n_layers)
    n_slots = len(slots)
    print(f"n_layers: {n_layers} | slots: {n_slots} | scope: {args.allocation_scope} "
          f"| budget_type: {args.budget_type} | metric: {args.metric} | gamma: {args.gamma}")
    print(f"Budgets: {args.budgets} | seeds: {args.seeds} | "
          f"max_steps: {args.max_steps} | eval_every: {args.eval_every}")
    print(f"Total training runs: {len(args.budgets) * len(COMPARE_METHODS) * len(args.seeds)}\n")

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    train_ids, val_ids = load_text_blocks(tokenizer, args.seq_len, args.dataset)
    train_ids, val_ids = train_ids.to(device), val_ids.to(device)
    print(f"train blocks: {train_ids.size(0)}, val blocks: {val_ids.size(0)}")

    # Spectral scores for allocation. For a 4-bit base the packed weights can't be
    # SVD'd directly, so read the scores from a short fp32 CPU load of the same
    # checkpoint; otherwise read them from the (bf16) training model itself.
    if args.load_4bit:
        tmp = AutoModelForCausalLM.from_pretrained(model_name, revision=args.revision,
                                                   torch_dtype=torch.float32)
        metrics = compute_metrics(get_layers(tmp), targets)
        del tmp
        gc.collect()
    else:
        metrics = compute_metrics(layers, targets)
    scores = [metrics[s][args.metric] for s in slots]

    for mod in targets:
        module_cost_cache[mod] = module_cost(layers, mod)
    costs = [module_cost_cache[mod] for (_, mod) in slots]
    print("Module costs (d_in+d_out): " +
          ", ".join(f"{m}={module_cost_cache[m]}" for m in targets))

    originals = {(li, mod): resolve_in_layer(layers[li], mod) for (li, mod) in slots}

    results, csv_rows = {}, []
    for B in args.budgets:
        if B < n_slots:
            raise RuntimeError(f"budget {B} < {n_slots} slots (min_rank=1 needs "
                               f">= {n_slots}). Raise the budget for these targets.")

        # ---- Pre-flight: build EVERY allocation and verify budget match BEFORE
        #      spending any compute. Halts here if methods are not matched. ----
        plan = {(method, seed): build_allocation(method, slots, costs, scores, B,
                                                 args.budget_type, args.allocation_scope,
                                                 args.gamma, targets, seed)
                for seed in args.seeds for method in COMPARE_METHODS}
        preflight_budget_check(plan, args.budget_type, B, costs)

        # ---- Train (only reached if the budget check passed) ----
        for seed in args.seeds:
            for method in COMPARE_METHODS:
                ranks = plan[(method, seed)]
                metric_label = args.metric if method == "spectral" else (
                    "dirichlet" if method == "random" else "none")
                planned_rs, planned_tp = sum(ranks), lora_params(ranks, costs)
                print(f"[B={B}] {method:>13} seed={seed} ranks={ranks}")
                trainable, rank_sum, ckpts = train_one(
                    model, layers, originals, slots, ranks, train_ids, val_ids, args, device, seed)
                # The instantiated model must match the vetted plan exactly.
                if (rank_sum, trainable) != (planned_rs, planned_tp):
                    raise RuntimeError(
                        f"plan/model mismatch at B={B} {method} seed={seed}: "
                        f"planned (rank_sum={planned_rs}, params={planned_tp}) "
                        f"!= built (rank_sum={rank_sum}, params={trainable}).")
                results[(B, method, seed)] = {
                    "checkpoints": ckpts, "trainable": trainable, "rank_sum": rank_sum}
                for step, vl in ckpts:
                    csv_rows.append({
                        "model": model_name, "revision": args.revision,
                        "target_set": "+".join(targets),
                        "allocation_scope": args.allocation_scope,
                        "budget_type": args.budget_type,
                        "method": method, "metric": metric_label, "budget": B,
                        "seed": seed, "gamma": args.gamma,
                        "trainable_params": trainable, "step": step, "val_loss": vl,
                    })
                print(f"    final val_loss = {ckpts[-1][1]:.4f}  "
                      f"(trainable={trainable:,}, rank_sum={rank_sum})")

    del model
    gc.collect()
    torch.cuda.empty_cache()

    fields = ["model", "revision", "target_set", "allocation_scope", "budget_type",
              "method", "metric", "budget", "seed", "gamma", "trainable_params",
              "step", "val_loss"]
    with open("spectral_comparison.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(csv_rows)
    print("\nSaved spectral_comparison.csv")
    wandb_log_table(run, "spectral_comparison", csv_rows, fields)

    paired_analysis(results, args, targets, model_name, run=run)
    if run is not None:
        run.finish()


def _final_val(results, B, method, seed):
    return results[(B, method, seed)]["checkpoints"][-1][1]


def _val_at_steps(results, B, method, seed):
    return dict(results[(B, method, seed)]["checkpoints"])


def paired_analysis(results, args, targets, model_name, run=None):
    """Per-seed paired differences vs uniform_rank. Descriptive stats only
    (mean, min, max); no p-values (too few seeds for inferential testing)."""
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
                "model": model_name, "revision": args.revision,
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
        print(f"  VERDICT: {_verdict(d_spec, d_rand)}")
        warn = _convergence_warning(results, B, args.seeds)
        if warn:
            print(f"  [!] {warn}")
        # Per-budget summary scalars (one point per budget; keyed by budget value).
        wandb_log(run, {
            "budget": B,
            "delta_spectral_mean": float(d_spec.mean()),
            "delta_spectral_min": float(d_spec.min()),
            "delta_spectral_max": float(d_spec.max()),
            "delta_random_mean": float(d_rand.mean()),
            "delta_random_min": float(d_rand.min()),
            "delta_random_max": float(d_rand.max()),
        })

    pf = ["model", "revision", "target_set", "allocation_scope", "budget_type",
          "metric", "budget", "seed", "gamma", "val_uniform_rank", "val_spectral",
          "val_random", "delta_spectral", "delta_random"]
    with open("paired_differences.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=pf)
        w.writeheader()
        w.writerows(paired_rows)
    print("\nSaved paired_differences.csv")
    wandb_log_table(run, "paired_differences", paired_rows, pf)


def _verdict(d_spec, d_rand):
    if d_spec.mean() >= 0:
        return "Spectral does NOT beat uniform-rank on average -> no usable signal."
    if d_spec.mean() >= d_rand.mean():
        return ("Spectral beats uniform but NOT more than random does "
                "-> signal indistinguishable from 'any non-uniform allocation'.")
    overlap = d_spec.max() >= d_rand.min()
    margin = d_rand.mean() - d_spec.mean()
    tag = "ranges overlap, treat as suggestive" if overlap else "ranges separate"
    return (f"Spectral beats uniform AND beats random by {margin:+.4f} on average "
            f"({tag}) -> evidence of a usable spectral signal.")


def _convergence_warning(results, B, seeds):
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
# Mode: diagnose (one config, rich logging, no sweep / no allocation / no seeds)
# --------------------------------------------------------------------------- #
def _amp_ctx(device):
    """bf16 autocast on CUDA; plain fp32 on CPU (so the smoke test runs anywhere)."""
    if device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


@torch.no_grad()
def evaluate_diag(model, val_ids, batch_size, device, max_batches=20):
    """Mean causal-LM loss over a small fixed val subset (same loss as compare)."""
    model.eval()
    total, count = 0.0, 0
    for start in range(0, val_ids.size(0) - batch_size + 1, batch_size):
        if count >= max_batches:
            break
        batch = val_ids[start:start + batch_size]
        with _amp_ctx(device):
            total += model(input_ids=batch, labels=batch).loss.item()
        count += 1
    model.train()
    return total / max(count, 1)


def _mean_abs_change(current_params, init_tensors):
    """Mean |current - init| over every element, pooled across all adapters."""
    tot, cnt = 0.0, 0
    for cur, init in zip(current_params, init_tensors):
        d = (cur.detach().float().cpu() - init.float().cpu()).abs()
        tot += d.sum().item()
        cnt += d.numel()
    return tot / max(cnt, 1)


def _grad_global_norm(params):
    """Total L2 norm over all param grads (used to read the POST-clip norm,
    after clip_grad_norm_ has rescaled the grads in place)."""
    norms = [p.grad.detach().norm() for p in params if p.grad is not None]
    if not norms:
        return 0.0
    return float(torch.norm(torch.stack(norms)))


def run_diagnose(args, device):
    """
    Train ONE configuration (uniform rank `diag_rank` on the chosen targets) with
    rich per-50-step logging, to localize the stability problem to LR vs steps vs
    adapter-wiring vs eval/data -- without any sweep, allocation, or seed loop.
    """
    model_name = resolve_model_name(args.model, args.deduped)
    targets = args.diag_targets
    print(f"DIAGNOSE: {model_name} (rev={args.revision}) | dataset={args.dataset} | "
          f"targets={targets} | rank={args.diag_rank} | lora_init_std={args.lora_init_std} | "
          f"peak_lr={args.lr} | clip_norm={args.clip_norm} | warmup={args.warmup_steps} | "
          f"sched=warmup+cosine->{args.min_lr_ratio:.0%} | "
          f"max_steps={args.max_steps} | device={device.type}")

    run = init_wandb(args, "diagnose", {
        "model": model_name, "dataset": args.dataset, "targets": targets,
        "rank": args.diag_rank, "lora_init_std": args.lora_init_std, "peak_lr": args.lr,
        "clip_norm": args.clip_norm, "warmup_steps": args.warmup_steps,
        "min_lr_ratio": args.min_lr_ratio, "max_steps": args.max_steps,
        "seq_len": args.seq_len, "batch_size": args.batch_size, "revision": args.revision})

    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(model_name, revision=args.revision,
                                                 torch_dtype=dtype)
    layers = get_layers(model)
    verify_targets(layers, targets)
    slots = build_slots(targets, len(layers))

    # Inject uniform-rank LoRA, freeze base, enable only the adapters.
    originals = {(li, mod): resolve_in_layer(layers[li], mod) for (li, mod) in slots}
    for (li, mod) in slots:
        set_in_layer(layers[li], mod,
                     LoRALinear(originals[(li, mod)], args.diag_rank, init_std=args.lora_init_std))
    model.to(device)
    for p in model.parameters():
        p.requires_grad_(False)
    lora_mods = [m for m in model.modules() if isinstance(m, LoRALinear)]
    for m in lora_mods:
        m.lora_A.requires_grad_(True)
        m.lora_B.requires_grad_(True)

    # ---- Check 1: adapter is actually trainable (and base is not) ----
    sample = lora_mods[0]
    base_rg = sample.base.weight.requires_grad
    print("\n[check 1] Adapter wiring (before step 1):")
    print(f"  trainable params : {count_trainable(model):,}  over {len(lora_mods)} adapters")
    print(f"  lora_A.requires_grad = {sample.lora_A.requires_grad}")
    print(f"  lora_B.requires_grad = {sample.lora_B.requires_grad}")
    print(f"  base.weight.requires_grad = {base_rg}  (must be False)")
    # Runtime check of the LoRA scaling and shapes (should be scaling=alpha/rank=1,
    # not some large number; qkv on 160m is in=768, out=2304).
    print(f"  adapter[0] scaling = {sample.scaling}  rank = {sample.rank}  "
          f"(scaling should be alpha/rank = 1.0)")
    print(f"  adapter[0] lora_A shape = {tuple(sample.lora_A.shape)} (in, rank), "
          f"lora_B shape = {tuple(sample.lora_B.shape)} (rank, out); "
          f"in={sample.in_features}, out={sample.out_features}")
    print(f"  init |lora_A| mean = {sample.lora_A.detach().abs().mean().item():.4g}  "
          f"(std target {args.lora_init_std}),  |lora_B| sum = "
          f"{sample.lora_B.detach().abs().sum().item():.4g} (must be 0)")
    if not (sample.lora_A.requires_grad and sample.lora_B.requires_grad and not base_rg):
        raise RuntimeError("Adapter/base requires_grad wiring is wrong; halting.")
    if abs(sample.scaling - 1.0) > 1e-9:
        raise RuntimeError(f"Unexpected LoRA scaling {sample.scaling} (expected 1.0); halting.")
    init_A = [m.lora_A.detach().clone() for m in lora_mods]
    init_B = [m.lora_B.detach().clone() for m in lora_mods]

    # Data (same pipeline as compare).
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    train_ids, val_ids = load_text_blocks(tokenizer, args.seq_len, args.dataset)
    train_ids = train_ids.to(device)
    val_ids = val_ids.to(device)
    val_subset = val_ids[: args.batch_size * 20]   # small fixed val subset

    # ---- Check 2: loss at init. B=0 makes the adapter a no-op, so this is the
    #      BASE model's own val loss. Should be ~3-4 for pretrained Pythia-160m.
    #      If it's ~8.5 already, the bug is in eval/data, not in training. ----
    val0 = evaluate_diag(model, val_subset, args.batch_size, device)
    print("\n[check 2] Loss at init (step 0; zero-init LoRA = no-op = base model):")
    print(f"  step-0 val loss = {val0:.4f}")
    print(f"  expect ~3-4 for pretrained Pythia-160m on wikitext-2; "
          f"if ~8.5 the problem is eval/data, NOT training.")
    wandb_log(run, {"val_loss": val0, "lr": 0.0}, step=0)

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr)

    def lr_at(step):
        # Linear warmup over warmup_steps, then cosine decay from peak (args.lr)
        # down to min_lr_ratio*peak by max_steps. Explicit so the logged LR visibly
        # ramps then decays, instead of sitting flat (the over-shooting regime).
        peak = args.lr
        warm = args.warmup_steps
        floor = args.min_lr_ratio * peak
        if warm > 0 and step < warm:
            return peak * step / warm
        progress = (step - warm) / max(1, args.max_steps - warm)
        progress = min(1.0, max(0.0, progress))
        return floor + (peak - floor) * 0.5 * (1.0 + math.cos(math.pi * progress))

    # ---- Check 3: training trajectory ----
    LOG = 50
    CLIP = args.clip_norm  # grad-norm clip applied EVERY step on the trainable params
    rows = [{"step": 0, "train_loss": "", "val_loss": val0,
             "grad_norm_preclip": "", "grad_norm_postclip": "", "lr": lr_at(0)}]
    print(f"\n[check 3] Training trajectory (grad norms = max over the 50-step window; "
          f"clip={CLIP}, post-clip must stay <= {CLIP}):")
    hdr = f"{'step':>6} {'train_loss':>11} {'val_loss':>9} {'gn_pre':>10} {'gn_post':>9} {'lr':>10}"
    print(hdr)
    print("-" * len(hdr))
    print(f"{0:>6} {'':>11} {val0:>9.4f} {'':>10} {'':>9} {lr_at(0):>10.2e}")

    torch.manual_seed(0)
    rng = torch.Generator().manual_seed(0)
    model.train()
    n_blocks = train_ids.size(0)
    loss_win, gnpre_win, gnpost_win = [], [], []
    gn_global_max, gn_global_min = 0.0, float("inf")
    post_global_max = 0.0
    moved_reported = False
    step = 0
    while step < args.max_steps:
        perm = torch.randperm(n_blocks, generator=rng)
        for start in range(0, n_blocks - args.batch_size + 1, args.batch_size):
            if step >= args.max_steps:
                break
            step += 1
            cur_lr = lr_at(step)
            for g in optimizer.param_groups:
                g["lr"] = cur_lr

            batch = train_ids[perm[start:start + args.batch_size].to(device)]
            optimizer.zero_grad(set_to_none=True)
            with _amp_ctx(device):
                loss = model(input_ids=batch, labels=batch).loss
            loss.backward()
            # Clip EVERY step on the trainable params. clip_grad_norm_ returns the
            # PRE-clip total norm and rescales grads in place; we then re-measure
            # the POST-clip norm to confirm clipping actually bounds the update.
            gn_pre = float(torch.nn.utils.clip_grad_norm_(params, CLIP))
            gn_post = _grad_global_norm(params)
            optimizer.step()

            loss_win.append(float(loss))
            gnpre_win.append(gn_pre)
            gnpost_win.append(gn_post)
            gn_global_max = max(gn_global_max, gn_pre)
            gn_global_min = min(gn_global_min, gn_pre)
            post_global_max = max(post_global_max, gn_post)

            # Check 1 (cont.): did the LoRA weights actually move after 50 steps?
            # Note: with B=0 at init, dL/dA is 0 on step 1, so lora_A only starts
            # moving once B != 0 (step 2+). After 50 steps BOTH must be nonzero.
            if step == 50 and not moved_reported:
                moved_reported = True
                dA = _mean_abs_change([m.lora_A for m in lora_mods], init_A)
                dB = _mean_abs_change([m.lora_B for m in lora_mods], init_B)
                print(f"\n  [adapter movement @50 steps] mean|dlora_A|={dA:.3e}  "
                      f"mean|dlora_B|={dB:.3e}")
                if dA == 0.0 and dB == 0.0:
                    print("  !! adapter did NOT move -> not in the gradient path (WIRING BUG)")
                elif dA == 0.0:
                    print("  !! lora_A never moved after 50 steps -> suspicious (A should move once B!=0)")
                else:
                    print("  -> adapters are training.")
                print()

            if step % LOG == 0:
                vloss = evaluate_diag(model, val_subset, args.batch_size, device)
                tl = sum(loss_win) / len(loss_win)
                gnpre_max = max(gnpre_win)
                gnpost_max = max(gnpost_win)
                # DIVERGE is gated on val loss actually rising above the base, not
                # on raw pre-clip grad norm: large-but-clipped grads with stable val
                # loss are healthy, so the old gn>100 trigger was a false alarm.
                flag = ""
                if vloss > val0 + 0.1:
                    flag = "  <DIVERGE: val above init>"
                elif gnpre_max < 1e-6:
                    flag = "  <VANISH: pre-clip<1e-6>"
                if gnpost_max > CLIP + 1e-3:
                    flag += "  <CLIP NOT BOUNDING>"
                print(f"{step:>6} {tl:>11.4f} {vloss:>9.4f} {gnpre_max:>10.4f} "
                      f"{gnpost_max:>9.4f} {cur_lr:>10.2e}{flag}")
                rows.append({"step": step, "train_loss": tl, "val_loss": vloss,
                             "grad_norm_preclip": gnpre_max,
                             "grad_norm_postclip": gnpost_max, "lr": cur_lr})
                wandb_log(run, {"train_loss": tl, "val_loss": vloss,
                                "grad_norm_preclip": gnpre_max,
                                "grad_norm_postclip": gnpost_max, "lr": cur_lr}, step=step)
                loss_win, gnpre_win, gnpost_win = [], [], []

    with open("diagnose_curve.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["step", "train_loss", "val_loss",
                                          "grad_norm_preclip", "grad_norm_postclip", "lr"])
        w.writeheader()
        w.writerows(rows)
    print("\nSaved diagnose_curve.csv")

    # Final summary / warnings.
    print("\n[summary]")
    print(f"  step-0 val loss   : {val0:.4f}   final val loss: {rows[-1]['val_loss']:.4f}")
    print(f"  pre-clip gn range : [{gn_global_min:.4g}, {gn_global_max:.4g}] over all steps")
    print(f"  post-clip gn max  : {post_global_max:.4g}  (clip={CLIP})")
    if post_global_max > CLIP + 1e-3:
        print(f"  !! post-clip grad norm exceeded the clip threshold -> clipping NOT applied correctly.")
    else:
        print(f"  -> clipping is bounding every update at <= {CLIP}.")
    # Genuine divergence = val loss ended up ABOVE the base (not merely big grads,
    # which clipping already bounds). Threshold raised to 1000 and used only as a
    # secondary note alongside the val-based check.
    final_val = rows[-1]["val_loss"]
    drop = val0 - final_val
    print(f"  headroom (val drop): {val0:.4f} - {final_val:.4f} = {drop:+.4f}")
    if final_val < val0:
        print(f"  -> val loss descended below the step-0 base ({val0:.4f}); training is learning.")
    else:
        print(f"  !! val loss ended at/above the step-0 base ({val0:.4f}) -> DIVERGED / no learning.")
        if gn_global_max > 1000:
            print("     (pre-clip grad norm also exceeded 1000; lower --lr / --lora-init-std.)")

    if run is not None:
        run.summary.update({"val0": val0, "final_val": final_val, "headroom_drop": drop,
                            "preclip_gn_max": gn_global_max, "postclip_gn_max": post_global_max})
        run.finish()


# --------------------------------------------------------------------------- #
# Mode: verify (structural correctness of the LoRA forward/gradient path)
# --------------------------------------------------------------------------- #
def run_verify(args, device):
    """
    Structural checks for the LoRA wrapper -- NO sweep, no full training. Runs in
    fp32 (so the equivalence tolerance of 1e-4 is meaningful; bf16 alone is ~1e-2).
      check 1+2 : zero-init adapter must be a logit-exact no-op (all modules, then
                  each module in isolation) -> verifies the forward path.
      check 3   : overfit a single fixed batch -> verifies the gradient path.
      check 4   : matmul orientation / shapes of the update vs the base output.
    """
    model_name = resolve_model_name(args.model, args.deduped)
    print(f"VERIFY: {model_name} (rev={args.revision}) | device={device.type} | dtype=fp32")

    model = AutoModelForCausalLM.from_pretrained(model_name, revision=args.revision,
                                                 torch_dtype=torch.float32)
    model.to(device)
    layers = get_layers(model)
    n_layers = len(layers)
    verify_targets(layers, ALL_TARGETS)

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    train_ids, _ = load_text_blocks(tokenizer, args.seq_len, args.dataset)
    batch = train_ids[: args.batch_size].to(device)

    @torch.no_grad()
    def logits():
        model.eval()
        return model(input_ids=batch).logits.float()

    passed = {}

    # ---- Check 1 + 2: output-equivalence at init (zero-init B = no-op) ----
    L0 = logits()
    print("\n[check 1+2] Output-equivalence at init (zero-init B => adapter is a no-op).")
    print("  Wrapped logits must equal the original; tolerance max|diff| < 1e-4.")
    print(f"  {'wrapped modules':>18}  {'max|logit diff|':>16}  {'result':>7}")
    for label, subset in [("ALL four", ALL_TARGETS)] + [(t, [t]) for t in ALL_TARGETS]:
        slots = build_slots(subset, n_layers)
        orig = {(li, mod): resolve_in_layer(layers[li], mod) for (li, mod) in slots}
        for (li, mod) in slots:
            set_in_layer(layers[li], mod,
                         LoRALinear(orig[(li, mod)], 8, init_std=args.lora_init_std).to(device))
        diff = (logits() - L0).abs().max().item()
        for (li, mod) in slots:  # unwrap before the next subset
            set_in_layer(layers[li], mod, orig[(li, mod)])
        ok = diff < 1e-4
        passed[f"equiv[{label}]"] = ok
        print(f"  {label:>18}  {diff:>16.3e}  {'PASS' if ok else 'FAIL':>7}")

    # ---- Check 4: matmul orientation / shapes (no transpose error) ----
    print("\n[check 4] Wrapper orientation for nn.Linear (base = x @ W.T + b):")
    w = LoRALinear(resolve_in_layer(layers[0], "query_key_value"), 8, init_std=0.02).to(device)
    x = torch.randn(2, w.in_features, device=device)
    base_out = w.base(x)
    delta = w.scaling * ((x @ w.lora_A) @ w.lora_B)
    print(f"  in={w.in_features}, out={w.out_features}, scaling={w.scaling}, rank={w.rank}")
    print(f"  A{tuple(w.lora_A.shape)} (in,rank) @ then B{tuple(w.lora_B.shape)} (rank,out)")
    print(f"  base(x) shape {tuple(base_out.shape)} == delta shape {tuple(delta.shape)} : "
          f"{tuple(base_out.shape) == tuple(delta.shape)}")
    with torch.no_grad():            # with a NONZERO B the update must change the output
        w.lora_B.normal_(std=0.02)
    changed = not torch.allclose(w(x), base_out)
    shape_ok = tuple(w(x).shape) == tuple(base_out.shape)
    passed["orientation"] = (tuple(base_out.shape) == tuple(delta.shape)) and changed and shape_ok
    print(f"  nonzero-B output shape {tuple(w(x).shape)}, differs from base: {changed} -> "
          f"{'PASS' if passed['orientation'] else 'FAIL'}")

    # ---- Check 3: single-batch overfit (the gradient-path test) ----
    print(f"\n[check 3] Single-batch overfit (rank 8, query_key_value only, lr={args.lr}, "
          f"200 steps, NO clipping):")
    slots = build_slots(["query_key_value"], n_layers)
    orig = {(li, mod): resolve_in_layer(layers[li], mod) for (li, mod) in slots}
    for (li, mod) in slots:
        set_in_layer(layers[li], mod,
                     LoRALinear(orig[(li, mod)], 8, init_std=args.lora_init_std).to(device))
    for p in model.parameters():
        p.requires_grad_(False)
    lora_params = [p for m in model.modules() if isinstance(m, LoRALinear)
                   for p in (m.lora_A, m.lora_B)]
    for p in lora_params:
        p.requires_grad_(True)
    optimizer = torch.optim.AdamW(lora_params, lr=args.lr)

    model.train()
    print(f"  {'step':>5} {'train_loss':>11}")
    init_loss = final_loss = None
    for step in range(201):
        loss = model(input_ids=batch, labels=batch).loss
        if step % 10 == 0:
            print(f"  {step:>5} {loss.item():>11.4f}")
        if step == 0:
            init_loss = loss.item()
        final_loss = loss.item()
        if step == 200:
            break
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    # A correct gradient path can memorize one batch: expect a large, monotone drop.
    overfit_ok = final_loss < 0.5 * init_loss
    passed["overfit"] = overfit_ok
    print(f"  overfit: {init_loss:.4f} -> {final_loss:.4f} (drop {init_loss - final_loss:.4f})")
    print(f"  -> {'PASS: gradient path learns (LoRA CAN reduce loss)' if overfit_ok else 'FAIL: cannot overfit one batch -> gradient path broken'}")

    # ---- Verdict ----
    print("\n[verify summary]")
    for k, v in passed.items():
        print(f"  {'PASS' if v else 'FAIL':>4}  {k}")
    if all(passed.values()):
        print("\n  All structural checks PASS: the LoRA forward AND gradient paths are correct\n"
              "  (including the fused query_key_value). If full training still degrades the\n"
              "  model, the cause is optimization/task headroom, NOT a wiring bug.")
    else:
        print("\n  A structural check FAILED -> fix the wrapper before any further training.")


# --------------------------------------------------------------------------- #
# Mode: adaptation (what fine-tuning actually used, vs pretrained-spectral predictors)
# --------------------------------------------------------------------------- #
def _rankdata(a):
    """Average-tie ranks (1..n equivalent; ties get the mean rank). No scipy."""
    a = np.asarray(a, dtype=np.float64)
    n = len(a)
    order = np.argsort(a, kind="mergesort")
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and a[order[j + 1]] == a[order[i]]:
            j += 1
        avg = (i + j) / 2.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    return ranks


def _pearson(x, y):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    xm, ym = x - x.mean(), y - y.mean()
    denom = math.sqrt(float((xm ** 2).sum()) * float((ym ** 2).sum()))
    return float((xm * ym).sum() / denom) if denom > 0 else float("nan")


def _spearman(x, y):
    return _pearson(_rankdata(x), _rankdata(y))


def delta_spectrum_metrics(W):
    """Spectral measures of the learned update ΔW (rank <= adapt_rank). Returns
    the four 'empirical adaptation rank' measures plus the top singular value."""
    sv = torch.linalg.svdvals(W.detach().to(torch.float64).cpu())
    sv = torch.clamp(sv, min=0.0)
    smax = sv[0].item()
    fro_sq = float(torch.sum(sv ** 2).item())
    stable = fro_sq / (smax ** 2) if smax > 0 else 0.0
    if sv.sum() > 0:
        p = sv / sv.sum()
        p = p[p > 0]
        effective = math.exp(-(p * torch.log(p)).sum().item())
    else:
        effective = 0.0
    if fro_sq > 0:
        energy = torch.cumsum(sv ** 2, dim=0) / fro_sq
        energy_99 = int(torch.searchsorted(
            energy, torch.tensor(0.99, dtype=energy.dtype)).item()) + 1
    else:
        energy_99 = 0
    count_001 = int((sv / smax > 0.01).sum().item()) if smax > 0 else 0
    return {"delta_stable_rank": stable, "delta_effective_rank": effective,
            "delta_energy_rank_99": energy_99, "delta_count_above_0.01": count_001,
            "delta_top_singular": smax}


def run_adaptation(args, device):
    """
    Measure what fine-tuning *actually used* per layer (SVD of the learned LoRA
    update ΔW) and correlate it with each pretrained-weight spectral metric.

    One generous, uniform-rank training run (no allocation, so the per-layer
    adaptation rank is unbiased ground truth), then per layer:
      ΔW = scaling * (A @ B)  [our wrapper stores A:(in,rank), B:(rank,out); SVD is
      transpose-invariant, so this matches the standard (alpha/rank)·B@A spectrum].
    """
    model_name = resolve_model_name(args.model, args.deduped)
    targets = args.adapt_targets
    seed = args.adapt_seed
    print(f"ADAPTATION: {model_name} (rev={args.revision}) | dataset={args.dataset} | "
          f"targets={targets} | adapt_rank={args.adapt_rank} (uniform) | seed={seed} | "
          f"peak_lr={args.lr} | clip_norm={args.clip_norm} | warmup={args.warmup_steps} | "
          f"sched=warmup+cosine->{args.min_lr_ratio:.0%} | max_steps={args.max_steps} | "
          f"device={device.type}")

    run = init_wandb(args, "adaptation", {
        "model": model_name, "dataset": args.dataset, "targets": targets,
        "adapt_rank": args.adapt_rank, "seed": seed, "peak_lr": args.lr,
        "clip_norm": args.clip_norm, "warmup_steps": args.warmup_steps,
        "min_lr_ratio": args.min_lr_ratio, "max_steps": args.max_steps,
        "seq_len": args.seq_len, "batch_size": args.batch_size, "revision": args.revision})

    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(model_name, revision=args.revision,
                                                 torch_dtype=dtype)
    layers = get_layers(model)
    n_layers = len(layers)
    verify_targets(layers, targets)
    slots = build_slots(targets, n_layers)

    # ---- Predictors: pretrained-weight spectral metrics, BEFORE wrapping ----
    pretrained = {(li, mod): spectral_metrics_for_weight(resolve_in_layer(layers[li], mod).weight)
                  for (li, mod) in slots}

    # ---- Wrap with uniform adapt_rank LoRA, freeze base, enable adapters ----
    originals = {(li, mod): resolve_in_layer(layers[li], mod) for (li, mod) in slots}
    for (li, mod) in slots:
        set_in_layer(layers[li], mod,
                     LoRALinear(originals[(li, mod)], args.adapt_rank, init_std=args.lora_init_std))
    model.to(device)
    for p in model.parameters():
        p.requires_grad_(False)
    lora_by_slot = {}
    for (li, mod) in slots:
        m = resolve_in_layer(layers[li], mod)
        m.lora_A.requires_grad_(True)
        m.lora_B.requires_grad_(True)
        lora_by_slot[(li, mod)] = m
    params = [p for m in lora_by_slot.values() for p in (m.lora_A, m.lora_B)]
    print(f"  layers={n_layers}, adapted slots={len(slots)}, trainable={sum(p.numel() for p in params):,}")

    # ---- Data (same pipeline/config as the main experiment) ----
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    train_ids, val_ids = load_text_blocks(tokenizer, args.seq_len, args.dataset)
    train_ids, val_ids = train_ids.to(device), val_ids.to(device)
    val_subset = val_ids[: args.batch_size * 20]

    val0 = evaluate_diag(model, val_subset, args.batch_size, device)
    print(f"  step-0 val loss (base) = {val0:.4f}")
    wandb_log(run, {"val_loss": val0, "lr": 0.0}, step=0)

    # ---- Train one converged run (warmup + cosine, clip every step) ----
    optimizer = torch.optim.AdamW(params, lr=args.lr)

    def lr_at(step):
        peak, warm, floor = args.lr, args.warmup_steps, args.min_lr_ratio * args.lr
        if warm > 0 and step < warm:
            return peak * step / warm
        prog = min(1.0, max(0.0, (step - warm) / max(1, args.max_steps - warm)))
        return floor + (peak - floor) * 0.5 * (1.0 + math.cos(math.pi * prog))

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    rng = torch.Generator().manual_seed(seed)
    model.train()
    n_blocks = train_ids.size(0)
    step = 0
    final_val = val0
    while step < args.max_steps:
        perm = torch.randperm(n_blocks, generator=rng)
        for start in range(0, n_blocks - args.batch_size + 1, args.batch_size):
            if step >= args.max_steps:
                break
            step += 1
            cur_lr = lr_at(step)
            for g in optimizer.param_groups:
                g["lr"] = cur_lr
            batch = train_ids[perm[start:start + args.batch_size].to(device)]
            optimizer.zero_grad(set_to_none=True)
            with _amp_ctx(device):
                loss = model(input_ids=batch, labels=batch).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, args.clip_norm)
            optimizer.step()
            if step % args.eval_every == 0 or step == args.max_steps:
                torch.cuda.synchronize() if device.type == "cuda" else None
                final_val = evaluate_diag(model, val_subset, args.batch_size, device)
                print(f"  step {step:>5}: train_loss={float(loss):.4f}  val_loss={final_val:.4f}  lr={cur_lr:.2e}")
                wandb_log(run, {"train_loss": float(loss), "val_loss": final_val, "lr": cur_lr}, step=step)

    print(f"  converged val loss = {final_val:.4f}  (drop {val0 - final_val:+.4f})")
    if final_val >= val0:
        print("  !! WARNING: training did not reduce val loss -> the learned ΔW is NOT a valid\n"
              "     'what fine-tuning wanted' ground truth. Fix the run before trusting correlations.")

    # ---- Per-layer learned update ΔW = scaling * (A @ B); SVD spectrum ----
    PRE_KEYS = ["stable_rank", "effective_rank", "soft_rank_0.01", "energy_rank_99"]
    rows = []
    for (li, mod) in slots:
        m = lora_by_slot[(li, mod)]
        dW = (m.scaling * (m.lora_A.detach() @ m.lora_B.detach())).float()  # (in, out)
        dm = delta_spectrum_metrics(dW)
        p = pretrained[(li, mod)]
        rows.append({
            "layer": li, "module": mod,
            "pretrained_stable_rank": p["stable_rank"],
            "pretrained_effective_rank": p["effective_rank"],
            "pretrained_soft_rank_0.01": p["soft_rank_0.01"],
            "pretrained_energy_rank_99": p["energy_rank_99"],
            **dm,
        })

    fields = ["layer", "module",
              "pretrained_stable_rank", "pretrained_effective_rank",
              "pretrained_soft_rank_0.01", "pretrained_energy_rank_99",
              "delta_stable_rank", "delta_effective_rank", "delta_energy_rank_99",
              "delta_count_above_0.01", "delta_top_singular"]
    with open("adaptation_spectrum.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print("\nSaved adaptation_spectrum.csv")
    wandb_log_table(run, "adaptation_spectrum", rows, fields)

    # ---- Correlation tables (Spearman primary, Pearson for completeness) ----
    pre_cols = ["pretrained_stable_rank", "pretrained_effective_rank",
                "pretrained_soft_rank_0.01", "pretrained_energy_rank_99"]
    delta_cols = ["delta_stable_rank", "delta_effective_rank",
                  "delta_energy_rank_99", "delta_count_above_0.01"]
    pre_vals = {c: [r[c] for r in rows] for c in pre_cols}
    delta_vals = {c: [r[c] for r in rows] for c in delta_cols}

    def _corr_table(title, fn):
        print(f"\n{title}  (rows = pretrained predictor, cols = empirical ΔW measure, n={len(rows)} layers)")
        corner = "pretrained \\ delta"
        head = f"  {corner:>26}" + "".join(f"{c.replace('delta_', ''):>16}" for c in delta_cols)
        print(head)
        print("  " + "-" * (len(head) - 2))
        for pc in pre_cols:
            cells = "".join(f"{fn(pre_vals[pc], delta_vals[dc]):>16.3f}" for dc in delta_cols)
            print(f"  {pc.replace('pretrained_',''):>26}{cells}")

    _corr_table("SPEARMAN rank correlation", _spearman)
    _corr_table("PEARSON correlation", _pearson)

    if run is not None:
        for pc in pre_cols:
            for dc in delta_cols:
                run.summary[f"spearman/{pc}__{dc}"] = _spearman(pre_vals[pc], delta_vals[dc])

    # ---- Sanity: per-layer table sorted by layer index ----
    print("\nPer-layer (sorted by layer index) -- eyeball late-layer collapse vs adaptation:")
    hdr = f"  {'layer':>5} {'module':>16} {'pre_stable':>11} {'delta_stable':>13} {'delta_effective':>16}"
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))
    for r in sorted(rows, key=lambda r: (r["layer"], r["module"])):
        print(f"  {r['layer']:>5} {r['module']:>16} {r['pretrained_stable_rank']:>11.3f} "
              f"{r['delta_stable_rank']:>13.3f} {r['delta_effective_rank']:>16.3f}")
    print("\n  If a low pretrained-stable-rank layer ALSO has low delta rank, spectral")
    print("  allocation would correctly de-prioritize it. If its delta rank is HIGH, the")
    print("  pretrained metric would have starved a layer that wanted capacity.")

    if run is not None:
        run.summary.update({"val0": val0, "final_val": final_val, "headroom_drop": val0 - final_val})
        run.finish()


# --------------------------------------------------------------------------- #
# Mode: adaptation_qkv_split (same training as adaptation, ΔW sliced per Q/K/V)
# --------------------------------------------------------------------------- #
def run_adaptation_qkv_split(args, device):
    """
    Train the same uniform-rank LoRA as `adaptation` (QKV-only, rank `adapt_rank`,
    same schedule), then slice the learned ΔW per layer into Q/K/V using GPT-NeoX's
    per-head interleaved layout, compute the four delta metrics on each slab,
    and correlate them with the PER-PROJECTION pretrained stable_rank predictor.

    Weight orientation: nn.Linear stores W as (out=3*hidden, in). Our LoRA wrapper
    holds A:(in, rank), B:(rank, out), so the W-form update is (A@B).T = (out, in).
    The qkv split slices the output-row axis (carrying the head/QKV structure).
    SVD is transpose-invariant, so delta metrics on the (hidden, in) slabs are
    well-defined regardless of which axis we end up on after the split.
    """
    model_name = resolve_model_name(args.model, args.deduped)
    # This analysis is only meaningful for query_key_value layers.
    if "query_key_value" not in args.adapt_targets:
        raise RuntimeError("adaptation_qkv_split requires query_key_value in --adapt-targets.")
    if args.adapt_targets != ["query_key_value"]:
        print(f"  note: --adapt-targets={args.adapt_targets}; the QKV split analysis "
              f"only applies to query_key_value layers (others are still trained but "
              f"ignored in the per-projection report).")
    targets = ["query_key_value"]
    seed = args.adapt_seed
    print(f"ADAPTATION-QKV-SPLIT: {model_name} (rev={args.revision}) | dataset={args.dataset} | "
          f"targets={targets} | adapt_rank={args.adapt_rank} (uniform) | seed={seed} | "
          f"peak_lr={args.lr} | clip_norm={args.clip_norm} | warmup={args.warmup_steps} | "
          f"sched=warmup+cosine->{args.min_lr_ratio:.0%} | max_steps={args.max_steps} | "
          f"device={device.type}")

    run = init_wandb(args, "adaptation_qkv_split", {
        "model": model_name, "dataset": args.dataset, "targets": targets,
        "adapt_rank": args.adapt_rank, "seed": seed, "peak_lr": args.lr,
        "clip_norm": args.clip_norm, "warmup_steps": args.warmup_steps,
        "min_lr_ratio": args.min_lr_ratio, "max_steps": args.max_steps,
        "seq_len": args.seq_len, "batch_size": args.batch_size, "revision": args.revision})

    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(model_name, revision=args.revision,
                                                 torch_dtype=dtype)
    cfg = model.config
    n_heads = cfg.num_attention_heads
    hidden = cfg.hidden_size
    head_size = hidden // n_heads
    assert head_size * n_heads == hidden, f"hidden {hidden} not divisible by n_heads {n_heads}"
    layers = get_layers(model)
    n_layers = len(layers)
    verify_targets(layers, targets)
    slots = build_slots(targets, n_layers)
    print(f"  config: n_layers={n_layers}, hidden={hidden}, n_heads={n_heads}, head_size={head_size}")

    # ---- Pretrained per-projection metrics (predictor for the correlation table) ----
    PROJ = ("Q", "K", "V")
    pre_qkv = {}     # (li, P) -> spectral metrics dict
    pre_fused = {}   # li -> fused spectral metrics dict
    for li in range(n_layers):
        W = resolve_in_layer(layers[li], "query_key_value").weight.detach()
        Q, K, V = qkv_split_weights(W, n_heads, head_size)
        pre_qkv[(li, "Q")] = spectral_metrics_for_weight(Q)
        pre_qkv[(li, "K")] = spectral_metrics_for_weight(K)
        pre_qkv[(li, "V")] = spectral_metrics_for_weight(V)
        pre_fused[li] = spectral_metrics_for_weight(W)

    # ---- Wrap with uniform adapt_rank LoRA on QKV, freeze base ----
    originals = {(li, mod): resolve_in_layer(layers[li], mod) for (li, mod) in slots}
    for (li, mod) in slots:
        set_in_layer(layers[li], mod,
                     LoRALinear(originals[(li, mod)], args.adapt_rank, init_std=args.lora_init_std))
    model.to(device)
    for p in model.parameters():
        p.requires_grad_(False)
    lora_by_slot = {}
    for (li, mod) in slots:
        m = resolve_in_layer(layers[li], mod)
        m.lora_A.requires_grad_(True)
        m.lora_B.requires_grad_(True)
        lora_by_slot[(li, mod)] = m
    params = [p for m in lora_by_slot.values() for p in (m.lora_A, m.lora_B)]
    print(f"  layers={n_layers}, adapted slots={len(slots)}, trainable={sum(p.numel() for p in params):,}")

    # ---- Data ----
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    train_ids, val_ids = load_text_blocks(tokenizer, args.seq_len, args.dataset)
    train_ids, val_ids = train_ids.to(device), val_ids.to(device)
    val_subset = val_ids[: args.batch_size * 20]
    val0 = evaluate_diag(model, val_subset, args.batch_size, device)
    print(f"  step-0 val loss (base) = {val0:.4f}")
    wandb_log(run, {"val_loss": val0, "lr": 0.0}, step=0)

    # ---- Train (same warmup+cosine schedule and clipping as run_adaptation) ----
    optimizer = torch.optim.AdamW(params, lr=args.lr)

    def lr_at(step):
        peak, warm, floor = args.lr, args.warmup_steps, args.min_lr_ratio * args.lr
        if warm > 0 and step < warm:
            return peak * step / warm
        prog = min(1.0, max(0.0, (step - warm) / max(1, args.max_steps - warm)))
        return floor + (peak - floor) * 0.5 * (1.0 + math.cos(math.pi * prog))

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    rng = torch.Generator().manual_seed(seed)
    model.train()
    n_blocks = train_ids.size(0)
    step = 0
    final_val = val0
    while step < args.max_steps:
        perm = torch.randperm(n_blocks, generator=rng)
        for start in range(0, n_blocks - args.batch_size + 1, args.batch_size):
            if step >= args.max_steps:
                break
            step += 1
            cur_lr = lr_at(step)
            for g in optimizer.param_groups:
                g["lr"] = cur_lr
            batch = train_ids[perm[start:start + args.batch_size].to(device)]
            optimizer.zero_grad(set_to_none=True)
            with _amp_ctx(device):
                loss = model(input_ids=batch, labels=batch).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, args.clip_norm)
            optimizer.step()
            if step % args.eval_every == 0 or step == args.max_steps:
                if device.type == "cuda":
                    torch.cuda.synchronize()
                final_val = evaluate_diag(model, val_subset, args.batch_size, device)
                print(f"  step {step:>5}: train_loss={float(loss):.4f}  val_loss={final_val:.4f}  lr={cur_lr:.2e}")
                wandb_log(run, {"train_loss": float(loss), "val_loss": final_val, "lr": cur_lr}, step=step)

    print(f"  converged val loss = {final_val:.4f}  (drop {val0 - final_val:+.4f})")
    if final_val >= val0:
        print("  !! WARNING: training did not reduce val loss -> the learned ΔW is NOT a\n"
              "     valid 'what fine-tuning wanted' ground truth.")

    # ---- Slice learned ΔW per layer into Q/K/V; compute delta metrics ----
    delta_qkv = {}    # (li, P) -> delta metrics dict
    delta_fused = {}  # li -> delta metrics on fused ΔW
    rows = []
    for li in range(n_layers):
        m = lora_by_slot[(li, "query_key_value")]
        # ΔW in (in, out) form, then transpose to (out=3h, in) so qkv_split_weights
        # can slice the output-row axis (which carries the head/QKV structure).
        dW_io = (m.scaling * (m.lora_A.detach() @ m.lora_B.detach())).float()  # (in, 3h)
        dW_oi = dW_io.T.contiguous()                                            # (3h, in)
        Q, K, V = qkv_split_weights(dW_oi, n_heads, head_size)
        delta_qkv[(li, "Q")] = delta_spectrum_metrics(Q)
        delta_qkv[(li, "K")] = delta_spectrum_metrics(K)
        delta_qkv[(li, "V")] = delta_spectrum_metrics(V)
        delta_fused[li] = delta_spectrum_metrics(dW_oi)
        for proj in PROJ:
            d = delta_qkv[(li, proj)]
            rows.append({"layer": li, "projection": proj,
                         "delta_stable_rank": d["delta_stable_rank"],
                         "delta_effective_rank": d["delta_effective_rank"],
                         "delta_energy_rank_99": d["delta_energy_rank_99"],
                         "delta_count_above_0.01": d["delta_count_above_0.01"]})

    DELTA_METRICS = ["delta_stable_rank", "delta_effective_rank",
                     "delta_energy_rank_99", "delta_count_above_0.01"]
    fields = ["layer", "projection"] + DELTA_METRICS
    # Also save per-layer FUSED metrics (rows with projection="fused"). compare_tasks
    # uses these for the per-layer task-vs-task profile correlation; rows are also
    # convenient for any "fused" downstream analysis.
    for li in range(n_layers):
        d = delta_fused[li]
        rows.append({"layer": li, "projection": "fused",
                     "delta_stable_rank": d["delta_stable_rank"],
                     "delta_effective_rank": d["delta_effective_rank"],
                     "delta_energy_rank_99": d["delta_energy_rank_99"],
                     "delta_count_above_0.01": d["delta_count_above_0.01"]})
    csv_path = f"adaptation_spectrum_qkv_split_{_task_label(args.dataset)}.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(f"\nSaved {csv_path}")
    wandb_log_table(run, f"adaptation_spectrum_qkv_split_{_task_label(args.dataset)}", rows, fields)

    # ---- Per-projection tables (same column layout as run_adaptation) ----
    for proj in PROJ:
        print(f"\n=== projection: {proj} ===")
        hdr = f"{'layer':>5} " + " ".join(f"{m:>22}" for m in DELTA_METRICS)
        print(hdr)
        print("-" * len(hdr))
        for li in range(n_layers):
            r = delta_qkv[(li, proj)]
            print(f"{li:>5} " + " ".join(f"{r[m]:>22.4f}" for m in DELTA_METRICS))

    # ---- CV comparison: per-projection vs fused ΔW ----
    print("\nCoefficient of variation across layers (std/mean), delta metrics:")
    cols = ("Q", "K", "V", "pooled", "fused")
    head = f"  {'metric':>22}  " + "  ".join(f"{c:>10}" for c in cols)
    print(head)
    print("  " + "-" * (len(head) - 2))
    for metric in DELTA_METRICS:
        qv = [delta_qkv[(li, "Q")][metric] for li in range(n_layers)]
        kv = [delta_qkv[(li, "K")][metric] for li in range(n_layers)]
        vv = [delta_qkv[(li, "V")][metric] for li in range(n_layers)]
        pooled = qv + kv + vv
        fv = [delta_fused[li][metric] for li in range(n_layers)]
        cvs = [coeff_var(x) for x in (qv, kv, vv, pooled, fv)]
        print(f"  {metric:>22}  " + "  ".join(f"{cv:>10.4f}" for cv in cvs))
    print("\n  Higher per-projection CV than fused CV => splitting reveals heterogeneity")
    print("  the fused delta was averaging out (e.g. V drifts more than Q/K).")

    # ---- Per-layer K/Q and V/Q effective-rank ratios ----
    print("\nPer-layer effective-rank ratios (does FT update Q/K/V at meaningfully\n"
          "different ranks? a ratio !~ 1 means yes):")
    hdr = f"  {'layer':>5} {'eff(Q)':>10} {'eff(K)':>10} {'eff(V)':>10} {'K/Q':>8} {'V/Q':>8}"
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))
    for li in range(n_layers):
        eq = delta_qkv[(li, "Q")]["delta_effective_rank"]
        ek = delta_qkv[(li, "K")]["delta_effective_rank"]
        ev = delta_qkv[(li, "V")]["delta_effective_rank"]
        kq = ek / eq if eq > 0 else float("nan")
        vq = ev / eq if eq > 0 else float("nan")
        print(f"  {li:>5} {eq:>10.3f} {ek:>10.3f} {ev:>10.3f} {kq:>8.3f} {vq:>8.3f}")

    # ---- Per-projection correlations: pretrained stable_rank vs each delta metric ----
    print(f"\nPer-projection correlations across layers (n={n_layers}):")
    print("  Does pretrained stable_rank for projection P predict the delta metric for")
    print("  projection P? Each cell shows  Spearman / Pearson  -- Spearman is primary.")
    head = f"  {'projection':>10}  " + "  ".join(f"{m.replace('delta_', ''):>20}" for m in DELTA_METRICS)
    print(head)
    print("  " + "-" * (len(head) - 2))
    for proj in PROJ:
        pre_stable = [pre_qkv[(li, proj)]["stable_rank"] for li in range(n_layers)]
        cells = []
        for metric in DELTA_METRICS:
            dv = [delta_qkv[(li, proj)][metric] for li in range(n_layers)]
            cells.append(f"{_spearman(pre_stable, dv):+.3f} / {_pearson(pre_stable, dv):+.3f}")
        print(f"  {proj:>10}  " + "  ".join(f"{c:>20}" for c in cells))
    print("\n  If V's correlation is meaningfully stronger than Q/K's, the pretrained")
    print("  spectral signal lives mainly in V -- which would mean the failed fused")
    print("  spectral allocator was diluting a real V-localized signal with Q/K noise.")

    if run is not None:
        for proj in PROJ:
            for metric in DELTA_METRICS:
                pre_stable = [pre_qkv[(li, proj)]["stable_rank"] for li in range(n_layers)]
                dv = [delta_qkv[(li, proj)][metric] for li in range(n_layers)]
                run.summary[f"spearman/{proj}/pretrained_stable__{metric}"] = _spearman(pre_stable, dv)
        run.summary.update({"val0": val0, "final_val": final_val, "headroom_drop": val0 - final_val})
        run.finish()


# --------------------------------------------------------------------------- #
# Mode: headroom_check (mandatory gate before any task-pair adaptation diagnostic)
# --------------------------------------------------------------------------- #
def _logic_eval_accuracy(model, tokenizer, n_hops, n_eval, device, eval_batch=16):
    """
    Exact-match accuracy on the answer token for the synthetic `logic` dataset.

    Regenerates n_eval val examples with the SAME seed load_raw_texts uses for
    the logic val split (20240101), splits each into prompt + answer, batches the
    prompts through the model with right-padding, takes argmax at the prompt's
    last real position, and compares to the gold answer's FIRST token id.

    Returns a dict with accuracy + Yes/No label counts + majority baseline.
    Multi-token answers (rare for ' Yes'/' No' under GPT-NeoX BPE) collapse to
    first-token comparison; the dict flags this.
    """
    examples = _generate_logic_examples(n_eval, n_hops, seed=20240101)

    yes_ids = tokenizer(" Yes", add_special_tokens=False).input_ids
    no_ids = tokenizer(" No", add_special_tokens=False).input_ids
    yes_first, no_first = yes_ids[0], no_ids[0]

    prompt_id_lists, gold_ids, labels = [], [], []
    for ex in examples:
        label = ex.rsplit("Answer: ", 1)[-1].strip()
        prompt = ex.rsplit("Answer:", 1)[0] + "Answer:"
        prompt_id_lists.append(tokenizer(prompt, add_special_tokens=False).input_ids)
        gold_ids.append(yes_first if label == "Yes" else no_first)
        labels.append(label)

    pad_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0

    was_training = model.training
    model.eval()
    correct = 0
    with torch.no_grad():
        for start in range(0, len(prompt_id_lists), eval_batch):
            batch = prompt_id_lists[start:start + eval_batch]
            blens = [len(p) for p in batch]
            bmax = max(blens)
            ids = torch.full((len(batch), bmax), pad_id, dtype=torch.long, device=device)
            mask = torch.zeros((len(batch), bmax), dtype=torch.long, device=device)
            for i, p in enumerate(batch):
                t = torch.tensor(p, dtype=torch.long)
                ids[i, :t.numel()] = t
                mask[i, :t.numel()] = 1
            with _amp_ctx(device):
                logits = model(input_ids=ids, attention_mask=mask).logits
            for i, alen in enumerate(blens):
                pred = int(logits[i, alen - 1, :].argmax().item())
                if pred == gold_ids[start + i]:
                    correct += 1
    if was_training:
        model.train()

    yes_n = sum(1 for L in labels if L == "Yes")
    no_n = sum(1 for L in labels if L == "No")
    return {
        "n": n_eval, "correct": correct, "accuracy": correct / n_eval,
        "yes_n": yes_n, "no_n": no_n,
        "majority_baseline": max(yes_n, no_n) / n_eval,
        "yes_first": yes_first, "no_first": no_first,
        "yes_multi": len(yes_ids) > 1, "no_multi": len(no_ids) > 1,
    }


def run_headroom_check(args, device):
    """
    Train ONE small LoRA (uniform rank 8 on QKV, seed 0) with the validated
    config and report step-0 vs final val loss. If headroom is too small the
    profile would be noise; if too large the profile reflects difficulty rather
    than task nature. Print a clear assessment and STOP. The caller decides.
    """
    model_name = resolve_model_name(args.model, args.deduped)
    HEADROOM_LOW, HEADROOM_HIGH = 0.3, 3.0
    REF_NATS = 1.06  # GSM8K reference on Pythia-410m, from the prior diagnostic
    RANK = 8
    targets = ["query_key_value"]
    seed = 0
    print(f"HEADROOM-CHECK: {model_name} (rev={args.revision}) | dataset={args.dataset} | "
          f"rank={RANK} | seed={seed} | peak_lr={args.lr} | clip_norm={args.clip_norm} | "
          f"warmup={args.warmup_steps} | sched=warmup+cosine->{args.min_lr_ratio:.0%} | "
          f"max_steps={args.max_steps} | device={device.type}")

    run = init_wandb(args, "headroom_check", {
        "model": model_name, "dataset": args.dataset, "rank": RANK, "seed": seed,
        "peak_lr": args.lr, "clip_norm": args.clip_norm,
        "warmup_steps": args.warmup_steps, "min_lr_ratio": args.min_lr_ratio,
        "max_steps": args.max_steps, "seq_len": args.seq_len,
        "batch_size": args.batch_size, "revision": args.revision})

    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(model_name, revision=args.revision,
                                                 torch_dtype=dtype)
    layers = get_layers(model)
    n_layers = len(layers)
    verify_targets(layers, targets)
    slots = build_slots(targets, n_layers)

    originals = {(li, mod): resolve_in_layer(layers[li], mod) for (li, mod) in slots}
    for (li, mod) in slots:
        set_in_layer(layers[li], mod,
                     LoRALinear(originals[(li, mod)], RANK, init_std=args.lora_init_std))
    model.to(device)
    for p in model.parameters():
        p.requires_grad_(False)
    lora_mods = [m for m in model.modules() if isinstance(m, LoRALinear)]
    for m in lora_mods:
        m.lora_A.requires_grad_(True)
        m.lora_B.requires_grad_(True)
    params = [p for m in lora_mods for p in (m.lora_A, m.lora_B)]
    print(f"  layers={n_layers}, trainable={sum(p.numel() for p in params):,}")

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    train_ids, val_ids = load_text_blocks(tokenizer, args.seq_len, args.dataset)
    train_ids, val_ids = train_ids.to(device), val_ids.to(device)
    val_subset = val_ids[: args.batch_size * 20]

    val0 = evaluate_diag(model, val_subset, args.batch_size, device)
    # Periodic logic-accuracy eval uses 200 examples for speed; the final summary
    # at the end uses 1000 for a tighter accuracy estimate.
    LOGIC_PERIODIC_N = 200
    LOGIC_FINAL_N = 1000
    init_acc = None
    if args.dataset == "logic":
        init_acc = _logic_eval_accuracy(model, tokenizer, args.logic_hops,
                                        LOGIC_PERIODIC_N, device)
    print(f"  step-0 val loss = {val0:.4f}"
          + (f"  val_acc={init_acc['accuracy']:.3f}" if init_acc else ""))
    wandb_log(run, {"val_loss": val0, "lr": 0.0,
                    **({"val_acc": init_acc["accuracy"]} if init_acc else {})}, step=0)

    optimizer = torch.optim.AdamW(params, lr=args.lr)

    def lr_at(step):
        peak, warm, floor = args.lr, args.warmup_steps, args.min_lr_ratio * args.lr
        if warm > 0 and step < warm:
            return peak * step / warm
        prog = min(1.0, max(0.0, (step - warm) / max(1, args.max_steps - warm)))
        return floor + (peak - floor) * 0.5 * (1.0 + math.cos(math.pi * prog))

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    rng = torch.Generator().manual_seed(seed)
    model.train()
    n_blocks = train_ids.size(0)
    step = 0
    final_val = val0
    last_acc = init_acc
    while step < args.max_steps:
        perm = torch.randperm(n_blocks, generator=rng)
        for start in range(0, n_blocks - args.batch_size + 1, args.batch_size):
            if step >= args.max_steps:
                break
            step += 1
            cur_lr = lr_at(step)
            for g in optimizer.param_groups:
                g["lr"] = cur_lr
            batch = train_ids[perm[start:start + args.batch_size].to(device)]
            optimizer.zero_grad(set_to_none=True)
            with _amp_ctx(device):
                loss = model(input_ids=batch, labels=batch).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, args.clip_norm)
            optimizer.step()
            if step % args.eval_every == 0 or step == args.max_steps:
                if device.type == "cuda":
                    torch.cuda.synchronize()
                final_val = evaluate_diag(model, val_subset, args.batch_size, device)
                acc_msg = ""
                acc_log = {}
                if args.dataset == "logic":
                    last_acc = _logic_eval_accuracy(model, tokenizer, args.logic_hops,
                                                    LOGIC_PERIODIC_N, device)
                    acc_msg = f"  val_acc={last_acc['accuracy']:.3f}"
                    acc_log = {"val_acc": last_acc["accuracy"]}
                print(f"  step {step:>5}: train_loss={float(loss):.4f}  "
                      f"val_loss={final_val:.4f}{acc_msg}  lr={cur_lr:.2e}")
                wandb_log(run, {"train_loss": float(loss), "val_loss": final_val,
                                "lr": cur_lr, **acc_log}, step=step)

    headroom = val0 - final_val
    print("\n[headroom result]")
    print(f"  base (step 0) val loss : {val0:.4f}")
    print(f"  final val loss          : {final_val:.4f}")
    print(f"  headroom (val drop)     : {headroom:+.4f} nats")
    print(f"  reference (GSM8K on Pythia-410m, prior run): {REF_NATS:.2f} nats")

    print("\n[assessment]")
    if headroom <= 0:
        print(f"  !! WARNING: training did NOT reduce val loss (headroom <= 0).")
        print(f"     The adaptation profile would not reflect task adaptation at all.")
        print(f"     Reconsider the dataset or training config before proceeding.")
        verdict = "FAIL"
    elif headroom < HEADROOM_LOW:
        print(f"  !! WARNING: headroom {headroom:.3f} < {HEADROOM_LOW} nats (too little).")
        print(f"     The adaptation profile would be dominated by noise.")
        print(f"     Pick a task with more adaptation headroom (e.g. larger domain shift).")
        verdict = "WARN_LOW"
    elif headroom > HEADROOM_HIGH:
        print(f"  !! WARNING: headroom {headroom:.3f} > {HEADROOM_HIGH} nats (too much).")
        print(f"     The model is so bad at this task that the ΔW would reflect difficulty,")
        print(f"     not task nature; training may also be unstable. Pick a less out-of-")
        print(f"     distribution task before proceeding.")
        verdict = "WARN_HIGH"
    else:
        ratio = headroom / REF_NATS
        print(f"  -> headroom {headroom:.3f} nats is in the workable range "
              f"[{HEADROOM_LOW}, {HEADROOM_HIGH}].")
        print(f"     Ratio to GSM8K reference: {ratio:.2f}x  (~1x means tasks are comparable).")
        print(f"     Safe to proceed to the adaptation_qkv_split diagnostic on this dataset.")
        verdict = "OK"
    print(f"\n  verdict: {verdict}")

    # Logic-specific: full-val accuracy summary + majority baseline + label balance.
    final_acc = None
    if args.dataset == "logic":
        print("\n[logic accuracy on val]")
        final_acc = _logic_eval_accuracy(model, tokenizer, args.logic_hops,
                                         LOGIC_FINAL_N, device)
        print(f"  N evaluated         : {final_acc['n']}")
        print(f"  Yes / No labels     : {final_acc['yes_n']} / {final_acc['no_n']}")
        print(f"  majority baseline   : {final_acc['majority_baseline']:.3f}  "
              f"(always-{'Yes' if final_acc['yes_n'] >= final_acc['no_n'] else 'No'})")
        print(f"  step-0 val accuracy : "
              f"{init_acc['accuracy']:.3f}" if init_acc else "  step-0 val accuracy : n/a")
        print(f"  final val accuracy  : {final_acc['accuracy']:.3f}  "
              f"(correct: {final_acc['correct']}/{final_acc['n']})")
        gain = final_acc['accuracy'] - final_acc['majority_baseline']
        print(f"  accuracy above majority baseline: {gain:+.3f}")
        if final_acc['yes_multi'] or final_acc['no_multi']:
            print(f"  note: ' Yes' or ' No' tokenizes to multiple tokens under this "
                  f"tokenizer; comparison is on the FIRST answer token only.")

    # Logic-specific tuning hint: --logic-hops is the difficulty knob, and the
    # workable headroom band for this synthetic task is tighter (0.3 - 2.5 nats).
    if args.dataset == "logic":
        LOGIC_LOW, LOGIC_HIGH = 0.3, 2.5
        print(f"\n  [logic] --logic-hops = {_LOGIC_CONFIG['hops']}; "
              f"target headroom band [{LOGIC_LOW}, {LOGIC_HIGH}] nats.")
        if headroom < LOGIC_LOW:
            print(f"  [logic] too easy ({headroom:.3f} < {LOGIC_LOW}). "
                  f"INCREASE --logic-hops and re-run the headroom check.")
        elif headroom > LOGIC_HIGH:
            print(f"  [logic] too hard ({headroom:.3f} > {LOGIC_HIGH}). "
                  f"DECREASE --logic-hops and re-run the headroom check.")
        else:
            print(f"  [logic] headroom {headroom:.3f} is in the workable band. "
                  f"Confirm with me before running the diagnostic.")

    if run is not None:
        summary = {"val0": val0, "final_val": final_val, "headroom": headroom,
                   "verdict": verdict,
                   "logic_hops": _LOGIC_CONFIG["hops"] if args.dataset == "logic" else None}
        if final_acc is not None:
            summary.update({
                "final_val_accuracy": final_acc["accuracy"],
                "step0_val_accuracy": init_acc["accuracy"] if init_acc else None,
                "majority_baseline_accuracy": final_acc["majority_baseline"],
                "yes_n_val": final_acc["yes_n"], "no_n_val": final_acc["no_n"],
            })
        run.summary.update(summary)
        run.finish()


# --------------------------------------------------------------------------- #
# Mode: compare_tasks (cross-task profile comparison from two saved spectrum CSVs)
# --------------------------------------------------------------------------- #
def _read_spectrum_csv(path):
    with open(path) as f:
        reader = csv.DictReader(f)
        d = {}
        for r in reader:
            li = int(r["layer"])
            proj = r["projection"]
            d[(li, proj)] = {
                "delta_stable_rank": float(r["delta_stable_rank"]),
                "delta_effective_rank": float(r["delta_effective_rank"]),
                "delta_energy_rank_99": float(r["delta_energy_rank_99"]),
                "delta_count_above_0.01": float(r["delta_count_above_0.01"]),
            }
    return d


def run_compare_tasks(args):
    """Cross-task comparison: load two adaptation_spectrum_qkv_split_<task>.csv
    files and compute per-layer / per-projection profile correlations, projection
    ordering, and top-quartile layer overlap. CPU only."""
    task_a, task_b = "gsm8k", "german"
    csv_a = f"adaptation_spectrum_qkv_split_{task_a}.csv"
    csv_b = f"adaptation_spectrum_qkv_split_{task_b}.csv"
    for path in (csv_a, csv_b):
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"missing {path}. Run `--mode adaptation_qkv_split --dataset math` "
                f"and `--dataset german` first so both CSVs are present.")
    print(f"COMPARE-TASKS: {csv_a}  vs  {csv_b}")
    A = _read_spectrum_csv(csv_a)
    B = _read_spectrum_csv(csv_b)
    n_layers = max(li for (li, _) in A) + 1
    PROJ = ("Q", "K", "V")
    METRICS = ("delta_effective_rank", "delta_stable_rank",
               "delta_energy_rank_99", "delta_count_above_0.01")
    has_fused = (all((li, "fused") in A for li in range(n_layers))
                 and all((li, "fused") in B for li in range(n_layers)))

    def per_layer(task, metric):
        if has_fused:
            return [task[(li, "fused")][metric] for li in range(n_layers)]
        # Fallback: sum Q+K+V per layer (older CSVs without fused rows).
        return [sum(task[(li, p)][metric] for p in PROJ) for li in range(n_layers)]

    # ---- 1. Per-layer profile correlation ----
    print("\n" + "=" * 78)
    print(f"PER-LAYER PROFILE CORRELATION across tasks (n={n_layers} layers)")
    print(f"  per-layer profile = {'fused' if has_fused else 'sum(Q+K+V)'}; "
          f"Spearman is the primary signal")
    print("=" * 78)
    hdr = f"  {'metric':>28}  {'Spearman':>10}  {'Pearson':>10}"
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))
    perlayer_rows = []
    for metric in METRICS:
        va, vb = per_layer(A, metric), per_layer(B, metric)
        sp, pe = _spearman(va, vb), _pearson(va, vb)
        print(f"  {metric:>28}  {sp:>+10.3f}  {pe:>+10.3f}")
        perlayer_rows.append({"scope": "per_layer", "projection": "fused",
                              "metric": metric, "spearman": sp, "pearson": pe})

    # ---- 2. Per-projection profile correlation ----
    print("\n" + "=" * 78)
    print(f"PER-PROJECTION PROFILE CORRELATION across tasks")
    print("=" * 78)
    perproj_rows = []
    for proj in PROJ:
        print(f"\n--- projection: {proj} ---")
        print(hdr)
        print("  " + "-" * (len(hdr) - 2))
        for metric in METRICS:
            va = [A[(li, proj)][metric] for li in range(n_layers)]
            vb = [B[(li, proj)][metric] for li in range(n_layers)]
            sp, pe = _spearman(va, vb), _pearson(va, vb)
            print(f"  {metric:>28}  {sp:>+10.3f}  {pe:>+10.3f}")
            perproj_rows.append({"scope": "per_projection", "projection": proj,
                                 "metric": metric, "spearman": sp, "pearson": pe})

    # ---- 3. Projection-ordering ----
    print("\n" + "=" * 78)
    print(f"PROJECTION ORDERING (mean delta_effective_rank across layers)")
    print("=" * 78)
    order_rows = []
    for task_name, task_dict in [(task_a, A), (task_b, B)]:
        means = {p: float(np.mean([task_dict[(li, p)]["delta_effective_rank"]
                                   for li in range(n_layers)])) for p in PROJ}
        order = sorted(PROJ, key=lambda p: -means[p])
        order_str = " > ".join(order)
        print(f"  {task_name:>7}: Q={means['Q']:.3f}  K={means['K']:.3f}  "
              f"V={means['V']:.3f}    ordering: {order_str}")
        order_rows.append({"task": task_name, "mean_Q": means["Q"], "mean_K": means["K"],
                           "mean_V": means["V"], "ordering": order_str})
    same_order = order_rows[0]["ordering"] == order_rows[1]["ordering"]
    print(f"\n  Same projection ordering across tasks? {'YES' if same_order else 'NO'}")

    # ---- 4. Top-quartile layer overlap ----
    print("\n" + "=" * 78)
    K = max(1, n_layers // 4)
    print(f"TOP-{K} LAYER OVERLAP (highest per-layer delta_effective_rank)")
    print("=" * 78)

    def top_k(task_dict):
        scores = per_layer(task_dict, "delta_effective_rank")
        return set(sorted(range(n_layers), key=lambda i: -scores[i])[:K])
    top_a, top_b = top_k(A), top_k(B)
    overlap = sorted(top_a & top_b)
    print(f"  {task_a:>7} top-{K}: {sorted(top_a)}")
    print(f"  {task_b:>7} top-{K}: {sorted(top_b)}")
    print(f"  intersection : {overlap}  ({len(overlap)}/{K} layers)")
    # Chance baseline: hypergeometric expectation = K*K/n_layers
    expected_chance = K * K / n_layers
    print(f"  chance-level expected overlap (random top-{K} sets): {expected_chance:.2f}")

    # ---- 5. Per-layer difference table ----
    print("\n" + "=" * 78)
    print(f"PER-LAYER delta_effective_rank ({task_a} vs {task_b}, sorted by layer)")
    print("=" * 78)
    tbl_hdr = f"  {'layer':>5}  {('eff_'+task_a):>15}  {('eff_'+task_b):>15}  {'diff (B-A)':>12}"
    print(tbl_hdr)
    print("  " + "-" * (len(tbl_hdr) - 2))
    va = per_layer(A, "delta_effective_rank")
    vb = per_layer(B, "delta_effective_rank")
    diff_rows = []
    for li in range(n_layers):
        d = vb[li] - va[li]
        print(f"  {li:>5}  {va[li]:>15.4f}  {vb[li]:>15.4f}  {d:>+12.4f}")
        diff_rows.append({"layer": li, f"eff_{task_a}": va[li],
                          f"eff_{task_b}": vb[li], "diff": d})

    # ---- Save merged comparison ----
    with open("task_profile_comparison.csv", "w", newline="") as f:
        out_rows = []
        for r in perlayer_rows + perproj_rows:
            out_rows.append({"section": "correlation", **r})
        for r in order_rows:
            out_rows.append({"section": "projection_ordering", **r})
        for r in diff_rows:
            out_rows.append({"section": "per_layer_diff", **r})
        out_rows.append({"section": "top_overlap", "task_a": task_a, "task_b": task_b,
                         "top_a": sorted(top_a), "top_b": sorted(top_b),
                         "overlap": overlap, "k": K, "chance_expected": expected_chance})
        # Use a permissive set of fieldnames so the heterogeneous rows all serialize.
        fieldnames = sorted({k for r in out_rows for k in r.keys()})
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in out_rows:
            w.writerow({k: r.get(k, "") for k in fieldnames})
    print("\nSaved task_profile_comparison.csv")


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #
module_cost_cache = {}  # filled in run_compare from the loaded base model


def main():
    p = argparse.ArgumentParser(description="Spectrally-allocated LoRA on Pythia")
    p.add_argument("--mode",
                   choices=["analyze", "compare", "trajectory", "diagnose", "verify",
                            "adaptation", "adaptation_qkv_split",
                            "headroom_check", "compare_tasks"],
                   required=True)
    p.add_argument("--model", default=DEFAULT_MODEL,
                   help="base Pythia model (e.g. EleutherAI/pythia-160m)")
    p.add_argument("--models", nargs="+", default=None,
                   help="analyze size sweep: multiple models -> spectral_scaling.csv")
    p.add_argument("--deduped", action="store_true",
                   help="use the -deduped pretraining variant")
    p.add_argument("--revision", default="main",
                   help="checkpoint branch, e.g. step1000 (default main = final)")
    p.add_argument("--revisions", nargs="+",
                   default=["step1000", "step10000", "step50000", "step143000"],
                   help="trajectory mode: checkpoints to compare")
    p.add_argument("--targets", nargs="+", default=ALL_TARGETS, choices=ALL_TARGETS,
                   help="which nn.Linear modules to adapt (default: all four)")
    p.add_argument("--dataset", default="wikitext2", choices=DATASETS,
                   help="task corpus: wikitext2 (English), code (Python), math (GSM8K), "
                        "german/japanese/korean/chinese (Wikipedia), logic (synthetic)")
    p.add_argument("--logic-hops", type=int, default=3,
                   help="logic dataset: chain length (# composed premises). Higher = harder.")
    # stable_rank was the only metric with cross-layer spread on GPT-2, so it is
    # the informed default here; override with --metric effective_rank etc.
    p.add_argument("--metric", default="stable_rank", choices=METRIC_NAMES)
    p.add_argument("--gamma", type=float, default=1.0)
    p.add_argument("--allocation-scope", choices=["global", "per_type"], default="global")
    p.add_argument("--budget-type", choices=["rank", "param"], default=None,
                   help="default: param for multi-target, rank for single-target")
    p.add_argument("--budgets", type=int, nargs="+", default=None,
                   help="total budgets; default = n_slots * {2,4,8,16}")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4, 5, 6, 7])
    p.add_argument("--seq-len", type=int, default=128)
    p.add_argument("--batch-size", type=int, default=8)
    # default resolved per-mode below (adaptation defaults to 4000, else 2000).
    p.add_argument("--max-steps", type=int, default=None)
    p.add_argument("--eval-every", type=int, default=200)
    # default resolved per-mode below: 1e-4 for diagnose/verify/adaptation, 1e-3 for compare.
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--lora-init-std", type=float, default=0.01,
                   help="std of the normal init for lora_A (B stays 0); small avoids explosion")
    # default resolved per-mode below: 1.0 for adaptation, 0.3 for diagnose.
    p.add_argument("--clip-norm", type=float, default=None,
                   help="diagnose/adaptation: max-norm for per-step grad clipping")
    p.add_argument("--diag-rank", type=int, default=8,
                   help="diagnose mode: uniform LoRA rank for the single run")
    p.add_argument("--diag-targets", nargs="+", default=["query_key_value"],
                   choices=ALL_TARGETS,
                   help="diagnose mode: target modules (independent of compare's --targets)")
    p.add_argument("--warmup-steps", type=int, default=100,
                   help="diagnose/adaptation: linear LR warmup steps, then cosine decay")
    p.add_argument("--min-lr-ratio", type=float, default=0.1,
                   help="diagnose/adaptation: cosine decays peak LR down to this fraction by max-steps")
    # --- adaptation mode ---
    p.add_argument("--adapt-rank", type=int, default=32,
                   help="adaptation mode: uniform (generous) LoRA rank for the ground-truth run")
    p.add_argument("--adapt-targets", nargs="+", default=["query_key_value"],
                   choices=ALL_TARGETS,
                   help="adaptation mode: target modules (default: QKV only)")
    p.add_argument("--adapt-seed", type=int, default=0,
                   help="adaptation mode: single training seed")
    p.add_argument("--load-4bit", action="store_true",
                   help="load frozen base in 4-bit (QLoRA-style) for >=1b models")
    p.add_argument("--wandb", action="store_true",
                   help="log diagnose/compare metrics to Weights & Biases "
                        "(needs WANDB_API_KEY in env)")
    p.add_argument("--wandb-project", default="jason-stuff/SpectralLora",
                   help="W&B target as 'entity/project' or 'project'")
    args = p.parse_args()

    args.targets = [t for t in ALL_TARGETS if t in set(args.targets)]
    args.diag_targets = [t for t in ALL_TARGETS if t in set(args.diag_targets)]
    args.adapt_targets = [t for t in ALL_TARGETS if t in set(args.adapt_targets)]
    # Surface the logic-hops knob to the dataset loader (which sees only `dataset`).
    _LOGIC_CONFIG["hops"] = args.logic_hops
    # Per-mode default resolution (preserves existing modes' effective defaults:
    # diagnose still gets lr 1e-4 / clip 0.3 / 2000 steps; compare still 1e-3 / 2000).
    # headroom_check uses the same validated training config as adaptation modes.
    _ADAPT_MODES = ("adaptation", "adaptation_qkv_split", "headroom_check")
    if args.lr is None:
        args.lr = 1e-4 if args.mode in ("diagnose", "verify") + _ADAPT_MODES else 1e-3
    if args.max_steps is None:
        args.max_steps = 4000 if args.mode in _ADAPT_MODES else 2000
    if args.clip_norm is None:
        args.clip_norm = 1.0 if args.mode in _ADAPT_MODES else 0.3

    # CPU-only modes first (no CUDA needed).
    if args.mode == "analyze":
        run_analyze(args)
        return
    if args.mode == "trajectory":
        run_trajectory(args)
        return
    if args.mode == "compare_tasks":
        run_compare_tasks(args)
        return

    # diagnose / verify / adaptation* / headroom_check run on CUDA if available, else CPU.
    if args.mode in ("diagnose", "verify") + _ADAPT_MODES:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if device.type == "cuda":
            print(f"Device: {torch.cuda.get_device_name(device)}")
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            torch.set_float32_matmul_precision("high")
        else:
            print(f"No CUDA found; running {args.mode} on CPU (slow for training-based modes).")
        {"diagnose": run_diagnose, "verify": run_verify,
         "adaptation": run_adaptation,
         "adaptation_qkv_split": run_adaptation_qkv_split,
         "headroom_check": run_headroom_check}[args.mode](args, device)
        return

    # compare mode requires CUDA.
    if not torch.cuda.is_available():
        print("ERROR: compare mode requires a CUDA device. Exiting.")
        raise SystemExit(1)
    device = torch.device("cuda")
    print(f"Device: {torch.cuda.get_device_name(device)}")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")

    # Resolve budget defaults that depend on layer count (read from config, cheap).
    cfg = AutoConfig.from_pretrained(resolve_model_name(args.model, args.deduped),
                                     revision=args.revision)
    n_slots = cfg.num_hidden_layers * len(args.targets)
    if args.budget_type is None:
        args.budget_type = "param" if len(args.targets) > 1 else "rank"
    if args.budgets is None:
        args.budgets = [n_slots * r for r in (2, 4, 8, 16)]

    run_compare(args, device)


if __name__ == "__main__":
    main()

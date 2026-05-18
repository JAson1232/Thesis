"""Training loop.

Covers Phase 1 Steps 3, 5, and 7:
  - Synthetic and FineWeb-Edu data sources (synthetic for autograd smoke;
    FineWeb for the real run).
  - bf16 / fp16 / fp32 mixed precision (fp16 uses GradScaler).
  - Cosine LR schedule with linear warmup.
  - Gradient clipping, decoupled weight decay.
  - JSONL logging, optional wandb (auto-on if WANDB_API_KEY is set).
  - Checkpoint save + resume (optimizer state + scaler state + step).
  - DDP if launched with `torchrun --nproc-per-node N` (single-GPU works
    unchanged with plain `python -m selective_llm.train ...`).
  - Optional MFU log if you pass `--peak-tflops`.

Usage:
    # CPU smoke (tiny shapes for sanity):
    python -m selective_llm.train --config configs/smoke.yaml --data synthetic \
        --steps 50 --device cpu

    # Single-GPU run on RunPod:
    python -m selective_llm.train --config configs/base_320m.yaml --data fineweb \
        --peak-tflops 1500

    # Multi-GPU on the same box:
    torchrun --standalone --nproc-per-node 2 -m selective_llm.train \
        --config configs/base_320m.yaml --data fineweb
"""

from __future__ import annotations
import argparse
import json
import math
import os
import time
from pathlib import Path
from typing import Iterator, Optional

import torch
from torch import nn
from torch.optim import AdamW

from .config import Config, load_config, config_to_dict
from .model import SelectiveLM
from .utils import set_seed, count_params


# ---------- distributed ----------

def init_distributed(device_pref: str) -> tuple[bool, int, int, int, str]:
    """Returns (ddp, local_rank, rank, world_size, device).

    DDP is auto-detected from WORLD_SIZE > 1 (which torchrun sets). With a
    plain `python` launch, world_size is 1 and we run single-process.
    """
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size > 1:
        import torch.distributed as dist
        dist.init_process_group(backend="nccl")
        local_rank = int(os.environ["LOCAL_RANK"])
        rank = dist.get_rank()
        torch.cuda.set_device(local_rank)
        return True, local_rank, rank, world_size, f"cuda:{local_rank}"
    return False, 0, 0, 1, device_pref


def cleanup_distributed(ddp: bool) -> None:
    if ddp:
        import torch.distributed as dist
        dist.destroy_process_group()


def unwrap(m: nn.Module) -> nn.Module:
    """Strip torch.compile and DDP wrappers."""
    m = getattr(m, "module", m)       # DDP -> inner
    m = getattr(m, "_orig_mod", m)    # torch.compile -> inner
    return m


# ---------- data iterators ----------

def synthetic_batches(cfg: Config, device: str) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
    """One fixed random batch repeated forever — for memorization smoke."""
    g = torch.Generator(device="cpu").manual_seed(cfg.train.seed)
    x = torch.randint(
        0, cfg.model.vocab_size,
        (cfg.train.batch_size, cfg.data.seq_len),
        generator=g,
    )
    y = torch.roll(x, shifts=-1, dims=-1)
    y[:, -1] = -100
    x = x.to(device, non_blocking=True)
    y = y.to(device, non_blocking=True)
    while True:
        yield x, y


def fineweb_batches(cfg: Config, device: str, rank: int, world_size: int):
    from .data import fineweb_iterator
    return fineweb_iterator(cfg, device, rank=rank, world_size=world_size)


# ---------- schedule / optim ----------

def cosine_warmup_lr(step: int, opt) -> float:
    warmup = opt.warmup_steps
    total = opt.max_steps
    peak = opt.lr
    floor = peak * opt.min_lr_ratio
    if step < warmup:
        return peak * step / max(1, warmup)
    if step >= total:
        return floor
    progress = (step - warmup) / max(1, (total - warmup))
    return floor + 0.5 * (peak - floor) * (1.0 + math.cos(math.pi * progress))


def build_optimizer(model: nn.Module, opt) -> AdamW:
    decay, no_decay = [], []
    for _, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (no_decay if p.dim() < 2 else decay).append(p)
    return AdamW(
        [
            {"params": decay,    "weight_decay": opt.weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=opt.lr, betas=(opt.beta1, opt.beta2), eps=opt.eps,
    )


# ---------- precision ----------

PRECISION_DTYPE = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}


def autocast_ctx(precision: str, device: str):
    dev_type = "cuda" if device.startswith("cuda") else "cpu"
    if precision == "fp32":
        return torch.amp.autocast(device_type=dev_type, enabled=False)
    return torch.amp.autocast(
        device_type=dev_type,
        dtype=PRECISION_DTYPE[precision],
        enabled=True,
    )



# ---------- evaluate ----------

@torch.no_grad()
def evaluate(model: nn.Module, val_batches: Iterator[tuple[torch.Tensor, torch.Tensor]], device: str, val_steps: int, precision: str) -> float:
    model.eval()
    total_loss = 0.0
    for _ in range(val_steps):
        tokens, targets = next(val_batches)
        with autocast_ctx(precision, device):
            _, loss = model(tokens, targets)
        total_loss += loss.item()
    model.train()
    return total_loss / max(1, val_steps)


# ---------- main ----------


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--data", choices=["synthetic", "fineweb"], default="synthetic")
    p.add_argument("--steps", type=int, default=None, help="Override optim.max_steps.")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--resume", type=Path, default=None, help="Path to a .pt checkpoint to resume.")
    p.add_argument("--peak-tflops", type=float, default=None,
                   help="GPU peak TFLOPS for MFU logging. Skipped if unset.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    if args.steps is not None:
        cfg.optim.max_steps = args.steps

    ddp, local_rank, rank, world_size, device = init_distributed(args.device)
    is_main = rank == 0
    set_seed(cfg.train.seed + rank)

    model = SelectiveLM(cfg).to(device)
    if cfg.train.compile:
        model = torch.compile(model)
    if ddp:
        from torch.nn.parallel import DistributedDataParallel as DDP
        model = DDP(model, device_ids=[local_rank])

    n_params, _ = count_params(unwrap(model))
    if is_main:
        print(
            f"[init] params={n_params:,} world_size={world_size} device={device} "
            f"precision={cfg.train.precision} run={cfg.train.run_name}"
        )

    optim = build_optimizer(model, cfg.optim)
    use_scaler = (cfg.train.precision == "fp16" and device.startswith("cuda"))
    scaler = torch.amp.GradScaler("cuda") if use_scaler else None

    run_dir = Path(cfg.train.ckpt_dir) / cfg.train.run_name
    if is_main:
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "config.json").write_text(json.dumps(config_to_dict(cfg), indent=2))
    log_f = (run_dir / f"log.rank{rank}.jsonl").open("a") if is_main else None

    use_wandb = is_main and bool(os.getenv("WANDB_API_KEY"))
    if use_wandb:
        import wandb
        wandb.init(
            project=cfg.train.wandb_project,
            name=cfg.train.run_name,
            config=config_to_dict(cfg),
        )

    # Resume.
    start_step = 1
    if args.resume is not None:
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        unwrap(model).load_state_dict(ckpt["model"])
        optim.load_state_dict(ckpt["optim"])
        if scaler is not None and ckpt.get("scaler") is not None:
            scaler.load_state_dict(ckpt["scaler"])
        start_step = int(ckpt["step"]) + 1
        if is_main:
            print(f"[resume] from {args.resume} at step {start_step}")

    # Data iterator.
    if args.data == "synthetic":
        batches = synthetic_batches(cfg, device)
        val_batches = synthetic_batches(cfg, device)
    else:
        batches = fineweb_batches(cfg, device, rank=rank, world_size=world_size)
        # Using a fixed seed for validation batches iterator
        val_cfg = load_config(args.config)
        val_cfg.train.seed = 2026
        val_batches = fineweb_batches(val_cfg, device, rank=rank, world_size=world_size, split="val")

    model.train()
    t_total = time.time()
    t_log = t_total
    log_step_anchor = start_step - 1

    from contextlib import nullcontext

    for step in range(start_step, cfg.optim.max_steps + 1):
        lr = cosine_warmup_lr(step, cfg.optim)
        for g in optim.param_groups:
            g["lr"] = lr

        optim.zero_grad(set_to_none=True)

        for micro_step in range(cfg.train.grad_accum):
            tokens, targets = next(batches)
            is_last_micro_step = (micro_step == cfg.train.grad_accum - 1)
            sync_context = model.no_sync() if (ddp and not is_last_micro_step) else nullcontext()

            with sync_context:
                with autocast_ctx(cfg.train.precision, device):
                    _, loss = model(tokens, targets)
                    scaled_loss = loss / cfg.train.grad_accum

                if scaler is not None:
                    scaler.scale(scaled_loss).backward()
                else:
                    scaled_loss.backward()

        if scaler is not None:
            scaler.unscale_(optim)
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.optim.grad_clip)
            scaler.step(optim)
            scaler.update()
        else:
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.optim.grad_clip)
            optim.step()

        if is_main and (step == start_step or step % cfg.train.log_interval == 0):
            now = time.time()
            dt = max(1e-9, now - t_log)
            steps_done = step - log_step_anchor
            tokens_in_window = steps_done * cfg.train.grad_accum * cfg.train.batch_size * cfg.data.seq_len * world_size
            tps = tokens_in_window / dt
            rec = {
                "step": step,
                "loss": float(loss.detach()),
                "lr": lr,
                "grad_norm": float(grad_norm),
                "tokens_per_sec": tps,
                "elapsed_s": now - t_total,
            }
            if args.peak_tflops is not None:
                # Chinchilla 6N flops/token; world_size already folded into tps.
                achieved = 6.0 * n_params * tps
                rec["mfu"] = achieved / (args.peak_tflops * 1e12)
            msg = (
                f"step {step:6d} loss {rec['loss']:.4f} lr {lr:.2e} "
                f"|g| {rec['grad_norm']:.2f} tok/s {tps:,.0f}"
            )
            if "mfu" in rec:
                msg += f" mfu {rec['mfu']*100:.1f}%"
            print(msg)
            log_f.write(json.dumps(rec) + "\n")
            log_f.flush()
            if use_wandb:
                import wandb
                wandb.log(rec, step=step)
            t_log = now
            log_step_anchor = step

        if step % cfg.train.eval_interval == 0:
            val_loss = evaluate(model, val_batches, device, val_steps=getattr(cfg.train, "val_steps", 20), precision=cfg.train.precision)
            if is_main:
                val_ppl = math.exp(val_loss)
                print(f"step {step:6d} val_loss {val_loss:.4f} val_ppl {val_ppl:.4f}")
                eval_rec = {"step": step, "val_loss": val_loss, "val_ppl": val_ppl}
                log_f.write(json.dumps(eval_rec) + "\n")
                log_f.flush()
                if use_wandb:
                    import wandb
                    wandb.log(eval_rec, step=step)

        if is_main and step % cfg.train.ckpt_interval == 0:
            ckpt = {
                "step": step,
                "model": unwrap(model).state_dict(),
                "optim": optim.state_dict(),
                "scaler": scaler.state_dict() if scaler is not None else None,
                "config": config_to_dict(cfg),
            }
            torch.save(ckpt, run_dir / f"ckpt_{step:06d}.pt")

    if log_f is not None:
        log_f.close()
    if use_wandb:
        import wandb
        wandb.finish()
    cleanup_distributed(ddp)


if __name__ == "__main__":
    main()

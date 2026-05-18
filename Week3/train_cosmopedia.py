"""
Continue training the byte-level GPT (from train_runpod.py) on Cosmopedia.

Two phases, both in this file:

  Phase A (one-time prep, automatic on first run):
      Stream a chosen Cosmopedia subset from HF, UTF-8 encode each document,
      separate documents with a fixed delimiter, and write a single .bin file
      to disk. Capped at --max-gb so you don't fill the volume.

  Phase B (training):
      Memory-map the .bin file, load the pretrained checkpoint, and continue
      training with a fresh AdamW state and a small cosine LR schedule.

Why a .bin file: Cosmopedia is hundreds of GB streamed; we don't want to
re-tokenize each epoch. Writing once + mmap means the training loop is the
same trivial random-window sampling we used for enwik8.

Install on the pod:
    pip install torch datasets tqdm

Run:
    python train_cosmopedia.py \
        --base-ckpt checkpoints/best.pt \
        --data-bin cosmopedia.bin \
        --subset stories \
        --max-gb 5 \
        --num-batches 30000 \
        --batch-size 64 --context 1024
"""

import argparse
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch.amp import autocast
from tqdm import tqdm

from train_runpod import GPT, sample_batch, lr_schedule, estimate_bpb


# ============================================================================ #
#  Phase A — dataset preparation (HF stream → .bin)
# ============================================================================ #

DOC_SEP = b"\n\n<|endoftext|>\n\n"  # arbitrary, just a marker between documents


def prepare_cosmopedia(out_path: str, subset: str, max_gb: float,
                        text_field: str = "text"):
    """Stream `subset` from HuggingFaceTB/cosmopedia, write UTF-8 bytes to disk."""
    try:
        from datasets import load_dataset
    except ImportError as e:
        raise SystemExit("`datasets` not installed. pip install datasets") from e

    target_bytes = int(max_gb * 1e9)
    print(f"Streaming HuggingFaceTB/cosmopedia[{subset}] → {out_path}  "
          f"(cap {max_gb} GB)")
    ds = load_dataset("HuggingFaceTB/cosmopedia", subset,
                      split="train", streaming=True)

    written = 0
    n_docs = 0
    pbar = tqdm(unit="B", unit_scale=True, total=target_bytes)
    with open(out_path, "wb") as f:
        for doc in ds:
            text = doc.get(text_field) or doc.get("content") or doc.get("article")
            if not text:
                continue
            blob = text.encode("utf-8", errors="replace") + DOC_SEP
            f.write(blob)
            written += len(blob)
            n_docs += 1
            pbar.update(len(blob))
            if written >= target_bytes:
                break
    pbar.close()
    print(f"Wrote {written/1e9:.2f} GB across {n_docs:,} documents.")


def load_bin(path: str) -> torch.Tensor:
    """Memory-mapped uint8 tensor view over the .bin file (zero-copy, CPU side)."""
    arr = np.memmap(path, dtype=np.uint8, mode="r")
    # from_numpy on a memmap keeps it lazy — only the windows we sample are read.
    return torch.from_numpy(arr)


# ============================================================================ #
#  Phase B — model loading
# ============================================================================ #

def load_pretrained(ckpt_path: str, device: torch.device) -> tuple[GPT, dict]:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    a = ckpt["args"]
    model = GPT(
        vocab=256,
        d_model=a["d_model"],
        n_heads=a["n_heads"],
        n_layers=a["n_layers"],
        ff_mult=a.get("ff_mult", 4),
        dropout=a["dropout"],
        context=a["context"],
    ).to(device)
    state = {k.replace("_orig_mod.", ""): v for k, v in ckpt["model"].items()}
    model.load_state_dict(state)
    print(f"Loaded checkpoint: step={ckpt.get('step', '?')}, "
          f"prev_bpb={ckpt.get('bpb', float('nan')):.4f}")
    return model, a


# ============================================================================ #
#  Phase B — training loop
# ============================================================================ #

def main():
    ap = argparse.ArgumentParser()
    # base checkpoint + data prep
    ap.add_argument("--base-ckpt", required=True,
                    help="Path to checkpoints/best.pt from train_runpod.py")
    ap.add_argument("--data-bin", default="cosmopedia.bin",
                    help="Where to cache the prepared bytes")
    ap.add_argument("--subset", default="stories",
                    choices=["auto_math_text", "khanacademy", "openstax",
                             "stanford", "stories", "web_samples_v1",
                             "web_samples_v2", "wikihow"])
    ap.add_argument("--max-gb", type=float, default=5.0,
                    help="Cap on prepared data size")
    ap.add_argument("--prepare-only", action="store_true",
                    help="Just build the .bin and exit")

    # training
    ap.add_argument("--num-batches", type=int, default=30_000)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--context", type=int, default=1024)
    ap.add_argument("--lr-max", type=float, default=1e-4,
                    help="Lower than from-scratch — continued pretraining")
    ap.add_argument("--lr-min", type=float, default=1e-5)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--weight-decay", type=float, default=0.1)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--eval-batches", type=int, default=50)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--ckpt-dir", default="checkpoints_cosmopedia")
    ap.add_argument("--compile", action="store_true", default=True)
    ap.add_argument("--no-compile", action="store_false", dest="compile")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--val-frac", type=float, default=0.005,
                    help="Fraction of .bin reserved for validation")
    args = ap.parse_args()

    # ---- Phase A ---- #
    if not os.path.exists(args.data_bin):
        prepare_cosmopedia(args.data_bin, args.subset, args.max_gb)
    else:
        sz = os.path.getsize(args.data_bin) / 1e9
        print(f"Reusing {args.data_bin} ({sz:.2f} GB)")

    if args.prepare_only:
        return

    # ---- Phase B ---- #
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")

    print("Loading data (mmap)...")
    data = load_bin(args.data_bin)
    n = data.numel()
    val_n = int(n * args.val_frac)
    # Validation slice: the last val_frac of the file. Train: everything before.
    train, val = data[:n - val_n], data[n - val_n:]
    print(f"Train: {train.numel()/1e9:.2f} GB   Val: {val.numel()/1e6:.1f} MB")

    model, base_args = load_pretrained(args.base_ckpt, device)

    # If the user asked for a context larger than what the base was trained with,
    # they need to resize the positional embedding. Just clamp instead, simpler.
    if args.context > base_args["context"]:
        print(f"Warning: clamping --context {args.context} to base's "
              f"{base_args['context']} (positional emb is fixed-size).")
        args.context = base_args["context"]

    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model: {n_params/1e6:.2f}M params")

    decay, no_decay = [], []
    for _, p in model.named_parameters():
        (no_decay if p.ndim < 2 else decay).append(p)
    optim = torch.optim.AdamW(
        [{"params": decay, "weight_decay": args.weight_decay},
         {"params": no_decay, "weight_decay": 0.0}],
        lr=args.lr_max, betas=(0.9, 0.95), fused=(device.type == "cuda"),
    )

    if args.compile and device.type == "cuda":
        print("torch.compile()ing (first step will be slow)...")
        model = torch.compile(model)

    Path(args.ckpt_dir).mkdir(exist_ok=True)
    best_bpb = float("inf")
    t0 = time.time()

    # Quick baseline: how does the enwik8-trained model do on Cosmopedia val
    # before we touch a single weight?
    print("\nBaseline (no fine-tuning) val BPB on Cosmopedia...")
    base_bpb = estimate_bpb(model, val, args.context, args.batch_size,
                             args.eval_batches, device)
    print(f"  baseline val bpb = {base_bpb:.4f}\n")

    for step in range(1, args.num_batches + 1):
        lr = lr_schedule(step, args.warmup, args.num_batches,
                         args.lr_max, args.lr_min)
        for g in optim.param_groups:
            g["lr"] = lr

        x, y = sample_batch(train, args.batch_size, args.context, device)

        with autocast(device_type=device.type, dtype=torch.bfloat16,
                      enabled=device.type == "cuda"):
            _, loss = model(x, y)

        optim.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        optim.step()

        if step % args.log_every == 0:
            elapsed = time.time() - t0
            tok_per_s = step * args.batch_size * args.context / elapsed
            print(f"step {step:>6d} | loss {loss.item():.4f} | "
                  f"bpb {loss.item()/math.log(2):.4f} | lr {lr:.2e} | "
                  f"{tok_per_s/1e3:.1f}k tok/s", flush=True)

        if step % args.eval_every == 0:
            bpb = estimate_bpb(model, val, args.context, args.batch_size,
                                args.eval_batches, device)
            print(f"  >> step {step}: val bpb = {bpb:.4f}  "
                  f"(baseline was {base_bpb:.4f})", flush=True)
            if bpb < best_bpb:
                best_bpb = bpb
                ckpt = {
                    "model": (model._orig_mod if hasattr(model, "_orig_mod")
                              else model).state_dict(),
                    "args": {**base_args, **vars(args)},  # merged
                    "step": step,
                    "bpb": bpb,
                    "baseline_bpb": base_bpb,
                }
                torch.save(ckpt, os.path.join(args.ckpt_dir, "best.pt"))
                print(f"  >> new best ({bpb:.4f}) — saved checkpoint", flush=True)

    print(f"\nDone. Best Cosmopedia val BPB: {best_bpb:.4f}  "
          f"(baseline: {base_bpb:.4f})")


if __name__ == "__main__":
    main()

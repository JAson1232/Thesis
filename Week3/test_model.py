"""
Load a checkpoint from train_runpod.py and evaluate / sample from it.

Examples:
    # Test BPB on the held-out test split
    python test_model.py --ckpt checkpoints/best.pt --mode eval

    # Generate from a prompt
    python test_model.py --ckpt checkpoints/best.pt --mode generate \
        --prompt "The quick brown fox" --max-new 500 --temperature 0.8

    # Interactive prompt loop
    python test_model.py --ckpt checkpoints/best.pt --mode chat
"""

import argparse
import math
import sys
import time

import torch
import torch.nn.functional as F
from torch.amp import autocast

from train_runpod import GPT, load_wp, sample_batch


def load_model(ckpt_path: str, device: torch.device):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    a = ckpt["args"]
    model = GPT(
        vocab=256,
        d_model=a["d_model"],
        n_heads=a["n_heads"],
        n_layers=a["n_layers"],
        ff_mult=a.get("ff_mult", 4),
        dropout=0.0,                         # no dropout at eval / inference
        context=a["context"],
    ).to(device)

    # Strip torch.compile's `_orig_mod.` prefix if it's there.
    state = {k.replace("_orig_mod.", ""): v for k, v in ckpt["model"].items()}
    model.load_state_dict(state)
    model.eval()

    print(f"Loaded {ckpt_path}")
    print(f"  step:         {ckpt.get('step', '?')}")
    print(f"  saved bpb:    {ckpt.get('bpb', float('nan')):.4f}")
    print(f"  d_model={a['d_model']} n_heads={a['n_heads']} "
          f"n_layers={a['n_layers']} context={a['context']}")
    n_params = sum(p.numel() for p in model.parameters())
    print(f"  params:       {n_params/1e6:.2f}M")
    return model, a


# ---------- evaluation ---------- #

@torch.no_grad()
def eval_bpb(model, data, context, batch_size, n_batches, device):
    losses = []
    for _ in range(n_batches):
        x, y = sample_batch(data, batch_size, context, device)
        with autocast(device_type=device.type, dtype=torch.bfloat16,
                      enabled=device.type == "cuda"):
            _, loss = model(x, y)
        losses.append(loss.item())
    return (sum(losses) / len(losses)) / math.log(2)


# ---------- generation ---------- #

@torch.no_grad()
def generate(model, prompt_bytes: bytes, max_new: int, context: int,
             temperature: float, top_k: int, device, stream: bool = True):
    """
    Greedy if temperature == 0, otherwise temperature + (optional) top-k sampling.
    Streams bytes to stdout if `stream=True`.
    """
    idx = torch.tensor(list(prompt_bytes), dtype=torch.long, device=device)[None]
    out_bytes = bytearray(prompt_bytes)

    if stream:
        sys.stdout.write(prompt_bytes.decode("utf-8", errors="replace"))
        sys.stdout.flush()

    for _ in range(max_new):
        idx_cond = idx[:, -context:]
        with autocast(device_type=device.type, dtype=torch.bfloat16,
                      enabled=device.type == "cuda"):
            logits, _ = model(idx_cond)
        logits = logits[:, -1, :].float()

        if temperature == 0:
            nxt = logits.argmax(dim=-1, keepdim=True)
        else:
            logits = logits / temperature
            if top_k:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float("inf")
            probs = F.softmax(logits, dim=-1)
            nxt = torch.multinomial(probs, num_samples=1)

        b = int(nxt.item())
        out_bytes.append(b)
        idx = torch.cat([idx, nxt], dim=1)

        if stream:
            try:
                sys.stdout.write(bytes([b]).decode("utf-8"))
            except UnicodeDecodeError:
                # Multi-byte UTF-8 in progress — wait until we have the full sequence.
                pass
            sys.stdout.flush()

    if stream:
        sys.stdout.write("\n")
    return bytes(out_bytes)


# ---------- main ---------- #

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/best.pt")
    ap.add_argument("--mode", choices=["eval", "generate", "chat"], default="eval")
    # eval
    ap.add_argument("--eval-batches", type=int, default=200)
    ap.add_argument("--eval-batch-size", type=int, default=64)
    ap.add_argument("--use-test-split", action="store_true",
                    help="Evaluate on test (final=True). Default is val (final=False).")
    # generation
    ap.add_argument("--prompt", default="In the beginning ")
    ap.add_argument("--max-new", type=int, default=500)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-k", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}\n")

    model, ckpt_args = load_model(args.ckpt, device)

    if args.mode == "eval":
        print("\nLoading enwik8...")
        (_, holdout), _ = load_wp(final=args.use_test_split)
        if device.type == "cuda":
            holdout = holdout.to(device)
        split_name = "test" if args.use_test_split else "val"
        print(f"{split_name} bytes: {holdout.numel():,}")
        print(f"Evaluating on {args.eval_batches} batches "
              f"of {args.eval_batch_size} × {ckpt_args['context']}...")
        t0 = time.time()
        bpb = eval_bpb(model, holdout, ckpt_args["context"],
                       args.eval_batch_size, args.eval_batches, device)
        print(f"\n{split_name} BPB: {bpb:.4f}   ({time.time()-t0:.1f}s)")

    elif args.mode == "generate":
        print(f"\nGenerating (T={args.temperature}, top_k={args.top_k}, "
              f"max_new={args.max_new})\n{'-'*60}")
        generate(
            model,
            prompt_bytes=args.prompt.encode("utf-8"),
            max_new=args.max_new,
            context=ckpt_args["context"],
            temperature=args.temperature,
            top_k=args.top_k,
            device=device,
        )

    elif args.mode == "chat":
        print(f"\nInteractive mode. Empty line exits. "
              f"(T={args.temperature}, top_k={args.top_k})\n{'-'*60}")
        while True:
            try:
                prompt = input("> ")
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if not prompt:
                break
            generate(
                model,
                prompt_bytes=prompt.encode("utf-8"),
                max_new=args.max_new,
                context=ckpt_args["context"],
                temperature=args.temperature,
                top_k=args.top_k,
                device=device,
            )
            print("-" * 60)


if __name__ == "__main__":
    main()

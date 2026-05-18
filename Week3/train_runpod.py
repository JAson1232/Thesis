"""
Self-contained byte-level autoregressive Transformer on enwik8.
Single-file version of auto_reggresive.py + data_trf.py for easy upload.

Usage on the pod:
    pip install torch tqdm wget
    python train_runpod.py --num-batches 100000 --batch-size 32 --context 512
"""

import argparse
import gzip
import math
import os
import random
import re
import string
import time
from collections import Counter
from pathlib import Path

import torch
import torch.nn.functional as F
import wget
from torch import nn
from torch.amp import autocast


# ============================================================================ #
#  Data loading (from data_trf.py)
# ============================================================================ #

WP_DATA = 'https://codeberg.org/pbm/former/raw/branch/master/data/enwik8.gz'
PRINTABLE = set(ord(c) for c in (string.digits + string.ascii_letters
                                  + string.punctuation + string.whitespace))


def cas(i):
    """Character-as-string. Filters out ascii codes that aren't safe to print."""
    assert 0 <= i < 256
    return '□' if i not in PRINTABLE else str(chr(i))


def t(blist):
    return torch.tensor([int(b) for b in blist], dtype=torch.uint8)


def load_wp(fname='enwik8.gz', split=(90, 5, 5), to_torch=True, final=False):
    """Load enwik8 (Hutter prize) as byte tensors. Auto-downloads if missing."""
    if not os.path.exists(fname):
        print('Downloading enwik8...')
        wget.download(WP_DATA, out=fname)
        print()

    opener = gzip.open if fname.endswith('.gz') else open
    with opener(fname, 'r' if fname.endswith('.gz') else 'rb') as f:
        all_bytes = f.read()
        ctr = Counter(all_bytes)
        i2t = {tok: cas(tok) for tok, _ in ctr.most_common()}
        t2i = {w: i for i, w in enumerate(i2t)}

        split = tuple(s / sum(split) for s in split)
        split = tuple(int(s * len(all_bytes)) for s in split)

        train = all_bytes[:split[0]]
        val = all_bytes[split[0]:split[0] + split[1]]
        test = all_bytes[split[0] + split[1]:]

        if final:
            train = train + val
            wh = test
        else:
            wh = val

        if to_torch:
            return (t(train), t(wh)), (i2t, t2i)
        return (train, wh), (i2t, t2i)


# ============================================================================ #
#  Model
# ============================================================================ #

class CausalSelfAttention(nn.Module):
    def __init__(self, d_model, n_heads, dropout, context):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.dropout_p = dropout
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        b, t_, c = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.view(b, t_, self.n_heads, self.d_head).transpose(1, 2)
        k = k.view(b, t_, self.n_heads, self.d_head).transpose(1, 2)
        v = v.view(b, t_, self.n_heads, self.d_head).transpose(1, 2)
        y = F.scaled_dot_product_attention(
            q, k, v, is_causal=True,
            dropout_p=self.dropout_p if self.training else 0.0,
        )
        y = y.transpose(1, 2).contiguous().view(b, t_, c)
        return self.drop(self.proj(y))


class TransformerBlock(nn.Module):
    def __init__(self, d_model, n_heads, ff_mult, dropout, context):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_heads, dropout, context)
        self.ln2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, ff_mult * d_model),
            nn.GELU(),
            nn.Linear(ff_mult * d_model, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.ff(self.ln2(x))
        return x


class GPT(nn.Module):
    def __init__(self, vocab=256, d_model=512, n_heads=8, n_layers=8,
                 ff_mult=4, dropout=0.1, context=512):
        super().__init__()
        self.context = context
        self.tok = nn.Embedding(vocab, d_model)
        self.pos = nn.Embedding(context, d_model)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList([
            TransformerBlock(d_model, n_heads, ff_mult, dropout, context)
            for _ in range(n_layers)
        ])
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab, bias=False)
        self.head.weight = self.tok.weight  # weight tying

        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        b, t_ = idx.shape
        pos = torch.arange(t_, device=idx.device)
        x = self.drop(self.tok(idx) + self.pos(pos))
        for block in self.blocks:
            x = block(x)
        x = self.ln_f(x)
        logits = self.head(x)
        if targets is None:
            return logits, None
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss


# ============================================================================ #
#  Training
# ============================================================================ #

def sample_batch(data, batch_size, context, device):
    ix = torch.randint(0, data.size(0) - context - 1, (batch_size,))
    x = torch.stack([data[i:i + context].long() for i in ix])
    y = torch.stack([data[i + 1:i + 1 + context].long() for i in ix])
    return x.to(device, non_blocking=True), y.to(device, non_blocking=True)


@torch.no_grad()
def estimate_bpb(model, data, context, batch_size, n_batches, device):
    model.eval()
    losses = []
    for _ in range(n_batches):
        x, y = sample_batch(data, batch_size, context, device)
        with autocast(device_type=device.type, dtype=torch.bfloat16,
                      enabled=device.type == "cuda"):
            _, loss = model(x, y)
        losses.append(loss.item())
    model.train()
    return (sum(losses) / len(losses)) / math.log(2)


def lr_schedule(step, warmup, total, lr_max, lr_min):
    if step < warmup:
        return lr_max * step / max(1, warmup)
    progress = (step - warmup) / max(1, total - warmup)
    return lr_min + 0.5 * (lr_max - lr_min) * (1 + math.cos(math.pi * progress))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--num-batches", type=int, default=50_000)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--context", type=int, default=1024)
    ap.add_argument("--d-model", type=int, default=1024)
    ap.add_argument("--n-heads", type=int, default=16)
    ap.add_argument("--n-layers", type=int, default=24)
    ap.add_argument("--ff-mult", type=int, default=4)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--lr-max", type=float, default=3e-4)
    ap.add_argument("--lr-min", type=float, default=3e-5)
    ap.add_argument("--warmup", type=int, default=2000)
    ap.add_argument("--weight-decay", type=float, default=0.1)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--eval-batches", type=int, default=50)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--ckpt-dir", type=str, default="checkpoints")
    ap.add_argument("--compile", action="store_true", default=True,
                    help="torch.compile the model (default on)")
    ap.add_argument("--no-compile", action="store_false", dest="compile")
    ap.add_argument("--final", action="store_true",
                    help="Use train+val for training and report test BPB")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")

    print("Loading enwik8...")
    (train, valtest), (i2t, t2i) = load_wp(final=args.final)
    print(f"Train: {train.numel():,} bytes  Eval: {valtest.numel():,} bytes  Vocab: {len(i2t)}")

    # Park the whole dataset on the GPU once — enwik8 is ~95 MB, trivial vs 96 GB.
    if device.type == "cuda":
        train = train.to(device)
        valtest = valtest.to(device)

    model = GPT(
        vocab=256,
        d_model=args.d_model,
        n_heads=args.n_heads,
        n_layers=args.n_layers,
        ff_mult=args.ff_mult,
        dropout=args.dropout,
        context=args.context,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {n_params/1e6:.2f}M")

    decay, no_decay = [], []
    for _, p in model.named_parameters():
        (no_decay if p.ndim < 2 else decay).append(p)
    optim = torch.optim.AdamW(
        [{"params": decay, "weight_decay": args.weight_decay},
         {"params": no_decay, "weight_decay": 0.0}],
        lr=args.lr_max, betas=(0.9, 0.95), fused=(device.type == "cuda"),
    )

    if args.compile and device.type == "cuda":
        print("torch.compile()ing model (first step will be slow)...")
        model = torch.compile(model)

    Path(args.ckpt_dir).mkdir(exist_ok=True)
    best_bpb = float("inf")
    t0 = time.time()

    for step in range(1, args.num_batches + 1):
        lr = lr_schedule(step, args.warmup, args.num_batches, args.lr_max, args.lr_min)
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
            print(f"step {step:>7d} | loss {loss.item():.4f} | "
                  f"bpb {loss.item()/math.log(2):.4f} | lr {lr:.2e} | "
                  f"{tok_per_s/1e3:.1f}k tok/s", flush=True)

        if step % args.eval_every == 0:
            bpb = estimate_bpb(model, valtest, args.context, args.batch_size,
                               args.eval_batches, device)
            tag = "test" if args.final else "val"
            print(f"  >> step {step}: {tag} bpb = {bpb:.4f}", flush=True)
            if bpb < best_bpb:
                best_bpb = bpb
                torch.save(
                    {"model": model.state_dict(), "args": vars(args),
                     "step": step, "bpb": bpb},
                    os.path.join(args.ckpt_dir, "best.pt"),
                )
                print(f"  >> new best ({bpb:.4f}) — saved checkpoint", flush=True)

    print(f"\nDone. Best eval BPB: {best_bpb:.4f}")


if __name__ == "__main__":
    main()

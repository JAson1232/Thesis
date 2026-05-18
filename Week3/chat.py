"""
Terminal chat with the byte-level GPT.

Maintains a running byte buffer across turns, so the model sees the full
"conversation" (up to its context window). The base model has no notion of
chat structure — it's just continuing the buffer — but this gives a chat-like
feel and lets you build long contexts incrementally.

Commands inside the chat:
    /help                show this list
    /reset               clear the conversation buffer
    /show                print the full current buffer
    /temp <float>        set sampling temperature (0 = greedy)
    /topk <int>          set top-k (0 to disable)
    /topp <float>        set top-p / nucleus (1.0 to disable)
    /maxnew <int>        max new bytes per turn
    /save <file>         save the buffer to file
    /load <file>         replace the buffer with file contents
    /seed <int>          reseed the RNG
    /stats               show context usage / param count
    /exit (or Ctrl-D)    quit

Ctrl-C during generation stops the current turn cleanly.

Usage:
    python chat.py --ckpt checkpoints/best.pt
"""

import argparse
import math
import signal
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.amp import autocast

from train_runpod import GPT


# ---------- ANSI ---------- #

class C:
    RESET = "\033[0m"
    DIM = "\033[2m"
    BOLD = "\033[1m"
    USER = "\033[36m"      # cyan
    MODEL = "\033[32m"     # green
    SYS = "\033[33m"       # yellow
    ERR = "\033[31m"       # red
    META = "\033[2;37m"    # dim white


def sysmsg(s):  print(f"{C.SYS}{s}{C.RESET}")
def errmsg(s):  print(f"{C.ERR}{s}{C.RESET}")
def metamsg(s): print(f"{C.META}{s}{C.RESET}")


# ---------- model ---------- #

def load_model(ckpt_path: str, device: torch.device):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    a = ckpt["args"]
    model = GPT(
        vocab=256,
        d_model=a["d_model"],
        n_heads=a["n_heads"],
        n_layers=a["n_layers"],
        ff_mult=a.get("ff_mult", 4),
        dropout=0.0,
        context=a["context"],
    ).to(device)
    state = {k.replace("_orig_mod.", ""): v for k, v in ckpt["model"].items()}
    model.load_state_dict(state)
    model.eval()
    return model, a


# ---------- sampling ---------- #

@torch.no_grad()
def stream_generate(model, prefix_bytes: bytearray, max_new: int, context: int,
                    temperature: float, top_k: int, top_p: float, device,
                    interrupt_flag: list[bool]):
    """
    Generate up to max_new bytes, streaming each one to stdout in MODEL color.
    Mutates `prefix_bytes` in place. Returns (n_new, elapsed_seconds).
    Stops early if interrupt_flag[0] becomes True (Ctrl-C handler).
    """
    if not prefix_bytes:
        prefix_bytes.extend(b"\n")  # avoid empty input

    idx = torch.tensor(list(prefix_bytes), dtype=torch.long, device=device)[None]
    sys.stdout.write(C.MODEL)
    sys.stdout.flush()

    pending = bytearray()  # buffer for incomplete UTF-8 multi-byte sequences
    n_new = 0
    t0 = time.time()

    for _ in range(max_new):
        if interrupt_flag[0]:
            break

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
            if top_p < 1.0:
                sorted_logits, sorted_idx = torch.sort(logits, descending=True)
                probs = F.softmax(sorted_logits, dim=-1)
                cum = torch.cumsum(probs, dim=-1)
                mask = cum > top_p
                mask[..., 0] = False  # keep at least the top token
                sorted_logits[mask] = -float("inf")
                logits = torch.full_like(logits, -float("inf"))
                logits.scatter_(1, sorted_idx, sorted_logits)
            probs = F.softmax(logits, dim=-1)
            nxt = torch.multinomial(probs, num_samples=1)

        b = int(nxt.item())
        prefix_bytes.append(b)
        idx = torch.cat([idx, nxt], dim=1)
        pending.append(b)
        n_new += 1

        # Try to flush pending as soon as it forms a valid UTF-8 sequence.
        try:
            text = pending.decode("utf-8")
            sys.stdout.write(text)
            sys.stdout.flush()
            pending.clear()
        except UnicodeDecodeError:
            if len(pending) >= 4:
                # Whatever it is, it's not valid UTF-8 — flush as replacement chars.
                sys.stdout.write(pending.decode("utf-8", errors="replace"))
                sys.stdout.flush()
                pending.clear()

    if pending:
        sys.stdout.write(pending.decode("utf-8", errors="replace"))
    sys.stdout.write(C.RESET + "\n")
    sys.stdout.flush()
    return n_new, time.time() - t0


# ---------- command parsing ---------- #

def handle_command(line: str, state: dict) -> bool:
    """Returns True if it was a command (and was handled). False otherwise."""
    if not line.startswith("/"):
        return False
    parts = line.strip().split(maxsplit=1)
    cmd = parts[0][1:]
    arg = parts[1] if len(parts) > 1 else ""

    if cmd in ("exit", "quit", "q"):
        raise SystemExit(0)

    elif cmd == "help":
        sysmsg(__doc__.split("Commands inside the chat:")[1].split("Usage:")[0].rstrip())

    elif cmd == "reset":
        state["buf"].clear()
        sysmsg("[buffer cleared]")

    elif cmd == "show":
        text = bytes(state["buf"]).decode("utf-8", errors="replace")
        print(f"{C.DIM}--- buffer ({len(state['buf'])} bytes) ---{C.RESET}")
        print(text)
        print(f"{C.DIM}--- end ---{C.RESET}")

    elif cmd == "temp":
        try:
            state["temperature"] = float(arg)
            sysmsg(f"[temperature = {state['temperature']}]")
        except ValueError:
            errmsg("usage: /temp <float>")

    elif cmd == "topk":
        try:
            state["top_k"] = int(arg)
            sysmsg(f"[top_k = {state['top_k']}]")
        except ValueError:
            errmsg("usage: /topk <int>")

    elif cmd == "topp":
        try:
            state["top_p"] = float(arg)
            sysmsg(f"[top_p = {state['top_p']}]")
        except ValueError:
            errmsg("usage: /topp <float>")

    elif cmd == "maxnew":
        try:
            state["max_new"] = int(arg)
            sysmsg(f"[max_new = {state['max_new']}]")
        except ValueError:
            errmsg("usage: /maxnew <int>")

    elif cmd == "save":
        if not arg:
            errmsg("usage: /save <file>")
        else:
            Path(arg).write_bytes(bytes(state["buf"]))
            sysmsg(f"[wrote {len(state['buf'])} bytes to {arg}]")

    elif cmd == "load":
        if not arg or not Path(arg).exists():
            errmsg(f"file not found: {arg}")
        else:
            state["buf"] = bytearray(Path(arg).read_bytes())
            sysmsg(f"[loaded {len(state['buf'])} bytes from {arg}]")

    elif cmd == "seed":
        try:
            torch.manual_seed(int(arg))
            sysmsg(f"[seed = {int(arg)}]")
        except ValueError:
            errmsg("usage: /seed <int>")

    elif cmd == "stats":
        n_params = sum(p.numel() for p in state["model"].parameters())
        sysmsg(f"[model: {n_params/1e6:.1f}M params, ctx={state['context']}, "
               f"buffer: {len(state['buf'])}/{state['context']} bytes "
               f"({100*min(len(state['buf']), state['context'])/state['context']:.0f}% used)]")

    else:
        errmsg(f"unknown command: /{cmd}  (try /help)")

    return True


# ---------- main loop ---------- #

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/best.pt")
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-k", type=int, default=50)
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--max-new", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--prefill", default="",
                    help="Optional initial buffer text (e.g. a system prompt).")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    metamsg(f"loading {args.ckpt} on {device}...")
    model, ckpt_args = load_model(args.ckpt, device)
    n_params = sum(p.numel() for p in model.parameters())

    print()
    print(f"{C.BOLD}byte-level GPT chat{C.RESET}")
    print(f"  {n_params/1e6:.1f}M params  |  ctx={ckpt_args['context']}  |  "
          f"d={ckpt_args['d_model']}  L={ckpt_args['n_layers']}")
    print(f"  T={args.temperature}  top_k={args.top_k}  top_p={args.top_p}  "
          f"max_new={args.max_new}")
    print(f"  type {C.BOLD}/help{C.RESET} for commands, {C.BOLD}/exit{C.RESET} to quit")
    print()

    state = {
        "model": model,
        "buf": bytearray(args.prefill.encode("utf-8")),
        "context": ckpt_args["context"],
        "temperature": args.temperature,
        "top_k": args.top_k,
        "top_p": args.top_p,
        "max_new": args.max_new,
    }

    interrupt_flag = [False]
    def on_sigint(_signum, _frame):
        # First Ctrl-C during generation just sets the flag; the loop exits cleanly.
        interrupt_flag[0] = True
    signal.signal(signal.SIGINT, on_sigint)

    while True:
        try:
            prompt = input(f"{C.USER}> {C.RESET}")
        except EOFError:
            print()
            break

        if not prompt.strip():
            continue
        if handle_command(prompt, state):
            continue

        # Append user text to the running buffer, then generate continuation.
        state["buf"].extend(prompt.encode("utf-8"))
        interrupt_flag[0] = False
        try:
            n_new, elapsed = stream_generate(
                model=state["model"],
                prefix_bytes=state["buf"],
                max_new=state["max_new"],
                context=state["context"],
                temperature=state["temperature"],
                top_k=state["top_k"],
                top_p=state["top_p"],
                device=device,
                interrupt_flag=interrupt_flag,
            )
        except KeyboardInterrupt:
            # Second Ctrl-C while generating, or hit during model.forward — exit cleanly.
            sys.stdout.write(C.RESET + "\n")
            n_new, elapsed = 0, 0

        if n_new:
            metamsg(f"[{n_new} bytes, {n_new/elapsed:.0f} B/s, "
                    f"buf={len(state['buf'])}/{state['context']}]")


if __name__ == "__main__":
    main()

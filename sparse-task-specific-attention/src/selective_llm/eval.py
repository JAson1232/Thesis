"""Evaluation: held-out perplexity + lm-evaluation-harness adapter.

Usage on RunPod (after a training run produces a checkpoint):

    pip install -e .[eval]    # adds lm-eval (~heavy install)
    python -m selective_llm.eval \
        --ckpt runs/base_320m/ckpt_050000.pt \
        --tasks hellaswag,arc_easy,arc_challenge,piqa,winogrande \
        --device cuda --batch-size 8

Results are written to runs/<name>/eval/<ckpt-stem>.json.

`lm_eval` is imported lazily so this file is safe to import without it.
The core LL math is in `loglikelihood_from_ids` and is tested directly.
"""

from __future__ import annotations
import argparse
import json
from pathlib import Path
from typing import Optional

import torch
import torch.nn.functional as F

from .config import Config, config_from_dict
from .model import SelectiveLM


# ---------- core scoring ----------

def loglikelihood_from_ids(
    model: SelectiveLM,
    ctx_ids: list[int],
    cont_ids: list[int],
    device: str,
    max_length: int,
) -> tuple[float, bool]:
    """Score one (context, continuation) pair.

    Returns:
        (sum_log_prob, is_greedy):
            sum_log_prob -- total log-prob of `cont_ids` given `ctx_ids`,
            is_greedy    -- True iff every cont token was the argmax under
                            the model. Used by lm-eval for accuracy tasks
                            that want a "greedy-match" signal.

    Left-truncates the context if the total length exceeds `max_length`.
    The continuation is always kept whole.
    """
    if not cont_ids:
        return 0.0, True
    if len(cont_ids) >= max_length:
        # Pathological; trim continuation from the left so it fits.
        cont_ids = cont_ids[-(max_length - 1):]
    keep_ctx = max_length - len(cont_ids)
    if len(ctx_ids) > keep_ctx:
        ctx_ids = ctx_ids[-keep_ctx:]
    input_ids = list(ctx_ids) + list(cont_ids)
    tokens = torch.tensor([input_ids], dtype=torch.long, device=device)
    with torch.no_grad():
        logits, _ = model(tokens)
    n_ctx = len(ctx_ids)
    n_cont = len(cont_ids)
    # logits[t] predicts input_ids[t+1]; we want predictions for cont_ids,
    # which start at index n_ctx. So we slice logits[n_ctx-1 : n_ctx+n_cont-1].
    slice_lo = max(0, n_ctx - 1)
    slice_hi = slice_lo + n_cont
    cont_logits = logits[0, slice_lo:slice_hi]  # (n_cont, vocab)
    log_probs = F.log_softmax(cont_logits.float(), dim=-1)
    targets = torch.tensor(cont_ids, dtype=torch.long, device=device)
    chosen = log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)  # (n_cont,)
    ll = chosen.sum().item()
    greedy = bool((log_probs.argmax(-1) == targets).all().item())
    return ll, greedy


# ---------- lm-eval-harness adapter ----------

def _build_harness_class():
    """Lazily build the LM subclass so importing this module doesn't require lm_eval."""
    from lm_eval.api.model import LM

    class SelectiveLMHarness(LM):
        def __init__(self, model: SelectiveLM, tokenizer, device: str, max_length: int):
            super().__init__()
            self.model = model
            self.tokenizer = tokenizer
            self.device = device
            self.max_length_value = max_length
            self.model.eval()

        @property
        def eot_token_id(self):
            return self.tokenizer.eot

        @property
        def max_length(self):
            return self.max_length_value

        @property
        def max_gen_toks(self):
            return 128

        @property
        def batch_size(self):
            return 1

        @property
        def device_str(self):
            return self.device

        def tok_encode(self, string: str) -> list[int]:
            return self.tokenizer.encode(string)

        def tok_decode(self, tokens: list[int]) -> str:
            return self.tokenizer.decode(tokens)

        def loglikelihood(self, requests):
            out = []
            for req in requests:
                ctx, cont = req.args
                ctx_ids = self.tokenizer.encode(ctx)
                cont_ids = self.tokenizer.encode(cont)
                ll, greedy = loglikelihood_from_ids(
                    self.model, ctx_ids, cont_ids, self.device, self.max_length_value,
                )
                out.append((ll, greedy))
            return out

        def loglikelihood_rolling(self, requests):
            out = []
            for req in requests:
                (s,) = req.args
                ids = self.tokenizer.encode(s)
                # Score every token given previous ones. Score in windows of
                # max_length using empty context for the first window.
                total = 0.0
                start = 0
                while start < len(ids):
                    end = min(start + self.max_length_value, len(ids))
                    ll, _ = loglikelihood_from_ids(
                        self.model, [], ids[start:end], self.device, self.max_length_value,
                    )
                    total += ll
                    start = end
                out.append(total)
            return out

        def generate_until(self, requests):
            raise NotImplementedError("Phase 1 evaluation uses LL-based tasks only.")

    return SelectiveLMHarness


# ---------- entry point ----------

def _load_checkpoint(ckpt_path: Path, device: str) -> tuple[SelectiveLM, Config]:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = config_from_dict(ckpt["config"])
    model = SelectiveLM(cfg).to(device)
    model.load_state_dict(ckpt["model"])
    return model, cfg


def main() -> None:
    p = argparse.ArgumentParser(prog="selective_llm.eval")
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--tasks", default="hellaswag,arc_easy,arc_challenge,piqa,winogrande")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--limit", type=int, default=None, help="Per-task example cap (debug).")
    p.add_argument("--output", type=Path, default=None)
    args = p.parse_args()

    try:
        from lm_eval import evaluator
    except ImportError as e:
        raise SystemExit(
            "lm-eval is not installed. Install with: pip install -e .[eval]"
        ) from e

    model, cfg = _load_checkpoint(args.ckpt, args.device)
    from .data import Tokenizer
    tok = Tokenizer(cfg.data.tokenizer)
    Harness = _build_harness_class()
    harness = Harness(model, tok, args.device, max_length=cfg.model.max_seq_len)

    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    print(f"[eval] ckpt={args.ckpt} tasks={tasks} device={args.device}")
    results = evaluator.simple_evaluate(
        model=harness,
        tasks=tasks,
        limit=args.limit,
        log_samples=False,
        bootstrap_iters=1000,
    )

    out = args.output or (args.ckpt.parent / "eval" / f"{args.ckpt.stem}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2, default=str))
    print(f"[eval] wrote {out}")
    # Pretty-print the headline metrics for the user.
    if "results" in results:
        for task, metrics in results["results"].items():
            print(f"  {task}: {metrics}")


if __name__ == "__main__":
    main()

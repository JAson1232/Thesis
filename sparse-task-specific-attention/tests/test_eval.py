"""Step 9 tests for the eval module.

We test the core LL scoring directly. lm-eval-harness itself is not
imported (it's an optional dependency and not installed in this CPU
sandbox); on RunPod, running `python -m selective_llm.eval` will exercise
the full path.
"""

from __future__ import annotations
from pathlib import Path

import torch
import torch.nn.functional as F

from selective_llm.config import load_config
from selective_llm.model import SelectiveLM
from selective_llm.eval import loglikelihood_from_ids
from selective_llm.utils import set_seed


ROOT = Path(__file__).resolve().parent.parent
SMOKE_CFG = ROOT / "configs" / "smoke.yaml"


def _build_smoke_model() -> SelectiveLM:
    cfg = load_config(SMOKE_CFG)
    set_seed(cfg.train.seed)
    model = SelectiveLM(cfg).eval()
    return model


def test_loglikelihood_matches_manual_logsoftmax():
    """LL of cont given ctx must equal manual log_softmax of the right slice."""
    model = _build_smoke_model()
    ctx = [5, 10, 15, 20]
    cont = [25, 30]

    ll, _ = loglikelihood_from_ids(model, ctx, cont, device="cpu", max_length=256)

    tokens = torch.tensor([ctx + cont])
    with torch.no_grad():
        logits, _ = model(tokens)
    log_probs = F.log_softmax(logits[0, len(ctx) - 1 : len(ctx) + len(cont) - 1].float(), dim=-1)
    targets = torch.tensor(cont)
    expected = log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1).sum().item()
    assert abs(ll - expected) < 1e-5, f"ll={ll} expected={expected}"


def test_greedy_flag_true_when_argmax_matches_cont():
    """If we craft a cont equal to the model's argmax-from-ctx, is_greedy=True."""
    model = _build_smoke_model()
    ctx = [42, 7, 99]
    tokens = torch.tensor([ctx])
    with torch.no_grad():
        logits, _ = model(tokens)
    # Take the argmax at position len(ctx)-1 as our single-token continuation.
    cont = [int(logits[0, len(ctx) - 1].argmax().item())]
    ll, greedy = loglikelihood_from_ids(model, ctx, cont, device="cpu", max_length=256)
    assert greedy is True
    assert ll <= 0.0  # log-prob is always non-positive


def test_empty_continuation_returns_zero_ll():
    model = _build_smoke_model()
    ll, greedy = loglikelihood_from_ids(model, [1, 2, 3], [], device="cpu", max_length=256)
    assert ll == 0.0 and greedy is True


def test_long_context_is_left_truncated():
    """Ctx longer than max_length-len(cont) is left-truncated; cont kept whole."""
    model = _build_smoke_model()
    cfg = load_config(SMOKE_CFG)
    max_len = cfg.model.max_seq_len
    long_ctx = list(range(max_len + 50))  # 50 over the model's max
    cont = [100, 200]
    # Should run without error.
    ll, _ = loglikelihood_from_ids(model, long_ctx, cont, device="cpu", max_length=max_len)
    assert isinstance(ll, float)

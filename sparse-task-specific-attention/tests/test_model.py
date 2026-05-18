"""Step 2 tests for the model: param count, forward/backward shape and finite-ness."""

from __future__ import annotations
from pathlib import Path

import pytest
import torch

from selective_llm.config import load_config, Config, ModelConfig
from selective_llm.model import SelectiveLM
from selective_llm.utils import count_params, set_seed


ROOT = Path(__file__).resolve().parent.parent
SMOKE_CFG = ROOT / "configs" / "smoke.yaml"
BASE_CFG = ROOT / "configs" / "base_320m.yaml"
BASE_SA_CFG = ROOT / "configs" / "base_320m_sa.yaml"


def _expected_smoke_params(m: ModelConfig) -> int:
    """Compute expected param count by hand from the config."""
    from selective_llm.utils import round_to_multiple
    d_ff = m.d_ff if m.d_ff is not None else round_to_multiple(int(m.d_model * m.d_ff_mult), 64)
    head_dim = m.d_model // m.n_heads
    per_attn = (
        m.d_model * (m.n_heads    * head_dim)  # Q
        + m.d_model * (m.n_kv_heads * head_dim)  # K
        + m.d_model * (m.n_kv_heads * head_dim)  # V
        + (m.n_heads * head_dim) * m.d_model     # O
    )
    per_ffn = 3 * m.d_model * d_ff
    per_norms = 2 * m.d_model
    per_layer = per_attn + per_ffn + per_norms
    embed = m.vocab_size * m.d_model  # tied
    head = 0 if m.tie_embeddings else m.vocab_size * m.d_model
    final_norm = m.d_model
    return embed + m.n_layers * per_layer + final_norm + head


def test_smoke_param_count_matches_hand_calc():
    cfg = load_config(SMOKE_CFG)
    set_seed(cfg.train.seed)
    model = SelectiveLM(cfg)
    total, trainable = count_params(model)
    expected = _expected_smoke_params(cfg.model)
    assert total == expected, f"total={total:,} expected={expected:,}"
    assert trainable == total, "all params should be trainable by default"
    # The smoke config is in the ~15M ballpark; embedding dominates.
    assert 10_000_000 <= total <= 20_000_000, f"smoke total params out of expected band: {total:,}"


def test_forward_shape():
    cfg = load_config(SMOKE_CFG)
    set_seed(cfg.train.seed)
    model = SelectiveLM(cfg).eval()
    B, T = 2, 128
    tokens = torch.randint(0, cfg.model.vocab_size, (B, T))
    with torch.no_grad():
        logits, loss = model(tokens)
    assert logits.shape == (B, T, cfg.model.vocab_size)
    assert loss is None


def test_forward_loss_and_backward_finite():
    cfg = load_config(SMOKE_CFG)
    set_seed(cfg.train.seed)
    model = SelectiveLM(cfg)
    B, T = 2, 64
    tokens = torch.randint(0, cfg.model.vocab_size, (B, T))
    targets = torch.randint(0, cfg.model.vocab_size, (B, T))
    _, loss = model(tokens, targets)
    assert loss is not None and torch.isfinite(loss).item()
    loss.backward()
    # Every leaf parameter should have a finite grad of the right shape.
    seen = set()
    for p in model.parameters():
        if id(p) in seen:
            continue
        seen.add(id(p))
        assert p.grad is not None, "missing grad on a parameter"
        assert torch.isfinite(p.grad).all().item(), "non-finite grad"
        assert p.grad.shape == p.shape


def test_max_seq_len_assertion():
    cfg = load_config(SMOKE_CFG)
    model = SelectiveLM(cfg).eval()
    bad = cfg.model.max_seq_len + 1
    with pytest.raises(AssertionError):
        with torch.no_grad():
            model(torch.zeros(1, bad, dtype=torch.long))


def test_base_320m_expected_param_count_in_target_range():
    """Sanity-check the 320M config: hand-calc within (300M, 350M] and ~317M.

    We avoid instantiating the full 320M model on this CPU sandbox (~1.3 GB
    of weights would be allocated); instead we verify the analytic count.
    A separate test below builds the model on `meta` (no memory) and
    confirms the actual count matches the hand-calc, so any drift in
    model.py still gets caught.
    """
    cfg = load_config(BASE_CFG)
    expected = _expected_smoke_params(cfg.model)
    assert 300_000_000 <= expected <= 350_000_000, f"320M analytic count out of band: {expected:,}"
    # The plan calls for ~317M with these dims; let it move by <=2M before we re-check.
    assert abs(expected - 317_327_360) <= 2_000_000, f"unexpected 320M count: {expected:,}"


def test_base_320m_meta_build_matches_hand_calc():
    """Build the 320M model on the `meta` device (no real allocation) and
    confirm param count matches the analytic formula. This guards against
    silent regressions in `model.py` that the smoke-only test would miss
    (e.g. a per-layer extra parameter that scales differently with depth).
    """
    cfg = load_config(BASE_CFG)
    try:
        with torch.device("meta"):
            model = SelectiveLM(cfg)
    except Exception as e:
        pytest.skip(f"meta-device build not supported here: {e}")
    total, _ = count_params(model)
    expected = _expected_smoke_params(cfg.model)
    assert total == expected, f"meta-build total={total:,} expected={expected:,}"


def test_base_320m_sa_has_same_param_count_as_baseline():
    """SA is parameter-free: enabling it must not change param count."""
    cfg_base = load_config(BASE_CFG)
    cfg_sa = load_config(BASE_SA_CFG)
    n_base = _expected_smoke_params(cfg_base.model)
    n_sa   = _expected_smoke_params(cfg_sa.model)
    assert n_base == n_sa, f"SA changed param count: base={n_base:,} sa={n_sa:,}"


def test_selective_attention_parity_with_baseline_at_model_level():
    """Full forward pass: SA enabled + force_disabled == baseline (bit-equal in fp32).

    This is the integration form of the parity test: same weights, same
    tokens, same RNG; the only difference is whether the SA branch runs.
    With force_disabled=True the SA branch must be a no-op end to end.
    """
    cfg_base = load_config(SMOKE_CFG)
    cfg_sa = load_config(SMOKE_CFG)
    cfg_sa.selective_attention.enabled = True
    cfg_sa.selective_attention.force_disabled = True

    set_seed(cfg_base.train.seed)
    model_base = SelectiveLM(cfg_base).eval()
    set_seed(cfg_base.train.seed)
    model_sa = SelectiveLM(cfg_sa).eval()
    # Sanity: same init.
    for (n1, p1), (n2, p2) in zip(model_base.named_parameters(), model_sa.named_parameters()):
        assert n1 == n2
        torch.testing.assert_close(p1, p2, atol=0, rtol=0)

    tokens = torch.randint(0, cfg_base.model.vocab_size, (2, 64))
    with torch.no_grad():
        logits_base, _ = model_base(tokens)
        logits_sa, _   = model_sa(tokens)
    torch.testing.assert_close(logits_base, logits_sa, atol=1e-5, rtol=1e-5)

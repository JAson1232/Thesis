"""Llama-style decoder LM, single file.

Components:
  - RMSNorm (pre-norm)
  - SwiGLU FFN with d_ff rounded to a multiple of 64
  - Rotary positional embedding on Q/K (rotate-half)
  - Grouped-Query Attention via repeat-interleave of K/V heads
  - Tied input/output embeddings (default)
  - No biases anywhere

Attention kernels live in `attention.py`. Selective Attention is a config
toggle (`selective_attention.enabled`) and is added in Step 6.
"""

from __future__ import annotations
import math
from typing import Optional

import torch
from torch import nn, Tensor
import torch.nn.functional as F

from .config import Config, ModelConfig, SelectiveAttentionConfig
from .attention import causal_sdpa, causal_selective
from .utils import round_to_multiple


# ---------- norms / ffn ----------

class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1.0e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: Tensor) -> Tensor:
        dtype = x.dtype
        x32 = x.float()
        x32 = x32 * torch.rsqrt(x32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x32 * self.weight).to(dtype)


class SwiGLU(nn.Module):
    """Llama SwiGLU: down(silu(gate(x)) * up(x))."""

    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.gate = nn.Linear(d_model, d_ff, bias=False)
        self.up   = nn.Linear(d_model, d_ff, bias=False)
        self.down = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        return self.down(F.silu(self.gate(x)) * self.up(x))


# ---------- rope ----------

def build_rope_cache(seq_len: int, head_dim: int, theta: float, device, dtype):
    """Returns (cos, sin) each (seq_len, head_dim/2) for rotate-half RoPE."""
    half = head_dim // 2
    inv_freq = 1.0 / (theta ** (torch.arange(0, half, device=device).float() / half))
    t = torch.arange(seq_len, device=device).float()
    freqs = torch.einsum("i,j->ij", t, inv_freq)  # (T, half)
    return freqs.cos().to(dtype), freqs.sin().to(dtype)


def apply_rope(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    """
    x:   (B, H, T, D)
    cos: (T, D/2)
    sin: (T, D/2)
    Uses the rotate-half scheme: split x into (x1, x2) of size D/2 each,
    return cat([x1*cos - x2*sin, x1*sin + x2*cos], dim=-1).
    """
    T = x.shape[-2]
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    cos_t = cos[:T].unsqueeze(0).unsqueeze(0)
    sin_t = sin[:T].unsqueeze(0).unsqueeze(0)
    rot1 = x1 * cos_t - x2 * sin_t
    rot2 = x1 * sin_t + x2 * cos_t
    return torch.cat([rot1, rot2], dim=-1)


# ---------- attention / block ----------

class Attention(nn.Module):
    def __init__(self, cfg: ModelConfig, sa_cfg: SelectiveAttentionConfig):
        super().__init__()
        assert cfg.d_model % cfg.n_heads == 0
        assert cfg.n_heads % cfg.n_kv_heads == 0
        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads
        self.head_dim = cfg.d_model // cfg.n_heads
        self.n_rep = cfg.n_heads // cfg.n_kv_heads
        self.q_proj = nn.Linear(cfg.d_model, cfg.n_heads    * self.head_dim, bias=False)
        self.k_proj = nn.Linear(cfg.d_model, cfg.n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(cfg.d_model, cfg.n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(cfg.n_heads * self.head_dim, cfg.d_model,    bias=False)
        self.sa_cfg = sa_cfg

    def forward(self, x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
        B, T, _ = x.shape
        q = self.q_proj(x).view(B, T, self.n_heads,    self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)

        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        if self.n_rep > 1:
            k = k.repeat_interleave(self.n_rep, dim=1)
            v = v.repeat_interleave(self.n_rep, dim=1)

        if self.sa_cfg.enabled:
            out = causal_selective(
                q, k, v,
                force_disabled=self.sa_cfg.force_disabled,
                selector_head=self.sa_cfg.selector_head,
            )
        else:
            out = causal_sdpa(q, k, v)

        out = out.transpose(1, 2).contiguous().view(B, T, self.n_heads * self.head_dim)
        return self.o_proj(out)


class TransformerBlock(nn.Module):
    def __init__(self, cfg: ModelConfig, sa_cfg: SelectiveAttentionConfig):
        super().__init__()
        d_ff = cfg.d_ff if cfg.d_ff is not None else round_to_multiple(int(cfg.d_model * cfg.d_ff_mult), 64)
        self.attn_norm = RMSNorm(cfg.d_model, eps=cfg.rmsnorm_eps)
        self.attn = Attention(cfg, sa_cfg)
        self.ffn_norm = RMSNorm(cfg.d_model, eps=cfg.rmsnorm_eps)
        self.ffn = SwiGLU(cfg.d_model, d_ff)

    def forward(self, x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
        x = x + self.attn(self.attn_norm(x), cos, sin)
        x = x + self.ffn(self.ffn_norm(x))
        return x


# ---------- whole model ----------

class SelectiveLM(nn.Module):
    """Llama-style decoder LM. Selective Attention toggled via config."""

    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        m = cfg.model
        sa = cfg.selective_attention

        self.tok_emb = nn.Embedding(m.vocab_size, m.d_model)
        self.layers = nn.ModuleList([TransformerBlock(m, sa) for _ in range(m.n_layers)])
        self.norm = RMSNorm(m.d_model, eps=m.rmsnorm_eps)
        if m.tie_embeddings:
            self.lm_head: Optional[nn.Linear] = None
        else:
            self.lm_head = nn.Linear(m.d_model, m.vocab_size, bias=False)

        cos, sin = build_rope_cache(
            m.max_seq_len, m.d_model // m.n_heads, m.rope_theta,
            device="cpu", dtype=torch.float32,
        )
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        self.apply(self._init_weights)
        # GPT-style scaled init for residual-path output projections.
        scale = m.init_std / math.sqrt(2 * m.n_layers)
        for name, p in self.named_parameters():
            if name.endswith("o_proj.weight") or name.endswith("ffn.down.weight"):
                nn.init.normal_(p, mean=0.0, std=scale)

    def _init_weights(self, module: nn.Module) -> None:
        std = self.cfg.model.init_std
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=std)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=std)

    def forward(self, tokens: Tensor, targets: Optional[Tensor] = None):
        B, T = tokens.shape
        assert T <= self.cfg.model.max_seq_len, f"seq {T} > max_seq_len {self.cfg.model.max_seq_len}"
        x = self.tok_emb(tokens)
        for layer in self.layers:
            x = layer(x, self.rope_cos, self.rope_sin)
        x = self.norm(x)
        if self.lm_head is None:
            logits = x @ self.tok_emb.weight.t()
        else:
            logits = self.lm_head(x)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1),
                ignore_index=-100,
            )
        return logits, loss

"""Typed configuration objects + a YAML loader.

We keep this tiny on purpose: dataclasses for IDE help, YAML for human
editing, no Hydra/OmegaConf magic. Configs live in `configs/`.
"""

from __future__ import annotations
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Optional

import yaml


@dataclass
class ModelConfig:
    vocab_size: int = 50257
    d_model: int = 256
    n_layers: int = 4
    n_heads: int = 8
    n_kv_heads: int = 2
    d_ff_mult: float = 8.0 / 3.0
    d_ff: Optional[int] = None
    max_seq_len: int = 2048
    rope_theta: float = 10000.0
    rmsnorm_eps: float = 1.0e-5
    tie_embeddings: bool = True
    init_std: float = 0.02


@dataclass
class SelectiveAttentionConfig:
    enabled: bool = False
    force_disabled: bool = False
    selector_head: int = 0


@dataclass
class DataConfig:
    dataset: str = "HuggingFaceFW/fineweb-edu"
    dataset_config: str = "sample-10BT"
    tokenizer: str = "gpt2"
    seq_len: int = 1024
    shard_dir: str = "data/shards"
    shard_size_tokens: int = 100_000_000
    num_workers: int = 2


@dataclass
class OptimConfig:
    optimizer: str = "adamw"
    lr: float = 6.0e-4
    beta1: float = 0.9
    beta2: float = 0.95
    eps: float = 1.0e-8
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    warmup_steps: int = 1000
    max_steps: int = 100_000
    min_lr_ratio: float = 0.1


@dataclass
class TrainConfig:
    run_name: str = "smoke"
    seed: int = 42
    batch_size: int = 4
    grad_accum: int = 1
    precision: str = "fp16"
    compile: bool = False
    eval_interval: int = 1000
    log_interval: int = 10
    ckpt_interval: int = 1000
    ckpt_dir: str = "runs"
    val_steps: int = 20
    wandb_project: str = "selective-llm"


@dataclass
class Config:
    model: ModelConfig = field(default_factory=ModelConfig)
    selective_attention: SelectiveAttentionConfig = field(default_factory=SelectiveAttentionConfig)
    data: DataConfig = field(default_factory=DataConfig)
    optim: OptimConfig = field(default_factory=OptimConfig)
    train: TrainConfig = field(default_factory=TrainConfig)


def config_from_dict(d: dict) -> Config:
    return Config(
        model=ModelConfig(**d.get("model", {})),
        selective_attention=SelectiveAttentionConfig(**d.get("selective_attention", {})),
        data=DataConfig(**d.get("data", {})),
        optim=OptimConfig(**d.get("optim", {})),
        train=TrainConfig(**d.get("train", {})),
    )


def load_config(path: str | Path) -> Config:
    with open(path) as f:
        raw = yaml.safe_load(f) or {}
    return config_from_dict(raw)


def config_to_dict(cfg: Config) -> dict:
    return {
        "model": asdict(cfg.model),
        "selective_attention": asdict(cfg.selective_attention),
        "data": asdict(cfg.data),
        "optim": asdict(cfg.optim),
        "train": asdict(cfg.train),
    }

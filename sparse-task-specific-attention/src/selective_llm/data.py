"""FineWeb-Edu data pipeline.

Producer (cached, run once per dataset on the training box):
    python -m selective_llm.data prepare --config configs/base_320m.yaml \
        --tokens 10_000_000_000

  Streams `HuggingFaceFW/fineweb-edu` (sample-10BT by default), tokenizes
  with tiktoken GPT-2 BPE, appends EOT (50256) between documents, and
  writes uint16 `.bin` shards plus a `manifest_<split>.json` index.

Consumer (used by train.py):
    fineweb_iterator(cfg, device) memmaps the shards and yields
    (tokens, targets) batches by sampling fixed-length windows.

Packing convention: documents are concatenated with a single 50256 (EOT)
between them; no special BOS is inserted. The first position of each
packed window is the BOS-anchor that Selective Attention does not mask
(see `docs/selective_attention.md` [INTERP-2]).
"""

from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
from typing import Iterable, Iterator

import numpy as np
import torch
from torch.utils.data import IterableDataset, DataLoader

from .config import Config, load_config


# ---------- tokenizer adapter ----------

class Tokenizer:
    """Thin wrapper around a tiktoken encoding so we can swap later."""

    def __init__(self, name: str = "gpt2"):
        import tiktoken
        self.name = name
        self._enc = tiktoken.get_encoding(name)
        self.eot = self._enc.eot_token
        self.vocab_size = self._enc.n_vocab

    def encode(self, text: str) -> list[int]:
        return self._enc.encode_ordinary(text)

    def decode(self, ids: list[int]) -> str:
        return self._enc.decode(ids)

    def encode_batch(self, texts: list[str]) -> list[list[int]]:
        if not texts:
            return []
        return self._enc.encode_ordinary_batch(texts, num_threads=os.cpu_count() or 1)


# ---------- shard writer (pure, HF-free, tested directly) ----------

UINT16_MAX = 65535


def _ensure_uint16(token_ids: np.ndarray) -> np.ndarray:
    assert int(token_ids.max()) <= UINT16_MAX, f"token id > {UINT16_MAX}"
    return token_ids.astype(np.uint16)


def write_shards_from_token_streams(
    streams: Iterable[list[int]],
    out_dir: Path,
    split: str,
    eot: int,
    shard_size: int,
    target_tokens: int,
    start_shard_idx: int = 0,
    log: bool = True,
) -> list[dict]:
    """Pack token streams + EOT separators into uint16 .bin shards.

    Args:
        streams: iterable of per-document token lists (no EOT inside; we append).
        out_dir: directory for `<split>_NNNN.bin` files.
        split: filename prefix (e.g. "train", "val").
        eot: separator token id (50256 for GPT-2).
        shard_size: tokens per shard.
        target_tokens: stop once this many tokens have been written.
        start_shard_idx: index for the next shard (used when appending).
        log: print per-shard progress lines.
    Returns:
        list of shard metadata dicts: {"path": filename, "tokens": int}
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    buf = np.empty(shard_size, dtype=np.uint32)
    pos = 0
    shards: list[dict] = []
    total = 0
    next_idx = start_shard_idx

    def flush() -> None:
        nonlocal pos, next_idx, total
        if pos == 0:
            return
        path = out_dir / f"{split}_{next_idx:04d}.bin"
        arr = _ensure_uint16(buf[:pos])
        arr.tofile(path)
        shards.append({"path": path.name, "tokens": int(pos)})
        if log:
            print(f"[data] wrote {path.name} ({arr.size:,} tokens, cumulative {total + pos:,})")
        total += pos
        next_idx += 1
        pos = 0

    for ids in streams:
        seq = list(ids) + [eot]
        i = 0
        while i < len(seq):
            space = shard_size - pos
            take = min(space, len(seq) - i)
            buf[pos:pos + take] = seq[i:i + take]
            pos += take
            i += take
            if pos == shard_size:
                flush()
        if total + pos >= target_tokens:
            break

    flush()
    return shards


# ---------- FineWeb-Edu producer (HF wrapper around the pure writer) ----------

def prepare_shards(
    cfg: Config,
    target_tokens: int,
    shard_size: int | None = None,
    out_dir: str | None = None,
    split: str = "train",
    batch_docs: int = 128,
) -> Path:
    """Stream FineWeb-Edu, tokenize, and write shards via the pure writer."""
    from datasets import load_dataset

    shard_size = shard_size or cfg.data.shard_size_tokens
    out = Path(out_dir or cfg.data.shard_dir)
    out.mkdir(parents=True, exist_ok=True)
    manifest_path = out / f"manifest_{split}.json"

    if manifest_path.exists():
        existing = json.loads(manifest_path.read_text())
        if existing.get("total_tokens", 0) >= target_tokens:
            print(f"[data] manifest already has {existing['total_tokens']:,} tokens; nothing to do.")
            return manifest_path
        start_idx = len(existing.get("shards", []))
        prior_shards = existing.get("shards", [])
        prior_tokens = existing.get("total_tokens", 0)
    else:
        start_idx = 0
        prior_shards = []
        prior_tokens = 0

    tok = Tokenizer(cfg.data.tokenizer)
    ds = load_dataset(cfg.data.dataset, name=cfg.data.dataset_config, split=split, streaming=True)

    def streams() -> Iterator[list[int]]:
        batch: list[str] = []
        for ex in ds:
            batch.append(ex["text"])
            if len(batch) >= batch_docs:
                for ids in tok.encode_batch(batch):
                    yield ids
                batch.clear()
        for ids in tok.encode_batch(batch):
            yield ids

    new_shards = write_shards_from_token_streams(
        streams=streams(),
        out_dir=out,
        split=split,
        eot=tok.eot,
        shard_size=shard_size,
        target_tokens=target_tokens - prior_tokens,
        start_shard_idx=start_idx,
    )

    manifest = {
        "dataset": cfg.data.dataset,
        "dataset_config": cfg.data.dataset_config,
        "tokenizer": cfg.data.tokenizer,
        "eot": int(tok.eot),
        "vocab_size": int(tok.vocab_size),
        "shard_size_tokens": int(shard_size),
        "total_tokens": int(prior_tokens + sum(s["tokens"] for s in new_shards)),
        "shards": prior_shards + new_shards,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2))
    print(f"[data] wrote manifest: {manifest['total_tokens']:,} tokens across {len(manifest['shards'])} shards.")
    return manifest_path


# ---------- consumer (PackedShardDataset + DataLoader iterator) ----------

class PackedShardDataset(IterableDataset):
    """Yields random (seq_len, seq_len) (tokens, targets) windows from memmapped shards.

    DDP-aware: each rank reads a strided subset of shards; each DataLoader
    worker within a rank reads a strided subset of *those*. No window is
    yielded by more than one (rank, worker) pair in expectation.
    """

    def __init__(
        self,
        manifest_path: str | Path,
        seq_len: int,
        seed: int = 0,
        rank: int = 0,
        world_size: int = 1,
        windows_per_shard: int | None = None,
    ):
        manifest_path = Path(manifest_path)
        self.manifest = json.loads(manifest_path.read_text())
        self.shard_dir = manifest_path.parent
        self.shards = self.manifest["shards"]
        if not self.shards:
            raise ValueError(f"manifest {manifest_path} has no shards")
        self.seq_len = seq_len
        self.seed = seed
        self.rank = rank
        self.world_size = world_size
        self.windows_per_shard = windows_per_shard  # None -> shard_tokens // seq_len

    def __iter__(self):
        worker_info = torch.utils.data.get_worker_info()
        worker_id = worker_info.id if worker_info else 0
        num_workers = worker_info.num_workers if worker_info else 1

        seed = self.seed + self.rank * 7919 + worker_id * 11
        rng = np.random.default_rng(seed)

        # Indices of shards this (rank, worker) is responsible for.
        rank_shards = list(range(self.rank, len(self.shards), self.world_size))
        my_shards = rank_shards[worker_id::num_workers]

        while True:
            for idx in my_shards:
                meta = self.shards[idx]
                path = self.shard_dir / meta["path"]
                arr = np.memmap(path, dtype=np.uint16, mode="r")
                n_windows = int(arr.size - self.seq_len - 1)
                if n_windows <= 0:
                    continue
                count = self.windows_per_shard or max(1, n_windows // self.seq_len)
                starts = rng.integers(0, n_windows, size=count)
                for s in starts:
                    window = np.asarray(arr[s : s + self.seq_len + 1], dtype=np.int64)
                    tokens = torch.from_numpy(window[:-1].copy())
                    targets = torch.from_numpy(window[1:].copy())
                    yield tokens, targets


def fineweb_iterator(
    cfg: Config,
    device: str,
    rank: int = 0,
    world_size: int = 1,
    split: str = "train",
) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
    """train.py adapter for the FineWeb-Edu data path.

    `rank` and `world_size` are forwarded to PackedShardDataset so each
    DDP rank reads a disjoint stride of shards.
    """
    manifest = Path(cfg.data.shard_dir) / f"manifest_{split}.json"
    if not manifest.exists():
        raise FileNotFoundError(
            f"No FineWeb-Edu shards at {manifest}. "
            f"First run: python -m selective_llm.data prepare --config <yaml> --tokens N"
        )

    ds = PackedShardDataset(
        manifest,
        seq_len=cfg.data.seq_len,
        seed=cfg.train.seed,
        rank=rank,
        world_size=world_size,
    )
    loader = DataLoader(
        ds,
        batch_size=cfg.train.batch_size,
        num_workers=cfg.data.num_workers,
        pin_memory=device.startswith("cuda"),
        drop_last=True,
        persistent_workers=cfg.data.num_workers > 0,
    )
    for batch in loader:
        tokens, targets = batch
        yield (
            tokens.to(device, non_blocking=True),
            targets.to(device, non_blocking=True),
        )


# ---------- CLI ----------

def _cli() -> None:
    p = argparse.ArgumentParser(prog="selective_llm.data")
    sub = p.add_subparsers(dest="cmd", required=True)

    pp = sub.add_parser("prepare", help="Download + tokenize FineWeb-Edu into shards.")
    pp.add_argument("--config", type=Path, required=True)
    pp.add_argument("--tokens", type=int, required=True, help="Target total tokens.")
    pp.add_argument("--split", default="train")

    args = p.parse_args()
    if args.cmd == "prepare":
        cfg = load_config(args.config)
        prepare_shards(cfg, target_tokens=args.tokens, split=args.split)


if __name__ == "__main__":
    _cli()

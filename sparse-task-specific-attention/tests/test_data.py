"""Step 4 tests for the data pipeline.

We deliberately avoid downloading FineWeb-Edu here: the pure shard writer
`write_shards_from_token_streams` is exercised with synthetic streams,
and `PackedShardDataset` is exercised against the resulting on-disk
shards. The HF wrapper (`prepare_shards`) is just a thin adapter on top.
"""

from __future__ import annotations
import json
from pathlib import Path

import numpy as np
import torch

from selective_llm.data import (
    write_shards_from_token_streams,
    PackedShardDataset,
)


def _read_shard(path: Path) -> np.ndarray:
    return np.fromfile(path, dtype=np.uint16)


def test_writer_packs_eot_between_docs(tmp_path: Path):
    streams = [
        [1, 2, 3],
        [4, 5],
        [6, 7, 8, 9],
    ]
    eot = 99
    shards = write_shards_from_token_streams(
        streams=streams,
        out_dir=tmp_path,
        split="train",
        eot=eot,
        shard_size=1024,
        target_tokens=1_000_000,
        log=False,
    )
    assert len(shards) == 1
    arr = _read_shard(tmp_path / shards[0]["path"])
    expected = np.array([1, 2, 3, eot, 4, 5, eot, 6, 7, 8, 9, eot], dtype=np.uint16)
    np.testing.assert_array_equal(arr, expected)


def test_writer_rolls_over_to_next_shard(tmp_path: Path):
    # 4-token shards. Each doc + EOT = 3 tokens.
    streams = [[1, 2], [3, 4], [5, 6]]
    eot = 99
    shards = write_shards_from_token_streams(
        streams=streams,
        out_dir=tmp_path,
        split="train",
        eot=eot,
        shard_size=4,
        target_tokens=1_000_000,
        log=False,
    )
    # 3 docs * 3 tokens = 9 tokens -> shards of 4 + 4 + 1.
    assert [s["tokens"] for s in shards] == [4, 4, 1]
    cat = np.concatenate([_read_shard(tmp_path / s["path"]) for s in shards])
    expected = np.array([1, 2, eot, 3, 4, eot, 5, 6, eot], dtype=np.uint16)
    np.testing.assert_array_equal(cat, expected)


def test_writer_stops_at_target_tokens(tmp_path: Path):
    streams = ([i, i + 1, i + 2] for i in range(0, 10_000, 10))  # 30 tokens per doc + EOT = 31 ea
    eot = 99
    shards = write_shards_from_token_streams(
        streams=streams,
        out_dir=tmp_path,
        split="train",
        eot=eot,
        shard_size=1000,
        target_tokens=500,
        log=False,
    )
    total = sum(s["tokens"] for s in shards)
    assert total >= 500 and total < 500 + 50  # may overshoot by at most one doc-worth


def test_packed_dataset_yields_correct_shifted_targets(tmp_path: Path):
    # Build a deterministic shard: 0,1,2,3,...,999.
    shard_path = tmp_path / "train_0000.bin"
    np.arange(1000, dtype=np.uint16).tofile(shard_path)
    manifest = {
        "dataset": "synthetic",
        "dataset_config": "test",
        "tokenizer": "synthetic",
        "eot": 99,
        "vocab_size": 1000,
        "shard_size_tokens": 1000,
        "total_tokens": 1000,
        "shards": [{"path": "train_0000.bin", "tokens": 1000}],
    }
    manifest_path = tmp_path / "manifest_train.json"
    manifest_path.write_text(json.dumps(manifest))

    ds = PackedShardDataset(manifest_path, seq_len=16, seed=0)
    it = iter(ds)
    seen = 0
    for tokens, targets in it:
        assert tokens.shape == (16,)
        assert targets.shape == (16,)
        # targets are tokens shifted by one position.
        torch.testing.assert_close(targets[:-1], tokens[1:])
        # Every value should be in [0, 1000) since that's our synthetic vocab.
        assert int(tokens.min()) >= 0 and int(tokens.max()) < 1000
        seen += 1
        if seen >= 5:
            break
    assert seen == 5

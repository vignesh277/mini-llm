"""Bounded-memory uint16 packing and reproducible windows over a logical token stream."""

from __future__ import annotations

import hashlib
import json
import random
from bisect import bisect_right
from collections.abc import Iterable, Iterator
from itertools import accumulate
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ..tokenizer.bpe import MiniTokenizer


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_shards(
    docs: Iterable[tuple[str, str]], tokenizer: MiniTokenizer, out_dir: str | Path,
    *, split: str, dataset_name: str, revision: str = "unknown",
    tokens_per_shard: int = 10_000_000,
) -> Path:
    """doc_offsets are shard-local BOS indices. A document may span several files."""
    if tokens_per_shard <= 0 or not split or Path(split).name != split:
        raise ValueError("Expected positive tokens_per_shard and a simple split name")
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    shards = []
    buffer = np.empty(tokens_per_shard, dtype=np.uint16)
    offsets = []
    used = 0

    def flush() -> None:
        path = root / f"{split}_{len(shards):05d}.bin"
        buffer[:used].tofile(path)
        shards.append({"path": path.name, "num_tokens": used, "sha256": _sha256(path),
                       "doc_offsets": offsets})

    for doc_id, text in docs:
        ids = [tokenizer.bos_id, *tokenizer.encode(text, allow_special=False), tokenizer.eos_id]
        # Check Python integers first. Narrowing first could turn -1 or 65536 into valid IDs.
        if min(ids) < 0 or max(ids) >= 65536:
            raise ValueError(f"Document {doc_id!r} contains a token outside uint16 range")
        if max(ids) >= tokenizer.vocab_size:
            raise ValueError(f"Document {doc_id!r} contains an out-of-vocabulary token")
        offsets.append(used)
        start = 0
        while start < len(ids):
            n = min(tokens_per_shard - used, len(ids) - start)
            buffer[used:used + n] = ids[start:start + n]
            used += n
            start += n
            if used == tokens_per_shard:
                flush()
                used, offsets = 0, []
    if used:
        flush()
    if not shards:
        raise ValueError(f"No documents for split {split!r}")
    manifest = {
        "version": 1, "dataset": dataset_name, "revision": revision, "split": split,
        "tokenizer_sha256": tokenizer.fingerprint(), "vocab_size": tokenizer.vocab_size,
        "bos_id": tokenizer.bos_id, "eos_id": tokenizer.eos_id, "dtype": "uint16",
        "total_tokens": sum(s["num_tokens"] for s in shards), "shards": shards,
    }
    path = root / f"manifest_{split}.json"
    path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return path


def verify_manifest(manifest_path: str | Path, *, check_hashes: bool = True) -> dict[str, Any]:
    """Check metadata, sizes, and optionally file content before training."""
    path = Path(manifest_path)
    m = json.loads(path.read_text(encoding="utf-8"))
    required = {"dataset", "revision", "split", "tokenizer_sha256", "vocab_size",
                "bos_id", "eos_id", "total_tokens", "shards"}
    if m.get("version") != 1 or m.get("dtype") != "uint16" or not required <= m.keys():
        raise ValueError("Invalid v1 uint16 manifest")
    bos, eos, vocab = m["bos_id"], m["eos_id"], m["vocab_size"]
    if not (0 <= bos < vocab <= 65536 and 0 <= eos < vocab and bos != eos):
        raise ValueError("Invalid BOS/EOS IDs or vocabulary size")
    total = 0
    expect_bos = True
    for shard in m["shards"]:
        if not {"path", "num_tokens", "sha256", "doc_offsets"} <= shard.keys():
            raise ValueError("Incomplete shard metadata")
        name, n, offsets = shard["path"], shard["num_tokens"], shard["doc_offsets"]
        file = path.parent / name
        if Path(name).name != name or n <= 0 or file.stat().st_size != 2 * n:
            raise ValueError(f"Invalid shard path or size for {name}")
        if offsets != sorted(set(offsets)) or any(i < 0 or i >= n for i in offsets):
            raise ValueError(f"Invalid doc_offsets for {name}")
        if check_hashes:
            if _sha256(file) != shard["sha256"]:
                raise ValueError(f"SHA-256 checksum mismatch for {name}")
            tokens = np.memmap(file, dtype=np.uint16, mode="r")
            starts = tokens == bos
            if tokens.max() >= vocab or np.flatnonzero(starts).tolist() != offsets:
                raise ValueError(f"Invalid vocabulary IDs or doc_offsets in {name}")
            if starts[0] != expect_bos or not np.array_equal(starts[1:], tokens[:-1] == eos):
                raise ValueError(f"Invalid document boundaries in {name}")
            expect_bos = tokens[-1] == eos
        total += n
    if not total or total != m["total_tokens"] or not expect_bos:
        raise ValueError("Invalid total_tokens or missing final EOS")
    return m


class ShardDataset:
    """Uniform random training starts, independent sequential evaluation, no read-ahead."""

    def __init__(self, manifest_path: str | Path, seq_len: int, *, seed: int = 42):
        path = Path(manifest_path)
        self.manifest = verify_manifest(path)
        self.manifest_sha256 = _sha256(path)
        self.seq_len = seq_len
        self.eos_id = self.manifest["eos_id"]
        self.total_tokens = self.manifest["total_tokens"]
        if seq_len <= 0 or self.total_tokens < 2:
            raise ValueError("Need a positive seq_len and at least two tokens")
        self._rng = random.Random(seed)
        self._maps = [np.memmap(path.parent / s["path"], dtype=np.uint16, mode="r")
                      for s in self.manifest["shards"]]
        self._ends = list(accumulate(map(len, self._maps)))

    def _batch(self, starts: list[int]) -> tuple[torch.Tensor, torch.Tensor]:
        # EOS padding also masks the short final evaluation window (the stream ends in EOS).
        rows = np.full((len(starts), self.seq_len + 1), self.eos_id, dtype=np.int64)
        for row, pos in zip(rows, starts):
            copied = 0
            while copied < len(row) and pos < self.total_tokens:
                i = bisect_right(self._ends, pos)
                offset = pos - (self._ends[i - 1] if i else 0)
                n = min(len(row) - copied, self._ends[i] - pos)
                row[copied:copied + n] = self._maps[i][offset:offset + n]
                pos += n
                copied += n
        tokens = torch.from_numpy(rows)
        x, y = tokens[:, :-1], tokens[:, 1:].clone()  # (B, T), shifted by one
        y[x == self.eos_id] = -100
        return x, y

    def next_batch(self, batch_size: int) -> tuple[torch.Tensor, torch.Tensor]:
        if batch_size <= 0 or self.total_tokens <= self.seq_len:
            raise ValueError("Need a positive batch_size and at least seq_len + 1 training tokens")
        return self._batch([self._rng.randrange(self.total_tokens - self.seq_len)
                            for _ in range(batch_size)])

    def iter_sequential_batches(
        self, batch_size: int, max_batches: int | None = None,
    ) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
        """Visit every target once, including the last partial batch."""
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        starts = range(0, self.total_tokens - 1, self.seq_len)
        for i in range(0, len(starts), batch_size):
            if max_batches is not None and i // batch_size >= max_batches:
                break
            yield self._batch(list(starts[i:i + batch_size]))

    def state_dict(self) -> dict[str, Any]:
        return {"rng": self._rng.getstate(), "seq_len": self.seq_len,
                "manifest_sha256": self.manifest_sha256}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if state["manifest_sha256"] != self.manifest_sha256 or state["seq_len"] != self.seq_len:
            raise ValueError("Sampler manifest or sequence length changed")
        self._rng.setstate(state["rng"])

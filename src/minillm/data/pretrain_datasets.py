"""Stream raw documents and hold out validation IDs before fitting BPE or packing tokens."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Iterator
from itertools import islice
from pathlib import Path

DATASET_PRESETS = {
    "common_pile": "common-pile/comma_v0.1_training_dataset",
    "tinystories": "roneneldan/TinyStories",
    "fineweb_edu": "HuggingFaceFW/fineweb-edu",
}


def _local_rows(path: Path, text_column: str) -> Iterator[dict]:
    """One document per UTF-8 line, or one object per JSONL line."""
    with path.open(encoding="utf-8") as source:
        for line in source:
            if line.strip():
                yield json.loads(line) if path.suffix == ".jsonl" else {text_column: line.rstrip("\r\n")}


def iter_documents(
    dataset: str, *, split: str = "train", text_column: str = "text",
    revision: str | None = None, max_docs: int | None = None,
    input_file: str | Path | None = None,
) -> Iterator[tuple[str, str]]:
    """Use upstream IDs when available. A content ID keeps duplicate anonymous rows together."""
    if max_docs is not None and max_docs < 0:
        raise ValueError("max_docs must be nonnegative")
    if input_file is not None:
        rows = _local_rows(Path(input_file), text_column)
    else:
        from datasets import load_dataset

        rows = load_dataset(DATASET_PRESETS.get(dataset, dataset), split=split,
                            revision=revision, streaming=True)

    for row in islice(rows, max_docs):
        text = row[text_column]
        if not isinstance(text, str):
            raise ValueError(f"Expected a string in {text_column!r}")
        doc_id = row.get("id", row.get("doc_id"))
        if doc_id is None:
            doc_id = hashlib.sha256(text.encode("utf-8")).hexdigest()
        yield str(doc_id), text


def is_val_doc(doc_id: str, *, val_fraction: float, seed: int) -> bool:
    """Stable across processes, stream order, and shard sizes."""
    if not 0 <= val_fraction <= 1:
        raise ValueError("val_fraction must be in [0, 1]")
    digest = hashlib.sha256(f"{seed}:{doc_id}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") < val_fraction * (1 << 64)


def split_documents(
    docs: Iterable[tuple[str, str]], *, val_fraction: float = 0.01, seed: int = 42,
) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    """Materialize small splits. Use is_val_doc directly for large streams."""
    train, val = [], []
    for doc in docs:
        held_out = is_val_doc(doc[0], val_fraction=val_fraction, seed=seed)
        (val if held_out else train).append(doc)
    return train, val

"""
SFT conversation builders: OASST tree reconstruction, JSONL loading, and padded chat batches.

Invariants (`AGENTS.md` Stage 6):
  - Train/val splits happen at the conversation-TREE level (one OASST tree never leaks across
    splits, even though several messages/branches share it).
  - Labels come from `tokenizer.encode_chat_with_mask`, so only assistant content tokens and the
    assistant's closing `<|turn_end|>` are supervised; everything else is `-100`.
  - Examples with zero supervised targets after truncation are DROPPED (an all-`-100` batch would
    contribute nothing but could still produce `NaN`/zero-division in token normalization).
  - Each row holds exactly ONE conversation, right-padded; unrelated chats are never packed.
"""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Sequence

import torch
from torch.utils.data import Dataset

from ..config import SFTConfig
from ..tokenizer.chat import IGNORE_INDEX, normalize_role

Conversation = list[dict[str, str]]


# ---------------------------------------------------------------------------
# OASST message-tree reconstruction
# ---------------------------------------------------------------------------


def _keep_message(row: dict[str, Any], lang: str) -> bool:
    if row.get("deleted") is True:
        return False
    if row.get("review_result") is False:  # True / None (unreviewed) are both kept
        return False
    if row.get("lang") != lang:
        return False
    return bool(str(row.get("text") or "").strip())


def _child_sort_key(row: dict[str, Any]) -> tuple[bool, float, str]:
    """Best child first: rank 0 < rank 1 < ... < unranked (None); ties broken by message_id."""
    rank = row.get("rank")
    return (rank is None, float(rank) if rank is not None else 0.0, str(row["message_id"]))


def _trim_to_assistant_end(path: list[dict[str, Any]]) -> Conversation | None:
    """Map roles, enforce user/assistant alternation, and end on a non-empty assistant reply."""
    messages: Conversation = []
    for row in path:
        role = normalize_role(str(row["role"]))
        expected = "user" if len(messages) % 2 == 0 else "assistant"
        if role != expected:
            break
        messages.append({"role": role, "content": str(row["text"])})
    while messages and messages[-1]["role"] != "assistant":
        messages.pop()
    return messages or None


def reconstruct_oasst_conversations(
    rows: Iterable[dict[str, Any]],
    *,
    lang: str = "en",
    only_top_rank: bool = True,
) -> list[tuple[str, Conversation]]:
    """
    Rebuild alternating user/assistant conversations from flat OASST message rows.

    Returns `(message_tree_id, messages)` pairs so callers can split strictly by tree.

    - Deduplicates by `message_id` (first occurrence wins; OASST2 contains OASST1 messages).
    - Drops `deleted == True`, `review_result == False`, wrong `lang`, and empty-text messages
      (a dropped message prunes its whole subtree because walks start from the root).
    - `only_top_rank=True`: one conversation per tree, walking root -> best child at each level
      (`rank == 0`; unranked/single children are the fallback).
      `only_top_rank=False`: one conversation per root-to-leaf branch (all ranked alternatives).
    """
    by_id: dict[str, dict[str, Any]] = {}
    for row in rows:
        msg_id = str(row["message_id"])
        if msg_id in by_id:
            continue
        if _keep_message(row, lang):
            by_id[msg_id] = row

    children: dict[str, list[dict[str, Any]]] = defaultdict(list)
    roots: list[dict[str, Any]] = []
    for row in by_id.values():
        parent = row.get("parent_id")
        if parent is None:
            roots.append(row)
        elif str(parent) in by_id:
            children[str(parent)].append(row)
    for kids in children.values():
        kids.sort(key=_child_sort_key)
    roots.sort(key=lambda r: (str(r.get("message_tree_id") or r["message_id"]), str(r["message_id"])))

    out: list[tuple[str, Conversation]] = []
    for root in roots:
        tree_id = str(root.get("message_tree_id") or root["message_id"])
        if only_top_rank:
            path = [root]
            while children.get(str(path[-1]["message_id"])):
                path.append(children[str(path[-1]["message_id"])][0])
            paths = [path]
        else:
            paths = []
            stack: list[list[dict[str, Any]]] = [[root]]
            while stack:
                path = stack.pop()
                kids = children.get(str(path[-1]["message_id"]), [])
                if not kids:
                    paths.append(path)
                for kid in reversed(kids):  # reversed so best-ranked branch is emitted first
                    stack.append(path + [kid])

        seen: set[tuple[tuple[str, str], ...]] = set()
        for path in paths:
            convo = _trim_to_assistant_end(path)
            if convo is None:
                continue
            key = tuple((m["role"], m["content"]) for m in convo)
            if key not in seen:  # branches that trim to the same prefix are emitted once
                seen.add(key)
                out.append((tree_id, convo))
    return out


# ---------------------------------------------------------------------------
# JSONL loading & deterministic splitting
# ---------------------------------------------------------------------------


def load_jsonl_conversations(path: str | Path) -> list[tuple[str, Conversation]]:
    """
    Load `{"messages": [{"role": ..., "content": ...}, ...], "id": optional}` lines.

    Conversation IDs default to `"<filename>:<line_number>"` so splits stay deterministic.
    """
    p = Path(path)
    out: list[tuple[str, Conversation]] = []
    with p.open("r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, start=1):
            if not line.strip():
                continue
            record = json.loads(line)
            raw = record.get("messages")
            if not isinstance(raw, list) or not raw:
                raise ValueError(f"{p}:{line_no}: expected a non-empty 'messages' list")
            messages = [
                {"role": normalize_role(str(m["role"])), "content": str(m["content"])} for m in raw
            ]
            if not any(m["role"] == "assistant" and m["content"].strip() for m in messages):
                raise ValueError(f"{p}:{line_no}: conversation has no non-empty assistant reply")
            convo_id = str(record.get("id") or f"{p.name}:{line_no}")
            out.append((convo_id, messages))
    return out


def hash_is_val(key: str, val_fraction: float, seed: int = 0) -> bool:
    """Deterministic, order-independent split: SHA-256(seed:key) mapped to [0, 1)."""
    digest = hashlib.sha256(f"{seed}:{key}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") / 2**64 < val_fraction


def load_sft_splits(sft_cfg: SFTConfig) -> tuple[list[Conversation], list[Conversation]]:
    """
    Load train/val conversations for SFT.

    - HF OASST datasets: rows from all configured datasets are merged and deduplicated by
      `message_id`; a tree is assigned to VALIDATION if any of its rows comes from an HF
      `validation` split (val wins, preventing leakage when OASST1 & OASST2 disagree).
      Datasets without a validation split fall back to a hashed tree-level split.
    - `extra_jsonl`: split by hashed conversation ID with `val_fraction`.
    - `max_examples`: deterministic cap on train (val is capped at ~10% of that).
    """
    from datasets import load_dataset  # Deferred so tests/smoke runs never touch the network.

    rows: list[dict[str, Any]] = []
    val_trees: set[str] = set()
    upstream_split_trees: set[str] = set()
    for name in sft_cfg.dataset_names:
        ds = load_dataset(name)
        ds_has_val = "validation" in ds
        for split_name in ds:
            for row in ds[split_name]:
                rows.append(row)
                tree_id = str(row.get("message_tree_id") or row["message_id"])
                if split_name == "validation":
                    val_trees.add(tree_id)
                if ds_has_val:
                    upstream_split_trees.add(tree_id)

    train: list[Conversation] = []
    val: list[Conversation] = []
    for tree_id, convo in reconstruct_oasst_conversations(rows, lang=sft_cfg.lang):
        if tree_id in val_trees:
            is_val = True  # Upstream validation split always takes precedence (prevents leakage).
        elif tree_id in upstream_split_trees:
            is_val = False
        else:
            is_val = hash_is_val(tree_id, sft_cfg.val_fraction, sft_cfg.seed)
        (val if is_val else train).append(convo)

    if sft_cfg.extra_jsonl:
        for convo_id, convo in load_jsonl_conversations(sft_cfg.extra_jsonl):
            is_val = hash_is_val(convo_id, sft_cfg.val_fraction, sft_cfg.seed)
            (val if is_val else train).append(convo)

    if sft_cfg.max_examples is not None:
        train = train[: sft_cfg.max_examples]
        val = val[: max(1, sft_cfg.max_examples // 10)]
    return train, val


# ---------------------------------------------------------------------------
# Tokenized dataset & right-padded collation
# ---------------------------------------------------------------------------


class SFTDataset(Dataset):
    """One conversation per example as shifted `(input_ids, targets)` lists (no packing)."""

    def __init__(
        self,
        conversations: Sequence[Conversation],
        tokenizer: Any,
        max_seq_len: int,
    ) -> None:
        self.examples: list[tuple[list[int], list[int]]] = []
        self.num_dropped = 0
        for messages in conversations:
            input_ids, targets = tokenizer.encode_chat_with_mask(messages, max_seq_len)
            if not any(t != IGNORE_INDEX for t in targets):
                # Truncation removed every assistant token -> nothing to learn from this row.
                self.num_dropped += 1
                continue
            self.examples.append((input_ids, targets))

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> tuple[list[int], list[int]]:
        return self.examples[idx]

    @property
    def num_target_tokens(self) -> int:
        return sum(sum(1 for t in tgt if t != IGNORE_INDEX) for _, tgt in self.examples)


def collate_sft_batch(
    batch: Sequence[tuple[list[int], list[int]]],
    pad_id: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Right-pad a list of `(input_ids, targets)` to the longest row.

    Returns `input_ids (B, T_max)` padded with `pad_id` and `targets (B, T_max)` padded with
    `-100`. Right padding keeps every real token at its true RoPE position; causal attention
    means pads can never influence earlier (real) positions.
    """
    if not batch:
        raise ValueError("collate_sft_batch received an empty batch")
    t_max = max(len(ids) for ids, _ in batch)
    input_ids = torch.full((len(batch), t_max), pad_id, dtype=torch.long)
    targets = torch.full((len(batch), t_max), IGNORE_INDEX, dtype=torch.long)
    for row, (ids, tgt) in enumerate(batch):
        if len(ids) != len(tgt):
            raise ValueError(f"Row {row}: input_ids ({len(ids)}) and targets ({len(tgt)}) differ")
        input_ids[row, : len(ids)] = torch.tensor(ids, dtype=torch.long)
        targets[row, : len(tgt)] = torch.tensor(tgt, dtype=torch.long)
    return input_ids, targets

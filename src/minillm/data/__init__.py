"""Pretraining corpora, uint16 shards, and OASST/JSONL SFT dataset builders."""

from .pretrain_datasets import DATASET_PRESETS, is_val_doc, iter_documents, split_documents
from .sft_datasets import (
    SFTDataset,
    collate_sft_batch,
    hash_is_val,
    load_jsonl_conversations,
    load_sft_splits,
    reconstruct_oasst_conversations,
)
from .shards import ShardDataset, verify_manifest, write_shards

__all__ = [
    "DATASET_PRESETS",
    "iter_documents",
    "is_val_doc",
    "split_documents",
    "write_shards",
    "verify_manifest",
    "ShardDataset",
    "reconstruct_oasst_conversations",
    "load_jsonl_conversations",
    "hash_is_val",
    "load_sft_splits",
    "SFTDataset",
    "collate_sft_batch",
]

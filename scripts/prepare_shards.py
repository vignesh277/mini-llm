"""
Stream a dataset -> deterministic doc-level train/val split -> uint16 shards + manifests -> verify.

The val split is decided per document ID BEFORE tokenizing/sharding, using the same
`is_val_doc(doc_id, val_fraction, seed)` rule as `train_tokenizer.py`.

Examples:
    python scripts/prepare_shards.py --dataset tinystories --tokenizer data/tok8k.json \
        --out-dir data/shards_tinystories --max-docs 500000
    python scripts/prepare_shards.py --dataset common_pile --tokenizer data/tok32k.json \
        --out-dir /content/shards --max-docs 2000000 --tokens-per-shard 50000000
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path
from typing import Iterator

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from minillm.data.pretrain_datasets import DATASET_PRESETS, is_val_doc, iter_documents  # noqa: E402
from minillm.data.shards import verify_manifest, write_shards  # noqa: E402
from minillm.tokenizer import MiniTokenizer  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", default="tinystories", help=f"preset {sorted(DATASET_PRESETS)} or HF id")
    p.add_argument("--input-file", default=None)
    p.add_argument("--text-column", default="text")
    p.add_argument("--split", default="train", help="upstream split to stream")
    p.add_argument("--revision", default=None)
    p.add_argument("--max-docs", type=int, default=None)
    p.add_argument("--tokenizer", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--val-fraction", type=float, default=0.01)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--tokens-per-shard", type=int, default=10_000_000)
    args = p.parse_args()

    tok = MiniTokenizer.load(args.tokenizer)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    name = DATASET_PRESETS.get(args.dataset, args.dataset) if not args.input_file else str(args.input_file)
    revision = args.revision or "unknown"

    # Single streaming pass: train docs go straight to shards; the small val split is buffered.
    val_docs: list[tuple[str, str]] = []

    def train_docs() -> Iterator[tuple[str, str]]:
        for doc_id, text in iter_documents(args.dataset, split=args.split, text_column=args.text_column,
                                           revision=args.revision, max_docs=args.max_docs,
                                           input_file=args.input_file):
            if is_val_doc(doc_id, val_fraction=args.val_fraction, seed=args.seed):
                val_docs.append((doc_id, text))
            else:
                yield doc_id, text

    manifests = {
        "train": write_shards(train_docs(), tok, out, split="train", dataset_name=name,
                              revision=revision, tokens_per_shard=args.tokens_per_shard),
    }
    manifests["val"] = write_shards(val_docs, tok, out, split="val", dataset_name=name,
                                    revision=revision, tokens_per_shard=args.tokens_per_shard)

    tok_dest = out / "tokenizer.json"
    if Path(args.tokenizer).resolve() != tok_dest.resolve():
        shutil.copyfile(args.tokenizer, tok_dest)  # pretrain.py defaults to <data_dir>/tokenizer.json

    for split, path in manifests.items():
        m = verify_manifest(path, check_hashes=True)
        print(f"{split:5s}: {m['total_tokens']:>14,} tokens in {len(m['shards'])} shard(s) -> {path} (verified)")
    print(f"tokenizer sha256 {tok.fingerprint()} | copied to {tok_dest}")


if __name__ == "__main__":
    main()

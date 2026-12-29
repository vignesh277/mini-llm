"""
Train the byte-level BPE tokenizer on TRAIN documents only, then prove fast-vs-educational parity.

Examples:
    python scripts/train_tokenizer.py --dataset tinystories --vocab-size 8192 --out data/tok8k.json
    python scripts/train_tokenizer.py --dataset common_pile --vocab-size 32768 --max-docs 300000 \
        --out data/tok32k.json
    python scripts/train_tokenizer.py --input-file my_corpus.txt --vocab-size 4096 --out data/tok.json
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from minillm.data.pretrain_datasets import DATASET_PRESETS, is_val_doc, iter_documents  # noqa: E402
from minillm.tokenizer import EducationalBPE, MiniTokenizer  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", default="tinystories", help=f"preset {sorted(DATASET_PRESETS)} or HF id")
    p.add_argument("--input-file", default=None, help="local .txt (one doc per line) or .jsonl instead of HF")
    p.add_argument("--text-column", default="text")
    p.add_argument("--split", default="train")
    p.add_argument("--revision", default=None)
    p.add_argument("--max-docs", type=int, default=200_000)
    p.add_argument("--val-fraction", type=float, default=0.01, help="held-out docs excluded from BPE fit")
    p.add_argument("--seed", type=int, default=42, help="must match prepare_shards.py for the same split")
    p.add_argument("--vocab-size", type=int, default=8192)
    p.add_argument("--min-frequency", type=int, default=2)
    p.add_argument("--parity-docs", type=int, default=200, help="docs checked for fast==educational IDs")
    p.add_argument("--out", required=True, help="output tokenizer.json path")
    args = p.parse_args()

    docs = iter_documents(args.dataset, split=args.split, text_column=args.text_column,
                          revision=args.revision, max_docs=args.max_docs, input_file=args.input_file)
    train_texts: list[str] = []
    held_out: list[str] = []
    for doc_id, text in docs:
        is_val = is_val_doc(doc_id, val_fraction=args.val_fraction, seed=args.seed)
        (held_out if is_val else train_texts).append(text)
    print(f"Docs: {len(train_texts):,} train (fit BPE) | {len(held_out):,} held out (never seen by BPE)")

    t0 = time.perf_counter()
    tok = MiniTokenizer.train_from_iterator(train_texts, vocab_size=args.vocab_size,
                                            min_frequency=args.min_frequency, show_progress=True)
    print(f"Trained vocab={tok.vocab_size:,} in {time.perf_counter() - t0:.1f}s")
    out = tok.save(args.out)

    # Parity & round-trip on held-out docs (falls back to train docs for tiny corpora).
    check = (held_out or train_texts)[: args.parity_docs]
    edu = EducationalBPE.from_fast_tokenizer(tok)
    for i, text in enumerate(check):
        text = text[:2000]  # keep the pure-Python check fast
        fast_ids = tok.encode(text)
        if edu.encode(text) != fast_ids:
            raise SystemExit(f"PARITY FAILURE on doc {i}: fast and educational encoders disagree")
        if tok.decode(fast_ids) != text:
            raise SystemExit(f"ROUND-TRIP FAILURE on doc {i}")
    print(f"Parity OK: fast == educational IDs and lossless round-trip on {len(check)} docs")
    print(f"Chars/token on checked docs: {tok.chars_per_token([t[:2000] for t in check]):.3f}")
    print(f"Saved {out} | sha256 {tok.fingerprint()}")


if __name__ == "__main__":
    main()

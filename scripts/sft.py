"""
Supervised fine-tuning on OASST (and/or a custom JSONL task) with assistant-only loss.

Examples:
    python scripts/sft.py --smoke                                         # <60s CPU, synthetic chats
    python scripts/sft.py --base-checkpoint checkpoints/pretrain/latest.pt \
        --tokenizer data/shards/tokenizer.json --datasets OpenAssistant/oasst2 --epochs 2
    python scripts/sft.py --base-checkpoint ckpt.pt --tokenizer tok.json --extra-jsonl my_task.jsonl \
        --drive-dir /content/drive/MyDrive/mini-llm/sft
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from minillm.config import SFTConfig  # noqa: E402
from minillm.training.sft import run_sft  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--base-checkpoint", default=None)
    p.add_argument("--tokenizer", dest="tokenizer_path", default=None)
    p.add_argument("--out-dir", default=None)
    p.add_argument("--drive-dir", default=None)
    p.add_argument("--datasets", dest="dataset_names", nargs="+", default=None,
                   help="HF OASST datasets, e.g. OpenAssistant/oasst2 OpenAssistant/oasst1")
    p.add_argument("--extra-jsonl", default=None, help='JSONL of {"messages": [...], "id": optional}')
    p.add_argument("--lang", default=None)
    p.add_argument("--max-examples", type=int, default=None)
    p.add_argument("--val-fraction", type=float, default=None)
    p.add_argument("--max-seq-len", type=int, default=None)
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--max-steps", type=int, default=None)
    p.add_argument("--micro-batch-size", type=int, default=None)
    p.add_argument("--grad-accum-steps", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--warmup-ratio", type=float, default=None)
    p.add_argument("--weight-decay", type=float, default=None)
    p.add_argument("--grad-clip", type=float, default=None)
    p.add_argument("--dtype", choices=["bfloat16", "float16", "float32"], default=None)
    p.add_argument("--eval-interval", type=int, default=None)
    p.add_argument("--ckpt-interval", type=int, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--device", default=None)
    args = p.parse_args()

    fields = {k: v for k, v in vars(args).items() if v is not None and k not in ("device", "smoke")}
    if args.smoke:
        fields.setdefault("out_dir", "checkpoints/sft_smoke")
        fields.setdefault("lr", 3e-3)
        fields.setdefault("micro_batch_size", 8)
        fields.setdefault("grad_accum_steps", 2)
    cfg = SFTConfig(smoke=args.smoke, **fields)

    result = run_sft(cfg, device=args.device)
    final_step = max(result["samples"])
    summary = {k: v for k, v in result.items() if k not in ("history", "samples")}
    print(json.dumps(summary, indent=2, default=str))
    print("\nBase (step 0) vs SFT (final) greedy replies:")
    for prompt, base_reply in result["samples"][0].items():
        print(f"- {prompt}\n    base: {base_reply!r}\n    sft:  {result['samples'][final_step][prompt]!r}")
    samples_path = Path(cfg.out_dir) / "sft_samples.json"
    samples_path.write_text(json.dumps(result["samples"], indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nSaved samples -> {samples_path}")


if __name__ == "__main__":
    main()

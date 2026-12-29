"""
Resumable MiniLlama pretraining (WSD schedule, AdamW or Muon+AdamW).

Examples:
    python scripts/pretrain.py --smoke                                   # <60s CPU, synthetic data
    python scripts/pretrain.py --preset 30m --data-dir data/shards_tinystories --max-steps 3000
    python scripts/pretrain.py --preset 125m --data-dir /content/shards --out-dir /content/ckpt \
        --drive-dir /content/drive/MyDrive/mini-llm/ckpt --optimizer muon --compile
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from minillm.config import MODEL_PRESETS, TrainConfig, get_model_preset  # noqa: E402
from minillm.training.pretrain import run_pretrain  # noqa: E402

# Tiny CPU defaults applied with --smoke (explicit flags still win).
SMOKE_DEFAULTS = dict(max_steps=30, warmup_steps=3, decay_fraction=0.2, seq_len=64, micro_batch_size=4,
                      grad_accum_steps=1, dtype="float32", eval_interval=10, eval_batches=2,
                      ckpt_interval=15, log_interval=5, peak_lr=3e-3)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--preset", choices=sorted(MODEL_PRESETS), default=None, help="default: tiny if --smoke else 125m")
    p.add_argument("--vocab-size", type=int, default=None, help="override preset vocab (>= tokenizer vocab)")
    p.add_argument("--data-dir", default=None)
    p.add_argument("--out-dir", default=None)
    p.add_argument("--drive-dir", default=None, help="durable Google Drive checkpoint copy")
    p.add_argument("--tokenizer", dest="tokenizer_path", default=None, help="default: <data-dir>/tokenizer.json")
    p.add_argument("--optimizer", choices=["adamw", "muon"], default=None)
    p.add_argument("--max-steps", type=int, default=None)
    p.add_argument("--warmup-steps", type=int, default=None)
    p.add_argument("--decay-fraction", type=float, default=None, help="WSD: final fraction of steps in cooldown")
    p.add_argument("--peak-lr", type=float, default=None)
    p.add_argument("--min-lr", type=float, default=None)
    p.add_argument("--muon-lr", type=float, default=None)
    p.add_argument("--weight-decay", type=float, default=None)
    p.add_argument("--grad-clip", type=float, default=None)
    p.add_argument("--micro-batch-size", type=int, default=None)
    p.add_argument("--grad-accum-steps", type=int, default=None)
    p.add_argument("--seq-len", type=int, default=None)
    p.add_argument("--dtype", choices=["bfloat16", "float16", "float32"], default=None)
    p.add_argument("--compile", dest="compile_model", action="store_true", default=None)
    p.add_argument("--no-doc-mask", dest="use_doc_mask", action="store_false", default=None)
    p.add_argument("--eval-interval", type=int, default=None)
    p.add_argument("--eval-batches", type=int, default=None)
    p.add_argument("--ckpt-interval", type=int, default=None)
    p.add_argument("--log-interval", type=int, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--no-resume", dest="resume", action="store_false", default=None)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--device", default=None)
    args = p.parse_args()

    preset = args.preset or ("tiny" if args.smoke else "125m")
    model_cfg = get_model_preset(preset, **({"vocab_size": args.vocab_size} if args.vocab_size else {}))

    fields = {k: v for k, v in vars(args).items()
              if v is not None and k not in ("preset", "vocab_size", "device", "smoke")}
    cfg_kwargs = dict(SMOKE_DEFAULTS) if args.smoke else {}
    if args.smoke:
        cfg_kwargs["out_dir"] = "checkpoints/pretrain_smoke"
    cfg_kwargs.update(fields)
    train_cfg = TrainConfig(smoke=args.smoke, **cfg_kwargs)

    print(f"Model preset {preset}: {model_cfg.estimate_num_params():,} params | "
          f"tokens/step {train_cfg.tokens_per_step:,} | optimizer {train_cfg.optimizer}")
    result = run_pretrain(model_cfg, train_cfg, device=args.device)
    print(json.dumps(result, indent=2, default=str))


if __name__ == "__main__":
    main()

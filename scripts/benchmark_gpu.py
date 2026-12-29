"""
End-to-end training throughput & tokens/CU pilot for a model preset (Colab L4 / A100 / G4).

`tokens/CU` = training_tokens / (end_to_end_hours * CU_per_hour), INCLUDING model init and
`torch.compile` warmup. Read the current CU/hour for your runtime from Colab's resource panel and
pass it via `--cu-per-hour` (we do not hardcode prices). Log real results in
`research/MEASUREMENTS.md`.

Examples:
    python scripts/benchmark_gpu.py --preset tiny --steps 3 --warmup-steps 1     # CPU smoke
    python scripts/benchmark_gpu.py --preset 125m --micro-batch-sizes 8 16 32 --compile \
        --cu-per-hour <from Colab> --target-tokens 2.5e9
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch  # noqa: E402

from minillm.config import MODEL_PRESETS, get_model_preset  # noqa: E402
from minillm.inference.eval import benchmark_throughput  # noqa: E402


def _fmt(value: float | None, spec: str) -> str:
    return "-" if value is None else format(value, spec)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--preset", choices=sorted(MODEL_PRESETS), default="125m")
    p.add_argument("--seq-len", type=int, default=None, help="default: preset max_seq_len")
    p.add_argument("--micro-batch-sizes", type=int, nargs="+", default=[8])
    p.add_argument("--steps", type=int, default=20)
    p.add_argument("--warmup-steps", type=int, default=5)
    p.add_argument("--dtype", choices=["bfloat16", "float16", "float32"], default="bfloat16")
    p.add_argument("--compile", action="store_true")
    p.add_argument("--no-doc-mask", action="store_true")
    p.add_argument("--cu-per-hour", type=float, default=None)
    p.add_argument("--target-tokens", type=float, default=None, help="(est.) CU needed for this many tokens")
    p.add_argument("--device", default=None)
    p.add_argument("--json-out", default=None)
    args = p.parse_args()

    cfg = get_model_preset(args.preset)
    seq_len = args.seq_len or cfg.max_seq_len
    results = []
    for mbs in args.micro_batch_sizes:
        try:
            res = benchmark_throughput(cfg, seq_len=seq_len, micro_batch_size=mbs, steps=args.steps,
                                       warmup_steps=args.warmup_steps, dtype=args.dtype,
                                       compile_model=args.compile, use_doc_mask=not args.no_doc_mask,
                                       cu_per_hour=args.cu_per_hour, device=args.device)
        except torch.cuda.OutOfMemoryError:
            print(f"micro_batch_size={mbs}: CUDA OOM, skipping")
            torch.cuda.empty_cache()
            continue
        results.append(res)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if not results:
        raise SystemExit("No successful benchmark runs")
    first = results[0]
    print(f"\npreset={args.preset} params={first['num_params']:,} seq_len={seq_len} device={first['device']} "
          f"gpu={first['gpu_name']} dtype={first['dtype_used']} compile={args.compile} torch={first['torch_version']}")
    header = f"{'mbs':>5} {'tok/s':>11} {'step ms':>9} {'peak MiB':>9} {'total s':>8} {'tok/CU':>13} {'steady tok/CU (est.)':>21}"
    print(header)
    print("-" * len(header))
    for r in results:
        print(f"{r['micro_batch_size']:>5} {r['tokens_per_sec']:>11,.0f} {r['step_time_ms']:>9.1f} "
              f"{_fmt(r['peak_vram_mb'], '9,.0f'):>9} {r['total_sec']:>8.1f} "
              f"{_fmt(r['tokens_per_cu'], '13,.0f'):>13} {_fmt(r['steady_tokens_per_cu_est'], '21,.0f'):>21}")
    if args.target_tokens and args.cu_per_hour:
        best = max(results, key=lambda r: r["tokens_per_sec"])
        cu = args.target_tokens / best["steady_tokens_per_cu_est"]
        hours = args.target_tokens / best["tokens_per_sec"] / 3600
        print(f"\n(est.) {args.target_tokens:,.0f} tokens at mbs={best['micro_batch_size']}: "
              f"~{hours:.3g} h, ~{cu:.3g} CU steady-state (add setup, eval & checkpoint overhead)")
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
        print(f"Saved {args.json_out}")


if __name__ == "__main__":
    main()

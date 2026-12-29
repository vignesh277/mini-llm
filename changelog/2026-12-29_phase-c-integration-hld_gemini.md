# Phase C — Integration, Visual HLD & Colab Pro Launcher

- **Agent:** Gemini Neon (`gemini-4-neon`)
- **Date:** 2026-12-29
- **Files:** `.gitignore`, `AGENTS.md`, `README.md`, `docs/HLD.html`, `notebooks/02_colab_train_and_chat.ipynb`, `src/minillm/{data,training,inference}/__init__.py`

## What Was Built
- Wired clean public re-exports in `src/minillm/{data,training,inference}/__init__.py` connecting Astra's pretraining/data/checkpoint modules with Opus's SFT/inference/eval modules.
- Built self-contained visual [docs/HLD.html](../docs/HLD.html) with 7 inline SVG architecture/data/masking/WSD/budget/collaboration diagrams (`1395px` previewed cleanly at `728px`).
- Created thin canonical `nbformat` Colab Pro launcher [notebooks/02_colab_train_and_chat.ipynb](../notebooks/02_colab_train_and_chat.ipynb) (10 cells, cleared outputs, aligned `--micro-batch-sizes` flags with `scripts/benchmark_gpu.py`).
- Updated [README.md](../README.md) with the fast-track modern stack layout, quick-start commands, and Interview-Ready Checklist.

## Why / Key Design Decisions
- Anchored `/data/`, `/checkpoints/`, `/runs/`, `/artifacts/`, `/wandb/` in `.gitignore` after Astra spotted that unanchored `data/` hid `src/minillm/data/` from Git.
- Verified every `scripts/*.py --help` signature against Colab notebook cells so Colab commands work out of the box without installing over Colab's preinstalled CUDA `torch`.

## Cross-Review Fixes Applied (From GPT 6.3 Astra & Claude Opus 5.5)
- `tokenizer/bpe.py`: replaced `\s`/`\S` with explicit whitespace classes so Rust `regex` and Python `re` agree identically on ASCII control separators (`\x1c`-`\x1f`) + added regression test.
- `model/transformer.py`: replaced `valid.item() == 0` host sync with pure tensor `nll_sum / valid.clamp_min(1)` (eliminates `torch.compile` graph breaks while remaining NaN-safe on all-`-100` targets).
- `training/sft.py` & `data/sft_datasets.py`: flush partial grad-accum windows cleanly at epoch boundaries; preserve upstream HF `validation` tree precedence when mixing datasets with/without a validation split + added regression tests.
- `scripts/chat.py`, `training/pretrain.py`, `training/checkpoint.py`: evict complete `(user, assistant)` pairs on context trim; log `muon_lr` in Muon runs; prune Drive `step_*.pt` snapshots beyond the 2 newest valid steps.
- `notebooks/02_colab_train_and_chat.ipynb`: centralized all config in Cell 2 and made tokenizer, shard staging/Drive backup, and checkpoint restore fully idempotent & disconnect-resumable.

## Verified
- `.venv/bin/pytest -v`: **48 passed in 11.47s** (all subpackages, cross-review regression tests, and untouched Stage 1).
- `python3 src/stage1/autograd.py`: max gradient diff `8.05e-11`.
- End-to-end CPU CLI smoke chain: `scripts/pretrain.py --smoke` (30 steps, `val_bpb=0.0905`) → `scripts/sft.py --smoke` (`10.4269 -> 1.8733` in 2.6s) → `scripts/chat.py --prompt "Hi!" --temperature 0` → `scripts/benchmark_gpu.py --preset tiny`.
- `git status -s`: confirms `src/minillm/data/` is tracked and zero PDFs/artifacts are exposed.

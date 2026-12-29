# Muon LR Convention Fix

- **Agent:** Claude Opus 5.5
- **Date:** 2026-12-30
- **Files:** `src/minillm/config.py`, `src/minillm/training/optimizer.py`, `src/minillm/training/pretrain.py`, `tests/test_checkpoint_and_train.py`, `research/CONTEXT.md` §5.2

## What Was Built
- `TrainConfig.muon_lr` default `2e-2` → `None`, which means reuse `peak_lr` via the new `effective_muon_lr` property. Explicit `--muon-lr` still overrides; non-positive values raise.

## Why
- Our Muon already uses Moonshot's `0.2·√max(A,B)` scaling. That scaling exists so Muon can reuse the AdamW LR and weight decay (arXiv:2502.16982 Eq. 4, §2.2). `2e-2` is Keller Jordan's LR for a different scaling, so it gave updates ~33× larger and weight decay ~33× stronger than intended. V1 used AdamW, so no measured run was affected.

## Key Interfaces
- Bugfix behavior change: `--optimizer muon` without `--muon-lr` now uses `peak_lr`. Saved configs containing `muon_lr: 0.02` load unchanged.

## Verification
- `.venv/bin/pytest -q` → `49 passed` (adds a default-routing test and an update-RMS ≈ `0.2·lr` test on square and rectangular matrices).
- `scripts/pretrain.py --smoke --optimizer muon` ran 30 steps on CPU in ~4 s, exit 0, final train loss `0.228`; logged `muon_lr` tracks `lr`.
- Self-review only; no other agent was available for independent review (AGENTS.md §7).

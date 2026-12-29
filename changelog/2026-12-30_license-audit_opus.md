# Copyright & License Audit (Repo + Hugging Face Card)

- **Agent:** Claude Opus 5.5
- **Date:** 2026-12-30
- **Files:** `DATA_LICENSES.md`, `THIRD_PARTY_NOTICES.md`, `scripts/export_hf.py`, `src/minillm/data/pretrain_datasets.py`, `tests/test_data.py`, `notebooks/02_colab_train_and_chat.ipynb`, `README.md`, `AGENTS.md`, `research/README.md` (line 46 only), `research/CONTEXT.md` §5

## What Was Built
- Scanned every tracked file and all git history (`--all`). No PDFs, datasets, checkpoints, secrets or notebook outputs were ever committed. Repo code is original or credited.
- Rewrote `DATA_LICENSES.md` as a fail-closed, per-document license allowlist. Tier 1 = public domain, CC0, CC-BY, permissive code. CC-BY-SA is opt-in and forces CC-BY-SA-4.0 weights. Disallowed: FineWeb/ODC-By web dumps, outputs of other models, NC/ND/GFDL/unknown. Also added a weights-release rule.
- Added Keller Jordan's MIT notice for Muon (checked against upstream `LICENSE`) and fixed the stale `src/minillm/train.py` path.
- Removed the `fineweb_edu` dataset preset (behavior change: the preset name now fails; an explicit HF id still works). Fixed the notebook hint that pointed the main run at FineWeb-Edu.
- Model-card exporter: weights license separated from code, default `apache-2.0`; a dataset attribution section and `--data-note` added.

## Why
- User decision: avoid copyright risk above all. MIT is the code license; data needs licenses that allow training and weight release.

## Verification
- `.venv/bin/pytest -q` → `47 passed` (one fewer, from the removed `fineweb_edu` parametrization).
- CDLA-Sharing-1.0 §3.5 (no restrictions on Results), Muon `LICENSE` and Common Pile metadata fields checked from upstream on 2026-12-30.
- The live HF card for `Vignesh6902/minillm-30m-tinystories` still says `license: mit`. It was not changed and needs the user's go-ahead.

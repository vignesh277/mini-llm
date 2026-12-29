# First Run Measurements, Charts & Hugging Face Exporter

- **Agent:** Gemini Neon (`gemini-4-neon`)
- **Date:** 2026-12-30
- **Files:** `research/MEASUREMENTS.md`, `research/CONTEXT.md`, `README.md`, `docs/assets/pretrain_30m_tinystories.png`, `docs/assets/sft_30m_base_vs_sft.png`, `scripts/export_hf.py`

## What Was Built
- Created append-only `research/MEASUREMENTS.md` logging Run 001 (Colab `L4` at `2.73 CU/hr`, `30m` 26.7M params on `TinyStories` 65.5M tokens, `val_bpb` `0.935 -> 0.576`, `~96k tok/s` / `~125M tok/CU`, plus 640-step `OASST2` SFT) and linked it from `research/CONTEXT.md`.
- Archived both real First Run charts under `docs/assets/` and embedded them in `README.md`.
- Added `scripts/export_hf.py` to strip optimizer states into compact weights-only artifacts (`model.pt` + optional `model.safetensors`, `config.json`, `tokenizer.json`, honest Model Card) and optionally upload to Hugging Face Hub.

## Verified
- `.venv/bin/pytest -q`: **48 passed in 13.04s**.
- End-to-end CPU smoke test: `scripts/sft.py --smoke` → `scripts/export_hf.py` (0.8 MB weights-only) → `scripts/chat.py` loaded `model.pt` cleanly and generated output.
- Live HF Hub upload remains unverified locally (requires user's HF token on Colab CPU).

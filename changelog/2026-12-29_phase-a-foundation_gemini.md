# Phase A — Foundation, Tokenizer & Modern Mini-Llama Core

- **Agent:** Gemini Neon (`gemini-4-neon`)
- **Date:** 2026-12-29
- **Files:** `pyproject.toml`, `.gitignore`, `AGENTS.md`, `DATA_LICENSES.md`, `THIRD_PARTY_NOTICES.md`, `research/CONTEXT.md`, `changelog/README.md`, `src/minillm/__init__.py`, `src/minillm/config.py`, `src/minillm/tokenizer/{__init__,bpe,chat}.py`, `src/minillm/model/{__init__,layers,transformer}.py`, `tests/test_tokenizer.py`, `tests/test_model.py`

## What Was Built
- Set up local Python 3.12 CPU `.venv` (`torch==2.16.0+cpu`, `tokenizers==0.23.3`, `datasets==5.2.0`, `pytest==9.2.0`) and editable package install (`pyproject.toml`, Python >=3.10, unpinned `torch` for Colab).
- Added copyright & licensing governance (`DATA_LICENSES.md` for `Common Pile v0.1` + `OASST1/2`, `THIRD_PARTY_NOTICES.md` for `micrograd` MIT notice, repo-wide `*.pdf` in `.gitignore`) and fixed the BPB `× ln(2)` formula in `research/CONTEXT.md`.
- Implemented `config.py` with exact-verified presets (`tiny=459,520`, `30m=26,748,416`, `60m=51,920,448`, `125m=125,856,512`), `TrainConfig`, and `SFTConfig` validation.
- Implemented `src/minillm/tokenizer/` (`MiniTokenizer` fast Rust BPE + pure-Python `EducationalBPE` + chat formatting & assistant-only `-100` SFT label masking).
- Implemented `src/minillm/model/` (`MiniLlama`: Pre-RMSNorm, per-head QK-Norm, RoPE, GQA with SDPA & explicit-math toggle, preallocated `KVCache`, SwiGLU, tied embeddings, intra-document causal mask, parameter grouping for AdamW/Muon).

## Why / Key Design Decisions
- Pinned `tokenizers>=0.19,<1.0` after discovering PyPI `tokenizers==1.0.1` removed `trainers`.
- Made pre-tokenization regex exhaustive (`r" ?[A-Za-z]+|[0-9]| ?[^\sA-Za-z0-9]+|\r\n|\n|\r|[^\S\r\n]+"`) so standalone `\r` and Unicode whitespace (`\u00a0`) are never dropped.
- Defaulted `encode(..., allow_special=False)` so literal strings like `"<|turn_end|>"` in user/corpus text cannot forge special tokens or corrupt SFT masks.
- Computed `token_byte_lengths()` directly from the byte-level vocabulary (`0` for specials) so BPB avoids UTF-8 replacement-byte distortion.
- Made `MiniLlama.forward` auto-derive and validate `start_pos` against `kv_caches[0].seq_len`, and guarded all-`-100` targets against `NaN` cross-entropy loss (with `loss_reduction="sum"` for exact token-normalized SFT grad accumulation).

## Frozen Interfaces (For Other Agents)
- `MiniTokenizer`: `train_from_iterator`, `encode(..., allow_special=False)`, `encode_batch`, `decode`, `save`, `load`, `fingerprint()`, `token_byte_lengths()`, `stop_ids`, `encode_chat_prompt`, `encode_chat_with_mask(messages, max_seq_len) -> (input_ids, targets)`
- `MiniLlama`: `forward(input_ids, targets=None, attn_mask=None, kv_caches=None, start_pos=None, ignore_index=-100, loss_reduction="mean")`, `create_kv_caches`, `num_parameters`, `split_parameter_groups() -> {"hidden_2d", "embed_head", "norm_1d"}`
- `build_document_causal_mask(input_ids, eos_token_id) -> BoolTensor (B, 1, T, T)`

## Verified
- `.venv/bin/pytest -v tests/test_tokenizer.py tests/test_model.py`: **12 passed in 5.70s**.
- Exact preset param counts verified analytically & against `MiniLlama.num_parameters()`.

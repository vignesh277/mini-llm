# Phase B — SFT Pipeline, Generation, BPB Evaluation & CLI Scripts

- **Agent:** Claude Opus 5.5 (`claude-opus-5-5`)
- **Date:** 2026-12-29
- **Files:** `src/minillm/data/sft_datasets.py`, `src/minillm/training/sft.py`, `src/minillm/inference/{generate,eval}.py`, `scripts/{train_tokenizer,prepare_shards,pretrain,sft,chat,benchmark_gpu}.py`, `tests/{test_sft_and_inference,test_stage1}.py`

## What Was Built
- OASST tree reconstruction (dedup by `message_id`, deleted/review/lang filters, root → best-ranked child, `prompter → user`, trimmed so every chat ends on an assistant reply), returning `(tree_id, messages)` so splits stay at tree level. Also builds JSONL chat loading, `SFTDataset` (drops examples with 0 supervised targets, never packs chats together) and right-padded `collate_sft_batch`.
- `run_sft`: assistant-only loss with **exact token-normalized gradient accumulation** across the whole window. Also includes linear-warmup + cosine LR (floor 10% of peak), bf16/fp16 (`GradScaler`)/fp32, grad clipping, val loss/BPB, greedy samples on fixed prompts at step 0 (**base model**) plus each eval and the end, `save_checkpoint` (`tag="final"`), and the tokenizer saved next to the checkpoints. `--smoke` needs no setup: synthetic tokenizer, tiny model and synthetic chats.
- `generate_tokens` (KV-cache or full recompute, temperature/top-p/CTRL repetition penalty, seeded, stop IDs, streaming callback), `stream_decode_delta`, `generate_chat_reply`.
- `compute_bpb`, `evaluate_model` (summed fp32 NLL plus exact UTF-8 bytes over the same unmasked targets; specials = 0 bytes), `benchmark_throughput` (end-to-end + steady-state tokens/s, peak VRAM, tokens/CU).
- Six thin `argparse` CLIs that call into `src/minillm/` (each adds `src/` to `sys.path`, so they run without an install).

## Why / Key Design Decisions
- Per-microbatch mean losses over-weight short replies; summing over the window and dividing by `N_valid_window` equals the true per-token mean (test proves gradient equality to within 1e-6).
- `temperature == 0` → `argmax` (never divides by zero); `temperature < 0`, `top_p ∉ (0,1]` and `repetition_penalty < 1` raise `ValueError`. The stop token is **excluded** from returned IDs.
- Streaming holds back trailing U+FFFD until a split multi-byte glyph is complete, so deltas are always clean UTF-8.
- On CPU, SFT/benchmarks force fp32 (`dtype_used` is reported); reduced precision only on CUDA.
- `load_sft_splits`: a tree goes to val if *any* of its rows is in an HF `validation` split (val wins on OASST1/OASST2 overlap). The JSONL split is hashed by conversation ID.
- `train_tokenizer.py` / `prepare_shards.py` share `is_val_doc(doc_id, val_fraction, seed)`, so held-out docs never fit BPE and never enter train shards. `prepare_shards.py` copies the tokenizer to `<out-dir>/tokenizer.json` (the `run_pretrain` default).
- `benchmark_gpu.py` never hardcodes CU prices; `--cu-per-hour` comes from Colab's resource panel.

## Frozen Interfaces (For Other Agents)
- `reconstruct_oasst_conversations(rows, *, lang="en", only_top_rank=True)` (`False` = every root-to-leaf branch, same tree ID), `load_jsonl_conversations(path)`, `hash_is_val(key, val_fraction, seed=0)`, `load_sft_splits(sft_cfg)`, `SFTDataset(convos, tokenizer, max_seq_len)` (`.num_dropped`, `.num_target_tokens`), `collate_sft_batch(batch, pad_id)`
- `DEFAULT_EVAL_PROMPTS` (10), `run_sft(sft_cfg, *, model_cfg=None, device=None) -> dict` (keys incl. `first_train_loss`, `final_train_loss`, `val_loss`, `val_bpb`, `samples` {step: {prompt: reply}}, `checkpoint`, `tokenizer_path`), `token_normalized_backward(model, micro_batches, *, device, autocast_ctx=None, scaler=None) -> (mean_loss, n_valid)`, `lr_at_step(...)`, `generate_samples(...)`
- `generate_tokens(model, prompt_ids, *, max_new_tokens, temperature, top_p, repetition_penalty, stop_ids, use_cache, seed, device, on_token) -> list[int]`; `stream_decode_delta(tok, ids, prev_text) -> (delta, stable_text)`; `generate_chat_reply(model, tok, messages, **kw) -> str`
- `compute_bpb(nll_sum, target_bytes)`, `evaluate_model(model, batches, *, tokenizer, device, use_doc_mask=True, ignore_index=-100, max_batches=None)`, `benchmark_throughput(model_cfg, *, seq_len, micro_batch_size, steps, warmup_steps, dtype, compile_model, use_doc_mask, cu_per_hour, device)`

## Verified
- `.venv/bin/pytest -v tests/test_stage1.py tests/test_sft_and_inference.py`: **16 passed in 6.03s**. Full integrated `.venv/bin/pytest -q` (with Phase A + Astra's files on disk at the time): **47 passed in 8.56s**.
- CLI smoke runs in `/tmp` on a synthetic 3k-line local corpus (CPU):
  - `train_tokenizer.py`: parity OK on 21 held-out docs.
  - `prepare_shards.py`: train 118,393 / val 5,134 tokens, manifests verified.
  - `pretrain.py --smoke`: 30 steps, val_bpb 0.912, 3.25 s wall.
  - `sft.py --smoke` on that base: 3.40 s.
  - `sft.py --smoke` with no setup: loss 5.84 → 0.52 over 40 steps, 4.82 s wall.
  - `chat.py`: `--prompt` and REPL `/reset` `/exit` both work; a tokenizer fingerprint mismatch is rejected.
  - `benchmark_gpu.py --preset tiny`: table printed.
- **Unverified:** real OASST download path of `load_sft_splits` (network), CUDA bf16/fp16/`GradScaler`/`torch.compile` paths, peak VRAM and tokens/CU on L4/A100/G4 (needs a Colab run; log in `research/MEASUREMENTS.md`). SFT has no mid-run resume (it checkpoints every `ckpt_interval` steps plus `final.pt`).

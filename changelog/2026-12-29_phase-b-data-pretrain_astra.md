# Phase B — Pretraining data, checkpoints and WSD

- **Agent** GPT 6.3 Astra
- **Date** 2026-12-29
- **Files** `src/minillm/data/{pretrain_datasets,shards}.py`, `src/minillm/training/{checkpoint,optimizer,pretrain}.py`, `tests/{test_data,test_checkpoint_and_train}.py`

## What Was Built

- Streaming Hugging Face presets, local TXT/JSONL input, document holdout, packed uint16 shards and checksum verification.
- Replayable training windows, sequential validation, WSD, AdamW or Muon plus AdamW, and resumable single-device pretraining.
- Versioned local checkpoints with RNG and sampler state, verified Drive copies and a reusable model loader.

## Why / Key Design Decisions

- Hashing the seed and document ID keeps tokenizer fitting and sharding splits consistent regardless of iteration order.
- Check IDs before narrowing. Read across file boundaries and mask targets after EOS, including padding at the validation tail.
- Divide accumulated NLL by the full update's supervised target count. The shared evaluator computes BPB from summed NLL and exact target bytes.
- Muon uses Nesterov momentum, quintic Newton–Schulz, decoupled decay and [Moonshot's matrix scaling](https://arxiv.org/abs/2502.16982).
- Store NumPy RNG keys as integers for restricted loading. Verify the Drive temporary file before updating pointers and keep prior versions.

## Frozen Interfaces (For Other Agents)

- `iter_documents`, `is_val_doc`, `split_documents`, `write_shards`, `verify_manifest`, `ShardDataset`. V1 `doc_offsets` are shard-local BOS positions.
- `save_checkpoint`, `find_latest_checkpoint`, `load_checkpoint`, `load_model_from_checkpoint`. V1 stores weights under `model` and publishes `latest.pt` and `latest.json`.
- `WSDSchedule(max_steps, warmup_steps, decay_steps, peak_lr, min_lr)` uses update numbers 1 through max_steps. The checkpoint stores completed steps separately.
- `run_pretrain(model_cfg, train_cfg, device=...)` returns final metrics and checkpoint, tokenizer and JSONL paths. Smoke data lives under `out_dir/smoke_data`.

## Verified

- `.venv/bin/pytest -v tests/test_data.py tests/test_checkpoint_and_train.py` — **19 passed in 5.16s**. CPU dropout + Muon replay matched every batch, parameter and optimizer tensor exactly. A truncated Drive copy preserved the previous checkpoint.
- `.venv/bin/pytest -q` — **47 passed in 9.09s**. Dedicated self-review covered shard transitions, exact BPB, scheduler boundaries and publication order.
- `.venv/bin/python scripts/pretrain.py --smoke --out-dir /tmp/tmprulyhaed/smoke` completed within the CPU gate. Local text → tokenizer → shards → Muon CLI training also passed using temporary fixtures.
- Live HF streaming, Drive FUSE, CUDA, compilation and target-scale training remain unverified. The integration owner must ensure Git includes `src/minillm/data/` despite the broad `data/` ignore rule.

# Mini-LLM Measurements & Benchmark Ledger (Append-Only)

> Real observed runs only. Never overwrite past entries; append corrections or follow-up runs with full provenance (`AGENTS.md` §6).

---

## Run 001 — First Run Rehearsal (`30m` Mini-Llama on TinyStories + OASST2 SFT)

- **Date:** 2026-12-29
- **Git SHA:** `8a018c9`
- **Hardware:** Google Colab Pro `NVIDIA L4` (`22.5 GB` VRAM, `53.0 GB` System RAM, `235.7 GB` ephemeral SSD), live burn rate **`2.73 CU/hr`**
- **Software:** Colab preinstalled Python `3.13` + CUDA PyTorch, `tokenizers>=0.19,<1.0`
- **Precision & Compilation:** `bfloat16` autocast + `torch.compile` (pretraining); `bfloat16` (SFT)
- **Model Config (`30m` preset):** `26,748,416` unique params (`8` layers, `d_model=512`, `8` Q heads / `2` KV heads, `head_dim=64`, SwiGLU `d_ff=1408`, Pre-RMSNorm + QK-Norm, RoPE `theta=10000`, tied embeddings, `vocab_size=8192`, `max_seq_len=1024`)

### 1. Tokenizer & Shards (`roneneldan/TinyStories`)
- **Commands:**
  - `python3 scripts/train_tokenizer.py --dataset tinystories --max-docs 50000 --vocab-size 8192 --out <DRIVE>/tokenizer_tinystories_8192.json`
  - `python3 scripts/prepare_shards.py --dataset tinystories --tokenizer <DRIVE>/tokenizer_tinystories_8192.json --out-dir /content/mini_llm_data/shards_tinystories_8192 --max-docs 200000 --val-fraction 0.01`
- **Observed:**
  - Tokenizer SHA-256 prefix: `dec0d5a92b58089f70967bf4073a3db077e4de1a8b3ad02ac0559a1e168f1870`
  - Held-out validation split: `428,139` tokens in 1 `uint16` shard

### 2. Pretraining (WSD, `AdamW`, `2,000` steps = `65,536,000` tokens)
- **Command:**
  ```bash
  python3 scripts/pretrain.py --preset 30m --data-dir <SHARD_LOCAL> --tokenizer <TOK_PATH> \
    --out-dir /content/checkpoints/pretrain_30m --drive-dir <PRETRAIN_DRIVE> \
    --optimizer adamw --max-steps 2000 --micro-batch-size 8 --grad-accum-steps 4 --compile
  ```
- **Observed Metrics:**
  - Peak VRAM: `~3.0 / 22.5 GB`
  - Step-0 loss: `~9.01` (matches theoretical `ln(8192) = 9.0109`)
  - Validation BPB trajectory (exact `summed_val_NLL / (UTF8_target_bytes * ln(2))`):
    - `8.2M` tok (step 250): `0.935`
    - `16.4M` tok (step 500): `0.766` (`val_loss = 2.1588`)
    - `24.6M` tok (step 750): `0.701`
    - `32.8M` tok (step 1000): `0.666`
    - `41.0M` tok (step 1250): `0.643` (`val_loss = 1.8124`)
    - `49.2M` tok (step 1500): `0.628`
    - `57.3M` tok (step 1750, inside 20% WSD cooldown): `0.604`
    - `65.5M` tok (step 2000, final): **`0.576`**
  - Training loss at step 1820: `1.5278` (`grad_norm = 0.402`, zero divergence/spikes throughout run)
  - Cumulative throughput: `95,034 tok/s` at step 1820 (~`96k tok/s` by step 2000)
  - Observed compute efficiency on `L4` (`2.73 CU/hr`): **`~125M tokens/CU`** (~`0.5–0.8 CU` for full 2,000-step pretraining including Drive checkpoints)
  - Chart: [`docs/assets/pretrain_30m_tinystories.png`](../docs/assets/pretrain_30m_tinystories.png)

### 3. Chat SFT (`OpenAssistant/oasst2`, 2 epochs = `640` steps)
- **Command:**
  ```bash
  python3 scripts/sft.py --base-checkpoint <PRETRAIN_DRIVE>/latest.pt --tokenizer <TOK_PATH> \
    --out-dir /content/checkpoints/sft_30m --drive-dir <SFT_DRIVE> --epochs 2 --lr 3e-4
  ```
- **Observed Metrics:**
  - Step 200 eval: `val_loss = 3.2106`, `val_bpb = 1.529`
  - Step 300: `train_loss = 3.1196`, `grad_norm = 1.097`
  - Completed `640 / 640` steps (`final.pt` = `307 MB` including optimizer state; `~53 MB` weights-only `bf16`)
  - Qualitative shift (greedy `temperature = 0`): Base model continued prompts as grammatical TinyStories narratives; SFT flipped cleanly into assistant question-answering format while honestly exposing pretraining-corpus factual limits (no world knowledge in TinyStories) and greedy repetition loops (mitigated by `temperature=0.7, top_p=0.9, repetition_penalty=1.1–1.2`).
  - Comparison card: [`docs/assets/sft_30m_base_vs_sft.png`](../docs/assets/sft_30m_base_vs_sft.png)

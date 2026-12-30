# Mini-LLM Project Research Context (Distilled from All 37 Papers: 2015 → Nov 2026)

> **Purpose:** This is the engineering & learning knowledge base distilled from reading every PDF in [`research/`](./README.md) (`01` through `30`, plus the seven `v2_*` supplement papers; the V2 design review is §5). Future sessions for **Stages 2–6** and **Beyond Stage 6** should use this file as the architectural, training, and hyperparameter reference for our **1M–125M Colab Pro (200 CU)** Mini-LLM build.
>
> **Status of these notes:** They are **starting hypotheses taken from papers, not results we have measured.** Most of the cited numbers come from models trained with far more data and compute than ours. Real observed runs are logged in [`MEASUREMENTS.md`](./MEASUREMENTS.md) — when experiments disagree with a paper hypothesis here, trust the measurement.

---

## 0. Project Goal & Realistic Expectations

- **Goal:** Learn how an LLM works by building every part by hand, well enough to explain each design choice in an interview and to state truthfully that we built and trained an LLM from scratch. A weak final model is acceptable; a model we cannot explain is not.
- **Scale gap:** Our Stage 5 budget is **~2.5B tokens**. SmolLM2-135M (`19`), the closest published model, was trained on **2T tokens** — about 800× more. Expect fluent text and a chat model that stays roughly on topic but is frequently wrong on facts and reasoning.
- **Consequence for every stage:** Prefer the simple, well-understood option over the clever one. Recipes built for large, strong base models (e.g. LIMA's 1,000-example fine-tune on a 65B model, `15`) do **not** transfer to 125M unchanged.
- **Compute figures are estimates.** The CU numbers in the stage headings have not been measured. Stage 4 must record tokens/second so the Stage 5 budget is based on a real number.

---

## 1. The Big Picture: How 11 Years of LLM Research Converged

Across all 30 papers (`2015–2026`), one remarkable takeaway stands out for building a Mini-LLM:

1. **The core engine stabilized in 2017–2023:** Almost every frontier model in 2025–2026 (Llama 3, SmolLM2, Gemma 3/4, Qwen3, Olmo 3) still uses the *same* decoder-only Transformer core: **Byte-Level BPE** (`01`, `04`), **Scaled Dot-Product Attention** (`02`), **Pre-RMSNorm** (`04`, `05`, `10`), **SwiGLU** (`06`, `10`), **RoPE** (`07`, `10`), **GQA** (`09`, `16`), **FlashAttention/SDPA** (`08`), and **AdamW** (`03`).
2. **2024–2025 unlocked small-model superpowers:** **Data quality + overtraining** (`11` TinyStories, `13` FineWeb-Edu, `19` SmolLM2-135M), **QK-Norm** for rock-solid `bf16` training (`20` Gemma 3, `21` Qwen3, `28` Gemma 4), **Warmup-Stable-Decay (WSD)** LR schedules (`19`), **Bits-Per-Byte (BPB)** evaluation (`23`), and **critic-free RL / distillation** (`18` DeepSeek-R1).
3. **2026 pushes beyond standard residuals, dense attention & fixed sizes:** **Attention Residuals** (`26`), **mHC** (`24`), **Mamba-3** (`27`), **Gemma 4 KV sharing** (`28`), **Matryoshka nested suites** (`29`), and **MemOnce** compressed memory (`30`).

---

## 2. Actionable Stage-by-Stage Engineering Blueprint

Every design choice below is grounded directly in our 30 papers and tailored to **1M–125M parameters on a single Colab GPU (T4 / L4 / A100)**.

### Stage 2 — BPE Tokenizer from Scratch (CPU, ~0 CU)
*Grounded in: `01` BPE, `04` GPT-2, `10` LLaMA, `11` TinyStories, `16` Llama 3, `17` DeepSeek-V3, `19` SmolLM2, `20` Gemma 3*

- **Byte-level base vocab (256 UTF-8 bytes):** Start from raw UTF-8 bytes (`04`), never raw Unicode characters (`01`), so any text/emoji/code encodes with **zero `<UNK>` tokens**.
- **Pre-tokenization rules:**
  - Block merges across character categories (letters / punctuation / numbers) with clean space handling (`04`) so `"dog."` and `"dog!"` don't waste vocab slots.
  - **Split digits individually** (`10`, `20`) and preserve whitespace so arithmetic isn't mangled into arbitrary multi-digit tokens.
  - Avoid merging punctuation with newlines (`17` DeepSeek-V3 noted this creates prompt-boundary artifacts).
- **Right-size the vocabulary for small models:**
  - Do **NOT** copy Llama 3's 128K (`16`) or Gemma 3/4's 256K (`20`, `28` — 256K vocab eats **302M parameters** in embeddings alone!).
  - **Stage 3–4 (TinyStories, ~1M–50M):** Use **`vocab_size = 4,096 – 10,000`** (`11` TinyStories used 10K).
  - **Stage 5 (FineWeb-Edu, ~125M):** Use **`vocab_size = 16,384 – 32,768`** (`30` used 32K for 400M; keeps embedding params compact while maintaining good compression).
- **Speed & diagnostics:** Train on a word/chunk frequency dictionary with incremental pair-count updates (`01` Sec. 3.2), verify lossless round-trip `decode(encode(text)) == text`, and track **characters-per-token compression** (`16`: Llama 2 = `3.17`, Llama 3 = `3.94`).
- **The from-scratch tokenizer is for learning; a fast one does the heavy lifting:**
  - A pure-Python BPE encoder is fine for Tiny Shakespeare and TinyStories samples, but far too slow for the Stage 5 corpus (2.5B tokens is roughly 10 GB of text).
  - Train the same byte-level BPE with a fast library (e.g. Hugging Face `tokenizers`) and **check that both produce identical token IDs** on a test text. That check is the proof our implementation is correct.
  - Use the fast tokenizer to encode the Stage 4 and Stage 5 datasets.

---

### Stage 3A — From Lookup Table to Neural Net: MLP Character LM (CPU, ~0 CU)
*Not from the 30 papers — this is the missing step between Stage 1's bigram table and attention (in the spirit of Karpathy's `makemore` MLP lesson).*

- **Why this step exists:** Stage 1's model is a single lookup table with a context of one character. Attention makes little sense until we have seen embeddings, a hidden layer, and a context longer than one token.
- **What to build:** Embed each of the last `N` characters (e.g. `N = 3–8`, embedding dim `10–32`), concatenate, pass through one or two hidden layers (`tanh` or `relu`), and predict the next character.
  - Train a tiny version with our own `Value` autograd (it already has `tanh` and `relu`, so far unused), then the real version in PyTorch.
- **Concepts to nail here, because every later stage assumes them:**
  - **Train / validation split** and what a gap between the two losses means (overfitting).
  - **Weight initialization:** check that step-0 loss is near `ln(vocab_size)`; see what a bad init does to it.
  - **Why this design hits a wall:** parameters grow with context length and each position is treated separately — the motivation for attention in Stage 3B.

---

### Stage 3B — Self-Attention & Baby GPT (~1–5M params, Colab T4, ~1–2 CU)
*Grounded in: `02` Transformer, `03` AdamW, `04` GPT-2, `11` TinyStories*

- **Decoder-only Pre-Norm layout:** Put `LayerNorm` at the **input** of Attention and MLP sub-blocks + one final `LayerNorm` before the LM head (`04`). Never skip normalization (`05`: unnormalized Transformers completely fail to converge).
- **Explicit causal attention for learning:** Compute `softmax(Q K^T / sqrt(d_k) + causal_mask) @ V` explicitly in Stage 3 so we can visualize attention weights before switching to fused SDPA in Stage 4 (`02`, `08`).
- **Minimum healthy dimensions (`11` TinyStories findings):**
  - Use **`>= 2–4` layers** (1-layer models fail at context-tracking and instructions) and **`d_model >= 128`** (where prompt consistency emerges).
  - Use **`4–8` heads** with `head_dim >= 32` (`02` Table 3 & `11`: `h=1` or tiny `d_k=16` noticeably hurts quality; scaling `2 -> 4 -> 8` heads helps monotonically).
- **Key stability & parameter tricks:**
  - **Weight tying:** Share token embedding weights with the output LM head (`02` Sec. 3.4, `21` Qwen3 0.6B–4B) — huge parameter savings at 1M–50M scale.
  - **Residual init scaling:** Scale residual output projection weights (`W_o`, `W_down`) by `1 / sqrt(2 * num_layers)` at initialization (`04`).
  - **Optimizer:** Always use `torch.optim.AdamW` (`03`) with LR warmup (`02`) + cosine decay (`03`). Keep light dropout (`~0.1`) on tiny repetitive datasets like Tiny Shakespeare (`02` Table 3 row D).

---

### Stage 4 — Modern Mini-Llama (~30–50M params on TinyStories, Colab L4/A100, ~10–15 CU)
*Grounded in: `05` RMSNorm, `06` SwiGLU, `07` RoPE, `08` FlashAttention, `09` GQA, `10` LLaMA, `11` TinyStories, `16` Llama 3, `20` Gemma 3, `21` Qwen3, `23` Olmo 3, `25` GLM-5*

| Component | Exact Modern Spec | Paper Grounding |
| :--- | :--- | :--- |
| **Normalization** | **Pre-RMSNorm** (`x / sqrt(mean(x^2) + eps) * g`, `eps=1e-5`, `g=1`, no bias) + final RMSNorm | `05`, `10`, `13` |
| **Attention Stability** | **QK-Norm** (RMSNorm on `Q` and `K` per head before RoPE/dot-product) — prevents `bf16` attention spikes cleanly without custom logit soft-capping | `20`, `21`, `27`, `28` |
| **Position Encoding** | **RoPE** on `Q` & `K` only (never `V` or residual stream), even `head_dim`, precomputed `cos`/`sin` buffers, `theta = 10,000` (raise to `130k–500k` for long-context extension) | `07`, `10`, `16`, `19` |
| **Attention Kernel** | **GQA** (e.g. `8` Q heads : `2` KV heads = 4:1 ratio) + **`F.scaled_dot_product_attention(..., is_causal=True)`** (FlashAttention backend: exact math, `O(N)` memory, ~9× less HBM I/O) | `08`, `09`, `16`, `19` |
| **Feed-Forward (MLP)** | **SwiGLU**, bias-free: `w_down(F.silu(w_gate(x)) * w_up(x))` with `d_ff ≈ (8/3) * d_model` rounded to multiple of `64` or `128` | `06`, `10` |
| **Embeddings & Dropout** | **Tied embeddings**, **`dropout = 0.0`** during pretraining | `02`, `06`, `21` |
| **Precision & Speed** | **`bfloat16`** autocast + **FP32 grad accumulation/master weights** + **`torch.compile()`** (key to ~41–43% MFU) + optional sequence-chunked LM-head loss if VRAM tight | `12`, `16`, `23`, `25` |
| **Packing & KV-Cache** | **Document-boundary masking** when packing multiple stories into one context (`16`); rotate keys once at position `n` before caching (`07`) | `07`, `16` |

- **Why TinyStories first (`11`):** TinyStories isolates architecture & training correctness from broad internet facts — a healthy 30M–50M Mini-Llama should produce fluent, plot-consistent stories in `<1–2` hours on an L4/A100!
- **Evaluation (`11`, `23`):**
  - **Track BPB accurately:** With natural-log NLL, **`BPB = summed_val_NLL / (UTF8_target_bytes * ln(2))`** (`23`) — never compute BPB from mean per-token loss — so perplexity stays directly comparable even if you change tokenizer vocab size!
  - Run **50 fixed story prompts** at `temp=0.0` (determinism) & `temp=0.8` (diversity) + quick n-gram overlap against training stories to verify genuine generation vs. memorization (`11`).
- **Stage 4 is also the rehearsal for Stage 5 — do these here, where mistakes are cheap:**
  - **Measure throughput:** record tokens/second on the L4 and the A100 with `bf16` + `torch.compile()`. Stage 5's token budget and CU cost are computed from this number, not from the estimates in this file.
  - **Sweep the learning rate:** try a few peak values (e.g. `3e-4`, `1e-3`, `3e-3`) on short runs. The `3e-3` from SmolLM2 (`19`) was used with a very large batch and 2T tokens; it may not be right for us.
  - **Build the Stage 5 plumbing now:** pre-tokenized shards, a training script (not notebook cells) that saves and resumes checkpoints, and a validation-loss log.

---

### Stage 5 — Pretraining at Scale (~125M params on FineWeb-Edu, Colab A100, ~50–70 CU)
*Grounded in: `03` AdamW, `04` GPT-2, `12` Chinchilla, `13` FineWeb-Edu, `16` Llama 3, `17` DeepSeek-V3, `19` SmolLM2, `23` Olmo 3*

- **Reference ~125M Config** (blending GPT-2 117M `04` + SmolLM2-135M `19` + Mini-Llama `10`/`16`):
  - `12–16` layers, `d_model = 768`, `12` Q heads / `4` KV heads (`head_dim = 64`), SwiGLU `d_ff = 2048`, Pre-RMSNorm + QK-Norm, RoPE, tied embeddings (`vocab = 16K–32K`), `seq_len = 1024–2048`.
- **Dataset provenance choice (`DATA_LICENSES.md`):** This project's default Stage 5–6 shipped track uses **`common-pile/comma_v0.1_training_dataset`** (openly licensed & public-domain text, `arXiv:2506.05209`) + **`OpenAssistant/oasst1`/`oasst2`** (Apache-2.0) to minimize copyright/licensing risk under our MIT repo. `FineWeb-Edu` (ODC-By 1.0) remains a documented alternative for educational experiments.
- **Scaling & Token Budget (`12`, `19`):**
  - Chinchilla compute-optimal rule (`12`): `D_opt ≈ 20 × N` → for `125M`, **`~2.5B tokens`** (`C ≈ 6ND ≈ 1.88e18 FLOPs`).
  - SmolLM2-135M (`19`) proved small models keep gaining far beyond Chinchilla when trained on **single-stage, classifier-filtered high-quality data** (like **FineWeb-Edu**, which gives ~10× token efficiency on knowledge benchmarks over raw web text in `13`!).
  - **Keep pretraining data pure:** Exclude chat/QA dumps during Stage 5 (`23` Olmo 3) and avoid repeating any slice more than ~4–5 epochs (`19`, `23`).
  - **Keep the scale gap in mind:** SmolLM2-135M's results come from **2T tokens** (`19`); ours come from ~2.5B. Its recipe is a good starting point, not a promise of similar quality.
- **Data pipeline — tokenize once, never during training:**
  - Do **not** stream and tokenize FineWeb-Edu on the fly; the Colab CPU cannot keep an A100 fed.
  - Run a one-time job with the fast tokenizer (Stage 2) that writes token IDs as **`uint16` shards** (any vocab up to 65,536 fits; 2.5B tokens is about 5 GB) to Google Drive, plus a small held-out validation shard.
  - Load shards with `np.memmap` and sample random windows of `seq_len + 1` tokens.
- **Resumable training — assume Colab will disconnect:**
  - Training is a script, started from a notebook cell, that can be re-run with the same command and pick up where it stopped.
  - Each checkpoint saves model weights, optimizer state, step count, and the LR-schedule position. Write to a temporary file first, then rename, so a disconnect mid-save cannot corrupt the latest checkpoint.
  - Log train loss, validation loss, and tokens/second to a file on Drive.
- **The Colab Pro Killer Upgrade — Warmup-Stable-Decay (WSD) LR Schedule (`19` SmolLM2):**
  - Instead of locking yourself into a fixed-length cosine schedule upfront, use **WSD**:
    1. **Warmup:** ~500–2,000 steps linear ramp up to peak LR.
    2. **Stable:** Hold constant peak LR. SmolLM2-135M (`19`) used **`3e-3`** (vs. `5e-4` for its 1.7B model), so small models can tolerate a higher peak — but use the value our **Stage 4 sweep** picked, not this one on faith. Checkpoint to Google Drive every N steps.
    3. **Decay (Cooldown):** Whenever you're ready to spend your last **15–20%** of Colab CU budget, linearly decay LR to `0` (optionally on the cleanest subset + checkpoint/Polyak averaging, `16`, `19`) for a sharp final loss drop!
- **Proven optimizer defaults (`13`, `16`, `17`, `19`):**
  - `AdamW(betas=(0.9, 0.95), eps=1e-8, weight_decay=0.1)` (decay `weight_decay` proportionally with LR or omit on norms/embeddings), `grad_clip = 1.0`, `bf16` forward/backward with **FP32 gradient accumulation** across micro-batches.
- **Evaluation (`23`):** Don't rely on noisy binary multiple-choice benchmarks (like BoolQ or 5-shot MMLU, which sit near random chance at 125M); track **held-out FineWeb-Edu validation loss & Bits-Per-Byte (BPB)** plus qualitative completions.

---

### Stage 6 — Chat Fine-Tuning / SFT (Colab A100, ~5–10 CU)
*Grounded in: `14` InstructGPT, `15` LIMA, `16` Llama 3, `18` DeepSeek-R1, `19` SmolLM2, `20` Gemma 3, `25` GLM-5, `28` Gemma 4*

- **Dedicated turn tokens — NEVER overload `<eos>` (`15`, `16`, `20`, `28`):**
  - Add explicit chat template markers (e.g., `<|im_start|>user`, `<|im_start|>assistant`, `<|im_end|>` or `<start_of_turn>` / `<end_of_turn>`).
  - Prepend `[BOS]` cleanly via tokenizer flags (`20`), and stop inference on the **turn-end token**, not raw pretraining `<eos>`.
- **Assistant-only loss masking (`16`, `25`):**
  - Set target labels to `ignore_index = -100` for system/user prompt tokens so cross-entropy loss trains **only** on assistant response tokens (and mask erroneous intermediate turns if doing multi-turn error recovery, `25`).
- **Use a large, filtered chat dataset — a small curated set is not enough at 125M (`15`, `19`):**
  - **Do not apply LIMA's "1,000 examples" result here.** LIMA (`15`) fine-tuned a **65B** model that already knew how to do almost everything; the small set only taught it the response style. The paper itself notes its 7B model needed at least 2,000 examples for stability. A 125M model trained on 2.5B tokens has far less to draw on, so it must learn much more from the chat data itself.
  - **Follow the closest real parallel:** SmolLM2 (`19`) fine-tuned on **SmolTalk (1.1M instruction-response pairs)** for 2 epochs at `lr = 3e-4`; the 135M model used a **filtered** version of it. Plan on a chat dataset of that kind (hundreds of thousands of conversations), not a few thousand.
  - **Capacity matching (`19` SmolLM2-135M):** Filter out tasks that overwhelm a ~125M model (function calling, hard multi-step examples) so it learns short, simple conversational answers.
  - **What still carries over from LIMA / InstructGPT (`14`, `15`):** quality and consistent style matter, include multi-turn dialogues, and use a dedicated end-of-turn token.
- **SFT Training & Checkpoint Selection (`14`, `15`, `19`):**
  - Start from SmolLM2's setting (`lr ≈ 3e-4`, 2 epochs) and adjust. Optionally add **residual dropout** (LIMA ramps it from `0.0` at the bottom layer to `0.2` at the top for its smaller models); with a large dataset this matters less.
  - **Crucial gotcha (`14`, `15`):** Validation cross-entropy loss often ticks UP after epoch 1 even while real chat quality keeps improving! Always choose the best checkpoint by **inspecting actual generations on a fixed ~50-prompt dev set**.
- **Decoding & Context Management (`15`, `22`, `25`):**
  - Start with **`temperature = 0.7`, `top_p = 0.9`, `repetition_penalty = 1.2`** (`15`).
  - Keep a lightweight chat-history window (sliding/discarding oldest turns past ~80% of context length, `22`, `25`).

---

### Beyond Stage 6 — Best 2025–2026 Frontier Experiments for a Mini-LLM Lab
If you want bonus experiments *after* your ~125M Chat Mini-Llama works, these are ordered from **easiest & highest payoff on a single Colab GPU** to **deep research explorations**:

1. **Attention Residuals (`26`, Kimi Mar 2026) — Easiest architectural upgrade (~15 lines of PyTorch!):**
   - Replaces fixed `h_l = h_{l-1} + f(h_{l-1})` with depth-wise softmax attention over all prior sub-layer outputs using **1 zero-initialized learned query `w_l` + RMSNorm(k)** per sub-layer.
   - Zero extra VRAM in standard single-GPU training (activations are already kept for backprop) and gave a **~1.25× compute efficiency gain** in Kimi's scaling laws!
2. **D=1 Multi-Token Prediction / MTP (`17` DeepSeek-V3, `28` Gemma 4):**
   - Add 1 lightweight shared-head MTP module predicting token `t+2` (loss weight `λ = 0.1–0.3`) — densifies supervision during training and gives ~1.8× faster speculative decoding!
3. **Critic-Free Reasoning RL with GRPO (`18` DeepSeek-R1, `22` DeepSeek-V3.2, `25` GLM-5):**
   - Drop PPO's critic network (~50% VRAM savings), score `G` rollouts per prompt with exact Python/math checkers + `<think>/<answer>` tags, normalize advantages within each group, and preserve exact **Token-in-Token-out (TITO)** IDs (`25`) + **Keep Sampling Mask** (`22`). *(Note: at ~125M scale, SFT distillation on short verified CoT traces is far more reliable than pure RL from scratch, `18`.)*
4. **DPO Preference Tuning (`16` Llama 3, `19` SmolLM2):**
   - Short `1024`-token chosen/rejected pairs (`lr = 1e-6 – 1e-5`, `beta = 0.1 – 0.5`), masking chat header/turn tokens and adding `0.2 * NLL` on chosen answers (`16`) to stop format collapse.
5. **Deep Architecture Labs (2026 Frontier):**
   - **mHC (`24`, DeepSeek Jan 2026):** `n=4` parallel residual streams mixed via 20-step Sinkhorn-Knopp doubly stochastic matrices (run small `n×n` math in FP32; watch VRAM bandwidth).
   - **MLA (`17` DeepSeek-V3) & Gemma 4 KV Sharing (`28`):** Low-rank KV compression or sharing K=V / cross-layer KV caches to study memory-bandwidth bottlenecks (`~2.5 ops/byte` decode arithmetic intensity noted in `27`).
   - **Matryoshka LM Suites (`29`, Aug 2026):** Nest e.g. 30M + 125M models inside one training run with free largest-to-smallest distillation & shared-KV speculative decoding.
   - **Mamba-3 (`27`, Mar 2026) & MemOnce (`30`, Nov 2026):** Linear-time SSMs (5:1 hybrid with NoPE attention) and `r=8` compressed final-layer memory banks — awesome for understanding where post-Transformer long-context efficiency is heading (stick to dense SDPA for Stages 3–5 at `<=2K` context).

---

## 3. Concise Paper-by-Paper Reference Index (All 30 PDFs)

| # | Paper (Year) | Stage(s) | Core One-Line Idea & Standout Numbers |
| :-: | :--- | :--- | :--- |
| `01` | **BPE Subword Units** *(2015)* | Stage 2 | Iteratively merge most frequent adjacent char pairs (`vocab = base + merges`); cuts char seq length 5.5× (550M → 112M) with 0 UNKs. |
| `02` | **Attention Is All You Need** *(2017)* | Stage 3 | Parallel `softmax(QK^T/√d_k)V` Multi-Head Attention (`d_ff = 4d`, `O(1)` path length, tied embeddings, warmup + dropout). |
| `03` | **AdamW** *(2017/2019)* | Stages 3–6 | Decouple weight decay from adaptive gradient scaling (`-η(α m̂/(√v̂+ε) + λθ)`), fixing Adam's generalization gap & decoupling LR/WD tuning. |
| `04` | **GPT-2** *(2019)* | Stages 2, 3, 5 | Byte-level BPE (256-byte base, 50,257 vocab), Pre-Norm + final norm, `1/√N` residual init, 117M (`12L, d=768, ctx=1024`) blueprint. |
| `05` | **RMSNorm** *(2019)* | Stage 4–5 | Drop LayerNorm mean-centering; normalize by `sqrt(mean(x^2)) * g` — identical stability, simpler/faster (~7–64% faster; keep `1/n` scaling!). |
| `06` | **SwiGLU** *(2020)* | Stage 4–5 | Replace 2-matrix MLP with 3-matrix bias-free `(SiLU(xW) ⊗ xV)W2` and shrink `d_ff` by `2/3` (`≈ 8/3 d_model`) for constant params/FLOPs & better PPL. |
| `07` | **RoPE / RoFormer** *(2021)* | Stage 4–5 | Rotate `Q` & `K` 2D pairs by `m·θ_i` (`θ_i = 10000^{-2i/d}`) via `O(d)` cos/sin ops so `q_m^T k_n` depends only on relative offset `n-m` (KV-cache friendly). |
| `08` | **FlashAttention** *(2022)* | Stage 4–6 | Tile `Q,K,V` in fast GPU SRAM with online softmax + backward recompute: exact attention, ~9× less HBM I/O, `O(N)` memory, up to 3–7.6× speedup. |
| `09` | **GQA** *(2023)* | Stage 4–5 | Group `H` query heads into `G` shared KV-head groups — cuts KV-cache size & decode memory bandwidth by `H/G` with near-MHA quality. |
| `10` | **LLaMA** *(2023)* | Stage 4–5 | Canonical modern recipe: Pre-RMSNorm + SwiGLU (`(2/3)*4d`) + RoPE + overtraining smaller models on clean public data (`cos` decay to 10% peak LR). |
| `11` | **TinyStories** *(2023)* | Stage 3–4 | Clean 3–4-yr-old vocabulary synthetic stories unlock fluent, consistent English in 1M–35M models (`10K` vocab, `>=2` layers, `d>=128`, `>=8` heads, GPT-Eval). |
| `12` | **Chinchilla** *(2022)* | Stage 4–5 | Compute-optimal scaling (`C ≈ 6ND`): scale `N` and `D` equally (`~20 tokens/param`); match cosine horizon to token count; `bf16` compute + `fp32` opt states. |
| `13` | **FineWeb / FineWeb-Edu** *(2024)* | Stage 5 | Per-snapshot MinHash + heuristic filters + LLM educational classifier (`score >= 3` → 1.3T tokens); ~10× token efficiency on MMLU/ARC vs raw web. |
| `14` | **InstructGPT** *(2022)* | Stage 6 | Diverse ~13k SFT demos beat 1M NLP tasks; val loss overfits after epoch 1 while quality rises; PPO-ptx mixes pretraining gradients to cut alignment tax. |
| `15` | **LIMA** *(2023)* | Stage 6 | Superficial Alignment Hypothesis: 1,000 curated examples (+30 multi-turn) align a strong **65B** base model (does not transfer to 125M — see Stage 6); dedicated EOT token; `temp=0.7, top_p=0.9, rep=1.2`. |
| `16` | **Llama 3** *(2024)* | Stages 2, 4–6 | Dense Transformer + GQA-8 + SwiGLU + RoPE `θ=500k` + doc-boundary masks + FP32 grad accum + LR-to-0 annealing + prompt-masked SFT & `0.2` NLL DPO. |
| `17` | **DeepSeek-V3** *(2024)* | Beyond 6 / 4–5 | MLA low-rank KV cache (`d_c=512`), aux-loss-free MoE (`256` experts, `±0.001` bias), `D=1` MTP (`λ=0.1–0.3`, 1.8× decode), fine-grained FP8. |
| `18` | **DeepSeek-R1** *(2025)* | Stage 6 / Beyond | Critic-free GRPO with rule-based accuracy + `<think>/<answer>` rewards unlocks self-reflection; SFT distillation transfers reasoning cleanly to small models. |
| `19` | **SmolLM2** *(2025)* | Stage 5–6 | **Direct 135M parallel (but trained on 2T tokens):** GQA + single-stage classifier-filtered data + higher peak LR (`3e-3`) + **WSD schedule** (20% linear decay) + capacity-filtered SFT. |
| `20` | **Gemma 3** *(2025)* | Stage 4, 6 | **QK-Norm** + pre/post-RMSNorm + 5:1 local (`sw=1024, θ=10k`) / global (`θ=1M`) attention + logit distillation + strict `<start_of_turn>/<end_of_turn>` + QAT. |
| `21` | **Qwen3** *(2025)* | Stages 4–6 | Pre-RMSNorm + SwiGLU + RoPE + GQA + **QK-Norm** (no QKV bias, tied embeddings `<=4B`), 3-stage curriculum, unified `/think` & `/no_think`, strong-to-weak distillation. |
| `22` | **DeepSeek-V3.2** *(2025)* | Beyond 6 | ReLU "lightning indexer" selects top-`2048` KV entries (`O(Lk)` at 128K), stabilized GRPO (unbiased KL, Keep Sampling Mask), >80% context discard-all. |
| `23` | **Olmo 3** *(2025/2026)* | Stages 4–6 | Transparent model flow: 3-stage dedup, **30M-scale swarm data mixing**, **Bits-Per-Byte (BPB)** evals, `bf16` + `torch.compile()` (41–43% MFU), pure pretraining. |
| `24` | **mHC** *(Dec 2025/2026)* | Beyond 6 | Widens residual stream `n=4`× and projects mixing onto doubly stochastic matrices (`20`-step Sinkhorn-Knopp), cutting gain explosion `~3000 -> 1.6`. |
| `25` | **GLM-5** *(Feb 2026)* | Beyond 6 / 4–6 | 744B/40B MoE + Muon-Split MLA + DSA + async `slime` RL (TITO IDs, Keep-recent-`k`); practical wins: **chunked LM-head loss** & masking error turns in SFT. |
| `26` | **Attention Residuals** *(Mar 2026)* | Beyond 6 / 4–5 | Depth-wise softmax attention over prior layers (`1` zero-init query `w_l` + RMSNorm per sub-layer); cures PreNorm dilution (~1.25× compute efficiency). |
| `27` | **Mamba-3** *(Mar 2026)* | Beyond 6 | 2nd-order trapezoidal SSM + data-dependent RoPE (100% parity!) + rank-`R=4` MIMO matmuls; 5:1 hybrid with NoPE attention beats pure Transformer at 180M–1.5B. |
| `28` | **Gemma 4** *(Jul 2026)* | Beyond 6 / 4 | Pre/post-RMSNorm + QKNorm + 4:1/5:1 local-global attention + global `V=K` / cross-layer KV sharing (-37.5% KV cache) + 4-layer MTP drafter + `<turn|>`. |
| `29` | **Matryoshka LM Suites** *(Aug 2026)* | Beyond 6 | Strictly nest width & depth (`θ_1 ⊂ ... ⊂ θ_M`) inside one run for standalone multi-size checkpoints, free online distillation, and shared-KV speculative decoding. |
| `30` | **MemOnce** *(Nov 2026)* | Beyond 6 | Cache only trailing `1/8` of final-layer chunk states, retrieve top-`64` chunks once per query via 1024-d MLP, decode KV on demand (1,313× smaller active GPU cache at 1M). |

---

## 4. What NOT to Over-Engineer at 30M–125M Single-GPU Scale

Reading all 30 papers also clarifies what to **intentionally skip** in Stages 1–6 so we don't burn Colab CU or drown in complexity:
- **Skip giant vocabularies (128K–262K):** They swallow 100M–300M+ parameters before layer 1 even starts (`16`, `20`, `28`). Keep vocab `4K–10K` (Stage 4) and `16K–32K` (Stage 5).
- **Skip MoE (256 experts), FP8 custom kernels, and sparse attention (DSA / SWA) in Stages 3–5:** At `<=2K` context and `<=125M` params on a single GPU, dense GQA + PyTorch SDPA (`bf16`) is faster, simpler, and higher quality (`17`, `22`, `25`, `27`).
- **Skip pure RLHF / pure RL-Zero at ~125M:** Multi-model PPO and pure RL self-evolution require strong large base models (`14`, `18`, `23`). Capacity-matched **Stage 6 SFT** on a large filtered chat dataset is the part worth doing at our scale.

---

## 5. MiniLLM V2 Design Review (All 37 Papers, 2026-12-30)

> **Status:** Paper-grounded **proposal**, not a measured result. Every V2 throughput, token, and CU figure below is an estimate `(est.)` until a pilot lands in [`MEASUREMENTS.md`](./MEASUREMENTS.md). Paper numbers are cited as `(NN §/Table)`; `v2:` marks the supplement papers (`v2:L20`, `v2:Muon`, `v2:Gated`, `v2:Canon`, `v2:Anat`, `v2:CP` = Common Pile, `v2:IFEval`). The stray local `Build-a-large-language-models.pdf` is not part of the library and was not used.

### 5.1 Bottom Line

1. **Size: ~125M dense, ~4–6B tokens (est.).** Chinchilla's parametric fit (`12` Eq. 10) puts the loss basin at ~3e18 FLOPs flat between ~90M and ~180M (our arithmetic; 125M/4B ≈ 3.249 vs 250M/2B ≈ 3.279). 250M only makes sense if the pilot proves ≥5B tokens are affordable *for it*. 500M/1B would be badly undertrained.
2. **The current core is already modern; keep it.** Pre-RMSNorm, QK-Norm, RoPE θ=10k, GQA, SwiGLU (8/3·d), tied embeddings, no dropout, and SDPA match Qwen3 ≤4B (`21` §2), Gemma 3/4 (`20`, `28`), Olmo 3 (`23`), and L20-Edu-135M (`v2:L20` Table 1). No paper here shows a better dense core at our scale.
3. **Two architecture add-ons worth testing, the rest skipped:** gated attention (`v2:Gated`) and Block Attention Residuals (`26`). Everything else (MLA, MoE, MTP, DSA, sliding window, KV sharing, mHC, Mamba-3/hybrids, Canon, MemOnce) is skipped for V2; reasons in §5.3.
4. **Most of the gains are in data, schedule, and evaluation:** a reweighted Common Pile mix, a WSD cooldown on the highest-quality subset with checkpoint averaging, context-grounded task SFT, and a deterministic task eval built *before* SFT.
5. **Expectation calibration:** L20-Edu-135M, one GPU and **13B** tokens, reached a six-task mean of `0.4150` (OPT-125M level, below SmolLM2-135M's `0.4917` on 2T) (`v2:L20` Table 5). The closest clean reference is a 146M Transformer on ~10.9B FineWeb-Edu tokens (avg `0.4904`, val PPL `12.65`) (`30` Table 11). V2's usefulness will come from **narrow, context-grounded SFT**, not from world knowledge.

### 5.2 Defect Found During Review — Fix Before Any Muon Run

`src/minillm/training/optimizer.py` implements Moonshot's update `W ← W − η(0.2·O·√max(A,B) + λW)` correctly (`v2:Muon` Eq. 4). That scaling exists **so Muon can "directly reuse the learning rate and weight decay tuned for AdamW"** (`v2:Muon` §2.2). But `TrainConfig.muon_lr = 2e-2` is Keller Jordan's LR, which belongs to a different scaling convention. Result: Muon updates are **~33× larger** than AdamW's (`0.02` vs `6e-4`), and decoupled weight decay is ~33× stronger. V1 used AdamW, so no measured run was affected.
- **Fixed 2026-12-30:** `TrainConfig.muon_lr` now defaults to `None` = reuse `peak_lr` (`effective_muon_lr`); `--muon-lr` still overrides. Tests assert the default and update RMS ≈ `0.2 · lr`. Old checkpoints that stored `muon_lr=0.02` keep that value on resume.
- **Also from `v2:Muon`:**
  - Keep GQA `w_k`/`w_v` as whole matrices; per-KV-head orthogonalization caused instability (§2.2).
  - SFT with the **same optimizer** as pretraining. Muon-pretrain → AdamW-SFT gave the worst MMLU (`50.2` vs `55.7` Muon/Muon, Table 6). `sft.py` currently always uses AdamW.
  - Evidence floor: Muon's ~`0.52×` FLOPs claim (Fig. 1) was measured only at **≥399M** non-embedding params. Muon is an A/B candidate for us, not a default.
  - **Update (§5.10):** reusing the AdamW LR is the default, not a tuned value. At 51M, `h2:Fact` picked Muon `0.016` vs AdamW `0.002` (8×) under the same Moonlight scale, so the Muon A/B must sweep its LR.

### 5.3 Architecture Verdicts

| Component | Verdict | Evidence (and its scale) |
| :--- | :--- | :--- |
| Pre-RMSNorm (fp32 variance), QK-Norm, RoPE θ=10k, SwiGLU 8/3·d, no dropout, tied emb, GQA, SDPA | **Keep** | `05`, `06` Table 1 (`1.944` vs `1.997` log-PPL), `07`, `09`, `21` §2 (ties ≤4B), `20` (QK-norm replaced soft-cap), `v2:L20` |
| **Gated attention** (G1: `Y ⊙ σ(X_norm W_θ)` on each head's SDPA output, before `w_o`) | **Adopt if pilot shows no regression.** Head-wise (≈`147K` params total) by default; elementwise (+~`9.4M` params, ~+7.5% FLOPs, est.) only if it wins | `v2:Gated` Table 1 (15A2B MoE: PPL `6.026 → 5.761` elementwise, `5.792` head-wise), Table 2 (1.7B dense: `7.499 → 7.404`; 48L at LR `8e-3` baseline diverged, gated `7.078`), first-token attention `0.467 → 0.048`. **No result below 1.7B.** SDPA kernel untouched |
| **Block AttnRes** (zero-init pseudo-query per sub-layer, softmax over RMSNorm'd block outputs, ~8 blocks) | **Primary A/B.** Adopt only if tokens/s and VRAM stay within ~5% under `torch.compile` | `26` Table 2: **194M** active / 38.7B tok val loss `1.931 → 1.909`; ~`1.25×` compute-equivalent (Fig. 4); zero-init required. MoE + 8K ctx + Muon setting; re-check our `1/√(2L)` residual init |
| Shape: 16L × d768 (12Q/4KV, hd64, ff2048) vs 24L × d640 (10Q/2KV, ff1728) | **Default 16L × d768**; deeper only if it wins on tokens/s-adjusted val BPB | No paper ablates shape at ~125M. `v2:L20`'s 30×576 is convention, not ablation. `26` Fig. 7 puts the AttnRes optimum near `d/L_b ≈ 45` (16×768 ≈ 48). Wider runs better on GPU |
| Vocab 32,768 tied | **Keep** (~20% of params at d768) | `v2:CP` used 64K; `16`/`20`/`28` vocabularies are too costly at 125M. Measure bytes/token for 16K vs 32K on our narrow-task text |
| Context 1024 → 2048 | **1024 for the main run, 2048 in the cooldown** (θ=10k is fine at 2K) | Short-ctx-then-extend pattern: `21` §3.2, `25` §2.3. Context-QA / JSON prompts need >1K |
| Chunked LM-head + CE loss | **Adopt** (memory; verify parity vs unchunked) | `25` §2.4.1 |
| z-loss `1e-5` | Optional, cheap | `23` Table 33 |
| Sandwich (pre+post) norm + embedding RMSNorm | **A/B (upgraded 2026-12-30, see §5.10)** | `20`/`28` use it, `21` does not; `h2:Fact` main effect `−0.019` nats at 51M; Olmicro uses it at 275M+ |
| Canon layers | Skip for V2: gain within seed noise at 1.3B/100B; breaks intra-document masking without extra work | `v2:Canon` Table 1, §App. C.1 |
| mHC | Skip: matched by Block AttnRes at ~6× less memory traffic; needs fused kernels | `24` Table 2; `26` Table 2 |
| Mamba-3 / hybrids, GDN, MemOnce | Skip: 180M gain small (PPL `16.89 → 16.59`) on 100B tokens vs an untuned baseline; **slower prefill at 2K** (`1.08 s` vs `2.02 s`); custom Triton/TileLang/CuTe kernels | `27` Tables 3, 7; `30` |
| MTP, MLA, DSA, sliding-window / local-global, KV sharing, V=K | Skip: no loss gain (`17` Table 4 Pile BPB `0.729 → 0.729`), Moonlight saw no MTP benefit (`v2:Muon` App. C), or long-context-only benefits | `17`, `20` Figs. 3–5, `22`, `28` |
| Growth Training / layer surgery | Skip (10-sentence PPL, single seed, memorization-level loss) | `v2:Anat` |

### 5.4 Pretraining Recipe (Proposal)

- **Optimizer:**
  - **AdamW** `(0.9, 0.95)`, `eps=1e-8`, `wd=0.1` on hidden 2D weights only, clip `1.0`.
  - Peak LR: sweep `{6e-4, 1e-3, 2e-3}`. L20-Edu-135M used `4e-4` at a 528K-token batch (`v2:L20` Table 2). SmolLM2-135M's `3e-3` (`19` §6) belongs to a 2T-token run, so treat it as an upper bound. `v2:Muon` Table 9's fitted rule extrapolates to ~`1.1e-3` (our arithmetic; outside its fit range).
  - **Muon-fixed** is the A/B challenger.
- **Batch:** ~`0.25–0.5M` tokens per step via grad accumulation (`v2:L20`: 528,384; `v2:Muon` Table 9 extrapolation ≈ 0.24–0.34M).
- **Schedule:**
  - **WSD** with warmup ~1–2% of steps, stable phase, and **20% linear cooldown to 0** (`19` §6; `v2:CP` §4.4).
  - Fix the decay horizon before the cooldown starts: overshooting a schedule by >25% hurts (`12` Fig. A1).
  - Use WSD **branch-off cooldowns** for cheap mid-run evaluations (`29` Fig. 3).
- **Cooldown data:** switch to the high-quality mix (§5.5) and **average ~10 evenly spaced cooldown checkpoints** (`v2:CP` §4.4; `16` Polyak averaging). Annealing helps small models more than large ones: Llama 3's 8B gained `+24.0%` GSM8k, while the 405B's gain was "negligible" (`16` §3.1.3).
- **Precision/speed:** `bf16` autocast, `torch.compile`, SDPA `is_causal=True` fast path. L20 reached `38,541` tok/s at 135M on one 48 GB L20 with this stack (`v2:L20` Table 4).
- **Logging:**
  - Per-source val BPB.
  - Update RMS per optimizer group.
  - Max attention logit: Muon pushed logits above 100 early (`v2:Muon`), and QK-norm should bound that (inference).
  - Grad norm and tok/s.

### 5.5 Data & Tokenizer (Proposal)

- **Corpus (user decision 2026-12-30, "Option B"): `HuggingFaceFW/fineweb-edu`, config `sample-10BT`, pinned revision `87f09149`**, used openly and credited (ODC-By 1.0 + Common Crawl ToU; see `DATA_LICENSES.md`). `sample-10BT` is a random ~10B GPT-2-token sample of the full dataset, so 4–6B tokens is a single pass with no repetition.
  - **Why:** best small-model data in the library. FineWeb-Edu at 1.7B/350B lifted MMLU `33 → 37` and ARC `46 → 57` over FineWeb (`13` §4); Comma averaged `40.8` vs FineWeb `43.7` at 1.7B/28B (`v2:CP` Table 9). L20-Edu-135M (`v2:L20`), the closest single-GPU analogue, trained on FineWeb-Edu.
  - **Known weakness:** topic skew toward education/history and away from business, entertainment and everyday register, plus little code (`13` §4.1). If the Phase 6 eval shows format/structure gaps, consider a small, disclosed, licence-filtered Common Pile Stack V2 or StackExchange share (needs a `DATA_LICENSES.md` row first).
  - **Fields to keep in the manifest:** `id`, `url`, `dump`, `score`/`int_score`, `token_count`, plus the revision. This lets us honour removal requests and audit provenance.
- **Cooldown mix (proposal):** the same corpus restricted to the highest educational scores (e.g., `int_score >= 4`; measure the available volume in Phase 1). Optionally add plain-text (no chat special tokens) instruction/QA data from approved sources only. Chat special tokens in midtraining drove Olmo's GSM8K `49.43 → 0` (`23` §3.5.4); instruction data in midtraining raised its base average `48.8 → 50.7` (`23` Table 10).
- **Dedup/decontamination:**
  - FineWeb is already MinHash-deduplicated per snapshot (`13` §3.4). Global re-dedup can hurt, so don't over-dedup.
  - Decontaminate every eval and SFT-val set against pretraining shards with 8-gram matching (`04` §4; `23`: 8-gram at 0.5 overlap).
- **Tokenizer:**
  - 32,768 byte-level BPE trained on the **train split of the V2 corpus** (after the validation holdout). Run a CPU compression check (bytes/token for 16K vs 32K on FineWeb-Edu + task text) before any GPU A/B. Keep the current pre-tokenization regex and single-digit splitting (`10`). No normalization (`v2:CP` §4.4).
  - Reserve ~8–16 `<|reserved_k|>` special tokens (for context/tool roles) so SFT never resizes the vocab.

### 5.6 Post-Training & Evaluation (Proposal)

- **Pick capabilities that live in the context, not in memorized facts:** grammar correction, rewriting under constraints, extraction to JSON, context-grounded QA (with unanswerable items), and label classification. LIMA's Superficial Alignment Hypothesis (`15` §2) and V1's behaviour both say SFT adds format, not knowledge.
- **SFT data:**
  - Size: thousands to tens of thousands of diverse, quality-filtered examples. LIMA quality filtering gave +0.5 on a 6-point scale; 2K → 32K examples plateaued at 7B (`15` §5).
  - Seed dozens or more examples per output format (`15` §6, App. E).
  - Task-specific constraint/rewrite/summarize data moved SmolLM2's IFEval `35.49 → 48.16` (`19` Table 10).
  - Use only human-written OASST data (Apache-2.0, `synthetic == False`) plus **data our own code generates programmatically** from the disclosed pretraining corpus, for example corrupt→correct pairs and templated extraction records.
  - Outputs of other models are disallowed (`DATA_LICENSES.md`).
- **SFT recipe:**
  - Assistant-only loss, already built. Also mask erroneous segments (`25` §3.1).
  - Build examples from token IDs; never re-tokenize rendered text (`25` §4.1.2).
  - One mixed-task run, not sequential tasks (`22` §3).
  - Mix 5–10% pretraining tokens back in (`14` App. C.3).
  - LR sweep `{3e-5, 1e-4, 3e-4}`; R1 used `1e-4` at 1.5B (`18` Table 6). Run 2–5 epochs.
  - **Choose checkpoints with the task eval, not val loss**: val loss rises while quality improves (`14` §3.5, `15` App. B).
  - Use the same optimizer as pretraining (§5.2).
  - Optional: base↔SFT weight interpolation as a regression gate (`v2:L20` Table 7, α=`0.875`; tiny effect).
- **No PPO/GRPO/reward models at 125M.** GRPO lowered L20-135M's GSM8K `1.82% → 1.59%` (`v2:L20` Table 8). RL on a 7B dense model "consistently failed" (`18` §G.1). At most, run one round of **rule-verified rejection-sampling SFT**: JSON parses, label in set, exact match (`18` §B.3.3). DPO with delta-learning pairs is deferred (`23` Table 21).
- **Eval suite, built before SFT:**
  - Deterministic, IFEval-style checkers (`v2:IFEval` §2), greedy decoding, ~600 items: grammar 100, rewrite 80, JSON 120, context-QA 120 (20% unanswerable), classification 80, format compliance 100.
  - Report prompt- and instruction-level **strict + loose** scores.
  - Keep a separate 50–100 item dev split for checkpoint selection. Split by source document *before* generating items. Report the with- vs without-context QA delta (`30` Table 13).
- **Base-model signal:**
  - Per-source val BPB, plus **gold-answer BPB** on task prompts (Olmo "Base Easy", which gives signal at 190M; `23` §3.3).
  - At ~150M, zero-shot accuracy averages differ by ≤~0.01 and several tasks sit near chance (`30` Table 11), so A/B decisions use BPB, not benchmark averages.

### 5.7 Proposed 198.55 CU Plan (all CU figures est.)

| Phase | Work | Hardware | CU (est.) | Gate to proceed |
| :--- | :--- | :--- | ---: | :--- |
| 0 | Fix Muon LR (§5.2), add head-wise gate + Block AttnRes behind config flags, chunked CE, eval-suite scaffolding, tests (SDPA parity, causal isolation, step-0 ≈ `ln V`, AttnRes zero-init ≡ uniform average) | Local CPU | 0 | `pytest` green; `--smoke` < 60 s |
| 1 | Tokenizer (16K vs 32K bytes/token check), per-source Comma shards, held-out val, decontamination | Colab CPU / local | 3–5 | Manifest + checksums |
| 2 | 125M throughput benchmark on L4 / A100 / G4 (end-to-end tokens/CU incl. compile) | GPU | 3 | Pick the GPU; fix the token budget |
| 3 | Ablations at 30M–60M, ~200–250M tokens each: AdamW LR ×3, Muon-fixed ×2, baseline vs +gate vs +gate+AttnRes | L4 | ~20 | Adopt an add-on only if val BPB improves ≥~0.5% at ≤5% tok/s cost |
| 4 | 125M pilot (~150–200M tokens; 300M would cost ~6–10 CU at 29–51M tok/CU, est.) with the chosen config | Best GPU | ~5 | No spikes, loss tracks pilot, VRAM headroom |
| 5 | Main pretrain + cooldown + checkpoint averaging | Best GPU | ~130 | Loss/BPB on track at each eval |
| 6 | SFT sweep + rejection-sampling round + final eval | GPU | ~15 | Task-eval dev split |
| — | Reserve | — | ~17 | — |

**Token budget (est., to be replaced by Phase 2):** our 26.7M run achieved ~20 TFLOP/s on the L4 (96K tok/s × ~0.21 GFLOP/token). At 125M (~0.9 GFLOP/token incl. attention), that gives ~22–39K tok/s depending on utilization, ≈ 29–51M tokens/CU at 2.73 CU/hr. That works out to **~4–6.5B tokens** for ~130 CU on the L4.

### 5.8 Open Decisions for the User

1. ~~Data licensing~~ **Decided 2026-12-30 (Option B):** FineWeb-Edu `sample-10BT`, openly disclosed and credited; weights Apache-2.0 with ODC-By/Common Crawl attribution. No hidden data, no other-model outputs.
2. ~~SmolLM2 comparison~~ **Decided 2026-12-30:** write our own **eval-only loader** into `MiniLlama`, with no new dependency. SmolLM2-135M-Instruct (`config.json` checked 2026-12-30) maps directly onto our config: Llama, 30L × d576, 9Q/3KV (head_dim 64), SwiGLU `d_ff=1536`, tied embeddings, no biases, non-interleaved RoPE `theta=100000`, `rms_norm_eps=1e-5`, vocab 49,152, set with `use_qk_norm=False`. Read `model.safetensors` with a small stdlib + torch parser (8-byte header length + JSON header + raw tensors), its `tokenizer.json` with HF `tokenizers` (already allowed), and hard-code its ChatML template. Never train on its outputs. Doubles as an architecture check: a correct loader must produce fluent text and sane perplexity.
3. **New dependencies:** none are required by this plan. Experiment tracking (W&B) or `lm-eval-harness` would need approval.

### 5.9 Multi-Agent Plan Review (2026-12-30: Opus, Astra, Neon + the user's Gemini session)

Supersedes the matching items above wherever they conflict.

- **Task scope:** primary release targets are **JSON extraction** (classification folded in as a one-field schema) and **context-grounded QA with abstention**. **Constrained rewriting** (grammar fixing folded in) is third and ships only if it passes a predefined threshold. Keep a small OASST share for basic politeness; open chat is not a target.
- **Upgrade A/B order:** baseline → gate only → AttnRes only → combine the winners (testing each alone avoids confounding). Prefer the baseline when results are inconclusive; repeat close calls across seeds.
- **Attention speed (Phase 2):** benchmark explicit bool doc-mask vs `is_causal=True` (no doc mask) vs FlexAttention doc mask, with masks rebuilt per micro-batch on real packed shards. Keep the EOS-boundary loss mask in every arm. FlexAttention exists in local torch 2.16 (verified); check Colab's version.
- **GPU:** chosen by measured end-to-end tokens/CU (L4 vs A100 vs G4 if offered). Colab High-RAM is system RAM, not GPU memory (Google FAQ); background execution is Pro+ only.
- **Monitoring:** local `metrics.jsonl` synced to Drive periodically, plus an overwritten matplotlib `progress.png`. No TensorBoard dependency.
- **SFT/eval:** freeze 600 test items plus a separate dev split; hold out source documents, template families and schemas; report raw and constrained decoding separately, plus abstention precision/recall and confidence intervals. Compare with **SmolLM2-135M-Instruct** (Apache-2.0) using its native chat template and matched decoding, inference only. This is a product comparison, not a compute-matched one.
- **Must-fix before GPU spend (verified in code):**
  1. Resume rejects a changed manifest or `seq_len` (`pretrain.py:100-103`, `shards.py:175`), which breaks the cooldown data switch and 1024→2048. Add an explicit phase-transition reload.
  2. `metrics.jsonl` is written only to the ephemeral `out_dir` (`pretrain.py:121`). Sync it to Drive.
  3. No session wall-clock limit. Add `--max-wall-minutes` with a shutdown margin.
  4. Drive `_publish()` falls back to a full `copyfile` of every checkpoint (`checkpoint.py:66-70`). Publish via `latest.json` only on Drive, and keep cooldown-averaging snapshots outside normal pruning.
  5. SFT saves only the epoch position (`sft.py`). Add true mid-epoch resume, plus a Muon path to match the pretraining optimizer.
  6. OASST2 `synthetic` records are not filtered (`sft_datasets.py`).
  7. No `<|reserved_k|>` tokens (`tokenizer/chat.py`). Add them before fitting the V2 tokenizer.
  8. `benchmark_throughput` builds one mask from random tokens and reuses it (`inference/eval.py:146`).
  9. `Muon.__init__` still defaults to `lr=0.02` (`optimizer.py:69`). Harmless via `build_optimizers`, but misleading.
  10. Random-window sampling is with replacement, so one-pass coverage is unproven. Measure coverage and repetition.
- **Budget:** the 125M pilot drops to ~150–200M tokens (Phase 4); re-total the phase table after the Phase 2 benchmark.
- **Rejected claims from the Gemini session:** that the G4 needs Pro+, that High-RAM switches the A100 to 80 GB VRAM, fixed CU/hr rates, "near-zero" legal risk, and guaranteed quality gains.
- **Work split (tracks, separate branches/PRs):**
  - **Opus:** model flags, speed, session/resume fixes 1–5 and 8–9, SmolLM2 eval-only loader (`model/hf_import.py`); `config.py`, `model/`, `training/`, `inference/eval.py`, `scripts/pretrain.py`, `scripts/benchmark_gpu.py`, model/train tests; integrator and owner of shared docs.
  - **Astra:** FineWeb-Edu loader (config + revision), shard manifest provenance, decontamination, tokenizer (fix 7), coverage measurement (fix 10); `data/pretrain_datasets.py`, `data/shards.py`, new `data/decontam.py`, `tokenizer/`, `scripts/prepare_shards.py`, `scripts/train_tokenizer.py`, data/tokenizer tests.
  - **Neon:** eval suite, programmatic SFT generators, constrained decoding, OASST filter (fix 6); new `src/minillm/eval/`, new `data/task_generators.py`, `data/sft_datasets.py`, new `inference/constrained.py`, `scripts/eval_suite.py`, SFT/eval tests.
  - **First, agree the shared schemas:** document provenance fields, split IDs, eval JSONL, new config fields, reserved tokens. **Review rotation:** Astra reviews Opus, Neon reviews Astra, Opus reviews Neon.

### 5.10 Late-2026 Update Review (2026-12-30)

The 37-paper library stops around mid-2026. This pass read 12 later preprints and the Olmicro report directly, not search summaries. Supersedes §5.2–§5.9 where they conflict. All are unreviewed preprints. Sources are not in the library and are not committed (`h2:` tags):

- `h2:Small` = 2612.08388 "Muon Can Fail Silently on Small Blocks"
- `h2:FTgap` = 2611.03633 "Pretraining Data Scale Reverses the Muon–AdamW Fine-Tuning Gap"
- `h2:Switch` = 2610.22650 "The Ephemeral Cost of Switching Optimizers Across LLM Training Stages"
- `h2:GS` = 2610.37647 "MuonGS"
- `h2:IMU` = 2602.02522 "IMU-1"
- `h2:Fact` = 2611.24540 "Do Frontier Model Ingredients Add Up?"
- `h2:LinAttn` = 2607.07953 "Linear Attention Architectures…"
- `h2:Hybrid` = 2606.15378 "Rethinking the Role of Efficient Attention in Hybrid Architectures"
- `h2:Order` = 2610.18104 "The Effect of Layer Ordering in Hybrid Architectures"
- `h2:PPT` = 2609.39827 "Synthetic Pre-pretraining Survives Scale…"
- `h2:Cohere` = 2610.40051 "Rethinking Pre-pretraining"
- `h2:GC` = 2612.02061 "Generative Curation…"
- `h2:Olmicro` = Ai2 Olmicro report (allenai.org/papers/olmicro, released 2026-11-30)

**Bottom line:** the V2 dense core stays. The review changes the ablation queue and the SFT optimizer rule, and adds two cheap checks.

**Architecture**
- **Gated DeltaNet hybrids: Skip for V2.** The trend is real: Olmicro 275M is 10 layers with 8 GDN and 2 attention (`h2:Olmicro` Table 3), and Qwen3.5 is reported to use a similar mix. But the gains don't carry over to our setup:
  - **Short context, small scale:** the gain is 0.03–0.06 nats at equal tokens, from single runs (`h2:LinAttn` Table 2: 350M on 15B tokens, `2.413 → 2.356` with AdamW, `2.349 → 2.321` with Muon). The gain roughly halves under Muon.
  - **Another study finds almost no gain:** validation loss "closely overlaps" a transformer (`h2:Hybrid` Fig. 2). Its benefits show up in long-context perplexity.
  - **Olmicro has no pure-transformer control.** Its 275M trained on 623B tokens, about 2,000 tokens per parameter.
  - **Speed:** with fused kernels the hybrid trained *faster* than softmax at 4K context (`h2:LinAttn` Table 2, measured). We cannot use those kernels, and a pure-PyTorch chunked GDN would likely make each step 15–50% slower (est., unmeasured). The real blockers are that unproven speed and the implementation and parity-test effort.
  - **Revisit for V3** as a small learning module.
- **Sandwich norm + embedding RMSNorm: upgraded from Skip to A/B.** Sublayers become `x + Norm(f(Norm(x)))`, and the embedding gets its own RMSNorm.
  - **Evidence:** the only measured gain among the new add-ons, `−0.019` nats on two seeds at 51M / 300M tokens (`h2:Fact` Table 2).
  - **Usage:** Olmicro uses it at every size (`h2:Olmicro` eq. 2). Its reason is an at-init analysis, not an ablation.
  - **Risk:** the post-norm gain resets each sublayer's output scale, so it conflicts with our `1/√(2L)` residual-projection init. Choose the post-norm gain init deliberately and test it.
- **Gated attention: still A/B, lower priority.**
  - An elementwise gate paid for by a narrower FFN was null at 51M: `+0.002` nats (`h2:Fact`).
  - Our head-wise gate adds ~147K params and takes nothing from the FFN.
  - If adopted, use `2·σ(g)` so output scale is unchanged at init (`h2:IMU`).
- **Skip:** NoPE (helps only in hybrids or long context), head_dim 128, FFN 8·d, untied 100K vocab, and value residual and `1/√l` scaling (`h2:IMU`: each under 0.4%, single seed).

**Optimizer and SFT**
- **Muon A/B: raise its priority and sweep its LR at {1×, 3×, 8×} the AdamW peak.**
  - Muon won in every matched pair it was tested in: `−0.051` nats at 51M (`h2:Fact`) and `−0.064` at 350M (`h2:LinAttn`).
  - At 51M, the LR sweep picked 8× the AdamW LR under the Moonlight scale (`h2:Fact` setup).
  - §5.2's "reuse the AdamW LR" stays as the code default, but it is untuned.
- **Judge the Muon A/B on the post-SFT task eval, not on pretraining BPB.**
  - At 100M, Muon's fine-tuning advantage reverses past ~40–80 tokens/param (`h2:FTgap` Table 2).
  - Our ~32–48 tokens/param sits right at that crossover.
- **SFT optimizer: match the pretraining optimizer** (Muon→Muon, AdamW→AdamW), and sweep the SFT LR at 1× and 2×.
  - Matching reduces forgetting (`h2:Switch`), which our narrow SFT needs.
  - At 1.2B, switching optimizers cost only about seed noise (±0.2 points) once LRs were tuned. Muon-pretrained models wanted 2× the AdamW SFT LR (`h2:Switch` Table 5).
  - This makes must-fix item 5 (SFT Muon path) a requirement.
- **Muon small-block failure:** this doesn't apply to our current code, so the check below is enough.
  - **The failure:** it appears with per-head blocks, bf16 iterations and Polar Express coefficients (`h2:Small` §4).
  - **Our code avoids all three:** it orthogonalizes whole `w_k`/`w_v` (256×768), iterates in fp32, and uses the original quintic, each of which removed the failure.
  - **The check:** log the largest absolute entry of each orthogonalized update and flag any value above `1.5` (`h2:Small` measured the cost at 0.5–0.7% of a step).
  - **Rule:** never switch to bf16 Newton–Schulz, Polar Express or per-head splitting without a margin of at least 2%.
- **Optional low-priority arm:** cautious weight decay, which decays only where the update and weight have the same sign (`h2:IMU` Table 6: `−0.97%` train loss, single seed).
- **Skip:** MuonGS (+1–3% at our ~2× Chinchilla, `h2:GS` Fig. 7) and NorMuon. Keep weight decay on Muon; Muon without weight decay was worst in `h2:GS`.
- **Checkpoint averaging:** compare EMA with `β = 0.8` over the cooldown checkpoints against the uniform average, offline at no training cost. This raised the benchmark average from `0.560` to `0.574` at 430M (`h2:IMU` Table 3).

**Data**
- **No synthetic pre-pretraining phase.**
  - At 3e18 FLOPs, the same compute as our run (~3.75e18), pre-pretraining never beat natural text: FineWeb BPB `0.9234` baseline vs `0.9248` for 1% k-Dyck, 3 seeds (`h2:Cohere` Table 10).
  - The gains in `h2:PPT` start at 500M and are measured on downstream tasks only, not loss.
  - A reported gain disappeared once init was fixed to N(0, 0.02) (`h2:Cohere` Fig. 3), which we already use.
  - Optional, only with spare CU: interleave about 1% programmatic k-Dyck throughout training, judged on our context-QA eval.
- **Keep** FineWeb-Edu `sample-10BT` and the high-quality cooldown subset.
  - `h2:GC`'s LLM-rewritten corpus is ineligible under `DATA_LICENSES.md`.
  - Its "FineWeb-Edu is worse" result is confounded by data repetition and a code-heavy eval.

**Revised Phase 3 ablation queue** (30–60M, ~200–250M tokens, two seeds on close calls; replaces the §5.9 A/B order):
1. **Optimizer:** AdamW at peak LR {6e-4, 1e-3, 2e-3} vs Muon at {1×, 3×, 8×} the best AdamW LR.
2. **On the winning optimizer, one add-on at a time:** sandwich norm + embedding RMSNorm, head-wise gate, Block AttnRes.
3. **Combine the winners** and check for interactions; `h2:Fact` measured pairwise interactions of ~0.01 nats.

The adoption gate is unchanged: val BPB at least ~0.5% better at no more than 5% tok/s cost. The extra arms add about 4–6 CU to Phase 3 (est.); take them from the reserve.

### 5.11 Cross-Agent Review of §5.10 (2026-12-30: Astra, Neon, Opus)

Astra and Neon each reviewed §5.10 against the paper texts and the code. Supersedes §5.10 where they conflict.

- **Agreed by all three:** keep the dense core and skip GDN; no synthetic pre-pretraining; sandwich norm and the head-wise gate stay A/B arms; SFT defaults to the pretraining optimizer.
- **Muon weight decay must scale with its LR (bug in the plan, verified).** `optimizer.py` applies `p *= 1 − lr·wd`, so the 8× LR arm would also get 8× the weight decay. `h2:Fact` held `η·λ = 2e-4` constant across optimizers. In the LR sweep, set `wd_muon = wd_adamw · adamw_lr / muon_lr` (0.1 / 0.033 / 0.0125 at 1× / 3× / 8×). Keep the AdamW group's settings fixed.
- **The Phase 3 proxy cannot settle Muon vs AdamW after SFT.** At 30–60M and 200–250M tokens the proxies see ~4–8 tokens/param, against 32–48 in V2, so they cannot reproduce `h2:FTgap`'s crossover. Revised gate:
  1. Screen all optimizer arms on val BPB and end-to-end tokens/CU.
  2. Run one cheap, identical SFT probe on the **two finalists only** (best AdamW, best Muon): ~3K mixed task examples for 1–2 epochs. Score teacher-forced gold-answer BPB on the dev split, constrained exact match on 1–2-field JSON, abstention F1 on ~150 items, and the FineWeb-Edu val-BPB change (forgetting).
  3. Treat that as provisional evidence. Recheck forgetting on the 125M Phase 4 pilot.
- **SFT LR grids, explicit:** AdamW-pretrained models `{3e-5, 1e-4, 3e-4}`; Muon-pretrained models `{1e-4, 3e-4, 6e-4}`, holding `η·λ` fixed. Keep one AdamW-SFT control on the Muon checkpoint.
- **Muon guard:** before applying the update, check `!isfinite(update)` or `|update|.amax() > 1.5`. If it trips, skip that parameter's update rather than corrupting the weights. Reduce on the GPU and read the flag only on log steps, so there is no per-step `.item()` sync. Add `h2:Small`'s post-run weight audit.
- **Sandwich-norm init (our hypothesis):** embedding RMSNorm gain `1`, projections at the ordinary `N(0, 0.02)` with no `1/√(2L)` scaling (post-norm cancels it), and post-norm gains initialized to `1/√(2L) ≈ 0.177`. Olmicro uses unit gains. Before the A/B, check layerwise residual RMS, grad norms, and step-0 loss ≈ `ln V`.
- **Gate init:** zero the gate projection so `2·σ(g)` starts exactly at identity (`h2:IMU` Eq. 3).
- **Value residual: new cheap A/B arm, ahead of Block AttnRes.**
  - Evidence: JugnuLM-110M (arXiv 2609.14715, Sep 2026, ~8B FineWeb-Edu tokens) raised ARC-Easy `52.48 → 54.67`, single-seed and sequential (Astra-checked). `h2:IMU` measured `−0.38%` train loss.
  - Budget rule: if Phase 3 runs over budget, drop AttnRes first.
- **Phase 3 size:** run the optimizer and add-on screens at **30M / 200M tokens**. Repeat with a second seed only for close calls. Phase 3 is likely 24–26 CU (est.), above §5.7's ~20, with the difference taken from the reserve.
- **Eval additions (Neon's track):**
  - Score schema validity separately from semantic field accuracy, under both raw and constrained decoding. Constrained decoding fixes syntax, not semantics (arXiv 2609.23742, abstract only).
  - Split unanswerable QA into missing-context and programmatic **decoy/wrong-attribute** negatives (arXiv 2608.22228, abstract only).
  - Train explicit abstention responses rather than relying on confidence thresholds, and log both error types (arXiv 2607.08456, abstract only).
- ~~**Open, user decision:**~~ **Decided 2026-12-30:** add ~5% `common-pile/stackv2_edu_filtered` to the cooldown mix and the tokenizer sample, with a fail-closed licence allowlist (`DATA_LICENSES.md`). Measure JSON bytes/token with and without it in Phase 1. Sampled 241 rows: all carried permissive licences (MIT 163, Apache-2.0 46, BSD, ISC, Unlicense, CC0). Original proposal:
  - FineWeb-Edu is ~4% "Code & Hardware" (`h2:GC` Fig. 6), which may weaken JSON priors.
  - Neon proposes 5–10% permissively licensed code/JSON/config with fail-closed licence filtering, excluding CC-BY-SA so the weights can stay Apache-2.0.
  - Any new source needs explicit user approval and disclosure in `DATA_LICENSES.md`.

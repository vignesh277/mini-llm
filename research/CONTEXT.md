# Mini-LLM Project Research Context (Distilled from All 30 Papers: 2015 → Nov 2026)

> **Purpose:** This is the permanent engineering & learning knowledge base distilled from reading every PDF in [`research/`](./README.md) (`01` through `30`). Future sessions for **Stages 2–6** and **Beyond Stage 6** should treat this file as the authoritative architectural, training, and hyperparameter reference for our **1M–125M Colab Pro (200 CU)** Mini-LLM build.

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

---

### Stage 3 — Self-Attention & Baby GPT (~1–5M params, Colab T4, ~1–2 CU)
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
  - Track **Bits-Per-Byte (`BPB = NLL / UTF-8 bytes`)** (`23`) so perplexity stays directly comparable even if you change tokenizer vocab size!
  - Run **50 fixed story prompts** at `temp=0.0` (determinism) & `temp=0.8` (diversity) + quick n-gram overlap against training stories to verify genuine generation vs. memorization (`11`).

---

### Stage 5 — Pretraining at Scale (~125M params on FineWeb-Edu, Colab A100, ~50–70 CU)
*Grounded in: `03` AdamW, `04` GPT-2, `12` Chinchilla, `13` FineWeb-Edu, `16` Llama 3, `17` DeepSeek-V3, `19` SmolLM2, `23` Olmo 3*

- **Reference ~125M Config** (blending GPT-2 117M `04` + SmolLM2-135M `19` + Mini-Llama `10`/`16`):
  - `12–16` layers, `d_model = 768`, `12` Q heads / `4` KV heads (`head_dim = 64`), SwiGLU `d_ff = 2048`, Pre-RMSNorm + QK-Norm, RoPE, tied embeddings (`vocab = 16K–32K`), `seq_len = 1024–2048`.
- **Scaling & Token Budget (`12`, `19`):**
  - Chinchilla compute-optimal rule (`12`): `D_opt ≈ 20 × N` → for `125M`, **`~2.5B tokens`** (`C ≈ 6ND ≈ 1.88e18 FLOPs`).
  - SmolLM2-135M (`19`) proved small models keep gaining far beyond Chinchilla when trained on **single-stage, classifier-filtered high-quality data** (like **FineWeb-Edu**, which gives ~10× token efficiency on knowledge benchmarks over raw web text in `13`!).
  - **Keep pretraining data pure:** Exclude chat/QA dumps during Stage 5 (`23` Olmo 3) and avoid repeating any slice more than ~4–5 epochs (`19`, `23`).
- **The Colab Pro Killer Upgrade — Warmup-Stable-Decay (WSD) LR Schedule (`19` SmolLM2):**
  - Instead of locking yourself into a fixed-length cosine schedule upfront, use **WSD**:
    1. **Warmup:** ~500–2,000 steps linear ramp up to peak LR.
    2. **Stable:** Hold constant peak LR (small ~125M models tolerate & benefit from a higher peak LR: **`1e-3` to `3e-3`**, per SmolLM2-135M `19` vs. `3e-4` for 8B!). Checkpoint to Google Drive every N steps.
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
- **Curate for capacity, not raw volume (`14`, `15`, `19`):**
  - LIMA (`15`) & InstructGPT (`14`): ~1,000–5,000 diverse, clean, stylistically uniform examples beat 1M noisy/repetitive examples (and include **30+ multi-turn dialogues** to unlock conversation memory!).
  - **Capacity matching (`19` SmolLM2-135M):** Explicitly filter out ultra-complex tasks (multi-step tool-calling, long hard math proofs) that overwhelm a ~125M model so it learns crisp, reliable conversational helpfulness.
- **SFT Training & Checkpoint Selection (`14`, `15`):**
  - Re-enable **residual dropout (`0.1–0.2`)** (`14`, `15`; LIMA ramps `0.0 -> 0.2` across layers), cosine LR decay (`~1e-5` to `3e-4`), `2–5+` epochs.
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
| `15` | **LIMA** *(2023)* | Stage 6 | Superficial Alignment Hypothesis: 1,000 curated examples (+30 multi-turn) align a strong base model; dedicated EOT token; `temp=0.7, top_p=0.9, rep=1.2`. |
| `16` | **Llama 3** *(2024)* | Stages 2, 4–6 | Dense Transformer + GQA-8 + SwiGLU + RoPE `θ=500k` + doc-boundary masks + FP32 grad accum + LR-to-0 annealing + prompt-masked SFT & `0.2` NLL DPO. |
| `17` | **DeepSeek-V3** *(2024)* | Beyond 6 / 4–5 | MLA low-rank KV cache (`d_c=512`), aux-loss-free MoE (`256` experts, `±0.001` bias), `D=1` MTP (`λ=0.1–0.3`, 1.8× decode), fine-grained FP8. |
| `18` | **DeepSeek-R1** *(2025)* | Stage 6 / Beyond | Critic-free GRPO with rule-based accuracy + `<think>/<answer>` rewards unlocks self-reflection; SFT distillation transfers reasoning cleanly to small models. |
| `19` | **SmolLM2** *(2025)* | Stage 5–6 | **Direct 135M parallel:** GQA + single-stage classifier-filtered data + higher peak LR (`3e-3`) + **WSD schedule** (20% linear decay) + capacity-filtered SFT. |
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
- **Skip pure RLHF / pure RL-Zero at ~125M:** Multi-model PPO and pure RL self-evolution require strong large base models (`14`, `18`, `23`). Clean, capacity-matched **Stage 6 SFT** delivers 90%+ of the chat leap for a tiny fraction of the compute.

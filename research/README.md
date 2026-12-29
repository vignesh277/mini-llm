# Mini-LLM Research Library

A curated collection of **30 foundational & frontier LLM research papers** (2015–Nov 2026), numbered in the order they connect to our 6-stage build — plus the biggest 2024–2026 breakthroughs beyond Stage 6.

> **Project Context Synthesis:** Read [**`CONTEXT.md`**](./CONTEXT.md) for the distilled engineering blueprint, exact hyperparameters, and Stage 1–6 takeaways extracted from reading all 30 PDFs.
>
> **Downloading PDFs Locally:** Third-party PDFs are excluded from Git (`.gitignore`) to respect author copyrights and keep the repo lightweight. Run `python3 research/download_papers.py` to fetch all 30 papers locally directly from arXiv / OpenAI.

> **Beginner Tip — Don't read these upfront!**
> Academic ML papers look intimidating *before* you've coded the idea, and surprisingly readable *after*.
> Build each stage in code first, then skim the abstract, figures, and key section of its matching paper to deepen your intuition.

---

## Stage-by-Stage Reading Map

### Stage 1–2: Training Basics & Tokenization
| # | Paper (Official Link) | Why It Matters Here |
| :-: | :--- | :--- |
| `01` | [**Neural Machine Translation of Rare Words with Subword Units**](https://arxiv.org/abs/1508.07909) *(Sennrich et al., 2015)* | Introduced **Byte-Pair Encoding (BPE)** to NLP — the exact algorithm we implement from scratch in **Stage 2**. |
| `03` | [**Decoupled Weight Decay Regularization (AdamW)**](https://arxiv.org/abs/1711.05101) *(Loshchilov & Hutter, 2017)* | The `torch.optim.AdamW` optimizer we use from Stage 1 all the way through Stage 6. |

### Stage 3: Attention & Baby GPT
*Stage 3A (the small MLP character model that bridges Stage 1 and attention) has no paper here; it follows Karpathy's `makemore` MLP lesson.*

| # | Paper (Official Link) | Why It Matters Here |
| :-: | :--- | :--- |
| `02` | [**Attention Is All You Need**](https://arxiv.org/abs/1706.03762) *(Vaswani et al., 2017)* | The landmark paper that invented the **Transformer** and Scaled Dot-Product Self-Attention (`Q`, `K`, `V`). |
| `04` | [**Language Models are Unsupervised Multitask Learners (GPT-2)**](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf) *(Radford et al., 2019)* | Defined the decoder-only **GPT** architecture + byte-level BPE blueprint behind our **Stage 3 Baby GPT**. |

### Stage 4: Modern LLM Architecture (Mini-Llama)
| # | Paper (Official Link) | Why It Matters Here |
| :-: | :--- | :--- |
| `05` | [**Root Mean Square Layer Normalization (RMSNorm)**](https://arxiv.org/abs/1910.07467) *(Zhang & Sennrich, 2019)* | Simpler, faster replacement for LayerNorm used in Llama, Gemma, and Qwen. |
| `06` | [**GLU Variants Improve Transformer (SwiGLU)**](https://arxiv.org/abs/2002.05202) *(Shazeer, 2020)* | Short (5-page!) paper introducing the gated feed-forward block that beats ReLU/GELU. |
| `07` | [**RoFormer: Enhanced Transformer with Rotary Position Embedding (RoPE)**](https://arxiv.org/abs/2104.09864) *(Su et al., 2021)* | Encodes token positions by rotating Q/K vectors — standard in virtually every modern LLM. |
| `08` | [**FlashAttention: Fast and Memory-Efficient Exact Attention**](https://arxiv.org/abs/2205.14135) *(Dao et al., 2022)* | How PyTorch's `scaled_dot_product_attention` runs exact attention way faster with less GPU VRAM. |
| `09` | [**GQA: Training Generalized Multi-Query Transformer Models**](https://arxiv.org/abs/2305.13245) *(Ainslie et al., 2023)* | Shares K/V heads across query groups to shrink the **KV-cache** during text generation. |
| `10` | [**LLaMA: Open and Efficient Foundation Language Models**](https://arxiv.org/abs/2302.13971) *(Touvron et al., 2023)* | Combines RMSNorm + RoPE + SwiGLU into the clean, modern recipe we build in **Stage 4**. |
| `11` | [**TinyStories: How Small Can Language Models Be and Still Speak Coherent English?**](https://arxiv.org/abs/2305.07759) *(Eldan & Li, 2023)* | Shows that even 10M–50M param models can write fluent stories when trained on clean synthetic data — our **Stage 4 dataset**. |

### Stage 5: Pretraining at Scale
| # | Paper (Official Link) | Why It Matters Here |
| :-: | :--- | :--- |
| `12` | [**Training Compute-Optimal Large Language Models (Chinchilla)**](https://arxiv.org/abs/2203.15556) *(Hoffmann et al., 2022)* | Established the ~20 tokens-per-parameter rule that guides how many tokens we train our 125M model on. |
| `13` | [**The FineWeb Datasets: Decanting the Web for the Finest Text Data at Scale**](https://arxiv.org/abs/2406.17557) *(Penedo et al., 2024)* | Explains **FineWeb-Edu** (studied for its filtering methods only; **not used** as training data, see `DATA_LICENSES.md`) and why data quality beats raw token count. |

### Stage 6: Chat Fine-Tuning (SFT & Alignment)
| # | Paper (Official Link) | Why It Matters Here |
| :-: | :--- | :--- |
| `14` | [**Training language models to follow instructions with human feedback (InstructGPT)**](https://arxiv.org/abs/2203.02155) *(Ouyang et al., 2022)* | The blueprint that turned base autocomplete models into instruction-following assistants (ChatGPT's ancestor). |
| `15` | [**LIMA: Less Is More for Alignment**](https://arxiv.org/abs/2305.11206) *(Zhou et al., 2023)* | Very readable paper showing that ~1,000 carefully curated chat examples are enough to align a strong **65B** base model. Read it for the concepts; our 125M model needs a much larger chat dataset in **Stage 6** (see `19` SmolLM2). |

### Beyond Stage 6: Modern Frontier & Small-LLM Advances (2024–2025)
| # | Paper (Official Link) | Why It Matters Here |
| :-: | :--- | :--- |
| `16` | [**The Llama 3 Herd of Models**](https://arxiv.org/abs/2407.21783) *(Meta, Jul 2024)* | Complete modern engineering handbook for pretraining, scaling, and post-training dense LLMs. |
| `17` | [**DeepSeek-V3 Technical Report**](https://arxiv.org/abs/2412.19437) *(DeepSeek-AI, Dec 2024)* | Frontier efficiency leaps: **Multi-Head Latent Attention (MLA)**, Mixture-of-Experts (MoE), Multi-Token Prediction, and FP8 training. |
| `18` | [**DeepSeek-R1: Incentivizing Reasoning Capability via RL**](https://arxiv.org/abs/2501.12948) *(DeepSeek-AI, Jan 2025)* | Shows how "thinking" / reasoning models emerge via reinforcement learning (GRPO) — and how reasoning distills into small models. |
| `19` | [**SmolLM2: When Smol Goes Big**](https://arxiv.org/abs/2502.02737) *(Hugging Face, Feb 2025)* | Directly about training ultra-capable **135M–1.7B** tiny LLMs (right at our Stage 5 scale!) using smart multi-stage data curation. |
| `20` | [**Gemma 3 Technical Report**](https://arxiv.org/abs/2503.19786) *(Google DeepMind, Mar 2025)* | Compact 1B–27B models using **local/global attention** to shrink KV-cache memory plus knowledge distillation. |
| `21` | [**Qwen3 Technical Report**](https://arxiv.org/abs/2505.09388) *(Alibaba Qwen, May 2025)* | Covers 0.6B–235B dense & MoE models with a unified **thinking vs. non-thinking** mode and inference-time thinking budgets. |
| `22` | [**DeepSeek-V3.2: Pushing the Frontier of Open LLMs**](https://arxiv.org/abs/2512.02556) *(DeepSeek-AI, Dec 2025)* | Introduces **DeepSeek Sparse Attention (DSA)** for fast long-context inference and large-scale agentic RL synthesis. |
| `23` | [**Olmo 3**](https://arxiv.org/abs/2512.13961) *(Allen Institute for AI, Dec 2025)* | Fully open end-to-end training & reasoning recipe documenting pretraining, annealing, SFT, DPO, and RLVR. |

### Cutting Edge (2026)
| # | Paper (Official Link) | Why It Matters Here |
| :-: | :--- | :--- |
| `24` | [**mHC: Manifold-Constrained Hyper-Connections**](https://arxiv.org/abs/2512.24880) *(DeepSeek-AI, Dec 2025 / Jan 2026)* | Upgrades the classic `x + F(x)` residual connection into multi-stream constrained hyper-connections for better scaling stability. |
| `25` | [**GLM-5: from Vibe Coding to Agentic Engineering**](https://arxiv.org/abs/2602.15763) *(Z.ai & Tsinghua, Feb 2026)* | Shows how 2026 open models scale from chat into long-horizon agentic coding & software engineering. |
| `26` | [**Attention Residuals**](https://arxiv.org/abs/2603.15031) *(Kimi Team / Moonshot AI, Mar 2026)* | Replaces fixed residual additions across Transformer depth with learned softmax attention over earlier layers. |
| `27` | [**Mamba-3: Improved Sequence Modeling using State Space Principles**](https://arxiv.org/abs/2603.15569) *(Mar 2026)* | Leading 2026 State-Space Model (SSM) alternative/hybrid to Transformer attention with linear-time sequence scaling. |
| `28` | [**Gemma 4 Technical Report**](https://arxiv.org/abs/2607.02770) *(Google DeepMind, Jul 2026)* | Latest compact & edge-friendly open model family with modern KV-cache sharing and efficiency tricks. |
| `29` | [**Matryoshka Language Model Suites**](https://arxiv.org/abs/2608.09703) *(Aug 2026)* | Nests multiple model sizes (e.g., 500M / 1.5B / 3B) inside one jointly trained architecture — great for small-model efficiency & speculative decoding. |
| `30` | [**MemOnce: A Scalable Memory Architecture for Large Language Models**](https://arxiv.org/abs/2611.27973) *(Nov 2026)* | Brand-new memory architecture tackling the KV-cache wall for long-context inference on constrained hardware. |

---

## Best 4 Papers to Start With (Most Beginner-Friendly)
1. **TinyStories (`11`)** — fun, intuitive, full of generated story examples.
2. **SwiGLU (`06`)** — only 5 pages and crystal clear.
3. **LIMA (`15`)** — minimal heavy math, big conceptual insight into how chat models work.
4. **SmolLM2 (`19`)** — modern, super practical look at how to squeeze maximum smarts out of a ~135M parameter model.

## Optional V2 reading list

Run `python3 research/download_papers.py --v2` to fetch only these seven local
`v2_*.pdf` files. The default command and numbered 01–30 syllabus stay unchanged.
These are research questions for the next run, separate from the original synthesis.

| Priority | Paper | What to investigate |
| --- | --- | --- |
| 1 | [L20-Edu-135M](https://arxiv.org/abs/2606.22189) | Compare a deeper, narrower model with our 16-layer baseline at equal compute. The study used about 13B tokens on an L20, so its results do not predict our L4 run. |
| 2 | [The Common Pile v0.1](https://arxiv.org/abs/2506.05209) | Inspect the mix and filtering behind our default corpus. Follow [the project data policy](../DATA_LICENSES.md) for source selection. |
| 3 | [Instruction-Following Evaluation (IFEval)](https://arxiv.org/abs/2311.07911) | Define held-out checks for requested formats and lengths before SFT. Score factual correctness separately. |
| 4 | [Muon is Scalable for LLM Training](https://arxiv.org/abs/2502.16982) | Compare Muon plus AdamW with AdamW using the same batches. Track validation BPB and elapsed compute units. |
| 5 | [Gated Attention for Large Language Models](https://arxiv.org/abs/2505.06708) | Test an output gate in isolation. The dense experiments used 1.7B parameters, so measure the benefit at our scale. |
| 6 | [Anatomical Heterogeneity in Transformer Language Models](https://arxiv.org/abs/2603.19348) | Study layer sensitivity in SmolLM2-135M before proposing changes to layer allocation. |
| 7 | [Physics of Language Models, Part 4.2 — Canon Layers at Scale](https://arxiv.org/abs/2611.24963) | Examine which evaluations detect benefits from local convolutions and whether the extra cost is justified. |

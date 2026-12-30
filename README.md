# Mini-LLM From Scratch (Ship First, Master Every Line)

A modern decoder-only Large Language Model built from first principles in pure PyTorch — zero high-level training wrappers, MIT-licensed code, and a fully disclosed **`FineWeb-Edu` (ODC-By) + `OASST1/2`** data track designed for a single **Google AI Pro (200 CU)** Colab GPU.

- **Visual Architecture:** Open [`docs/HLD.html`](docs/HLD.html) for inline SVG diagrams of the end-to-end pipeline, Mini-Llama tensor shapes, intra-document causal masking, WSD schedule, SFT `-100` masking, and 200-CU plan.
- **Data & Licensing:** See [`DATA_LICENSES.md`](DATA_LICENSES.md) and [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
- **Agent Collaboration:** See [`AGENTS.md`](AGENTS.md) and [`changelog/`](changelog/).

---

## Goal & Honest Expectations

**The goal is to ship a clean, verifiable modern LLM stack first — and understand every line deeply enough to defend it in an interview.**

- **Architecture (2024–2026 frontier core):** Byte-level BPE (256 UTF-8 bytes, 0 `<UNK>`), Pre-RMSNorm, per-head **QK-Norm**, **RoPE**, **Grouped-Query Attention (GQA)** with FlashAttention (`SDPA`) + explicit-math toggle, bias-free **SwiGLU**, tied embeddings, preallocated **KV-Cache**, intra-document causal masking, **WSD** (Warmup-Stable-Decay) LR schedule, optional **Muon** optimizer, and assistant-only `-100` SFT masking.
- **Scale reality:** On a 200 CU Colab budget (~2.5B tokens est. at 125M, vs. SmolLM2-135M's 2T tokens), expect fluent English and useful performance on **narrow, verifiable SFT tasks** — not a factually reliable general chatbot.
- **Compute numbers are estimates `(est.)` until measured live** with `scripts/benchmark_gpu.py` on your account's `L4`, `A100`, or `G4` GPU. Real observed runs are recorded in [`research/MEASUREMENTS.md`](research/MEASUREMENTS.md).

---

## First Run Results (`30m` Mini-Llama on Colab `L4`, 2026-12-29)

First end-to-end verification run (`26.7M` params, `8,192` byte-level BPE vocab, `65.5M` TinyStories tokens, `bfloat16` + `torch.compile`, `~96k tok/s` at `2.73 CU/hr` ≈ `< 1 CU` total) followed by 2-epoch `OASST2` SFT (`640` steps) — full provenance in [`research/MEASUREMENTS.md`](research/MEASUREMENTS.md):

![Mini-LLM 30M Pretraining Curves on TinyStories](docs/assets/pretrain_30m_tinystories.png)

![Mini-LLM 30M Base vs SFT Comparison](docs/assets/sft_30m_base_vs_sft.png)

---

## Fast-Track Stack & Roadmap Status

| Track / Stage | Component | What's Built | Compute (est.) | Status |
| :---: | :--- | :--- | :--- | :---: |
| **Stage 1** | **Autograd & Bigram LM** | Zero-dependency pure-Python `Value` autograd + Bigram LM + PyTorch bridge notebook | Local CPU (0 CU) | **Built** |
| **Fast-Track 1** | **Tokenizer (`minillm.tokenizer`)** | Rust byte-level BPE + pure-Python `EducationalBPE` parity + special-token escaping + SFT chat masking | Local CPU (0 CU) | **Built** |
| **Fast-Track 2** | **Modern Mini-Llama (`minillm.model`)** | Pre-RMSNorm, QK-Norm, RoPE, GQA, SDPA/explicit toggle, KV-Cache, doc-boundary mask (`tiny`/`30m`/`60m`/`125m`) | Local CPU / GPU | **Built** |
| **Fast-Track 3** | **Shards & WSD Pretrainer (`minillm.data`, `minillm.training`)** | `uint16` shards + manifest, `Common Pile v0.1` / `TinyStories` streaming, AdamW/Muon + WSD, atomic local→Drive checkpoints, exact BPB | Colab `L4`/`A100`/`G4` (pilot first) | **Built** |
| **Fast-Track 4** | **SFT, Generation & Colab Launcher (`minillm.inference`, `scripts/`)** | `OASST1/2` tree builder, assistant-masked SFT, KV-cache decode, `tokens/CU` benchmarker, thin Colab notebook | Colab GPU (~5–10 CU) | **Built** |
| **Deferred** | **Stages 3A & 3B (Optional Deep-Dive)** | Standalone MLP LM & classic GPT-2 attention heatmap lessons (deferred until after shipping) | CPU / `T4` | Deferred |

*(Per `AGENTS.md`, `Built` = implemented + locally verified on CPU; only you mark a stage **Done** after answering its Interview-Ready Checklist without notes.)*

---

## Project Layout

```text
mini-llm/
├── AGENTS.md                         # Canonical rules for Gemini, GPT, and Claude agents
├── DATA_LICENSES.md                  # Dataset provenance, licenses & disallowed sources
├── THIRD_PARTY_NOTICES.md            # MIT/Apache upstream notices (incl. micrograd)
├── LICENSE                           # MIT License (code, notebooks, original notes)
├── pyproject.toml                    # Python >=3.10, tokenizers<1.0, unpinned torch
├── docs/
│   └── HLD.html                      # Visual High-Level Design with inline SVG diagrams
├── changelog/                        # Per-agent build logs (what, why, interfaces, checks)
├── notebooks/
│   ├── 01_how_neural_nets_learn.ipynb
│   └── 02_colab_train_and_chat.ipynb # Thin Colab Pro launcher (benchmark -> train -> chat)
├── research/
│   ├── README.md                     # Stage-mapped index of 30 LLM papers (2015–2026)
│   ├── CONTEXT.md                    # Distilled paper hypotheses & engineering notes
│   └── download_papers.py            # Fetches the 30 PDFs locally (PDFs are gitignored)
├── scripts/                          # Thin CLI entrypoints for local CPU & Colab Pro
│   ├── train_tokenizer.py
│   ├── prepare_shards.py
│   ├── pretrain.py
│   ├── sft.py
│   ├── chat.py
│   └── benchmark_gpu.py
├── src/
│   ├── stage1/                       # Untouched zero-dependency Stage 1 lesson
│   └── minillm/
│       ├── config.py                 # ModelConfig (tiny/30m/60m/125m), TrainConfig, SFTConfig
│       ├── tokenizer/                # bpe.py, chat.py
│       ├── model/                    # layers.py, transformer.py
│       ├── data/                     # pretrain_datasets.py, shards.py, sft_datasets.py
│       ├── training/                 # checkpoint.py, optimizer.py, pretrain.py, sft.py
│       └── inference/                # generate.py, eval.py
└── tests/                            # Local CPU pytest verification suite
```

---

## Quick Start

### 1. Stage 1 (Zero Dependencies)
```bash
python3 src/stage1/autograd.py
python3 src/stage1/bigram_lm.py
```

### 2. Local CPU Verification & `--smoke` Runs (0 CU)
```bash
# Create local CPU venv (keeps torch CPU-only locally; Colab uses preinstalled CUDA torch)
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python --index-url https://download.pytorch.org/whl/cpu \
  --extra-index-url https://pypi.org/simple --index-strategy unsafe-best-match \
  torch numpy "tokenizers>=0.19,<1.0" datasets pytest nbformat matplotlib
uv pip install --python .venv/bin/python -e . --no-deps

# Run full unit & parity suite
.venv/bin/pytest -v

# Run end-to-end CPU smoke tests (<60s each)
.venv/bin/python scripts/pretrain.py --smoke --out-dir runs/smoke_pretrain
.venv/bin/python scripts/sft.py --smoke --out-dir runs/smoke_sft
```

### 3. Train on Google Colab Pro (200 CU)
1. Upload [`notebooks/02_colab_train_and_chat.ipynb`](notebooks/02_colab_train_and_chat.ipynb) to Colab and select `L4`, `A100`, or `G4 GPU`.
2. Run **Cell 4 (`scripts/benchmark_gpu.py`)** first with your live CU/hr from `Runtime -> View resources` to measure real end-to-end `tokens/CU` before committing the Stage 5 budget.
3. Run tokenizer → `uint16` shards on local Colab SSD → resumable WSD pretraining (syncing checkpoints to Google Drive) → `OASST1/2` SFT → `scripts/chat.py`.

---

## Interview-Ready Checklist (Your "Done" Gate)

| Area | You should be able to explain without notes |
| :---: | :--- |
| **Stage 1** | What does `loss.backward()` do? Why is step-0 loss ≈ `ln(vocab_size)`? Why `+=` for gradients? What does temperature change? |
| **Tokenizer** | Why 256 UTF-8 bytes instead of chars/words? How does BPE pick merges? Why escape literal special tokens? How does vocab size trade off embedding params vs. sequence length? |
| **Model** | What do Pre-RMSNorm, QK-Norm, RoPE, SwiGLU, and GQA each solve? Why rotate Q/K *before* caching K? Why intra-document causal masking? |
| **Pretraining** | How do `uint16` shards + `np.memmap` feed a GPU? Why WSD cooldown on a Colab budget? How does safe Drive resume preserve exact trajectories? Why is `BPB = summed_NLL / (UTF8_bytes * ln 2)`? |
| **SFT & Chat** | Why mask everything except assistant turns + `<|turn_end|>` to `-100`? Why truncate *before* shifting? Why can SFT val loss rise while chat quality improves? Where does a 125M model fail, and why? |

## License

Code, notebooks, and original study notes are released under the [MIT License](LICENSE). Third-party notices live in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md); external datasets belong to their respective licenses documented in [`DATA_LICENSES.md`](DATA_LICENSES.md).

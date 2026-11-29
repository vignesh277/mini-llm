# Mini-LLM From Scratch (Learn While Building)

A progressive, hands-on project to learn deep learning and Large Language Models by building a genuine modern mini-LLM from first principles — starting with zero ML dependencies and scaling up to a ~125M-parameter chat model trained on Colab Pro.

## Learning Roadmap & Compute Budget

> **Colab Pro Tip:** Keep your Colab runtime on **CPU (`~0.08 CU/hr`)** for Stages 1–2 and while debugging code. Only switch to **L4 / A100** when running real training loops in Stages 4–6.

| Stage | Topic | Core Concepts You Learn | What You Build | Compute Needed | Status |
| :---: | :--- | :--- | :--- | :--- | :---: |
| **1** | **How Neural Networks Learn** | Logits, softmax, cross-entropy loss, numerical gradients, backpropagation (`autograd`), gradient descent, PyTorch tensors | Pure-Python autograd engine + Bigram next-character LM (pure Python & PyTorch) | Local CPU or Colab CPU (~0 CU) | **Ready** |
| **2** | **Tokenization** | Why characters/words fail, UTF-8 bytes, Byte-Pair Encoding (BPE), special tokens | Working BPE tokenizer trained from scratch | Local CPU or Colab CPU (~0 CU) | Next |
| **3** | **Attention & Baby GPT** | Embeddings, positional info, Q/K/V self-attention, causal masking, multi-head attention, residuals, LayerNorm | ~1–5M param Transformer trained on text | Colab T4 (~1–2 CU) | Planned |
| **4** | **Modern LLM (Mini-Llama)** | RMSNorm, RoPE, SwiGLU, Grouped-Query Attention, FlashAttention (`SDPA`), `bf16`, KV-cache | ~30–50M param mini-Llama trained on *TinyStories* | Colab L4 / A100 (~10–15 CU) | Planned |
| **5** | **Pretraining at Scale** | Chinchilla scaling laws, gradient accumulation, streaming *FineWeb-Edu*, Drive checkpointing, perplexity | ~125M param general-knowledge base LLM | Colab A100 (~50–70 CU) | Planned |
| **6** | **Chat Fine-Tuning (SFT)** | Base vs. instruct models, chat templates, assistant-only loss masking, temperature & top-p sampling | Conversational mini-LLM you can chat with | Colab A100 (~5–10 CU) | Planned |

## Project Layout

```text
mini-llm/
├── .gitignore
├── LICENSE                              # MIT License
├── README.md
├── notebooks/
│   └── 01_how_neural_nets_learn.ipynb   # Upload to Colab (or open via Drive/GitHub)
├── research/
│   ├── README.md                        # Stage-mapped index of 30 LLM papers (2015–2026)
│   ├── CONTEXT.md                       # Distilled engineering blueprint & hyperparameters
│   └── download_papers.py               # Fetches the 30 PDFs locally (PDFs are gitignored)
└── src/
    └── stage1/
        ├── __init__.py
        ├── autograd.py                  # ~100-line pure-Python autograd engine (Value)
        └── bigram_lm.py                 # Pure-Python Bigram LM trained with our autograd
```

## Quick Start — Stage 1

### Option A: Run locally (zero dependencies!)
```bash
cd /home/vignesh-6902/Documents/mini-llm
python3 src/stage1/autograd.py
python3 src/stage1/bigram_lm.py
```

### Option B: Run in Google Colab (recommended for the full lesson + PyTorch bridge)
1. Keep your Colab runtime set to **CPU** (no GPU needed for Stage 1).
2. Upload `notebooks/01_how_neural_nets_learn.ipynb` to [Google Colab](https://colab.research.google.com/) (`File -> Upload notebook`).
3. Run the cells top to bottom and try the experiments at the end!

## Acknowledgments, Credits & Contributing

- **Research Papers:** Every stage builds on landmark open ML research — full citations and official links live in [`research/README.md`](research/README.md), with distilled project notes in [`research/CONTEXT.md`](research/CONTEXT.md). Third-party PDFs are intentionally excluded from Git; run `python3 research/download_papers.py` to download them locally from arXiv / OpenAI.
- **Educational Inspirations:** Stage 1's pure-Python scalar autograd (`Value`) and Bigram progression are inspired by [Andrej Karpathy's `micrograd`](https://github.com/karpathy/micrograd) and [`makemore`](https://github.com/karpathy/makemore), paired with [3Blue1Brown's Neural Networks series](https://www.youtube.com/playlist?list=PLZHQObOWTQDNU6R1_67000Dx_ZCJB-3pi).
- **Datasets:** External datasets used across stages (Tiny Shakespeare, TinyStories, FineWeb-Edu, etc.) remain subject to their respective licenses and are downloaded at runtime rather than committed to this repository.
- **Contributing:** This is a personal learn-in-public project — issues, typo fixes, clearer explanations, and suggestions are always welcome!

## License

Code, notebooks, and original study notes in this repository are released under the [MIT License](LICENSE). Third-party research papers and external datasets belong to their respective authors and licenses.

# Mini-LLM From Scratch (Learn While Building)

A progressive, hands-on project to learn deep learning and Large Language Models by building a small modern LLM from first principles — starting with zero ML dependencies and scaling up to a ~125M-parameter chat model trained on Colab Pro.

## Goal & Honest Expectations

**The goal is understanding, not a competitive model.** Every component (autograd, tokenizer, attention, the modern Llama-style block, the pretraining loop, chat fine-tuning) is written and trained by hand so that each design choice can be explained and defended.

What the final model will and won't be:

- **Budget:** ~2.5B training tokens on a single Colab A100. For comparison, SmolLM2-135M (the closest published model of this size) was trained on **2 trillion** tokens — roughly 800× more.
- **Expect:** fluent, grammatical English and a chat model that stays roughly on topic.
- **Don't expect:** reliable facts, reasoning, or instruction-following. It will often be confidently wrong. That is normal at this scale and does not make the project less valid.

## Learning Roadmap & Compute Budget

> **Colab Pro Tip:** Keep your Colab runtime on **CPU** for Stages 1–2 and while debugging code. Only switch to **L4 / A100** when running real training loops in Stages 4–6.
>
> **Compute numbers below are estimates, not measurements.** Measure tokens/second in Stage 4 before committing to the Stage 5 token budget.

| Stage | Topic | Core Concepts You Learn | What You Build | Compute Needed (est.) | Status |
| :---: | :--- | :--- | :--- | :--- | :---: |
| **1** | **How Neural Networks Learn** | Logits, softmax, cross-entropy loss, numerical gradients, backpropagation (`autograd`), gradient descent, PyTorch tensors | Pure-Python autograd engine + Bigram next-character LM (pure Python & PyTorch) | Local CPU or Colab CPU (~0 CU) | **Built** |
| **2** | **Tokenization** | Why characters/words fail, UTF-8 bytes, Byte-Pair Encoding (BPE), special tokens | BPE tokenizer trained from scratch, **verified against a fast library** (the fast one is used for the big Stage 5 corpus) | Local CPU or Colab CPU (~0 CU) | Next |
| **3A** | **From Lookup Table to Neural Net** | Embeddings, multi-token context window, hidden layers, weight initialization, train/validation split, overfitting | Small MLP character LM (first in our own autograd, then PyTorch) | Local CPU or Colab CPU (~0 CU) | Planned |
| **3B** | **Attention & Baby GPT** | Positional info, Q/K/V self-attention, causal masking, multi-head attention, residuals, LayerNorm | ~1–5M param Transformer trained on text | Colab T4 (~1–2 CU) | Planned |
| **4** | **Modern LLM (Mini-Llama)** | RMSNorm, RoPE, SwiGLU, Grouped-Query Attention, FlashAttention (`SDPA`), `bf16`, KV-cache, **learning-rate sweep, throughput measurement** | ~30–50M param mini-Llama trained on *TinyStories* | Colab L4 / A100 (~10–15 CU) | Planned |
| **5** | **Pretraining at Scale** | Chinchilla scaling laws, gradient accumulation, **pre-tokenized data shards, resumable training script**, Drive checkpointing, perplexity | ~125M param base LLM trained on *FineWeb-Edu* | Colab A100 (~50–70 CU) | Planned |
| **6** | **Chat Fine-Tuning (SFT)** | Base vs. instruct models, chat templates, assistant-only loss masking, temperature & top-p sampling | Conversational mini-LLM, fine-tuned on a **large filtered chat dataset** (SmolTalk-style, not a tiny curated set) | Colab A100 (~5–10 CU) | Planned |

## Interview-Ready Checklist

A stage is only "done" when you can answer its questions out loud, without notes, and point at the code you wrote for it.

| Stage | You should be able to explain |
| :---: | :--- |
| **1** | What does `loss.backward()` actually do? Why is the starting loss about `ln(vocab_size)`? Why do gradients accumulate with `+=`? What does temperature change when sampling? |
| **2** | Why subword tokens instead of characters or words? How does BPE training pick merges? Why start from bytes? How does vocab size trade off against sequence length and embedding parameters? |
| **3A** | What is an embedding? Why does a bigger context window help, and why does an MLP scale badly with it? What does a gap between train and validation loss tell you? |
| **3B** | What are Q, K and V? Why divide by `sqrt(d_k)`? What does the causal mask do? Why residual connections and normalization? Why is attention `O(n²)`? |
| **4** | What do RMSNorm, RoPE, SwiGLU and GQA each replace, and why? What does a KV-cache save? Why `bf16`? How did you choose the learning rate? |
| **5** | How did you pick the model size and token budget? How does the data pipeline work? How does training resume after a disconnect? What is perplexity, and what was yours? |
| **6** | What is the difference between a base model and a chat model? Why mask the loss on user turns? Why can validation loss rise while chat quality improves? Where does your model fail, and why? |

**What you can truthfully put on a resume once all six stages are finished** (fill in your own measured numbers):

> Built and trained a ~125M-parameter decoder-only Transformer language model from scratch in PyTorch — custom BPE tokenizer, RoPE, RMSNorm, SwiGLU, grouped-query attention — pretrained on ~2.5B tokens of FineWeb-Edu on a single A100 and fine-tuned for chat with supervised fine-tuning.

Being able to say precisely where the model is weak, and why (token budget, model size), is a stronger interview answer than claiming it is good.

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
│   ├── CONTEXT.md                       # Distilled engineering notes & starting hyperparameters
│   └── download_papers.py               # Fetches the 30 PDFs locally (PDFs are gitignored)
└── src/
    └── stage1/
        ├── __init__.py
        ├── autograd.py                  # ~100-line pure-Python autograd engine (Value)
        └── bigram_lm.py                 # Pure-Python Bigram LM trained with our autograd
```

## Quick Start — Stage 1

### Option A: Run locally (zero dependencies!)
From the repository root:
```bash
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

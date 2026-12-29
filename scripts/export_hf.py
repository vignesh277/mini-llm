"""
Export weights-only Mini-LLM artifacts (stripping optimizer states) and optionally upload to Hugging Face Hub.

Produces a clean, lightweight folder containing:
  - `model.safetensors` (if `safetensors` is installed) or `model.pt` (bf16/fp16/fp32 weights only)
  - `config.json` (ModelConfig + metadata)
  - `tokenizer.json` (exact matching MiniTokenizer)
  - `README.md` (honest Hugging Face Model Card with dataset attribution & limitations)

Example (run on cheap Colab CPU runtime — no GPU needed):
    python3 scripts/export_hf.py \
        --checkpoint /content/drive/MyDrive/mini-llm-runs/sft_30m/final.pt \
        --tokenizer /content/drive/MyDrive/mini-llm-runs/tokenizer_tinystories_8192.json \
        --out-dir /content/hf_export_30m \
        --model-name minillm-30m-tinystories-sft \
        --pretrain-dataset "roneneldan/TinyStories (CDLA-Sharing-1.0, 65.5M tokens)" \
        --sft-dataset "OpenAssistant/oasst2 (Apache-2.0, 2 epochs / 640 steps)" \
        --val-bpb 0.576 \
        --repo-id vignesh277/minillm-30m-tinystories
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch  # noqa: E402

from minillm.tokenizer import MiniTokenizer  # noqa: E402
from minillm.training.checkpoint import load_model_from_checkpoint  # noqa: E402

DTYPE_MAP = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}


def build_model_card(args: argparse.Namespace, num_params: int, cfg_dict: dict, weight_file: str) -> str:
    val_bpb_line = f"- **Pretraining Validation BPB:** `{args.val_bpb}` bits/byte (exact UTF-8)\n" if args.val_bpb else ""
    sft_line = f"- **SFT Dataset:** {args.sft_dataset}\n" if args.sft_dataset else ""
    return f"""---
license: {args.license}
library_name: pytorch
tags:
  - from-scratch
  - educational
  - decoder-only-transformer
  - mini-llm
---

# {args.model_name}

An educational modern decoder-only Transformer (`{num_params:,}` parameters) built and trained from scratch in pure PyTorch — no high-level training frameworks or borrowed pretrained weights.

- **Codebase (MIT License):** https://github.com/vignesh277/mini-llm
- **Architecture:** Pre-RMSNorm, per-head QK-Norm, RoPE, Grouped-Query Attention (`{cfg_dict['n_heads']}Q / {cfg_dict['n_kv_heads']}KV`), FlashAttention (`SDPA`), bias-free SwiGLU, tied embeddings (`vocab_size={cfg_dict['vocab_size']}`, `max_seq_len={cfg_dict['max_seq_len']}`).
- **Pretraining Dataset:** {args.pretrain_dataset}
{sft_line}{val_bpb_line}- **Weights File:** `{weight_file}` (`{args.dtype}`, weights-only; optimizer states stripped).

## Honest Expectations & Limitations

This is a **small educational/research checkpoint** built to learn and verify modern LLM engineering end-to-end on a single Google Colab GPU.

- It demonstrates clean pretraining dynamics (WSD cooldown) and assistant-style formatting after SFT.
- It is **not** factually reliable, does **not** perform dependable reasoning or arithmetic, and should not be used for production or high-stakes tasks.
- Greedy decoding (`temperature=0`) can enter repetition loops; use `temperature=0.7`, `top_p=0.9`, `repetition_penalty=1.1–1.2`.

## Quick Inference (From Repo)

```bash
git clone https://github.com/vignesh277/mini-llm.git && cd mini-llm
pip install -e . --no-deps
python3 scripts/chat.py --checkpoint {weight_file} --tokenizer tokenizer.json --temperature 0.7 --top-p 0.9 --repetition-penalty 1.2
```

## Licensing & Attribution

- Code and original notes are released under the **MIT License**.
- Upstream datasets belong to their respective creators and licenses (see `DATA_LICENSES.md` in the repository).
"""


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--tokenizer", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--model-name", required=True)
    p.add_argument("--pretrain-dataset", required=True)
    p.add_argument("--sft-dataset", default=None)
    p.add_argument("--val-bpb", default=None)
    p.add_argument("--license", default="mit")
    p.add_argument("--dtype", choices=sorted(DTYPE_MAP), default="bfloat16")
    p.add_argument("--repo-id", default=None, help="Optional HF repo ID (e.g. vignesh277/minillm-30m-tinystories) to upload.")
    p.add_argument("--private", action="store_true", help="Create HF repo as private.")
    args = p.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    dtype = DTYPE_MAP[args.dtype]
    model, model_cfg, ckpt = load_model_from_checkpoint(args.checkpoint, device="cpu", dtype=dtype)
    tok = MiniTokenizer.load(args.tokenizer)
    ckpt_tok = ckpt.get("tokenizer_sha256") or ""
    if ckpt_tok and ckpt_tok != tok.fingerprint():
        raise SystemExit("Tokenizer fingerprint does not match the checkpoint's tokenizer")

    state = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    # Save compact inference-ready checkpoint compatible with `load_model_from_checkpoint` AND optional safetensors.
    weights_pt = out / "model.pt"
    torch.save(
        {
            "version": 1,
            "step": ckpt.get("step", 0),
            "tokens_seen": ckpt.get("tokens_seen", 0),
            "model_config": model_cfg.to_dict(),
            "model": state,
            "tokenizer_sha256": tok.fingerprint(),
            "git_sha": ckpt.get("git_sha", "unknown"),
        },
        weights_pt,
    )
    weight_file = "model.pt"
    try:
        from safetensors.torch import save_file as save_safetensors

        # Tied lm_head shares storage with tok_emb; clone for safetensors compatibility.
        st_state = {k: v.clone() if k == "lm_head.weight" else v for k, v in state.items()}
        save_safetensors(st_state, str(out / "model.safetensors"))
        weight_file = "model.pt / model.safetensors"
    except ImportError:
        pass

    (out / "config.json").write_text(json.dumps(model_cfg.to_dict(), indent=2) + "\n", encoding="utf-8")
    shutil.copy2(args.tokenizer, out / "tokenizer.json")
    card = build_model_card(args, model.num_parameters(), model_cfg.to_dict(), "model.pt")
    (out / "README.md").write_text(card, encoding="utf-8")

    size_mb = weights_pt.stat().st_size / (1024 * 1024)
    print(f"Exported weights-only artifact to {out} ({weight_file}, {size_mb:.1f} MB, {model.num_parameters():,} params)")

    if args.repo_id:
        from huggingface_hub import HfApi

        api = HfApi()
        api.create_repo(repo_id=args.repo_id, repo_type="model", private=args.private, exist_ok=True)
        api.upload_folder(folder_path=str(out), repo_id=args.repo_id, repo_type="model")
        print(f"Uploaded to https://huggingface.co/{args.repo_id}")


if __name__ == "__main__":
    main()

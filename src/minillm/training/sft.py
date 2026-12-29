"""
Supervised fine-tuning (SFT) loop: assistant-only loss, exact token-normalized accumulation.

Key correctness rule (`AGENTS.md` Stage 6): conversations have very different numbers of
supervised assistant tokens, so averaging per-microbatch MEAN losses would over-weight short
replies. Instead each optimizer step sums token losses across the whole accumulation window and
divides by the TOTAL number of valid targets in that window:

    loss_window = sum_{micro} sum_{valid t} nll_t  /  N_valid_window

which is exactly the mean over every supervised token in the window.

SFT validation loss can rise while chat quality improves, so fixed held-out prompts are
generated (greedy) at every eval and at the end for side-by-side base vs SFT comparison.
"""

from __future__ import annotations

import dataclasses
import math
import random
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Iterator, Sequence

import torch
from torch.utils.data import DataLoader

from ..config import ModelConfig, SFTConfig, get_model_preset
from ..data.sft_datasets import SFTDataset, collate_sft_batch, load_sft_splits
from ..inference.eval import evaluate_model
from ..inference.generate import generate_chat_reply
from ..model import MiniLlama
from ..tokenizer import IGNORE_INDEX, MiniTokenizer

DEFAULT_EVAL_PROMPTS: list[str] = [
    "What is the capital of France?",
    "Explain in two sentences why the sky looks blue.",
    "Write a haiku about autumn leaves.",
    "What is 12 plus 30?",
    "Give me three tips for staying focused while studying.",
    "Translate 'good morning' into Spanish.",
    "What is the difference between a list and a tuple in Python?",
    "Summarize the story of Little Red Riding Hood in one sentence.",
    "How many legs does a spider have?",
    "Suggest a name for a friendly robot.",
]

_DTYPES = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}


# ---------------------------------------------------------------------------
# Zero-setup smoke data (no downloads, no base checkpoint)
# ---------------------------------------------------------------------------


def _synthetic_conversations(n: int, seed: int) -> list[list[dict[str, str]]]:
    """Tiny deterministic multi-turn chats with learnable patterns (arithmetic & greetings)."""
    rng = random.Random(seed)
    names = ["Ada", "Alan", "Grace", "Linus", "Ravi", "Mia", "Zoe", "Omar"]
    convos: list[list[dict[str, str]]] = []
    for _ in range(n):
        a, b = rng.randint(0, 9), rng.randint(0, 9)
        name = rng.choice(names)
        convos.append(
            [
                {"role": "user", "content": f"Hi, I am {name}."},
                {"role": "assistant", "content": f"Hello, {name}! How can I help?"},
                {"role": "user", "content": f"What is {a} plus {b}?"},
                {"role": "assistant", "content": f"{a} plus {b} is {a + b}."},
            ]
        )
    return convos


def _smoke_setup(
    sft_cfg: SFTConfig, model_cfg: ModelConfig | None
) -> tuple[MiniLlama, ModelConfig, MiniTokenizer, list, list]:
    convos = _synthetic_conversations(96, sft_cfg.seed)
    corpus = [m["content"] + "\n" for c in convos for m in c] * 4
    tokenizer = MiniTokenizer.train_from_iterator(corpus, vocab_size=512, min_frequency=2)
    base = model_cfg.to_dict() if model_cfg is not None else get_model_preset("tiny").to_dict()
    base.update(vocab_size=tokenizer.vocab_size, max_seq_len=min(base["max_seq_len"], 128))
    cfg = ModelConfig.from_dict(base)
    torch.manual_seed(sft_cfg.seed)
    model = MiniLlama(cfg)
    return model, cfg, tokenizer, convos[:80], convos[80:]


# ---------------------------------------------------------------------------
# Core helpers (exposed for tests)
# ---------------------------------------------------------------------------


def lr_at_step(step: int, *, peak_lr: float, warmup_steps: int, total_steps: int, min_lr_ratio: float = 0.1) -> float:
    """Linear warmup to `peak_lr`, then cosine decay to `min_lr_ratio * peak_lr` (step is 0-based)."""
    if warmup_steps > 0 and step < warmup_steps:
        return peak_lr * (step + 1) / warmup_steps
    decay_span = max(1, total_steps - warmup_steps)
    progress = min(1.0, (step - warmup_steps) / decay_span)
    min_lr = peak_lr * min_lr_ratio
    return min_lr + 0.5 * (peak_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def token_normalized_backward(
    model: torch.nn.Module,
    micro_batches: Sequence[tuple[torch.Tensor, torch.Tensor]],
    *,
    device: torch.device,
    autocast_ctx: Any = None,
    scaler: Any = None,
) -> tuple[float, int]:
    """
    Backprop one accumulation window with exact token normalization.

    Each microbatch contributes `sum_nll / N_valid_window`, so the accumulated gradient equals the
    gradient of the mean NLL over ALL supervised tokens in the window. Returns
    `(window_mean_loss, N_valid_window)`.
    """
    n_valid = sum(int((y != IGNORE_INDEX).sum().item()) for _, y in micro_batches)
    if n_valid == 0:
        return 0.0, 0
    total = 0.0
    for x, y in micro_batches:
        x, y = x.to(device), y.to(device)
        with autocast_ctx if autocast_ctx is not None else nullcontext():
            _, loss_sum = model(x, targets=y, loss_reduction="sum")
        scaled = loss_sum / n_valid
        (scaler.scale(scaled) if scaler is not None else scaled).backward()
        total += float(loss_sum.detach().item())
    return total / n_valid, n_valid


def _epoch_windows(
    loader: DataLoader, grad_accum_steps: int
) -> Iterator[tuple[int, list[tuple[torch.Tensor, torch.Tensor]]]]:
    """Yield `(epoch, window)` pairs, flushing any partial accumulation window at each epoch end."""
    epoch = 0
    while True:
        window: list[tuple[torch.Tensor, torch.Tensor]] = []
        for batch in loader:
            window.append(batch)
            if len(window) == grad_accum_steps:
                yield epoch, window
                window = []
        if window:
            yield epoch, window
        epoch += 1


def _build_optimizer(model: MiniLlama, sft_cfg: SFTConfig, device: torch.device) -> torch.optim.AdamW:
    groups = model.split_parameter_groups()
    return torch.optim.AdamW(
        [
            {"params": groups["hidden_2d"], "weight_decay": sft_cfg.weight_decay},
            {"params": groups["embed_head"] + groups["norm_1d"], "weight_decay": 0.0},
        ],
        lr=sft_cfg.lr,
        betas=(0.9, 0.95),
        fused=device.type == "cuda",
    )


def generate_samples(
    model: MiniLlama,
    tokenizer: MiniTokenizer,
    prompts: Sequence[str],
    *,
    max_new_tokens: int = 64,
) -> dict[str, str]:
    """Greedy (temperature=0) replies to fixed prompts for reproducible base vs SFT comparison."""
    return {
        p: generate_chat_reply(
            model, tokenizer, [{"role": "user", "content": p}], max_new_tokens=max_new_tokens, temperature=0.0
        )
        for p in prompts
    }


# ---------------------------------------------------------------------------
# Main SFT entry point
# ---------------------------------------------------------------------------


def run_sft(
    sft_cfg: SFTConfig,
    *,
    model_cfg: ModelConfig | None = None,
    device: str | None = None,
) -> dict[str, Any]:
    """
    Fine-tune a base checkpoint on chat conversations with assistant-only loss.

    `sft_cfg.smoke=True` with `base_checkpoint=""` builds a tiny tokenizer, tiny `MiniLlama`, and
    synthetic chats (zero downloads, <60s CPU). Returns a summary dict with losses, history,
    generated samples, and the final checkpoint path.
    """
    from .checkpoint import load_model_from_checkpoint, save_checkpoint

    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    random.seed(sft_cfg.seed)
    torch.manual_seed(sft_cfg.seed)

    if sft_cfg.smoke:
        sft_cfg = dataclasses.replace(
            sft_cfg,
            max_seq_len=min(sft_cfg.max_seq_len, 128),
            max_steps=sft_cfg.max_steps or 40,
            eval_interval=min(sft_cfg.eval_interval, 20),
        )

    if sft_cfg.base_checkpoint:
        model, model_cfg, ckpt = load_model_from_checkpoint(sft_cfg.base_checkpoint, device="cpu")
        if not sft_cfg.tokenizer_path:
            raise ValueError("tokenizer_path is required when fine-tuning a base checkpoint")
        tokenizer = MiniTokenizer.load(sft_cfg.tokenizer_path)
        ckpt_tok = ckpt.get("tokenizer_sha256") or ""
        if ckpt_tok and ckpt_tok != tokenizer.fingerprint():
            raise ValueError("Tokenizer fingerprint does not match the base checkpoint's tokenizer")
        if tokenizer.vocab_size > model_cfg.vocab_size:
            raise ValueError(f"Tokenizer vocab ({tokenizer.vocab_size}) > model vocab ({model_cfg.vocab_size})")
        del ckpt  # Free pretraining optimizer tensors before SFT allocates its own.
        if sft_cfg.smoke:
            convos = _synthetic_conversations(96, sft_cfg.seed)
            train_convos, val_convos = convos[:80], convos[80:]
        else:
            train_convos, val_convos = load_sft_splits(sft_cfg)
    elif sft_cfg.smoke:
        model, model_cfg, tokenizer, train_convos, val_convos = _smoke_setup(sft_cfg, model_cfg)
    else:
        raise ValueError("base_checkpoint is required unless smoke=True")

    sft_cfg.validate_for_model(model_cfg)
    tokenizer_path = Path(sft_cfg.out_dir) / "tokenizer.json"
    tokenizer.save(tokenizer_path)  # ship the exact tokenizer next to the SFT checkpoints
    model = model.to(dev).train()

    train_ds = SFTDataset(train_convos, tokenizer, sft_cfg.max_seq_len)
    val_ds = SFTDataset(val_convos, tokenizer, sft_cfg.max_seq_len)
    if len(train_ds) == 0:
        raise ValueError("No SFT training examples with supervised targets after truncation")

    def collate(batch: Sequence[tuple[list[int], list[int]]]) -> tuple[torch.Tensor, torch.Tensor]:
        return collate_sft_batch(batch, tokenizer.pad_id)

    loader_gen = torch.Generator().manual_seed(sft_cfg.seed)
    train_loader = DataLoader(
        train_ds, batch_size=sft_cfg.micro_batch_size, shuffle=True, generator=loader_gen, collate_fn=collate
    )
    val_loader = DataLoader(val_ds, batch_size=sft_cfg.micro_batch_size, shuffle=False, collate_fn=collate)

    steps_per_epoch = max(1, math.ceil(len(train_loader) / sft_cfg.grad_accum_steps))
    total_steps = sft_cfg.max_steps or sft_cfg.epochs * steps_per_epoch
    warmup_steps = int(round(sft_cfg.warmup_ratio * total_steps))

    # Precision: reduced precision only on CUDA; fp16 additionally needs dynamic loss scaling.
    dtype_used = sft_cfg.dtype if dev.type == "cuda" else "float32"
    autocast_ctx = (
        torch.autocast(device_type="cuda", dtype=_DTYPES[dtype_used]) if dtype_used != "float32" else None
    )
    scaler = torch.amp.GradScaler("cuda") if dtype_used == "float16" else None
    optimizer = _build_optimizer(model, sft_cfg, dev)

    eval_prompts = DEFAULT_EVAL_PROMPTS[:3] if sft_cfg.smoke else DEFAULT_EVAL_PROMPTS
    gen_tokens = 24 if sft_cfg.smoke else 96
    log_interval = max(1, min(10, total_steps // 10))
    tok_sha = tokenizer.fingerprint()

    def run_eval() -> dict[str, float]:
        if len(val_ds) == 0:
            return {"loss": float("nan"), "bpb": float("nan")}
        with autocast_ctx if autocast_ctx is not None else nullcontext():
            return evaluate_model(model, val_loader, tokenizer=tokenizer, device=dev, use_doc_mask=False)

    def save(step: int, tokens_seen: int, epoch: int, tag: str | None = None) -> str:
        path = save_checkpoint(
            sft_cfg.out_dir,
            model=model,
            model_config=model_cfg,
            step=step,
            tokens_seen=tokens_seen,
            train_config={"stage": "sft", **sft_cfg.to_dict()},
            optimizer_states=[optimizer.state_dict()],
            scheduler_state={"warmup_steps": warmup_steps, "total_steps": total_steps, "peak_lr": sft_cfg.lr},
            scaler_state=scaler.state_dict() if scaler is not None else None,
            sampler_state={"epoch": epoch},
            tokenizer_sha256=tok_sha,
            drive_dir=sft_cfg.drive_dir,
            tag=tag,
        )
        return str(path)

    print(
        f"SFT | device={dev} dtype={dtype_used} params={model.num_parameters():,} "
        f"train={len(train_ds)} (dropped {train_ds.num_dropped}) val={len(val_ds)} "
        f"steps={total_steps} warmup={warmup_steps} supervised_tokens={train_ds.num_target_tokens:,}"
    )

    history: list[dict[str, Any]] = []
    samples: dict[int, dict[str, str]] = {}
    tokens_seen = 0
    epoch = 0
    first_loss = float("nan")
    train_loss = float("nan")
    val_metrics: dict[str, float] = {}
    windows = _epoch_windows(train_loader, sft_cfg.grad_accum_steps)
    # Step-0 samples = the BASE model's replies, for side-by-side base vs SFT comparison.
    samples[0] = generate_samples(model, tokenizer, eval_prompts, max_new_tokens=gen_tokens)
    model.train()
    t0 = time.perf_counter()

    for step in range(total_steps):
        lr = lr_at_step(step, peak_lr=sft_cfg.lr, warmup_steps=warmup_steps, total_steps=total_steps)
        for group in optimizer.param_groups:
            group["lr"] = lr

        epoch, window = next(windows)
        optimizer.zero_grad(set_to_none=True)
        train_loss, n_valid = token_normalized_backward(
            model, window, device=dev, autocast_ctx=autocast_ctx, scaler=scaler
        )
        tokens_seen += sum(int(x.numel()) for x, _ in window)
        if step == 0:
            first_loss = train_loss

        if scaler is not None:
            scaler.unscale_(optimizer)
        grad_norm = (
            float(torch.nn.utils.clip_grad_norm_(model.parameters(), sft_cfg.grad_clip))
            if sft_cfg.grad_clip > 0
            else float("nan")
        )
        if not math.isfinite(train_loss):
            raise RuntimeError(f"Non-finite SFT loss at step {step + 1}: {train_loss}")
        if scaler is not None:
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()

        step_num = step + 1
        record: dict[str, Any] = {"step": step_num, "lr": lr, "train_loss": train_loss, "grad_norm": grad_norm,
                                  "supervised_tokens": n_valid, "epoch": epoch}
        if step_num % log_interval == 0 or step_num == 1:
            print(f"  step {step_num:5d}/{total_steps} | loss {train_loss:.4f} | lr {lr:.2e} | "
                  f"gnorm {grad_norm:.3f} | sup_tok {n_valid}")

        is_last = step_num == total_steps
        if step_num % sft_cfg.eval_interval == 0 or is_last:
            val_metrics = run_eval()
            record.update(val_loss=val_metrics["loss"], val_bpb=val_metrics["bpb"])
            samples[step_num] = generate_samples(model, tokenizer, eval_prompts, max_new_tokens=gen_tokens)
            print(f"  eval step {step_num}: val_loss {val_metrics['loss']:.4f} | val_bpb {val_metrics['bpb']:.4f}")
            for prompt, reply in samples[step_num].items():
                print(f"    [{prompt}] -> {reply!r}")
            model.train()
        if step_num % sft_cfg.ckpt_interval == 0 and not is_last:
            save(step_num, tokens_seen, epoch)
        history.append(record)

    ckpt_path = save(total_steps, tokens_seen, epoch, tag="final")
    elapsed = time.perf_counter() - t0
    print(f"SFT done in {elapsed:.1f}s | first loss {first_loss:.4f} -> last {train_loss:.4f} | ckpt {ckpt_path}")

    return {
        "steps": total_steps,
        "first_train_loss": first_loss,
        "final_train_loss": train_loss,
        "val_loss": val_metrics.get("loss", float("nan")),
        "val_bpb": val_metrics.get("bpb", float("nan")),
        "history": history,
        "samples": samples,
        "checkpoint": ckpt_path,
        "tokenizer_path": str(tokenizer_path),
        "num_train_examples": len(train_ds),
        "num_val_examples": len(val_ds),
        "dropped_examples": train_ds.num_dropped + val_ds.num_dropped,
        "tokens_seen": tokens_seen,
        "elapsed_sec": elapsed,
        "model_config": model_cfg.to_dict(),
        "dtype_used": dtype_used,
    }

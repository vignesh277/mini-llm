"""
Exact validation NLL / bits-per-byte (BPB) evaluation and end-to-end throughput benchmarking.

BPB (`AGENTS.md` §6): with natural-log NLL,
    BPB = summed_val_NLL / (UTF8_target_bytes * ln 2)
summed over EXACTLY the same supervised target tokens (masked `-100` targets excluded from both
numerator and denominator; special tokens contribute 0 bytes).
"""

from __future__ import annotations

import math
import time
from contextlib import nullcontext
from typing import Any, Iterable

import torch
import torch.nn.functional as F

from ..config import ModelConfig
from ..model import MiniLlama, build_document_causal_mask
from ..tokenizer.chat import EOS_TOKEN, SPECIAL_TOKENS

_DTYPES = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}


def compute_bpb(nll_sum: float, target_bytes: int) -> float:
    """Bits per UTF-8 byte from a SUMMED natural-log NLL."""
    if target_bytes <= 0:
        raise ValueError(f"target_bytes must be positive, got {target_bytes}")
    return nll_sum / (target_bytes * math.log(2.0))


@torch.no_grad()
def evaluate_model(
    model: MiniLlama,
    batches: Iterable[tuple[torch.Tensor, torch.Tensor]],
    *,
    tokenizer: Any,
    device: torch.device,
    use_doc_mask: bool = True,
    ignore_index: int = -100,
    max_batches: int | None = None,
) -> dict[str, float]:
    """
    Evaluate summed NLL over `(input_ids, targets)` batches.

    Returns `{"nll_sum", "target_tokens", "target_bytes", "loss", "bpb"}` where
    `loss = nll_sum / target_tokens` and `bpb = compute_bpb(nll_sum, target_bytes)`.
    Logits are upcast to float32 before cross-entropy for a precise sum.
    """
    was_training = model.training
    model.eval()
    byte_lengths = torch.tensor(tokenizer.token_byte_lengths(), dtype=torch.long, device=device)

    nll_sum = 0.0
    target_tokens = 0
    target_bytes = 0
    try:
        for i, (x, y) in enumerate(batches):
            if max_batches is not None and i >= max_batches:
                break
            x = x.to(device)
            y = y.to(device)
            mask = build_document_causal_mask(x, tokenizer.eos_id) if use_doc_mask else None
            logits, _ = model(x, attn_mask=mask)  # (B, T, V)
            nll_sum += F.cross_entropy(
                logits.float().reshape(-1, logits.shape[-1]),
                y.reshape(-1),
                ignore_index=ignore_index,
                reduction="sum",
            ).item()
            valid = y != ignore_index
            target_tokens += int(valid.sum().item())
            target_bytes += int(byte_lengths[y[valid]].sum().item())
    finally:
        model.train(was_training)

    loss = nll_sum / target_tokens if target_tokens > 0 else float("nan")
    bpb = compute_bpb(nll_sum, target_bytes) if target_bytes > 0 else float("nan")
    return {
        "nll_sum": nll_sum,
        "target_tokens": float(target_tokens),
        "target_bytes": float(target_bytes),
        "loss": loss,
        "bpb": bpb,
    }


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def benchmark_throughput(
    model_cfg: ModelConfig,
    *,
    seq_len: int,
    micro_batch_size: int,
    steps: int = 10,
    warmup_steps: int = 3,
    dtype: str = "bfloat16",
    compile_model: bool = False,
    use_doc_mask: bool = True,
    cu_per_hour: float | None = None,
    device: str | None = None,
) -> dict[str, Any]:
    """
    Measure training throughput on random tokens (forward + backward + AdamW step).

    - `total_sec` is END-TO-END: model init, `.to(device)`, optional `torch.compile`, warmup
      steps, and timed steps. `tokens_per_cu` uses ALL trained tokens over `total_sec`
      (`training_tokens / (total_hours * cu_per_hour)`), matching `AGENTS.md` §6.
    - `tokens_per_sec` is steady-state (timed steps only) for comparison.
    - On CPU, reduced precision is not representative, so float32 is used (`dtype_used`).
    """
    if dtype not in _DTYPES:
        raise ValueError(f"Unsupported dtype {dtype!r}")
    if seq_len <= 0 or seq_len > model_cfg.max_seq_len:
        raise ValueError(f"seq_len must be in [1, {model_cfg.max_seq_len}], got {seq_len}")
    if steps <= 0 or warmup_steps < 0 or micro_batch_size <= 0:
        raise ValueError("steps and micro_batch_size must be positive; warmup_steps >= 0")

    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    dtype_used = dtype if dev.type == "cuda" else "float32"
    amp_dtype = _DTYPES[dtype_used]
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)

    t_start = time.perf_counter()
    torch.manual_seed(0)
    model = MiniLlama(model_cfg).to(dev)
    n_params = model.num_parameters()
    train_model: Any = torch.compile(model) if compile_model else model
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.1)
    scaler = torch.amp.GradScaler("cuda") if dtype_used == "float16" else None
    autocast = (
        torch.autocast(device_type="cuda", dtype=amp_dtype)
        if dev.type == "cuda" and dtype_used != "float32"
        else nullcontext()
    )

    eos_id = SPECIAL_TOKENS.index(EOS_TOKEN)  # Specials occupy the first IDs in MiniTokenizer.
    data = torch.randint(0, model_cfg.vocab_size, (micro_batch_size, seq_len + 1), device=dev)
    x, y = data[:, :-1], data[:, 1:]
    attn_mask = build_document_causal_mask(x, eos_id) if use_doc_mask else None

    last_loss = float("nan")

    def train_step() -> None:
        nonlocal last_loss
        optimizer.zero_grad(set_to_none=True)
        with autocast:
            _, loss = train_model(x, targets=y, attn_mask=attn_mask)
        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        last_loss = float(loss.detach().item())

    _sync(dev)
    t_setup = time.perf_counter()
    for _ in range(warmup_steps):
        train_step()  # includes torch.compile graph capture on the first step
    _sync(dev)
    t_warm = time.perf_counter()
    for _ in range(steps):
        train_step()
    _sync(dev)
    t_end = time.perf_counter()

    tokens_per_step = micro_batch_size * seq_len
    steady_sec = t_end - t_warm
    total_sec = t_end - t_start
    total_tokens = (warmup_steps + steps) * tokens_per_step
    tokens_per_sec = steps * tokens_per_step / steady_sec

    result: dict[str, Any] = {
        "device": str(dev),
        "gpu_name": torch.cuda.get_device_name(dev) if dev.type == "cuda" else None,
        "torch_version": torch.__version__,
        "dtype_requested": dtype,
        "dtype_used": dtype_used,
        "compile_model": compile_model,
        "use_doc_mask": use_doc_mask,
        "num_params": n_params,
        "seq_len": seq_len,
        "micro_batch_size": micro_batch_size,
        "warmup_steps": warmup_steps,
        "steps": steps,
        "setup_sec": t_setup - t_start,
        "warmup_sec": t_warm - t_setup,
        "steady_sec": steady_sec,
        "total_sec": total_sec,
        "step_time_ms": 1000.0 * steady_sec / steps,
        "tokens_per_sec": tokens_per_sec,
        "total_tokens": total_tokens,
        "final_loss": last_loss,
        "peak_vram_mb": (torch.cuda.max_memory_allocated(dev) / 2**20) if dev.type == "cuda" else None,
        "cu_per_hour": cu_per_hour,
        "tokens_per_cu": None,
        "steady_tokens_per_cu_est": None,
    }
    if cu_per_hour is not None:
        if cu_per_hour <= 0:
            raise ValueError(f"cu_per_hour must be positive, got {cu_per_hour}")
        result["tokens_per_cu"] = total_tokens / ((total_sec / 3600.0) * cu_per_hour)
        # (est.) upper bound if setup/compile cost were fully amortized over a long run.
        result["steady_tokens_per_cu_est"] = tokens_per_sec * 3600.0 / cu_per_hour
    return result

"""
Autoregressive generation with KV-cache, temperature / top-p / repetition penalty, and UTF-8-safe
streaming.

Sampling contract (`AGENTS.md`):
  - `temperature < 0` raises `ValueError`.
  - `temperature == 0` is greedy `argmax` (we never divide logits by zero).
  - `use_cache=True` and `use_cache=False` produce identical greedy tokens (verified in tests).
"""

from __future__ import annotations

from typing import Any, Callable, Sequence

import torch

from ..model import MiniLlama


def _validate_sampling(temperature: float, top_p: float, repetition_penalty: float) -> None:
    if temperature < 0:
        raise ValueError(f"temperature must be >= 0 (0 = greedy), got {temperature}")
    if not 0.0 < top_p <= 1.0:
        raise ValueError(f"top_p must be in (0, 1], got {top_p}")
    if repetition_penalty < 1.0:
        raise ValueError(f"repetition_penalty must be >= 1.0, got {repetition_penalty}")


def _apply_repetition_penalty(logits: torch.Tensor, seen_ids: Sequence[int], penalty: float) -> torch.Tensor:
    """CTRL-style penalty on already-seen tokens: positive logits / p, negative logits * p."""
    if penalty == 1.0 or not seen_ids:
        return logits
    idx = torch.tensor(sorted(set(seen_ids)), device=logits.device, dtype=torch.long)
    picked = logits[idx]
    logits = logits.clone()
    logits[idx] = torch.where(picked > 0, picked / penalty, picked * penalty)
    return logits


def _top_p_filter(probs: torch.Tensor, top_p: float) -> torch.Tensor:
    """Nucleus filtering: keep the smallest set of top tokens whose cumulative prob >= top_p."""
    if top_p >= 1.0:
        return probs
    sorted_probs, sorted_idx = torch.sort(probs, descending=True)
    cumulative = torch.cumsum(sorted_probs, dim=-1)
    # Keep a token if the mass BEFORE it is still < top_p (always keeps the top-1 token).
    keep_sorted = (cumulative - sorted_probs) < top_p
    keep = torch.zeros_like(probs, dtype=torch.bool)
    keep[sorted_idx[keep_sorted]] = True
    filtered = torch.where(keep, probs, torch.zeros_like(probs))
    return filtered / filtered.sum()


def _pick_next(
    logits: torch.Tensor,
    seen_ids: Sequence[int],
    *,
    temperature: float,
    top_p: float,
    repetition_penalty: float,
    generator: torch.Generator | None,
) -> int:
    """logits: (vocab_size,) float32 for the last position -> next token id."""
    logits = _apply_repetition_penalty(logits, seen_ids, repetition_penalty)
    if temperature == 0:
        return int(torch.argmax(logits).item())
    probs = torch.softmax(logits / temperature, dim=-1)
    probs = _top_p_filter(probs, top_p)
    # Sample on CPU so a CPU `torch.Generator` works regardless of model device.
    return int(torch.multinomial(probs.cpu(), num_samples=1, generator=generator).item())


@torch.no_grad()
def generate_tokens(
    model: MiniLlama,
    prompt_ids: Sequence[int],
    *,
    max_new_tokens: int = 128,
    temperature: float = 0.7,
    top_p: float = 0.9,
    repetition_penalty: float = 1.0,
    stop_ids: set[int] | None = None,
    use_cache: bool = True,
    seed: int | None = None,
    device: torch.device | None = None,
    on_token: Callable[[list[int]], None] | None = None,
) -> list[int]:
    """
    Generate up to `max_new_tokens` new token IDs after `prompt_ids` (batch size 1).

    - `max_new_tokens` is capped at `model.config.max_seq_len - len(prompt_ids)`.
    - Generation stops when a token in `stop_ids` is produced; the stop token is NOT included
      in the returned list (nor passed to `on_token`).
    - `on_token(generated_so_far)` is called after every new token (for streaming).
    """
    _validate_sampling(temperature, top_p, repetition_penalty)
    if not prompt_ids:
        raise ValueError("prompt_ids must contain at least one token (e.g. <|bos|>)")
    if max_new_tokens < 0:
        raise ValueError(f"max_new_tokens must be >= 0, got {max_new_tokens}")

    budget = min(max_new_tokens, model.config.max_seq_len - len(prompt_ids))
    if budget <= 0:
        return []

    was_training = model.training
    model.eval()
    param = model.tok_emb.weight
    dev = device or param.device
    compute_dtype = param.dtype
    stops = stop_ids or set()
    generator = torch.Generator().manual_seed(seed) if seed is not None else None

    prompt = list(prompt_ids)
    generated: list[int] = []
    try:
        if use_cache:
            caches = model.create_kv_caches(1, device=dev, dtype=compute_dtype)
            x = torch.tensor([prompt], dtype=torch.long, device=dev)  # (1, T_prompt) prefill
            logits, _ = model(x, kv_caches=caches)
        else:
            caches = None
            logits, _ = model(torch.tensor([prompt], dtype=torch.long, device=dev))

        for step in range(budget):
            next_id = _pick_next(
                logits[0, -1].float(),
                prompt + generated,
                temperature=temperature,
                top_p=top_p,
                repetition_penalty=repetition_penalty,
                generator=generator,
            )
            if next_id in stops:
                break
            generated.append(next_id)
            if on_token is not None:
                on_token(list(generated))
            if step == budget - 1:
                break
            if caches is not None:
                x = torch.tensor([[next_id]], dtype=torch.long, device=dev)  # (1, 1) decode step
                logits, _ = model(x, kv_caches=caches)
            else:
                full = torch.tensor([prompt + generated], dtype=torch.long, device=dev)
                logits, _ = model(full)  # (1, T_total, V) full recompute
    finally:
        model.train(was_training)
    return generated


def stream_decode_delta(tokenizer: Any, generated_ids: Sequence[int], prev_text: str) -> tuple[str, str]:
    """
    Decode the FULL generated sequence and return `(delta, stable_text)`.

    Byte-level BPE can split one multi-byte glyph (e.g. an emoji) across several tokens; decoding
    a prefix then yields trailing U+FFFD replacement chars. We hold those back until the glyph is
    complete, so `delta` only ever contains clean UTF-8 text and the concatenation of all deltas
    equals the final decoded string.
    """
    text = tokenizer.decode(list(generated_ids), skip_special_tokens=True)
    stable = text.rstrip("\ufffd")
    if stable.startswith(prev_text):
        return stable[len(prev_text) :], stable
    # Defensive: decoding is prefix-stable for byte-level BPE, but never emit corrupted deltas.
    common = 0
    for a, b in zip(stable, prev_text):
        if a != b:
            break
        common += 1
    return stable[common:], stable


def generate_chat_reply(
    model: MiniLlama,
    tokenizer: Any,
    messages: Sequence[dict[str, str]],
    **kwargs: Any,
) -> str:
    """Generate one assistant reply for a chat history, stopping on `<|turn_end|>` / `<|eos|>`."""
    prompt_ids = tokenizer.encode_chat_prompt(messages, add_generation_prompt=True)
    kwargs.setdefault("stop_ids", tokenizer.stop_ids)
    ids = generate_tokens(model, prompt_ids, **kwargs)
    return tokenizer.decode(ids, skip_special_tokens=True)

"""
Core building blocks of the modern Mini-Llama Transformer (2024-2026 recipe):
  - Pre-RMSNorm (float32 variance accumulation for bf16/fp16 stability)
  - Per-head QK-Norm (Gemma 3/4, Qwen3)
  - Rotary Position Embeddings / RoPE (applied to Q and K only, before KV caching)
  - Grouped-Query Attention / GQA with FlashAttention (`SDPA`) + explicit-math toggle
  - Preallocated `KVCache` for zero-allocation autoregressive decoding
  - Intra-document causal masking (`build_document_causal_mask`)
  - Bias-free SwiGLU feed-forward network
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import ModelConfig


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization (no mean subtraction, no bias)."""

    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (..., dim) -> accumulate mean-square in float32 for numerical stability
        x_f32 = x.float()
        normed = x_f32 * torch.rsqrt(x_f32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return normed.to(x.dtype) * self.weight


def precompute_rope_cos_sin(
    head_dim: int,
    max_seq_len: int,
    theta: float = 10_000.0,
    device: torch.device | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Precompute RoPE cosine & sine tables of shape (max_seq_len, head_dim // 2) in float32."""
    if head_dim % 2 != 0:
        raise ValueError(f"RoPE requires even head_dim, got {head_dim}")
    half = head_dim // 2
    freqs = 1.0 / (theta ** (torch.arange(0, half, dtype=torch.float32, device=device) / half))
    positions = torch.arange(max_seq_len, dtype=torch.float32, device=device)
    angles = torch.outer(positions, freqs)  # (max_seq_len, head_dim // 2)
    return torch.cos(angles), torch.sin(angles)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """
    Rotate Q or K vectors by position-dependent angles.

    Shapes:
      x:   (B, n_heads, T, head_dim)
      cos: (T, head_dim // 2)
      sin: (T, head_dim // 2)
    """
    half = x.shape[-1] // 2
    x_f32 = x.float()
    x1 = x_f32[..., :half]  # (B, n_heads, T, half)
    x2 = x_f32[..., half:]  # (B, n_heads, T, half)
    cos_b = cos.unsqueeze(0).unsqueeze(0)  # (1, 1, T, half)
    sin_b = sin.unsqueeze(0).unsqueeze(0)  # (1, 1, T, half)
    out1 = x1 * cos_b - x2 * sin_b
    out2 = x1 * sin_b + x2 * cos_b
    return torch.cat((out1, out2), dim=-1).to(x.dtype)


class KVCache:
    """Preallocated per-layer KV cache storing compact `n_kv_heads` tensors (post-RoPE K and V)."""

    def __init__(
        self,
        batch_size: int,
        n_kv_heads: int,
        max_seq_len: int,
        head_dim: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> None:
        self.k = torch.empty(
            (batch_size, n_kv_heads, max_seq_len, head_dim),
            device=device,
            dtype=dtype,
        )
        self.v = torch.empty(
            (batch_size, n_kv_heads, max_seq_len, head_dim),
            device=device,
            dtype=dtype,
        )
        self.seq_len = 0
        self.max_seq_len = max_seq_len

    def update(self, k_new: torch.Tensor, v_new: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Append k_new, v_new of shape (B, n_kv_heads, T_new, head_dim) and return cached slice."""
        t_new = k_new.shape[2]
        end = self.seq_len + t_new
        if end > self.max_seq_len:
            raise ValueError(f"KV cache overflow: {end} > max_seq_len ({self.max_seq_len})")
        self.k[:, :, self.seq_len : end, :] = k_new.to(self.k.dtype)
        self.v[:, :, self.seq_len : end, :] = v_new.to(self.v.dtype)
        self.seq_len = end
        return self.k[:, :, :end, :], self.v[:, :, :end, :]


def repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    """Expand (B, n_kv_heads, T, head_dim) -> (B, n_kv_heads * n_rep, T, head_dim)."""
    if n_rep == 1:
        return x
    b, n_kv, t, hd = x.shape
    return x.unsqueeze(2).expand(b, n_kv, n_rep, t, hd).reshape(b, n_kv * n_rep, t, hd)


def build_document_causal_mask(input_ids: torch.Tensor, eos_token_id: int) -> torch.Tensor:
    """
    Build a boolean intra-document causal attention mask of shape (B, 1, T, T).

    Position `i` attends to `j` iff `j <= i` AND `doc_id[i] == doc_id[j]`, where `doc_id`
    increments immediately AFTER each `eos_token_id` so the EOS token attends to its own
    document while the next token starts an isolated document.
    """
    _, t = input_ids.shape
    device = input_ids.device
    is_eos = input_ids == eos_token_id  # (B, T)
    doc_ids = torch.zeros_like(input_ids, dtype=torch.long)
    if t > 1:
        doc_ids[:, 1:] = is_eos[:, :-1].to(torch.long).cumsum(dim=1)
    same_doc = doc_ids.unsqueeze(2) == doc_ids.unsqueeze(1)  # (B, T, T)
    causal = torch.tril(torch.ones((t, t), dtype=torch.bool, device=device))  # (T, T)
    return (same_doc & causal.unsqueeze(0)).unsqueeze(1)  # (B, 1, T, T)


class GroupedQueryAttention(nn.Module):
    """Multi-Head / Grouped-Query Self-Attention with QK-Norm, RoPE, SDPA, and KV-Cache."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.n_heads = config.n_heads
        self.n_kv_heads = config.n_kv_heads
        self.head_dim = config.head_dim
        self.kv_groups = config.kv_groups
        self.dropout = config.dropout
        self.use_sdpa = config.use_sdpa

        self.w_q = nn.Linear(config.d_model, self.n_heads * self.head_dim, bias=False)
        self.w_k = nn.Linear(config.d_model, self.n_kv_heads * self.head_dim, bias=False)
        self.w_v = nn.Linear(config.d_model, self.n_kv_heads * self.head_dim, bias=False)
        self.w_o = nn.Linear(self.n_heads * self.head_dim, config.d_model, bias=False)

        self.q_norm = RMSNorm(self.head_dim, eps=config.norm_eps) if config.use_qk_norm else None
        self.k_norm = RMSNorm(self.head_dim, eps=config.norm_eps) if config.use_qk_norm else None

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        *,
        attn_mask: Optional[torch.Tensor] = None,
        kv_cache: Optional[KVCache] = None,
    ) -> torch.Tensor:
        # x: (B, T, d_model)
        b, t, _ = x.shape

        q = self.w_q(x).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)  # (B, H, T, D)
        k = self.w_k(x).view(b, t, self.n_kv_heads, self.head_dim).transpose(1, 2)  # (B, H_kv, T, D)
        v = self.w_v(x).view(b, t, self.n_kv_heads, self.head_dim).transpose(1, 2)  # (B, H_kv, T, D)

        if self.q_norm is not None and self.k_norm is not None:
            q = self.q_norm(q)
            k = self.k_norm(k)

        # Rotate Q and K at their exact positions BEFORE writing K into the KV cache.
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        if kv_cache is not None:
            k, v = kv_cache.update(k, v)  # (B, H_kv, T_total, D)

        k_exp = repeat_kv(k, self.kv_groups)  # (B, H, T_total, D)
        v_exp = repeat_kv(v, self.kv_groups)  # (B, H, T_total, D)

        t_total = k_exp.shape[2]
        drop_p = self.dropout if self.training else 0.0

        eff_mask = attn_mask
        use_is_causal = False
        if eff_mask is None:
            if t == 1:
                # Single decode step attends to all cached tokens [0..t_total-1].
                use_is_causal = False
            elif t == t_total:
                # Standard training/prefill: use SDPA's fused is_causal=True fast path.
                use_is_causal = True
            else:
                # Multi-token continuation after cached prefix: exact rectangular causal mask.
                start = t_total - t
                q_pos = torch.arange(start, t_total, device=x.device).unsqueeze(1)
                k_pos = torch.arange(t_total, device=x.device).unsqueeze(0)
                eff_mask = (k_pos <= q_pos).unsqueeze(0).unsqueeze(0)  # (1, 1, T, T_total)

        if self.use_sdpa:
            out = F.scaled_dot_product_attention(
                q,
                k_exp,
                v_exp,
                attn_mask=eff_mask,
                dropout_p=drop_p,
                is_causal=use_is_causal,
            )  # (B, H, T, D)
        else:
            # Explicit math path for unit-test parity against SDPA and attention visualization.
            scale = 1.0 / math.sqrt(self.head_dim)
            scores = torch.matmul(q, k_exp.transpose(-2, -1)) * scale  # (B, H, T, T_total)
            if use_is_causal:
                causal = torch.tril(torch.ones((t, t_total), dtype=torch.bool, device=x.device))
                scores = scores.masked_fill(~causal.unsqueeze(0).unsqueeze(0), float("-inf"))
            elif eff_mask is not None:
                if eff_mask.dtype == torch.bool:
                    scores = scores.masked_fill(~eff_mask, float("-inf"))
                else:
                    scores = scores + eff_mask
            weights = F.softmax(scores.float(), dim=-1).to(q.dtype)
            if drop_p > 0.0:
                weights = F.dropout(weights, p=drop_p, training=True)
            out = torch.matmul(weights, v_exp)  # (B, H, T, D)

        out = out.transpose(1, 2).contiguous().view(b, t, self.n_heads * self.head_dim)  # (B, T, C)
        return self.w_o(out)


class SwiGLUFFN(nn.Module):
    """Bias-free SwiGLU feed-forward network: w_down(SiLU(w_gate(x)) * w_up(x))."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.w_gate = nn.Linear(config.d_model, config.d_ff, bias=False)
        self.w_up = nn.Linear(config.d_model, config.d_ff, bias=False)
        self.w_down = nn.Linear(config.d_ff, config.d_model, bias=False)
        self.dropout = config.dropout

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, d_model) -> (B, T, d_ff) -> (B, T, d_model)
        hidden = F.silu(self.w_gate(x)) * self.w_up(x)
        if self.dropout > 0.0 and self.training:
            hidden = F.dropout(hidden, p=self.dropout, training=True)
        return self.w_down(hidden)


class TransformerBlock(nn.Module):
    """Pre-RMSNorm Transformer decoder block."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.attn_norm = RMSNorm(config.d_model, eps=config.norm_eps)
        self.attn = GroupedQueryAttention(config)
        self.ffn_norm = RMSNorm(config.d_model, eps=config.norm_eps)
        self.ffn = SwiGLUFFN(config)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        *,
        attn_mask: Optional[torch.Tensor] = None,
        kv_cache: Optional[KVCache] = None,
    ) -> torch.Tensor:
        x = x + self.attn(self.attn_norm(x), cos, sin, attn_mask=attn_mask, kv_cache=kv_cache)
        x = x + self.ffn(self.ffn_norm(x))
        return x

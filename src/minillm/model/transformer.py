"""
MiniLlama decoder-only Transformer model, weight initialization, and parameter routing.

Key safety invariants:
  - When `kv_caches` is passed, `start_pos` automatically defaults to `kv_caches[0].seq_len`
    and raises `ValueError` if an explicit `start_pos` disagrees (prevents silent RoPE corruption).
  - Cross-entropy guards all-ignored (`ignore_index = -100`) batches against returning `NaN`,
    and supports `loss_reduction="sum"` for exact token-normalized SFT gradient accumulation.
  - `split_parameter_groups()` cleanly separates 2D hidden matrices (Muon / weight decay) from
    embeddings, LM head, and 1D norms (AdamW, zero weight decay).
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import ModelConfig
from .layers import KVCache, RMSNorm, TransformerBlock, precompute_rope_cos_sin


class MiniLlama(nn.Module):
    """Modern ~0.5M-125M decoder-only Transformer language model."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config

        self.tok_emb = nn.Embedding(config.vocab_size, config.d_model)
        self.layers = nn.ModuleList([TransformerBlock(config) for _ in range(config.n_layers)])
        self.final_norm = RMSNorm(config.d_model, eps=config.norm_eps)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

        if config.tie_embeddings:
            self.lm_head.weight = self.tok_emb.weight

        cos, sin = precompute_rope_cos_sin(config.head_dim, config.max_seq_len, config.rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        self._init_weights()

    def _init_weights(self) -> None:
        # N(0, 0.02) init keeps step-0 logits near 0 -> initial loss ≈ ln(vocab_size).
        # Residual output projections (w_o, w_down) are scaled by 1 / sqrt(2 * n_layers).
        residual_std = 0.02 / math.sqrt(2.0 * self.config.n_layers)
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
            elif isinstance(module, RMSNorm):
                nn.init.ones_(module.weight)

        for layer in self.layers:
            nn.init.normal_(layer.attn.w_o.weight, mean=0.0, std=residual_std)
            nn.init.normal_(layer.ffn.w_down.weight, mean=0.0, std=residual_std)

    def create_kv_caches(
        self,
        batch_size: int,
        *,
        max_seq_len: int | None = None,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> list[KVCache]:
        dev = device or self.tok_emb.weight.device
        dt = dtype or self.tok_emb.weight.dtype
        seq_cap = max_seq_len or self.config.max_seq_len
        return [
            KVCache(batch_size, self.config.n_kv_heads, seq_cap, self.config.head_dim, dev, dt)
            for _ in range(self.config.n_layers)
        ]

    def forward(
        self,
        input_ids: torch.Tensor,
        *,
        targets: Optional[torch.Tensor] = None,
        attn_mask: Optional[torch.Tensor] = None,
        kv_caches: Optional[list[KVCache]] = None,
        start_pos: Optional[int] = None,
        ignore_index: int = -100,
        loss_reduction: str = "mean",
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Forward pass.

        Shapes:
          input_ids: (B, T) int64 token IDs
          targets:   optional (B, T) int64 target token IDs (masked tokens = ignore_index)
          returns:   logits (B, T, vocab_size), optional scalar cross-entropy loss
        """
        _, t = input_ids.shape

        if kv_caches is not None:
            if len(kv_caches) != self.config.n_layers:
                raise ValueError(f"Expected {self.config.n_layers} KV caches, got {len(kv_caches)}")
            cache_pos = kv_caches[0].seq_len
            if any(c.seq_len != cache_pos for c in kv_caches):
                raise ValueError("All layer KV caches must share the same seq_len")
            if start_pos is None:
                eff_start = cache_pos
            elif start_pos != cache_pos:
                raise ValueError(
                    f"Explicit start_pos ({start_pos}) disagrees with kv_cache.seq_len ({cache_pos})"
                )
            else:
                eff_start = start_pos
        else:
            eff_start = 0 if start_pos is None else start_pos

        if eff_start < 0:
            raise ValueError(f"start_pos must be >= 0, got {eff_start}")
        end_pos = eff_start + t
        if end_pos > self.config.max_seq_len:
            raise ValueError(
                f"Sequence end position {end_pos} exceeds max_seq_len {self.config.max_seq_len}"
            )

        x = self.tok_emb(input_ids)  # (B, T, d_model)
        cos = self.rope_cos[eff_start:end_pos]  # (T, head_dim // 2)
        sin = self.rope_sin[eff_start:end_pos]  # (T, head_dim // 2)

        for idx, layer in enumerate(self.layers):
            cache = kv_caches[idx] if kv_caches is not None else None
            x = layer(x, cos, sin, attn_mask=attn_mask, kv_cache=cache)

        x = self.final_norm(x)  # (B, T, d_model)
        logits = self.lm_head(x)  # (B, T, vocab_size)

        loss: Optional[torch.Tensor] = None
        if targets is not None:
            if loss_reduction not in ("mean", "sum"):
                raise ValueError(f"loss_reduction must be 'mean' or 'sum', got {loss_reduction!r}")
            flat_targets = targets.reshape(-1)
            # Pure tensor ops (no `.item()` host sync / `torch.compile` graph break):
            # reduction="sum" returns 0.0 (never NaN) when all targets equal ignore_index.
            nll_sum = F.cross_entropy(
                logits.reshape(-1, self.config.vocab_size),
                flat_targets,
                ignore_index=ignore_index,
                reduction="sum",
            )
            if loss_reduction == "sum":
                loss = nll_sum
            else:
                valid = (flat_targets != ignore_index).sum().clamp_min(1)
                loss = nll_sum / valid
        return logits, loss

    def num_parameters(self, *, non_embedding: bool = False) -> int:
        """Exact unique trainable parameter count (handles tied weights without double-counting)."""
        seen: set[int] = set()
        total = 0
        for p in self.parameters():
            if id(p) not in seen:
                seen.add(id(p))
                total += p.numel()
        if non_embedding:
            total -= self.tok_emb.weight.numel()
        return total

    def split_parameter_groups(self) -> dict[str, list[nn.Parameter]]:
        """
        Partition unique trainable parameters for AdamW or Muon + AdamW:
          - `hidden_2d`:   2D attention & MLP linear weights (weight decay; eligible for Muon)
          - `embed_head`:  token embeddings & untied LM head (AdamW, zero weight decay)
          - `norm_1d`:     1D RMSNorm gain weights (AdamW, zero weight decay)
        """
        seen: set[int] = set()
        hidden_2d: list[nn.Parameter] = []
        embed_head: list[nn.Parameter] = []
        norm_1d: list[nn.Parameter] = []

        emb_ids = {id(self.tok_emb.weight), id(self.lm_head.weight)}
        for p in self.parameters():
            if not p.requires_grad or id(p) in seen:
                continue
            seen.add(id(p))
            if id(p) in emb_ids:
                embed_head.append(p)
            elif p.ndim >= 2:
                hidden_2d.append(p)
            else:
                norm_1d.append(p)

        return {"hidden_2d": hidden_2d, "embed_head": embed_head, "norm_1d": norm_1d}

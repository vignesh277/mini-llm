"""Modern Mini-Llama Transformer architecture subpackage."""

from .layers import (
    GroupedQueryAttention,
    KVCache,
    RMSNorm,
    SwiGLUFFN,
    TransformerBlock,
    apply_rope,
    build_document_causal_mask,
    precompute_rope_cos_sin,
    repeat_kv,
)
from .transformer import MiniLlama

__all__ = [
    "RMSNorm",
    "precompute_rope_cos_sin",
    "apply_rope",
    "KVCache",
    "repeat_kv",
    "build_document_causal_mask",
    "GroupedQueryAttention",
    "SwiGLUFFN",
    "TransformerBlock",
    "MiniLlama",
]

"""KV-cached autoregressive generation, exact BPB evaluation, and tokens/CU benchmarking."""

from .eval import benchmark_throughput, compute_bpb, evaluate_model
from .generate import generate_chat_reply, generate_tokens, stream_decode_delta

__all__ = [
    "compute_bpb",
    "evaluate_model",
    "benchmark_throughput",
    "generate_tokens",
    "stream_decode_delta",
    "generate_chat_reply",
]

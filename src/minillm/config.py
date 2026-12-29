"""
Model, pretraining, and SFT configurations with exact parameter accounting and cross-checks.

Presets cover the full lifecycle on Google AI Pro (200 CU):
  - `tiny`: ~0.46M params for <60s laptop CPU --smoke runs and unit tests
  - `30m`:  ~26.7M params for fast Stage 4 TinyStories / architecture rehearsal
  - `60m`:  ~51.9M params fallback if a 125M pilot misses the tokens/CU target
  - `125m`: ~125.9M params target modern Mini-Llama (Pre-RMSNorm, QK-Norm, RoPE, SwiGLU, GQA)
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass
class ModelConfig:
    """Architecture hyperparameters for the modern decoder-only Transformer."""

    vocab_size: int = 32768
    max_seq_len: int = 1024
    n_layers: int = 16
    d_model: int = 768
    n_heads: int = 12
    n_kv_heads: int = 4
    d_ff: int = 2048
    norm_eps: float = 1e-5
    rope_theta: float = 10_000.0
    use_qk_norm: bool = True
    tie_embeddings: bool = True
    dropout: float = 0.0
    use_sdpa: bool = True  # False switches to explicit QK^T / sqrt(d_k) math for parity & inspection

    def __post_init__(self) -> None:
        if self.vocab_size <= 0 or self.vocab_size > 65535:
            raise ValueError(
                f"vocab_size must be in [1, 65535] for uint16 shard safety, got {self.vocab_size}"
            )
        if self.max_seq_len <= 0:
            raise ValueError(f"max_seq_len must be positive, got {self.max_seq_len}")
        if self.n_layers <= 0:
            raise ValueError(f"n_layers must be positive, got {self.n_layers}")
        if self.d_model % self.n_heads != 0:
            raise ValueError(f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})")
        if self.n_heads % self.n_kv_heads != 0:
            raise ValueError(
                f"n_heads ({self.n_heads}) must be divisible by n_kv_heads ({self.n_kv_heads})"
            )
        if self.head_dim % 2 != 0:
            raise ValueError(f"head_dim ({self.head_dim}) must be even for RoPE")
        if self.d_ff <= 0:
            raise ValueError(f"d_ff must be positive, got {self.d_ff}")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError(f"dropout must be in [0, 1), got {self.dropout}")

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    @property
    def kv_groups(self) -> int:
        return self.n_heads // self.n_kv_heads

    def estimate_num_params(self) -> int:
        """Exact analytical parameter count matching MiniLlama.num_parameters()."""
        emb = self.vocab_size * self.d_model
        lm_head = 0 if self.tie_embeddings else self.vocab_size * self.d_model

        q_proj = self.d_model * (self.n_heads * self.head_dim)
        k_proj = self.d_model * (self.n_kv_heads * self.head_dim)
        v_proj = self.d_model * (self.n_kv_heads * self.head_dim)
        o_proj = (self.n_heads * self.head_dim) * self.d_model
        attn_params = q_proj + k_proj + v_proj + o_proj

        # Bias-free SwiGLU: w_gate, w_up, w_down
        ffn_params = 3 * self.d_model * self.d_ff

        # Pre-RMSNorm (attn + ffn) + optional per-head QK-Norm
        norm_params = 2 * self.d_model + (2 * self.head_dim if self.use_qk_norm else 0)

        per_layer = attn_params + ffn_params + norm_params
        final_norm = self.d_model
        return emb + lm_head + self.n_layers * per_layer + final_norm

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ModelConfig:
        return cls(**data)


MODEL_PRESETS: dict[str, ModelConfig] = {
    # 459,520 params (~0.46M): fast laptop CPU --smoke runs and unit tests
    "tiny": ModelConfig(
        vocab_size=512,
        max_seq_len=128,
        n_layers=2,
        d_model=128,
        n_heads=4,
        n_kv_heads=2,
        d_ff=384,
        use_qk_norm=True,
        tie_embeddings=True,
    ),
    # 26,748,416 params (~26.7M): fast Stage 4 TinyStories / architecture rehearsal
    "30m": ModelConfig(
        vocab_size=8192,
        max_seq_len=1024,
        n_layers=8,
        d_model=512,
        n_heads=8,
        n_kv_heads=2,
        d_ff=1408,  # ~8/3 * 512 rounded to multiple of 128
        use_qk_norm=True,
        tie_embeddings=True,
    ),
    # 51,920,448 params (~51.9M): budget-friendly fallback if 125M pilot misses tokens/CU target
    "60m": ModelConfig(
        vocab_size=16384,
        max_seq_len=1024,
        n_layers=12,
        d_model=576,
        n_heads=9,
        n_kv_heads=3,
        d_ff=1536,  # ~8/3 * 576 rounded to multiple of 128
        use_qk_norm=True,
        tie_embeddings=True,
    ),
    # 125,856,512 params (~125.9M): target modern Mini-Llama (16L, d=768, 12Q/4KV, SwiGLU 2048)
    "125m": ModelConfig(
        vocab_size=32768,
        max_seq_len=1024,
        n_layers=16,
        d_model=768,
        n_heads=12,
        n_kv_heads=4,
        d_ff=2048,  # (8/3) * 768
        use_qk_norm=True,
        tie_embeddings=True,
    ),
}


def get_model_preset(name: str, **overrides: Any) -> ModelConfig:
    """Return a copy of a named ModelConfig preset with optional field overrides."""
    if name not in MODEL_PRESETS:
        valid = ", ".join(sorted(MODEL_PRESETS))
        raise ValueError(f"Unknown model preset {name!r}; expected one of: {valid}")
    cfg_dict = MODEL_PRESETS[name].to_dict()
    cfg_dict.update(overrides)
    return ModelConfig.from_dict(cfg_dict)


@dataclass
class TrainConfig:
    """Pretraining loop & WSD learning-rate schedule configuration."""

    data_dir: str = "data/shards"
    out_dir: str = "checkpoints/pretrain"
    drive_dir: str | None = None  # Optional durable Google Drive checkpoint folder
    tokenizer_path: str | None = None

    # Optimization (WSD: Warmup -> Stable -> Linear Cooldown)
    optimizer: str = "adamw"  # "adamw" (baseline) or "muon" (2D hidden matrices + AdamW for 1D/emb)
    max_steps: int = 5000
    warmup_steps: int = 200
    decay_fraction: float = 0.20  # Final 20% of steps linearly decay peak_lr -> min_lr
    peak_lr: float = 6e-4
    min_lr: float = 0.0
    # None = reuse peak_lr. Our Muon scales updates by 0.2*sqrt(max(A, B)) so their RMS matches
    # AdamW's, which lets Muon "directly reuse the learning rate and weight decay tuned for AdamW"
    # (arXiv:2502.16982 Eq. 4, Sec. 2.2). The old 2e-2 default came from Keller Jordan's different
    # scaling convention and made updates ~33x larger.
    muon_lr: float | None = None
    muon_momentum: float = 0.95
    muon_ns_steps: int = 5
    beta1: float = 0.9
    beta2: float = 0.95
    eps: float = 1e-8
    weight_decay: float = 0.1
    grad_clip: float = 1.0

    # Batching & precision
    micro_batch_size: int = 8
    grad_accum_steps: int = 4
    seq_len: int = 1024
    dtype: str = "bfloat16"  # "bfloat16", "float16", or "float32"
    compile_model: bool = False
    use_doc_mask: bool = True  # Intra-document causal masking across EOD boundaries

    # Logging, eval & checkpointing
    eval_interval: int = 250
    eval_batches: int = 20
    ckpt_interval: int = 500
    log_interval: int = 10
    seed: int = 42
    resume: bool = True
    smoke: bool = False

    def __post_init__(self) -> None:
        if self.optimizer not in ("adamw", "muon"):
            raise ValueError(f"optimizer must be 'adamw' or 'muon', got {self.optimizer!r}")
        if self.dtype not in ("bfloat16", "float16", "float32"):
            raise ValueError(f"Unsupported dtype {self.dtype!r}")
        if self.max_steps <= 0:
            raise ValueError(f"max_steps must be positive, got {self.max_steps}")
        if self.warmup_steps < 0:
            raise ValueError(f"warmup_steps must be >= 0, got {self.warmup_steps}")
        if not 0.0 <= self.decay_fraction <= 1.0:
            raise ValueError(f"decay_fraction must be in [0, 1], got {self.decay_fraction}")
        decay_steps = int(round(self.max_steps * self.decay_fraction))
        if self.warmup_steps + decay_steps > self.max_steps:
            raise ValueError(
                f"warmup_steps ({self.warmup_steps}) + decay_steps ({decay_steps}) "
                f"exceeds max_steps ({self.max_steps})"
            )
        if self.micro_batch_size <= 0 or self.grad_accum_steps <= 0 or self.seq_len <= 0:
            raise ValueError("micro_batch_size, grad_accum_steps, and seq_len must be positive")
        if self.peak_lr <= 0 or self.min_lr < 0 or self.min_lr > self.peak_lr:
            raise ValueError(f"Invalid learning rates: peak_lr={self.peak_lr}, min_lr={self.min_lr}")
        if self.grad_clip < 0:
            raise ValueError(f"grad_clip must be >= 0, got {self.grad_clip}")
        if self.muon_lr is not None and self.muon_lr <= 0:
            raise ValueError(f"muon_lr must be positive when set, got {self.muon_lr}")

    @property
    def effective_muon_lr(self) -> float:
        return self.peak_lr if self.muon_lr is None else self.muon_lr

    @property
    def decay_steps(self) -> int:
        return int(round(self.max_steps * self.decay_fraction))

    @property
    def tokens_per_step(self) -> int:
        return self.micro_batch_size * self.grad_accum_steps * self.seq_len

    def validate_for_model(self, model_cfg: ModelConfig) -> None:
        if self.seq_len > model_cfg.max_seq_len:
            raise ValueError(
                f"TrainConfig.seq_len ({self.seq_len}) exceeds ModelConfig.max_seq_len "
                f"({model_cfg.max_seq_len})"
            )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TrainConfig:
        return cls(**data)


@dataclass
class SFTConfig:
    """Supervised fine-tuning (chat / narrow task) configuration."""

    base_checkpoint: str = ""
    tokenizer_path: str = ""
    out_dir: str = "checkpoints/sft"
    drive_dir: str | None = None

    dataset_names: tuple[str, ...] = ("OpenAssistant/oasst2",)
    extra_jsonl: str | None = None  # Optional custom task JSONL [{"messages": [...]}]
    lang: str = "en"
    max_examples: int | None = None
    val_fraction: float = 0.05

    max_seq_len: int = 1024
    epochs: int = 2
    max_steps: int | None = None
    micro_batch_size: int = 4
    grad_accum_steps: int = 4
    lr: float = 3e-4
    warmup_ratio: float = 0.05
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    dtype: str = "bfloat16"
    eval_interval: int = 100
    ckpt_interval: int = 200
    seed: int = 42
    smoke: bool = False

    def __post_init__(self) -> None:
        if isinstance(self.dataset_names, list):
            self.dataset_names = tuple(self.dataset_names)
        if self.dtype not in ("bfloat16", "float16", "float32"):
            raise ValueError(f"Unsupported dtype {self.dtype!r}")
        if self.max_seq_len <= 0:
            raise ValueError(f"max_seq_len must be positive, got {self.max_seq_len}")
        if self.epochs <= 0:
            raise ValueError(f"epochs must be positive, got {self.epochs}")
        if self.max_steps is not None and self.max_steps <= 0:
            raise ValueError(f"max_steps must be positive when set, got {self.max_steps}")
        if self.micro_batch_size <= 0 or self.grad_accum_steps <= 0:
            raise ValueError("micro_batch_size and grad_accum_steps must be positive")
        if self.lr <= 0:
            raise ValueError(f"lr must be positive, got {self.lr}")
        if not 0.0 <= self.warmup_ratio <= 1.0:
            raise ValueError(f"warmup_ratio must be in [0, 1], got {self.warmup_ratio}")
        if not 0.0 <= self.val_fraction < 1.0:
            raise ValueError(f"val_fraction must be in [0, 1), got {self.val_fraction}")
        if self.grad_clip < 0:
            raise ValueError(f"grad_clip must be >= 0, got {self.grad_clip}")

    def validate_for_model(self, model_cfg: ModelConfig) -> None:
        if self.max_seq_len > model_cfg.max_seq_len:
            raise ValueError(
                f"SFTConfig.max_seq_len ({self.max_seq_len}) exceeds ModelConfig.max_seq_len "
                f"({model_cfg.max_seq_len})"
            )

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["dataset_names"] = list(self.dataset_names)
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SFTConfig:
        copied = dict(data)
        if "dataset_names" in copied and isinstance(copied["dataset_names"], list):
            copied["dataset_names"] = tuple(copied["dataset_names"])
        return cls(**copied)

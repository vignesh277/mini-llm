"""Warmup-stable-decay and explicit AdamW / Muon parameter routing."""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass

import torch
from torch import nn
from torch.optim import AdamW, Optimizer

from ..config import TrainConfig
from ..model.transformer import MiniLlama


@dataclass
class WSDSchedule:
    """Boundary 0 precedes training. Update numbers 1..max_steps reach the final LR."""

    max_steps: int
    warmup_steps: int
    decay_steps: int
    peak_lr: float
    min_lr: float = 0.0

    def __post_init__(self) -> None:
        if self.max_steps <= 0 or min(self.warmup_steps, self.decay_steps) < 0:
            raise ValueError("Invalid schedule length")
        if self.warmup_steps + self.decay_steps > self.max_steps:
            raise ValueError("Warmup and cooldown overlap")
        if self.peak_lr <= 0 or not 0 <= self.min_lr <= self.peak_lr:
            raise ValueError("Expected 0 <= min_lr <= peak_lr and peak_lr > 0")

    def lr_multiplier(self, step: int) -> float:
        if step < 0:
            raise ValueError("step must be nonnegative")
        if step < self.warmup_steps:
            return step / self.warmup_steps
        if step <= self.max_steps - self.decay_steps or not self.decay_steps:
            return 1.0
        floor = self.min_lr / self.peak_lr
        remaining = max(0, self.max_steps - step) / self.decay_steps
        return floor + (1 - floor) * remaining

    def state_dict(self) -> dict:
        return asdict(self)  # The checkpoint holds the completed step separately.

    def load_state_dict(self, state: dict) -> None:
        self.__dict__.update(vars(WSDSchedule(**state)))


def _orthogonalize(matrix: torch.Tensor, steps: int) -> torch.Tensor:
    """Quintic Newton-Schulz approximation to U @ V.T (Moonshot, arXiv:2502.16982)."""
    # Arrange (short, long) so the Gram matrix is only (short, short).
    transpose = matrix.size(0) > matrix.size(1)
    x = (matrix.T if transpose else matrix).float()
    x = x / x.norm().clamp_min(1e-7)
    a, b, c = 3.4445, -4.7750, 2.0315
    for _ in range(steps):
        gram = x @ x.T
        x = a * x + (b * gram + c * (gram @ gram)) @ x
    return x.T if transpose else x


class Muon(Optimizer):
    """Nesterov momentum, matrix orthogonalization and decoupled weight decay."""

    def __init__(
        self, params: Iterable[nn.Parameter], lr: float = 0.02, momentum: float = 0.95,
        ns_steps: int = 5, weight_decay: float = 0.0,
    ):
        if lr < 0 or not 0 <= momentum < 1 or ns_steps < 1 or weight_decay < 0:
            raise ValueError("Invalid Muon hyperparameters")
        super().__init__(params, dict(lr=lr, momentum=momentum, ns_steps=ns_steps,
                                     weight_decay=weight_decay))
        if any(p.ndim != 2 for group in self.param_groups for p in group["params"]):
            raise ValueError("Muon expects 2D matrices")

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr, mu = group["lr"], group["momentum"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(p)
                velocity = state["momentum_buffer"]
                velocity.mul_(mu).add_(p.grad)
                update = _orthogonalize(p.grad + mu * velocity, group["ns_steps"])
                # A semi-orthogonal (A, B) matrix has RMS 1/sqrt(max(A, B)).
                scale = 0.2 * math.sqrt(max(p.shape))
                p.mul_(1 - lr * group["weight_decay"]).add_(update, alpha=-lr * scale)
        return loss


def build_optimizers(model: MiniLlama, train_cfg: TrainConfig) -> list[Optimizer]:
    groups = model.split_parameter_groups()
    hidden = groups["hidden_2d"]
    other = groups["embed_head"] + groups["norm_1d"]
    adam_args = dict(lr=train_cfg.peak_lr, betas=(train_cfg.beta1, train_cfg.beta2),
                     eps=train_cfg.eps, weight_decay=0.0)
    if train_cfg.optimizer == "adamw":
        return [AdamW([{"params": hidden, "weight_decay": train_cfg.weight_decay},
                       {"params": other}], **adam_args)]
    muon = Muon(hidden, lr=train_cfg.effective_muon_lr, momentum=train_cfg.muon_momentum,
                ns_steps=train_cfg.muon_ns_steps, weight_decay=train_cfg.weight_decay)
    return [muon, AdamW(other, **adam_args)]


def step_lr_schedulers(
    optimizers: Sequence[Optimizer], base_lrs: Sequence[float], mult: float,
) -> None:
    """Scale each optimizer's original peak, never the previous step's LR."""
    for optimizer, peak in zip(optimizers, base_lrs, strict=True):
        for group in optimizer.param_groups:
            group["lr"] = peak * mult

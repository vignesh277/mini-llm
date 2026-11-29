"""
Stage 1A: A Minimal Autograd Engine in Pure Python (~120 lines, zero dependencies).

What does PyTorch actually do when you call `loss.backward()`?
It does EXACTLY what this file does — just faster and over big matrices (tensors) on a GPU.

Every `Value` wraps a single float (`data`) and remembers:
  1. `grad`      — how much the final loss changes if we nudge this Value up by a tiny amount
  2. `_prev`     — which input Values were combined to create this Value
  3. `_backward` — a tiny function implementing the local chain-rule derivative for that op
"""

from __future__ import annotations

import math
from typing import Iterable


class Value:
    """A single scalar number that tracks how it was computed so it can backpropagate gradients."""

    def __init__(
        self,
        data: float,
        _children: Iterable[Value] = (),
        _op: str = "",
        label: str = "",
    ) -> None:
        self.data = float(data)
        self.grad = 0.0
        self._backward = lambda: None
        self._prev = set(_children)
        self._op = _op
        self.label = label

    def __repr__(self) -> str:
        name = f"{self.label}=" if self.label else ""
        return f"Value({name}{self.data:.4f}, grad={self.grad:.4f})"

    # --- Basic arithmetic operations ---

    def __add__(self, other: Value | float | int) -> Value:
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data + other.data, (self, other), "+")

        def _backward() -> None:
            # d(a + b)/da = 1, d(a + b)/db = 1
            # Notice we use `+=` (accumulate), never `=`, because a Value may be used multiple times.
            self.grad += 1.0 * out.grad
            other.grad += 1.0 * out.grad

        out._backward = _backward
        return out

    def __mul__(self, other: Value | float | int) -> Value:
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data * other.data, (self, other), "*")

        def _backward() -> None:
            # d(a * b)/da = b, d(a * b)/db = a
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad

        out._backward = _backward
        return out

    def __pow__(self, power: int | float) -> Value:
        assert isinstance(power, (int, float)), "Power exponent must be a plain int or float"
        out = Value(self.data**power, (self,), f"**{power}")

        def _backward() -> None:
            # d(a^p)/da = p * a^(p - 1)
            self.grad += (power * (self.data ** (power - 1))) * out.grad

        out._backward = _backward
        return out

    def exp(self) -> Value:
        t = math.exp(self.data)
        out = Value(t, (self,), "exp")

        def _backward() -> None:
            # d(e^a)/da = e^a
            self.grad += out.data * out.grad

        out._backward = _backward
        return out

    def log(self) -> Value:
        if self.data <= 0.0:
            raise ValueError(f"log() expects a positive Value, got {self.data}")
        out = Value(math.log(self.data), (self,), "log")

        def _backward() -> None:
            # d(ln(a))/da = 1 / a
            self.grad += (1.0 / self.data) * out.grad

        out._backward = _backward
        return out

    def tanh(self) -> Value:
        t = math.tanh(self.data)
        out = Value(t, (self,), "tanh")

        def _backward() -> None:
            # d(tanh(a))/da = 1 - tanh(a)^2
            self.grad += (1.0 - t * t) * out.grad

        out._backward = _backward
        return out

    def relu(self) -> Value:
        out = Value(self.data if self.data > 0.0 else 0.0, (self,), "relu")

        def _backward() -> None:
            self.grad += (1.0 if out.data > 0.0 else 0.0) * out.grad

        out._backward = _backward
        return out

    # --- Derived operators ---

    def __neg__(self) -> Value:
        return self * -1.0

    def __radd__(self, other: float | int) -> Value:
        return self + other

    def __sub__(self, other: Value | float | int) -> Value:
        return self + (-other)

    def __rsub__(self, other: float | int) -> Value:
        return Value(other) + (-self)

    def __rmul__(self, other: float | int) -> Value:
        return self * other

    def __truediv__(self, other: Value | float | int) -> Value:
        other = other if isinstance(other, Value) else Value(other)
        return self * (other**-1)

    def __rtruediv__(self, other: float | int) -> Value:
        return Value(other) * (self**-1)

    # --- Backpropagation ---

    def backward(self) -> None:
        """
        Compute gradients for every Value that contributed to `self`.

        1. Build a topological ordering so every node appears AFTER its inputs.
        2. Seed `self.grad = 1.0` (d(self)/d(self) = 1).
        3. Walk backwards from output to inputs, applying each node's chain-rule step.
        """
        topo: list[Value] = []
        visited: set[Value] = set()

        def build_topo(node: Value) -> None:
            if node not in visited:
                visited.add(node)
                for child in node._prev:
                    build_topo(child)
                topo.append(node)

        build_topo(self)

        self.grad = 1.0
        for node in reversed(topo):
            node._backward()


# --- Common LLM building blocks built on top of Value ---


def softmax(logits: list[Value]) -> list[Value]:
    """
    Turn raw scores (logits, any real number from -inf to +inf) into probabilities
    that are all positive and sum to 1.0.

    Subtracting `max_logit` before `exp()` keeps numbers small (avoids overflow)
    without changing the probabilities or gradients at all.
    """
    max_logit = max(v.data for v in logits)
    exps = [(v - max_logit).exp() for v in logits]
    total = sum(exps[1:], exps[0])
    return [e / total for e in exps]


def cross_entropy_loss(logits: list[Value], target_idx: int) -> Value:
    """
    Negative log-likelihood of the correct token: -log(P(correct token)).

      - If P(correct) = 1.00 -> loss = 0.00 (perfect prediction!)
      - If P(correct) = 0.50 -> loss = 0.69
      - If P(correct) = 0.01 -> loss = 4.61 (very confident & wrong -> big penalty!)
    """
    probs = softmax(logits)
    return -probs[target_idx].log()


def _verify_against_numerical_gradient() -> None:
    """
    Sanity check: compare our autograd gradients against nudging each input by eps = 1e-6.
    If they match to ~6 decimal places, our backpropagation math is rock solid.
    """

    def expression(x_val: float, w_val: float, b_val: float) -> tuple[Value, Value, Value, Value]:
        x = Value(x_val, label="x")
        w = Value(w_val, label="w")
        b = Value(b_val, label="b")
        # A tiny 1-neuron expression: y = tanh(w * x + b), loss = (y - 1)^2
        y = (w * x + b).tanh()
        loss = (y - 1.0) ** 2
        return x, w, b, loss

    x, w, b, loss = expression(x_val=2.0, w_val=-0.5, b_val=0.3)
    loss.backward()

    eps = 1e-6
    num_dx = (expression(2.0 + eps, -0.5, 0.3)[3].data - expression(2.0 - eps, -0.5, 0.3)[3].data) / (2 * eps)
    num_dw = (expression(2.0, -0.5 + eps, 0.3)[3].data - expression(2.0, -0.5 - eps, 0.3)[3].data) / (2 * eps)
    num_db = (expression(2.0, -0.5, 0.3 + eps)[3].data - expression(2.0, -0.5, 0.3 - eps)[3].data) / (2 * eps)

    print("Autograd vs. Numerical Gradient Check:")
    for name, auto_g, num_g in [("dx", x.grad, num_dx), ("dw", w.grad, num_dw), ("db", b.grad, num_db)]:
        diff = abs(auto_g - num_g)
        print(f"  {name}: autograd = {auto_g:+.8f}, numerical = {num_g:+.8f}, diff = {diff:.2e}")
        assert diff < 1e-6, f"Gradient mismatch for {name}!"

    print("All gradients match!")


if __name__ == "__main__":
    _verify_against_numerical_gradient()

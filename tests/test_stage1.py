"""Tests for the untouched Stage 1 lessons: pure-Python autograd and the bigram LM (stdlib-only)."""

from __future__ import annotations

import ast
import math
import random
import sys
from pathlib import Path

from stage1.autograd import Value, _verify_against_numerical_gradient, cross_entropy_loss
from stage1.bigram_lm import SAMPLE_NAMES, BigramLanguageModel, build_dataset

STAGE1_DIR = Path(__file__).resolve().parents[1] / "src" / "stage1"


def test_autograd_matches_numerical_gradient() -> None:
    # Raises AssertionError inside if any |autograd - numerical| >= 1e-6.
    _verify_against_numerical_gradient()


def test_shared_node_gradients_accumulate() -> None:
    a = Value(3.0)
    b = a * a  # d(a^2)/da = 2a = 6: both uses of `a` must ADD (+=) into a.grad
    b.backward()
    assert a.grad == 6.0

    c = Value(2.0)
    d = c + c + c * c  # d/dc = 1 + 1 + 2c = 6
    d.backward()
    assert c.grad == 6.0


def test_cross_entropy_is_finite_for_extreme_logits() -> None:
    logits = [Value(1000.0), Value(-1000.0), Value(0.0)]
    loss = cross_entropy_loss(logits, target_idx=0)
    assert math.isfinite(loss.data)
    assert loss.data < 1e-6


def test_bigram_seeded_loss_drop() -> None:
    vocab, pairs = build_dataset(SAMPLE_NAMES)
    model = BigramLanguageModel(vocab, seed=42)
    rng = random.Random(42)

    initial = model.batch_loss(pairs).data
    assert abs(initial - math.log(len(vocab))) < 0.1  # near-uniform init -> ~ln(V)

    for _ in range(40):
        batch = [rng.choice(pairs) for _ in range(32)]
        loss = model.batch_loss(batch)
        model.zero_grad()
        loss.backward()
        for p in model.parameters():
            p.data -= 5.0 * p.grad

    final = model.batch_loss(pairs).data
    assert math.isfinite(final)
    assert final < initial - 0.3, f"expected seeded loss drop, got {initial:.4f} -> {final:.4f}"


def test_stage1_is_stdlib_only() -> None:
    stdlib = set(sys.stdlib_module_names) | {"__future__", "stage1"}
    for path in sorted(STAGE1_DIR.glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                roots = [alias.name.split(".")[0] for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                roots = [node.module.split(".")[0]]
            else:
                continue
            for root in roots:
                assert root in stdlib, f"{path.name} imports non-stdlib module {root!r}"

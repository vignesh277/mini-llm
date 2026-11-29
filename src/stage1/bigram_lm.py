"""
Stage 1B: Your Very First Language Model — Pure Python Bigram LM (zero ML libraries!).

A Bigram Language Model predicts the NEXT character looking ONLY at the CURRENT character.
Despite being the simplest possible LM, it uses the EXACT same training loop as GPT-4:
  1. Forward pass: look up logits for the current token -> softmax -> probabilities
  2. Loss:         cross-entropy = -log(P(true next token))
  3. Backward:     compute gradients for every weight (`loss.backward()`)
  4. Update:       nudge every weight slightly opposite its gradient (`w -= lr * w.grad`)
  5. Repeat!

Run directly:
    python3 src/stage1/bigram_lm.py
"""

from __future__ import annotations

import math
import random
import sys
from pathlib import Path

# Support running either as `python3 mini-llm/src/stage1/bigram_lm.py` or as a package import.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from stage1.autograd import Value, cross_entropy_loss
else:
    from .autograd import Value, cross_entropy_loss


# A compact built-in dataset of 100 names so this script runs offline in <2 seconds.
SAMPLE_NAMES: list[str] = [
    "aanya", "aarav", "aditi", "adrian", "aiden", "alana", "alex", "alice", "amara", "amelia",
    "ananya", "aria", "arjun", "arthur", "arya", "asher", "aurora", "ava", "bella", "benjamin",
    "caleb", "camila", "chloe", "clara", "daniel", "david", "dev", "diana", "diya", "elena",
    "elijah", "eliza", "ella", "emily", "emma", "ethan", "eva", "evelyn", "ezra", "felix",
    "fiona", "freya", "gabriel", "grace", "hannah", "harper", "hazel", "henry", "hugo", "ian",
    "ira", "iris", "isaac", "isabel", "ishan", "ivy", "jacob", "james", "jasper", "julian",
    "kabir", "kai", "kavya", "kiran", "lara", "layla", "leo", "liam", "lily", "lucas",
    "luna", "maya", "meera", "mia", "mila", "milo", "nina", "noah", "nora", "oliver",
    "olivia", "omar", "oscar", "priya", "rhea", "rohan", "ruby", "ryan", "sara", "sienna",
    "sofia", "sora", "stella", "tara", "theo", "uma", "vikram", "violet", "zara", "zoe",
]


class BigramLanguageModel:
    """
    A tiny neural language model whose entire 'brain' is a single (V x V) table of weights.

    Row `i` holds the raw scores (logits) predicting which character should follow character `i`.
    """

    def __init__(self, vocab: list[str], seed: int = 42) -> None:
        self.vocab = vocab
        self.vocab_size = len(vocab)
        self.stoi = {ch: i for i, ch in enumerate(vocab)}
        self.itos = {i: ch for i, ch in enumerate(vocab)}

        rng = random.Random(seed)
        # Small random initial weights around 0 -> initial predictions are nearly uniform (1/V).
        self.weights: list[list[Value]] = [
            [Value(rng.gauss(0.0, 0.1)) for _ in range(self.vocab_size)]
            for _ in range(self.vocab_size)
        ]

    def parameters(self) -> list[Value]:
        return [w for row in self.weights for w in row]

    def forward_logits(self, token_id: int) -> list[Value]:
        return self.weights[token_id]

    def batch_loss(self, pairs: list[tuple[int, int]]) -> Value:
        """Average cross-entropy loss across a mini-batch of (current_id, next_id) pairs."""
        losses = [cross_entropy_loss(self.forward_logits(x), y) for x, y in pairs]
        return sum(losses[1:], losses[0]) / len(losses)

    def zero_grad(self) -> None:
        for p in self.parameters():
            p.grad = 0.0

    def sample(self, temperature: float = 1.0, max_len: int = 16, seed: int | None = None) -> str:
        """
        Autoregressively generate one word by sampling character-by-character until '.' (end).

        Temperature controls creativity:
          - temperature < 1.0 (e.g. 0.5): sharper, safer, more predictable choices
          - temperature = 1.0:            sample directly from the learned distribution
          - temperature > 1.0 (e.g. 1.5): flatter, wilder, more random choices
        """
        rng = random.Random(seed)
        start_id = self.stoi["."]
        curr = start_id
        out: list[str] = []

        for _ in range(max_len):
            scaled = [w.data / temperature for w in self.weights[curr]]
            max_s = max(scaled)
            exps = [math.exp(s - max_s) for s in scaled]
            total = sum(exps)
            probs = [e / total for e in exps]

            # Draw next token index according to `probs`.
            r = rng.random()
            cumulative = 0.0
            nxt = self.vocab_size - 1
            for idx, p in enumerate(probs):
                cumulative += p
                if r <= cumulative:
                    nxt = idx
                    break

            if nxt == start_id:
                break
            out.append(self.itos[nxt])
            curr = nxt

        return "".join(out)


def build_dataset(words: list[str]) -> tuple[list[str], list[tuple[int, int]]]:
    """Build character vocabulary (with '.' as start/end marker) and (x, y) training pairs."""
    chars = sorted(set("".join(words)))
    vocab = ["."] + chars
    stoi = {ch: i for i, ch in enumerate(vocab)}

    pairs: list[tuple[int, int]] = []
    for word in words:
        seq = ["."] + list(word) + ["."]
        for ch1, ch2 in zip(seq, seq[1:]):
            pairs.append((stoi[ch1], stoi[ch2]))

    return vocab, pairs


def train_demo(
    steps: int = 150,
    batch_size: int = 32,
    learning_rate: float = 5.0,
    seed: int = 42,
) -> BigramLanguageModel:
    vocab, pairs = build_dataset(SAMPLE_NAMES)
    model = BigramLanguageModel(vocab, seed=seed)
    rng = random.Random(seed)

    print(f"Dataset: {len(SAMPLE_NAMES)} names -> {len(pairs)} (char -> next_char) pairs")
    print(f"Vocab size: {len(vocab)} tokens -> {len(model.parameters())} learnable weights")
    print(f"Random-guess baseline loss: -ln(1/{len(vocab)}) = {math.log(len(vocab)):.4f}\n")

    print("Samples BEFORE training (random weights):")
    print(" ", [model.sample(seed=100 + i) for i in range(8)], "\n")

    print("Training with pure-Python autograd + SGD...")
    for step in range(1, steps + 1):
        batch = [rng.choice(pairs) for _ in range(batch_size)]

        # 1. Forward pass + loss
        loss = model.batch_loss(batch)

        # 2. Backward pass (compute d(loss)/d(weight) for every weight)
        model.zero_grad()
        loss.backward()

        # 3. Gradient descent update: move each weight opposite its gradient
        for p in model.parameters():
            p.data -= learning_rate * p.grad

        if step == 1 or step % 25 == 0 or step == steps:
            full_loss = model.batch_loss(pairs).data
            print(f"  step {step:3d}/{steps} | batch loss: {loss.data:.4f} | full dataset loss: {full_loss:.4f}")

    print("\nSamples AFTER training (temperature=1.0):")
    print(" ", [model.sample(temperature=1.0, seed=200 + i) for i in range(10)])

    print("\nSamples AFTER training (temperature=0.6, more conservative):")
    print(" ", [model.sample(temperature=0.6, seed=300 + i) for i in range(10)])

    return model


if __name__ == "__main__":
    train_demo()

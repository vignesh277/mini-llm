"""
Byte-level BPE tokenizer: fast Rust backend (`tokenizers<1.0`) + pure-Python reference.

Grounded in `research/CONTEXT.md` (GPT-2, LLaMA, Gemma 3, DeepSeek-V3):
  - 256 UTF-8 byte base vocabulary -> zero `<UNK>` tokens on any text/emoji/code.
  - Exhaustive, lookahead-free pre-tokenization regex (`"".join(findall(s)) == s` for ALL
    Unicode strings, including standalone `\\r` and Unicode whitespace like `\\u00a0`),
    splitting individual digits `[0-9]` and never merging punctuation with newlines.
  - `allow_special=False` by default so raw user/corpus text containing literal strings like
    `"<|turn_end|>"` or `"<|eos|>"` cannot forge control tokens.
  - Exact `token_byte_lengths()` computed from the byte-level vocabulary (special tokens = 0)
    so BPB evaluation never suffers UTF-8 replacement-character inflation.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from typing import Iterable, Sequence

from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers, trainers

from .chat import (
    ASSISTANT_TOKEN,
    BOS_TOKEN,
    EOS_TOKEN,
    PAD_TOKEN,
    SPECIAL_TOKENS,
    SYSTEM_TOKEN,
    TURN_END_TOKEN,
    TURN_START_TOKEN,
    USER_TOKEN,
    encode_chat_prompt,
    encode_chat_turn,
    encode_chat_with_mask,
    stop_token_ids,
)

# Exhaustive, lookahead-free regex with explicit whitespace classes (NO `\s`/`\S`, which differ
# between Rust `regex` and Python `re` on ASCII control chars `\x1c`-`\x1f`):
#   1. Optional single ASCII space + ASCII letters
#   2. Individual ASCII digits (keeps arithmetic clean)
#   3. Optional single ASCII space + non-whitespace non-alphanumeric (punctuation/emoji/Unicode)
#   4. Line breaks (`\r\n`, `\n`, or standalone `\r`) kept isolated from punctuation
#   5. Explicit horizontal/form whitespace runs (space, tab, VT, FF, NBSP \u00a0)
# Every possible Unicode scalar matches at least one branch -> lossless & engine-identical!
PRETOKENIZE_PATTERN = r" ?[A-Za-z]+|[0-9]| ?[^ \t\n\r\x0b\x0c\u00a0A-Za-z0-9]+|\r\n|\n|\r|[ \t\x0b\x0c\u00a0]+"
_PRETOKENIZE_RE = re.compile(PRETOKENIZE_PATTERN)
_SPECIAL_RE = re.compile(
    "(" + "|".join(sorted((re.escape(tok) for tok in SPECIAL_TOKENS), key=len, reverse=True)) + ")"
)


def bytes_to_unicode() -> dict[int, str]:
    """
    Reversible GPT-2 byte-to-printable-Unicode bijection (256 bytes -> 256 safe chars).
    Matches Hugging Face `tokenizers.pre_tokenizers.ByteLevel` exactly.
    """
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


_BYTE_ENCODER: dict[int, str] = bytes_to_unicode()
_BYTE_DECODER: dict[str, int] = {v: k for k, v in _BYTE_ENCODER.items()}


def _split_literal_specials(text: str) -> list[str]:
    """
    Split text so no substring matches a literal special token (e.g. `"<|eos|>"` -> `["<", "|eos|>"]`).
    Joining the returned pieces reproduces `text` verbatim while preventing AddedToken matching.
    """
    if "<|" not in text:
        return [text]
    parts = _SPECIAL_RE.split(text)
    out: list[str] = []
    for part in parts:
        if not part:
            continue
        if part in SPECIAL_TOKENS:
            out.append(part[:1])
            out.append(part[1:])
        else:
            out.append(part)
    return out


class MiniTokenizer:
    """Fast Rust-backed byte-level BPE tokenizer with safe encoding, chat helpers, and BPB lengths."""

    def __init__(self, tokenizer: Tokenizer) -> None:
        self._tok = tokenizer
        self.pad_id = self._require_special_id(PAD_TOKEN)
        self.bos_id = self._require_special_id(BOS_TOKEN)
        self.eos_id = self._require_special_id(EOS_TOKEN)
        self.turn_start_id = self._require_special_id(TURN_START_TOKEN)
        self.turn_end_id = self._require_special_id(TURN_END_TOKEN)
        self.user_id = self._require_special_id(USER_TOKEN)
        self.assistant_id = self._require_special_id(ASSISTANT_TOKEN)
        self.system_id = self._require_special_id(SYSTEM_TOKEN)
        self._byte_lengths_cache: list[int] | None = None

    def _require_special_id(self, token: str) -> int:
        tok_id = self._tok.token_to_id(token)
        if tok_id is None:
            raise ValueError(f"Tokenizer is missing required special token {token!r}")
        return int(tok_id)

    @property
    def vocab_size(self) -> int:
        return int(self._tok.get_vocab_size())

    @property
    def special_tokens(self) -> dict[str, int]:
        return {tok: int(self._tok.token_to_id(tok)) for tok in SPECIAL_TOKENS}

    @property
    def stop_ids(self) -> set[int]:
        return stop_token_ids(self)

    @classmethod
    def train_from_iterator(
        cls,
        texts: Iterable[str],
        vocab_size: int = 16384,
        min_frequency: int = 2,
        show_progress: bool = False,
    ) -> MiniTokenizer:
        """Train a byte-level BPE tokenizer on an iterator of strings using Rust `tokenizers`."""
        min_vocab = len(SPECIAL_TOKENS) + 256
        if vocab_size < min_vocab or vocab_size > 65535:
            raise ValueError(
                f"vocab_size must be in [{min_vocab}, 65535] (256 bytes + {len(SPECIAL_TOKENS)} "
                f"special tokens, uint16-safe), got {vocab_size}"
            )

        tok = Tokenizer(models.BPE())
        tok.pre_tokenizer = pre_tokenizers.Sequence(
            [
                pre_tokenizers.Split(Regex(PRETOKENIZE_PATTERN), behavior="isolated"),
                pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
            ]
        )
        tok.decoder = decoders.ByteLevel()

        trainer = trainers.BpeTrainer(
            vocab_size=vocab_size,
            min_frequency=min_frequency,
            special_tokens=list(SPECIAL_TOKENS),
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            show_progress=show_progress,
        )
        tok.train_from_iterator(texts, trainer=trainer)
        return cls(tok)

    def encode(
        self,
        text: str,
        *,
        add_bos: bool = False,
        add_eos: bool = False,
        allow_special: bool = False,
    ) -> list[int]:
        """
        Encode text into token IDs.

        When `allow_special=False` (default), literal special-token strings in `text` (such as
        `"<|turn_end|>"` or `"<|eos|>"`) are encoded as ordinary text rather than control IDs.
        """
        if not text:
            ids: list[int] = []
        elif allow_special or "<|" not in text:
            ids = list(self._tok.encode(text, add_special_tokens=False).ids)
        else:
            ids = []
            for piece in _split_literal_specials(text):
                ids.extend(self._tok.encode(piece, add_special_tokens=False).ids)

        if add_bos:
            ids = [self.bos_id] + ids
        if add_eos:
            ids = ids + [self.eos_id]
        return ids

    def encode_batch(
        self,
        texts: Sequence[str],
        *,
        add_bos: bool = False,
        add_eos: bool = False,
        allow_special: bool = False,
    ) -> list[list[int]]:
        """Fast batched Rust encoding with safe handling of literal special-token strings."""
        if not texts:
            return []
        if allow_special or all("<|" not in t for t in texts):
            encs = self._tok.encode_batch(list(texts), add_special_tokens=False)
            results = [list(e.ids) for e in encs]
        else:
            results = []
            safe_indices: list[int] = []
            safe_texts: list[str] = []
            for idx, t in enumerate(texts):
                if "<|" not in t:
                    safe_indices.append(idx)
                    safe_texts.append(t)
                    results.append([])
                else:
                    results.append(self.encode(t, allow_special=False))
            if safe_texts:
                encs = self._tok.encode_batch(safe_texts, add_special_tokens=False)
                for idx, enc in zip(safe_indices, encs):
                    results[idx] = list(enc.ids)

        if add_bos or add_eos:
            out: list[list[int]] = []
            for ids in results:
                if add_bos:
                    ids = [self.bos_id] + ids
                if add_eos:
                    ids = ids + [self.eos_id]
                out.append(ids)
            return out
        return results

    def decode(self, ids: Sequence[int], *, skip_special_tokens: bool = False) -> str:
        """Decode token IDs back into a UTF-8 string."""
        return self._tok.decode(list(ids), skip_special_tokens=skip_special_tokens)

    def token_byte_lengths(self) -> list[int]:
        """
        Exact raw UTF-8 byte length of every token ID (special tokens have length 0).

        Computed directly from the byte-level vocabulary so single partial-UTF-8 tokens count
        their true byte count instead of U+FFFD replacement bytes from `.decode([tok_id])`.
        """
        if self._byte_lengths_cache is not None:
            return list(self._byte_lengths_cache)

        vocab = self._tok.get_vocab(with_added_tokens=True)
        special_ids = set(self.special_tokens.values())
        lengths = [0] * self.vocab_size
        for tok_str, tok_id in vocab.items():
            if tok_id in special_ids:
                lengths[tok_id] = 0
            else:
                # In byte-level BPE, every character in `tok_str` maps 1-to-1 to one raw UTF-8 byte.
                lengths[tok_id] = len(tok_str)
        self._byte_lengths_cache = lengths
        return list(lengths)

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        self._tok.save(str(out))
        return out

    @classmethod
    def load(cls, path: str | Path) -> MiniTokenizer:
        return cls(Tokenizer.from_file(str(path)))

    def fingerprint(self) -> str:
        """Stable SHA-256 hash of the tokenizer vocabulary, merges, and config."""
        payload = json.loads(self._tok.to_str())
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(canonical).hexdigest()

    def to_json_dict(self) -> dict:
        return json.loads(self._tok.to_str())

    def chars_per_token(self, texts: Sequence[str]) -> float:
        """Compression diagnostic: average UTF-8 characters per token."""
        total_chars = sum(len(t) for t in texts)
        total_tokens = sum(len(self.encode(t)) for t in texts)
        return total_chars / max(total_tokens, 1)

    # Convenience chat methods delegating to `chat.py`
    def encode_chat_turn(self, role: str, content: str) -> tuple[list[int], list[bool]]:
        return encode_chat_turn(self, role, content)

    def encode_chat_prompt(
        self,
        messages: Sequence[dict[str, str]],
        *,
        add_generation_prompt: bool = True,
    ) -> list[int]:
        return encode_chat_prompt(self, messages, add_generation_prompt=add_generation_prompt)

    def encode_chat_with_mask(
        self,
        messages: Sequence[dict[str, str]],
        max_seq_len: int,
    ) -> tuple[list[int], list[int]]:
        return encode_chat_with_mask(self, messages, max_seq_len)


class EducationalBPE:
    """
    ~90-line pure-Python reference byte-level BPE for transparency and parity verification.

    Can either train from scratch (`train()`) or load the exact vocab & merge table from a
    `MiniTokenizer` (`from_fast_tokenizer()`) to prove exact token-ID parity with Rust.
    """

    def __init__(
        self,
        vocab: dict[str, int],
        merges: Sequence[tuple[str, str]],
        special_tokens: Sequence[str] = SPECIAL_TOKENS,
    ) -> None:
        self.vocab = dict(vocab)
        self.id_to_token = {i: tok for tok, i in self.vocab.items()}
        self.merges = list(merges)
        self.merge_ranks = {pair: rank for rank, pair in enumerate(self.merges)}
        self.special_tokens = {tok: self.vocab[tok] for tok in special_tokens if tok in self.vocab}
        if self.special_tokens:
            escaped = sorted((re.escape(t) for t in self.special_tokens), key=len, reverse=True)
            self._special_re: re.Pattern[str] | None = re.compile("(" + "|".join(escaped) + ")")
        else:
            self._special_re = None

    @classmethod
    def from_fast_tokenizer(cls, fast_tok: MiniTokenizer) -> EducationalBPE:
        """Build the pure-Python encoder from a `MiniTokenizer`'s exact vocab and merge table."""
        data = fast_tok.to_json_dict()
        model_data = data["model"]
        merges: list[tuple[str, str]] = []
        for entry in model_data["merges"]:
            if isinstance(entry, str):
                a, b = entry.split(" ", 1)
                merges.append((a, b))
            else:
                merges.append((entry[0], entry[1]))
        return cls(vocab=model_data["vocab"], merges=merges, special_tokens=SPECIAL_TOKENS)

    @classmethod
    def train(cls, texts: Iterable[str], num_merges: int) -> EducationalBPE:
        """Train byte-level BPE from scratch in pure Python (for small corpora & learning)."""
        vocab: dict[str, int] = {tok: i for i, tok in enumerate(SPECIAL_TOKENS)}
        for byte_val in range(256):
            ch = _BYTE_ENCODER[byte_val]
            if ch not in vocab:
                vocab[ch] = len(vocab)

        word_freqs: Counter[tuple[str, ...]] = Counter()
        for text in texts:
            for chunk in _PRETOKENIZE_RE.findall(text):
                symbols = tuple(_BYTE_ENCODER[b] for b in chunk.encode("utf-8"))
                if symbols:
                    word_freqs[symbols] += 1

        merges: list[tuple[str, str]] = []
        for _ in range(num_merges):
            pair_counts: Counter[tuple[str, str]] = Counter()
            for symbols, freq in word_freqs.items():
                for a, b in zip(symbols, symbols[1:]):
                    pair_counts[(a, b)] += freq
            if not pair_counts:
                break
            best_pair = min(pair_counts.items(), key=lambda kv: (-kv[1], kv[0]))[0]
            merged_sym = best_pair[0] + best_pair[1]
            merges.append(best_pair)
            if merged_sym not in vocab:
                vocab[merged_sym] = len(vocab)

            new_freqs: Counter[tuple[str, ...]] = Counter()
            for symbols, freq in word_freqs.items():
                out: list[str] = []
                i = 0
                n = len(symbols)
                while i < n:
                    if i + 1 < n and symbols[i] == best_pair[0] and symbols[i + 1] == best_pair[1]:
                        out.append(merged_sym)
                        i += 2
                    else:
                        out.append(symbols[i])
                        i += 1
                new_freqs[tuple(out)] += freq
            word_freqs = new_freqs

        return cls(vocab=vocab, merges=merges, special_tokens=SPECIAL_TOKENS)

    def _encode_chunk(self, chunk: str) -> list[int]:
        symbols = [_BYTE_ENCODER[b] for b in chunk.encode("utf-8")]
        while len(symbols) >= 2:
            best_rank: int | None = None
            best_pair: tuple[str, str] | None = None
            for pair in zip(symbols, symbols[1:]):
                rank = self.merge_ranks.get(pair)
                if rank is not None and (best_rank is None or rank < best_rank):
                    best_rank = rank
                    best_pair = pair
            if best_pair is None:
                break
            merged = best_pair[0] + best_pair[1]
            new_symbols: list[str] = []
            i = 0
            n = len(symbols)
            while i < n:
                if i + 1 < n and symbols[i] == best_pair[0] and symbols[i + 1] == best_pair[1]:
                    new_symbols.append(merged)
                    i += 2
                else:
                    new_symbols.append(symbols[i])
                    i += 1
            symbols = new_symbols
        return [self.vocab[s] for s in symbols]

    def encode(self, text: str, *, allow_special: bool = False) -> list[int]:
        """Encode text matching `MiniTokenizer.encode(..., allow_special=...)` bit-for-bit."""
        if not text:
            return []
        if not allow_special:
            ids: list[int] = []
            for piece in _split_literal_specials(text):
                for chunk in _PRETOKENIZE_RE.findall(piece):
                    ids.extend(self._encode_chunk(chunk))
            return ids

        parts = self._special_re.split(text) if self._special_re else [text]
        ids = []
        for part in parts:
            if not part:
                continue
            if part in self.special_tokens:
                ids.append(self.special_tokens[part])
            else:
                for chunk in _PRETOKENIZE_RE.findall(part):
                    ids.extend(self._encode_chunk(chunk))
        return ids

    def decode(self, ids: Sequence[int], *, skip_special_tokens: bool = False) -> str:
        special_ids = set(self.special_tokens.values())
        out_parts: list[str] = []
        byte_buf = bytearray()

        def flush_bytes() -> None:
            if byte_buf:
                out_parts.append(byte_buf.decode("utf-8", errors="replace"))
                byte_buf.clear()

        for tok_id in ids:
            if tok_id in special_ids:
                flush_bytes()
                if not skip_special_tokens:
                    out_parts.append(self.id_to_token[tok_id])
            else:
                for ch in self.id_to_token[tok_id]:
                    byte_buf.append(_BYTE_DECODER[ch])
        flush_bytes()
        return "".join(out_parts)

"""
Chat special tokens, prompt formatting, and verified assistant-only SFT loss masking.

Design rules (`research/CONTEXT.md` Stage 6 & `AGENTS.md`):
  - Dedicated chat turn markers (`<|turn_start|>`, `<|turn_end|>`, `<|user|>`, `<|assistant|>`,
    `<|system|>`) are strictly separate from pretraining `<|eos|>`.
  - User/assistant message text is encoded with `allow_special=False` so literal strings like
    `"<|turn_end|>"` in user inputs never forge control tokens or corrupt SFT masks.
  - SFT builds `(ids, supervised_mask)` together, truncates BOTH to `max_seq_len + 1` BEFORE
    shifting, and masks everything except assistant content tokens and the assistant's closing
    `<|turn_end|>` token to `ignore_index = -100`.
"""

from __future__ import annotations

from typing import Protocol, Sequence

PAD_TOKEN = "<|pad|>"
BOS_TOKEN = "<|bos|>"
EOS_TOKEN = "<|eos|>"
TURN_START_TOKEN = "<|turn_start|>"
TURN_END_TOKEN = "<|turn_end|>"
USER_TOKEN = "<|user|>"
ASSISTANT_TOKEN = "<|assistant|>"
SYSTEM_TOKEN = "<|system|>"

SPECIAL_TOKENS: tuple[str, ...] = (
    PAD_TOKEN,
    BOS_TOKEN,
    EOS_TOKEN,
    TURN_START_TOKEN,
    TURN_END_TOKEN,
    USER_TOKEN,
    ASSISTANT_TOKEN,
    SYSTEM_TOKEN,
)

IGNORE_INDEX = -100


class _ChatTokenizerLike(Protocol):
    bos_id: int
    eos_id: int
    turn_start_id: int
    turn_end_id: int
    user_id: int
    assistant_id: int
    system_id: int

    def encode(
        self,
        text: str,
        *,
        add_bos: bool = False,
        add_eos: bool = False,
        allow_special: bool = False,
    ) -> list[int]: ...


def normalize_role(role: str) -> str:
    """Map dataset role aliases (e.g. OASST `prompter`) to canonical roles."""
    mapping = {
        "user": "user",
        "prompter": "user",
        "human": "user",
        "assistant": "assistant",
        "system": "system",
    }
    key = role.strip().lower()
    if key not in mapping:
        raise ValueError(f"Unsupported chat role {role!r}; expected user/assistant/system")
    return mapping[key]


def role_token_id(tokenizer: _ChatTokenizerLike, role: str) -> int:
    canonical = normalize_role(role)
    if canonical == "user":
        return tokenizer.user_id
    if canonical == "assistant":
        return tokenizer.assistant_id
    return tokenizer.system_id


def stop_token_ids(tokenizer: _ChatTokenizerLike) -> set[int]:
    """Tokens that stop autoregressive chat generation."""
    return {tokenizer.turn_end_id, tokenizer.eos_id}


def encode_chat_turn(
    tokenizer: _ChatTokenizerLike,
    role: str,
    content: str,
) -> tuple[list[int], list[bool]]:
    """
    Encode one turn: `<|turn_start|><|role|>\n{content}<|turn_end|>\n`.

    Returns `(token_ids, supervised_mask)` where `supervised_mask[i]` is True ONLY on
    assistant content tokens and the assistant's closing `<|turn_end|>` token (never on
    role headers, leading newline, or trailing newline).
    """
    canonical = normalize_role(role)
    r_id = role_token_id(tokenizer, canonical)
    nl_ids = tokenizer.encode("\n", allow_special=False)
    body_ids = tokenizer.encode(content, allow_special=False)

    header_ids = [tokenizer.turn_start_id, r_id] + nl_ids
    is_asst = canonical == "assistant"

    ids = header_ids + body_ids + [tokenizer.turn_end_id] + nl_ids
    mask = (
        [False] * len(header_ids)
        + [is_asst] * len(body_ids)
        + [is_asst]  # closing <|turn_end|>
        + [False] * len(nl_ids)
    )
    return ids, mask


def encode_chat_prompt(
    tokenizer: _ChatTokenizerLike,
    messages: Sequence[dict[str, str]],
    *,
    add_generation_prompt: bool = True,
) -> list[int]:
    """Encode a chat history for inference, optionally opening an assistant response header."""
    ids: list[int] = [tokenizer.bos_id]
    for msg in messages:
        turn_ids, _ = encode_chat_turn(tokenizer, msg["role"], msg["content"])
        ids.extend(turn_ids)
    if add_generation_prompt:
        nl_ids = tokenizer.encode("\n", allow_special=False)
        ids.extend([tokenizer.turn_start_id, tokenizer.assistant_id] + nl_ids)
    return ids


def encode_chat_with_mask(
    tokenizer: _ChatTokenizerLike,
    messages: Sequence[dict[str, str]],
    max_seq_len: int,
    *,
    ignore_index: int = IGNORE_INDEX,
) -> tuple[list[int], list[int]]:
    """
    Build shifted `(input_ids, targets)` for SFT from a multi-turn conversation.

    Steps (prevents truncation/shift misalignment bugs):
      1. Build full token sequence `ids` and boolean `mask` together starting with `<|bos|>`.
      2. Truncate BOTH `ids` and `mask` to `max_seq_len + 1`.
      3. Shift by 1:
           input_ids = ids[:-1]
           targets   = [ids[i+1] if mask[i+1] else ignore_index for i in range(len(ids)-1)]
    """
    if max_seq_len <= 0:
        raise ValueError(f"max_seq_len must be positive, got {max_seq_len}")

    ids: list[int] = [tokenizer.bos_id]
    mask: list[bool] = [False]

    for msg in messages:
        turn_ids, turn_mask = encode_chat_turn(tokenizer, msg["role"], msg["content"])
        ids.extend(turn_ids)
        mask.extend(turn_mask)

    # Truncate BEFORE shifting so input_ids and targets always stay aligned and <= max_seq_len.
    ids = ids[: max_seq_len + 1]
    mask = mask[: max_seq_len + 1]

    if len(ids) < 2:
        return [], []

    input_ids = ids[:-1]
    targets = [tok_id if keep else ignore_index for tok_id, keep in zip(ids[1:], mask[1:])]
    return input_ids, targets

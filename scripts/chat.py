"""
Chat with a MiniLlama checkpoint: interactive REPL or single `--prompt`, with UTF-8-safe streaming.

Examples:
    python scripts/chat.py --checkpoint checkpoints/sft/final.pt --tokenizer data/shards/tokenizer.json
    python scripts/chat.py --checkpoint ckpt.pt --tokenizer tok.json --prompt "Hi!" --temperature 0
REPL commands: /reset clears history, /exit quits.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch  # noqa: E402

from minillm.inference.generate import generate_tokens, stream_decode_delta  # noqa: E402
from minillm.tokenizer import MiniTokenizer  # noqa: E402
from minillm.training.checkpoint import load_model_from_checkpoint  # noqa: E402


def reply(model, tok: MiniTokenizer, history: list[dict[str, str]], args: argparse.Namespace) -> str:
    """Stream one assistant reply to stdout, dropping the oldest turns if the context is full."""
    budget = model.config.max_seq_len - args.max_new_tokens
    prompt = tok.encode_chat_prompt(history)
    first = 1 if history and history[0]["role"] == "system" else 0  # never drop the system prompt
    while len(prompt) > budget and len(history) - first > 1:
        # Evict complete (user, assistant) turn pairs so no orphaned assistant turn remains.
        if (
            len(history) - first > 2
            and history[first]["role"] == "user"
            and history[first + 1]["role"] == "assistant"
        ):
            del history[first : first + 2]
        else:
            del history[first]
        prompt = tok.encode_chat_prompt(history)

    state = {"text": ""}

    def on_token(ids: list[int]) -> None:
        delta, state["text"] = stream_decode_delta(tok, ids, state["text"])
        print(delta, end="", flush=True)

    ids = generate_tokens(model, prompt, max_new_tokens=args.max_new_tokens, temperature=args.temperature,
                          top_p=args.top_p, repetition_penalty=args.repetition_penalty, stop_ids=tok.stop_ids,
                          use_cache=not args.no_cache, seed=args.seed, on_token=on_token)
    print()
    return tok.decode(ids, skip_special_tokens=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--tokenizer", required=True)
    p.add_argument("--prompt", default=None, help="single-turn mode; omit for the interactive REPL")
    p.add_argument("--system", default=None, help="optional system message")
    p.add_argument("--temperature", type=float, default=0.7, help="0 = greedy")
    p.add_argument("--top-p", type=float, default=0.9)
    p.add_argument("--repetition-penalty", type=float, default=1.1)
    p.add_argument("--max-new-tokens", type=int, default=256)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--no-cache", action="store_true", help="recompute the full sequence each step")
    p.add_argument("--device", default=None)
    args = p.parse_args()

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    dtype = torch.bfloat16 if device.type == "cuda" and torch.cuda.is_bf16_supported() else torch.float32
    model, cfg, ckpt = load_model_from_checkpoint(args.checkpoint, device=device, dtype=dtype)
    tok = MiniTokenizer.load(args.tokenizer)
    ckpt_tok = ckpt.get("tokenizer_sha256") or ""
    if ckpt_tok and ckpt_tok != tok.fingerprint():
        raise SystemExit("Tokenizer fingerprint does not match the checkpoint's tokenizer")
    del ckpt
    print(f"Loaded {args.checkpoint} ({model.num_parameters():,} params, {device}, {dtype})", file=sys.stderr)

    base: list[dict[str, str]] = [{"role": "system", "content": args.system}] if args.system else []
    if args.prompt is not None:
        reply(model, tok, base + [{"role": "user", "content": args.prompt}], args)
        return

    history = list(base)
    while True:
        try:
            user = input("\nyou> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if user in ("/exit", "/quit"):
            break
        if user == "/reset":
            history = list(base)
            print("(history cleared)")
            continue
        if not user:
            continue
        history.append({"role": "user", "content": user})
        print("bot> ", end="", flush=True)
        history.append({"role": "assistant", "content": reply(model, tok, history, args)})


if __name__ == "__main__":
    main()

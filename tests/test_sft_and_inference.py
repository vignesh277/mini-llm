"""Tests for SFT data/labels/loss, generation contracts, UTF-8 streaming, BPB evaluation & benchmarks."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from minillm.config import SFTConfig, get_model_preset
from minillm.data.sft_datasets import (
    SFTDataset,
    collate_sft_batch,
    hash_is_val,
    load_jsonl_conversations,
    reconstruct_oasst_conversations,
)
from minillm.inference.eval import benchmark_throughput, compute_bpb, evaluate_model
from minillm.inference.generate import generate_chat_reply, generate_tokens, stream_decode_delta
from minillm.model import MiniLlama
from minillm.tokenizer import IGNORE_INDEX, MiniTokenizer
from minillm.training.sft import DEFAULT_EVAL_PROMPTS, run_sft, token_normalized_backward

CORPUS = [
    "Hello there! How can I help you today?\n",
    "The quick brown fox jumps over the lazy dog.\n",
    "Rocket emoji 🚀, fire 🔥, café, naïve, 世界, नमस्ते.\n",
    "What is 2 plus 3? 2 plus 3 is 5.\n",
] * 20


@pytest.fixture(scope="module")
def tok() -> MiniTokenizer:
    return MiniTokenizer.train_from_iterator(CORPUS, vocab_size=400, min_frequency=2)


@pytest.fixture(scope="module")
def tiny_model(tok: MiniTokenizer) -> MiniLlama:
    torch.manual_seed(0)
    cfg = get_model_preset("tiny", vocab_size=tok.vocab_size, max_seq_len=64)
    return MiniLlama(cfg).eval()


# ---------------------------------------------------------------------------
# OASST reconstruction & JSONL
# ---------------------------------------------------------------------------


def _row(mid, parent, tree, role, text, *, rank=None, lang="en", deleted=False, review=True):
    return {
        "message_id": mid, "parent_id": parent, "message_tree_id": tree, "role": role, "text": text,
        "rank": rank, "lang": lang, "deleted": deleted, "review_result": review,
    }


OASST_ROWS = [
    _row("m1", None, "t1", "prompter", "Hi"),
    _row("m2", "m1", "t1", "assistant", "Second best", rank=1),
    _row("m3", "m1", "t1", "assistant", "Best", rank=0),
    _row("m4", "m3", "t1", "prompter", "Tell me more?"),
    _row("m5", "m4", "t1", "assistant", "Deleted reply", rank=0, deleted=True),
    _row("m1", None, "t1", "prompter", "Hi (duplicate row from oasst1)"),
    _row("m6", None, "t2", "prompter", "Hallo", lang="de"),
    _row("m7", "m6", "t2", "assistant", "Hallo zurück", lang="de"),
    _row("m8", None, "t3", "prompter", "Question"),
    _row("m9", "m8", "t3", "assistant", "Rejected by review", rank=0, review=False),
    _row("m10", "m8", "t3", "assistant", "Unreviewed but fine", review=None),
    _row("m11", None, "t4", "prompter", "No reply ever"),
]


def test_oasst_reconstruction_filters_dedups_and_walks_best_child() -> None:
    convos = reconstruct_oasst_conversations(OASST_ROWS, lang="en")
    assert convos == [
        # m4 is a trailing user turn after its only reply was deleted -> trimmed off.
        ("t1", [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Best"}]),
        # review_result=False (m9) dropped; review_result=None with rank=None is the fallback.
        ("t3", [{"role": "user", "content": "Question"}, {"role": "assistant", "content": "Unreviewed but fine"}]),
    ]
    # t2 (German) and t4 (no assistant reply) produce nothing.

    branches = reconstruct_oasst_conversations(OASST_ROWS, lang="en", only_top_rank=False)
    t1 = [c for tid, c in branches if tid == "t1"]
    assert [c[-1]["content"] for c in t1] == ["Best", "Second best"]
    # Every branch carries the SAME tree id -> hashed split never separates branches of one tree.
    splits = {hash_is_val(tid, 0.5, seed=1) for tid, _ in branches if tid == "t1"}
    assert len(splits) == 1

    de = reconstruct_oasst_conversations(OASST_ROWS, lang="de")
    assert de == [("t2", [{"role": "user", "content": "Hallo"}, {"role": "assistant", "content": "Hallo zurück"}])]


def test_load_jsonl_conversations(tmp_path: Path) -> None:
    path = tmp_path / "task.jsonl"
    lines = [
        {"id": "a", "messages": [{"role": "user", "content": "Q1"}, {"role": "assistant", "content": "A1"}]},
        {"messages": [{"role": "human", "content": "Q2"}, {"role": "assistant", "content": "A2"}]},
    ]
    path.write_text("\n".join(json.dumps(x) for x in lines) + "\n\n", encoding="utf-8")
    convos = load_jsonl_conversations(path)
    assert [cid for cid, _ in convos] == ["a", "task.jsonl:2"]
    assert convos[1][1][0] == {"role": "user", "content": "Q2"}


# ---------------------------------------------------------------------------
# SFT labels, dropping, padding & exact token-normalized loss
# ---------------------------------------------------------------------------


def test_sft_labels_only_supervise_assistant_and_drop_empty(tok: MiniTokenizer) -> None:
    convo = [{"role": "user", "content": "Hello there!"}, {"role": "assistant", "content": "How can I help?"}]
    input_ids, targets = tok.encode_chat_with_mask(convo, max_seq_len=64)
    assert len(input_ids) == len(targets)
    supervised = [t for t in targets if t != IGNORE_INDEX]
    assert tok.decode(supervised) == "How can I help?<|turn_end|>"
    # Shift check: every supervised target equals the NEXT input token.
    for i, t in enumerate(targets[:-1]):
        if t != IGNORE_INDEX:
            assert input_ids[i + 1] == t

    long_user = [{"role": "user", "content": "The quick brown fox. " * 20}, {"role": "assistant", "content": "Ok"}]
    ds = SFTDataset([convo, long_user], tok, max_seq_len=24)
    assert len(ds) == 1 and ds.num_dropped == 1  # truncation removed every assistant token

    short = [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello"}]
    ds2 = SFTDataset([convo, short], tok, max_seq_len=64)
    x, y = collate_sft_batch([ds2[0], ds2[1]], pad_id=tok.pad_id)
    n0, n1 = len(ds2[0][0]), len(ds2[1][0])
    assert x.shape == y.shape == (2, max(n0, n1))
    assert n1 < n0
    assert torch.all(x[1, n1:] == tok.pad_id) and torch.all(y[1, n1:] == IGNORE_INDEX)
    assert x[1, :n1].tolist() == ds2[1][0]  # right padding keeps real tokens at their positions


def test_token_normalized_accumulation_matches_full_batch_mean(tok: MiniTokenizer) -> None:
    torch.manual_seed(3)
    cfg = get_model_preset("tiny", vocab_size=tok.vocab_size, max_seq_len=96)
    model = MiniLlama(cfg)
    convos = [
        [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello there! How can I help you today?"}],
        [{"role": "user", "content": "What is 2 plus 3?"}, {"role": "assistant", "content": "5."}],
        [{"role": "user", "content": "Fox?"}, {"role": "assistant", "content": "The quick brown fox jumps."}],
    ]
    ds = SFTDataset(convos, tok, max_seq_len=96)
    micro = [collate_sft_batch([ds[0]], tok.pad_id), collate_sft_batch([ds[1], ds[2]], tok.pad_id)]
    counts = [int((y != IGNORE_INDEX).sum()) for _, y in micro]
    assert counts[0] != counts[1]

    model.zero_grad()
    window_loss, n_valid = token_normalized_backward(model, micro, device=torch.device("cpu"))
    grads_acc = [p.grad.clone() for p in model.parameters()]
    assert n_valid == sum(counts)

    model.zero_grad()
    x_all, y_all = collate_sft_batch([ds[0], ds[1], ds[2]], tok.pad_id)
    _, full_mean = model(x_all, targets=y_all)  # mean over ALL supervised tokens in the window
    full_mean.backward()
    assert window_loss == pytest.approx(full_mean.item(), rel=1e-5)
    for g_acc, p in zip(grads_acc, model.parameters()):
        assert torch.allclose(g_acc, p.grad, atol=1e-6)

    # The naive average of microbatch means weights tokens unequally -> different value.
    with torch.no_grad():
        naive = sum(model(x, targets=y)[1].item() for x, y in micro) / len(micro)
    assert abs(naive - full_mean.item()) > 1e-4


# ---------------------------------------------------------------------------
# Generation contracts
# ---------------------------------------------------------------------------


def test_sampling_contract_validation_and_greedy(tiny_model: MiniLlama) -> None:
    prompt = [1, 10, 20, 30]
    with pytest.raises(ValueError, match="temperature"):
        generate_tokens(tiny_model, prompt, temperature=-0.1)
    with pytest.raises(ValueError, match="top_p"):
        generate_tokens(tiny_model, prompt, top_p=0.0)
    with pytest.raises(ValueError, match="repetition_penalty"):
        generate_tokens(tiny_model, prompt, repetition_penalty=0.9)

    out = generate_tokens(tiny_model, prompt, max_new_tokens=6, temperature=0.0)
    seq = list(prompt)
    with torch.no_grad():
        for _ in range(6):
            logits, _ = tiny_model(torch.tensor([seq]))
            seq.append(int(logits[0, -1].argmax()))
    assert out == seq[len(prompt) :]

    # Seeded sampling is reproducible; max_new_tokens caps at max_seq_len - len(prompt).
    a = generate_tokens(tiny_model, prompt, max_new_tokens=8, temperature=1.0, top_p=0.9, seed=7)
    b = generate_tokens(tiny_model, prompt, max_new_tokens=8, temperature=1.0, top_p=0.9, seed=7)
    assert a == b
    long_prompt = list(range(1, tiny_model.config.max_seq_len - 2))
    assert len(generate_tokens(tiny_model, long_prompt, max_new_tokens=50, temperature=0.0)) == 3


def test_cached_vs_uncached_greedy_parity_and_stop(tiny_model: MiniLlama, tok: MiniTokenizer) -> None:
    prompt = [tok.bos_id] + tok.encode("Hello there!")
    cached = generate_tokens(tiny_model, prompt, max_new_tokens=30, temperature=0.0, use_cache=True)
    uncached = generate_tokens(tiny_model, prompt, max_new_tokens=30, temperature=0.0, use_cache=False)
    assert len(cached) == 30
    assert cached == uncached

    stop = {cached[5]}
    stopped = generate_tokens(tiny_model, prompt, max_new_tokens=30, temperature=0.0, stop_ids=stop)
    assert stopped == cached[: cached.index(cached[5])]  # stop token excluded

    streamed: list[list[int]] = []
    generate_tokens(tiny_model, prompt, max_new_tokens=4, temperature=0.0, on_token=streamed.append)
    assert streamed == [cached[:i] for i in range(1, 5)]

    reply = generate_chat_reply(tiny_model, tok, [{"role": "user", "content": "Hi"}], max_new_tokens=5, temperature=0.0)
    assert isinstance(reply, str)


def test_stream_decode_delta_never_emits_partial_utf8(tok: MiniTokenizer) -> None:
    text = "Rocket 🚀 café 世界 नमस्ते"
    ids = tok.encode(text)
    # Precondition: at least one token is a partial multi-byte glyph on its own.
    assert any("\ufffd" in tok.decode([i]) for i in ids)

    prev, deltas = "", []
    for i in range(1, len(ids) + 1):
        delta, prev = stream_decode_delta(tok, ids[:i], prev)
        assert "\ufffd" not in delta
        deltas.append(delta)
    assert "".join(deltas) == text == prev


# ---------------------------------------------------------------------------
# BPB evaluation & throughput benchmark
# ---------------------------------------------------------------------------


def test_compute_bpb_exact() -> None:
    assert compute_bpb(100.0, 50) == pytest.approx(100.0 / (50 * math.log(2.0)))
    with pytest.raises(ValueError):
        compute_bpb(1.0, 0)


def test_evaluate_model_exact_sums_and_masking(tiny_model: MiniLlama, tok: MiniTokenizer) -> None:
    lengths = tok.token_byte_lengths()
    one_byte = [i for i, n in enumerate(lengths) if n == 1][:6]
    multi = [i for i, n in enumerate(lengths) if n >= 4][:6]
    assert len(one_byte) == 6 and len(multi) == 6

    x1 = torch.tensor([one_byte + multi])
    y1 = torch.tensor([multi[:3] + [IGNORE_INDEX, tok.turn_end_id] + one_byte[:5] + [IGNORE_INDEX] + multi[3:4]])
    x2 = torch.tensor([one_byte[:4]])
    y2 = torch.tensor([one_byte[1:4] + [IGNORE_INDEX]])
    batches = [(x1, y1), (x2, y2)]

    res = evaluate_model(tiny_model, batches, tokenizer=tok, device=torch.device("cpu"), use_doc_mask=False)

    nll, n_tok, n_bytes, per_tok_ratio, per_batch_bpb = 0.0, 0, 0, [], []
    with torch.no_grad():
        for x, y in batches:
            logits, _ = tiny_model(x)
            losses = F.cross_entropy(logits[0].float(), y[0], ignore_index=IGNORE_INDEX, reduction="none")
            valid = y[0] != IGNORE_INDEX
            b_nll, b_bytes = losses[valid].sum().item(), sum(lengths[t] for t in y[0][valid].tolist())
            nll += b_nll
            n_tok += int(valid.sum())
            n_bytes += b_bytes
            per_batch_bpb.append(compute_bpb(b_nll, b_bytes))
            per_tok_ratio += [
                l / (lengths[t] * math.log(2.0)) for l, t in zip(losses[valid].tolist(), y[0][valid].tolist()) if lengths[t]
            ]

    assert res["target_tokens"] == n_tok == 13  # -100 excluded; special <|turn_end|> counted
    assert res["target_bytes"] == n_bytes  # special contributes 0 bytes
    assert res["nll_sum"] == pytest.approx(nll, rel=1e-6)
    assert res["loss"] == pytest.approx(nll / n_tok, rel=1e-6)
    assert res["bpb"] == pytest.approx(nll / (n_bytes * math.log(2.0)), rel=1e-6)
    # Naive alternatives differ on unequal-byte tokens / unequal-size batches.
    assert abs(res["bpb"] - sum(per_tok_ratio) / len(per_tok_ratio)) > 1e-3
    assert abs(res["bpb"] - sum(per_batch_bpb) / len(per_batch_bpb)) > 1e-3

    with_mask = evaluate_model(tiny_model, batches, tokenizer=tok, device=torch.device("cpu"), use_doc_mask=True)
    assert with_mask["target_bytes"] == n_bytes and math.isfinite(with_mask["bpb"])


def test_benchmark_throughput_cpu_smoke() -> None:
    cfg = get_model_preset("tiny", max_seq_len=64)
    res = benchmark_throughput(cfg, seq_len=32, micro_batch_size=2, steps=2, warmup_steps=1, dtype="bfloat16",
                               cu_per_hour=0.08, device="cpu")
    assert res["dtype_used"] == "float32"
    assert res["total_tokens"] == 3 * 2 * 32
    assert res["tokens_per_sec"] > 0 and res["total_sec"] >= res["steady_sec"]
    expected = res["total_tokens"] / ((res["total_sec"] / 3600.0) * 0.08)
    assert res["tokens_per_cu"] == pytest.approx(expected)
    assert math.isfinite(res["final_loss"])


# ---------------------------------------------------------------------------
# End-to-end SFT smoke run
# ---------------------------------------------------------------------------


def test_run_sft_smoke(tmp_path: Path) -> None:
    from minillm.training.checkpoint import load_model_from_checkpoint

    assert 8 <= len(DEFAULT_EVAL_PROMPTS) <= 12
    cfg = SFTConfig(smoke=True, out_dir=str(tmp_path / "sft"), max_steps=16, micro_batch_size=8,
                    grad_accum_steps=2, lr=3e-3, eval_interval=8, dtype="float32")
    res = run_sft(cfg, device="cpu")

    assert res["steps"] == 16
    assert math.isfinite(res["val_loss"]) and math.isfinite(res["val_bpb"])
    assert res["final_train_loss"] < res["first_train_loss"] - 0.5
    assert set(res["samples"]) == {0, 8, 16}  # 0 = base model before SFT
    model, model_cfg, ckpt = load_model_from_checkpoint(res["checkpoint"])
    assert ckpt["step"] == 16 and ckpt["train_config"]["stage"] == "sft"
    assert model_cfg.to_dict() == res["model_config"]


def test_sft_epoch_boundary_flushes_partial_window_and_mixed_val_precedence(monkeypatch) -> None:
    import datasets as hf_datasets
    from minillm.config import SFTConfig
    from minillm.data.sft_datasets import load_sft_splits
    from minillm.training.sft import _epoch_windows

    # 1. Partial grad_accum window (5 batches, accum=4) flushes cleanly at epoch end: 4 + 1 = 5.
    fake_loader = [(i, i) for i in range(5)]
    win_iter = _epoch_windows(fake_loader, grad_accum_steps=4)  # type: ignore[arg-type]
    e0_a, w0_a = next(win_iter)
    e0_b, w0_b = next(win_iter)
    e1_a, w1_a = next(win_iter)
    assert (e0_a, len(w0_a)) == (0, 4)
    assert (e0_b, len(w0_b)) == (0, 1)
    assert (e1_a, len(w1_a)) == (1, 4)

    # 2. Mixed datasets (one with upstream val split, one without) preserve upstream val trees!
    def _pair(tree: str, p_id: str, a_id: str, text: str) -> list[dict]:
        return [
            {
                "message_id": p_id, "parent_id": None, "message_tree_id": tree,
                "role": "prompter", "text": f"Q {text}", "lang": "en",
                "rank": None, "deleted": False, "review_result": True,
            },
            {
                "message_id": a_id, "parent_id": p_id, "message_tree_id": tree,
                "role": "assistant", "text": f"A {text}", "lang": "en",
                "rank": 0, "deleted": False, "review_result": True,
            },
        ]

    ds_with_val = {
        "train": _pair("t_train", "p1", "a1", "train_only"),
        "validation": _pair("t_val", "p2", "a2", "held_out_val"),
    }
    ds_no_val = {"train": _pair("t_extra", "p3", "a3", "extra_no_val")}
    monkeypatch.setattr(
        hf_datasets,
        "load_dataset",
        lambda name: ds_with_val if name == "ds_with_val" else ds_no_val,
    )
    cfg = SFTConfig(
        dataset_names=("ds_with_val", "ds_no_val"),
        val_fraction=0.0,  # Hash split puts nothing in val; upstream val MUST STILL stay in val!
    )
    train_convos, val_convos = load_sft_splits(cfg)
    val_texts = [c[0]["content"] for c in val_convos]
    train_texts = [c[0]["content"] for c in train_convos]
    assert "Q held_out_val" in val_texts
    assert "Q held_out_val" not in train_texts
    assert "Q train_only" in train_texts

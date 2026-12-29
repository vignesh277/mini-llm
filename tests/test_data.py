"""Document holdout, streaming, shard integrity and sampler replay."""

import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from minillm.data.pretrain_datasets import DATASET_PRESETS, is_val_doc, iter_documents, split_documents
from minillm.data.shards import ShardDataset, verify_manifest, write_shards
from minillm.tokenizer import MiniTokenizer


@pytest.fixture
def tokenizer():
    return MiniTokenizer.train_from_iterator(["hello world", "hello 🌍"], vocab_size=280)


def test_split_is_stable_by_id_before_tokenization():
    docs = [(str(i), f"story {i}") for i in range(150)] + [("5", "a second copy")]
    train, val = split_documents(iter(docs), val_fraction=0.2, seed=13)
    assert train and val and len(train) + len(val) == len(docs)
    assert set(dict(train)).isdisjoint(dict(val))
    assert split_documents(reversed(docs), val_fraction=0.2, seed=13) == (train[::-1], val[::-1])
    assert val == [doc for doc in docs if is_val_doc(doc[0], val_fraction=0.2, seed=13)]
    assert val != split_documents(docs, val_fraction=0.2, seed=14)[1]
    with pytest.raises(ValueError):
        is_val_doc("a", val_fraction=-0.1, seed=42)


@pytest.mark.parametrize("preset", ["common_pile", "tinystories", "fineweb_edu"])
def test_hf_always_streams_and_honors_limit(monkeypatch, preset):
    def load_dataset(name, **kwargs):
        assert name == DATASET_PRESETS[preset]
        assert kwargs == {"streaming": True, "revision": "pinned", "split": "train"}
        yield {"id": 0, "text": "first"}
        raise AssertionError("Fetched beyond max_docs")

    monkeypatch.setitem(sys.modules, "datasets", SimpleNamespace(load_dataset=load_dataset))
    assert list(iter_documents(preset, revision="pinned", max_docs=1)) == [("0", "first")]


def test_local_documents(tmp_path):
    path = tmp_path / "local.jsonl"
    path.write_text('{"id":"z","body":"one"}\n{"body":"two"}\n{"body":"two"}\n')
    docs = list(iter_documents("local", input_file=path, text_column="body"))
    assert docs[0] == ("z", "one")
    assert docs[1] == docs[2]
    lines = tmp_path / "stories.txt"
    lines.write_text("a\n\nb\n")
    assert [text for _, text in iter_documents("local", input_file=lines)] == ["a", "b"]


@pytest.mark.parametrize("bad_id", [-1, 65536])
def test_bounds_checked_before_cast(tmp_path, tokenizer, monkeypatch, bad_id):
    monkeypatch.setattr(tokenizer, "encode", lambda *args, **kwargs: [bad_id])
    with pytest.raises(ValueError, match="uint16"):
        write_shards([("bad", "doc")], tokenizer, tmp_path, split="train", dataset_name="test")
    assert not list(tmp_path.glob("*.bin"))


def test_shard_boundaries_and_sequential_targets(tmp_path, tokenizer):
    texts = ["hello 🌍", "<|eos|> is literal", "last"]
    path = write_shards(enumerate(texts), tokenizer, tmp_path, split="val",
                        dataset_name="test", revision="r1", tokens_per_shard=3)
    m = verify_manifest(path)
    assert m["tokenizer_sha256"] == tokenizer.fingerprint()
    assert m["revision"] == "r1" and m["split"] == "val"
    stream = [t for text in texts for t in tokenizer.encode(text, add_bos=True, add_eos=True)]
    assert m["total_tokens"] == len(stream)
    assert all(s["num_tokens"] <= 3 for s in m["shards"])
    assert [3 * i + j for i, s in enumerate(m["shards"]) for j in s["doc_offsets"]] == [
        i for i, t in enumerate(stream) if t == tokenizer.bos_id
    ]
    data = ShardDataset(path, seq_len=7)
    batches = list(data.iter_sequential_batches(2))
    assert len(list(data.iter_sequential_batches(2, max_batches=1))) == 1
    x, y = [torch.cat(items).flatten() for items in zip(*batches)]
    assert x.dtype == y.dtype == torch.long
    assert x[:len(stream) - 1].tolist() == stream[:-1]
    assert torch.equal(y == -100, x == tokenizer.eos_id)
    assert y[y != -100].tolist() == [t for t in stream[1:] if t != tokenizer.bos_id]
    assert int((y == tokenizer.eos_id).sum()) == len(texts)


def test_sampler_resume_is_independent_of_eval(tmp_path, tokenizer):
    path = write_shards([("0", "abc" * 50)], tokenizer, tmp_path, split="train",
                        dataset_name="fixture", tokens_per_shard=9)
    data = ShardDataset(path, 16, seed=7)
    data.next_batch(4)
    state = data.state_dict()
    list(data.iter_sequential_batches(2))
    other = ShardDataset(path, 16, seed=99)
    other.load_state_dict(state)
    for _ in range(3):
        for a, b in zip(data.next_batch(4), other.next_batch(4)):
            assert a.shape == (4, 16)
            assert torch.equal(a, b)


def test_manifest_rejects_damage(tmp_path, tokenizer):
    path = write_shards([("1", "hello")], tokenizer, tmp_path, split="train", dataset_name="tiny")
    manifest = verify_manifest(path)
    shard = tmp_path / manifest["shards"][0]["path"]
    tokens = np.fromfile(shard, dtype=np.uint16)
    tokens[1] ^= 1
    tokens.tofile(shard)
    with pytest.raises(ValueError, match="checksum"):
        verify_manifest(path)
    assert verify_manifest(path, check_hashes=False) == manifest
    manifest["total_tokens"] += 1
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="total_tokens"):
        verify_manifest(path, check_hashes=False)
    shard.write_bytes(b"")
    with pytest.raises(ValueError, match="size"):
        verify_manifest(path, check_hashes=False)

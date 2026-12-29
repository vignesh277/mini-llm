"""CPU verification for portable checkpoints, WSD, optimizer routing and pretraining."""

import json
import math
import pickle
import random
import shutil
import time
from pathlib import Path

import numpy as np
import pytest
import torch

from minillm.config import TrainConfig, get_model_preset
from minillm.data.shards import ShardDataset
from minillm.model import MiniLlama
from minillm.tokenizer import MiniTokenizer
from minillm.training import checkpoint, pretrain
from minillm.training.checkpoint import (
    find_latest_checkpoint, load_checkpoint, load_model_from_checkpoint,
    restore_rng_state, save_checkpoint,
)
from minillm.training.optimizer import Muon, WSDSchedule, build_optimizers, step_lr_schedulers


def _model_config(**kwargs):
    return get_model_preset("tiny", n_layers=1, d_model=32, d_ff=80, **kwargs)


def _train_config(root, **kwargs):
    return TrainConfig(
        data_dir=str(root / "missing"), out_dir=str(root), smoke=True, dtype="float32",
        micro_batch_size=2, seq_len=32, grad_accum_steps=2, peak_lr=0.003,
        max_steps=8, warmup_steps=2, ckpt_interval=4, eval_interval=4, log_interval=1, **kwargs,
    )


def test_checkpoint_weights_only_rng_and_model(tmp_path):
    cfg = _model_config()
    model = MiniLlama(cfg)
    wrapped = torch.nn.Module()
    wrapped._orig_mod = model
    assert find_latest_checkpoint(tmp_path) is None
    path = save_checkpoint(tmp_path, model=wrapped, model_config=cfg, step=7, tokens_seen=42,
                           tokenizer_sha256="tok", manifest_sha256="manifest")
    assert path.name == "step_0000007.pt" and find_latest_checkpoint(tmp_path) == path
    expected = random.random(), np.random.rand(), torch.rand(3)
    saved = torch.load(tmp_path / "latest.pt", weights_only=True)
    assert saved["version"] == 1 and saved["tokens_seen"] == 42
    assert saved["tokenizer_sha256"] == "tok" and saved["manifest_sha256"] == "manifest"
    assert saved["model"].keys() == model.state_dict().keys()
    reloaded, config, meta = load_model_from_checkpoint(path, dtype=torch.float64)
    assert config == cfg and meta["step"] == 7 and not reloaded.training
    for p, q in zip(model.parameters(), reloaded.parameters(), strict=True):
        torch.testing.assert_close(p.double(), q)
    restore_rng_state(saved["rng_state"])
    assert random.random() == expected[0] and np.random.rand() == expected[1]
    assert torch.equal(torch.rand(3), expected[2])


def test_drive_publish_and_failed_verification_preserve_previous(tmp_path, monkeypatch):
    cfg = _model_config()
    model = MiniLlama(cfg)
    local, drive = tmp_path / "local", tmp_path / "drive"

    def save(step):
        return save_checkpoint(local, model=model, model_config=cfg, step=step,
                               tokens_seen=step * 16, drive_dir=drive)

    first = save(1)
    second = save(2)
    assert load_checkpoint(drive / first.name)["step"] == 1
    assert find_latest_checkpoint(drive) == drive / second.name
    copy = shutil.copyfile

    def truncated_copy(src, dest):
        if dest.parent == drive:
            dest.write_bytes(b"")
        else:
            copy(src, dest)

    monkeypatch.setattr(checkpoint.shutil, "copyfile", truncated_copy)
    with pytest.raises((EOFError, pickle.UnpicklingError)):
        save(3)
    assert load_checkpoint(find_latest_checkpoint(local))["step"] == 3
    assert load_checkpoint(find_latest_checkpoint(drive))["step"] == 2
    assert load_checkpoint(drive / "latest.pt")["step"] == 2
    assert not list(drive.glob("*.tmp"))


def test_wsd_boundaries_and_serialization():
    schedule = WSDSchedule(max_steps=10, warmup_steps=2, decay_steps=4, peak_lr=0.01, min_lr=0.002)
    assert [schedule.lr_multiplier(i) for i in range(12)] == pytest.approx(
        [0, 0.5, 1, 1, 1, 1, 1, 0.8, 0.6, 0.4, 0.2, 0.2]
    )
    flat = WSDSchedule(3, 0, 0, 1.0)
    assert flat.lr_multiplier(0) == flat.lr_multiplier(3) == 1
    flat.load_state_dict(schedule.state_dict())
    assert flat == schedule


@pytest.mark.parametrize("kind", ["adamw", "muon"])
def test_optimizer_groups_and_finite_update(kind):
    cfg = TrainConfig(optimizer=kind)
    model = MiniLlama(_model_config(tie_embeddings=False))
    opts = build_optimizers(model, cfg)
    assert isinstance(opts[-1], torch.optim.AdamW)
    assert isinstance(opts[0], Muon) == (kind == "muon")
    hidden = {id(p) for p in model.split_parameter_groups()["hidden_2d"]}
    seen = []
    for opt in opts:
        for group in opt.param_groups:
            for p in group["params"]:
                seen.append(id(p))
                assert group["weight_decay"] == (cfg.weight_decay if id(p) in hidden else 0)
    assert sorted(seen) == sorted(map(id, model.parameters()))
    peaks = [o.param_groups[0]["lr"] for o in opts]
    step_lr_schedulers(opts, peaks, 0.25)
    step_lr_schedulers(opts, peaks, 0.5)
    tokens = torch.randint(0, 512, (2, 16))
    _, loss = model(tokens, targets=tokens.roll(-1, dims=1))
    loss.backward()
    before = [p.clone() for p in model.parameters()]
    for opt, peak in zip(opts, peaks):
        assert all(group["lr"] == 0.5 * peak for group in opt.param_groups)
        opt.step()
    for p, old in zip(model.parameters(), before):
        assert torch.isfinite(p).all() and not torch.equal(p, old)


def test_muon_rms_scale_and_decoupled_decay():
    p = torch.nn.Parameter(torch.ones(4, 1))
    opt = Muon([p], lr=0.1, weight_decay=0.2, ns_steps=1)
    p.grad = torch.tensor([[1.0], [0.0], [0.0], [0.0]])
    opt.step()
    expected = torch.full_like(p, 0.98)
    expected[0] -= 0.1 * 0.2 * math.sqrt(4) * (3.4445 - 4.775 + 2.0315)
    torch.testing.assert_close(p, expected)


def test_muon_lr_defaults_to_adamw_peak_lr(tmp_path):
    model = MiniLlama(_model_config())
    cfg = _train_config(tmp_path, optimizer="muon")
    assert cfg.muon_lr is None and cfg.effective_muon_lr == cfg.peak_lr
    muon, adamw = build_optimizers(model, cfg)
    assert isinstance(muon, Muon)
    assert {g["lr"] for g in muon.param_groups} == {g["lr"] for g in adamw.param_groups} == {cfg.peak_lr}
    override = _train_config(tmp_path, optimizer="muon", muon_lr=3e-3)
    assert build_optimizers(model, override)[0].param_groups[0]["lr"] == 3e-3
    with pytest.raises(ValueError):
        _train_config(tmp_path, optimizer="muon", muon_lr=0.0)


def test_muon_update_rms_matches_adamw_scale():
    # Moonshot scaling targets update RMS ~= 0.2 * lr for any matrix shape (Lemma 1 + Eq. 4).
    torch.manual_seed(0)
    lr = 1e-3
    for shape in [(64, 64), (32, 128), (128, 32)]:
        p = torch.nn.Parameter(torch.randn(shape))
        before = p.detach().clone()
        opt = Muon([p], lr=lr, momentum=0.0, weight_decay=0.0)
        p.grad = torch.randn(shape)
        opt.step()
        rms = (p.detach() - before).pow(2).mean().sqrt().item()
        assert 0.6 * 0.2 * lr < rms < 1.4 * 0.2 * lr, (shape, rms)


def test_resume_matches_uninterrupted_with_dropout_and_muon(tmp_path, monkeypatch):
    model_cfg = _model_config(dropout=0.15)
    continuous = _train_config(tmp_path / "continuous", optimizer="muon")
    interrupted = _train_config(tmp_path / "resumed", optimizer="muon")
    batches = []
    next_batch = ShardDataset.next_batch

    def record_batch(self, batch_size):
        x, y = next_batch(self, batch_size)
        batches.append((x.clone(), y.clone()))
        return x, y

    monkeypatch.setattr(ShardDataset, "next_batch", record_batch)
    reference = pretrain.run_pretrain(model_cfg, continuous, device="cpu")
    expected = batches.copy()
    batches.clear()

    def stop_after_save(*args, **kwargs):
        save_checkpoint(*args, **kwargs)
        raise InterruptedError("simulated disconnect")

    with monkeypatch.context() as patch:
        patch.setattr(pretrain, "save_checkpoint", stop_after_save)
        with pytest.raises(InterruptedError, match="disconnect"):
            pretrain.run_pretrain(model_cfg, interrupted, device="cpu")
    assert len(batches) == 4 * interrupted.grad_accum_steps
    resumed = pretrain.run_pretrain(model_cfg, interrupted, device="cpu")
    for (x, y), (a, b) in zip(batches, expected, strict=True):
        assert torch.equal(x, a) and torch.equal(y, b)
    full, replay = [load_checkpoint(run["checkpoint"]) for run in (reference, resumed)]
    assert full["step"] == replay["step"] == 8
    assert full["tokens_seen"] == replay["tokens_seen"] == 8 * interrupted.tokens_per_step
    assert full["sampler_state"] == replay["sampler_state"]
    torch.testing.assert_close(full["model"], replay["model"], rtol=0, atol=0)
    torch.testing.assert_close(full["optimizer_states"], replay["optimizer_states"], rtol=0, atol=0)


def test_cpu_smoke_loss_and_exact_bpb(tmp_path):
    cfg = _train_config(tmp_path, eval_batches=100)
    model_cfg = get_model_preset("tiny")
    start = time.perf_counter()
    result = pretrain.run_pretrain(model_cfg, cfg, device="cpu")
    assert time.perf_counter() - start < 60
    records = [json.loads(line) for line in Path(result["metrics_path"]).read_text().splitlines()]
    assert len(records) == cfg.max_steps
    assert all(math.isfinite(r["grad_norm"]) and r["tokens_per_sec"] > 0 for r in records)
    assert records[0]["train_loss"] == pytest.approx(math.log(model_cfg.vocab_size), abs=0.3)
    assert result["train_loss"] < records[0]["train_loss"]
    assert 0 < result["val_bpb"] < math.inf
    # Independent byte accounting: decode the complete validation stream, including emoji.
    tokenizer = MiniTokenizer.load(result["tokenizer_path"])
    val = ShardDataset(tmp_path / "smoke_data/manifest_val.json", cfg.seq_len)
    targets = torch.cat([y[y != -100] for _, y in val.iter_sequential_batches(cfg.micro_batch_size)])
    text = tokenizer.decode(targets.tolist(), skip_special_tokens=True)
    nll = result["val_loss"] * targets.numel()
    assert result["val_bpb"] == pytest.approx(nll / (len(text.encode("utf-8")) * math.log(2)))
    assert load_checkpoint(result["checkpoint"])["step"] == cfg.max_steps


def test_default_smoke_and_completed_resume(tmp_path):
    cfg = TrainConfig(smoke=True, out_dir=tmp_path, data_dir=tmp_path / "empty")
    model_cfg = get_model_preset("tiny")
    result = pretrain.run_pretrain(model_cfg, cfg)
    assert 0 < result["step"] < cfg.max_steps
    assert result == pretrain.run_pretrain(model_cfg, cfg)
    assert load_checkpoint(result["checkpoint"])["train_config"]["out_dir"] == str(tmp_path)

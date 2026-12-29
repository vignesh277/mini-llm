"""Single-device MiniLlama pretraining. One step is one complete optimizer update."""

from __future__ import annotations

import json
import math
import random
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ..config import ModelConfig, TrainConfig
from ..data.pretrain_datasets import split_documents
from ..data.shards import ShardDataset, write_shards
from ..inference.eval import evaluate_model
from ..model import MiniLlama, build_document_causal_mask
from ..tokenizer.bpe import MiniTokenizer
from .checkpoint import find_latest_checkpoint, load_checkpoint, restore_rng_state, save_checkpoint
from .optimizer import WSDSchedule, build_optimizers, step_lr_schedulers


def _prepare_data(model_cfg: ModelConfig, cfg: TrainConfig) -> tuple[Path, Path]:
    root = Path(cfg.data_dir)
    tokenizer_path = Path(cfg.tokenizer_path) if cfg.tokenizer_path else root / "tokenizer.json"
    if cfg.smoke and not all((root / f"manifest_{s}.json").exists() for s in ("train", "val")):
        root = Path(cfg.out_dir) / "smoke_data"
        tokenizer_path = root / "tokenizer.json"
        if cfg.resume and all((root / f"manifest_{s}.json").exists() for s in ("train", "val")):
            return root, tokenizer_path
        # Repeated language makes loss-drop tests fast. Document IDs and texts are unique.
        docs = [(str(i), f"Story {i}. " + "A small fox ran home. 🦊\n" * 4) for i in range(128)]
        train, val = split_documents(docs, val_fraction=0.2, seed=42)
        tokenizer = MiniTokenizer.train_from_iterator(
            (text for _, text in train), vocab_size=min(model_cfg.vocab_size, 512)
        )
        tokenizer.save(tokenizer_path)
        for split, rows in (("train", train), ("val", val)):
            write_shards(rows, tokenizer, root, split=split, dataset_name="synthetic",
                         revision="v1", tokens_per_shard=2048)
    return root, tokenizer_path


def _loss_sum(model, x, y, cfg: TrainConfig, device: torch.device, eos_id: int) -> torch.Tensor:
    x, y = x.to(device), y.to(device)  # (B, T)
    mask = build_document_causal_mask(x, eos_id) if cfg.use_doc_mask else None
    dtype = getattr(torch, cfg.dtype)
    with torch.autocast(device.type, dtype=dtype, enabled=dtype != torch.float32):
        _, loss = model(x, targets=y, attn_mask=mask, loss_reduction="sum")
    return loss


def run_pretrain(
    model_cfg: ModelConfig, train_cfg: TrainConfig, *, device: str | None = None,
) -> dict[str, Any]:
    """Train to max_steps, optionally resuming a matching run. Return final metrics and paths."""
    cfg = train_cfg
    if cfg.smoke:
        # Make TrainConfig(smoke=True) usable directly with the tiny preset as well as via CLI.
        if cfg.max_steps == TrainConfig.max_steps:
            cfg = replace(cfg, max_steps=12, warmup_steps=2, decay_fraction=0.2,
                          micro_batch_size=2, grad_accum_steps=2)
        if cfg.seq_len == TrainConfig.seq_len:
            cfg = replace(cfg, seq_len=min(64, model_cfg.max_seq_len))
    cfg.validate_for_model(model_cfg)
    if min(cfg.eval_batches, cfg.eval_interval, cfg.log_interval, cfg.ckpt_interval) <= 0:
        raise ValueError("Evaluation batches and reporting intervals must be positive")
    dev = torch.device(device or ("cpu" if cfg.smoke or not torch.cuda.is_available() else "cuda"))
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)

    out = Path(cfg.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    root, tokenizer_path = _prepare_data(model_cfg, cfg)
    tokenizer = MiniTokenizer.load(tokenizer_path)
    fingerprint = tokenizer.fingerprint()
    train = ShardDataset(root / "manifest_train.json", cfg.seq_len, seed=cfg.seed)
    val = ShardDataset(root / "manifest_val.json", cfg.seq_len)
    for split, data in (("train", train), ("val", val)):
        m = data.manifest
        if (m["split"] != split or m["tokenizer_sha256"] != fingerprint
                or m["vocab_size"] != tokenizer.vocab_size or tokenizer.vocab_size > model_cfg.vocab_size
                or m["bos_id"] != tokenizer.bos_id or m["eos_id"] != tokenizer.eos_id):
            raise ValueError(f"Incompatible {split} manifest, tokenizer or model vocabulary")

    model = MiniLlama(model_cfg).to(dev)
    optimizers = build_optimizers(model, cfg)
    base_lrs = [opt.param_groups[0]["lr"] for opt in optimizers]
    schedule = WSDSchedule(cfg.max_steps, cfg.warmup_steps, cfg.decay_steps, cfg.peak_lr, cfg.min_lr)
    use_scaler = dev.type == "cuda" and cfg.dtype == "float16"
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    step = tokens_seen = 0
    path = find_latest_checkpoint(out) if cfg.resume else None
    if cfg.resume and path is None and cfg.drive_dir:
        path = find_latest_checkpoint(cfg.drive_dir)
    if path is not None:
        saved = load_checkpoint(path)
        if (saved["model_config"] != model_cfg.to_dict() or saved["tokenizer_sha256"] != fingerprint
                or saved["manifest_sha256"] != train.manifest_sha256
                or (saved["train_config"] or {}).get("optimizer") != cfg.optimizer):
            raise ValueError("Checkpoint does not match model, data, tokenizer or optimizer")
        model.load_state_dict(saved["model"])
        for opt, state in zip(optimizers, saved["optimizer_states"], strict=True):
            opt.load_state_dict(state)
        # Extending the horizon explicitly selects a new cooldown for the remaining steps.
        if saved["scheduler_state"]["max_steps"] == cfg.max_steps:
            schedule.load_state_dict(saved["scheduler_state"])
        if use_scaler and saved["scaler_state"] is not None:
            scaler.load_state_dict(saved["scaler_state"])
        train.load_state_dict(saved["sampler_state"])
        step, tokens_seen = saved["step"], saved["tokens_seen"]
        restore_rng_state(saved["rng_state"])
        del saved

    if cfg.compile_model:
        model = torch.compile(model)
    metrics_path = out / "metrics.jsonl"
    metrics = {}
    if step >= cfg.max_steps and metrics_path.exists():
        # A completed run may be re-opened without taking another optimizer step.
        with metrics_path.open(encoding="utf-8") as log:
            for line in log:
                record = json.loads(line)
                if record["step"] == step:
                    metrics = record
    started, initial_tokens = time.perf_counter(), tokens_seen
    while step < cfg.max_steps:
        mult = schedule.lr_multiplier(step + 1)
        step_lr_schedulers(optimizers, base_lrs, mult)
        model.zero_grad(set_to_none=True)
        # Normalize by supervised targets across the WHOLE update. EOS counts vary by window.
        batches = [train.next_batch(cfg.micro_batch_size) for _ in range(cfg.grad_accum_steps)]
        count = sum(int((y != -100).sum()) for _, y in batches)
        if not count:
            raise ValueError("No supervised targets in training batch")
        train_loss = torch.zeros((), device=dev)
        for x, y in batches:
            loss = _loss_sum(model, x, y, cfg, dev, train.eos_id) / count
            scaler.scale(loss).backward()
            train_loss += loss.detach()
        for opt in optimizers:
            scaler.unscale_(opt)
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip or math.inf)
        if not torch.isfinite(norm):
            # Never let Muon advance while its companion AdamW skips an overflowing step.
            if use_scaler and scaler.get_scale() > 1:
                scaler.update()
                continue
            raise FloatingPointError("Non-finite gradient norm")
        for opt in optimizers:
            scaler.step(opt)
        scaler.update()
        step += 1
        tokens_seen += cfg.tokens_per_step

        final = step == cfg.max_steps
        evaluate = final or step % cfg.eval_interval == 0
        if evaluate or step == 1 or step % cfg.log_interval == 0:
            metrics = {
                "step": step, "tokens_seen": tokens_seen, "train_loss": train_loss.item(),
                "grad_norm": norm.item(), "lr": cfg.peak_lr * mult,
                "tokens_per_sec": (tokens_seen - initial_tokens) / (time.perf_counter() - started),
                "val_loss": None, "val_bpb": None,
            }
            if cfg.optimizer == "muon":
                metrics["muon_lr"] = cfg.effective_muon_lr * mult
            if evaluate:
                # Shared evaluator sums NLL and UTF-8 target bytes over the same unmasked labels.
                dtype = getattr(torch, cfg.dtype)
                with torch.autocast(dev.type, dtype=dtype, enabled=dtype != torch.float32):
                    result = evaluate_model(
                        model, val.iter_sequential_batches(cfg.micro_batch_size, cfg.eval_batches),
                        tokenizer=tokenizer, device=dev, use_doc_mask=cfg.use_doc_mask,
                    )
                if not result["target_bytes"]:
                    raise ValueError("Validation batches contain no UTF-8 target bytes")
                metrics.update(val_loss=result["loss"], val_bpb=result["bpb"])
            with metrics_path.open("a", encoding="utf-8") as log:
                log.write(json.dumps(metrics, allow_nan=False) + "\n")

        if final or step % cfg.ckpt_interval == 0:
            path = save_checkpoint(
                out, model=model, model_config=model_cfg, step=step, tokens_seen=tokens_seen,
                train_config=cfg.to_dict(), optimizer_states=[opt.state_dict() for opt in optimizers],
                scheduler_state=schedule.state_dict(), scaler_state=scaler.state_dict() if use_scaler else None,
                sampler_state=train.state_dict(), tokenizer_sha256=fingerprint,
                manifest_sha256=train.manifest_sha256, drive_dir=cfg.drive_dir,
            )

    return {**metrics, "step": step, "tokens_seen": tokens_seen, "checkpoint": str(path),
            "metrics_path": str(metrics_path), "tokenizer_path": str(tokenizer_path)}

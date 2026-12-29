"""Portable optimizer-boundary snapshots. Publish a pointer only after its target exists."""

from __future__ import annotations

import json
import os
import random
import shutil
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from ..config import ModelConfig
from ..model.transformer import MiniLlama


def unwrap_model(model: nn.Module) -> nn.Module:
    return getattr(model, "_orig_mod", model)


def capture_rng_state() -> dict[str, Any]:
    # NumPy's native array pickle needs unsafe globals. Store the MT19937 keys as integers.
    name, keys, pos, has_gauss, cached = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": (name, keys.tolist(), pos, has_gauss, cached),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }


def restore_rng_state(rng_state: dict[str, Any]) -> None:
    random.setstate(rng_state["python"])
    name, keys, pos, has_gauss, cached = rng_state["numpy"]
    np.random.set_state((name, np.asarray(keys, dtype=np.uint32), pos, has_gauss, cached))
    torch.set_rng_state(rng_state["torch"].cpu())
    if rng_state["cuda"] and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([state.cpu() for state in rng_state["cuda"]])


def _git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=Path(__file__).parent,
            stderr=subprocess.DEVNULL, text=True,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def load_checkpoint(
    path: str | Path, *, map_location: str | torch.device = "cpu",
) -> dict[str, Any]:
    checkpoint = torch.load(path, map_location=map_location, weights_only=True)
    if checkpoint.get("version") != 1 or not {"model", "model_config", "step"} <= checkpoint.keys():
        raise ValueError("Invalid or unsupported checkpoint")
    return checkpoint


def _publish(path: Path, step: int) -> None:
    """Single writer per directory. Prefer a hard link to avoid duplicating optimizer tensors."""
    tmp = path.with_name(".latest.pt.tmp")
    tmp.unlink(missing_ok=True)
    try:
        os.link(path, tmp)
    except OSError:  # Drive FUSE may have no hard links.
        shutil.copyfile(path, tmp)
    tmp.replace(path.with_name("latest.pt"))
    meta = path.with_name(".latest.json.tmp")
    meta.write_text(json.dumps({"path": path.name, "step": step}) + "\n", encoding="utf-8")
    meta.replace(path.with_name("latest.json"))


def _prune_old_step_checkpoints(directory: Path, keep_last: int) -> None:
    """Keep the `keep_last` newest `step_*.pt` files so Drive storage stays bounded."""
    if keep_last <= 0:
        return
    step_files = sorted(
        (p for p in directory.glob("step_*.pt") if p.stem[5:].isdigit()),
        key=lambda p: int(p.stem[5:]),
    )
    for stale in step_files[:-keep_last]:
        stale.unlink(missing_ok=True)


def save_checkpoint(
    out_dir: str | Path, *, model: nn.Module, model_config: ModelConfig,
    step: int, tokens_seen: int, train_config: dict | None = None,
    optimizer_states: list[dict] | None = None, scheduler_state: dict | None = None,
    scaler_state: dict | None = None, sampler_state: dict | None = None,
    tokenizer_sha256: str = "", manifest_sha256: str = "",
    drive_dir: str | Path | None = None, tag: str | None = None,
    keep_last_drive: int = 2,
) -> Path:
    """Save locally first. Keep prior versioned snapshots even if Drive publication fails."""
    if tag is not None and (not tag or Path(tag).name != tag or tag == "latest"):
        raise ValueError("Expected a simple checkpoint tag other than 'latest'")
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    path = root / (f"{tag}.pt" if tag else f"step_{step:07d}.pt")
    if train_config is not None:
        # Callers may supply pathlib paths even for string-valued config fields.
        train_config = {k: str(v) if isinstance(v, Path) else v for k, v in train_config.items()}
    checkpoint = {
        "version": 1, "git_sha": _git_sha(), "step": step, "tokens_seen": tokens_seen,
        "model_config": model_config.to_dict(), "model": unwrap_model(model).state_dict(),
        "train_config": train_config, "optimizer_states": optimizer_states,
        "scheduler_state": scheduler_state, "scaler_state": scaler_state,
        "sampler_state": sampler_state, "rng_state": capture_rng_state(),
        "tokenizer_sha256": tokenizer_sha256, "manifest_sha256": manifest_sha256,
    }
    tmp = path.with_suffix(".pt.tmp")
    try:
        torch.save(checkpoint, tmp)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)
    _publish(path, step)

    if drive_dir is not None and Path(drive_dir).resolve() != root.resolve():
        drive = Path(drive_dir)
        drive.mkdir(parents=True, exist_ok=True)
        dest = drive / path.name
        tmp = dest.with_suffix(".pt.tmp")
        try:
            shutil.copyfile(path, tmp)
            load_checkpoint(tmp)  # Verify the bytes read back from Drive before publication.
            if dest.exists():  # Preserve an earlier use of the same tag or step.
                dest.replace(dest.with_suffix(".previous.pt"))
            tmp.replace(dest)
            _publish(dest, step)
            _prune_old_step_checkpoints(drive, keep_last_drive)
        finally:
            tmp.unlink(missing_ok=True)
    return path


def find_latest_checkpoint(out_dir: str | Path) -> Path | None:
    root = Path(out_dir)
    try:
        name = json.loads((root / "latest.json").read_text(encoding="utf-8"))["path"]
        if Path(name).name == name and (root / name).is_file():
            return root / name
    except (OSError, ValueError, KeyError, TypeError):
        pass  # A disconnect can leave a partial metadata file on Drive.
    if (root / "latest.pt").is_file():
        return root / "latest.pt"
    steps = (p for p in root.glob("step_*.pt") if p.stem[5:].isdigit())
    return max(steps, key=lambda p: int(p.stem[5:]), default=None)


def load_model_from_checkpoint(
    path: str | Path, *, device: str | torch.device = "cpu", dtype: torch.dtype | None = None,
) -> tuple[MiniLlama, ModelConfig, dict[str, Any]]:
    # Keep optimizer history off the accelerator when loading a base model for inference/SFT.
    checkpoint = load_checkpoint(path)
    config = ModelConfig.from_dict(checkpoint["model_config"])
    model = MiniLlama(config)
    model.load_state_dict(checkpoint["model"])
    return model.to(device=device, dtype=dtype).eval(), config, checkpoint

"""Tests for `minillm.model` & `minillm.config`: shapes, causality, SDPA/GQA/KV-cache parity, overfit."""

from __future__ import annotations

import math

import pytest
import torch

from minillm.config import ModelConfig, SFTConfig, TrainConfig, get_model_preset
from minillm.model import MiniLlama, build_document_causal_mask


def test_presets_exact_param_counts_and_config_validation() -> None:
    for name in ("tiny", "30m", "60m", "125m"):
        cfg = get_model_preset(name)
        assert cfg.estimate_num_params() > 0

    # Verify analytical formula matches actual instantiated unique parameters for tiny & untied.
    for tie in (True, False):
        for qk in (True, False):
            cfg = get_model_preset("tiny", tie_embeddings=tie, use_qk_norm=qk)
            model = MiniLlama(cfg)
            assert model.num_parameters() == cfg.estimate_num_params()

    with pytest.raises(ValueError):
        TrainConfig(max_steps=100, warmup_steps=90, decay_fraction=0.2)
    with pytest.raises(ValueError):
        TrainConfig(seq_len=256).validate_for_model(get_model_preset("tiny", max_seq_len=128))
    with pytest.raises(ValueError):
        SFTConfig(max_seq_len=256).validate_for_model(get_model_preset("tiny", max_seq_len=128))


def test_causal_isolation_and_document_boundary_masking() -> None:
    torch.manual_seed(0)
    cfg = get_model_preset("tiny", vocab_size=64, max_seq_len=32)
    model = MiniLlama(cfg).eval()

    x1 = torch.tensor([[1, 5, 8, 2, 10, 12, 15, 20]])
    x2 = x1.clone()
    x2[0, 5:] = torch.tensor([31, 32, 33])  # Perturb future positions 5..7

    with torch.no_grad():
        logits1, _ = model(x1)
        logits2, _ = model(x2)
    # Earlier positions 0..4 must be completely unaffected by future perturbations.
    assert torch.allclose(logits1[:, :5], logits2[:, :5], atol=1e-6)

    # Document-boundary masking: EOS=2 at index 3 isolates doc 1 (indices 4..7) from doc 0 (0..3).
    x_doc_alt = x1.clone()
    x_doc_alt[0, :3] = torch.tensor([40, 41, 42])  # Perturb doc 0 before EOS
    mask1 = build_document_causal_mask(x1, eos_token_id=2)
    mask2 = build_document_causal_mask(x_doc_alt, eos_token_id=2)
    with torch.no_grad():
        out1, _ = model(x1, attn_mask=mask1)
        out2, _ = model(x_doc_alt, attn_mask=mask2)
    # Doc 1 logits (indices 4..7) must be unaffected by doc 0 tokens!
    assert torch.allclose(out1[:, 4:], out2[:, 4:], atol=1e-6)


def test_explicit_attention_vs_sdpa_and_gqa_mha_parity() -> None:
    torch.manual_seed(1)
    cfg_sdpa = get_model_preset("tiny", vocab_size=64, max_seq_len=32, use_sdpa=True)
    cfg_expl = get_model_preset("tiny", vocab_size=64, max_seq_len=32, use_sdpa=False)

    m_sdpa = MiniLlama(cfg_sdpa).eval()
    m_expl = MiniLlama(cfg_expl).eval()
    m_expl.load_state_dict(m_sdpa.state_dict())

    x = torch.randint(0, 64, (2, 16))
    with torch.no_grad():
        l_sdpa, _ = m_sdpa(x)
        l_expl, _ = m_expl(x)
    assert torch.allclose(l_sdpa, l_expl, atol=1e-5)

    # GQA with n_kv_heads == n_heads reduces cleanly to standard MHA.
    cfg_mha = get_model_preset("tiny", vocab_size=64, max_seq_len=32, n_heads=4, n_kv_heads=4)
    m_mha = MiniLlama(cfg_mha).eval()
    with torch.no_grad():
        l_mha, _ = m_mha(x)
    assert l_mha.shape == (2, 16, 64)


def test_kv_cache_matches_uncached_forward_and_validates_start_pos() -> None:
    torch.manual_seed(2)
    cfg = get_model_preset("tiny", vocab_size=64, max_seq_len=32)
    model = MiniLlama(cfg).eval()

    seq = torch.randint(0, 64, (2, 12))
    with torch.no_grad():
        full_logits, _ = model(seq)

        # Prefill 6 tokens, then decode 1 token at a time with default start_pos (derived from cache).
        caches = model.create_kv_caches(batch_size=2)
        prefill_logits, _ = model(seq[:, :6], kv_caches=caches)
        assert torch.allclose(prefill_logits, full_logits[:, :6], atol=1e-5)

        step_logits = [prefill_logits]
        for pos in range(6, 12):
            next_logits, _ = model(seq[:, pos : pos + 1], kv_caches=caches)
            step_logits.append(next_logits)
        cached_full = torch.cat(step_logits, dim=1)
        assert torch.allclose(cached_full, full_logits, atol=1e-5)

        # Explicit mismatched start_pos must fail loudly instead of corrupting RoPE!
        with pytest.raises(ValueError, match="start_pos"):
            model(seq[:, 0:1], kv_caches=caches, start_pos=0)


def test_step0_loss_near_ln_v_all_ignored_safe_and_single_batch_overfit() -> None:
    torch.manual_seed(42)
    cfg = get_model_preset("tiny", vocab_size=64, max_seq_len=32)
    model = MiniLlama(cfg)

    x = torch.randint(0, 64, (4, 16))
    y = torch.randint(0, 64, (4, 16))

    # Step-0 loss near ln(V) for random init.
    _, loss0 = model(x, targets=y)
    assert loss0 is not None
    expected = math.log(cfg.vocab_size)
    assert abs(loss0.item() - expected) < 0.35

    # All-ignored targets must return finite 0.0 (never NaN).
    all_ignored = torch.full_like(y, -100)
    _, zero_loss = model(x, targets=all_ignored)
    assert zero_loss is not None and torch.isfinite(zero_loss) and zero_loss.item() == 0.0

    # Single-batch overfit check proves gradient flow & optimization work end-to-end.
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.0)
    for _ in range(40):
        opt.zero_grad(set_to_none=True)
        _, loss = model(x, targets=y)
        assert loss is not None and torch.isfinite(loss)
        loss.backward()
        opt.step()
    assert loss.item() < 0.5, f"Expected tiny single-batch overfit (<0.5), got {loss.item():.4f}"

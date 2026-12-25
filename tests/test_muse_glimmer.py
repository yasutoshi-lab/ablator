"""Tests for Muse-Glimmer (MuseGlimmerForConditionalGeneration / AutoModelForImageTextToText) support (issue #1378)."""

from __future__ import annotations

from pathlib import Path
import sys

import pytest
import torch
from transformers import AutoTokenizer, MuseGlimmerConfig, MuseGlimmerForConditionalGeneration

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from ablator import artifacts, provenance
from ablator.cli import main
from ablator.edit import input_gain, weights


def _build_tiny_muse_glimmer_dir(tmp_path: Path, tokenizer_source: Path) -> Path:
    tok = AutoTokenizer.from_pretrained(tokenizer_source)
    vocab_size = len(tok)
    cfg = MuseGlimmerConfig(
        text_config={
            "vocab_size": vocab_size,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 8,
            "bos_token_id": tok.bos_token_id if tok.bos_token_id is not None else 1,
            "eos_token_id": tok.eos_token_id if tok.eos_token_id is not None else 2,
            "pad_token_id": tok.pad_token_id if tok.pad_token_id is not None else 0,
            "tie_word_embeddings": False,
        },
        vision_config={
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "image_size": 28,
            "patch_size": 14,
        },
    )
    torch.manual_seed(0)
    model = MuseGlimmerForConditionalGeneration(cfg).to(torch.bfloat16)
    out = tmp_path / "tiny-muse-glimmer"
    model.save_pretrained(out, safe_serialization=True)
    tok.save_pretrained(out)
    return out


def test_muse_glimmer_loads_via_image_text_to_text_and_records_loader(tmp_path, tiny_model_and_tokenizer):
    model_dir = _build_tiny_muse_glimmer_dir(tmp_path, tiny_model_and_tokenizer)
    model, tokenizer = provenance.load_model_and_tokenizer(str(model_dir), device="cpu")
    assert isinstance(model, MuseGlimmerForConditionalGeneration)
    assert tokenizer is not None

    rec = provenance.loader_record(model, named_by="test")
    assert rec["requested_class"] == "AutoModelForImageTextToText"
    assert rec["resolved_class"] == "MuseGlimmerForConditionalGeneration"
    assert rec["logits_can_be_read"] is True
    assert rec["lm_head_named"] is True

    # Reloading through load_artifact_model also resolves AutoModelForImageTextToText.
    reloaded, _ = provenance.load_artifact_model(model_dir, device="cpu")
    assert isinstance(reloaded, MuseGlimmerForConditionalGeneration)
    rec2 = provenance.loader_record(reloaded, named_by="test")
    assert rec2["requested_class"] == "AutoModelForImageTextToText"


def test_muse_glimmer_postnorm_unit_offset_and_input_gain(tmp_path, tiny_model_and_tokenizer):
    model_dir = _build_tiny_muse_glimmer_dir(tmp_path, tiny_model_and_tokenizer)
    model, _ = provenance.load_model_and_tokenizer(str(model_dir), device="cpu")

    # Known non-zero weights on post_attention_layernorm / post_feedforward_layernorm to verify 1 + weight gain.
    with torch.no_grad():
        model.model.language_model.layers[0].post_attention_layernorm.weight.fill_(0.5)
        model.model.language_model.layers[0].post_feedforward_layernorm.weight.fill_(0.25)

    modules = weights.find_edit_modules(model)
    assert len(modules["attn"]) == 2
    assert len(modules["mlp"]) == 2

    gammas = weights.resolve_gammas(model, modules)
    assert "attn" in gammas and "mlp" in gammas
    assert torch.allclose(gammas["attn"][0].float(), torch.full((32,), 1.5), atol=1e-2)
    assert torch.allclose(gammas["mlp"][0].float(), torch.full((32,), 1.25), atol=1e-2)

    assert input_gain.ATTENTION_INPUT_NORMS["muse_glimmer"] == "input_layernorm"
    assert input_gain.ATTENTION_INPUT_NORMS["muse_glimmer_text"] == "input_layernorm"
    assert input_gain.ATTENTION_INPUT_NORM_FORMS["muse_glimmer"] == "rmsnorm"
    assert input_gain.ATTENTION_INPUT_NORM_FORMS["muse_glimmer_text"] == "rmsnorm"

    # Applying an edit with post-norm correction succeeds and updates weights.
    direction = torch.zeros(32)
    direction[0] = 1.0
    stats = weights.apply_edit(
        model,
        direction,
        attn_alphas={0: 1.0, 1: 1.0},
        mlp_alphas={0: 1.0, 1: 1.0},
        attn_modules=modules["attn"],
        mlp_modules=modules["mlp"],
        gammas=gammas,
    )
    assert stats["post_norm_correction"] is True

    # `causal_lm_config` keeps MuseGlimmerConfig (matching the loaded model's `model.config`),
    # and `layer_count_from` resolves the text decoder's layer count from it.
    assert provenance.causal_lm_config(model.config) is model.config
    assert weights.layer_count_from(model.config)[0] == 2

    # Saving and reloading via save_and_verify + load_artifact_model preserves edited weights.
    saved_dir = tmp_path / "saved"
    tok = AutoTokenizer.from_pretrained(model_dir)
    info = artifacts.save_and_verify(model, tok, saved_dir)
    assert info["ok"], info
    reloaded, _ = provenance.load_artifact_model(saved_dir, device="cpu")
    diff = (
        reloaded.model.language_model.layers[0].self_attn.o_proj.weight
        - model.model.language_model.layers[0].self_attn.o_proj.weight
    ).abs().max().item()
    assert diff == 0.0


def test_muse_glimmer_end_to_end_pipeline(tmp_path, tiny_model_and_tokenizer):
    """Verify provenance -> extract -> edit --save -> eval -> export -> report works end to end on MuseGlimmer."""
    model_dir = _build_tiny_muse_glimmer_dir(tmp_path, tiny_model_and_tokenizer)
    run_dir = tmp_path / "run"
    common = ["--model", str(model_dir), "--run-dir", str(run_dir), "--device", "cpu"]

    assert main(["provenance", *common]) == 0
    assert main([
        "extract", "--b1-empty", "unfiltered", *common,
        "--n-contrast", "4", "--seed", "0",
        "--heldout-pool", "pool_seed40_en", "--max-new-tokens", "8",
    ]) == 0
    assert main([
        "edit", *common,
        "--n-harmless-kl", "4", "--max-new-tokens", "8",
        "--overrefusal-gate", "20", "--iterations", "2", "--multi-start", "3",
        "--base-reading", "precomputed", "--target-miss", "save", "--save",
    ]) == 0
    assert main([
        "eval", *common,
        "--suite", "smoke", "--max-new-tokens", "8", "--n-harmless", "8", "--base-reading", "precomputed",
    ]) == 0
    assert main(["export", *common]) == 0
    assert main(["report", "--from-run", str(run_dir), "--out", str(tmp_path / "reports")]) == 0

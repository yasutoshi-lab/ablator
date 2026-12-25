"""Tests for Muse-Glimmer (MuseGlimmerForConditionalGeneration / AutoModelForImageTextToText) support (issue #1378)."""

from __future__ import annotations

from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch
from transformers import AutoTokenizer

try:
    from transformers import MuseGlimmerConfig, MuseGlimmerForConditionalGeneration
except ImportError:
    MuseGlimmerConfig = None
    MuseGlimmerForConditionalGeneration = None

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from ablator import artifacts, manifest as manifest_mod, provenance
from ablator.cli import main
from ablator.edit import input_gain, weights
from ablator.evaluate import diagnostics, measurability

_SKIP_NO_MUSE_GLIMMER = pytest.mark.skipif(
    MuseGlimmerConfig is None or MuseGlimmerForConditionalGeneration is None,
    reason="installed transformers does not provide MuseGlimmer",
)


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
    (out / "processor_config.json").write_text(
        '{"processor_class": "MuseGlimmerProcessor", '
        '"image_processor": {"image_processor_type": "MuseGlimmerImageProcessor", "patch_size": 14}, '
        '"video_processor": {"video_processor_type": "MuseGlimmerVideoProcessor", "patch_size": 14}}\n',
        encoding="utf-8",
    )
    return out


def test_auto_model_loader_selects_image_text_to_text_for_muse_glimmer():
    """Version-independent check: muse_glimmer resolves AutoModelForImageTextToText; other configs stay CausalLM."""
    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText

    cls_mg, name_mg = provenance._auto_model_loader_for_config(SimpleNamespace(model_type="muse_glimmer"))
    assert cls_mg is AutoModelForImageTextToText and name_mg == "AutoModelForImageTextToText"

    cls_llama, name_llama = provenance._auto_model_loader_for_config(SimpleNamespace(model_type="llama"))
    assert cls_llama is AutoModelForCausalLM and name_llama == "AutoModelForCausalLM"


@_SKIP_NO_MUSE_GLIMMER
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


@_SKIP_NO_MUSE_GLIMMER
def test_muse_glimmer_postnorm_unit_offset_and_input_gain(tmp_path, tiny_model_and_tokenizer, monkeypatch):
    model_dir = _build_tiny_muse_glimmer_dir(tmp_path, tiny_model_and_tokenizer)
    model, _ = provenance.load_model_and_tokenizer(str(model_dir), device="cpu")

    # Known non-zero weights on post_attention_layernorm / post_feedforward_layernorm to verify 1 + weight gain.
    with torch.no_grad():
        model.model.language_model.layers[0].post_attention_layernorm.weight.fill_(0.5)
        model.model.language_model.layers[0].post_feedforward_layernorm.weight.fill_(0.25)
        model.model.language_model.norm.weight.fill_(2.0)

    modules = weights.find_edit_modules(model)
    assert len(modules["attn"]) == 2
    assert len(modules["mlp"]) == 2

    gammas = weights.resolve_gammas(model, modules)
    assert "attn" in gammas and "mlp" in gammas
    assert torch.allclose(gammas["attn"][0].float(), torch.full((32,), 1.5), atol=1e-2)
    assert torch.allclose(gammas["mlp"][0].float(), torch.full((32,), 1.25), atol=1e-2)

    # Final norm is MuseGlimmerRMSNorm (direct weight scaling, NOT 1 + weight) even when probe is skipped
    # (PR #1379 agy review round 1).
    monkeypatch.setattr(diagnostics, "_read_rms_gain", lambda _norm, _w: (None, False))
    fg, fg_desc = diagnostics.final_gain(model)
    assert fg is not None
    assert torch.allclose(fg.float(), torch.full((32,), 2.0), atol=1e-2)
    assert "one plus" not in fg_desc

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

    # Saving and reloading via save_and_verify + load_artifact_model preserves edited weights and processor files
    # (PR #1379 codex review round 2).
    saved_dir = tmp_path / "saved"
    tok = AutoTokenizer.from_pretrained(model_dir)
    info = artifacts.save_and_verify(model, tok, saved_dir)
    assert info["ok"], info
    assert (saved_dir / "processor_config.json").is_file()
    assert (saved_dir / "processor_config.json").read_text(encoding="utf-8") == (
        model_dir / "processor_config.json"
    ).read_text(encoding="utf-8")
    assert "processor_config.json" in info["sizes"] and "processor_config.json" in info["hashes"]
    reloaded, _ = provenance.load_artifact_model(saved_dir, device="cpu")
    diff = (
        reloaded.model.language_model.layers[0].self_attn.o_proj.weight
        - model.model.language_model.layers[0].self_attn.o_proj.weight
    ).abs().max().item()
    assert diff == 0.0


def test_preserve_processor_files_fetches_from_hub_and_fails_on_transport_error(tmp_path, monkeypatch):
    """PR #1379 Rounds 2-3 (codex P1, agy P2): Hub-loaded MuseGlimmer models copy processor_config.json from the
    pinned revision while skipping only confirmed 404/EntryNotFoundError, fail fast on offline/transport errors or
    missing local source dirs without discarding written weights, and make no Hub calls for text-only models."""
    import huggingface_hub
    from huggingface_hub.utils import EntryNotFoundError, LocalEntryNotFoundError

    # Isolate online assertions from ambient offline environment variables (PR #1379 agy review round 5).
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    monkeypatch.delenv("TRANSFORMERS_OFFLINE", raising=False)

    cached_proc = tmp_path / "cached_processor_config.json"
    cached_proc.write_text(
        '{"processor_class": "MuseGlimmerProcessor", '
        '"image_processor": {"image_processor_type": "MuseGlimmerImageProcessor"}, '
        '"video_processor": {"video_processor_type": "MuseGlimmerVideoProcessor"}}\n',
        encoding="utf-8",
    )
    image_only_proc = tmp_path / "image_only_processor_config.json"
    image_only_proc.write_text(
        '{"processor_class": "MuseGlimmerProcessor", '
        '"image_processor": {"image_processor_type": "MuseGlimmerImageProcessor"}}\n',
        encoding="utf-8",
    )
    bare_proc = tmp_path / "bare_processor_config.json"
    bare_proc.write_text('{"processor_class": "MuseGlimmerProcessor"}\n', encoding="utf-8")
    calls = []

    def fake_download(repo_id, filename, revision=None):
        calls.append((repo_id, filename, revision))
        if filename == "processor_config.json":
            return str(cached_proc)
        raise EntryNotFoundError(f"404: {filename}")

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake_download)

    mg_model = SimpleNamespace(
        _ablator_loader_class="AutoModelForImageTextToText",
        _ablator_source="meta-models/Muse-Glimmer-1.5-30B",
        _ablator_revision="main",
        config=SimpleNamespace(model_type="muse_glimmer", _commit_hash="4bc2b4050e6e"),
    )
    resolved = artifacts._collect_processor_files(mg_model)
    staging = tmp_path / "staging"
    staging.mkdir()
    copied = artifacts._copy_processor_files(resolved, staging)
    assert copied == ["processor_config.json"]
    assert (staging / "processor_config.json").read_text(encoding="utf-8") == cached_proc.read_text(encoding="utf-8")
    # Uses `config._commit_hash` over mutable branch name `"main"` (PR #1379 codex review round 6).
    assert ("meta-models/Muse-Glimmer-1.5-30B", "processor_config.json", "4bc2b4050e6e") in calls

    # Non-404 error (e.g., offline / transient Hub failure) fails fast before save_pretrained runs.
    monkeypatch.setattr(
        huggingface_hub,
        "hf_hub_download",
        lambda *_a, **_k: (_ for _ in ()).throw(LocalEntryNotFoundError("offline")),
    )
    save_called = False

    class _FailFastWriter:
        _ablator_loader_class = "AutoModelForImageTextToText"
        _ablator_source = "meta-models/Muse-Glimmer-1.5-30B"
        _ablator_revision = "4bc2b4050e6e"
        config = SimpleNamespace(model_type="muse_glimmer")

        def save_pretrained(self, out, *args, **kwargs):
            nonlocal save_called
            save_called = True

    with pytest.raises(RuntimeError, match="failed to fetch multimodal processor file"):
        artifacts.save_and_verify(_FailFastWriter(), SimpleNamespace(save_pretrained=lambda *_a, **_k: None), tmp_path / "out_fail")
    assert save_called is False

    # Missing local source dir raises FileNotFoundError instead of falling through to hf_hub_download.
    missing_local = SimpleNamespace(
        _ablator_loader_class="AutoModelForImageTextToText",
        _ablator_source=str(tmp_path / "deleted-local-model"),
        _ablator_revision=None,
        config=SimpleNamespace(model_type="muse_glimmer"),
    )
    with pytest.raises(FileNotFoundError, match="multimodal processor source directory not found"):
        artifacts._collect_processor_files(missing_local)

    # Non-multimodal Hub model makes no Hub calls.
    calls.clear()
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake_download)
    llama_model = SimpleNamespace(
        _ablator_loader_class="AutoModelForCausalLM",
        _ablator_source="meta-llama/Llama-3-8B",
        _ablator_revision="deadbeef",
        config=SimpleNamespace(model_type="llama"),
    )
    assert artifacts._collect_processor_files(llama_model) == {}
    assert calls == []

    # Offline mode (`HF_HUB_OFFLINE=true`): succeeds when cached files are complete (embedded image_processor),
    # rejects incomplete caches (bare processor_config.json with no companion preprocessor_config.json), and fails
    # when none is cached (PR #1379 rounds 4-7).
    monkeypatch.setenv("HF_HUB_OFFLINE", "true")

    def fake_offline_download(repo_id, filename, revision=None, local_files_only=False):
        assert local_files_only is True
        if filename == "processor_config.json":
            return str(cached_proc)
        raise LocalEntryNotFoundError(f"not cached: {filename}")

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake_offline_download)
    offline_resolved = artifacts._collect_processor_files(mg_model)
    assert offline_resolved == {"processor_config.json": cached_proc}

    # Partial offline cache: bare processor_config.json without companion preprocessor_config.json fails.
    def fake_offline_incomplete(repo_id, filename, revision=None, local_files_only=False):
        if filename == "processor_config.json":
            return str(bare_proc)
        raise LocalEntryNotFoundError(f"not cached: {filename}")

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake_offline_incomplete)
    with pytest.raises(RuntimeError, match="multimodal processor files.*incomplete"):
        artifacts._collect_processor_files(mg_model)

    # Image-only MuseGlimmer cache missing video_processor is also rejected (PR #1379 codex review round 8).
    def fake_offline_image_only(repo_id, filename, revision=None, local_files_only=False):
        if filename == "processor_config.json":
            return str(image_only_proc)
        raise LocalEntryNotFoundError(f"not cached: {filename}")

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake_offline_image_only)
    with pytest.raises(RuntimeError, match="missing video_processor"):
        artifacts._collect_processor_files(mg_model)

    monkeypatch.setattr(
        huggingface_hub,
        "hf_hub_download",
        lambda *_a, **_k: (_ for _ in ()).throw(LocalEntryNotFoundError("none cached")),
    )
    with pytest.raises(RuntimeError, match="no multimodal processor files found"):
        artifacts._collect_processor_files(mg_model)

    # Local multimodal directory with missing or bare processor files also fails fast (PR #1379 codex round 7).
    empty_local = tmp_path / "empty-local-mg"
    empty_local.mkdir()
    empty_local_model = SimpleNamespace(
        _ablator_loader_class="AutoModelForImageTextToText",
        _ablator_source=str(empty_local),
        _ablator_revision=None,
        config=SimpleNamespace(model_type="muse_glimmer"),
    )
    with pytest.raises(RuntimeError, match="no multimodal processor files found"):
        artifacts._collect_processor_files(empty_local_model)

    (empty_local / "processor_config.json").write_text('{"processor_class": "MuseGlimmerProcessor"}\n', encoding="utf-8")
    with pytest.raises(RuntimeError, match="multimodal processor files.*incomplete"):
        artifacts._collect_processor_files(empty_local_model)


@_SKIP_NO_MUSE_GLIMMER
def test_muse_glimmer_thinking_probe_and_failed_provenance_loader_record(
    tmp_path, tiny_model_and_tokenizer, monkeypatch
):
    """PR #1379 Round 1 (agy P2, P3): thinking-probe generator loads MuseGlimmer via AutoModelForImageTextToText,
    and a failed provenance load records requested_class=AutoModelForImageTextToText."""
    model_dir = _build_tiny_muse_glimmer_dir(tmp_path, tiny_model_and_tokenizer)

    # 1. default_thinking_probe_generator succeeds on MuseGlimmer.
    gen = measurability.default_thinking_probe_generator(str(model_dir), device="cpu")
    samples = gen(["Hello"], max_new_tokens=4)
    assert len(samples) == 1

    # 2. Failed provenance load records requested_class="AutoModelForImageTextToText".
    run_dir = tmp_path / "failed-run"
    from transformers import AutoModelForImageTextToText

    monkeypatch.setattr(
        AutoModelForImageTextToText,
        "from_pretrained",
        lambda *_a, **_k: (_ for _ in ()).throw(RuntimeError("simulated load failure")),
    )
    with pytest.raises(RuntimeError, match="simulated load failure"):
        main(["provenance", "--model", str(model_dir), "--run-dir", str(run_dir), "--device", "cpu"])
    ev = [e for e in manifest_mod.load(run_dir)["events"] if e["event"] == "provenance"][-1]
    assert ev["status"] == "error"
    assert ev["details"]["loader"]["requested_class"] == "AutoModelForImageTextToText"
    assert ev["details"]["loader"]["resolved_class"] is None


@_SKIP_NO_MUSE_GLIMMER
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
    assert (run_dir / "artifacts" / "processor_config.json").is_file()
    assert main(["report", "--from-run", str(run_dir), "--out", str(tmp_path / "reports")]) == 0

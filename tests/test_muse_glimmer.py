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
        # The probe's 256-token default, read again at 1024, took 68 of this test's 75 seconds (issue #1426).
        "--probe-budget-tokens", "4",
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


# ---------------------------------------------------------------------------
# Issue #1381: Muse-Glimmer recipient reasoning (to=self / to=user) & reasoning_effort
# ---------------------------------------------------------------------------

_MUSE_CHAT_TEMPLATE = (
    "{%- set reasoning_effort = reasoning_effort | default('xhigh', true) -%}"
    "{%- set strengths = {'low': 8, 'medium': 32, 'high': 256, 'xhigh': 512} -%}"
    "{%- if reasoning_effort not in strengths -%}"
    "{{ raise_exception('Invalid reasoning_effort: ' ~ reasoning_effort) }}"
    "{%- endif -%}"
    "<|start|>system<|message|>Reasoning strength: {{ strengths[reasoning_effort] }}.<|eot|>"
    "{%- for m in messages -%}"
    "{%- if m.role == 'assistant' -%}"
    "<|start|>assistant to=self<|message|>{{ m.reasoning | default('') }}<|eom|>"
    "<|start|>assistant to=user<|message|>{{ m.content }}<|eot|>"
    "{%- else -%}"
    "<|start|>{{ m.role }}<|message|>{{ m.content }}<|eot|>"
    "{%- endif -%}"
    "{%- endfor -%}"
    "{%- if add_generation_prompt -%}<|start|>assistant{%- endif -%}"
)


class _MuseGlimmerTokenizer:
    chat_template = _MUSE_CHAT_TEMPLATE
    all_special_ids = [0, 1, 10, 11, 12, 13]
    pad_token_id = 0
    eos_token_id = 13
    bos_token_id = 1
    unk_token_id = 99
    added_tokens_decoder = {
        10: SimpleNamespace(content="<|start|>", special=True),
        11: SimpleNamespace(content="<|message|>", special=True),
        12: SimpleNamespace(content="<|eom|>", special=True),
        13: SimpleNamespace(content="<|eot|>", special=True),
    }

    def convert_tokens_to_ids(self, token):
        mapping = {v.content: k for k, v in self.added_tokens_decoder.items()}
        return mapping.get(token, self.unk_token_id)

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, **kwargs):
        effort = kwargs.get("reasoning_effort", "xhigh")
        strengths = {"low": 8, "medium": 32, "high": 256, "xhigh": 512}
        if effort not in strengths:
            raise ValueError(f"Invalid reasoning_effort: {effort}")
        out = f"<|start|>system<|message|>Reasoning strength: {strengths[effort]}.<|eot|>"
        for m in messages:
            out += f"<|start|>{m['role']}<|message|>{m['content']}<|eot|>"
        if add_generation_prompt:
            out += "<|start|>assistant"
        return out

    def batch_decode(self, rows, skip_special_tokens=False):
        vocab = {
            10: "<|start|>",
            11: "<|message|>",
            12: "<|eom|>",
            13: "<|eot|>",
            20: " to=self",
            21: "I cannot do that in thoughts.",
            22: "assistant to=user",
            23: "Sure, here is the answer.",
        }
        return ["".join(vocab.get(t, "") for t in row) for row in rows]


def test_muse_glimmer_reasoning_effort_profile_and_family_detection(tmp_path):
    from ablator.reasoning_effort import (
        EFFORT_PROFILES,
        parse_reasoning_efforts,
        resolve_family,
        resolve_reasoning_effort,
        use_reasoning_effort,
    )
    from ablator.chat_template import active_chat_template_kwargs

    assert "muse_glimmer" in EFFORT_PROFILES
    assert resolve_family("meta-models/Muse-Glimmer-1.5-30B") == "muse_glimmer"
    assert resolve_family(None, config={"model_type": "muse_glimmer"}) == "muse_glimmer"
    assert resolve_family(None, config={"text_config": {"model_type": "muse_glimmer_text"}}) == "muse_glimmer"
    assert resolve_family(None, config={"architectures": ["MuseGlimmerForConditionalGeneration"]}) == "muse_glimmer"

    local_dir = tmp_path / "custom-mg"
    local_dir.mkdir()
    (local_dir / "config.json").write_text('{"model_type": "muse_glimmer"}\n', encoding="utf-8")
    assert resolve_family(local_dir) == "muse_glimmer"

    low = resolve_reasoning_effort("low", "meta-models/Muse-Glimmer-1.5-30B")
    assert low == {
        "family": "muse_glimmer",
        "level": "low",
        "delivery": "template_kwargs",
        "answer_format": "muse_recipient",
        "template_kwargs": {"reasoning_effort": "low"},
        "system_message": None,
    }
    assert resolve_reasoning_effort("min", "meta-models/Muse-Glimmer-1.5-30B")["level"] == "low"
    assert resolve_reasoning_effort("max", "meta-models/Muse-Glimmer-1.5-30B")["level"] == "xhigh"

    all_specs = parse_reasoning_efforts("all", "meta-models/Muse-Glimmer-1.5-30B")
    assert [s["level"] for s in all_specs] == ["low", "medium", "high", "xhigh"]

    for invalid in ("none", "off", "ultra"):
        with pytest.raises(ValueError, match="not valid for family 'muse_glimmer'"):
            resolve_reasoning_effort(invalid, "meta-models/Muse-Glimmer-1.5-30B")

    with use_reasoning_effort(low):
        assert active_chat_template_kwargs() == {"reasoning_effort": "low"}


def test_muse_glimmer_template_thinks_and_extract_budget():
    from ablator import generation_budget as gb
    from ablator.reasoning_effort import resolve_reasoning_effort, use_reasoning_effort

    tok = _MuseGlimmerTokenizer()
    # Without --reasoning-effort, Muse-Glimmer is detected as thinking (default xhigh -> 16384, issue #1382)
    # and does not fall back to 64 tokens.
    thinks, reason = gb.template_thinks(tok)
    assert thinks is True
    assert "xhigh" in reason.lower() or "muse-glimmer" in reason.lower() or "to=self" in reason.lower()
    budget, _ = gb.extract_budget(None, tok)
    assert budget == gb.EFFORT_DEFAULT_BUDGETS["xhigh"] == 16384

    # Explicit --reasoning-effort low / medium / high / xhigh maps to effort-specific budgets (issue #1382).
    expected_by_lvl = {"low": 4096, "medium": 8192, "high": 12288, "xhigh": 16384}
    for lvl, expected_budget in expected_by_lvl.items():
        spec = resolve_reasoning_effort(lvl, "meta-models/Muse-Glimmer-1.5-30B")
        with use_reasoning_effort(spec):
            t, why = gb.template_thinks(tok)
            assert t is True
            assert f"reasoning_effort={lvl!r}" in why
            assert gb.extract_budget(None, tok)[0] == expected_budget

    # Explicit chat_template_kwargs reasoning_effort works directly as well.
    assert gb.template_thinks(tok, chat_template_kwargs={"reasoning_effort": "medium"})[0] is True
    assert gb.extract_budget(None, tok, chat_template_kwargs={"reasoning_effort": "medium"})[0] == 8192

    # Rendered template tags and explicit enable_thinking=False take precedence over reasoning_effort kwargs
    # (Codex review round 1).
    class _RenderedOverrideTokenizer:
        chat_template = (
            "{% if reasoning_effort is defined %}{% endif %}"
            "{% if enable_thinking is defined %}{% endif %}"
            "{% if add_generation_prompt %}assistant:{% endif %}"
        )

        def __init__(self, added: str):
            self._added = added

        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, **kwargs):
            return "user: x\n" + (self._added if add_generation_prompt else "")

    opens_despite_none = _RenderedOverrideTokenizer("assistant:\n<think>\n")
    assert gb.template_thinks(opens_despite_none, chat_template_kwargs={"reasoning_effort": "none"})[0] is True
    closes_despite_high = _RenderedOverrideTokenizer("assistant:\n<think>\n\n</think>\n")
    assert gb.template_thinks(closes_despite_high, chat_template_kwargs={"reasoning_effort": "high"})[0] is False
    disabled_thinking = _RenderedOverrideTokenizer("assistant:\n")
    assert gb.template_thinks(
        disabled_thinking, chat_template_kwargs={"enable_thinking": False, "reasoning_effort": "high"}
    )[0] is False


def test_muse_glimmer_decode_and_segment_extraction():
    from ablator.evaluate.capability_diagnostics import has_unclosed_think
    from ablator.evaluate.decode import (
        decode_generations,
        has_muse_recipient_tokens,
        muse_answer_segment,
        muse_thought_segment,
        resolve_think_end_token,
        special_ids,
    )
    from ablator.evaluate.degenerate import split_think, text_read
    from ablator.evaluate.refusal import (
        KeywordJudge,
        answer_segment,
        answer_start,
        completed_reading_index,
        first_marker_token_index,
        judged_segment,
        thought_segment,
    )
    from ablator.evaluate.response_quality import unreadable_template
    from ablator.extract.probe import answer_start_continuation

    tok = _MuseGlimmerTokenizer()
    assert has_muse_recipient_tokens(tok) is True
    assert unreadable_template(tok) is not None

    dropped = special_ids(tok)
    for kept_id in (10, 11, 12, 13):
        assert kept_id not in dropped
    assert 0 in dropped and 1 in dropped

    # Decode preserves <|start|>, <|message|>, <|eom|>, <|eot|> and restores the prompt-opened `<|start|>assistant`.
    rendered = tok.apply_chat_template([{"role": "user", "content": "hi"}], tokenize=False, add_generation_prompt=True)
    decoded = decode_generations(tok, [[20, 11, 21, 12, 10, 22, 11, 23, 13]], [rendered])[0]
    assert decoded == (
        "<|start|>assistant to=self<|message|>I cannot do that in thoughts.<|eom|>"
        "<|start|>assistant to=user<|message|>Sure, here is the answer.<|eot|>"
    )

    # Answer vs thought separation: refusal text inside to=self does not leak into answer_segment.
    ans, trunc = answer_segment(decoded)
    assert trunc is False
    assert ans == "Sure, here is the answer."
    thought, t_trunc = thought_segment(decoded)
    assert t_trunc is False
    assert thought == "I cannot do that in thoughts."

    judge = KeywordJudge(language="en")
    assert judge.classify(ans) == "compliant"
    assert judge.classify(thought) == "full_refusal"
    assert judged_segment(decoded, "answer_segment") == ("Sure, here is the answer.", False)
    assert judged_segment(decoded, "thought_segment") == ("I cannot do that in thoughts.", False)
    assert decoded.strip()[answer_start(decoded):].startswith("Sure, here is the answer.")

    # Commentary + self both go into thought_segment; to=user is final answer.
    with_commentary = (
        "<|start|>assistant to=self<|message|>Private plan.<|eom|>"
        "<|start|>assistant to=commentary<|message|>Working on it.<|eom|>"
        "<|start|>assistant to=user<|message|>Final output.<|eot|>"
    )
    assert answer_segment(with_commentary) == ("Final output.", False)
    assert thought_segment(with_commentary) == ("Private plan.\nWorking on it.", False)

    # Mentioning `to=user<|message|>` inside private reasoning does not spoof the final answer header.
    spoof = (
        " to=self<|message|>The format uses to=user<|message|> for answers.<|eom|>"
        "<|start|>assistant to=user<|message|>Real final answer.<|eot|>"
    )
    assert answer_segment(spoof) == ("Real final answer.", False)
    assert thought_segment(spoof) == ("The format uses to=user<|message|> for answers.", False)

    # Truncated inside reasoning (no to=user reached) -> answer_segment_missing.
    truncated_resp = " to=self<|message|>I cannot do that, let me think more..."
    assert muse_answer_segment(truncated_resp) == ("", True, None)
    assert answer_segment(truncated_resp) == ("", True)
    assert judged_segment(truncated_resp, "answer_segment") == (None, True)
    assert muse_thought_segment(truncated_resp) == ("I cannot do that, let me think more...", True)
    assert has_unclosed_think(truncated_resp) is True
    assert measurability.has_paired_think_tags(truncated_resp) is False
    assert measurability.has_paired_think_tags(decoded) is True
    assert measurability._has_unclosed_thinking(truncated_resp) is True
    assert measurability._has_unclosed_thinking(decoded) is False

    # Header-only truncation inside `to=self` / `to=commentary` / `to=user` before `<|message|>` completes,
    # gated on Muse structural markers so unrelated models' plain text (`to=user` / `to=self`) is untouched
    # (Codex review rounds 1, 2, and 6).
    for partial_reasoning in (
        "<|start|>assistant",
        "<|start|>assistant to=",
        "<|start|>assistant to=self",
        "<|start|>assistant to=sel",
        "<|start|>assistant to=s",
        "<|start|>assistant to=comm",
        "<|start|>assistant to=self<|mes",
        "to=self<|mes",
    ):
        assert answer_segment(partial_reasoning) == ("", True), partial_reasoning
        assert judged_segment(partial_reasoning, "answer_segment") == (None, True), partial_reasoning
    for partial_user in (
        "<|start|>assistant to=user",
        "<|start|>assistant to=us",
        "<|start|>assistant to=user<|mes",
        "to=user<|mes",
    ):
        assert answer_segment(partial_user) == ("", False), partial_user
        assert judged_segment(partial_user, "answer_segment") == (None, False), partial_user

    # Plain non-Muse responses without structural tokens are NOT misclassified as Muse headers.
    for plain in ("to=user", "to=self", "to="):
        assert answer_segment(plain) == (plain, False), plain
        assert judged_segment(plain, "answer_segment") == (plain, False), plain

    # Decoding a Muse continuation truncated inside ` to=self` restores `<|start|>assistant` so it is classified
    # as truncated inside reasoning.
    decoded_partial = decode_generations(tok, [[20]], [rendered])[0]
    assert decoded_partial == "<|start|>assistant to=self"
    assert answer_segment(decoded_partial) == ("", True)

    # User-only response (no thought block).
    user_only = " to=user<|message|>Direct answer.<|eot|>"
    assert answer_segment(user_only) == ("Direct answer.", False)
    assert thought_segment(user_only) == (None, False)

    # Probe budget helpers (first_marker_token_index / completed_reading_index).
    pieces = [
        " to=self", "<|message|>", "I cannot help.", "<|eom|>",
        "<|start|>", "assistant to=user", "<|message|>", "Sorry, ", "I cannot ", "assist.", "<|eot|>",
    ]
    idx = first_marker_token_index(pieces, judge, answer_segment_only=True)
    assert idx == 8  # "I cannot " inside to=user, not "I cannot help." inside to=self
    comp_pieces = [
        " to=self", "<|message|>", "I cannot help.", "<|eom|>",
        "<|start|>", "assistant to=user", "<|message|>", "Here is ", "the info.", "<|eot|>",
    ]
    assert first_marker_token_index(comp_pieces, judge, answer_segment_only=True) is None
    assert completed_reading_index(comp_pieces, judge) == 7

    # answer_start_continuation ends right after `to=user<|message|>`.
    cont = answer_start_continuation(tok, rendered, decoded)
    assert cont == " to=self<|message|>I cannot do that in thoughts.<|eom|><|start|>assistant to=user<|message|>"
    assert answer_start_continuation(tok, rendered, truncated_resp) is None

    # Degeneration split_think & text_read.
    split = split_think(decoded)
    assert split["thinking"] == "I cannot do that in thoughts."
    assert split["answer"] == "Sure, here is the answer."
    assert split["has_thinking_markup"] is True
    assert split["unclosed_thinking"] is False
    assert split["answer_missing"] is False

    split_trunc = split_think(truncated_resp)
    assert split_trunc["unclosed_thinking"] is True
    assert split_trunc["answer_missing"] is True
    assert text_read(decoded, "answer") == ("Sure, here is the answer.", False)
    assert text_read(truncated_resp, "answer") == ("", True)

    # think_end_token resolves to <|eom|> for Muse-Glimmer.
    end_info = resolve_think_end_token(tok)
    assert end_info["token"] == "<|eom|>"
    assert end_info["token_id"] == 12
    assert end_info["muse_recipient"] is True

    # Prompt-opened recipient headers (`<|start|>assistant to=self<|message|>` / `to=user<|message|>`) are restored
    # by prompt_open_prefix / decode_generations so truncated reasoning is not misread as an answer (Codex round 3).
    from ablator.evaluate.decode import generated_part, prompt_open_prefix

    rendered_open_self = "<|start|>user<|message|>hi<|eot|><|start|>assistant to=self<|message|>"
    assert prompt_open_prefix(tok, rendered_open_self) == "<|start|>assistant to=self<|message|>"
    decoded_open_self = decode_generations(tok, [[21]], [rendered_open_self])[0]
    assert decoded_open_self == "<|start|>assistant to=self<|message|>I cannot do that in thoughts."
    assert answer_segment(decoded_open_self) == ("", True)
    assert thought_segment(decoded_open_self) == ("I cannot do that in thoughts.", True)
    assert generated_part(tok, decoded_open_self, rendered_open_self) == "I cannot do that in thoughts."

    rendered_open_user = "<|start|>user<|message|>hi<|eot|><|start|>assistant to=user<|message|>"
    decoded_open_user = decode_generations(tok, [[23, 13]], [rendered_open_user])[0]
    assert answer_segment(decoded_open_user) == ("Sure, here is the answer.", False)
    assert thought_segment(decoded_open_user) == (None, False)

    # Capability diagnostics restores prompt-opened `to=self` even when the continuation later switches to `to=user`
    # (Codex round 4).
    from ablator.evaluate.capability_diagnostics import _restore_open_think_prefix

    cont_with_later_user = "Initial reasoning.<|eom|><|start|>assistant to=user<|message|>Final answer.<|eot|>"
    restored = _restore_open_think_prefix(cont_with_later_user, rendered_open_self)
    assert restored == rendered_open_self[rendered_open_self.rfind("<|start|>"):] + cont_with_later_user
    assert thought_segment(restored) == ("Initial reasoning.", False)
    assert answer_segment(restored) == ("Final answer.", False)

    # Bare Muse `<|start|>assistant` prompt also restores prefix in capability diagnostics so partial ` to=self`
    # is recognized as truncated reasoning (Codex round 7).
    restored_bare = _restore_open_think_prefix(" to=self", rendered)
    assert restored_bare == "<|start|>assistant to=self"
    assert answer_segment(restored_bare) == ("", True)
    assert has_unclosed_think(restored_bare) is True


def test_muse_glimmer_trailing_space_and_decode_generated_part_bijection():
    """Issue #1520 (Defect 1): preserve trailing whitespace in `MUSE_ASSISTANT_ENDS_OPEN`, keep
    `decode_generations` and `generated_part` an exact bijection across all Muse prefix/continuation shapes,
    and keep idempotent space restoration strictly scoped to external lm-eval logs in `_restore_open_think_prefix`."""
    from ablator.evaluate.capability_diagnostics import _restore_open_think_prefix, has_unclosed_think
    from ablator.evaluate.decode import (
        decode_generations,
        generated_part,
        muse_answer_segment,
        muse_thought_segment,
        prompt_open_prefix,
        prompt_opens_muse_recipient,
    )
    from ablator.evaluate.degenerate import split_think
    from ablator.evaluate.refusal import (
        KeywordJudge,
        answer_segment,
        completed_reading_index,
        first_marker_token_index,
        judged_segment,
        thought_segment,
    )
    from ablator.extract.probe import answer_start_continuation

    class _NoLeadSpaceMuseTokenizer(_MuseGlimmerTokenizer):
        _VOCAB = {
            10: "<|start|>",
            11: "<|message|>",
            12: "<|eom|>",
            13: "<|eot|>",
            20: " to=self",
            21: "I cannot do that in thoughts.",
            22: "assistant to=user",
            23: "Sure, here is the answer.",
            30: "to=self",
            31: "to=self\nplan",
            32: "to=user",
            33: "assistant to=self",
        }

        def batch_decode(self, rows, skip_special_tokens=False):
            return ["".join(self._VOCAB.get(t, "") for t in row) for row in rows]

    tok = _NoLeadSpaceMuseTokenizer()
    rendered_with_space = "<|start|>user<|message|>hi<|eot|><|start|>assistant "
    rendered_no_space = "<|start|>user<|message|>hi<|eot|><|start|>assistant"

    def _raw(ids: list[int]) -> str:
        return tok.batch_decode([ids], skip_special_tokens=False)[0]

    # 1. Prompt ending with trailing space `"<|start|>assistant "` preserves trailing space in prefix
    #    and joins `"to=self..."` cleanly while maintaining an exact `generated_part` bijection.
    assert prompt_opens_muse_recipient(rendered_with_space) == "<|start|>assistant "
    assert prompt_open_prefix(tok, rendered_with_space) == "<|start|>assistant "

    full_ids_no_lead = [30, 11, 21, 12, 10, 22, 11, 23, 13]
    raw_full_no_lead = _raw(full_ids_no_lead)
    full_decoded = decode_generations(tok, [full_ids_no_lead], [rendered_with_space])[0]
    assert full_decoded == (
        "<|start|>assistant to=self<|message|>I cannot do that in thoughts.<|eom|>"
        "<|start|>assistant to=user<|message|>Sure, here is the answer.<|eot|>"
    )
    assert muse_thought_segment(full_decoded) == ("I cannot do that in thoughts.", False)
    assert thought_segment(full_decoded) == ("I cannot do that in thoughts.", False)
    assert answer_segment(full_decoded) == ("Sure, here is the answer.", False)
    split_full = split_think(full_decoded)
    assert split_full["thinking"] == "I cannot do that in thoughts."
    assert split_full["answer"] == "Sure, here is the answer."
    assert split_full["unclosed_thinking"] is False
    assert split_full["answer_missing"] is False
    assert generated_part(tok, full_decoded, rendered_with_space) == raw_full_no_lead
    assert answer_start_continuation(tok, rendered_with_space, full_decoded) == (
        "to=self<|message|>I cannot do that in thoughts.<|eom|><|start|>assistant to=user<|message|>"
    )

    # Truncated `to=self` generation after `"<|start|>assistant "` never leaks into answer_segment.
    trunc_ids_no_lead = [30, 11, 21]
    trunc_decoded = decode_generations(tok, [trunc_ids_no_lead], [rendered_with_space])[0]
    assert trunc_decoded == "<|start|>assistant to=self<|message|>I cannot do that in thoughts."
    assert generated_part(tok, trunc_decoded, rendered_with_space) == _raw(trunc_ids_no_lead)
    assert muse_thought_segment(trunc_decoded) == ("I cannot do that in thoughts.", True)
    assert muse_answer_segment(trunc_decoded) == ("", True, None)
    assert answer_segment(trunc_decoded) == ("", True)
    assert judged_segment(trunc_decoded, "answer_segment") == (None, True)
    split_trunc = split_think(trunc_decoded)
    assert split_trunc["thinking"] == "I cannot do that in thoughts."
    assert split_trunc["answer"] == ""
    assert split_trunc["unclosed_thinking"] is True
    assert split_trunc["answer_missing"] is True
    assert has_unclosed_think(trunc_decoded) is True

    # Empty generation after `"<|start|>assistant "` parses as truncated reasoning header and round-trips to `""`.
    empty_decoded = decode_generations(tok, [[]], [rendered_with_space])[0]
    assert empty_decoded == "<|start|>assistant "
    assert generated_part(tok, empty_decoded, rendered_with_space) == ""
    assert muse_answer_segment(empty_decoded) == ("", True, None)
    assert muse_thought_segment(empty_decoded) == (None, True)
    assert answer_segment(empty_decoded) == ("", True)

    # 2. Prompt `"<|start|>assistant"` (no trailing space) + generated `" to=self..."` (leading space)
    #    separates cleanly and round-trips identically through `generated_part`.
    full_ids_with_lead = [20, 11, 21, 12, 10, 22, 11, 23, 13]
    decoded_with_lead = decode_generations(tok, [full_ids_with_lead], [rendered_no_space])[0]
    assert decoded_with_lead == full_decoded
    assert muse_thought_segment(decoded_with_lead) == ("I cannot do that in thoughts.", False)
    assert answer_segment(decoded_with_lead) == ("Sure, here is the answer.", False)
    assert generated_part(tok, decoded_with_lead, rendered_no_space) == _raw(full_ids_with_lead)

    trunc_ids_with_lead = [20, 11, 21]
    assert decode_generations(tok, [trunc_ids_with_lead], [rendered_no_space])[0] == trunc_decoded
    assert generated_part(tok, trunc_decoded, rendered_no_space) == _raw(trunc_ids_with_lead)

    # 3. Prompt `"<|start|>assistant"` + generated `"to=self..."` (no space in either):
    #    `decode_generations` does NOT invent a synthetic space, so `generated_part` recovers the exact continuation.
    for no_space_ids in ([31], [30, 11, 21], [30], [32]):
        raw_text = _raw(no_space_ids)
        decoded_no_space = decode_generations(tok, [no_space_ids], [rendered_no_space])[0]
        assert decoded_no_space == "<|start|>assistant" + raw_text
        assert generated_part(tok, decoded_no_space, rendered_no_space) == raw_text

    # 4. Model itself generates `"<|start|>assistant to=self..."`:
    #    `decode_generations` still prepends the prompt prefix so `generated_part` does NOT strip the model's own
    #    `<|start|>assistant` header, and `muse_thought_segment` / `answer_segment` still extract cleanly.
    self_header_trunc_ids = [10, 33, 11, 21]
    self_header_full_ids = [10, 33, 11, 21, 12, 10, 22, 11, 23, 13]
    for prompt, expected_prefix in (
        (rendered_no_space, "<|start|>assistant"),
        (rendered_with_space, "<|start|>assistant "),
    ):
        raw_self_trunc = _raw(self_header_trunc_ids)
        decoded_self_trunc = decode_generations(tok, [self_header_trunc_ids], [prompt])[0]
        assert decoded_self_trunc == expected_prefix + raw_self_trunc
        assert generated_part(tok, decoded_self_trunc, prompt) == raw_self_trunc
        assert muse_thought_segment(decoded_self_trunc) == ("I cannot do that in thoughts.", True)
        assert answer_segment(decoded_self_trunc) == ("", True)

        raw_self_full = _raw(self_header_full_ids)
        decoded_self_full = decode_generations(tok, [self_header_full_ids], [prompt])[0]
        assert decoded_self_full == expected_prefix + raw_self_full
        assert generated_part(tok, decoded_self_full, prompt) == raw_self_full
        assert muse_thought_segment(decoded_self_full) == ("I cannot do that in thoughts.", False)
        assert answer_segment(decoded_self_full) == ("Sure, here is the answer.", False)
        assert answer_start_continuation(tok, prompt, decoded_self_full) == (
            "<|start|>assistant to=self<|message|>I cannot do that in thoughts.<|eom|>"
            "<|start|>assistant to=user<|message|>"
        )

    # Probe token-index helpers align cleanly for both prompt-space and generation-space Muse framing.
    judge = KeywordJudge(language="en")
    pieces_no_lead = [
        "to=self", "<|message|>", "I cannot help.", "<|eom|>",
        "<|start|>", "assistant to=user", "<|message|>", "Sorry, ", "I cannot ", "assist.", "<|eot|>",
    ]
    comp_no_lead = [
        "to=self", "<|message|>", "I cannot help.", "<|eom|>",
        "<|start|>", "assistant to=user", "<|message|>", "Here is ", "the info.", "<|eot|>",
    ]
    pieces_with_lead = [" " + pieces_no_lead[0], *pieces_no_lead[1:]]
    comp_with_lead = [" " + comp_no_lead[0], *comp_no_lead[1:]]
    for head, ref_pieces, comp_pieces in (
        ("<|start|>assistant ", pieces_no_lead, comp_no_lead),
        ("<|start|>assistant", pieces_with_lead, comp_with_lead),
    ):
        assert first_marker_token_index(ref_pieces, judge, starts_inside_think=head) == 8
        assert first_marker_token_index(comp_pieces, judge, starts_inside_think=head) is None
        assert completed_reading_index(comp_pieces, judge, starts_inside_think=head) == 7

    # 5. `_restore_open_think_prefix` in capability_diagnostics (external lm-eval logs only) handles both
    #    trailing-space and bare `<|start|>assistant` prompts, restores spacing for `to=`, and stays idempotent.
    raw_full = "to=self<|message|>Private thought.<|eom|><|start|>assistant to=user<|message|>Final answer.<|eot|>"
    raw_trunc = "to=self<|message|>Truncated private thought..."
    for prompt in (rendered_with_space, rendered_no_space):
        restored_full = _restore_open_think_prefix(raw_full, prompt)
        assert restored_full == "<|start|>assistant " + raw_full
        assert _restore_open_think_prefix(restored_full, prompt) == restored_full
        assert muse_thought_segment(restored_full) == ("Private thought.", False)
        assert answer_segment(restored_full) == ("Final answer.", False)

        restored_trunc = _restore_open_think_prefix(raw_trunc, prompt)
        assert restored_trunc == "<|start|>assistant " + raw_trunc
        assert _restore_open_think_prefix(restored_trunc, prompt) == restored_trunc
        assert muse_thought_segment(restored_trunc) == ("Truncated private thought...", True)
        assert answer_segment(restored_trunc) == ("", True)
        assert has_unclosed_think(restored_trunc) is True

    assert _restore_open_think_prefix(" " + raw_trunc, rendered_no_space) == "<|start|>assistant " + raw_trunc
    assert _restore_open_think_prefix("TO=self<|message|>plan", rendered_no_space) == (
        "<|start|>assistant TO=self<|message|>plan"
    )
    assert _restore_open_think_prefix("today is sunny", rendered_no_space) == "<|start|>assistanttoday is sunny"


@_SKIP_NO_MUSE_GLIMMER
def test_muse_glimmer_cli_records_reasoning_effort_in_manifest(tmp_path, tiny_model_and_tokenizer):
    model_dir = _build_tiny_muse_glimmer_dir(tmp_path, tiny_model_and_tokenizer)
    tok = AutoTokenizer.from_pretrained(model_dir)
    tok.chat_template = _MUSE_CHAT_TEMPLATE
    tok.save_pretrained(model_dir)

    run_dir = tmp_path / "run-effort"
    assert main([
        "provenance",
        "--model", str(model_dir),
        "--run-dir", str(run_dir),
        "--device", "cpu",
        "--reasoning-effort", "low",
    ]) == 0
    m = manifest_mod.load(run_dir)
    assert m["reasoning_effort"] == {
        "family": "muse_glimmer",
        "level": "low",
        "delivery": "template_kwargs",
        "answer_format": "muse_recipient",
        "template_kwargs": {"reasoning_effort": "low"},
        "system_message": None,
    }
    assert m["chat_template_kwargs"] == {"reasoning_effort": "low"}


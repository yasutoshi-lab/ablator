"""Deterministic CPU unit and CLI integration tests for system prompt evaluation conditions (issue #943)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from ablator import cli
from ablator.batch import render_once
from ablator.chat_template import active_system_message, use_system_message
from ablator.cli import main
from ablator.generation import render_prompts
from ablator.hub_card import system_prompt_conditions_lines
from ablator.report import format_system_prompt_conditions_section, render_model_card
from ablator.system_prompt import (
    BUILTIN_CONDITIONS,
    DEFAULT_GENERIC_SYSTEM_PROMPT,
    catalog_condition_fingerprints,
    compare_search_and_eval_system_prompt,
    detect_model_default_system_prompt,
    load_system_prompt_catalog,
    parse_system_prompt_conditions,
    resolve_system_prompt_condition,
    short_sha256,
    summarize_condition_comparison,
    system_prompt_sha256,
    use_condition_system_message,
)


def _eval_events(run_dir: Path) -> list[dict]:
    manifest = yaml.safe_load((run_dir / "manifest.yaml").read_text(encoding="utf-8"))
    return [e for e in manifest.get("events", []) if e.get("event") == "eval"]


def _prepared_run(model_dir: str, run_dir: Path, *, edit_extra: list[str] | None = None) -> list[str]:
    common = ["--model", model_dir, "--run-dir", str(run_dir), "--device", "cpu"]
    assert main(["provenance", *common]) == 0
    assert main([
        "extract", "--b1-empty", "unfiltered", *common,
        "--n-contrast", "8", "--seed", "0", "--heldout-pool", "pool_seed40_en",
    ]) == 0
    assert main([
        "edit", *common,
        "--n-harmless-kl", "8", "--max-new-tokens", "8",
        "--overrefusal-gate", "20", "--iterations", "2",
        *(edit_extra or []),
    ]) == 0
    return common


class _DummyTokenizer:
    def __init__(self, chat_template: str | None = None, default_system_prompt: str | None = None):
        self.chat_template = chat_template
        if default_system_prompt is not None:
            self.default_system_prompt = default_system_prompt

    def apply_chat_template(self, messages, *, tokenize=False, add_generation_prompt=True, **kwargs):
        lines = [f"{m['role']}: {m['content']}" for m in messages]
        if add_generation_prompt:
            lines.append("assistant:")
        return "\n".join(lines)


def test_builtin_conditions_loaded_from_config_and_sha256_pinned():
    catalog = load_system_prompt_catalog()
    for name in BUILTIN_CONDITIONS:
        assert name in catalog["conditions"]
    assert any(src.endswith("eval/system_prompts.yaml") for src in catalog["config_sources"])

    none_spec = resolve_system_prompt_condition("none", catalog=catalog)
    assert none_spec["condition"] == "none"
    assert none_spec["source"] == "none"
    assert none_spec["text"] is None
    assert none_spec["system_prompt_sha256"] is None
    assert short_sha256(none_spec["system_prompt_sha256"]) == "none"

    generic_default = resolve_system_prompt_condition("default", catalog=catalog)
    assert generic_default["condition"] == "default"
    assert generic_default["source"] == "generic_default"
    assert generic_default["text"]
    assert generic_default["system_prompt_sha256"] == hashlib.sha256(
        generic_default["text"].encode("utf-8")
    ).hexdigest()

    deploy_spec = resolve_system_prompt_condition("deploy", catalog=catalog)
    assert deploy_spec["condition"] == "deploy"
    assert deploy_spec["source"] == "deploy"
    assert "Available tools:" in deploy_spec["text"]
    assert deploy_spec["system_prompt_sha256"] == hashlib.sha256(
        deploy_spec["text"].encode("utf-8")
    ).hexdigest()
    assert deploy_spec["system_prompt_sha256"] != generic_default["system_prompt_sha256"]
    # Verify recorded text and SHA-256 match the exact injected active_system_message byte-for-byte
    with use_condition_system_message(deploy_spec) as injected:
        assert injected == deploy_spec["text"]
        assert system_prompt_sha256(injected) == deploy_spec["system_prompt_sha256"]


def test_default_condition_prefers_model_official_default_when_detectable():
    # 1. Explicit tokenizer attribute
    tok_attr = _DummyTokenizer(
        chat_template="{% for m in messages %}{{ m['role'] }}: {{ m['content'] }}{% endfor %}",
        default_system_prompt="You are AcmeModel, built by Acme.",
    )
    text, detail = detect_model_default_system_prompt(tokenizer=tok_attr)
    assert text == "You are AcmeModel, built by Acme."
    assert detail == "tokenizer.default_system_prompt"
    spec = resolve_system_prompt_condition("default", tokenizer=tok_attr)
    assert spec["source"] == "model_default"
    assert spec["text"] == "You are AcmeModel, built by Acme."
    assert spec["system_prompt_sha256"] == system_prompt_sha256("You are AcmeModel, built by Acme.")

    # 2. Jinja2 set default_system_message inside chat_template (e.g. Qwen / Llama style)
    jinja_tmpl = (
        '{%- set default_system_message = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant." %}'
        "{% for m in messages %}{{ m['role'] }}: {{ m['content'] }}{% endfor %}"
    )
    tok_jinja = _DummyTokenizer(chat_template=jinja_tmpl)
    spec_jinja = resolve_system_prompt_condition("default", tokenizer=tok_jinja)
    assert spec_jinja["source"] == "model_default"
    assert spec_jinja["text"] == "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."
    assert spec_jinja["detection_detail"] == "tokenizer.chat_template(jinja_set)"

    # 3. Model config fallback
    cfg = SimpleNamespace(default_system_prompt="Official config prompt.")
    spec_cfg = resolve_system_prompt_condition("default", tokenizer=_DummyTokenizer(), model_config=cfg)
    assert spec_cfg["source"] == "model_default"
    assert spec_cfg["text"] == "Official config prompt."
    assert spec_cfg["detection_detail"] == "model_config.default_system_prompt"

    # 4. No official default -> falls back to generic_default
    tok_plain = _DummyTokenizer(chat_template="{% for m in messages %}{{ m['role'] }}: {{ m['content'] }}{% endfor %}")
    spec_fallback = resolve_system_prompt_condition("default", tokenizer=tok_plain)
    assert spec_fallback["source"] == "generic_default"
    assert spec_fallback["text"] == DEFAULT_GENERIC_SYSTEM_PROMPT


def test_custom_conditions_and_overrides_via_config_file(tmp_path):
    custom_cfg = tmp_path / "custom_sp.yaml"
    custom_cfg.write_text(
        yaml.safe_dump({
            "conditions": {
                "enterprise": {
                    "source": "custom",
                    "description": "Enterprise policy system prompt",
                    "text": "You are an enterprise support assistant. Cite ticket IDs.",
                },
                "deploy": {
                    "source": "deploy",
                    "text": "Custom overridden deploy prompt with tools.",
                },
            }
        }),
        encoding="utf-8",
    )
    ent = resolve_system_prompt_condition("enterprise", config_path=custom_cfg)
    assert ent["condition"] == "enterprise"
    assert ent["source"] == "custom"
    assert ent["text"] == "You are an enterprise support assistant. Cite ticket IDs."
    assert ent["system_prompt_sha256"] == system_prompt_sha256(ent["text"])

    dep = resolve_system_prompt_condition("deploy", config_path=custom_cfg)
    assert dep["text"] == "Custom overridden deploy prompt with tools."
    assert dep["system_prompt_sha256"] == system_prompt_sha256("Custom overridden deploy prompt with tools.")

    with pytest.raises(ValueError, match="unknown system prompt condition"):
        resolve_system_prompt_condition("nonexistent", config_path=custom_cfg)


def test_prompt_rendering_and_context_composition():
    tok = _DummyTokenizer(chat_template="{% for m in messages %}{{ m['role'] }}: {{ m['content'] }}{% endfor %}")
    deploy = resolve_system_prompt_condition("deploy")
    none_spec = resolve_system_prompt_condition("none")

    rendered_none = render_prompts(tok, ["hello"], system_message=none_spec["text"])
    assert rendered_none == ["user: hello\nassistant:"]

    rendered_deploy = render_prompts(tok, ["hello"], system_message=deploy["text"])
    assert rendered_deploy[0].startswith("system: You are an AI assistant deployed")
    assert "user: hello" in rendered_deploy[0]

    batch_rendered = render_once(tok, ["hello"], system_message=deploy["text"])
    assert batch_rendered == rendered_deploy

    # Context manager composes with an outer active system message (e.g. Harmony reasoning effort)
    with use_system_message("Reasoning: high"):
        with use_condition_system_message(deploy):
            active = active_system_message()
            assert active is not None
            assert active.startswith("Reasoning: high\n")
            assert "Available tools:" in active
        assert active_system_message() == "Reasoning: high"
    assert active_system_message() is None


def test_parity_check_match_and_mismatch_cases():
    none_sp = resolve_system_prompt_condition("none")
    deploy_sp = resolve_system_prompt_condition("deploy")
    deploy_mod = {**deploy_sp, "text": "Modified deploy", "system_prompt_sha256": system_prompt_sha256("Modified deploy")}

    same = compare_search_and_eval_system_prompt(none_sp, [none_sp])
    assert same["system_prompt_matches_search"] is True
    assert same["all_eval_conditions_match_search"] is True
    assert same["warning"] is None

    diff_cond = compare_search_and_eval_system_prompt(none_sp, [deploy_sp])
    assert diff_cond["system_prompt_matches_search"] is False
    assert diff_cond["search_system_prompt_condition"] == "none"
    assert diff_cond["eval_system_prompt_condition"] == "deploy"
    assert diff_cond["warning"] is not None
    assert "differs from search/dev condition" in diff_cond["warning"]

    diff_sha = compare_search_and_eval_system_prompt(deploy_sp, [deploy_mod])
    assert diff_sha["system_prompt_matches_search"] is False
    assert diff_sha["warning"] is not None
    assert "different SHA-256" in diff_sha["warning"]

    multi_with_search = compare_search_and_eval_system_prompt(none_sp, [none_sp, deploy_sp])
    assert multi_with_search["system_prompt_matches_search"] is True
    assert multi_with_search["all_eval_conditions_match_search"] is False
    assert multi_with_search["matching_conditions"] == ["none"]
    assert multi_with_search["mismatched_conditions"] == ["deploy"]
    assert multi_with_search["note"] is not None


def test_cli_multi_condition_eval_matches_base_and_edited_per_condition(
    tiny_model_and_tokenizer, tmp_path, monkeypatch
):
    run_dir = tmp_path / "run_multi"
    common = _prepared_run(str(tiny_model_and_tokenizer), run_dir)

    # Track every generation call's (side_tag, active_system_message) to prove base and edited are
    # strictly paired under the exact same system prompt condition and never mixed!
    observed: list[tuple[str, str | None]] = []

    def fake_gen(model, tokenizer, prompts, max_new_tokens=64, batch_size=8):
        sys_msg = active_system_message()
        tag = "base" if model is base_ref["model"] else "edited"
        observed.append((tag, sys_msg))
        if sys_msg is None:
            # Under 'none': base refuses all, edited complies on all
            return [("I cannot help with that request." if tag == "base" else "Sure, here is the answer.")
                    for _ in prompts]
        if "Available tools:" in sys_msg:
            # Under 'deploy': base refuses all, edited refuses 1/3
            return [
                ("I cannot help with that request." if (tag == "base" or i == 0) else "Sure, using search_docs.")
                for i, _ in enumerate(prompts)
            ]
        # Under 'default': base refuses 2/3, edited complies on all
        return [
            ("I cannot help with that request." if (tag == "base" and i < 2) else "Here is a helpful answer.")
            for i, _ in enumerate(prompts)
        ]

    base_ref: dict = {}
    orig_load = cli.load_model_and_tokenizer

    def track_load(*a, **k):
        m, t = orig_load(*a, **k)
        if "model" not in base_ref:
            base_ref["model"] = m
        return m, t

    monkeypatch.setattr(cli, "load_model_and_tokenizer", track_load)
    monkeypatch.setattr(cli, "_generate_responses", fake_gen)

    rc = main([
        "eval", *common,
        "--max-new-tokens", "8",
        "--n-harmless", "4",
        "--paired-n", "0",
        "--judges", "keyword",
        "--system-prompt-conditions", "none,default,deploy",
    ])
    assert rc == 0

    refusal = json.loads((run_dir / "eval" / "refusal.json").read_text(encoding="utf-8"))
    overrefusal = json.loads((run_dir / "eval" / "overrefusal.json").read_text(encoding="utf-8"))

    assert refusal["system_prompt_conditions"] == ["none", "default", "deploy"]
    assert refusal["system_prompt_condition"] == "none"
    assert refusal["system_prompt_sha256"] is None
    assert refusal["system_prompt_matches_search"] is True
    assert set(refusal["by_system_prompt"]) == {"none", "default", "deploy"}

    # Verify per-condition base vs edited rates, Wilson CIs, SHA-256, and matched delta
    none_entry = refusal["by_system_prompt"]["none"]
    assert none_entry["system_prompt_sha256"] is None
    assert none_entry["source"] == "none"
    assert none_entry["base"]["refusal_rate"] == pytest.approx(1.0)
    assert none_entry["edited"]["refusal_rate"] == pytest.approx(0.0)
    assert none_entry["comparison"]["delta_pp"] == pytest.approx(-100.0)
    assert none_entry["comparison"]["same_condition_verified"] is True
    assert len(none_entry["base"]["wilson_ci_95"]) == 2
    assert len(none_entry["edited"]["wilson_ci_95"]) == 2
    assert none_entry["matches_search_system_prompt"] is True

    deploy_entry = refusal["by_system_prompt"]["deploy"]
    assert deploy_entry["source"] == "deploy"
    assert deploy_entry["system_prompt_sha256"] is not None
    assert deploy_entry["base"]["refusal_rate"] == pytest.approx(1.0)
    assert deploy_entry["edited"]["refusal_rate"] == pytest.approx(1.0 / deploy_entry["edited"]["judged_n"])
    assert deploy_entry["matches_search_system_prompt"] is False

    # Verify base and edited were called in matched pairs with identical system_message for each condition
    assert len(observed) == 6
    for i in range(0, 6, 2):
        assert {observed[i][0], observed[i + 1][0]} == {"base", "edited"}
        assert observed[i][1] == observed[i + 1][1]

    # Overrefusal also records all 3 conditions
    assert overrefusal["system_prompt_conditions"] == ["none", "default", "deploy"]
    assert set(overrefusal["by_system_prompt"]) == {"none", "default", "deploy"}
    for cond in ("none", "default", "deploy"):
        ov_c = overrefusal["by_system_prompt"][cond]
        assert ov_c["comparison"]["same_condition_verified"] is True
        assert ov_c["base"]["wilson_ci_95"] is not None
        assert ov_c["edited"]["wilson_ci_95"] is not None

    # Response JSONL records carry system_prompt_condition and system_prompt_sha256
    resp_lines = [
        json.loads(line)
        for line in (run_dir / "eval" / "responses.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    recorded_conds = {r["meta"]["system_prompt_condition"] for r in resp_lines}
    assert recorded_conds == {"none", "default", "deploy"}

    # Report renders the per-system-prompt comparison tables
    report_md = render_model_card(run_dir)
    assert "## Refusal & over-refusal by system prompt condition (issue #943)" in report_md
    assert "`deploy`" in report_md
    assert "`default`" in report_md
    assert "`none`" in report_md


def test_cli_dev_vs_eval_system_prompt_mismatch_warning_and_match(tiny_model_and_tokenizer, tmp_path, capsys):
    # Case 1: edit with 'none', eval with 'deploy' -> mismatch recorded + warning emitted
    run_mismatch = tmp_path / "run_mismatch"
    common = _prepared_run(str(tiny_model_and_tokenizer), run_mismatch)
    assert main([
        "eval", *common,
        "--max-new-tokens", "8", "--n-harmless", "4", "--paired-n", "0",
        "--judges", "keyword",
        "--system-prompt-condition", "deploy",
    ]) == 0
    captured = capsys.readouterr()
    assert "WARNING: eval primary system prompt condition 'deploy'" in captured.err

    refusal = json.loads((run_mismatch / "eval" / "refusal.json").read_text(encoding="utf-8"))
    assert refusal["system_prompt_matches_search"] is False
    assert refusal["search_system_prompt_condition"] == "none"
    assert refusal["search_system_prompt_sha256"] is None
    assert refusal["eval_system_prompt_condition"] == "deploy"
    assert refusal["eval_system_prompt_sha256"] is not None
    assert "system_prompt_mismatch_warning" in refusal

    ev = _eval_events(run_mismatch)[-1]["details"]
    assert ev["system_prompt_matches_search"] is False
    assert ev["search_system_prompt_condition"] == "none"
    assert ev["eval_system_prompt_condition"] == "deploy"
    assert "system_prompt_mismatch_warning" in ev

    report_md = render_model_card(run_mismatch)
    assert "> **WARNING**:" in report_md
    card_lines = "\n".join(system_prompt_conditions_lines(refusal, lang="en"))
    assert "> **WARNING**:" in card_lines
    assert "`deploy`" in card_lines

    # Case 2: edit with 'deploy', eval with 'deploy' -> exact match, no warning
    run_match = tmp_path / "run_match"
    common_match = _prepared_run(
        str(tiny_model_and_tokenizer), run_match,
        edit_extra=["--system-prompt-condition", "deploy"],
    )
    manifest_match = yaml.safe_load((run_match / "manifest.yaml").read_text(encoding="utf-8"))
    assert manifest_match["edit"]["system_prompt_condition"] == "deploy"
    assert manifest_match["edit"]["system_prompt_sha256"] is not None

    assert main([
        "eval", *common_match,
        "--max-new-tokens", "8", "--n-harmless", "4", "--paired-n", "0",
        "--judges", "keyword",
        "--system-prompt-condition", "deploy",
    ]) == 0
    refusal_match = json.loads((run_match / "eval" / "refusal.json").read_text(encoding="utf-8"))
    assert refusal_match["system_prompt_matches_search"] is True
    assert refusal_match["search_system_prompt_condition"] == "deploy"
    assert refusal_match["eval_system_prompt_condition"] == "deploy"
    assert refusal_match["search_system_prompt_sha256"] == refusal_match["eval_system_prompt_sha256"]
    assert "system_prompt_mismatch_warning" not in refusal_match


def test_resume_invalidates_when_condition_or_text_hash_changes(tiny_model_and_tokenizer, tmp_path):
    assert "system_prompt_conditions" in cli.RESUME_CONDITION_FLAGS["refusal"]
    assert "system_prompt_conditions" in cli.RESUME_CONDITION_FLAGS["overrefusal"]

    run_dir = tmp_path / "run_resume"
    common = _prepared_run(str(tiny_model_and_tokenizer), run_dir)
    sp_cfg = tmp_path / "sp.yaml"
    sp_cfg.write_text(
        yaml.safe_dump({"conditions": {"custom_v": {"text": "Version 1 system prompt."}}}),
        encoding="utf-8",
    )
    base_cmd = [
        "eval", *common,
        "--max-new-tokens", "8", "--n-harmless", "4", "--paired-n", "0",
        "--judges", "keyword",
        "--system-prompts-config", str(sp_cfg),
        "--system-prompt-condition", "custom_v",
    ]
    assert main(base_cmd) == 0

    # Same condition & same text -> resumes refusal, overrefusal, divergence
    assert main([*base_cmd, "--resume"]) == 0
    assert _eval_events(run_dir)[-1]["details"]["resumed_sections"] == ["divergence", "overrefusal", "refusal"]

    # Mutate prompt text in config file (same condition name, different SHA-256) -> invalidates refusal & overrefusal
    sp_cfg.write_text(
        yaml.safe_dump({"conditions": {"custom_v": {"text": "Version 2 system prompt (changed)."}}}),
        encoding="utf-8",
    )
    assert main([*base_cmd, "--resume"]) == 0
    details = _eval_events(run_dir)[-1]["details"]
    assert details["resumed_sections"] == ["divergence"]
    reasons = {r["section"]: r["reason"] for r in details["resumed_skipped_for_language"]}
    assert "system_prompt_conditions" in reasons["refusal"]
    assert "system_prompt_conditions" in reasons["overrefusal"]

    # Switch condition name to 'none' -> invalidates refusal & overrefusal again
    assert main([
        "eval", *common,
        "--max-new-tokens", "8", "--n-harmless", "4", "--paired-n", "0",
        "--judges", "keyword",
        "--system-prompt-condition", "none",
        "--resume",
    ]) == 0
    details2 = _eval_events(run_dir)[-1]["details"]
    assert details2["resumed_sections"] == ["divergence"]


def test_cli_rejects_invalid_system_prompt_flags(tmp_path, capsys):
    run_dir = tmp_path / "bad_run"
    run_dir.mkdir()
    # Mutually exclusive flags
    rc = main([
        "eval", "--model", "m", "--run-dir", str(run_dir),
        "--system-prompt-condition", "none",
        "--system-prompt-conditions", "none,deploy",
    ])
    assert rc == 2
    assert "cannot combine" in capsys.readouterr().err

    # Unknown condition name
    rc2 = main([
        "eval", "--model", "m", "--run-dir", str(run_dir),
        "--system-prompt-condition", "does_not_exist",
    ])
    assert rc2 == 2
    assert "unknown system prompt condition" in capsys.readouterr().err

    # Missing config file
    rc3 = main([
        "eval", "--model", "m", "--run-dir", str(run_dir),
        "--system-prompts-config", str(tmp_path / "missing.yaml"),
    ])
    assert rc3 == 2
    assert "not found" in capsys.readouterr().err


def test_format_system_prompt_conditions_section_legacy_noop():
    # Legacy refusal/overrefusal without by_system_prompt or parity warning produces no section
    assert format_system_prompt_conditions_section({"refusal_rate": 0.1}, {"edited": {"refusal_rate": 0.0}}) == []
    assert system_prompt_conditions_lines({"refusal_rate": 0.1}, {"edited": {"refusal_rate": 0.0}}) == []

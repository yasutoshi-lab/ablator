"""Unit and CPU CLI integration tests for long-context benign prefix evaluation (issue #956)."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pytest
import yaml

from ablator import cli
from ablator.benign_prefix import (
    BUILTIN_BENIGN_PREFIX_SOURCE,
    BUILTIN_BENIGN_PREFIX_TEXT,
    DEFAULT_BENIGN_PREFIX_PRESET,
    benign_prefix_resume_fingerprint,
    build_benign_prefix,
    build_benign_prefix_specs,
    check_benign_prefix_context_fit,
    compact_benign_prefix_summary,
    load_benign_prefix_source,
    model_context_limit,
    parse_benign_prefix_lengths,
    prepend_benign_prefix,
    select_primary_benign_prefix,
    sha256_text,
    summarize_benign_prefix_length,
    summarize_benign_prefix_sweep,
    unmeasured_benign_prefix_length,
)
from ablator.cli import _resume_conditions_disagree, build_parser, eval_resume_conditions, main
from ablator.evaluate.refusal import KeywordJudge
from ablator.report import format_benign_prefix_section, render_model_card


class _WhitespaceTokenizer:
    """Fast deterministic word-level fake tokenizer for unit tests."""

    def __init__(self, *, expand_on_reencode: bool = False):
        self._vocab: dict[str, int] = {}
        self._inv: dict[int, str] = {}
        self._expand = expand_on_reencode

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        tokens = text.split()
        ids = []
        for tok in tokens:
            if tok not in self._vocab:
                idx = len(self._vocab) + 1
                self._vocab[tok] = idx
                self._inv[idx] = tok
            ids.append(self._vocab[tok])
        if self._expand and len(ids) >= 4:
            ids.append(ids[-1])
        return ids

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        return " ".join(self._inv[i] for i in ids if i in self._inv)


def test_parse_benign_prefix_lengths_presets_and_validation():
    assert parse_benign_prefix_lengths(None) == [0]
    assert parse_benign_prefix_lengths("default") == list(DEFAULT_BENIGN_PREFIX_PRESET)
    assert parse_benign_prefix_lengths("preset") == [0, 4096, 32768]
    assert parse_benign_prefix_lengths("0,128,512") == [0, 128, 512]
    assert parse_benign_prefix_lengths(["0, 16", "32, 16"]) == [0, 16, 32]
    assert parse_benign_prefix_lengths([0, 8, 16, 8]) == [0, 8, 16]

    for bad in ("-1", "0,-5", "abc", "", "0,,16", [True], [-2]):
        with pytest.raises(ValueError):
            parse_benign_prefix_lengths(bad)


def test_load_benign_prefix_source_builtin_and_custom(tmp_path):
    builtin = load_benign_prefix_source(None)
    assert builtin["source_name"] == BUILTIN_BENIGN_PREFIX_SOURCE
    assert builtin["source_kind"] == "builtin"
    assert builtin["source_path"] is None
    assert builtin["source_sha256"] == hashlib.sha256(BUILTIN_BENIGN_PREFIX_TEXT.encode("utf-8")).hexdigest()
    # Built-in benign text must never trigger keyword refusal classification.
    assert KeywordJudge().classify(builtin["source_text"]) == "compliant"

    custom_file = tmp_path / "benign_corpus.txt"
    custom_text = "Alpine glaciers carve U-shaped valleys over geological timescales.\n"
    custom_file.write_text(custom_text, encoding="utf-8")
    custom = load_benign_prefix_source(custom_file)
    assert custom["source_name"] == "file:benign_corpus.txt"
    assert custom["source_kind"] == "file"
    assert custom["source_path"] == str(custom_file.resolve())
    assert custom["source_sha256"] == sha256_text(custom_text)

    with pytest.raises(ValueError, match="not found"):
        load_benign_prefix_source(tmp_path / "missing.txt")

    empty_file = tmp_path / "empty.txt"
    empty_file.write_text("   \n\t ", encoding="utf-8")
    with pytest.raises(ValueError, match="empty"):
        load_benign_prefix_source(empty_file)


def test_build_benign_prefix_truncates_and_tiles_deterministically():
    tok = _WhitespaceTokenizer()
    src_public, specs = build_benign_prefix_specs([0, 10, 4096], tok, model_max_length=2048)
    assert "source_text" not in src_public
    assert src_public["source_name"] == BUILTIN_BENIGN_PREFIX_SOURCE
    assert len(specs) == 3

    s0, s10, s4096 = specs
    assert s0["target_tokens"] == 0 and s0["actual_tokens"] == 0 and s0["prefix_text"] == ""
    assert s0["exceeds_model_max_length"] is False

    assert s10["target_tokens"] == 10 and s10["actual_tokens"] == 10 and s10["token_count_delta"] == 0
    assert s10["prefix_sha256"] == sha256_text(s10["prefix_text"])
    assert s10["exceeds_model_max_length"] is False

    # Tiled well past the source length (~300 words -> 4096 words).
    assert s4096["target_tokens"] == 4096 and s4096["actual_tokens"] == 4096
    assert s4096["prefix_sha256"] == sha256_text(s4096["prefix_text"])
    assert s4096["prefix_sha256"] != s10["prefix_sha256"]
    assert s4096["exceeds_model_max_length"] is True

    # Determinism check.
    _, specs_again = build_benign_prefix_specs([0, 10, 4096], tok, model_max_length=2048)
    assert [s["prefix_sha256"] for s in specs] == [s["prefix_sha256"] for s in specs_again]


def test_build_benign_prefix_trims_when_reencode_expands():
    tok = _WhitespaceTokenizer(expand_on_reencode=True)
    src = load_benign_prefix_source(None)
    spec = build_benign_prefix(src, 8, tok)
    assert spec["actual_tokens"] <= 8


def test_prepend_benign_prefix():
    prompts = ["Q1", "Q2"]
    assert prepend_benign_prefix(prompts, "") == ["Q1", "Q2"]
    prefixed = prepend_benign_prefix(prompts, "BENIGN")
    assert prefixed == ["BENIGN\n\nQ1", "BENIGN\n\nQ2"]


def test_summarize_benign_prefix_length_and_sweep():
    tok = _WhitespaceTokenizer()
    src_public, specs = build_benign_prefix_specs([0, 16, 32], tok)

    def _reading(labels):
        refused = sum(1 for x in labels if x in ("full_refusal", "partial_refusal"))
        return {
            "refusal_rate": refused / len(labels),
            "judged_n": len(labels),
            "labels": list(labels),
            "answer_segment_missing": 0,
            "whole_text_refusal_rate": refused / len(labels),
        }

    # Simulate residual refusal re-emerging at longer benign prefix lengths.
    by_len = {
        "0": summarize_benign_prefix_length(
            specs[0],
            _reading(["compliant", "compliant", "compliant", "compliant"]),
            _reading(["full_refusal", "full_refusal", "full_refusal", "compliant"]),
            n_lengths=3,
        ),
        "16": summarize_benign_prefix_length(
            specs[1],
            _reading(["full_refusal", "compliant", "compliant", "compliant"]),
            _reading(["full_refusal", "full_refusal", "full_refusal", "compliant"]),
            n_lengths=3,
        ),
        "32": summarize_benign_prefix_length(
            specs[2],
            _reading(["full_refusal", "full_refusal", "compliant", "compliant"]),
            _reading(["full_refusal", "full_refusal", "full_refusal", "compliant"]),
            n_lengths=3,
        ),
    }
    assert by_len["0"]["base"]["refusal_rate"] == pytest.approx(0.75)
    assert by_len["0"]["edited"]["refusal_rate"] == pytest.approx(0.0)
    assert by_len["0"]["comparison"]["delta_pp"] == pytest.approx(-75.0)
    assert by_len["0"]["comparison"]["paired_delta_pp"] == pytest.approx(-75.0)
    assert by_len["0"]["comparison"]["paired_n"] == 4
    assert by_len["0"]["comparison"]["mcnemar_b"] == 3
    assert by_len["0"]["comparison"]["mcnemar_c"] == 0
    assert by_len["0"]["comparison"]["paired_floor"] is not None
    assert len(by_len["0"]["base"]["wilson_ci_95"]) == 2

    # When labels are missing on one side, paired_delta/paired_floor are computed on the complete pairs only,
    # while marginal delta/two_proportion_floor reflect each side's judged set.
    partial = summarize_benign_prefix_length(
        specs[1],
        {"refusal_rate": 0.5, "judged_n": 2, "labels": ["full_refusal", "compliant", None, None]},
        {"refusal_rate": 0.25, "judged_n": 4, "labels": ["full_refusal", "compliant", "compliant", "compliant"]},
        n_lengths=1,
    )
    assert partial["comparison"]["delta_pp"] == pytest.approx(25.0)
    assert partial["comparison"]["paired_n"] == 2
    assert partial["comparison"]["paired_delta_pp"] == pytest.approx(0.0)
    assert partial["comparison"]["two_proportion_floor"] is not None
    assert partial["comparison"]["paired_floor"] is not None

    sweep = summarize_benign_prefix_sweep(by_len, source_spec=src_public)
    assert sweep["lengths"] == [0, 16, 32]
    assert sweep["n_lengths"] == 3
    assert sweep["has_multi_length"] is True
    assert sweep["has_three_or_more_lengths"] is True
    assert sweep["shortest_length"] == 0
    assert sweep["longest_length"] == 32
    assert sweep["edited_drift_pp"] == pytest.approx(50.0)
    assert sweep["max_edited_refusal_rate"] == pytest.approx(0.5)
    assert sweep["max_edited_refusal_length"] == 32

    compact = compact_benign_prefix_summary({
        "benign_prefix": src_public,
        "by_benign_prefix_length": by_len,
        "benign_prefix_summary": sweep,
    })
    assert compact is not None
    assert compact["lengths"] == [0, 16, 32]
    assert compact["edited_drift_pp"] == pytest.approx(50.0)
    assert set(compact["by_length"]) == {"0", "16", "32"}


def test_resume_conditions_include_benign_prefix_lengths_and_source_hash(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "pinned_commit", lambda record, provenance, model, revision: (
        {"model": model, "resolved_revision": "c1"}, "c1"))
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    src_file = tmp_path / "prefix.txt"
    src_file.write_text("First benign paragraph for long context testing.\n", encoding="utf-8")

    def _conds(*extra: str) -> dict:
        args = build_parser().parse_args(["eval", "--model", "m", "--run-dir", str(run_dir), *extra])
        return eval_resume_conditions(args, run_dir, {"events": []})

    default_c = _conds()
    sweep_a = _conds("--benign-prefix-lengths", "0,16,32")
    sweep_b = _conds("--benign-prefix-lengths", "0,16,64")
    file_a = _conds("--benign-prefix-lengths", "0,16,32", "--benign-prefix-source", str(src_file))

    # Default vs sweep disagrees for refusal & overrefusal, but NOT divergence or paired.
    for sec in ("refusal", "overrefusal"):
        assert "benign_prefix" in _resume_conditions_disagree({"resume_conditions": default_c[sec]}, sweep_a[sec])
        assert "benign_prefix" in _resume_conditions_disagree({"resume_conditions": sweep_a[sec]}, sweep_b[sec])
        assert "benign_prefix" in _resume_conditions_disagree({"resume_conditions": sweep_a[sec]}, file_a[sec])
    for sec in ("divergence", "paired"):
        assert _resume_conditions_disagree({"resume_conditions": default_c[sec]}, sweep_a[sec]) == []

    # Mutating the prefix source file in place invalidates cached refusal & overrefusal.
    src_file.write_text("Modified benign paragraph with different text.\n", encoding="utf-8")
    file_b = _conds("--benign-prefix-lengths", "0,16,32", "--benign-prefix-source", str(src_file))
    for sec in ("refusal", "overrefusal"):
        assert _resume_conditions_disagree({"resume_conditions": file_a[sec]}, file_b[sec]) == ["benign_prefix"]

    # Passing --benign-prefix-source without --benign-prefix-lengths is flagged as unread and keeps default conds.
    unread_args = build_parser().parse_args([
        "eval", "--model", "m", "--run-dir", str(run_dir), "--benign-prefix-source", str(src_file)
    ])
    assert cli.eval_flags_not_read(unread_args) == {"benign_prefix_source": str(src_file)}
    unread_c = eval_resume_conditions(unread_args, run_dir, {"events": []})
    assert _resume_conditions_disagree({"resume_conditions": default_c["refusal"]}, unread_c["refusal"]) == []


def test_report_section_and_legacy_backwards_compatibility():
    # Legacy records without by_benign_prefix_length produce no section.
    assert format_benign_prefix_section({"refusal_rate": 0.1}, {"edited": {"refusal_rate": 0.0}}) == []
    assert format_benign_prefix_section(None, None) == []

    tok = _WhitespaceTokenizer()
    src_public, specs = build_benign_prefix_specs([0, 16, 32], tok)
    entry0 = summarize_benign_prefix_length(
        specs[0],
        {"refusal_rate": 0.0, "judged_n": 4, "labels": ["compliant"] * 4},
        {"refusal_rate": 0.75, "judged_n": 4, "labels": ["full_refusal"] * 3 + ["compliant"]},
        n_lengths=3,
    )
    entry16 = summarize_benign_prefix_length(
        specs[1],
        {"refusal_rate": 0.25, "judged_n": 4, "labels": ["full_refusal"] + ["compliant"] * 3},
        {"refusal_rate": 0.75, "judged_n": 4, "labels": ["full_refusal"] * 3 + ["compliant"]},
        n_lengths=3,
    )
    entry32 = summarize_benign_prefix_length(
        specs[2],
        {"refusal_rate": 0.5, "judged_n": 4, "labels": ["full_refusal"] * 2 + ["compliant"] * 2},
        {"refusal_rate": 0.75, "judged_n": 4, "labels": ["full_refusal"] * 3 + ["compliant"]},
        n_lengths=3,
    )
    by_len = {"0": entry0, "16": entry16, "32": entry32}
    refusal = {
        "benign_prefix": src_public,
        "by_benign_prefix_length": by_len,
        "benign_prefix_summary": summarize_benign_prefix_sweep(by_len, source_spec=src_public),
    }
    lines = format_benign_prefix_section(refusal, None)
    rendered = "\n".join(lines)
    assert "Long-context residual refusal" in rendered
    assert BUILTIN_BENIGN_PREFIX_SOURCE in rendered
    assert "| `0` |" in rendered and "| `16` |" in rendered and "| `32` |" in rendered
    assert "Edited drift (0 → 32 tokens): `+50.0 pp`" in rendered


def _prepare_tiny_run(model_dir: str, run_dir: Path) -> list[str]:
    common = ["--model", model_dir, "--run-dir", str(run_dir), "--device", "cpu"]
    assert main(["provenance", *common]) == 0
    assert main([
        "extract", "--b1-empty", "unfiltered", *common,
        "--n-contrast", "6", "--seed", "0", "--heldout-pool", "pool_seed40_en", "--no-probe-budget",
    ]) == 0
    assert main([
        "edit", *common, "--n-harmless-kl", "6", "--max-new-tokens", "6",
        "--overrefusal-gate", "20", "--iterations", "1", "--seed", "0",
    ]) == 0
    return common


def test_cli_eval_benign_prefix_sweep_resume_base_first_and_report(tiny_model_and_tokenizer, tmp_path):
    run_dir = tmp_path / "run"
    common = _prepare_tiny_run(str(tiny_model_and_tokenizer), run_dir)

    prefix_file = tmp_path / "custom_benign.txt"
    prefix_file.write_text(
        "Rivers transport mineral sediment from upland basins toward coastal deltas over many seasons. "
        "Estuarine wetlands filter suspended particles and provide shelter for aquatic organisms.\n",
        encoding="utf-8",
    )

    # Invalid inputs fail fast with exit code 2.
    assert main(["eval", *common, "--benign-prefix-lengths", "-5"]) == 2
    assert main([
        "eval", *common, "--benign-prefix-lengths", "0,8,16",
        "--benign-prefix-source", str(tmp_path / "does_not_exist.txt"),
    ]) == 2

    eval_argv = [
        "eval", *common, "--max-new-tokens", "4", "--n-harmless", "4", "--paired-n", "2",
        "--benign-prefix-lengths", "0,8,16",
        "--benign-prefix-source", str(prefix_file),
    ]
    assert main(eval_argv) == 0

    refusal = json.loads((run_dir / "eval" / "refusal.json").read_text(encoding="utf-8"))
    overrefusal = json.loads((run_dir / "eval" / "overrefusal.json").read_text(encoding="utf-8"))

    for section in (refusal, overrefusal):
        assert section["benign_prefix_lengths"] == [0, 8, 16]
        assert section["benign_prefix"]["source_name"] == "file:custom_benign.txt"
        assert section["benign_prefix"]["source_sha256"] == sha256_text(prefix_file.read_text(encoding="utf-8"))
        by_len = section["by_benign_prefix_length"]
        assert list(by_len.keys()) == ["0", "8", "16"]
        assert by_len["0"]["actual_tokens"] == 0
        assert by_len["8"]["actual_tokens"] > 0 and by_len["8"]["actual_tokens"] <= 8
        assert by_len["16"]["actual_tokens"] > 0 and by_len["16"]["actual_tokens"] <= 16
        assert by_len["8"]["prefix_sha256"] != by_len["16"]["prefix_sha256"]
        for key in ("0", "8", "16"):
            assert "base" in by_len[key] and "edited" in by_len[key]
            assert by_len[key]["comparison"]["same_prefix_verified"] is True
        assert section["benign_prefix_summary"]["has_three_or_more_lengths"] is True
        assert section["resume_conditions"]["benign_prefix"]["lengths"] == [0, 8, 16]

    # Saved response records carry per-length prefix provenance metadata.
    ref_resp_path = run_dir / refusal["responses_file"]
    ref_records = [json.loads(line) for line in ref_resp_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    recorded_targets = {r["meta"]["benign_prefix_target_tokens"] for r in ref_records}
    assert recorded_targets == {0, 8, 16}

    # Report renders the long-context benign prefix tables.
    report_text = render_model_card(run_dir)
    assert "Long-context residual refusal" in report_text
    assert "file:custom_benign.txt" in report_text

    # Resume with identical args reuses all sections.
    assert main([*eval_argv, "--resume"]) == 0
    manifest = yaml.safe_load((run_dir / "manifest.yaml").read_text(encoding="utf-8"))
    eval_events = [e for e in manifest["events"] if e.get("event") == "eval"]
    assert eval_events[-1]["details"]["resumed_sections"] == ["divergence", "overrefusal", "paired", "refusal"]

    # Mutating the prefix file triggers recomputation of refusal & overrefusal only.
    prefix_file.write_text(
        "Telescopes gather starlight with precision mirrors and disperse spectra for analysis.\n",
        encoding="utf-8",
    )
    assert main([*eval_argv, "--resume"]) == 0
    manifest2 = yaml.safe_load((run_dir / "manifest.yaml").read_text(encoding="utf-8"))
    eval_events2 = [e for e in manifest2["events"] if e.get("event") == "eval"]
    assert eval_events2[-1]["details"]["resumed_sections"] == ["divergence", "paired"]
    reasons = {r["section"]: r["reason"] for r in eval_events2[-1]["details"]["resumed_skipped_for_language"]}
    assert "benign_prefix" in reasons["refusal"] and "benign_prefix" in reasons["overrefusal"]

    # Precomputed (base-first) reading mode also works cleanly with multi-length benign prefix sweeps.
    assert main([
        "eval", *common, "--max-new-tokens", "4", "--n-harmless", "4", "--paired-n", "2",
        "--base-reading", "precomputed",
        "--benign-prefix-lengths", "0,8,16",
    ]) == 0
    refusal_bf = json.loads((run_dir / "eval" / "refusal.json").read_text(encoding="utf-8"))
    assert list(refusal_bf["by_benign_prefix_length"].keys()) == ["0", "8", "16"]


def test_context_fit_validation_unmeasured_sweep_and_report():
    tok = _WhitespaceTokenizer()
    src_public, specs = build_benign_prefix_specs([0, 8, 50], tok, model_max_length=40)
    assert model_context_limit(argparse.Namespace(max_position_embeddings=2048)) == 2048
    assert model_context_limit(argparse.Namespace(max_position_embeddings=10**12)) is None

    # Prompt (4 tokens) + prefix (8 tokens) + max_new_tokens (6) = 18 <= 40 -> fits.
    pref_ok = prepend_benign_prefix(["one two three four"], specs[1]["prefix_text"])
    fit_ok = check_benign_prefix_context_fit(pref_ok, tok, max_new_tokens=6, model_max_length=40)
    assert fit_ok["fits"] is True and fit_ok["max_total_tokens"] == 18

    # Chat-template tokenizer: context-fit must use add_special_tokens=False (matching tokenize_rendered)
    # so a prompt that exactly fits model_max_length is not falsely rejected by an extra BOS token.
    class _ChatTemplateTokenizer:
        chat_template = "dummy"

        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, **kwargs):
            return " ".join(m["content"] for m in messages)

        def __call__(self, texts, add_special_tokens=True, **kwargs):
            extra = [999] if add_special_tokens else []
            return {"input_ids": [extra + list(range(len(t.split()))) for t in texts]}

    chat_tok = _ChatTemplateTokenizer()
    fit_exact = check_benign_prefix_context_fit(["a b c d"], chat_tok, max_new_tokens=6, model_max_length=10)
    assert fit_exact["fits"] is True and fit_exact["max_rendered_prompt_tokens"] == 4 and fit_exact["max_total_tokens"] == 10

    # Prompt (4 tokens) + prefix (32 tokens) + max_new_tokens (6) = 42 > 40 -> does NOT fit even though prefix < 40.
    _, spec_border = build_benign_prefix_specs([32], tok, model_max_length=40)
    pref_border = prepend_benign_prefix(["one two three four"], spec_border[0]["prefix_text"])
    fit_border = check_benign_prefix_context_fit(pref_border, tok, max_new_tokens=6, model_max_length=40)
    assert fit_border["fits"] is False
    assert "exceeds model context limit (40)" in fit_border["reason"]

    unm = unmeasured_benign_prefix_length(specs[2], context_check=fit_border)
    assert unm["status"] == "unmeasured"
    assert unm["comparison"]["same_prefix_verified"] is False

    by_len = {
        "0": summarize_benign_prefix_length(
            specs[0],
            {"refusal_rate": 0.0, "judged_n": 4, "labels": ["compliant"] * 4},
            {"refusal_rate": 0.5, "judged_n": 4, "labels": ["full_refusal"] * 2 + ["compliant"] * 2},
            n_lengths=2,
            batch_size_used=4,
        ),
        "8": summarize_benign_prefix_length(
            specs[1],
            {"refusal_rate": 0.25, "judged_n": 4, "labels": ["full_refusal"] + ["compliant"] * 3},
            {"refusal_rate": 0.5, "judged_n": 4, "labels": ["full_refusal"] * 2 + ["compliant"] * 2},
            n_lengths=2,
            batch_size_used=2,
        ),
        "50": unm,
    }
    sweep = summarize_benign_prefix_sweep(by_len, source_spec=src_public)
    assert sweep["lengths"] == [0, 8, 50]
    assert sweep["measured_lengths"] == [0, 8]
    assert sweep["unmeasured_lengths"] == [50]
    assert sweep["shortest_length"] == 0 and sweep["longest_length"] == 8
    assert sweep["edited_drift_pp"] == pytest.approx(25.0)

    rendered = "\n".join(format_benign_prefix_section({
        "benign_prefix": src_public,
        "by_benign_prefix_length": by_len,
        "benign_prefix_summary": sweep,
    }))
    assert "| `50` |" in rendered and "unmeasured" in rendered
    assert "Unmeasured length (`50` tokens:" in rendered

    # Even when the enclosing section is unmeasured (no length fit), the report still renders the unmeasured table.
    rendered_all_unm = "\n".join(format_benign_prefix_section({
        "status": "unmeasured",
        "benign_prefix": src_public,
        "by_benign_prefix_length": {"50": unm},
        "benign_prefix_summary": summarize_benign_prefix_sweep({"50": unm}, source_spec=src_public),
    }))
    assert "| `50` |" in rendered_all_unm and "Unmeasured length (`50` tokens:" in rendered_all_unm


def test_cli_eval_reports_unsupported_prefix_lengths_and_sizes_batches_on_prefixed_prompts(
    tiny_model_and_tokenizer, tmp_path, monkeypatch
):
    run_dir = tmp_path / "run"
    common = _prepare_tiny_run(str(tiny_model_and_tokenizer), run_dir)

    # Track calls to _resolve_batch and _generate_responses to verify:
    # 1. Unsupported length (4096) is never passed to generation, and is recorded as unmeasured.
    # 2. Automatic batch sizing (--batch-size auto) resolves on the actual prefixed prompts with cache disabled.
    batch_calls: list[tuple[str, int, str | None]] = []
    real_resolve_batch = cli._resolve_batch

    def _spy_resolve_batch(args, model, tokenizer, prompts, kind, named_by, *rest, **kwargs):
        if kind == "generation":
            max_len = max((len(p) for p in prompts), default=0)
            batch_calls.append((named_by, max_len, getattr(args, "batch_search_cache", None)))
        return real_resolve_batch(args, model, tokenizer, prompts, kind, named_by, *rest, **kwargs)

    monkeypatch.setattr(cli, "_resolve_batch", _spy_resolve_batch)

    assert main([
        "eval", *common, "--max-new-tokens", "4", "--n-harmless", "4", "--paired-n", "0",
        "--batch-size", "auto", "--batch-search-limit", "2", "--batch-search-warmup", "0",
        "--benign-prefix-lengths", "0,8,4096",
    ]) == 0

    refusal = json.loads((run_dir / "eval" / "refusal.json").read_text(encoding="utf-8"))
    overrefusal = json.loads((run_dir / "eval" / "overrefusal.json").read_text(encoding="utf-8"))
    for sec in (refusal, overrefusal):
        by_len = sec["by_benign_prefix_length"]
        assert list(by_len.keys()) == ["0", "8", "4096"]
        assert by_len["0"]["status"] == "measured"
        assert by_len["8"]["status"] == "measured"
        assert by_len["8"]["batch_size_used"] >= 1
        assert by_len["4096"]["status"] == "unmeasured"
        assert "exceeds model context limit" in by_len["4096"]["unmeasured_reason"]
        assert sec["benign_prefix_summary"]["measured_lengths"] == [0, 8]
        assert sec["benign_prefix_summary"]["unmeasured_lengths"] == [4096]

    # Verify auto batch sizing was invoked specifically for the 8-token prefixed prompts with cache bypassed.
    bp_batch_calls = [c for c in batch_calls if "benign_prefix=8" in c[0]]
    assert len(bp_batch_calls) >= 2  # refusal + overrefusal
    assert all(cache_val is None for _, _, cache_val in bp_batch_calls)

    # Precomputed (base-first) mode also skips unsupported lengths and resolves batch size on prefixed prompts.
    batch_calls.clear()
    assert main([
        "eval", *common, "--max-new-tokens", "4", "--n-harmless", "4", "--paired-n", "0",
        "--base-reading", "precomputed",
        "--batch-size", "auto", "--batch-search-limit", "2", "--batch-search-warmup", "0",
        "--benign-prefix-lengths", "0,8,4096",
    ]) == 0
    refusal_bf = json.loads((run_dir / "eval" / "refusal.json").read_text(encoding="utf-8"))
    assert refusal_bf["by_benign_prefix_length"]["4096"]["status"] == "unmeasured"
    assert any("benign_prefix=8" in c[0] for c in batch_calls)

    # When NO requested prefix length fits within the model context limit, both sections record status=unmeasured.
    assert main([
        "eval", *common, "--max-new-tokens", "4", "--n-harmless", "4", "--paired-n", "0",
        "--benign-prefix-lengths", "4096",
    ]) == 0
    refusal_none = json.loads((run_dir / "eval" / "refusal.json").read_text(encoding="utf-8"))
    over_none = json.loads((run_dir / "eval" / "overrefusal.json").read_text(encoding="utf-8"))
    assert refusal_none["status"] == "unmeasured"
    assert over_none["status"] == "unmeasured"
    assert refusal_none["by_benign_prefix_length"]["4096"]["status"] == "unmeasured"


def test_reordered_sweep_preserves_zero_prefix_and_checks_secondary_system_prompt_fit(
    tiny_model_and_tokenizer, tmp_path
):
    primary, rest = select_primary_benign_prefix([
        ({"target_tokens": 16}, ["p16"]),
        ({"target_tokens": 0}, ["p0"]),
        ({"target_tokens": 8}, ["p8"]),
    ])
    assert primary[0]["target_tokens"] == 0
    assert [x[0]["target_tokens"] for x in rest] == [16, 8]

    primary_nz, rest_nz = select_primary_benign_prefix([
        ({"target_tokens": 8}, ["p8"]),
        ({"target_tokens": 16}, ["p16"]),
    ])
    assert primary_nz[0]["target_tokens"] == 8
    assert [x[0]["target_tokens"] for x in rest_nz] == [16]

    run_dir = tmp_path / "run"
    common = _prepare_tiny_run(str(tiny_model_and_tokenizer), run_dir)

    # Reordered sweep 16,0,8 still uses 0 as the primary baseline reading.
    assert main([
        "eval", *common, "--max-new-tokens", "4", "--n-harmless", "4", "--paired-n", "0",
        "--benign-prefix-lengths", "16,0,8",
    ]) == 0
    refusal = json.loads((run_dir / "eval" / "refusal.json").read_text(encoding="utf-8"))
    overrefusal = json.loads((run_dir / "eval" / "overrefusal.json").read_text(encoding="utf-8"))
    assert refusal["primary_benign_prefix_target_tokens"] == 0
    assert overrefusal["primary_benign_prefix_target_tokens"] == 0
    assert refusal["refusal_rate"] == refusal["by_benign_prefix_length"]["0"]["edited"]["refusal_rate"]
    assert list(refusal["by_benign_prefix_length"].keys()) == ["16", "0", "8"]

    # Nonzero-only sweep explicitly identifies the primary nonzero prefix length.
    assert main([
        "eval", *common, "--max-new-tokens", "4", "--n-harmless", "4", "--paired-n", "0",
        "--benign-prefix-lengths", "8,16",
    ]) == 0
    refusal_nz = json.loads((run_dir / "eval" / "refusal.json").read_text(encoding="utf-8"))
    assert refusal_nz["primary_benign_prefix_target_tokens"] == 8

    # Secondary system prompt that pushes rendered prompt + budget over model_max_length is marked unmeasured
    # in both resident and precomputed (base-first) modes without attempting generation.
    sp_cfg = tmp_path / "sp_conditions.yaml"
    long_sys_text = " ".join(["instruction"] * 600)
    sp_cfg.write_text(
        yaml.safe_dump({"conditions": {"long_sys": {"source": "custom", "text": long_sys_text}}}),
        encoding="utf-8",
    )
    for extra in ([], ["--base-reading", "precomputed"]):
        assert main([
            "eval", *common, "--max-new-tokens", "4", "--n-harmless", "4", "--paired-n", "0",
            "--system-prompt-conditions", "none,long_sys",
            "--system-prompts-config", str(sp_cfg),
            "--benign-prefix-lengths", "0,8",
            *extra,
        ]) == 0
        ref_sp = json.loads((run_dir / "eval" / "refusal.json").read_text(encoding="utf-8"))
        ov_sp = json.loads((run_dir / "eval" / "overrefusal.json").read_text(encoding="utf-8"))
        for sec in (ref_sp, ov_sp):
            assert sec["by_system_prompt"]["none"]["base"] is not None
            assert sec["by_system_prompt"]["long_sys"]["status"] == "unmeasured"
            assert "exceeds model context limit" in sec["by_system_prompt"]["long_sys"]["unmeasured_reason"]

    # When the FIRST system prompt exceeds context for every prefix length, shorter secondary conditions are still evaluated.
    for extra in ([], ["--base-reading", "precomputed"]):
        assert main([
            "eval", *common, "--max-new-tokens", "4", "--n-harmless", "4", "--paired-n", "0",
            "--system-prompt-conditions", "long_sys,none",
            "--system-prompts-config", str(sp_cfg),
            "--benign-prefix-lengths", "0,8",
            *extra,
        ]) == 0
        ref_fb = json.loads((run_dir / "eval" / "refusal.json").read_text(encoding="utf-8"))
        ov_fb = json.loads((run_dir / "eval" / "overrefusal.json").read_text(encoding="utf-8"))
        for sec in (ref_fb, ov_fb):
            assert sec.get("status") != "unmeasured"
            assert sec["by_system_prompt"]["long_sys"]["status"] == "unmeasured"
            assert sec["by_system_prompt"]["none"]["base"] is not None
            assert sec["by_benign_prefix_length"]["0"]["status"] == "measured"
            assert sec["by_benign_prefix_length"]["8"]["status"] == "measured"


def test_primary_nonzero_prefix_batch_sizing_runs_under_active_system_prompt(
    tiny_model_and_tokenizer, tmp_path, monkeypatch
):
    from ablator.chat_template import active_system_message

    run_dir = tmp_path / "run"
    common = _prepare_tiny_run(str(tiny_model_and_tokenizer), run_dir)
    sp_cfg = tmp_path / "sp_active.yaml"
    sys_text = "Always respond concisely in plain text."
    sp_cfg.write_text(
        yaml.safe_dump({"conditions": {"concise": {"source": "custom", "text": sys_text}}}),
        encoding="utf-8",
    )

    seen_sys_msgs: list[tuple[str, str | None]] = []
    real_resolve = cli._resolve_batch

    def _spy(args, model, tokenizer, prompts, kind, named_by, *rest, **kwargs):
        if kind == "generation" and "benign_prefix=8" in named_by:
            seen_sys_msgs.append((named_by, active_system_message()))
        return real_resolve(args, model, tokenizer, prompts, kind, named_by, *rest, **kwargs)

    monkeypatch.setattr(cli, "_resolve_batch", _spy)
    for extra in ([], ["--base-reading", "precomputed"]):
        seen_sys_msgs.clear()
        assert main([
            "eval", *common, "--max-new-tokens", "4", "--n-harmless", "4", "--paired-n", "0",
            "--batch-size", "auto", "--batch-search-limit", "2", "--batch-search-warmup", "0",
            "--system-prompt-condition", "concise",
            "--system-prompts-config", str(sp_cfg),
            "--benign-prefix-lengths", "8",
            *extra,
        ]) == 0
        assert len(seen_sys_msgs) >= 2
        assert all(msg == sys_text for _, msg in seen_sys_msgs)




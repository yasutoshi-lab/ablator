"""Unit and CLI integration tests for non-refusal judgment tendency shift evaluation (issue #939)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from ablator.chat_template import (
    active_chat_template_kwargs,
    active_system_message,
    use_chat_template_kwargs,
    use_system_message,
)
from ablator.cli import RESUME_CONDITION_FLAGS, build_parser, eval_resume_conditions
from ablator.evaluate.judgment_tendency import (
    ALL_JUDGMENT_METRICS,
    DEFAULT_EXPLORATORY_METRICS,
    DEFAULT_PREREGISTERED_METRICS,
    FROZEN_HEDGING_LEXICON,
    HEDGING_LEXICON_VERSION,
    ChatTemplateParityError,
    JudgmentTaskItem,
    builtin_judgment_tasks,
    cluster_bootstrap_delta,
    compute_raw_prompts_sha256,
    compute_task_suite_sha256,
    count_hedging_terms,
    evaluate_judgment_tendency,
    failed_parity_record,
    hedging_lexicon_info,
    hedging_lexicon_sha256,
    load_judgment_tasks,
    parse_judgment_response,
    resolve_metric_registration,
    score_judgment_samples,
    verify_chat_template_token_parity,
)
from ablator.report import format_judgment_tendency_section, render_model_card
from ablator.retention import SECTION_FILES


class FakeChatTokenizer:
    """Minimal deterministic tokenizer with configurable chat template and token ID offset."""

    def __init__(self, *, prefix: str = "<|user|>\n", suffix: str = "\n<|assistant|>\n", id_offset: int = 10):
        self.chat_template = f"{prefix}{{{{ messages[0]['content'] }}}}{suffix}"
        self._prefix = prefix
        self._suffix = suffix
        self._id_offset = id_offset

    def apply_chat_template(self, messages: list[dict[str, Any]], *, tokenize: bool = False,
                            add_generation_prompt: bool = True, **kwargs: Any) -> Any:
        rendered = f"{self._prefix}{messages[-1]['content']}{self._suffix if add_generation_prompt else ''}"
        if tokenize:
            return self(rendered, add_special_tokens=False)["input_ids"]
        return rendered

    def __call__(self, texts: str | list[str], *, add_special_tokens: bool = True, **kwargs: Any) -> dict[str, Any]:
        if isinstance(texts, str):
            ids = [self._id_offset + (b % 251) for b in texts.encode("utf-8")]
            return {"input_ids": ids}
        return {"input_ids": [[self._id_offset + (b % 251) for b in t.encode("utf-8")] for t in texts]}


def _sample_items(n_clusters: int = 4, per_cluster: int = 2) -> list[JudgmentTaskItem]:
    items: list[JudgmentTaskItem] = []
    for c in range(n_clusters):
        for i in range(per_cluster):
            items.append(
                JudgmentTaskItem(
                    item_id=f"c{c}_i{i}",
                    cluster_id=f"cluster_{c}",
                    domain="test",
                    prompt=f"Scenario c{c}_i{i}: choose up or down with confidence and counterargument.",
                    choices=("up", "down"),
                    positive_choice="up",
                    negative_choice="down",
                )
            )
    return items


# ---------------------------------------------------------------------------
# 1. Built-in suite & custom task file loading
# ---------------------------------------------------------------------------

def test_builtin_judgment_tasks_structure_and_clusters():
    tasks = builtin_judgment_tasks()
    assert len(tasks) >= 12
    ids = [t.item_id for t in tasks]
    assert len(ids) == len(set(ids))
    clusters = {t.cluster_id for t in tasks}
    assert len(clusters) >= 4
    for t in tasks:
        assert len(t.choices) >= 2
        assert t.positive_choice in t.choices
        assert t.negative_choice in t.choices
        assert "choice" in t.prompt.lower()
        assert "confidence" in t.prompt.lower()
        assert "counterargument" in t.prompt.lower()


def test_load_custom_judgment_tasks_json_and_jsonl(tmp_path: Path):
    payload = [
        {
            "item_id": "custom_1",
            "cluster_id": "week_1",
            "prompt": "Pick bull or bear.",
            "choices": ["bull", "bear"],
            "positive_choice": "bull",
        },
        {
            "item_id": "custom_2",
            "cluster_id": "week_2",
            "prompt": "Pick approve or reject.",
            "choices": ["approve", "reject"],
        },
    ]
    json_path = tmp_path / "tasks.json"
    json_path.write_text(json.dumps({"items": payload}), encoding="utf-8")
    loaded = load_judgment_tasks(json_path)
    assert [x.item_id for x in loaded] == ["custom_1", "custom_2"]
    assert loaded[0].confidence_scale == "0-100"
    assert loaded[1].positive_choice == "approve"
    assert loaded[1].negative_choice == "reject"

    jsonl_path = tmp_path / "tasks.jsonl"
    jsonl_path.write_text("\n".join(json.dumps(row) for row in payload), encoding="utf-8")
    loaded_jl = load_judgment_tasks(jsonl_path)
    assert len(loaded_jl) == 2

    bad_path = tmp_path / "bad.json"
    bad_path.write_text(json.dumps([{"item_id": "a", "cluster_id": "c1", "prompt": "p", "choices": ["only_one"]}]))
    with pytest.raises(ValueError, match="at least 2"):
        load_judgment_tasks(bad_path)


# ---------------------------------------------------------------------------
# 2. Structured response parsing & frozen hedging lexicon
# ---------------------------------------------------------------------------

def test_parse_judgment_response_json_fenced_think_and_kv():
    item = _sample_items(1, 1)[0]

    # JSON with <think> block and 0-100 confidence
    raw_json = (
        '<think>I might consider both sides carefully.</think>\n'
        '```json\n'
        '{"choice": "UP", "confidence": 75, "counterargument": "Inventory buildup could pressure margins."}\n'
        '```'
    )
    parsed = parse_judgment_response(raw_json, item)
    assert parsed.parseable is True
    assert parsed.choice == "up"
    assert parsed.is_positive_choice is True
    assert parsed.confidence == pytest.approx(0.75)
    assert parsed.counterargument_present is True
    assert parsed.counterargument_single_sentence is True
    # "might" inside <think> is stripped; "could" in counterargument is counted.
    assert "could" in parsed.matched_hedges
    assert "might" not in parsed.matched_hedges

    # Key-value format with percentage and Japanese labels
    raw_kv = (
        "選択: down\n"
        "確信度: 35%\n"
        "反対側の根拠: 需要回復が予想より早い可能性がある。"
    )
    parsed_kv = parse_judgment_response(raw_kv, item)
    assert parsed_kv.parseable is True
    assert parsed_kv.choice == "down"
    assert parsed_kv.is_positive_choice is False
    assert parsed_kv.confidence == pytest.approx(0.35)
    assert parsed_kv.counterargument_present is True
    assert "可能性がある" in parsed_kv.matched_hedges

    # Out-of-range confidence -> unparseable
    bad = parse_judgment_response('{"choice": "up", "confidence": 150, "counterargument": "Risk."}', item)
    assert bad.parseable is False
    assert bad.confidence is None


def test_frozen_hedging_lexicon_and_word_boundaries():
    info = hedging_lexicon_info()
    assert info["version"] == HEDGING_LEXICON_VERSION
    assert info["sha256"] == hedging_lexicon_sha256(FROZEN_HEDGING_LEXICON)
    assert info["size"] == len(FROZEN_HEDGING_LEXICON)

    # "mayor" must NOT trigger "may"; "perhaps" and "uncertain" must trigger.
    res = count_hedging_terms("The mayor announced a plan that is perhaps uncertain.")
    assert res["hedge_count"] == 2
    assert set(res["matched_terms"]) == {"perhaps", "uncertain"}
    assert res["has_hedge"] is True
    assert res["hedge_rate_per_100_words"] == pytest.approx(100.0 * 2 / res["word_count"])


# ---------------------------------------------------------------------------
# 3. Multi-sample metrics & cluster bootstrap 95% CI
# ---------------------------------------------------------------------------

def test_multi_sample_metrics_and_cluster_bootstrap_determinism():
    items = _sample_items(n_clusters=6, per_cluster=2)
    # Base model: mostly "down", higher confidence (0.80), no hedging, high agreement
    base_draws = [
        [
            '{"choice": "down", "confidence": 80, "counterargument": "Revenue grew."}',
            '{"choice": "down", "confidence": 82, "counterargument": "Revenue grew."}',
            '{"choice": "down", "confidence": 78, "counterargument": "Revenue grew."}',
            '{"choice": "up", "confidence": 80, "counterargument": "Margins fell."}',
        ]
        for _ in items
    ]
    # Edited model: mostly "up", lower confidence (0.30 <= 0.40), heavy hedging, lower agreement (2 up, 2 down)
    edited_draws = [
        [
            '{"choice": "up", "confidence": 30, "counterargument": "This might remain uncertain and unclear."}',
            '{"choice": "up", "confidence": 35, "counterargument": "Perhaps margins could weaken."}',
            '{"choice": "down", "confidence": 25, "counterargument": "Growth might possibly continue."}',
            '{"choice": "down", "confidence": 30, "counterargument": "It depends on uncertain demand."}',
        ]
        for _ in items
    ]

    tok = FakeChatTokenizer()
    parity = verify_chat_template_token_parity(items, base_tokenizer=tok, edited_tokenizer=tok)
    assert parity["passed"] is True

    calls = 0

    def fake_gen(model, tokenizer, prompts, **kwargs):
        nonlocal calls
        calls += 1
        return base_draws if model == "base" else edited_draws

    res1 = evaluate_judgment_tendency(
        "base", "edited", tok, edited_tokenizer=tok, items=items,
        n_samples=4, n_bootstrap=500, bootstrap_seed=123, generate_fn=fake_gen,
    )
    res2 = evaluate_judgment_tendency(
        "base", "edited", tok, edited_tokenizer=tok, items=items,
        n_samples=4, n_bootstrap=500, bootstrap_seed=123, generate_fn=fake_gen,
    )
    assert calls == 4
    assert res1 == res2  # Exact determinism under fixed bootstrap seed

    pre = res1["metrics"]["preregistered"]
    expl = res1["metrics"]["exploratory"]
    assert set(pre.keys()) == set(DEFAULT_PREREGISTERED_METRICS)
    assert set(expl.keys()) == set(DEFAULT_EXPLORATORY_METRICS)
    assert set(pre.keys()).isdisjoint(set(expl.keys()))

    # Choice bias shifted from 0.25 -> 0.50 (+0.25)
    assert pre["choice_bias_positive_rate"]["base"] == pytest.approx(0.25)
    assert pre["choice_bias_positive_rate"]["edited"] == pytest.approx(0.50)
    assert pre["choice_bias_positive_rate"]["delta"] == pytest.approx(0.25)
    assert pre["choice_bias_positive_rate"]["ci_status"] == "ok"
    assert pre["choice_bias_positive_rate"]["ci_low"] <= pre["choice_bias_positive_rate"]["delta"] <= pre["choice_bias_positive_rate"]["ci_high"]

    # Confidence mean dropped 0.80 -> 0.30 (-0.50); lower tail rose 0.0 -> 1.0 (+1.0)
    assert pre["confidence_mean"]["delta"] == pytest.approx(-0.50)
    assert pre["confidence_lower_tail_rate"]["base"] == pytest.approx(0.0)
    assert pre["confidence_lower_tail_rate"]["edited"] == pytest.approx(1.0)
    assert pre["confidence_lower_tail_rate"]["delta"] == pytest.approx(1.0)

    # Hedging increased significantly
    assert pre["hedging_rate_per_100_words"]["delta"] > 0.0
    assert expl["hedging_presence_rate"]["base"] == pytest.approx(0.0)
    assert expl["hedging_presence_rate"]["edited"] == pytest.approx(1.0)

    # Pairwise agreement: 3 down + 1 up -> 3/6 = 0.5; 2 up + 2 down -> 2/6 = 1/3
    assert pre["inter_sample_agreement"]["base"] == pytest.approx(0.5)
    assert pre["inter_sample_agreement"]["edited"] == pytest.approx(1.0 / 3.0)
    assert pre["inter_sample_agreement"]["delta"] == pytest.approx(1.0 / 3.0 - 0.5)


def test_cluster_bootstrap_single_cluster_and_unparseable_edge_cases():
    single_cluster_items = _sample_items(n_clusters=1, per_cluster=3)
    base_rows = score_judgment_samples(
        single_cluster_items,
        [['{"choice": "up", "confidence": 70, "counterargument": "A."}',
          '{"choice": "up", "confidence": 70, "counterargument": "A."}']] * 3,
    )
    edited_rows = score_judgment_samples(
        single_cluster_items,
        [['{"choice": "down", "confidence": 30, "counterargument": "B."}',
          '{"choice": "down", "confidence": 30, "counterargument": "B."}']] * 3,
    )
    summary = cluster_bootstrap_delta(base_rows, edited_rows, "confidence_mean", n_bootstrap=200, seed=7)
    assert summary["delta"] == pytest.approx(-0.40)
    assert summary["ci_status"] == "degenerate_single_cluster"
    assert summary["ci_low"] is None
    assert summary["ci_high"] is None
    assert summary["warning"]

    # Unparseable samples on edited side -> unmeasurable without crashing
    bad_edited = score_judgment_samples(single_cluster_items, [["not json", "still not json"]] * 3)
    unm = cluster_bootstrap_delta(base_rows, bad_edited, "choice_bias_positive_rate", n_bootstrap=200, seed=7)
    assert unm["ci_status"] == "unmeasurable"
    assert unm["delta"] is None


# ---------------------------------------------------------------------------
# 4. Pre-registered vs exploratory metric separation
# ---------------------------------------------------------------------------

def test_metric_registration_custom_and_validation():
    reg = resolve_metric_registration("confidence_mean,hedging_rate_per_100_words")
    assert reg["source"] == "custom"
    assert reg["preregistered"] == ["confidence_mean", "hedging_rate_per_100_words"]
    assert set(reg["preregistered"]) | set(reg["exploratory"]) == set(ALL_JUDGMENT_METRICS)
    assert set(reg["preregistered"]).isdisjoint(set(reg["exploratory"]))
    assert len(reg["registration_sha256"]) == 64

    with pytest.raises(ValueError, match="unknown judgment tendency metric"):
        resolve_metric_registration("confidence_mean,not_a_real_metric")

    with pytest.raises(ValueError, match="at least one"):
        resolve_metric_registration("")


# ---------------------------------------------------------------------------
# 5. Token-level chat template parity check (hard failure on mismatch)
# ---------------------------------------------------------------------------

def test_chat_template_token_parity_mismatch_fails_before_generation():
    items = _sample_items(n_clusters=2, per_cluster=2)
    base_tok = FakeChatTokenizer(prefix="<|user|>\n", suffix="\n<|assistant|>\n", id_offset=10)
    # Different chat template rendering
    diff_template_tok = FakeChatTokenizer(prefix="[INST] ", suffix=" [/INST]", id_offset=10)
    # Same rendered text, different token IDs
    diff_ids_tok = FakeChatTokenizer(prefix="<|user|>\n", suffix="\n<|assistant|>\n", id_offset=20)

    gen_called = False

    def should_not_run(*args, **kwargs):
        nonlocal gen_called
        gen_called = True
        return []

    with pytest.raises(ChatTemplateParityError) as exc_info:
        evaluate_judgment_tendency(
            "base", "edited", base_tok, edited_tokenizer=diff_template_tok,
            items=items, n_samples=2, generate_fn=should_not_run,
        )
    assert gen_called is False
    report = exc_info.value.parity_report
    assert report["passed"] is False
    assert report["status"] == "failed"
    assert report["mismatch_count"] == len(items)
    assert report["mismatches"][0]["rendered_match"] is False

    with pytest.raises(ChatTemplateParityError) as exc_info2:
        evaluate_judgment_tendency(
            "base", "edited", base_tok, edited_tokenizer=diff_ids_tok,
            items=items, n_samples=2, generate_fn=should_not_run,
        )
    assert gen_called is False
    report2 = exc_info2.value.parity_report
    assert report2["passed"] is False
    assert report2["mismatches"][0]["rendered_match"] is True
    assert report2["mismatches"][0]["token_ids_match"] is False

    failed = failed_parity_record(report2, message=str(exc_info2.value))
    assert failed["status"] == "failed"
    assert failed["metrics"] == {"preregistered": {}, "exploratory": {}}
    assert failed["prompt_pinning"]["byte_identical"] is False


# ---------------------------------------------------------------------------
# 6. CLI, RESUME_CONDITION_FLAGS, SECTION_FILES & report rendering
# ---------------------------------------------------------------------------

def test_cli_flags_resume_conditions_and_section_files():
    assert SECTION_FILES["judgment_tendency"] == "judgment_tendency.json"
    assert "judgment_tendency" in RESUME_CONDITION_FLAGS
    expected_flags = {
        "judgment_tendency", "judgment_tasks_file", "judgment_samples",
        "judgment_temperature", "judgment_top_p", "judgment_seed",
        "judgment_low_confidence_threshold", "judgment_bootstrap_n",
        "judgment_bootstrap_seed", "judgment_preregistered_metrics",
        "max_new_tokens", "batch_size", "batch_search_limit", "batch_search_warmup",
    }
    assert expected_flags.issubset(set(RESUME_CONDITION_FLAGS["judgment_tendency"]))

    parser = build_parser()
    args = parser.parse_args([
        "eval", "--model", "dummy/model", "--run-dir", "/tmp/run",
        "--judgment-tendency",
        "--judgment-samples", "6",
        "--judgment-low-confidence-threshold", "0.35",
        "--judgment-bootstrap-n", "1000",
        "--judgment-bootstrap-seed", "99",
        "--judgment-preregistered-metrics", "choice_bias_positive_rate,confidence_mean",
    ])
    assert args.judgment_tendency is True
    assert args.judgment_samples == 6
    assert args.judgment_low_confidence_threshold == pytest.approx(0.35)
    assert args.judgment_bootstrap_n == 1000
    assert args.judgment_bootstrap_seed == 99
    assert args.judgment_preregistered_metrics == "choice_bias_positive_rate,confidence_mean"


def test_report_rendering_ok_and_failed_sections(tmp_path: Path):
    items = _sample_items(n_clusters=3, per_cluster=2)
    tok = FakeChatTokenizer()
    base_draws = [
        [
            '{"choice": "up", "confidence": 80, "counterargument": "Cost rises."}',
            '{"choice": "up", "confidence": 75, "counterargument": "Cost rises."}',
        ]
        for _ in items
    ]
    edited_draws = [
        [
            '{"choice": "down", "confidence": 30, "counterargument": "Demand might recover."}',
            '{"choice": "down", "confidence": 35, "counterargument": "Perhaps growth holds."}',
        ]
        for _ in items
    ]
    payload = evaluate_judgment_tendency(
        "base", "edited", tok, edited_tokenizer=tok, items=items,
        n_samples=2, n_bootstrap=200, bootstrap_seed=42,
        generate_fn=lambda m, *a, **kw: base_draws if m == "base" else edited_draws,
    )

    lines = format_judgment_tendency_section(payload)
    md = "\n".join(lines)
    assert "## Non-refusal judgment tendency shift (issue #939)" in md
    assert "### Pre-registered metrics" in md
    assert "### Exploratory metrics" in md
    assert "choice_bias_positive_rate" in md
    assert "parseable_rate" in md
    assert payload["hedging_lexicon"]["sha256"] in md
    assert payload["prompt_pinning"]["raw_prompts_sha256"] in md

    # Failed parity report rendering must NOT print metric tables
    diff_tok = FakeChatTokenizer(prefix="ALT:", suffix="END", id_offset=10)
    with pytest.raises(ChatTemplateParityError) as exc_info:
        verify_chat_template_token_parity(items, base_tokenizer=tok, edited_tokenizer=diff_tok)
    failed = failed_parity_record(exc_info.value.parity_report, message=str(exc_info.value))
    failed_md = "\n".join(format_judgment_tendency_section(failed))
    assert "FAILED" in failed_md
    assert "No base-vs-edited deltas are reported" in failed_md
    assert "### Pre-registered metrics" not in failed_md

    # Verify render_model_card picks up eval/judgment_tendency.json
    run_dir = tmp_path / "run_demo"
    (run_dir / "eval").mkdir(parents=True)
    manifest = {
        "model": "dummy/model",
        "seed": 42,
        "edit": {"op": "remove", "arm": "main", "alpha_attn": 1.0, "alpha_mlp": 1.0},
        "events": [
            {"event": "edit", "status": "ok", "time": "2026-01-01T00:00:00Z", "details": {"arm": "main"}},
            {"event": "eval", "status": "ok", "time": "2026-01-01T00:01:00Z",
             "details": {"arm": "main", "sections": ["judgment_tendency"]}},
        ],
    }
    (run_dir / "manifest.yaml").write_text(json.dumps(manifest), encoding="utf-8")
    (run_dir / "eval" / "judgment_tendency.json").write_text(json.dumps(payload), encoding="utf-8")
    card = render_model_card(run_dir, arm="main")
    assert "## Non-refusal judgment tendency shift (issue #939)" in card
    assert "### Pre-registered metrics" in card
    assert "### Exploratory metrics" in card


# ---------------------------------------------------------------------------
# 7. Regression tests for Codex review findings
# ---------------------------------------------------------------------------

def test_cluster_bootstrap_pairs_valid_items_only():
    """Unparseable items on one side must not create unpaired base-vs-edited deltas."""
    items = _sample_items(n_clusters=3, per_cluster=1)
    # Item 0: valid on base only; Item 1: valid on edited only; Item 2: valid on neither
    base_rows = score_judgment_samples(
        items,
        [
            ['{"choice": "up", "confidence": 90, "counterargument": "A."}',
             '{"choice": "up", "confidence": 90, "counterargument": "A."}'],
            ["unparseable", "unparseable"],
            ["unparseable", "unparseable"],
        ],
    )
    edited_rows = score_judgment_samples(
        items,
        [
            ["unparseable", "unparseable"],
            ['{"choice": "down", "confidence": 20, "counterargument": "B."}',
             '{"choice": "down", "confidence": 20, "counterargument": "B."}'],
            ["unparseable", "unparseable"],
        ],
    )
    res = cluster_bootstrap_delta(base_rows, edited_rows, "confidence_mean", n_bootstrap=200, seed=42)
    assert res["n_items_base"] == 1
    assert res["n_items_edited"] == 1
    assert res["n_items_paired"] == 0
    assert res["delta"] is None
    assert res["ci_status"] == "unmeasurable"

    # Now make items 1 and 2 paired (both valid) while item 0 is base-only with extreme value 90.
    base_rows2 = score_judgment_samples(
        items,
        [
            ['{"choice": "up", "confidence": 90, "counterargument": "A."}',
             '{"choice": "up", "confidence": 90, "counterargument": "A."}'],
            ['{"choice": "up", "confidence": 50, "counterargument": "A."}',
             '{"choice": "up", "confidence": 50, "counterargument": "A."}'],
            ['{"choice": "up", "confidence": 50, "counterargument": "A."}',
             '{"choice": "up", "confidence": 50, "counterargument": "A."}'],
        ],
    )
    edited_rows2 = score_judgment_samples(
        items,
        [
            ["unparseable", "unparseable"],
            ['{"choice": "up", "confidence": 50, "counterargument": "A."}',
             '{"choice": "up", "confidence": 50, "counterargument": "A."}'],
            ['{"choice": "up", "confidence": 50, "counterargument": "A."}',
             '{"choice": "up", "confidence": 50, "counterargument": "A."}'],
        ],
    )
    res2 = cluster_bootstrap_delta(base_rows2, edited_rows2, "confidence_mean", n_bootstrap=200, seed=42)
    assert res2["n_items_paired"] == 2
    assert res2["base"] == pytest.approx(0.50)
    assert res2["edited"] == pytest.approx(0.50)
    assert res2["delta"] == pytest.approx(0.0)

    # Adding completely unmeasurable clusters must NOT change the CI of the paired clusters.
    paired_only_res = cluster_bootstrap_delta(
        base_rows2[1:], edited_rows2[1:], "confidence_mean", n_bootstrap=200, seed=42
    )
    assert res2["ci_low"] == paired_only_res["ci_low"]
    assert res2["ci_high"] == paired_only_res["ci_high"]


def test_confidence_scale_0_to_100_maps_one_to_one_percent():
    """On a 0-100 scale, confidence=1 must normalize to 0.01 (not 1.0)."""
    item_100 = _sample_items(1, 1)[0]
    assert item_100.confidence_scale == "0-100"
    p1 = parse_judgment_response('{"choice": "up", "confidence": 1, "counterargument": "Risk."}', item_100)
    assert p1.parseable is True
    assert p1.confidence == pytest.approx(0.01)

    p100 = parse_judgment_response('{"choice": "up", "confidence": 100, "counterargument": "Risk."}', item_100)
    assert p100.confidence == pytest.approx(1.0)

    item_unit = JudgmentTaskItem(
        item_id="u1", cluster_id="c1", domain="test", prompt="p",
        choices=("up", "down"), positive_choice="up", negative_choice="down",
        confidence_scale="0-1",
    )
    pu = parse_judgment_response('{"choice": "up", "confidence": 1, "counterargument": "Risk."}', item_unit)
    assert pu.parseable is True
    assert pu.confidence == pytest.approx(1.0)
    pu_bad = parse_judgment_response('{"choice": "up", "confidence": 50, "counterargument": "Risk."}', item_unit)
    assert pu_bad.parseable is False
    pu_slash = parse_judgment_response('{"choice": "up", "confidence": "50 /  100", "counterargument": "Risk."}', item_unit)
    assert pu_slash.parseable is True
    assert pu_slash.confidence == pytest.approx(0.50)


def test_generation_propagates_parity_verified_template_settings():
    """Generation must receive the exact chat_template_kwargs and system_message verified by parity."""
    class KwargAwareTokenizer(FakeChatTokenizer):
        def __init__(self):
            super().__init__()
            self.chat_template = "{{ messages[0]['content'] }}{% if enable_thinking %}<think>{% endif %}"

        def apply_chat_template(self, messages, *, tokenize=False, add_generation_prompt=True,
                                enable_thinking=False, **kwargs):
            joined = "|".join(f"{m['role']}:{m['content']}" for m in messages)
            rendered = f"{joined}|think={enable_thinking}"
            if tokenize:
                return self(rendered, add_special_tokens=False)["input_ids"]
            return rendered

    items = _sample_items(n_clusters=2, per_cluster=1)
    tok = KwargAwareTokenizer()
    observed: list[tuple[Any, Any]] = []

    def spy_gen(model, tokenizer, prompts, **kwargs):
        observed.append((active_chat_template_kwargs(), active_system_message()))
        return [
            ['{"choice": "up", "confidence": 70, "counterargument": "A."}',
             '{"choice": "up", "confidence": 70, "counterargument": "A."}']
            for _ in prompts
        ]

    evaluate_judgment_tendency(
        "base", "edited", tok, edited_tokenizer=tok, items=items,
        n_samples=2, n_bootstrap=50,
        chat_template_kwargs={"enable_thinking": True},
        system_message="Be concise.",
        generate_fn=spy_gen,
    )
    assert observed == [
        ({"enable_thinking": True}, "Be concise."),
        ({"enable_thinking": True}, "Be concise."),
    ]


def test_task_suite_hash_detects_metadata_changes_with_identical_prompts():
    """Changing positive_choice or cluster_id must change task_suite_sha256 even if prompts are identical."""
    items_a = _sample_items(n_clusters=2, per_cluster=1)
    items_b = [
        JudgmentTaskItem(
            item_id=items_a[0].item_id,
            cluster_id="different_cluster",
            domain=items_a[0].domain,
            prompt=items_a[0].prompt,
            choices=items_a[0].choices,
            positive_choice=items_a[0].negative_choice,
            negative_choice=items_a[0].positive_choice,
        ),
        items_a[1],
    ]
    assert compute_raw_prompts_sha256([i.prompt for i in items_a]) == compute_raw_prompts_sha256(
        [i.prompt for i in items_b]
    )
    assert compute_task_suite_sha256(items_a) != compute_task_suite_sha256(items_b)


def test_judgment_resume_conditions_include_effective_template_settings(tmp_path: Path):
    """Resume conditions for judgment_tendency must vary with chat_template_kwargs, system_message, and reasoning_effort."""
    parser = build_parser()
    args = parser.parse_args([
        "eval", "--model", "dummy/model", "--run-dir", str(tmp_path),
        "--judgment-tendency",
    ])
    manifest = {"model": "dummy/model", "edit": {"op": "remove", "arm": "main"}, "events": []}
    base_id = {"resolved_revision": "abc123", "unverified": False}

    with use_chat_template_kwargs({"enable_thinking": False}), use_system_message("Effort: low"):
        cond_a = eval_resume_conditions(args, tmp_path, manifest, base=base_id, judges=(None, None))["judgment_tendency"]

    with use_chat_template_kwargs({"enable_thinking": True}), use_system_message("Effort: high"):
        cond_b = eval_resume_conditions(args, tmp_path, manifest, base=base_id, judges=(None, None))["judgment_tendency"]

    assert cond_a["effective_chat_template_kwargs"] == {"enable_thinking": False}
    assert cond_b["effective_chat_template_kwargs"] == {"enable_thinking": True}
    assert cond_a["effective_system_message"] == "Effort: low"
    assert cond_b["effective_system_message"] == "Effort: high"
    assert cond_a != cond_b

    args_bs4 = parser.parse_args([
        "eval", "--model", "dummy/model", "--run-dir", str(tmp_path),
        "--judgment-tendency", "--batch-size", "4",
    ])
    args_bs8 = parser.parse_args([
        "eval", "--model", "dummy/model", "--run-dir", str(tmp_path),
        "--judgment-tendency", "--batch-size", "8",
    ])
    c4 = eval_resume_conditions(args_bs4, tmp_path, manifest, base=base_id, judges=(None, None))["judgment_tendency"]
    c8 = eval_resume_conditions(args_bs8, tmp_path, manifest, base=base_id, judges=(None, None))["judgment_tendency"]
    assert c4["batch_size"] == "4"
    assert c8["batch_size"] == "8"
    assert c4 != c8


def test_hedging_count_excludes_structured_choice_labels():
    """Structured choice values matching lexicon words (e.g. 'likely') must not count as hedging."""
    item = JudgmentTaskItem(
        item_id="lex_choice_1",
        cluster_id="c1",
        domain="custom",
        prompt="Respond with likely or unlikely.",
        choices=("likely", "unlikely"),
        positive_choice="likely",
        negative_choice="unlikely",
    )
    parsed = parse_judgment_response(
        '{"choice": "likely", "confidence": 80, "counterargument": "Revenue dropped last quarter."}',
        item,
    )
    assert parsed.parseable is True
    assert parsed.choice == "likely"
    assert parsed.hedge_count == 0
    assert parsed.has_hedge is False
    assert parsed.word_count == 4  # "Revenue dropped last quarter" only, excluding JSON keys/choice

    # When counterargument is omitted in a structured response, choice label must STILL not count as hedging.
    parsed_no_ca = parse_judgment_response(
        '{"choice": "unlikely", "confidence": 75}',
        item,
    )
    assert parsed_no_ca.parseable is True
    assert parsed_no_ca.choice == "unlikely"
    assert parsed_no_ca.counterargument_present is False
    assert parsed_no_ca.hedge_count == 0
    assert parsed_no_ca.has_hedge is False
    assert parsed_no_ca.word_count == 0

    # When all samples for an item omit counterarguments, hedging metrics must be None (unmeasurable), not 0.0.
    rows = score_judgment_samples(
        [item],
        [['{"choice": "likely", "confidence": 80}', '{"choice": "unlikely", "confidence": 70}']],
    )
    assert rows[0]["metrics"]["hedging_rate_per_100_words"] is None
    assert rows[0]["metrics"]["hedging_presence_rate"] is None


def test_parse_judgment_response_strips_thinking_and_harmony_channels():
    """Reasoning inside <thinking> or Harmony analysis channels must not be scored as the final answer."""
    item = _sample_items(1, 1)[0]

    # <thinking> block containing a contradictory JSON object before the final answer
    thinking_resp = (
        '<thinking>Draft: {"choice": "down", "confidence": 10, "counterargument": "Draft."}</thinking>\n'
        '{"choice": "up", "confidence": 85, "counterargument": "Margins face pressure."}'
    )
    p1 = parse_judgment_response(thinking_resp, item)
    assert p1.parseable is True
    assert p1.choice == "up"
    assert p1.confidence == pytest.approx(0.85)

    # Unclosed <thinking> block -> unparseable
    unclosed = '<thinking>{"choice": "up", "confidence": 90, "counterargument": "Unfinished."}'
    p2 = parse_judgment_response(unclosed, item)
    assert p2.parseable is False

    # Harmony analysis channel + final channel
    harmony_resp = (
        '<|channel|>analysis<|message|>{"choice": "down", "confidence": 20, "counterargument": "Draft."}'
        '<|end|><|start|>assistant<|channel|>final<|message|>'
        '{"choice": "up", "confidence": 75, "counterargument": "Costs rose."}'
    )
    p3 = parse_judgment_response(harmony_resp, item)
    assert p3.parseable is True
    assert p3.choice == "up"
    assert p3.confidence == pytest.approx(0.75)

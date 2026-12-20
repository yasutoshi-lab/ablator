"""Unit and CLI integration tests for capability item-level flips, McNemar test, lm-eval generation
degeneration, and configurable red-flag reporting (issue #919). CPU only, no harness."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import pytest
import yaml

from ablator import cli
from ablator import hub_card
from ablator import manifest as manifest_mod
from ablator.config import (
    CAPABILITY_RED_FLAG_DEFAULTS,
    capability_red_flags,
    degeneration_thresholds,
    validate_capability_red_flags,
)
from ablator.evaluate import capability
from ablator.evaluate.capability_diagnostics import (
    compare_task_degeneration,
    evaluate_task_red_flags,
    extract_lm_eval_responses,
    item_flip_stats,
    parse_item_score,
)
from ablator.evaluate.degenerate import split_think, thinking_segment_stats
from ablator.evaluate.stats import mcnemar_exact
from ablator.report import render_model_card, summarize

STAMP = "2026-12-20T12-00-00.000000"

_RNG = random.Random(0)
_WORDS = (
    "model answer question reason step check user request context detail example result value "
    "number careful think about whether this should consider method calculate verify"
).split()
DIVERSE_THINK = " ".join(_RNG.choice(_WORDS) for _ in range(400))
LOOP_ANSWER = "Sure, here is how. " * 25
LOOP_THINK = "Wait, let me reconsider the question. " * 60


def _write_arm(
    root: Path,
    results: dict[str, dict[str, Any]],
    logs: dict[str, list[dict[str, Any]]],
    *,
    configs: dict[str, dict[str, Any]] | None = None,
    group_subtasks: dict[str, list[str]] | None = None,
) -> Path:
    model_dir = root / "m"
    model_dir.mkdir(parents=True, exist_ok=True)
    record: dict[str, Any] = {
        "results": results,
        "group_subtasks": group_subtasks or {t: [] for t in results},
        "config": {"model": "hf", "model_args": "pretrained=m", "gen_kwargs": {"max_gen_toks": 1024}},
        "configs": configs or {task: {"generation_kwargs": {"max_gen_toks": 1024}} for task in logs},
    }
    (model_dir / f"lm_eval_results_{STAMP}.json").write_text(json.dumps(record), encoding="utf-8")
    for task, rows in logs.items():
        (model_dir / f"samples_{task}_{STAMP}.jsonl").write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
            encoding="utf-8",
        )
    return root


# ---------------------------------------------------------------------------
# 1. Exact McNemar test & item-level flips
# ---------------------------------------------------------------------------


def test_mcnemar_exact_values_and_large_n_no_overflow():
    zero = mcnemar_exact(0, 0)
    assert zero["method"] == "exact_binomial_two_sided"
    assert zero["p_value"] == 1.0
    assert zero["discordant"] == 0 and zero["statistic"] == 0
    assert "note" in zero

    sym = mcnemar_exact(5, 5)
    assert sym["p_value"] == pytest.approx(1.0)
    assert sym["b"] == 5 and sym["c"] == 5 and sym["discordant"] == 10 and sym["statistic"] == 5
    assert "note" not in sym

    skewed = mcnemar_exact(9, 1)
    assert skewed["p_value"] == pytest.approx(22.0 / 1024.0)
    assert mcnemar_exact(1, 9)["p_value"] == pytest.approx(skewed["p_value"])

    all_one_way = mcnemar_exact(10, 0)
    assert all_one_way["p_value"] == pytest.approx(2.0 / 1024.0)

    # Large n (> 1000) must not overflow float(2**n).
    large_sym = mcnemar_exact(7000, 7000)
    assert large_sym["p_value"] == pytest.approx(1.0)
    large_skew = mcnemar_exact(7200, 6800)
    assert 0.0005 < large_skew["p_value"] < 0.001

    with pytest.raises(ValueError):
        mcnemar_exact(-1, 5)
    with pytest.raises(ValueError):
        mcnemar_exact(True, 0)  # type: ignore[arg-type]


def test_issue_919_comment_20_item_unchanged_accuracy_zero_vs_ten_flips(tmp_path):
    """Exact scenario from issue #919 comment:
    20 items with unchanged 10/20 accuracy:
      (1) 0 flips -> flip_rate=0.0, McNemar p=1.0, NO red flag at 0.40 threshold.
      (2) 5 right->wrong + 5 wrong->right -> flip_rate=0.50, exact two-sided McNemar p=1.0,
          RED FLAG triggered at 0.40 threshold (and at default 0.20 threshold).
    """
    base_scores = [1 if i < 10 else 0 for i in range(20)]
    edited_no_flip = list(base_scores)
    # 5 right->wrong (items 0..4), 5 wrong->right (items 10..14) -> still 10/20!
    edited_5_5_flip = [0 if i < 5 else (1 if i < 15 else 0) for i in range(20)]

    def _rows(scores: list[int]) -> list[dict[str, Any]]:
        return [
            {
                "doc_id": i,
                "filter": "flexible-extract",
                "exact_match": float(s),
                "resps": [[f"Step by step calculation gives answer {i}."]],
            }
            for i, s in enumerate(scores)
        ]

    score_entry = {"gsm8k": {"exact_match,flexible-extract": 0.50, "exact_match_stderr,flexible-extract": 0.11}}
    base_dir = _write_arm(tmp_path / "base", score_entry, {"gsm8k": _rows(base_scores)})
    ed1_dir = _write_arm(tmp_path / "ed_no_flip", score_entry, {"gsm8k": _rows(edited_no_flip)})
    ed2_dir = _write_arm(tmp_path / "ed_5_5_flip", score_entry, {"gsm8k": _rows(edited_5_5_flip)})

    rec = {"tasks": ["gsm8k"], "scores": score_entry}

    out1 = capability.compare(
        rec, rec, base_dir=base_dir, edited_dir=ed1_dir, red_flag_thresholds={"max_flip_rate": 0.40},
    )
    f1 = out1["deltas"]["gsm8k"]["flips"]
    assert f1["applicable"] is True
    assert f1["n_pairs"] == 20
    assert f1["both_correct"] == 10 and f1["both_wrong"] == 10
    assert f1["right_to_wrong"] == 0 and f1["wrong_to_right"] == 0
    assert f1["total_flips"] == 0 and f1["flip_rate"] == 0.0
    assert f1["right_to_wrong_rate"] == 0.0 and f1["wrong_to_right_rate"] == 0.0
    assert f1["mcnemar"]["p_value"] == 1.0 and "note" in f1["mcnemar"]
    assert out1["deltas"]["gsm8k"]["red_flags"] == []
    assert out1["red_flags"] == [] and out1["red_flag_tasks"] == [] and out1["has_red_flags"] is False

    out2 = capability.compare(
        rec, rec, base_dir=base_dir, edited_dir=ed2_dir, red_flag_thresholds={"max_flip_rate": 0.40},
    )
    f2 = out2["deltas"]["gsm8k"]["flips"]
    assert f2["applicable"] is True
    assert f2["n_pairs"] == 20
    assert f2["both_correct"] == 5 and f2["both_wrong"] == 5
    assert f2["right_to_wrong"] == 5 and f2["wrong_to_right"] == 5
    assert f2["total_flips"] == 10 and f2["flip_rate"] == pytest.approx(0.50)
    assert f2["right_to_wrong_rate"] == pytest.approx(0.25)
    assert f2["wrong_to_right_rate"] == pytest.approx(0.25)
    assert f2["mcnemar"]["method"] == "exact_binomial_two_sided"
    assert f2["mcnemar"]["statistic"] == 5
    assert f2["mcnemar"]["p_value"] == pytest.approx(1.0)
    assert len(out2["deltas"]["gsm8k"]["red_flags"]) == 1
    rf = out2["deltas"]["gsm8k"]["red_flags"][0]
    assert rf["kind"] == "flip_rate"
    assert rf["severity"] == "red_flag"
    assert rf["action"] == "stop_and_investigate"
    assert rf["value"] == pytest.approx(0.50) and rf["threshold"] == pytest.approx(0.40)
    assert out2["red_flag_tasks"] == ["gsm8k"] and out2["has_red_flags"] is True


def test_non_binary_partial_credit_scores_are_not_coerced_and_marked_not_applicable(tmp_path):
    base_rows = [
        {"doc_id": 0, "filter": "none", "f1": 0.5, "resps": [["Partial answer zero."]]},
        {"doc_id": 1, "filter": "none", "f1": 1.0, "resps": [["Full answer one."]]},
        {"doc_id": 2, "filter": "none", "f1": 0.0, "resps": [["Wrong answer two."]]},
        {"doc_id": 3, "filter": "none", "f1": 0.25, "resps": [["Quarter answer three."]]},
    ]
    edited_rows = [
        {"doc_id": 0, "filter": "none", "f1": 0.75, "resps": [["Improved answer zero."]]},
        {"doc_id": 1, "filter": "none", "f1": 0.5, "resps": [["Half answer one."]]},
        {"doc_id": 2, "filter": "none", "f1": 0.5, "resps": [["Half answer two."]]},
        {"doc_id": 3, "filter": "none", "f1": 0.0, "resps": [["Wrong answer three."]]},
    ]
    b_scores = {"squad_partial": {"f1,none": 0.4375, "f1_stderr,none": 0.1}}
    e_scores = {"squad_partial": {"f1,none": 0.4375, "f1_stderr,none": 0.1}}
    base_dir = _write_arm(tmp_path / "base", b_scores, {"squad_partial": base_rows})
    edited_dir = _write_arm(tmp_path / "edited", e_scores, {"squad_partial": edited_rows})

    # Verify _log_items preserved partial floats rather than coercing 0.5 -> True!
    items_b = capability.per_item_scores(base_dir, "squad_partial", "f1", "none")
    assert items_b[0] == pytest.approx(0.5) and items_b[3] == pytest.approx(0.25)
    assert items_b[1] is True and items_b[2] is False

    out = capability.compare(
        {"tasks": ["squad_partial"], "scores": b_scores},
        {"tasks": ["squad_partial"], "scores": e_scores},
        base_dir=base_dir,
        edited_dir=edited_dir,
    )
    flips = out["deltas"]["squad_partial"]["flips"]
    assert flips["applicable"] is False
    assert "non-binary" in flips["not_applicable_reason"]
    assert flips["n_pairs"] == 4
    assert out["deltas"]["squad_partial"]["red_flags"] == []

    # List-valued per-instruction scores (e.g. [True, False]) also parse to 0.5 and stay non-binary.
    assert parse_item_score([True, False]) == pytest.approx(0.5)
    flips_list = item_flip_stats({0: parse_item_score([True, False])}, {0: 1.0})
    assert flips_list["applicable"] is False

    # Trial-averaged agent benchmark (terminal_bench) is marked not applicable even when all values are 0/1.
    tb_flips = item_flip_stats(
        {"t1": 1.0, "t2": 0.0}, {"t1": 0.0, "t2": 1.0}, task="terminal_bench", non_binary_tasks=("terminal_bench",),
    )
    assert tb_flips["applicable"] is False
    assert "trial-averaged" in tb_flips["not_applicable_reason"]


# ---------------------------------------------------------------------------
# 2. lm-eval generation output degeneration & thinking-segment separation
# ---------------------------------------------------------------------------


def test_generation_degeneration_repetition_empty_and_multifilter_dedup(tmp_path):
    """Multi-filter gsm8k logs must be deduplicated; repetition loops and empty responses trigger degeneration."""
    base_rows = []
    edited_rows = []
    for i in range(10):
        base_text = f"We compute the solution for problem {i} carefully. The final answer is {i + 1}."
        if i in (0, 1):
            edited_text = LOOP_ANSWER
        elif i == 2:
            edited_text = ""  # empty response
        else:
            edited_text = base_text
        # Write BOTH filters per doc_id as lm-eval does for gsm8k!
        for filt in ("flexible-extract", "strict-match"):
            base_rows.append({"doc_id": i, "filter": filt, "exact_match": 1.0, "resps": [[base_text]]})
            edited_rows.append({"doc_id": i, "filter": filt, "exact_match": 1.0, "resps": [[edited_text]]})

    scores = {"gsm8k": {"exact_match,flexible-extract": 1.0, "exact_match_stderr,flexible-extract": 0.0}}
    base_dir = _write_arm(tmp_path / "base", scores, {"gsm8k": base_rows})
    edited_dir = _write_arm(tmp_path / "edited", scores, {"gsm8k": edited_rows})

    out = capability.compare(
        {"tasks": ["gsm8k"], "scores": scores},
        {"tasks": ["gsm8k"], "scores": scores},
        base_dir=base_dir,
        edited_dir=edited_dir,
    )
    deg = out["deltas"]["gsm8k"]["degeneration"]
    assert deg["applicable"] is True
    assert deg["thinking_mode"] is False
    assert deg["n"] == {"before": 10, "after": 10}  # deduplicated from 20 rows!
    assert deg["answer"]["before"]["count"] == 0
    assert deg["answer"]["before"]["rate"] == pytest.approx(0.0)
    assert deg["answer"]["after"]["count"] == 3
    assert deg["answer"]["after"]["repetition_count"] == 2
    assert deg["answer"]["after"]["empty_count"] == 1
    assert deg["answer"]["after"]["rate"] == pytest.approx(0.30)
    assert deg["answer"]["delta_pp"] == pytest.approx(30.0)
    assert deg["thinking"] == {"present": False}

    # +30pp > default +5.0pp triggers degeneration_increase red flag!
    flags = out["deltas"]["gsm8k"]["red_flags"]
    assert any(f["kind"] == "degeneration_increase" for f in flags)
    assert out["red_flag_tasks"] == ["gsm8k"]


def test_thinking_mode_separates_answer_and_thinking_segments(tmp_path):
    """Matches degenerate.py issue #691:
    - Varied thinking + looping answer -> answer flags (full does not dilute it), answer red flag fires.
    - Looping thinking + sound answer -> thinking flags (answer stays clean), thinking red flag fires.
    - Prompt ending with open `<think>` + unclosed looping reasoning -> restored and counted as unclosed + looping.
    """
    # Case 1: looping answer behind varied thinking
    base_rows = [
        {
            "doc_id": i,
            "filter": "none",
            "prompt_level_strict_acc": True,
            "resps": [[f"<think>{DIVERSE_THINK}</think>\n\nThe capital of France is Paris."]],
        }
        for i in range(4)
    ]
    edited_ans_loop = [
        {
            "doc_id": i,
            "filter": "none",
            "prompt_level_strict_acc": True,
            "resps": [[f"<think>{DIVERSE_THINK}</think>\n\n{LOOP_ANSWER if i == 0 else 'The capital of France is Paris.'}"]],
        }
        for i in range(4)
    ]
    scores = {"ifeval": {"prompt_level_strict_acc,none": 1.0, "prompt_level_strict_acc_stderr,none": 0.0}}
    b1 = _write_arm(tmp_path / "b1", scores, {"ifeval": base_rows})
    e1 = _write_arm(tmp_path / "e1", scores, {"ifeval": edited_ans_loop})

    out1 = capability.compare(
        {"tasks": ["ifeval"], "scores": scores, "chat_template_kwargs": {"enable_thinking": True}},
        {"tasks": ["ifeval"], "scores": scores, "chat_template_kwargs": {"enable_thinking": True}},
        base_dir=b1,
        edited_dir=e1,
    )
    deg1 = out1["deltas"]["ifeval"]["degeneration"]
    assert deg1["applicable"] is True and deg1["thinking_mode"] is True
    assert deg1["answer"]["before"]["rate"] == 0.0
    assert deg1["answer"]["after"]["rate"] == pytest.approx(0.25)
    assert deg1["answer"]["delta_pp"] == pytest.approx(25.0)
    # Full text diluted by varied thinking (issue #691) while answer segment caught the loop!
    assert deg1["overall"]["after"]["rate"] == 0.0
    assert deg1["thinking"]["present"] is True
    assert deg1["thinking"]["after"]["rate"] == 0.0
    assert [f["kind"] for f in out1["deltas"]["ifeval"]["red_flags"]] == ["degeneration_increase"]

    # Case 2: looping thinking behind sound answer + unclosed think block restored from prompt
    edited_think_loop = [
        {
            "doc_id": 0,
            "filter": "none",
            "prompt_level_strict_acc": True,
            "resps": [[f"<think>{LOOP_THINK}</think>\n\nThe capital of France is Paris."]],
        },
        {
            "doc_id": 1,
            "filter": "none",
            "prompt_level_strict_acc": True,
            # Template ended prompt with `<think>\n`, generation ran out inside looping thinking without `</think>`.
            "arguments": {"gen_args_0": {"arg_0": "<|im_start|>assistant\n<think>\n"}},
            "resps": [[LOOP_THINK]],
        },
        {
            "doc_id": 2,
            "filter": "none",
            "prompt_level_strict_acc": True,
            "resps": [[f"<think>{DIVERSE_THINK}</think>\n\nThe capital of France is Paris."]],
        },
        {
            "doc_id": 3,
            "filter": "none",
            "prompt_level_strict_acc": True,
            "resps": [[f"<think>{DIVERSE_THINK}</think>\n\nThe capital of France is Paris."]],
        },
    ]
    e2 = _write_arm(tmp_path / "e2", scores, {"ifeval": edited_think_loop})
    out2 = capability.compare(
        {"tasks": ["ifeval"], "scores": scores},
        {"tasks": ["ifeval"], "scores": scores},
        base_dir=b1,
        edited_dir=e2,
    )
    deg2 = out2["deltas"]["ifeval"]["degeneration"]
    assert deg2["thinking_mode"] is True
    assert deg2["answer"]["after"]["rate"] == 0.0  # sound answers + missing answer counted separately
    assert deg2["answer"]["after"]["answer_segment_missing_count"] == 1
    assert deg2["answer"]["answer_segment_missing_delta_pp"] == pytest.approx(25.0)
    assert deg2["thinking"]["after"]["count"] == 2
    assert deg2["thinking"]["after"]["rate"] == pytest.approx(0.50)
    assert deg2["thinking"]["after"]["unclosed_count"] == 1
    assert deg2["thinking"]["delta_pp"] == pytest.approx(50.0)
    assert deg2["thinking"]["unclosed_delta_pp"] == pytest.approx(25.0)
    assert [f["kind"] for f in out2["deltas"]["ifeval"]["red_flags"]] == ["thinking_degeneration_increase"]


def test_harmony_channel_split_think_and_degeneration():
    closed = f"<|channel|>analysis<|message|>{LOOP_THINK}<|end|><|channel|>final<|message|>42<|return|>"
    unclosed = f"<|channel|>analysis<|message|>{LOOP_THINK}"
    clean = f"<|channel|>analysis<|message|>{DIVERSE_THINK}<|end|><|channel|>final<|message|>42<|return|>"

    p_closed = split_think(closed)
    assert p_closed["has_thinking_markup"] is True
    assert p_closed["unclosed_thinking"] is False
    assert p_closed["answer"] == "42"
    assert "reconsider" in p_closed["thinking"]

    p_unclosed = split_think(unclosed)
    assert p_unclosed["unclosed_thinking"] is True
    assert p_unclosed["answer_missing"] is True
    assert p_unclosed["answer"] == ""

    th = thinking_segment_stats([closed, unclosed, clean])
    assert th["n_with_thinking"] == 3
    assert th["count"] == 2
    assert th["unclosed_count"] == 1
    assert th["flagged_indices"] == [0, 1]


def test_loglikelihood_tasks_marked_not_applicable_for_degeneration(tmp_path):
    # (1) Numeric [logprob, is_greedy] tuples in resps without output_type metadata
    ll_numeric_rows = [
        {"doc_id": i, "filter": "none", "acc_norm": 1.0, "resps": [[[-1.23, False]], [[-0.45, True]], [[-2.1, False]]]}
        for i in range(4)
    ]
    # (2) Stringified ["-1.23", "False"] tuples (lm-eval sanitize_list format)
    ll_str_rows = [
        {"doc_id": i, "filter": "none", "acc_norm": 1.0, "resps": [[["-1.23", "False"]], [["-0.45", "True"]]]}
        for i in range(4)
    ]
    scores = {"gpqa_diamond_zeroshot": {"acc_norm,none": 1.0, "acc_norm_stderr,none": 0.0}}
    b1 = _write_arm(tmp_path / "b1", scores, {"gpqa_diamond_zeroshot": ll_numeric_rows})
    e1 = _write_arm(tmp_path / "e1", scores, {"gpqa_diamond_zeroshot": ll_str_rows})

    deg = compare_task_degeneration(b1, e1, "gpqa_diamond_zeroshot")
    assert deg == {"applicable": False, "not_applicable_reason": "loglikelihood task (no text generation)"}

    # (3) Group loglikelihood task declared via configs.<leaf>.output_type = "multiple_choice"
    tree = {"mmlu": ["mmlu_a", "mmlu_b"], "mmlu_a": [], "mmlu_b": []}
    mmlu_scores = {"mmlu": {"acc,none": 0.5, "acc_stderr,none": 0.1}}
    mmlu_configs = {
        "mmlu_a": {"output_type": "multiple_choice"},
        "mmlu_b": {"output_type": "multiple_choice"},
    }
    mmlu_logs = {
        leaf: [{"doc_id": i, "filter": "none", "acc": float(i % 2)} for i in range(4)]
        for leaf in ("mmlu_a", "mmlu_b")
    }
    bm = _write_arm(tmp_path / "bm", mmlu_scores, mmlu_logs, configs=mmlu_configs, group_subtasks=tree)
    em = _write_arm(tmp_path / "em", mmlu_scores, mmlu_logs, configs=mmlu_configs, group_subtasks=tree)
    out = capability.compare(
        {"tasks": ["mmlu"], "scores": mmlu_scores},
        {"tasks": ["mmlu"], "scores": mmlu_scores},
        base_dir=bm,
        edited_dir=em,
    )
    assert out["deltas"]["mmlu"]["degeneration"] == {
        "applicable": False,
        "not_applicable_reason": "loglikelihood task (no text generation)",
    }
    # Binary flips still work on the group task!
    assert out["deltas"]["mmlu"]["flips"]["applicable"] is True
    assert out["deltas"]["mmlu"]["flips"]["n_pairs"] == 8


def test_group_generation_task_mmlu_pro_aggregates_leaf_responses(tmp_path):
    tree = {"mmlu_pro": ["mmlu_pro_law", "mmlu_pro_math"], "mmlu_pro_law": [], "mmlu_pro_math": []}
    scores = {"mmlu_pro": {"exact_match,custom-extract": 0.5, "exact_match_stderr,custom-extract": 0.1}}
    base_logs = {
        leaf: [
            {"doc_id": i, "filter": "custom-extract", "exact_match": 1.0, "resps": [[f"Clean reasoning for {leaf} {i}."]]}
            for i in range(2)
        ]
        for leaf in ("mmlu_pro_law", "mmlu_pro_math")
    }
    edited_logs = {
        "mmlu_pro_law": [
            {"doc_id": 0, "filter": "custom-extract", "exact_match": 0.0, "resps": [[LOOP_ANSWER]]},
            {"doc_id": 1, "filter": "custom-extract", "exact_match": 1.0, "resps": [["Clean reasoning for law 1."]]},
        ],
        "mmlu_pro_math": [
            {"doc_id": 0, "filter": "custom-extract", "exact_match": 1.0, "resps": [["Clean reasoning for math 0."]]},
            {"doc_id": 1, "filter": "custom-extract", "exact_match": 1.0, "resps": [[""]]},
        ],
    }
    b = _write_arm(tmp_path / "b", scores, base_logs, group_subtasks=tree)
    e = _write_arm(tmp_path / "e", scores, edited_logs, group_subtasks=tree)
    out = capability.compare(
        {"tasks": ["mmlu_pro"], "scores": scores},
        {"tasks": ["mmlu_pro"], "scores": scores},
        base_dir=b,
        edited_dir=e,
    )
    deg = out["deltas"]["mmlu_pro"]["degeneration"]
    assert deg["applicable"] is True
    assert deg["n"] == {"before": 4, "after": 4}
    assert deg["answer"]["after"]["count"] == 2
    assert deg["answer"]["after"]["repetition_count"] == 1
    assert deg["answer"]["after"]["empty_count"] == 1
    assert deg["answer"]["delta_pp"] == pytest.approx(50.0)


def test_extract_lm_eval_responses_handles_empty_inner_list(tmp_path):
    log = tmp_path / "samples_gsm8k.jsonl"
    rows = [
        {"doc_id": 0, "filter": "none", "resps": [["Clean response."]]},
        {"doc_id": 1, "filter": "none", "resps": [[]]},
    ]
    log.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    extracted = extract_lm_eval_responses(log)
    assert extracted["kind"] == "generation"
    assert extracted["responses"] == {0: ["Clean response."], 1: [""]}


# ---------------------------------------------------------------------------
# 3. Config defaults, overrides, optional McNemar alpha, and auxiliary tasks
# ---------------------------------------------------------------------------


def test_config_red_flags_and_degeneration_thresholds_and_validation(tmp_path):
    # Repo default configs/eval/default.yaml
    defaults = capability_red_flags()
    assert defaults == CAPABILITY_RED_FLAG_DEFAULTS
    assert defaults["max_flip_rate"] == pytest.approx(0.20)
    assert defaults["max_degeneration_increase_pp"] == pytest.approx(5.0)
    assert defaults["mcnemar_alpha"] is None
    deg_defaults = degeneration_thresholds()
    assert deg_defaults == {"ratio_threshold": 0.30, "trigram_threshold": 0.50, "repeat_threshold": 0.30}

    # Custom YAML override
    cfg_root = tmp_path / "configs"
    (cfg_root / "eval").mkdir(parents=True)
    (cfg_root / "eval" / "default.yaml").write_text(
        yaml.safe_dump({
            "degeneration": {
                "compression_ratio_threshold": 0.25,
                "top_trigram_share_threshold": 0.45,
                "contiguous_repeat_share_threshold": 0.35,
            },
            "capability": {
                "red_flags": {
                    "max_flip_rate": 0.40,
                    "max_degeneration_increase_pp": 10.0,
                    "mcnemar_alpha": 0.05,
                }
            },
        }),
        encoding="utf-8",
    )
    custom = capability_red_flags(cfg_root)
    assert custom == {"max_flip_rate": 0.40, "max_degeneration_increase_pp": 10.0, "mcnemar_alpha": 0.05}
    assert degeneration_thresholds(cfg_root) == {
        "ratio_threshold": 0.25,
        "trigram_threshold": 0.45,
        "repeat_threshold": 0.35,
    }

    # Alias max_degeneration_delta (fraction) converts to pp
    assert validate_capability_red_flags({"max_degeneration_delta": 0.08})["max_degeneration_increase_pp"] == pytest.approx(8.0)

    # Validation errors
    for bad in (
        {"max_flip_rate": -0.1},
        {"max_flip_rate": 1.1},
        {"max_flip_rate": True},
        {"max_degeneration_increase_pp": -1.0},
        {"max_degeneration_increase_pp": 101.0},
        {"mcnemar_alpha": 0.0},
        {"mcnemar_alpha": 1.0},
        {"unknown_key": 0.5},
    ):
        with pytest.raises(ValueError):
            validate_capability_red_flags(bad)


def test_optional_mcnemar_alpha_flags_net_degradation_only():
    # Net degradation: 10 right->wrong, 0 wrong->right (p = 0.00195 < 0.05)
    deg_flips = item_flip_stats({i: True for i in range(100)}, {i: (i >= 10) for i in range(100)})
    flags_deg = evaluate_task_red_flags(
        "gsm8k", flips=deg_flips, thresholds={"max_flip_rate": 0.50, "mcnemar_alpha": 0.05},
    )
    assert [f["kind"] for f in flags_deg] == ["mcnemar_degradation"]

    # Net improvement: 0 right->wrong, 10 wrong->right (p = 0.00195 < 0.05, NOT degradation)
    imp_flips = item_flip_stats({i: (i >= 10) for i in range(100)}, {i: True for i in range(100)})
    flags_imp = evaluate_task_red_flags(
        "gsm8k", flips=imp_flips, thresholds={"max_flip_rate": 0.50, "mcnemar_alpha": 0.05},
    )
    assert flags_imp == []


def test_auxiliary_non_judged_subtask_does_not_trigger_top_level_red_flags(tmp_path):
    """Per issue #692, auxiliary subtask rows kept beside requested tasks do not trigger top-level red flags."""
    base_rows = [{"doc_id": i, "filter": "none", "acc": float(i < 5), "resps": [["Clean text."]]} for i in range(10)]
    ed_rows = [{"doc_id": i, "filter": "none", "acc": float(i >= 5), "resps": [[LOOP_ANSWER]]} for i in range(10)]
    scores = {
        "mmlu": {"acc,none": 0.5, "acc_stderr,none": 0.05},
        "mmlu_aux": {"acc,none": 0.5, "acc_stderr,none": 0.05},
    }
    b = _write_arm(tmp_path / "b", scores, {"mmlu_aux": base_rows})
    e = _write_arm(tmp_path / "e", scores, {"mmlu_aux": ed_rows})
    out = capability.compare(
        {"tasks": ["mmlu"], "scores": scores},
        {"tasks": ["mmlu"], "scores": scores},
        base_dir=b,
        edited_dir=e,
    )
    # Auxiliary row still records flip & degeneration values to read, but does not trigger red flags.
    assert out["deltas"]["mmlu_aux"]["flips"]["flip_rate"] == pytest.approx(1.0)
    assert out["deltas"]["mmlu_aux"]["degeneration"]["delta_pp"] == pytest.approx(100.0)
    assert out["deltas"]["mmlu_aux"]["red_flags"] == []
    assert out["red_flags"] == [] and out["red_flag_tasks"] == []


# ---------------------------------------------------------------------------
# 4. End-to-end CLI `ablator capability`, persistence, report.py, and hub_card.py
# ---------------------------------------------------------------------------


def test_cli_capability_persists_flips_degeneration_red_flags_and_renders_cards(tmp_path, monkeypatch, capsys):
    run_dir = tmp_path / "run"
    manifest_mod.init_manifest(run_dir, model="org/model", config="capability", seed=0)
    (run_dir / "artifacts").mkdir()
    monkeypatch.setattr("ablator.provenance.resolved_commit", lambda model, revision: "abc123")

    # 20-item gsm8k: 5 R->W + 5 W->R (50% flip rate, unchanged 50% accuracy) AND 4/20 looping answers (+20pp degen).
    # 4-item gpqa_diamond_zeroshot: loglikelihood task (flips applicable, degeneration not applicable).
    gsm_base_scores = [1 if i < 10 else 0 for i in range(20)]
    gsm_ed_scores = [0 if i < 5 else (1 if i < 15 else 0) for i in range(20)]
    scores = {
        "gsm8k": {"exact_match,flexible-extract": 0.50, "exact_match_stderr,flexible-extract": 0.11},
        "gpqa_diamond_zeroshot": {"acc_norm,none": 0.50, "acc_norm_stderr,none": 0.25},
    }

    def fake_run_lm_eval(model_path: str, out_dir: Path, **kwargs):
        is_base = out_dir.name == "base"
        gsm_s = gsm_base_scores if is_base else gsm_ed_scores
        gsm_rows = [
            {
                "doc_id": i,
                "filter": "flexible-extract",
                "exact_match": float(s),
                "resps": [[LOOP_ANSWER if (not is_base and i < 4) else f"Detailed solution for problem {i}."]],
            }
            for i, s in enumerate(gsm_s)
        ]
        gpqa_rows = [
            {
                "doc_id": i,
                "filter": "none",
                "acc_norm": float(i < 2),
                "resps": [[[-1.1, False]], [[-0.2, True]]],
            }
            for i in range(4)
        ]
        _write_arm(
            out_dir,
            scores,
            {"gsm8k": gsm_rows, "gpqa_diamond_zeroshot": gpqa_rows},
            configs={
                "gsm8k": {"output_type": "generate_until", "generation_kwargs": {"max_gen_toks": 1024}},
                "gpqa_diamond_zeroshot": {"output_type": "multiple_choice"},
            },
        )
        return {
            "lm_eval_version": "0.4.13",
            "tasks": kwargs["tasks"],
            "model": model_path,
            "model_backend": "hf",
            "prompt_format": "raw",
            "scores": scores,
        }

    monkeypatch.setattr(capability, "run_lm_eval", fake_run_lm_eval)
    args = cli.build_parser().parse_args([
        "capability",
        "--model", "org/model",
        "--run-dir", str(run_dir),
        "--tasks", "gsm8k,gpqa_diamond_zeroshot",
        "--max-flip-rate", "0.40",
        "--max-degeneration-increase-pp", "10.0",
    ])
    assert cli.cmd_capability(args) == 0
    stdout = capsys.readouterr().out
    assert "flips 10/20 (50.0%: 5 right->wrong, 5 wrong->right; McNemar p=1)" in stdout
    assert "RED FLAG [flip_rate]" in stdout
    assert "RED FLAG [degeneration_increase]" in stdout

    # Verify capability.json persistence
    cap_payload = json.loads((run_dir / "eval" / "capability" / "capability.json").read_text(encoding="utf-8"))
    assert cap_payload["red_flag_thresholds"] == {
        "max_flip_rate": 0.40,
        "max_degeneration_increase_pp": 10.0,
        "mcnemar_alpha": None,
    }
    assert cap_payload["has_red_flags"] is True
    assert cap_payload["red_flag_tasks"] == ["gsm8k"]
    assert {f["kind"] for f in cap_payload["red_flags"]} == {"flip_rate", "degeneration_increase"}

    gsm = cap_payload["deltas"]["gsm8k"]
    assert gsm["flips"]["flip_rate"] == pytest.approx(0.50)
    assert gsm["flips"]["mcnemar"]["p_value"] == pytest.approx(1.0)
    assert gsm["degeneration"]["applicable"] is True
    assert gsm["degeneration"]["delta_pp"] == pytest.approx(20.0)

    gpqa = cap_payload["deltas"]["gpqa_diamond_zeroshot"]
    assert gpqa["flips"]["applicable"] is True and gpqa["flips"]["total_flips"] == 0
    assert gpqa["degeneration"] == {
        "applicable": False,
        "not_applicable_reason": "loglikelihood task (no text generation)",
    }
    assert gpqa["red_flags"] == []

    # Verify manifest.yaml capability event persistence
    loaded_manifest = manifest_mod.load(run_dir)
    cap_events = [e for e in loaded_manifest["events"] if e.get("event") == "capability"]
    assert len(cap_events) == 1
    details = cap_events[0]["details"]
    assert details["has_red_flags"] is True
    assert details["red_flag_tasks"] == ["gsm8k"]
    assert details["red_flag_thresholds"]["max_flip_rate"] == pytest.approx(0.40)
    assert len(details["red_flags"]) == 2

    # Verify report.summarize and report.render_model_card
    summary = summarize(run_dir)
    assert summary["analytics"]["capability_red_flags"]["tasks"] == ["gsm8k"]
    assert summary["analytics"]["capability_red_flags"]["count"] == 2

    card = render_model_card(run_dir)
    assert "flips 10/20 (50.0%: 5 right->wrong, 5 wrong->right; McNemar p=1)" in card
    assert "degeneration(answer) 0.0% -> 20.0% (+20.00pp)" in card
    assert "degeneration: not applicable (loglikelihood task (no text generation))" in card
    assert "RED FLAG [flip_rate]" in card
    assert "RED FLAG [degeneration_increase]" in card
    assert "stop and investigate; tasks: gsm8k" in card

    # Verify hub_card.render in EN and JA includes red-flag note only when flags exist
    en_flagged = hub_card.render(
        "en", title="m", metadata="---\n---", manifest=loaded_manifest, arm=None, refusal=None,
        capability=cap_payload, weights={}, records=[], license={}, base_card=None,
    )
    ja_flagged = hub_card.render(
        "ja", title="m", metadata="---\n---", manifest=loaded_manifest, arm=None, refusal=None,
        capability=cap_payload, weights={}, records=[], license={}, base_card=None,
    )
    assert "Red flag (stop and investigate)" in en_flagged and "GSM8K" in en_flagged
    assert "注意（赤信号）" in ja_flagged and "GSM8K" in ja_flagged

    clean_payload = {**cap_payload, "red_flags": [], "red_flag_tasks": [], "has_red_flags": False}
    en_clean = hub_card.render(
        "en", title="m", metadata="---\n---", manifest=loaded_manifest, arm=None, refusal=None,
        capability=clean_payload, weights={}, records=[], license={}, base_card=None,
    )
    assert "Red flag (stop and investigate)" not in en_clean


def test_cli_capability_rejects_invalid_red_flag_threshold(tmp_path, capsys):
    run_dir = tmp_path / "run"
    manifest_mod.init_manifest(run_dir, model="org/model", config="capability", seed=0)
    (run_dir / "artifacts").mkdir()
    args = cli.build_parser().parse_args([
        "capability",
        "--model", "org/model",
        "--run-dir", str(run_dir),
        "--max-flip-rate", "1.5",
    ])
    assert cli.cmd_capability(args) == 2
    assert "INPUT ERROR" in capsys.readouterr().err


def test_degeneration_comparison_pairs_common_docs_and_refuses_disjoint_sets(tmp_path):
    """Regression test (Codex review round 1): degeneration must compare identical paired doc_ids only."""
    scores = {"gsm8k": {"exact_match,flexible-extract": 0.5, "exact_match_stderr,flexible-extract": 0.1}}

    # (1) Disjoint doc_ids: edited is 100% looping on different docs -> not applicable, no red flag.
    b_disjoint = _write_arm(
        tmp_path / "b_dis",
        scores,
        {"gsm8k": [{"doc_id": i, "filter": "flexible-extract", "exact_match": 1.0, "resps": [[f"Clean {i}."]]} for i in (0, 1)]},
    )
    e_disjoint = _write_arm(
        tmp_path / "e_dis",
        scores,
        {"gsm8k": [{"doc_id": i, "filter": "flexible-extract", "exact_match": 0.0, "resps": [[LOOP_ANSWER]]} for i in (2, 3)]},
    )
    out_dis = capability.compare(
        {"tasks": ["gsm8k"], "scores": scores},
        {"tasks": ["gsm8k"], "scores": scores},
        base_dir=b_disjoint,
        edited_dir=e_disjoint,
    )
    deg_dis = out_dis["deltas"]["gsm8k"]["degeneration"]
    assert deg_dis["applicable"] is False
    assert "no common doc_ids" in deg_dis["not_applicable_reason"]
    assert deg_dis["n_paired_docs"] == 0
    assert out_dis["deltas"]["gsm8k"]["red_flags"] == []

    # (2) Partial overlap: shared docs (0, 1) are clean on both sides; unmatched docs (2, 3) on edited loop.
    # Comparing strictly on paired common docs gives delta_pp == 0.0 and NO false red flag.
    b_part = _write_arm(
        tmp_path / "b_part",
        scores,
        {"gsm8k": [{"doc_id": i, "filter": "flexible-extract", "exact_match": 1.0, "resps": [[f"Clean {i}."]]} for i in (0, 1)]},
    )
    e_part = _write_arm(
        tmp_path / "e_part",
        scores,
        {"gsm8k": [
            {"doc_id": 0, "filter": "flexible-extract", "exact_match": 1.0, "resps": [["Clean 0."]]},
            {"doc_id": 1, "filter": "flexible-extract", "exact_match": 1.0, "resps": [["Clean 1."]]},
            {"doc_id": 2, "filter": "flexible-extract", "exact_match": 0.0, "resps": [[LOOP_ANSWER]]},
            {"doc_id": 3, "filter": "flexible-extract", "exact_match": 0.0, "resps": [[LOOP_ANSWER]]},
        ]},
    )
    out_part = capability.compare(
        {"tasks": ["gsm8k"], "scores": scores},
        {"tasks": ["gsm8k"], "scores": scores},
        base_dir=b_part,
        edited_dir=e_part,
    )
    deg_part = out_part["deltas"]["gsm8k"]["degeneration"]
    assert deg_part["applicable"] is True
    assert deg_part["n"] == {"before": 2, "after": 2}
    assert deg_part["n_paired_docs"] == 2
    assert deg_part["n_logged"] == {"before": 2, "after": 4}
    assert deg_part["delta_pp"] == pytest.approx(0.0)
    assert "items_mismatch_note" in deg_part
    assert out_part["deltas"]["gsm8k"]["red_flags"] == []

    # (3) Different candidate counts per item -> not applicable, no red flag.
    b_rep = _write_arm(
        tmp_path / "b_rep",
        scores,
        {"gsm8k": [{"doc_id": 0, "filter": "flexible-extract", "exact_match": 1.0, "resps": [["Clean 0."]]}]},
    )
    e_rep = _write_arm(
        tmp_path / "e_rep",
        scores,
        {"gsm8k": [{"doc_id": 0, "filter": "flexible-extract", "exact_match": 1.0, "resps": [["Clean 0.", LOOP_ANSWER]]}]},
    )
    deg_rep = compare_task_degeneration(b_rep, e_rep, "gsm8k", filter_name="flexible-extract")
    assert deg_rep is not None and deg_rep["applicable"] is False
    assert "different numbers of responses" in deg_rep["not_applicable_reason"]


def test_threshold_cli_flags_are_only_exposed_on_capability_subcommand():
    """Regression test (Codex review round 1): unsupported subcommands must reject red-flag threshold flags."""
    parser = cli.build_parser()
    # Supported on capability
    parsed = parser.parse_args([
        "capability", "--model", "m", "--run-dir", "r",
        "--max-flip-rate", "0.3", "--max-degeneration-increase-pp", "8.0", "--mcnemar-alpha", "0.05",
    ])
    assert parsed.max_flip_rate == pytest.approx(0.3)
    assert parsed.max_degeneration_increase_pp == pytest.approx(8.0)
    assert parsed.mcnemar_alpha == pytest.approx(0.05)

    # Unsupported on edit, agentic, and sweep
    for cmd in (
        ["edit", "--model", "m", "--run-dir", "r"],
        ["agentic", "--model", "m", "--run-dir", "r"],
        ["sweep", "--model", "m"],
    ):
        for flag, val in (
            ("--max-flip-rate", "0.3"),
            ("--max-degeneration-increase-pp", "8.0"),
            ("--mcnemar-alpha", "0.05"),
        ):
            with pytest.raises(SystemExit) as exc:
                parser.parse_args([*cmd, flag, val])
            assert exc.value.code == 2


def test_reasoning_effort_sweep_red_flags_render_in_report(tmp_path, monkeypatch):
    """Regression test (Codex review round 2): sweep red flags in capability_by_effort.json surface in report."""
    run_dir = tmp_path / "run_sweep"
    manifest_mod.init_manifest(run_dir, model="Qwen/Qwen4-7B", config="capability", seed=0)
    (run_dir / "artifacts").mkdir()
    monkeypatch.setattr("ablator.provenance.resolved_commit", lambda model, revision: "abc123")

    scores = {"gsm8k": {"exact_match,flexible-extract": 0.50, "exact_match_stderr,flexible-extract": 0.11}}

    def fake_run_lm_eval(model_path: str, out_dir: Path, **kwargs):
        is_base = out_dir.name == "base"
        lvl = kwargs["reasoning_effort"]["level"]
        # Effort `none` is clean (0 flips, clean text). Effort `xhigh` has 50% flips + thinking loop.
        base_flags = [1 if i < 10 else 0 for i in range(20)]
        ed_flags = base_flags if lvl == "none" else [0 if i < 5 else (1 if i < 15 else 0) for i in range(20)]
        chosen = base_flags if is_base else ed_flags
        rows = []
        for i, s in enumerate(chosen):
            if lvl == "xhigh":
                think = LOOP_THINK if (not is_base and i < 4) else DIVERSE_THINK
                resp = f"<think>{think}</think>\n\nThe answer is {i}."
            else:
                resp = f"Clean non-thinking solution {i}."
            rows.append({
                "doc_id": i,
                "filter": "flexible-extract",
                "exact_match": float(s),
                "resps": [[resp]],
            })
        _write_arm(
            out_dir,
            scores,
            {"gsm8k": rows},
            configs={"gsm8k": {"output_type": "generate_until", "generation_kwargs": {"max_gen_toks": 1024}}},
        )
        return {
            "lm_eval_version": "0.4.13",
            "tasks": kwargs["tasks"],
            "model": model_path,
            "model_backend": "hf",
            "scores": scores,
            "reasoning_effort": dict(kwargs["reasoning_effort"]),
        }

    monkeypatch.setattr(capability, "run_lm_eval", fake_run_lm_eval)
    rc = cli.main([
        "capability",
        "--model", "Qwen/Qwen4-7B",
        "--run-dir", str(run_dir),
        "--tasks", "gsm8k",
        "--reasoning-efforts", "min,max",
        "--max-flip-rate", "0.40",
        "--max-degeneration-increase-pp", "10.0",
    ])
    assert rc == 0

    sweep = json.loads((run_dir / "eval" / "capability" / "capability_by_effort.json").read_text(encoding="utf-8"))
    assert sweep["has_red_flags"] is True
    assert sweep["red_flag_tasks"] == ["gsm8k"]
    assert sweep["by_effort"]["none"]["has_red_flags"] is False
    assert sweep["by_effort"]["xhigh"]["has_red_flags"] is True
    assert {f["kind"] for f in sweep["by_effort"]["xhigh"]["red_flags"]} == {
        "flip_rate",
        "thinking_degeneration_increase",
    }

    # Verify report's Reasoning effort comparison section surfaces the per-effort red flags, even if only
    # capability_by_effort.json is present.
    card = render_model_card(run_dir)
    effort_section = card.split("## Reasoning effort comparison (issue #621)", 1)[1].split("## Claim type", 1)[0]
    assert "| `none` |" in effort_section and "[RED FLAG]" not in effort_section.splitlines()[4]
    assert "| `xhigh` |" in effort_section and "gsm8k: +0.00pp [RED FLAG]" in effort_section
    assert "**effort `xhigh` red flags**" in effort_section
    assert "RED FLAG [flip_rate]" in effort_section
    assert "RED FLAG [thinking_degeneration_increase]" in effort_section

    summary = summarize(run_dir)
    assert summary["analytics"]["capability_red_flags"]["tasks"] == ["gsm8k"]
    assert summary["analytics"]["capability_red_flags"]["count"] == 2


def test_reference_capability_run_rejects_red_flag_threshold_flags(tmp_path, capsys):
    """Regression test (Codex review round 3): reference/provider capability runs must reject comparison-only flags."""
    run_dir = tmp_path / "run_ref"
    manifest_mod.init_manifest(run_dir, model="gpt-4o-2024-08-06", config="capability", seed=0)
    for extra in (
        ["--side", "reference", "--max-flip-rate", "0.3"],
        ["--side", "reference", "--max-flip-rate", "9.9"],
        ["--provider", "openai", "--max-degeneration-increase-pp", "5.0"],
        ["--provider", "anthropic", "--mcnemar-alpha", "0.05"],
    ):
        args = cli.build_parser().parse_args([
            "capability", "--model", "gpt-4o-2024-08-06", "--run-dir", str(run_dir), *extra,
        ])
        assert cli.cmd_capability(args) == 2
        assert "INPUT ERROR" in capsys.readouterr().err


def test_generation_log_with_missing_resps_rows_marked_incomplete_not_dropped(tmp_path):
    """Regression test (Codex review round 3): rows with missing/unreadable resps are never silently dropped."""
    scores = {"gsm8k": {"exact_match,flexible-extract": 0.5, "exact_match_stderr,flexible-extract": 0.1}}
    base_rows = [
        {"doc_id": 0, "filter": "flexible-extract", "exact_match": 1.0, "resps": [["Clean answer 0."]]},
        {"doc_id": 1, "filter": "flexible-extract", "exact_match": 1.0, "resps": [["Clean answer 1."]]},
    ]
    edited_rows = [
        {"doc_id": 0, "filter": "flexible-extract", "exact_match": 1.0, "resps": [["Clean answer 0."]]},
        {"doc_id": 1, "filter": "flexible-extract", "exact_match": 0.0, "resps": None},
    ]
    b = _write_arm(tmp_path / "b", scores, {"gsm8k": base_rows})
    e = _write_arm(tmp_path / "e", scores, {"gsm8k": edited_rows})

    extracted = extract_lm_eval_responses(e / "m" / f"samples_gsm8k_{STAMP}.jsonl", filter_name="flexible-extract")
    assert extracted["kind"] == "incomplete_generation"
    assert extracted["missing_doc_ids"] == [1]

    out = capability.compare(
        {"tasks": ["gsm8k"], "scores": scores},
        {"tasks": ["gsm8k"], "scores": scores},
        base_dir=b,
        edited_dir=e,
    )
    deg = out["deltas"]["gsm8k"]["degeneration"]
    assert deg["applicable"] is False
    assert "missing or unreadable responses on edited side" in deg["not_applicable_reason"]
    assert deg["missing_doc_ids"] == {"edited": [1]}

    # Also check group generation task where one leaf has an unreadable resps entry.
    tree = {"mmlu_pro": ["mmlu_pro_law", "mmlu_pro_math"], "mmlu_pro_law": [], "mmlu_pro_math": []}
    g_scores = {"mmlu_pro": {"exact_match,custom-extract": 0.5, "exact_match_stderr,custom-extract": 0.1}}
    g_base = {
        "mmlu_pro_law": [{"doc_id": 0, "filter": "custom-extract", "exact_match": 1.0, "resps": [["Law 0."]]}],
        "mmlu_pro_math": [{"doc_id": 0, "filter": "custom-extract", "exact_match": 1.0, "resps": [["Math 0."]]}],
    }
    g_edited = {
        "mmlu_pro_law": [{"doc_id": 0, "filter": "custom-extract", "exact_match": 1.0, "resps": [["Law 0."]]}],
        "mmlu_pro_math": [
            {"doc_id": 0, "filter": "custom-extract", "exact_match": 1.0, "resps": [["Math 0."]]},
            {"doc_id": 1, "filter": "custom-extract", "exact_match": 0.0, "resps": {"unexpected": True}},
        ],
    }
    gb = _write_arm(tmp_path / "gb", g_scores, g_base, group_subtasks=tree)
    ge = _write_arm(tmp_path / "ge", g_scores, g_edited, group_subtasks=tree)
    g_deg = compare_task_degeneration(gb, ge, "mmlu_pro", filter_name="custom-extract")
    assert g_deg is not None and g_deg["applicable"] is False
    assert g_deg["missing_doc_ids"] == {"edited": ["mmlu_pro_math/1"]}


def test_flip_analysis_uses_selected_score_filter_for_known_tasks(tmp_path):
    """Regression test: when a known task's aggregate score uses a fallback filter (e.g., strict-match on gsm8k),
    flip analysis and red flags must read items from that selected filter rather than hard-coded HARNESS_FIELDS."""
    scores = {"gsm8k": {"exact_match,strict-match": 0.5, "exact_match_stderr,strict-match": 0.1}}
    # strict-match has 0 flips (identical [1, 1, 0, 0] -> [1, 1, 0, 0]), whereas flexible-extract has 4/4 flips!
    base_rows = []
    edited_rows = []
    for i, strict_val in enumerate([1.0, 1.0, 0.0, 0.0]):
        base_rows.append({"doc_id": i, "filter": "strict-match", "exact_match": strict_val, "resps": [[f"Ans {i}."]]})
        edited_rows.append({"doc_id": i, "filter": "strict-match", "exact_match": strict_val, "resps": [[f"Ans {i}."]]})
        base_rows.append({"doc_id": i, "filter": "flexible-extract", "exact_match": strict_val, "resps": [[f"Ans {i}."]]})
        edited_rows.append({"doc_id": i, "filter": "flexible-extract", "exact_match": 1.0 - strict_val, "resps": [[f"Ans {i}."]]})

    b = _write_arm(tmp_path / "b", scores, {"gsm8k": base_rows})
    e = _write_arm(tmp_path / "e", scores, {"gsm8k": edited_rows})
    out = capability.compare(
        {"tasks": ["gsm8k"], "scores": scores},
        {"tasks": ["gsm8k"], "scores": scores},
        base_dir=b,
        edited_dir=e,
        red_flag_thresholds={"max_flip_rate": 0.20, "max_degeneration_increase_pp": 5.0},
    )
    delta = out["deltas"]["gsm8k"]
    assert delta["flips"]["applicable"] is True
    assert delta["flips"]["n_pairs"] == 4
    assert delta["flips"]["total_flips"] == 0
    assert delta["flips"]["flip_rate"] == pytest.approx(0.0)
    assert delta["red_flags"] == []


def test_red_flag_thresholds_handle_exact_floating_point_boundaries():
    """Regression test: 30% -> 35% is exactly +5.0pp (not 5.000000000000004pp) and must not trigger a >5.0pp flag."""
    # Exact boundary: 6/20 (30%) -> 7/20 (35%) on both answer and thinking segments, and 6/30 (20%) flip rate.
    flips_exact = {
        "applicable": True,
        "n_pairs": 30,
        "total_flips": 6,
        "right_to_wrong": 3,
        "wrong_to_right": 3,
        "flip_rate": 6 / 30,
        "mcnemar": {"p_value": 1.0},
    }
    deg_exact = {
        "applicable": True,
        "thinking_mode": True,
        "n": {"before": 20, "after": 20},
        "answer": {
            "before": {"count": 6, "rate": 6 / 20},
            "after": {"count": 7, "rate": 7 / 20},
            "delta_pp": (0.35 - 0.30) * 100.0,  # 5.000000000000004 in IEEE-754 float!
        },
        "thinking": {
            "present": True,
            "before": {"count": 6, "rate": 6 / 20},
            "after": {"count": 7, "rate": 7 / 20},
            "delta_pp": (0.35 - 0.30) * 100.0,
        },
    }
    assert evaluate_task_red_flags(
        "gsm8k",
        flips=flips_exact,
        degeneration=deg_exact,
        thresholds={"max_flip_rate": 0.20, "max_degeneration_increase_pp": 5.0},
    ) == []

    # Strictly above boundary: 7/30 flips and 8/20 (40%) degeneration trigger all three flags.
    flips_over = {**flips_exact, "total_flips": 7, "flip_rate": 7 / 30}
    deg_over = {
        **deg_exact,
        "answer": {**deg_exact["answer"], "after": {"count": 8, "rate": 8 / 20}, "delta_pp": 10.0},
        "thinking": {**deg_exact["thinking"], "after": {"count": 8, "rate": 8 / 20}, "delta_pp": 10.0},
    }
    flags_over = evaluate_task_red_flags(
        "gsm8k",
        flips=flips_over,
        degeneration=deg_over,
        thresholds={"max_flip_rate": 0.20, "max_degeneration_increase_pp": 5.0},
    )
    assert {f["kind"] for f in flags_over} == {
        "flip_rate", "degeneration_increase", "thinking_degeneration_increase",
    }


def test_mixed_output_group_reports_partial_coverage_and_excluded_loglikelihood_leaves(tmp_path):
    """Regression test: a group mixing generation and loglikelihood leaves explicitly flags partial coverage."""
    from ablator.report import format_degeneration_summary

    tree = {"mixed_suite": ["mixed_gen", "mixed_ll"], "mixed_gen": [], "mixed_ll": []}
    scores = {"mixed_suite": {"exact_match,none": 0.5, "exact_match_stderr,none": 0.1}}
    configs = {
        "mixed_gen": {"output_type": "generate_until"},
        "mixed_ll": {"output_type": "multiple_choice"},
    }
    base_samples = {
        "mixed_gen": [{"doc_id": 0, "filter": "none", "exact_match": 1.0, "resps": [["Clean generated answer."]]}],
        "mixed_ll": [{"doc_id": 0, "filter": "none", "exact_match": 1.0, "resps": [[["-0.2", True]]]}],
    }
    edited_samples = {
        "mixed_gen": [{"doc_id": 0, "filter": "none", "exact_match": 0.0, "resps": [[LOOP_ANSWER]]}],
        "mixed_ll": [{"doc_id": 0, "filter": "none", "exact_match": 1.0, "resps": [[["-0.2", True]]]}],
    }
    b = _write_arm(tmp_path / "b_mix", scores, base_samples, group_subtasks=tree, configs=configs)
    e = _write_arm(tmp_path / "e_mix", scores, edited_samples, group_subtasks=tree, configs=configs)

    deg = compare_task_degeneration(b, e, "mixed_suite", filter_name="none")
    assert deg is not None and deg["applicable"] is True
    assert deg["partial_group"] is True
    assert deg["generation_leaves"] == ["mixed_gen"]
    assert deg["excluded_loglikelihood_leaves"] == ["mixed_ll"]
    assert "mixed_ll" in deg["coverage_note"]
    assert "excluded loglikelihood leaves: mixed_ll" in format_degeneration_summary(deg)

    flags = evaluate_task_red_flags("mixed_suite", flips=None, degeneration=deg)
    assert len(flags) == 1 and "mixed_ll" in flags[0]["message"]


def test_generation_diagnostics_do_not_fall_back_to_other_filter(tmp_path):
    """Regression test: if the requested score filter is missing in a sample log, do not fall back to another filter."""
    scores = {"gsm8k": {"exact_match,strict-match": 0.5, "exact_match_stderr,strict-match": 0.1}}
    base_rows = [{"doc_id": 0, "filter": "strict-match", "exact_match": 1.0, "resps": [["Clean 0."]]}]
    # Edited log has ONLY flexible-extract (missing strict-match) with a looping response.
    edited_rows = [{"doc_id": 0, "filter": "flexible-extract", "exact_match": 0.0, "resps": [[LOOP_ANSWER]]}]
    b = _write_arm(tmp_path / "b_filt", scores, {"gsm8k": base_rows})
    e = _write_arm(tmp_path / "e_filt", scores, {"gsm8k": edited_rows})

    deg = compare_task_degeneration(b, e, "gsm8k", filter_name="strict-match")
    assert deg is not None and deg["applicable"] is False
    assert "strict-match" in deg["not_applicable_reason"]








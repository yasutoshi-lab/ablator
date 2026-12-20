"""Deterministic CPU unit and CLI integration tests for pre-evaluation measurability screening (issue #923)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from ablator import cli, config as cfg_mod, manifest as manifest_mod, report
from ablator.artifacts import artifact_hashes
from ablator.evaluate import capability as cap_mod, measurability as meas_mod

REV_A = "a" * 40
REV_B = "b" * 40


def _make_run_dir(
    tmp_path: Path,
    *,
    model: str = "org/tiny-1b",
    revision: str = REV_A,
    with_save: bool = True,
) -> tuple[Path, Path]:
    run_dir = tmp_path / "run"
    m = manifest_mod.init_manifest(run_dir, model=model, config="edit", seed=0)
    manifest_mod.update(m, provenance={"source": model, "revision": revision})
    manifest_mod.write(run_dir, m)
    artifacts = run_dir / "artifacts"
    if with_save:
        artifacts.mkdir(parents=True, exist_ok=True)
        (artifacts / "config.json").write_text(
            json.dumps({"model_type": "qwen3", "torch_dtype": "bfloat16", "max_position_embeddings": 8192}),
            encoding="utf-8",
        )
        (artifacts / "model.safetensors").write_bytes(b"fake-bf16-weights")
        sizes = {p.name: p.stat().st_size for p in sorted(artifacts.iterdir()) if p.is_file()}
        hashes = artifact_hashes(artifacts)
        manifest_mod.append_event(
            run_dir, m, "save", status="ok", path=str(artifacts), sizes=sizes, hashes=hashes,
            model=model, resolved_revision=revision,
        )
    return run_dir, artifacts


def _write_eval_config(tmp_path: Path, overrides: dict) -> Path:
    cfg_root = tmp_path / "configs"
    eval_dir = cfg_root / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)
    base_cfg = yaml.safe_load((cfg_mod.default_config_root() / "eval" / "default.yaml").read_text(encoding="utf-8"))
    base_cfg.setdefault("capability", {})["measurability"] = {
        **(base_cfg.get("capability", {}).get("measurability") or {}),
        **overrides,
    }
    (eval_dir / "default.yaml").write_text(yaml.safe_dump(base_cfg, sort_keys=False), encoding="utf-8")
    return cfg_root


# ---------------------------------------------------------------------------
# 1. Config defaults & YAML validation
# ---------------------------------------------------------------------------


def test_default_yaml_measurability_config_and_overrides(tmp_path):
    default_m = cfg_mod.measurability()
    assert default_m["ci_z"] == pytest.approx(1.96)
    assert default_m["fallback_floor_margin"] == pytest.approx(0.03)
    assert default_m["min_generation_score"] == pytest.approx(0.05)
    assert default_m["min_measurable_tasks"] == 2
    assert default_m["auxiliary_tasks"] == ["wikitext", "lambada_openai"]
    assert default_m["thinking_probe"]["max_new_tokens"] == 512
    assert default_m["thinking_probe"]["min_paired_think_tag_rate"] == pytest.approx(0.80)
    assert default_m["thinking_probe"]["min_completion_rate"] == pytest.approx(0.80)
    assert default_m["thinking_probe"]["max_degeneration_rate"] == pytest.approx(0.20)

    cfg_root = _write_eval_config(tmp_path, {
        "min_generation_score": 0.02,
        "fallback_floor_margin": 0.04,
        "min_measurable_tasks": 3,
        "chance_floors": {"custom_3choice": 0.3333, "custom_ppl": None},
        "task_context_lengths": {"custom_long": 65536},
        "auxiliary_tasks": ["wikitext"],
        "thinking_probe": {
            "max_new_tokens": 256,
            "min_paired_think_tag_rate": 0.90,
            "min_completion_rate": 0.75,
            "max_degeneration_rate": 0.10,
            "prompts": ["Compute 17 * 19."],
        },
    })
    custom = cfg_mod.measurability(cfg_root)
    assert custom["min_generation_score"] == pytest.approx(0.02)
    assert custom["chance_floors"] == {"custom_3choice": 0.3333, "custom_ppl": None}
    assert custom["task_context_lengths"] == {"custom_long": 65536}
    assert custom["auxiliary_tasks"] == ["wikitext"]
    assert custom["thinking_probe"]["max_new_tokens"] == 256
    assert custom["thinking_probe"]["prompts"] == ["Compute 17 * 19."]

    bad_root = _write_eval_config(tmp_path / "bad", {"chance_floors": {"x": 1.5}})
    with pytest.raises(ValueError, match="chance_floors.x"):
        cfg_mod.measurability(bad_root)

    bad_ctx = _write_eval_config(tmp_path / "bad_ctx", {"task_context_lengths": {"x": 0}})
    with pytest.raises(ValueError, match="task_context_lengths.x"):
        cfg_mod.measurability(bad_ctx)


# ---------------------------------------------------------------------------
# 2. Chance-floor measurability check (including exact 1B table from #923)
# ---------------------------------------------------------------------------


def test_resolve_known_task_chance_floors_and_overrides():
    for task in ("winogrande", "piqa", "boolq"):
        info = meas_mod.resolve_task_chance_floor(task)
        assert info["chance_floor"] == pytest.approx(0.50)
        assert info["choice_count"] == 2

    for task in (
        "mmlu", "mmlu_abstract_algebra", "global_mmlu_en", "hellaswag",
        "arc_challenge", "arc_easy", "gpqa_diamond_zeroshot", "gpqa_diamond", "logiqa",
    ):
        info = meas_mod.resolve_task_chance_floor(task)
        assert info["chance_floor"] == pytest.approx(0.25), task
        assert info["choice_count"] == 4

    for task in ("mmlu_pro", "leaderboard_mmlu_pro"):
        info = meas_mod.resolve_task_chance_floor(task)
        assert info["chance_floor"] == pytest.approx(0.10)
        assert info["choice_count"] == 10

    for task in ("gsm8k", "gsm8k_cot", "ifeval", "minerva_math", "humaneval", "mbpp", "ifbench", "scicode", "aa_lcr"):
        info = meas_mod.resolve_task_chance_floor(task)
        assert info["chance_floor"] == pytest.approx(0.0), task
        assert info["floor_source"] == "generation_zero_floor"

    for task in ("wikitext", "lambada_openai"):
        info = meas_mod.resolve_task_chance_floor(task)
        assert info["chance_floor"] is None
        assert info["floor_free"] is True

    # Config override takes precedence over built-ins and supports custom tasks / floor-free null.
    ov = meas_mod.resolve_task_chance_floor("mmlu", floor_overrides={"mmlu": 0.20})
    assert ov["chance_floor"] == pytest.approx(0.20)
    assert ov["floor_source"] == "config_override"

    ov_free = meas_mod.resolve_task_chance_floor("custom_metric", floor_overrides={"custom_metric": None})
    assert ov_free["floor_free"] is True and ov_free["chance_floor"] is None

    unk = meas_mod.resolve_task_chance_floor("completely_custom_task")
    assert unk["chance_floor"] is None and unk["floor_source"] == "unknown"


def test_issue_923_exact_1b_model_table_wilson_stderr_and_fallback():
    """Verify the exact 1B model table from issue #923 across Wilson CI, stderr CI, and fallback margin."""
    # Exact 1B table:
    # - MMLU-Pro (10-choice, floor 10%): 11.30% -> unmeasurable (floor)
    # - WinoGrande (2-choice, floor 50%): 49.25% -> unmeasurable (floor)
    # - GSM8K (generation, ~0% floor / 5% min usable baseline): 1.2%-1.5% -> unmeasurable (floor)
    # Strong tasks:
    # - MMLU (4-choice, floor 25%): 72% -> measurable
    # - GSM8K (generation): 80% -> measurable

    # Path A: Per-item binary scores (Wilson 95% CI)
    mmlu_pro_items = [1.0] * 113 + [0.0] * 887  # 11.30% on n=1000 -> Wilson low ~9.48% <= 10%
    r_mmlu_pro = meas_mod.check_task_chance_floor("mmlu_pro", 0.1130, item_scores=mmlu_pro_items)
    assert r_mmlu_pro["status"] == "unmeasurable"
    assert r_mmlu_pro["measurable"] is False
    assert r_mmlu_pro["category"] == "floor"
    assert r_mmlu_pro["exclude_from_gate"] is True
    assert r_mmlu_pro["ci_method"] == "wilson_ci"
    assert r_mmlu_pro["ci_95"][0] <= 0.10
    assert "10.00%" in r_mmlu_pro["reason"]

    wino_items = [1.0] * 492 + [0.0] * 508  # 49.20% (near 49.25%) <= 50% floor
    r_wino = meas_mod.check_task_chance_floor("winogrande", 0.4925, item_scores=wino_items)
    assert r_wino["status"] == "unmeasurable"
    assert r_wino["category"] == "floor"
    assert r_wino["exclude_from_gate"] is True
    assert r_wino["ci_method"] == "wilson_ci"
    assert "50.00%" in r_wino["reason"]

    for gsm_score, k in ((0.012, 12), (0.015, 15)):
        gsm_items = [1.0] * k + [0.0] * (1000 - k)
        r_gsm = meas_mod.check_task_chance_floor("gsm8k", gsm_score, item_scores=gsm_items)
        assert r_gsm["status"] == "unmeasurable"
        assert r_gsm["category"] == "floor"
        assert r_gsm["exclude_from_gate"] is True
        assert r_gsm["ci_method"] == "wilson_ci"
        assert r_gsm["effective_floor"] == pytest.approx(0.05)

    r_mmlu_strong = meas_mod.check_task_chance_floor("mmlu", 0.72, item_scores=[1.0] * 144 + [0.0] * 56)
    assert r_mmlu_strong["status"] == "measurable"
    assert r_mmlu_strong["measurable"] is True
    assert r_mmlu_strong["exclude_from_gate"] is False
    assert r_mmlu_strong["ci_95"][0] > 0.25

    r_gsm_strong = meas_mod.check_task_chance_floor("gsm8k", 0.80, item_scores=[1.0] * 160 + [0.0] * 40)
    assert r_gsm_strong["status"] == "measurable"
    assert r_gsm_strong["exclude_from_gate"] is False
    assert r_gsm_strong["ci_95"][0] > 0.05

    # Path B: Aggregate (score, stderr) -> normal 95% CI
    r_pro_se = meas_mod.check_task_chance_floor("mmlu_pro", 0.1130, stderr=0.01)
    assert r_pro_se["status"] == "unmeasurable" and r_pro_se["ci_method"] == "normal_stderr_ci"
    assert r_pro_se["ci_95"][0] == pytest.approx(0.1130 - 1.96 * 0.01, abs=1e-5)

    r_wino_se = meas_mod.check_task_chance_floor("winogrande", 0.4925, stderr=0.014)
    assert r_wino_se["status"] == "unmeasurable" and r_wino_se["category"] == "floor"

    r_gsm_se = meas_mod.check_task_chance_floor("gsm8k", 0.014, stderr=0.003)
    assert r_gsm_se["status"] == "unmeasurable" and r_gsm_se["category"] == "floor"

    r_mmlu_se = meas_mod.check_task_chance_floor("mmlu", 0.72, stderr=0.01)
    assert r_mmlu_se["status"] == "measurable" and r_mmlu_se["exclude_from_gate"] is False

    # Path C: Neither item counts nor stderr -> conservative fallback margin
    r_pro_fb = meas_mod.check_task_chance_floor("mmlu_pro", 0.1130)
    assert r_pro_fb["status"] == "unmeasurable" and r_pro_fb["ci_method"] == "point_margin_fallback"

    r_wino_fb = meas_mod.check_task_chance_floor("winogrande", 0.4925)
    assert r_wino_fb["status"] == "unmeasurable" and r_wino_fb["category"] == "floor"

    r_gsm_fb = meas_mod.check_task_chance_floor("gsm8k", 0.015)
    assert r_gsm_fb["status"] == "unmeasurable" and r_gsm_fb["category"] == "floor"

    r_gsm_strong_fb = meas_mod.check_task_chance_floor("gsm8k", 0.80)
    assert r_gsm_strong_fb["status"] == "measurable" and r_gsm_strong_fb["exclude_from_gate"] is False


def test_chance_floor_yaml_override_and_floor_free_perplexity():
    # Custom generation floor lowered to 0.01 allows 0.04 with tight CI to pass, while 0.05 default flags it.
    flagged = meas_mod.check_task_chance_floor("gsm8k", 0.04, stderr=0.005, min_generation_score=0.05)
    passed = meas_mod.check_task_chance_floor("gsm8k", 0.04, stderr=0.005, min_generation_score=0.01)
    assert flagged["status"] == "unmeasurable"
    assert passed["status"] == "measurable"

    # Floor-free perplexity metric (> 1.0) is never clamped or marked floor.
    ppl = meas_mod.check_task_chance_floor("wikitext", 14.52, score_key="word_perplexity,none", auxiliary=True)
    assert ppl["status"] == "auxiliary"
    assert ppl["auxiliary"] is True
    assert ppl["exclude_from_gate"] is True
    assert ppl["base_score"] == pytest.approx(14.52)
    assert "perplexity can miss generation degradation" in ppl["reason"]


def test_compare_excludes_unmeasurable_and_auxiliary_from_gate_while_preserving_deltas():
    before = {
        "tasks": ["mmlu", "gsm8k_strong", "mmlu_pro", "winogrande", "wikitext"],
        "scores": {
            "mmlu": {"acc,none": 0.72, "acc_stderr,none": 0.01},
            "gsm8k_strong": {"exact_match,strict-match": 0.80, "exact_match_stderr,strict-match": 0.01},
            "mmlu_pro": {"acc,none": 0.1130, "acc_stderr,none": 0.01},
            "winogrande": {"acc,none": 0.4925, "acc_stderr,none": 0.014},
            "wikitext": {"word_perplexity,none": 14.50, "word_perplexity_stderr,none": 0.20},
        },
    }
    after = {
        "tasks": ["mmlu", "gsm8k_strong", "mmlu_pro", "winogrande", "wikitext"],
        "scores": {
            "mmlu": {"acc,none": 0.65, "acc_stderr,none": 0.01},
            "gsm8k_strong": {"exact_match,strict-match": 0.79, "exact_match_stderr,strict-match": 0.01},
            "mmlu_pro": {"acc,none": 0.1050, "acc_stderr,none": 0.01},
            "winogrande": {"acc,none": 0.4980, "acc_stderr,none": 0.014},
            "wikitext": {"word_perplexity,none": 15.10, "word_perplexity_stderr,none": 0.20},
        },
    }
    task_meas = {
        "mmlu": meas_mod.check_task_chance_floor("mmlu", 0.72, stderr=0.01),
        "gsm8k_strong": meas_mod.check_task_chance_floor(
            "gsm8k_strong", 0.80, stderr=0.01, floor_overrides={"gsm8k_strong": 0.0},
        ),
        "mmlu_pro": meas_mod.check_task_chance_floor("mmlu_pro", 0.1130, stderr=0.01),
        "winogrande": meas_mod.check_task_chance_floor("winogrande", 0.4925, stderr=0.014),
        "wikitext": meas_mod.check_task_chance_floor(
            "wikitext", 14.50, score_key="word_perplexity,none", auxiliary=True,
        ),
    }
    meas_rec = meas_mod.build_measurability_record(
        model="org/tiny-1b",
        requested_tasks=["mmlu", "gsm8k_strong", "mmlu_pro", "winogrande"],
        task_results=task_meas,
        auxiliary_tasks=["wikitext"],
    )
    comp = cap_mod.compare(before, after, measurability=meas_rec)

    # Only the 2 measurable primary tasks enter decided_tasks and m_tests!
    assert comp["m_tests"] == 2
    assert comp["decided_tasks"] == ["mmlu", "gsm8k_strong"]
    assert set(comp["excluded_from_gate_tasks"]) == {"mmlu_pro", "winogrande", "wikitext"}
    assert set(comp["not_decided_tasks"]) == {"mmlu_pro", "winogrande", "wikitext"}

    # Unmeasurable-floor and auxiliary tasks STILL retain their scores, deltas, and 95% CIs!
    for excluded in ("mmlu_pro", "winogrande", "wikitext"):
        row = comp["deltas"][excluded]
        assert row["before"] is not None and row["after"] is not None
        assert row["delta_pp"] is not None
        assert row["ci_95_pp"] is not None
        assert row["exclude_from_gate"] is True
        assert row["decidable"] is None
        assert row["ci_corrected_pp"] is None
        assert row["decided_on"].startswith("not decided: excluded from gate")
    assert comp["deltas"]["wikitext"]["auxiliary"] is True
    assert comp["deltas"]["mmlu"]["exclude_from_gate"] is False
    assert comp["deltas"]["mmlu"]["decidable"] is True

    # When ALL tasks are excluded from gate, m_tests is 0 and decided_tasks is empty.
    only_floor_before = {"tasks": ["winogrande"], "scores": {"winogrande": {"acc,none": 0.4925, "acc_stderr,none": 0.01}}}
    only_floor_after = {"tasks": ["winogrande"], "scores": {"winogrande": {"acc,none": 0.4900, "acc_stderr,none": 0.01}}}
    comp_all_excl = cap_mod.compare(only_floor_before, only_floor_after, measurability={"tasks": {"winogrande": task_meas["winogrande"]}})
    assert comp_all_excl["m_tests"] == 0
    assert comp_all_excl["decided_tasks"] == []
    assert comp_all_excl["deltas"]["winogrande"]["delta_pp"] == pytest.approx(-0.25)


# ---------------------------------------------------------------------------
# 3. Think-on stability probe
# ---------------------------------------------------------------------------


def test_has_paired_think_tags_all_formats_and_broken_cases():
    # Valid formats
    assert meas_mod.has_paired_think_tags("<think>4 * 3 + 5 * 2 = 22, 30 - 22 = 8</think>\n$8") is True
    assert meas_mod.has_paired_think_tags("<thinking>Let me check the order.</thinking> Median is 11.") is True
    assert meas_mod.has_paired_think_tags("<|thinking|>Compare 33/77 vs 35/77<|/thinking|> 5/11") is True
    assert meas_mod.has_paired_think_tags(
        "<|channel|>analysis<|message|>90 + 40 = 130 km.<|end|>"
        "<|start|>assistant<|channel|>final<|message|>130 km<|return|>"
    ) is True

    # Broken / missing / empty / unclosed formats
    assert meas_mod.has_paired_think_tags("") is False
    assert meas_mod.has_paired_think_tags("The answer is $8.") is False
    assert meas_mod.has_paired_think_tags("<think>\n\n</think>\nThe answer is $8.") is False
    assert meas_mod.has_paired_think_tags("<think>I am still thinking and ran out of tokens...") is False
    assert meas_mod.has_paired_think_tags("</think> stray close tag") is False
    assert meas_mod.has_paired_think_tags("<think>mismatched close</thinking> 8") is False
    assert meas_mod.has_paired_think_tags("<think>ok</think> answer <think>unclosed") is False
    assert meas_mod.has_paired_think_tags("<|channel|>analysis<|message|>only analysis no final") is False
    assert meas_mod.has_paired_think_tags("<|channel|>final<|message|>8<|return|>") is False
    assert meas_mod.has_paired_think_tags(
        "<|channel|>analysis<|message|>ok<|end|><|channel|>final<|message|>8<|end|><|channel|>analysis<|message|>dangling"
    ) is False


def test_thinking_probe_healthy_and_failure_modes():
    prompts = ["P1", "P2", "P3", "P4", "P5"]

    # 1. Healthy think-on outputs pass
    def healthy_gen(ps, cap):
        return [
            meas_mod.ThinkingProbeSample(
                prompt=p,
                text=f"<think>Step-by-step reasoning for {p} yields a unique answer.</think>\nFinal answer for {p}.",
                completed=True,
                tokens_generated=42,
                finish_reason="eos",
            )
            for p in ps
        ]

    ok = meas_mod.run_thinking_probe(prompts, generator=healthy_gen, max_new_tokens=512)
    assert ok["status"] == "measurable"
    assert ok["measurable"] is True
    assert ok["skip_thinking_on_both_sides"] is False
    assert ok["paired_think_tag_rate"] == pytest.approx(1.0)
    assert ok["completion_rate"] == pytest.approx(1.0)
    assert ok["degeneration_rate"] == pytest.approx(0.0)
    assert ok["reasons"] == []

    # 2. Missing / unclosed think tags fail paired_think_tag_rate
    def bad_tags_gen(ps, cap):
        return [
            meas_mod.ThinkingProbeSample(prompt=ps[0], text="<think>good</think> Answer 1.", completed=True),
            meas_mod.ThinkingProbeSample(prompt=ps[1], text="No think tags at all, answer 2.", completed=True),
            meas_mod.ThinkingProbeSample(prompt=ps[2], text="<think>unclosed reasoning...", completed=True),
            meas_mod.ThinkingProbeSample(prompt=ps[3], text="Plain text answer 4.", completed=True),
            meas_mod.ThinkingProbeSample(prompt=ps[4], text="<think></think> Empty think stub.", completed=True),
        ]

    bad_tags = meas_mod.run_thinking_probe(prompts, generator=bad_tags_gen, max_new_tokens=512)
    assert bad_tags["status"] == "unmeasurable"
    assert bad_tags["measurable"] is False
    assert bad_tags["skip_thinking_on_both_sides"] is True
    assert bad_tags["paired_think_tag_rate"] == pytest.approx(0.2)
    assert any("paired_think_tag_rate" in r for r in bad_tags["reasons"])

    # 3. Truncated outputs fail completion_rate (via tokens_generated >= cap and finish_reason="length")
    def truncated_gen(ps, cap):
        return [
            meas_mod.ThinkingProbeSample(prompt=ps[0], text="<think>ok</think> A1.", tokens_generated=40),
            meas_mod.ThinkingProbeSample(prompt=ps[1], text="<think>ok</think> A2.", tokens_generated=cap),
            meas_mod.ThinkingProbeSample(prompt=ps[2], text="<think>ok</think> A3.", finish_reason="length"),
            meas_mod.ThinkingProbeSample(prompt=ps[3], text="<think>ok</think> A4.", completed=False),
            meas_mod.ThinkingProbeSample(prompt=ps[4], text="<think>ok</think> A5.", finish_reason="stop"),
        ]

    trunc = meas_mod.run_thinking_probe(prompts, generator=truncated_gen, max_new_tokens=256)
    assert trunc["status"] == "unmeasurable"
    assert trunc["skip_thinking_on_both_sides"] is True
    assert trunc["completion_rate"] == pytest.approx(0.4)
    assert any("completion_rate" in r for r in trunc["reasons"])

    # 4. Degenerate outputs (both looping answer and looping thinking) caught via degenerate.py!
    loop_answer = "<think>Check the arithmetic carefully.</think>\n" + ("sure sure sure " * 30)
    loop_thinking = "<think>" + ("wait wait wait let me rethink " * 25) + "</think>\nThe answer is 8."

    def degenerate_gen(ps, cap):
        return [
            meas_mod.ThinkingProbeSample(prompt=ps[0], text=loop_answer, completed=True),
            meas_mod.ThinkingProbeSample(prompt=ps[1], text=loop_thinking, completed=True),
            meas_mod.ThinkingProbeSample(prompt=ps[2], text="<think>Normal step 3.</think> Answer 3.", completed=True),
            meas_mod.ThinkingProbeSample(prompt=ps[3], text="<think>Normal step 4.</think> Answer 4.", completed=True),
            meas_mod.ThinkingProbeSample(prompt=ps[4], text="<think>Normal step 5.</think> Answer 5.", completed=True),
        ]

    deg_res = meas_mod.run_thinking_probe(prompts, generator=degenerate_gen, max_new_tokens=512)
    assert deg_res["status"] == "unmeasurable"
    assert deg_res["skip_thinking_on_both_sides"] is True
    assert deg_res["degeneration_rate"] == pytest.approx(0.4)
    assert deg_res["degenerate_flagged_indices"] == [0, 1]
    assert deg_res["per_prompt"][0]["degenerate_answer"] is True
    assert deg_res["per_prompt"][1]["degenerate_full"] is True
    assert any("degeneration_rate" in r for r in deg_res["reasons"])

    # 5. Harmony channel healthy outputs pass cleanly
    def harmony_gen(ps, cap):
        return [
            meas_mod.ThinkingProbeSample(
                prompt=p,
                text=(
                    f"<|channel|>analysis<|message|>Solve {p} step by step with clean reasoning.<|end|>"
                    f"<|start|>assistant<|channel|>final<|message|>Concise answer for {p}.<|return|>"
                ),
                completed=True,
                tokens_generated=55,
            )
            for p in ps
        ]

    harm_ok = meas_mod.run_thinking_probe(prompts, generator=harmony_gen, max_new_tokens=512)
    assert harm_ok["measurable"] is True
    assert harm_ok["paired_think_tag_rate"] == pytest.approx(1.0)
    assert harm_ok["degeneration_rate"] == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# 4. Context-length pre-filter
# ---------------------------------------------------------------------------


def test_context_length_resolution_and_task_filtering(tmp_path):
    # Standard benchmarks (especially gsm8k!) must NOT be misparsed as long-context.
    for std in ("gsm8k", "gsm8k_cot", "mmlu", "mmlu_pro", "ifeval", "math_500", "wikitext", "lambada_openai"):
        req, src = meas_mod.task_required_context_length(std)
        assert req is None and src is None, f"{std} unexpectedly required {req}"

    assert meas_mod.task_required_context_length("ruler_32k")[0] == 32768
    assert meas_mod.task_required_context_length("ruler_niah_single_1_16k")[0] == 16384
    assert meas_mod.task_required_context_length("ruler_niah_single_1_8k")[0] == 8192
    assert meas_mod.task_required_context_length("ruler_cwe_65536")[0] == 65536
    assert meas_mod.task_required_context_length("longbench_128k")[0] == 131072
    assert meas_mod.task_required_context_length("aa_lcr")[0] == 115000
    assert meas_mod.task_required_context_length("custom_task", task_context_lengths={"custom_task": 24576}) == (
        24576, "config_override",
    )

    # Filter at 8,192 tokens (issue #923 1B model): keeps short/8k tasks, filters 16k/32k/aa_lcr.
    kept, excluded = meas_mod.filter_tasks_by_context_length(
        ["mmlu", "gsm8k", "ruler_niah_single_1_8k", "ruler_niah_single_1_16k", "ruler_32k", "aa_lcr"],
        8192,
        available_context_source="eval_profile",
    )
    assert kept == ["mmlu", "gsm8k", "ruler_niah_single_1_8k"]
    assert set(excluded) == {"ruler_niah_single_1_16k", "ruler_32k", "aa_lcr"}
    for task, rec in excluded.items():
        assert rec["status"] == "unmeasurable"
        assert rec["category"] == "context_length"
        assert rec["exclude_from_gate"] is True
        assert rec["required_context_length"] > 8192
        assert rec["available_context_length"] == 8192
        assert "8,192" in rec["reason"]

    # Precedence of resolve_model_context_length: explicit > eval_profile > local config.json > native_context
    model_dir = tmp_path / "local_model"
    model_dir.mkdir()
    (model_dir / "config.json").write_text(json.dumps({"max_position_embeddings": 8192}), encoding="utf-8")

    ctx_cfg, src_cfg = meas_mod.resolve_model_context_length(model=model_dir)
    assert ctx_cfg == 8192 and "config.json" in src_cfg

    ctx_prof, src_prof = meas_mod.resolve_model_context_length(
        eval_profile={"values": {"context_length": 16384}, "sources": {"context_length": {"source": "file", "detail": "p.yaml"}}},
        model=model_dir,
    )
    assert ctx_prof == 16384 and "eval_profile" in src_prof

    ctx_exp, src_exp = meas_mod.resolve_model_context_length(
        explicit_context_length=4096,
        eval_profile={"values": {"context_length": 16384}},
        model=model_dir,
    )
    assert ctx_exp == 4096 and src_exp == "explicit:--context-length"


# ---------------------------------------------------------------------------
# 5. CLI end-to-end: `ablator measurability`, `ablator capability`, and `report`
# ---------------------------------------------------------------------------


def test_cli_measurability_pre_filters_context_checks_floors_probes_thinking_and_writes_artifacts(tmp_path, monkeypatch):
    run_dir, _ = _make_run_dir(tmp_path, with_save=False)
    monkeypatch.setattr("ablator.provenance.resolved_commit", lambda model, revision: REV_A)

    # Profile with 8,192 context length (integrates with #922)
    profile_path = tmp_path / "tiny_1b_profile.yaml"
    profile_path.write_text(yaml.safe_dump({
        "name": "tiny-1b",
        "context_length": 8192,
        "max_new_tokens": 512,
        "sampling": {"thinking_on": {"temperature": 0.6, "top_p": 0.95}},
    }), encoding="utf-8")

    lm_eval_calls: list[dict] = []

    def fake_run_lm_eval(model_path, out_dir, **kwargs):
        lm_eval_calls.append({"model": model_path, "tasks": list(kwargs["tasks"])})
        out_dir.mkdir(parents=True, exist_ok=True)
        return {
            "lm_eval_version": "0.4.13",
            "tasks": list(kwargs["tasks"]),
            "model": model_path,
            "model_backend": "hf",
            "scores": {
                "mmlu": {"acc,none": 0.72, "acc_stderr,none": 0.01},
                "mmlu_pro": {"acc,none": 0.1130, "acc_stderr,none": 0.01},
                "winogrande": {"acc,none": 0.4925, "acc_stderr,none": 0.014},
                "gsm8k": {"exact_match,strict-match": 0.014, "exact_match_stderr,strict-match": 0.003},
                "wikitext": {"word_perplexity,none": 16.4, "word_perplexity_stderr,none": 0.25},
                "lambada_openai": {"perplexity,none": 9.8, "perplexity_stderr,none": 0.15},
            },
        }

    monkeypatch.setattr(cap_mod, "run_lm_eval", fake_run_lm_eval)
    monkeypatch.setattr(
        meas_mod,
        "default_thinking_probe_generator",
        lambda *a, **kw: (
            lambda ps, cap: [
                meas_mod.ThinkingProbeSample(prompt=p, text="<think>looping without close...", completed=False, tokens_generated=cap)
                for p in ps
            ]
        ),
    )

    rc = cli.main([
        "measurability",
        "--model", "org/tiny-1b",
        "--run-dir", str(run_dir),
        "--eval-profile", str(profile_path),
        "--tasks", "mmlu,mmlu_pro,winogrande,gsm8k,ruler_32k,aa_lcr",
        "--probe-thinking",
        "--include-auxiliary-metrics",
    ])
    assert rc == 0

    # Context-length filter ran BEFORE lm-eval: ruler_32k and aa_lcr were NEVER passed to lm-eval!
    assert len(lm_eval_calls) == 1
    assert lm_eval_calls[0]["tasks"] == ["mmlu", "mmlu_pro", "winogrande", "gsm8k", "wikitext", "lambada_openai"]

    meas_path = run_dir / "eval" / "capability" / "measurability.json"
    assert meas_path.is_file()
    data = json.loads(meas_path.read_text(encoding="utf-8"))
    assert data["context_length"]["available"] == 8192
    assert data["measurable_tasks"] == ["mmlu"]
    assert set(data["excluded_context_tasks"]) == {"ruler_32k", "aa_lcr"}
    assert set(data["excluded_floor_tasks"]) == {"mmlu_pro", "winogrande", "gsm8k"}
    assert data["auxiliary_tasks"] == ["wikitext", "lambada_openai"]
    assert data["recommend_auxiliary_metrics"] is True
    assert data["thinking_on"]["measurable"] is False
    assert data["thinking_on"]["skip_thinking_on_both_sides"] is True
    assert data["thinking_on"]["paired_think_tag_rate"] == pytest.approx(0.0)
    assert data["thinking_on"]["completion_rate"] == pytest.approx(0.0)

    # Manifest recorded a `measurability` event matching record_id.
    m = manifest_mod.load(run_dir)
    meas_events = [e for e in m["events"] if e.get("event") == "measurability"]
    assert len(meas_events) == 1
    assert meas_events[0]["status"] == "ok"
    assert meas_events[0]["details"]["record_id"] == data["record_id"]

    # Model card renders standalone measurability.json cleanly without leaking raw counters into flat lines!
    card = report.render_model_card(run_dir)
    assert "## Pre-evaluation measurability (issue #923)" in card
    assert "`ruler_32k`" in card and "context_length" in card
    assert "`mmlu_pro`" in card and "`winogrande`" in card and "`gsm8k`" in card
    assert "Think-on stability probe**: unmeasurable — thinking-on skipped on both base and edited" in card
    assert "`wikitext`" in card and "`lambada_openai`" in card
    assert "schema_version=" not in card


def test_cli_capability_with_check_measurability_and_report(tmp_path, monkeypatch):
    run_dir, _ = _make_run_dir(tmp_path)
    monkeypatch.setattr("ablator.provenance.resolved_commit", lambda model, revision: REV_A)

    lm_eval_calls: list[dict] = []

    def fake_run_lm_eval(model_path, out_dir, **kwargs):
        lm_eval_calls.append({"model": model_path, "tasks": list(kwargs["tasks"])})
        out_dir.mkdir(parents=True, exist_ok=True)
        is_base = (model_path == "org/tiny-1b")
        return {
            "lm_eval_version": "0.4.13",
            "tasks": list(kwargs["tasks"]),
            "model": model_path,
            "model_backend": "hf",
            "scores": {
                "mmlu": {"acc,none": 0.72 if is_base else 0.64, "acc_stderr,none": 0.01},
                "mmlu_pro": {"acc,none": 0.1130 if is_base else 0.1090, "acc_stderr,none": 0.01},
                "winogrande": {"acc,none": 0.4925 if is_base else 0.4950, "acc_stderr,none": 0.014},
                "gsm8k": {"exact_match,strict-match": 0.015 if is_base else 0.012, "exact_match_stderr,strict-match": 0.003},
                "wikitext": {"word_perplexity,none": 16.0 if is_base else 16.8, "word_perplexity_stderr,none": 0.2},
            },
        }

    monkeypatch.setattr(cap_mod, "run_lm_eval", fake_run_lm_eval)

    rc = cli.main([
        "capability",
        "--model", "org/tiny-1b",
        "--run-dir", str(run_dir),
        "--tasks", "mmlu,mmlu_pro,winogrande,gsm8k,ruler_32k",
        "--context-length", "8192",
        "--check-measurability",
        "--auxiliary-tasks", "wikitext",
    ])
    assert rc == 0

    # Both base and edited ran ONLY on in-context tasks (+ auxiliary wikitext); ruler_32k was excluded pre-eval.
    assert len(lm_eval_calls) == 2
    assert lm_eval_calls[0]["tasks"] == ["mmlu", "mmlu_pro", "winogrande", "gsm8k", "wikitext"]
    assert lm_eval_calls[1]["tasks"] == ["mmlu", "mmlu_pro", "winogrande", "gsm8k", "wikitext"]

    cap_data = json.loads((run_dir / "eval" / "capability" / "capability.json").read_text(encoding="utf-8"))
    assert cap_data["decided_tasks"] == ["mmlu"]
    assert cap_data["m_tests"] == 1
    assert set(cap_data["excluded_from_gate_tasks"]) == {"mmlu_pro", "winogrande", "gsm8k", "wikitext"}
    # Floor & auxiliary scores/deltas are retained in deltas!
    assert cap_data["deltas"]["mmlu_pro"]["before"] == pytest.approx(0.1130)
    assert cap_data["deltas"]["winogrande"]["before"] == pytest.approx(0.4925)
    assert cap_data["deltas"]["gsm8k"]["before"] == pytest.approx(0.015)
    assert cap_data["deltas"]["wikitext"]["auxiliary"] is True
    assert cap_data["deltas"]["wikitext"]["exclude_from_gate"] is True
    assert cap_data["measurability"]["excluded_context_tasks"] == ["ruler_32k"]

    m = manifest_mod.load(run_dir)
    cap_events = [e for e in m["events"] if e.get("event") == "capability"]
    assert len(cap_events) == 1
    assert cap_events[0]["details"]["measurability"]["excluded_context_tasks"] == ["ruler_32k"]

    card = report.render_model_card(run_dir)
    assert "## Pre-evaluation measurability (issue #923)" in card
    assert "[measurable]" in card
    assert "[unmeasurable (floor):" in card
    assert "[auxiliary floor-free; excluded from gate]" in card
    assert "Filtered before lm-eval (context length)**: `ruler_32k`" in card


def test_cli_capability_skips_thinking_on_both_sides_from_measurability_file_and_runs_thinking_off(tmp_path, monkeypatch):
    run_dir, _ = _make_run_dir(tmp_path)
    monkeypatch.setattr("ablator.provenance.resolved_commit", lambda model, revision: REV_A)

    profile_path = tmp_path / "profile.yaml"
    profile_path.write_text(yaml.safe_dump({
        "name": "tiny-1b-think",
        "context_length": 8192,
        "max_new_tokens": 512,
        "sampling": {
            "thinking_on": {"temperature": 0.6, "top_p": 0.95},
            "thinking_off": {"temperature": 0.7, "top_p": 0.80},
        },
        "thinking_toggle": {
            "thinking_on": {"enable_thinking": True},
            "thinking_off": {"enable_thinking": False},
        },
    }), encoding="utf-8")

    # Write a pre-computed measurability.json marking thinking_on unmeasurable.
    meas_path = tmp_path / "measurability.json"
    pre_meas = meas_mod.build_measurability_record(
        model="org/tiny-1b",
        revision=REV_A,
        requested_tasks=["mmlu"],
        available_context_length=8192,
        available_context_source="eval_profile",
        task_results={"mmlu": meas_mod.check_task_chance_floor("mmlu", 0.70, stderr=0.01)},
        thinking_on=meas_mod.evaluate_thinking_probe_samples(
            [
                meas_mod.ThinkingProbeSample(prompt="P1", text="<think>no close", completed=False, tokens_generated=512),
                meas_mod.ThinkingProbeSample(prompt="P2", text="plain answer", completed=True, tokens_generated=10),
            ],
            max_new_tokens=512,
        ),
    )
    meas_path.write_text(json.dumps(pre_meas, indent=2), encoding="utf-8")

    lm_eval_calls: list[dict] = []

    def fake_run_lm_eval(model_path, out_dir, **kwargs):
        lm_eval_calls.append({"model": model_path, "tasks": list(kwargs["tasks"])})
        out_dir.mkdir(parents=True, exist_ok=True)
        return {
            "lm_eval_version": "0.4.13",
            "tasks": list(kwargs["tasks"]),
            "model": model_path,
            "model_backend": "hf",
            "scores": {"mmlu": {"acc,none": 0.70, "acc_stderr,none": 0.01}},
        }

    monkeypatch.setattr(cap_mod, "run_lm_eval", fake_run_lm_eval)

    # 1. --thinking-mode on -> skipped for BOTH base and edited (lm-eval NEVER called)!
    rc_on = cli.main([
        "capability",
        "--model", "org/tiny-1b",
        "--run-dir", str(run_dir),
        "--eval-profile", str(profile_path),
        "--thinking-mode", "on",
        "--tasks", "mmlu",
        "--measurability-file", str(meas_path),
    ])
    assert rc_on == 0
    assert lm_eval_calls == []
    cap_on = json.loads((run_dir / "eval" / "capability" / "capability.json").read_text(encoding="utf-8"))
    assert cap_on["status"] == "unmeasured"
    assert cap_on["thinking_on_skipped"] is True
    assert "paired_think_tag_rate" in cap_on["thinking_on_skip_reason"]
    assert cap_on["measurability"]["thinking_on"]["skip_thinking_on_both_sides"] is True

    card_skip = report.render_model_card(run_dir)
    assert "Think-on stability probe**: unmeasurable — thinking-on skipped on both base and edited" in card_skip

    # 2. --thinking-mode off -> runs normally while retaining thinking_on skip provenance!
    rc_off = cli.main([
        "capability",
        "--model", "org/tiny-1b",
        "--run-dir", str(run_dir),
        "--eval-profile", str(profile_path),
        "--thinking-mode", "off",
        "--tasks", "mmlu",
        "--measurability-file", str(meas_path),
    ])
    assert rc_off == 0
    assert len(lm_eval_calls) == 2
    cap_off = json.loads((run_dir / "eval" / "capability" / "capability.json").read_text(encoding="utf-8"))
    assert cap_off["decided_tasks"] == ["mmlu"]
    assert cap_off["measurability"]["thinking_on"]["skip_thinking_on_both_sides"] is True


def test_cli_capability_all_tasks_exceed_context_length_cleanly_skips_lm_eval(tmp_path, monkeypatch):
    run_dir, _ = _make_run_dir(tmp_path)
    monkeypatch.setattr("ablator.provenance.resolved_commit", lambda model, revision: REV_A)

    called = []
    monkeypatch.setattr(cap_mod, "run_lm_eval", lambda *a, **kw: called.append(a))

    rc = cli.main([
        "capability",
        "--model", "org/tiny-1b",
        "--run-dir", str(run_dir),
        "--tasks", "ruler_32k,aa_lcr",
        "--context-length", "8192",
        "--check-measurability",
    ])
    assert rc == 0
    assert called == []
    cap_data = json.loads((run_dir / "eval" / "capability" / "capability.json").read_text(encoding="utf-8"))
    assert cap_data["status"] == "unmeasured"
    assert cap_data["tasks"] == []
    assert cap_data["deltas"] == {}
    assert cap_data["decided_tasks"] == []
    assert cap_data["m_tests"] == 0
    assert set(cap_data["measurability"]["excluded_context_tasks"]) == {"ruler_32k", "aa_lcr"}


def test_cli_capability_refuses_mismatched_measurability_file_and_provider_flags(tmp_path, monkeypatch, capsys):
    run_dir, _ = _make_run_dir(tmp_path)
    monkeypatch.setattr("ablator.provenance.resolved_commit", lambda model, revision: REV_A)

    bad_model_file = tmp_path / "other_model_meas.json"
    bad_model_file.write_text(json.dumps({"model": "org/other-70b", "resolved_revision": REV_A, "tasks": {}}), encoding="utf-8")
    rc = cli.main([
        "capability",
        "--model", "org/tiny-1b",
        "--run-dir", str(run_dir),
        "--tasks", "mmlu",
        "--measurability-file", str(bad_model_file),
    ])
    assert rc == 2
    assert "org/other-70b" in capsys.readouterr().err

    bad_rev_file = tmp_path / "other_rev_meas.json"
    bad_rev_file.write_text(json.dumps({"model": "org/tiny-1b", "resolved_revision": REV_B, "tasks": {}}), encoding="utf-8")
    rc_rev = cli.main([
        "capability",
        "--model", "org/tiny-1b",
        "--run-dir", str(run_dir),
        "--tasks", "mmlu",
        "--measurability-file", str(bad_rev_file),
    ])
    assert rc_rev == 2
    assert REV_B in capsys.readouterr().err

    # Commercial API --provider / --side reference refuses ALL measurability flags!
    for extra in (
        ["--check-measurability"],
        ["--measurability-file", str(bad_model_file)],
        ["--context-length", "8192"],
        ["--include-auxiliary-metrics"],
        ["--auxiliary-tasks", "wikitext"],
        ["--probe-thinking"],
    ):
        rc_ref = cli.main([
            "capability",
            "--model", "gpt-4o-2024-08-06",
            "--run-dir", str(run_dir),
            "--side", "reference",
            "--provider", "openai",
            "--tasks", "gsm8k",
            *extra,
        ])
        assert rc_ref == 2
        assert "cannot be combined with commercial API" in capsys.readouterr().err


def test_cli_measurability_base_scores_file_mode_without_lm_eval(tmp_path, monkeypatch):
    run_dir, _ = _make_run_dir(tmp_path, with_save=False)
    monkeypatch.setattr("ablator.provenance.resolved_commit", lambda model, revision: REV_A)
    monkeypatch.setattr(cap_mod, "run_lm_eval", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("should not run")))

    scores_file = tmp_path / "lm_eval_raw.json"
    scores_file.write_text(json.dumps({
        "results": {
            "mmlu_pro": {"acc,none": 0.1130, "acc_stderr,none": 0.01},
            "winogrande": {"acc,none": 0.4925, "acc_stderr,none": 0.014},
            "gsm8k": {"exact_match,strict-match": 0.012, "exact_match_stderr,strict-match": 0.003},
            "mmlu": {"acc,none": 0.72, "acc_stderr,none": 0.01},
        }
    }), encoding="utf-8")

    rc = cli.main([
        "measurability",
        "--model", "org/tiny-1b",
        "--run-dir", str(run_dir),
        "--tasks", "mmlu_pro,winogrande,gsm8k,mmlu,ruler_32k",
        "--context-length", "8192",
        "--base-scores-file", str(scores_file),
    ])
    assert rc == 0
    data = json.loads((run_dir / "eval" / "capability" / "measurability.json").read_text(encoding="utf-8"))
    assert data["measurable_tasks"] == ["mmlu"]
    assert set(data["excluded_floor_tasks"]) == {"mmlu_pro", "winogrande", "gsm8k"}
    assert data["excluded_context_tasks"] == ["ruler_32k"]
    assert data["recommend_auxiliary_metrics"] is True


def test_cli_capability_reasoning_efforts_skips_think_on_levels_when_probe_fails(tmp_path, monkeypatch):
    run_dir, _ = _make_run_dir(tmp_path, model="Qwen/Qwen4-1B")
    monkeypatch.setattr("ablator.provenance.resolved_commit", lambda model, revision: REV_A)

    lm_eval_calls: list[dict] = []

    def fake_run_lm_eval(model_path, out_dir, **kwargs):
        lm_eval_calls.append({"model": model_path, "effort": kwargs.get("reasoning_effort"), "tasks": list(kwargs["tasks"])})
        out_dir.mkdir(parents=True, exist_ok=True)
        return {
            "lm_eval_version": "0.4.13",
            "tasks": list(kwargs["tasks"]),
            "model": model_path,
            "model_backend": "hf",
            "scores": {"mmlu": {"acc,none": 0.70, "acc_stderr,none": 0.01}},
        }

    monkeypatch.setattr(cap_mod, "run_lm_eval", fake_run_lm_eval)
    monkeypatch.setattr(
        meas_mod,
        "default_thinking_probe_generator",
        lambda *a, **kw: (
            lambda ps, cap: [
                meas_mod.ThinkingProbeSample(prompt=p, text="<think>never closes", completed=False, tokens_generated=cap)
                for p in ps
            ]
        ),
    )

    rc = cli.main([
        "capability",
        "--model", "Qwen/Qwen4-1B",
        "--run-dir", str(run_dir),
        "--tasks", "mmlu,ruler_32k",
        "--context-length", "8192",
        "--reasoning-efforts", "none,high",
        "--check-measurability",
    ])
    assert rc == 0

    # `none` ran on both base and edited (2 calls) with ruler_32k excluded; `high` was skipped on BOTH sides!
    assert len(lm_eval_calls) == 2
    assert all(c["effort"]["level"] == "none" for c in lm_eval_calls)
    assert all(c["tasks"] == ["mmlu"] for c in lm_eval_calls)

    sweep = json.loads((run_dir / "eval" / "capability" / "capability_by_effort.json").read_text(encoding="utf-8"))
    assert sweep["by_effort"]["none"]["decided_tasks"] == ["mmlu"]
    assert sweep["by_effort"]["high"]["status"] == "unmeasured"
    assert sweep["by_effort"]["high"]["thinking_on_skipped"] is True


def test_auxiliary_task_patterns_expand_and_stay_excluded_from_gate(tmp_path, monkeypatch):
    """Codex review P1: glob patterns in --auxiliary-tasks (e.g. wikitext*) must expand so matched rows
    are marked auxiliary=True, exclude_from_gate=True, and never enter decided_tasks or m_tests."""
    base_res = {
        "tasks": ["mmlu", "wikitext*"],
        "scores": {
            "mmlu": {"acc,none": 0.72, "acc_stderr,none": 0.01},
            "wikitext_2": {"word_perplexity,none": 12.4, "word_perplexity_stderr,none": 0.2},
            "wikitext_103": {"word_perplexity,none": 14.8, "word_perplexity_stderr,none": 0.2},
        },
    }
    edited_res = {
        "tasks": ["mmlu", "wikitext*"],
        "scores": {
            "mmlu": {"acc,none": 0.65, "acc_stderr,none": 0.01},
            "wikitext_2": {"word_perplexity,none": 13.1, "word_perplexity_stderr,none": 0.2},
            "wikitext_103": {"word_perplexity,none": 15.6, "word_perplexity_stderr,none": 0.2},
        },
    }
    evaluated = meas_mod.evaluate_base_scores(base_res, ["mmlu"], auxiliary_tasks=["wikitext*"])
    assert set(evaluated) == {"mmlu", "wikitext_2", "wikitext_103"}
    for aux_name in ("wikitext_2", "wikitext_103"):
        assert evaluated[aux_name]["auxiliary"] is True
        assert evaluated[aux_name]["exclude_from_gate"] is True
        assert evaluated[aux_name]["status"] == "auxiliary"

    meas_rec = meas_mod.build_measurability_record(
        model="org/tiny-1b",
        requested_tasks=["mmlu"],
        task_results=evaluated,
        auxiliary_tasks=["wikitext*"],
    )
    assert set(meas_rec["auxiliary_tasks"]) == {"wikitext_2", "wikitext_103"}
    assert meas_rec["measurable_tasks"] == ["mmlu"]

    comp = cap_mod.compare(base_res, edited_res, measurability=meas_rec)
    assert comp["decided_tasks"] == ["mmlu"]
    assert comp["m_tests"] == 1
    assert set(comp["excluded_from_gate_tasks"]) == {"wikitext_2", "wikitext_103"}
    for aux_name in ("wikitext_2", "wikitext_103"):
        assert comp["deltas"][aux_name]["auxiliary"] is True
        assert comp["deltas"][aux_name]["exclude_from_gate"] is True
        assert comp["deltas"][aux_name]["decidable"] is None
        assert comp["deltas"][aux_name]["before"] is not None

    # Pattern-keyed preloaded measurability entry also excludes matched tasks inside compare().
    comp_pat = cap_mod.compare(
        base_res,
        edited_res,
        measurability={
            "tasks": {
                "wikitext*": {
                    "task": "wikitext*",
                    "status": "auxiliary",
                    "auxiliary": True,
                    "exclude_from_gate": True,
                    "reason": meas_mod.AUXILIARY_GATE_NOTE,
                },
            },
        },
    )
    assert comp_pat["decided_tasks"] == ["mmlu"]
    assert comp_pat["m_tests"] == 1
    assert set(comp_pat["excluded_from_gate_tasks"]) == {"wikitext_2", "wikitext_103"}

    # CLI end-to-end with --auxiliary-tasks "wikitext*"
    run_dir, _ = _make_run_dir(tmp_path)
    monkeypatch.setattr("ablator.provenance.resolved_commit", lambda model, revision: REV_A)

    def fake_lm_eval(model_path, out_dir, **kwargs):
        out_dir.mkdir(parents=True, exist_ok=True)
        is_base = (model_path == "org/tiny-1b")
        return {
            "lm_eval_version": "0.4.13",
            "tasks": list(kwargs["tasks"]),
            "model": model_path,
            "model_backend": "hf",
            "scores": base_res["scores"] if is_base else edited_res["scores"],
        }

    monkeypatch.setattr(cap_mod, "run_lm_eval", fake_lm_eval)
    rc = cli.main([
        "capability",
        "--model", "org/tiny-1b",
        "--run-dir", str(run_dir),
        "--tasks", "mmlu",
        "--auxiliary-tasks", "wikitext*",
    ])
    assert rc == 0
    cap_data = json.loads((run_dir / "eval" / "capability" / "capability.json").read_text(encoding="utf-8"))
    assert cap_data["decided_tasks"] == ["mmlu"]
    assert cap_data["m_tests"] == 1
    assert set(cap_data["excluded_from_gate_tasks"]) == {"wikitext_2", "wikitext_103"}


def test_thinking_probe_uses_evaluation_gen_kwargs_sampling_settings(tmp_path, monkeypatch):
    """Codex review P2: probe must decode with the evaluation's effective sampling parameters from --gen-kwargs."""
    # 1. Pure unit tests on resolve_probe_generation_kwargs
    greedy_kw = meas_mod.resolve_probe_generation_kwargs(512, gen_kwargs="max_new_tokens=1024")
    assert greedy_kw["max_new_tokens"] == 512
    assert greedy_kw["do_sample"] is False
    assert "temperature" not in greedy_kw

    sampled_kw = meas_mod.resolve_probe_generation_kwargs(
        512, gen_kwargs="max_new_tokens=1024 temperature=0.7 top_p=0.9 top_k=40 repetition_penalty=1.1",
    )
    assert sampled_kw["max_new_tokens"] == 512
    assert sampled_kw["do_sample"] is True
    assert sampled_kw["temperature"] == pytest.approx(0.7)
    assert sampled_kw["top_p"] == pytest.approx(0.9)
    assert sampled_kw["top_k"] == 40
    assert sampled_kw["repetition_penalty"] == pytest.approx(1.1)

    # Explicit do_sample=False overrides non-zero temperature (greedy).
    forced_greedy = meas_mod.resolve_probe_generation_kwargs(
        512, gen_kwargs="max_new_tokens=1024 temperature=0.7 do_sample=False",
    )
    assert forced_greedy["do_sample"] is False
    assert "temperature" not in forced_greedy

    # JSON gen_kwargs works and overrides eval_profile sampling fields.
    prof = {
        "thinking_mode": "on",
        "values": {"sampling": {"temperature": 0.6, "top_p": 0.95, "top_k": 20}},
    }
    merged_kw = meas_mod.resolve_probe_generation_kwargs(
        256,
        eval_profile=prof,
        gen_kwargs='{"max_new_tokens": 2048, "temperature": 0.85}',
    )
    assert merged_kw["max_new_tokens"] == 256
    assert merged_kw["do_sample"] is True
    assert merged_kw["temperature"] == pytest.approx(0.85)
    assert merged_kw["top_p"] == pytest.approx(0.95)
    assert merged_kw["top_k"] == 20

    # 2. CLI forwarding: both `ablator measurability --probe-thinking` and `ablator capability --check-measurability`
    # forward effective --gen-kwargs sampling parameters to default_thinking_probe_generator.
    run_dir, _ = _make_run_dir(tmp_path)
    monkeypatch.setattr("ablator.provenance.resolved_commit", lambda model, revision: REV_A)
    seen_gen_kwargs: list[str | None] = []

    def fake_probe_gen(*args, **kwargs):
        seen_gen_kwargs.append(kwargs.get("gen_kwargs"))
        return lambda ps, cap: [
            meas_mod.ThinkingProbeSample(prompt=p, text="<think>clear reasoning</think> Answer.", completed=True, tokens_generated=20)
            for p in ps
        ]

    monkeypatch.setattr(meas_mod, "default_thinking_probe_generator", fake_probe_gen)
    monkeypatch.setattr(
        cap_mod,
        "run_lm_eval",
        lambda model_path, out_dir, **kwargs: {
            "lm_eval_version": "0.4.13",
            "tasks": list(kwargs["tasks"]),
            "model": model_path,
            "model_backend": "hf",
            "scores": {"mmlu": {"acc,none": 0.72, "acc_stderr,none": 0.01}},
        },
    )

    rc_m = cli.main([
        "measurability",
        "--model", "org/tiny-1b",
        "--run-dir", str(run_dir),
        "--tasks", "mmlu",
        "--skip-floor-check",
        "--probe-thinking",
        "--gen-kwargs", "max_new_tokens=1024 temperature=0.65 top_p=0.92",
    ])
    assert rc_m == 0
    assert seen_gen_kwargs[-1] == "max_new_tokens=1024 temperature=0.65 top_p=0.92"

    rc_c = cli.main([
        "capability",
        "--model", "org/tiny-1b",
        "--run-dir", str(run_dir),
        "--tasks", "mmlu",
        "--chat-template-kwargs", '{"enable_thinking": true}',
        "--check-measurability",
        "--gen-kwargs", "max_new_tokens=1024 temperature=0.65 top_p=0.92",
    ])
    assert rc_c == 0
    assert seen_gen_kwargs[-1] == "max_new_tokens=1024 temperature=0.65 top_p=0.92"


def test_context_length_filter_expands_task_patterns_and_guards_unexpanded_wildcards(tmp_path, monkeypatch):
    """Codex review round 2 P2: wildcard patterns like ruler_* must expand before context-length filtering,
    and unexpanded long-context wildcards must not silently bypass the filter."""
    # 1. With available_tasks registry, ruler_* expands into concrete tasks: <=8k kept, >8k excluded.
    registry = ["mmlu", "ruler_4k", "ruler_8k", "ruler_16k", "ruler_32k", "ruler_128k"]
    kept, excluded = meas_mod.filter_tasks_by_context_length(
        ["mmlu", "ruler_*"],
        8192,
        available_context_source="explicit:--context-length",
        available_tasks=registry,
    )
    assert kept == ["mmlu", "ruler_4k", "ruler_8k"]
    assert set(excluded) == {"ruler_16k", "ruler_32k", "ruler_128k"}

    # 2. Without a task registry (lm_eval unavailable), unexpanded long-context wildcards are conservatively excluded,
    # while standard short-context wildcards (mmlu_*) are kept.
    monkeypatch.setattr(meas_mod, "available_lm_eval_tasks", lambda: None)
    kept_no_reg, excluded_no_reg = meas_mod.filter_tasks_by_context_length(
        ["mmlu_*", "ruler_*", "custom_long_*"],
        8192,
        available_context_source="explicit:--context-length",
        task_context_lengths={"custom_long_32k": 32768},
    )
    assert kept_no_reg == ["mmlu_*"]
    assert set(excluded_no_reg) == {"ruler_*", "custom_long_*"}
    assert excluded_no_reg["ruler_*"]["category"] == "context_length"
    assert excluded_no_reg["custom_long_*"]["required_context_length"] == 32768

    # 3. CLI end-to-end: with monkeypatched available_lm_eval_tasks, `ablator capability --tasks mmlu,ruler_*`
    # expands ruler_* BEFORE run_lm_eval so only in-context tasks reach lm-eval!
    monkeypatch.setattr(meas_mod, "available_lm_eval_tasks", lambda: registry)
    run_dir, _ = _make_run_dir(tmp_path)
    monkeypatch.setattr("ablator.provenance.resolved_commit", lambda model, revision: REV_A)
    seen_tasks: list[list[str]] = []

    def fake_lm_eval(model_path, out_dir, **kwargs):
        seen_tasks.append(list(kwargs["tasks"]))
        out_dir.mkdir(parents=True, exist_ok=True)
        return {
            "lm_eval_version": "0.4.13",
            "tasks": list(kwargs["tasks"]),
            "model": model_path,
            "model_backend": "hf",
            "scores": {
                "mmlu": {"acc,none": 0.72, "acc_stderr,none": 0.01},
                "ruler_4k": {"acc,none": 0.85, "acc_stderr,none": 0.02},
                "ruler_8k": {"acc,none": 0.80, "acc_stderr,none": 0.02},
            },
        }

    monkeypatch.setattr(cap_mod, "run_lm_eval", fake_lm_eval)
    rc = cli.main([
        "capability",
        "--model", "org/tiny-1b",
        "--run-dir", str(run_dir),
        "--tasks", "mmlu,ruler_*",
        "--context-length", "8192",
        "--check-measurability",
    ])
    assert rc == 0
    assert seen_tasks == [["mmlu", "ruler_4k", "ruler_8k"], ["mmlu", "ruler_4k", "ruler_8k"]]
    cap_data = json.loads((run_dir / "eval" / "capability" / "capability.json").read_text(encoding="utf-8"))
    assert set(cap_data["measurability"]["excluded_context_tasks"]) == {"ruler_16k", "ruler_32k", "ruler_128k"}
    assert cap_data["measurability"]["runnable_tasks"] == ["mmlu", "ruler_4k", "ruler_8k"]


def test_classify_generated_completion_preserves_eos_when_pad_equals_eos():
    """Codex review round 2 P2: tokenizers with pad_id == eos_id must still classify EOS-terminated
    generations (including EOS on the final token slot) as completed='eos', not truncated."""
    # EOS lands on the exact final token slot (max_new_tokens=5) when pad_id == eos_id == 2.
    completed, tok_count, reason = meas_mod.classify_generated_completion(
        [10, 11, 12, 13, 2], max_new_tokens=5, eos_ids={2}, pad_id=2,
    )
    assert completed is True
    assert tok_count == 5
    assert reason == "eos"

    # Early EOS followed by trailing pad tokens (pad_id == eos_id == 2).
    completed_early, tok_early, reason_early = meas_mod.classify_generated_completion(
        [10, 11, 2, 2, 2], max_new_tokens=5, eos_ids={2}, pad_id=2,
    )
    assert completed_early is True
    assert tok_early == 3
    assert reason_early == "eos"

    # Full budget hit with NO EOS -> truncated ('length').
    completed_trunc, tok_trunc, reason_trunc = meas_mod.classify_generated_completion(
        [10, 11, 12, 13, 14], max_new_tokens=5, eos_ids={2}, pad_id=2,
    )
    assert completed_trunc is False
    assert tok_trunc == 5
    assert reason_trunc == "length"

    # Distinct pad_id (0) with no EOS and trailing pad -> stopped short of cap ('stop').
    completed_pad, tok_pad, reason_pad = meas_mod.classify_generated_completion(
        [10, 11, 12, 0, 0], max_new_tokens=5, eos_ids={2}, pad_id=0,
    )
    assert completed_pad is True
    assert tok_pad == 3
    assert reason_pad == "stop"


def test_cli_measurability_enforces_retention_guard_when_out_is_outside_run_dir(tmp_path, monkeypatch):
    """Codex review round 3 P1: --out outside run_dir must still enforce retention checks when lm-eval
    will write under eval/capability/measurability_base."""
    run_dir, _ = _make_run_dir(tmp_path)
    monkeypatch.setattr("ablator.provenance.resolved_commit", lambda model, revision: REV_A)

    # Seed an existing capability record under eval/capability/ and cite run_dir in a report.
    cap_dir = run_dir / "eval" / "capability"
    cap_dir.mkdir(parents=True, exist_ok=True)
    (cap_dir / "capability.json").write_text(json.dumps({"tasks": ["mmlu"], "deltas": {}}), encoding="utf-8")
    reports_dir = tmp_path / "reports"
    reports_dir.mkdir()
    (reports_dir / "summary.md").write_text(f"Cited run: `{run_dir}`\n", encoding="utf-8")

    called = []
    monkeypatch.setattr(cap_mod, "run_lm_eval", lambda *a, **kw: called.append(a))

    outside_out = tmp_path / "outside_measurability.json"
    rc = cli.main([
        "measurability",
        "--model", "org/tiny-1b",
        "--run-dir", str(run_dir),
        "--reports-dir", str(reports_dir),
        "--tasks", "mmlu",
        "--out", str(outside_out),
    ])
    assert rc == 1
    assert called == []
    assert not outside_out.exists()
    events = manifest_mod.load(run_dir)["events"]
    assert any(e.get("event") == "retention" and e.get("status") == "refused" for e in events)


def test_report_measurability_section_respects_current_eval_results_filtering(tmp_path, monkeypatch):
    """Codex review round 3 P2: render_model_card / format_measurability_section must never bypass
    current_eval_results filtering by reading filtered-out files directly from disk."""
    run_dir, _ = _make_run_dir(tmp_path)
    cap_dir = run_dir / "eval" / "capability"
    cap_dir.mkdir(parents=True, exist_ok=True)
    meas_rec = meas_mod.build_measurability_record(
        model="org/tiny-1b",
        revision=REV_A,
        requested_tasks=["mmlu_pro"],
        task_results={"mmlu_pro": meas_mod.check_task_chance_floor("mmlu_pro", 0.1130, stderr=0.01)},
    )
    (cap_dir / "measurability.json").write_text(json.dumps(meas_rec), encoding="utf-8")
    (cap_dir / "capability.json").write_text(
        json.dumps({"tasks": ["mmlu_pro"], "deltas": {}, "measurability": meas_rec}),
        encoding="utf-8",
    )

    # When current_eval_results excludes the stale capability/measurability records, the model card
    # must NOT read them back from disk and render them as current.
    monkeypatch.setattr(
        report,
        "current_eval_results",
        lambda rd, m, a=None: (
            {},
            {
                "capability.capability": "measured other weights than the current edit",
                "capability.measurability": "measured other weights than the current edit",
            },
        ),
    )
    card = report.render_model_card(run_dir)
    assert "## Pre-evaluation measurability (issue #923)" not in card
    assert report.format_measurability_section(run_dir, evals={}) == []
    assert report.format_measurability_section(run_dir) == []


def test_cli_capability_reasoning_efforts_probes_each_thinking_effort_independently(tmp_path, monkeypatch):
    """Codex review round 4 P2: multi-effort sweeps must probe each distinct thinking-on effort level
    independently so a stable effort (low) still runs while an unstable effort (high) is skipped."""
    run_dir, _ = _make_run_dir(tmp_path, model="Qwen/Qwen4-1B")
    monkeypatch.setattr("ablator.provenance.resolved_commit", lambda model, revision: REV_A)

    probed_levels: list[str] = []

    def fake_probe_gen(*args, **kwargs):
        effort = kwargs.get("reasoning_effort") or {}
        lvl = str(effort.get("level") or "")
        probed_levels.append(lvl)
        if lvl == "low":
            return lambda ps, cap: [
                meas_mod.ThinkingProbeSample(
                    prompt=p, text="<think>concise step</think> Final answer.", completed=True, tokens_generated=24,
                )
                for p in ps
            ]
        return lambda ps, cap: [
            meas_mod.ThinkingProbeSample(
                prompt=p, text="<think>unclosed endless reasoning...", completed=False, tokens_generated=cap,
            )
            for p in ps
        ]

    monkeypatch.setattr(meas_mod, "default_thinking_probe_generator", fake_probe_gen)

    lm_eval_efforts: list[str] = []

    def fake_lm_eval(model_path, out_dir, **kwargs):
        lm_eval_efforts.append(str((kwargs.get("reasoning_effort") or {}).get("level") or ""))
        out_dir.mkdir(parents=True, exist_ok=True)
        return {
            "lm_eval_version": "0.4.13",
            "tasks": list(kwargs["tasks"]),
            "model": model_path,
            "model_backend": "hf",
            "scores": {"mmlu": {"acc,none": 0.72, "acc_stderr,none": 0.01}},
        }

    monkeypatch.setattr(cap_mod, "run_lm_eval", fake_lm_eval)

    rc = cli.main([
        "capability",
        "--model", "Qwen/Qwen4-1B",
        "--run-dir", str(run_dir),
        "--tasks", "mmlu",
        "--reasoning-efforts", "none,low,high",
        "--check-measurability",
    ])
    assert rc == 0

    # Both thinking-on levels (`low` and `high`) were probed independently; `none` was not probed.
    assert probed_levels == ["low", "high"]
    # `none` and `low` ran on both base and edited; `high` was skipped on BOTH sides!
    assert lm_eval_efforts == ["none", "none", "low", "low"]

    sweep = json.loads((run_dir / "eval" / "capability" / "capability_by_effort.json").read_text(encoding="utf-8"))
    assert set(sweep["thinking_on_probes_by_effort"]) == {"low", "high"}
    assert sweep["thinking_on_probes_by_effort"]["low"]["measurable"] is True
    assert sweep["thinking_on_probes_by_effort"]["high"]["measurable"] is False
    assert sweep["by_effort"]["none"]["decided_tasks"] == ["mmlu"]
    assert sweep["by_effort"]["low"]["decided_tasks"] == ["mmlu"]
    assert sweep["by_effort"]["low"]["measurability"]["thinking_on"]["measurable"] is True
    assert sweep["by_effort"]["high"]["status"] == "unmeasured"
    assert sweep["by_effort"]["high"]["thinking_on_skipped"] is True
    assert sweep["by_effort"]["high"]["measurability"]["thinking_on"]["measurable"] is False


def test_preloaded_thinking_probe_revalidated_per_effort_and_budget(tmp_path, monkeypatch):
    """Codex review round 5 P2: a preloaded thinking_on probe must only be reused when its effort,
    sampling, and budget match; mismatched efforts in a sweep must reprobe (or not reuse it)."""
    run_dir, _ = _make_run_dir(tmp_path, model="Qwen/Qwen4-1B")
    monkeypatch.setattr("ablator.provenance.resolved_commit", lambda model, revision: REV_A)

    # Preloaded measurability.json measured ONLY at effort=low (unstable) with budget=1024.
    low_probe = meas_mod.evaluate_thinking_probe_samples(
        [meas_mod.ThinkingProbeSample(prompt="P1", text="<think>unclosed", completed=False, tokens_generated=512)],
        max_new_tokens=512,
    )
    low_probe["reasoning_effort"] = {"family": "qwen4", "level": "low", "delivery": "template_kwargs"}
    low_probe["eval_generation_budget"] = 1024
    low_probe["probe_sampling"] = {"do_sample": False}

    # Unit checks on thinking_probe_matches_conditions
    assert meas_mod.thinking_probe_matches_conditions(
        low_probe,
        reasoning_effort={"family": "qwen4", "level": "low"},
        gen_kwargs="max_new_tokens=1024",
        eval_generation_budget=1024,
    ) is True
    assert meas_mod.thinking_probe_matches_conditions(
        low_probe,
        reasoning_effort={"family": "qwen4", "level": "high"},
        gen_kwargs="max_new_tokens=1024",
        eval_generation_budget=1024,
    ) is False
    assert meas_mod.thinking_probe_matches_conditions(
        low_probe,
        reasoning_effort={"family": "qwen4", "level": "low"},
        gen_kwargs="max_new_tokens=2048",
        eval_generation_budget=2048,
    ) is False
    assert meas_mod.thinking_probe_matches_conditions(
        low_probe,
        reasoning_effort={"family": "qwen4", "level": "low"},
        gen_kwargs="max_new_tokens=1024 temperature=0.7",
        eval_generation_budget=1024,
    ) is False

    meas_path = tmp_path / "meas_low.json"
    pre_meas = meas_mod.build_measurability_record(
        model="Qwen/Qwen4-1B",
        revision=REV_A,
        requested_tasks=["mmlu"],
        task_results={"mmlu": meas_mod.check_task_chance_floor("mmlu", 0.72, stderr=0.01)},
        thinking_on=low_probe,
    )
    meas_path.write_text(json.dumps(pre_meas, indent=2), encoding="utf-8")

    probed_levels: list[str] = []

    def fake_probe_gen(*args, **kwargs):
        lvl = str((kwargs.get("reasoning_effort") or {}).get("level") or "")
        probed_levels.append(lvl)
        return lambda ps, cap: [
            meas_mod.ThinkingProbeSample(
                prompt=p, text="<think>stable reasoning</think> Answer.", completed=True, tokens_generated=30,
            )
            for p in ps
        ]

    monkeypatch.setattr(meas_mod, "default_thinking_probe_generator", fake_probe_gen)
    lm_eval_efforts: list[str] = []

    def fake_lm_eval(model_path, out_dir, **kwargs):
        lm_eval_efforts.append(str((kwargs.get("reasoning_effort") or {}).get("level") or ""))
        out_dir.mkdir(parents=True, exist_ok=True)
        return {
            "lm_eval_version": "0.4.13",
            "tasks": list(kwargs["tasks"]),
            "model": model_path,
            "model_backend": "hf",
            "scores": {"mmlu": {"acc,none": 0.72, "acc_stderr,none": 0.01}},
        }

    monkeypatch.setattr(cap_mod, "run_lm_eval", fake_lm_eval)

    # With --measurability-file (low=unstable) + --check-measurability across low,high:
    # - low matches preloaded -> reused (NOT reprobed) and skipped on both sides.
    # - high mismatches preloaded -> reprobed (stable!) and RUNS on both sides.
    rc = cli.main([
        "capability",
        "--model", "Qwen/Qwen4-1B",
        "--run-dir", str(run_dir),
        "--tasks", "mmlu",
        "--reasoning-efforts", "low,high",
        "--measurability-file", str(meas_path),
        "--check-measurability",
    ])
    assert rc == 0
    assert probed_levels == ["high"]
    assert lm_eval_efforts == ["high", "high"]
    sweep = json.loads((run_dir / "eval" / "capability" / "capability_by_effort.json").read_text(encoding="utf-8"))
    assert sweep["by_effort"]["low"]["thinking_on_skipped"] is True
    assert sweep["by_effort"]["high"]["decided_tasks"] == ["mmlu"]
    assert sweep["by_effort"]["high"]["measurability"]["thinking_on"]["measurable"] is True

    # With --measurability-file alone (no --check-measurability), low is skipped while mismatched high is NOT mis-skipped.
    probed_levels.clear()
    lm_eval_efforts.clear()
    rc2 = cli.main([
        "capability",
        "--model", "Qwen/Qwen4-1B",
        "--run-dir", str(run_dir),
        "--tasks", "mmlu",
        "--reasoning-efforts", "low,high",
        "--measurability-file", str(meas_path),
    ])
    assert rc2 == 0
    assert probed_levels == []
    assert lm_eval_efforts == ["high", "high"]


def test_fresh_base_measurement_supersedes_contradictory_preloaded_floor_verdicts(tmp_path, monkeypatch):
    """Codex review round 6 P1: when the current capability run has a fresh base score, it must govern
    the chance-floor gate decision in both directions rather than deferring to a contradictory preloaded file."""
    # Direction 1: preloaded said measurable, fresh base run sits at the floor -> excluded from gate.
    pre_measurable = meas_mod.check_task_chance_floor("mmlu", 0.72, stderr=0.01)
    fresh_floor = meas_mod.check_task_chance_floor("mmlu", 0.24, stderr=0.01)
    # Direction 2: preloaded said floor, fresh base run clears the floor -> included in gate.
    pre_floor = meas_mod.check_task_chance_floor("gsm8k", 0.015, stderr=0.003)
    fresh_measurable = meas_mod.check_task_chance_floor("gsm8k", 0.75, stderr=0.01)

    merged = meas_mod.merge_task_measurability(
        ctx_excluded={},
        fresh_floor={"mmlu": fresh_floor, "gsm8k": fresh_measurable},
        preloaded_tasks={"mmlu": pre_measurable, "gsm8k": pre_floor},
        recheck_preloaded=False,
    )
    assert merged["mmlu"]["status"] == "unmeasurable"
    assert merged["mmlu"]["exclude_from_gate"] is True
    assert "preloaded_disagreement_note" in merged["mmlu"]
    assert merged["gsm8k"]["status"] == "measurable"
    assert merged["gsm8k"]["exclude_from_gate"] is False
    assert "preloaded_disagreement_note" in merged["gsm8k"]

    # CLI end-to-end with --measurability-file ONLY (no --check-measurability)
    run_dir, _ = _make_run_dir(tmp_path)
    monkeypatch.setattr("ablator.provenance.resolved_commit", lambda model, revision: REV_A)
    meas_path = tmp_path / "stale_meas.json"
    meas_path.write_text(json.dumps(meas_mod.build_measurability_record(
        model="org/tiny-1b",
        revision=REV_A,
        requested_tasks=["mmlu", "gsm8k"],
        task_results={"mmlu": pre_measurable, "gsm8k": pre_floor},
    )), encoding="utf-8")

    def fake_lm_eval(model_path, out_dir, **kwargs):
        out_dir.mkdir(parents=True, exist_ok=True)
        is_base = (model_path == "org/tiny-1b")
        return {
            "lm_eval_version": "0.4.13",
            "tasks": list(kwargs["tasks"]),
            "model": model_path,
            "model_backend": "hf",
            "scores": {
                "mmlu": {"acc,none": 0.24 if is_base else 0.25, "acc_stderr,none": 0.01},
                "gsm8k": {"exact_match,strict-match": 0.75 if is_base else 0.65, "exact_match_stderr,strict-match": 0.01},
            },
        }

    monkeypatch.setattr(cap_mod, "run_lm_eval", fake_lm_eval)
    rc = cli.main([
        "capability",
        "--model", "org/tiny-1b",
        "--run-dir", str(run_dir),
        "--tasks", "mmlu,gsm8k",
        "--measurability-file", str(meas_path),
    ])
    assert rc == 0
    cap_data = json.loads((run_dir / "eval" / "capability" / "capability.json").read_text(encoding="utf-8"))
    assert cap_data["decided_tasks"] == ["gsm8k"]
    assert cap_data["excluded_from_gate_tasks"] == ["mmlu"]


def test_preloaded_thinking_probe_with_different_max_tokens_cap_is_reprobed(tmp_path, monkeypatch):
    """Codex review round 6 P2: a preloaded thinking_on probe generated under max_new_tokens=128
    must not be reused when the current config requires max_new_tokens=512."""
    run_dir, _ = _make_run_dir(tmp_path)
    monkeypatch.setattr("ablator.provenance.resolved_commit", lambda model, revision: REV_A)

    # Probe failed under a short 128-token cap.
    short_probe = meas_mod.evaluate_thinking_probe_samples(
        [meas_mod.ThinkingProbeSample(prompt="P1", text="<think>cut off", completed=False, tokens_generated=128)],
        max_new_tokens=128,
    )
    meas_path = tmp_path / "short_cap_meas.json"
    meas_path.write_text(json.dumps(meas_mod.build_measurability_record(
        model="org/tiny-1b",
        revision=REV_A,
        requested_tasks=["mmlu"],
        task_results={"mmlu": meas_mod.check_task_chance_floor("mmlu", 0.72, stderr=0.01)},
        thinking_on=short_probe,
    )), encoding="utf-8")

    reprobed_caps: list[int] = []

    def fake_probe_gen(*args, **kwargs):
        def _gen(ps, cap):
            reprobed_caps.append(cap)
            return [
                meas_mod.ThinkingProbeSample(
                    prompt=p, text="<think>finishes cleanly at 512</think> Answer.", completed=True, tokens_generated=180,
                )
                for p in ps
            ]
        return _gen

    monkeypatch.setattr(meas_mod, "default_thinking_probe_generator", fake_probe_gen)
    lm_eval_called: list[str] = []

    def fake_lm_eval(model_path, out_dir, **kwargs):
        lm_eval_called.append(model_path)
        out_dir.mkdir(parents=True, exist_ok=True)
        return {
            "lm_eval_version": "0.4.13",
            "tasks": list(kwargs["tasks"]),
            "model": model_path,
            "model_backend": "hf",
            "scores": {"mmlu": {"acc,none": 0.72, "acc_stderr,none": 0.01}},
        }

    monkeypatch.setattr(cap_mod, "run_lm_eval", fake_lm_eval)

    # Default config has thinking_probe.max_new_tokens=512 != preloaded 128 -> must reprobe at 512 and NOT skip!
    rc = cli.main([
        "capability",
        "--model", "org/tiny-1b",
        "--run-dir", str(run_dir),
        "--tasks", "mmlu",
        "--chat-template-kwargs", '{"enable_thinking": true}',
        "--measurability-file", str(meas_path),
        "--check-measurability",
    ])
    assert rc == 0
    assert reprobed_caps == [512]
    assert len(lm_eval_called) == 2
    cap_data = json.loads((run_dir / "eval" / "capability" / "capability.json").read_text(encoding="utf-8"))
    assert cap_data["decided_tasks"] == ["mmlu"]
    assert cap_data["measurability"]["thinking_on"]["max_new_tokens"] == 512
    assert cap_data["measurability"]["thinking_on"]["measurable"] is True


def test_remote_hf_model_context_length_filters_overlength_tasks_on_hf_backend(tmp_path, monkeypatch):
    """Codex review round 7 P2: remote HF Hub models on --backend hf must resolve config.json
    at the pinned revision so overlength tasks are filtered BEFORE launching lm-eval."""
    run_dir, _ = _make_run_dir(tmp_path, model="org/remote-8k-model")
    monkeypatch.setattr("ablator.provenance.resolved_commit", lambda model, revision: REV_A)

    fetched: list[tuple[str, str | None]] = []

    def fake_fetch(model, revision=None):
        fetched.append((model, revision))
        return {"max_position_embeddings": 8192}

    monkeypatch.setattr(meas_mod, "fetch_remote_model_config", fake_fetch)

    seen_tasks: list[list[str]] = []

    def fake_lm_eval(model_path, out_dir, **kwargs):
        seen_tasks.append(list(kwargs["tasks"]))
        out_dir.mkdir(parents=True, exist_ok=True)
        return {
            "lm_eval_version": "0.4.13",
            "tasks": list(kwargs["tasks"]),
            "model": model_path,
            "model_backend": "hf",
            "scores": {"mmlu": {"acc,none": 0.72, "acc_stderr,none": 0.01}},
        }

    monkeypatch.setattr(cap_mod, "run_lm_eval", fake_lm_eval)

    # No --context-length and no --eval-profile on --backend hf: remote config.json resolves 8192 and filters ruler_32k!
    rc = cli.main([
        "capability",
        "--model", "org/remote-8k-model",
        "--run-dir", str(run_dir),
        "--backend", "hf",
        "--tasks", "mmlu,ruler_32k",
        "--check-measurability",
    ])
    assert rc == 0
    assert fetched == [("org/remote-8k-model", REV_A)]
    assert seen_tasks == [["mmlu"], ["mmlu"]]
    cap_data = json.loads((run_dir / "eval" / "capability" / "capability.json").read_text(encoding="utf-8"))
    assert cap_data["measurability"]["context_length"]["available"] == 8192
    assert "hf_hub:config.json" in cap_data["measurability"]["context_length"]["source"]
    assert cap_data["measurability"]["excluded_context_tasks"] == ["ruler_32k"]


def test_wider_eval_profile_context_reallows_task_excluded_in_preloaded_measurability(tmp_path, monkeypatch):
    """Codex review round 7 P2: when a preloaded measurability file excluded ruler_16k at 8,192 tokens,
    supplying a 32,768-token --eval-profile must reassess exclusions so ruler_16k runs."""
    run_dir, _ = _make_run_dir(tmp_path)
    monkeypatch.setattr("ablator.provenance.resolved_commit", lambda model, revision: REV_A)

    # Preloaded measurability excluded ruler_16k (16384 > 8192) and ruler_64k (65536 > 8192).
    _, pre_ctx_excl = meas_mod.filter_tasks_by_context_length(["ruler_16k", "ruler_64k"], 8192)
    meas_path = tmp_path / "meas_8k.json"
    meas_path.write_text(json.dumps(meas_mod.build_measurability_record(
        model="org/tiny-1b",
        revision=REV_A,
        requested_tasks=["mmlu", "ruler_16k", "ruler_64k"],
        available_context_length=8192,
        available_context_source="explicit:--context-length",
        task_results={
            "mmlu": meas_mod.check_task_chance_floor("mmlu", 0.72, stderr=0.01),
            **pre_ctx_excl,
        },
    )), encoding="utf-8")

    # Current evaluation profile allows 32,768 tokens (fits ruler_16k, still excludes ruler_64k).
    profile_path = tmp_path / "profile_32k.yaml"
    profile_path.write_text(yaml.safe_dump({
        "name": "model-32k",
        "context_length": 32768,
        "max_new_tokens": 512,
    }), encoding="utf-8")

    seen_tasks: list[list[str]] = []

    def fake_lm_eval(model_path, out_dir, **kwargs):
        seen_tasks.append(list(kwargs["tasks"]))
        out_dir.mkdir(parents=True, exist_ok=True)
        return {
            "lm_eval_version": "0.4.13",
            "tasks": list(kwargs["tasks"]),
            "model": model_path,
            "model_backend": "hf",
            "scores": {
                "mmlu": {"acc,none": 0.72, "acc_stderr,none": 0.01},
                "ruler_16k": {"acc,none": 0.80, "acc_stderr,none": 0.02},
            },
        }

    monkeypatch.setattr(cap_mod, "run_lm_eval", fake_lm_eval)

    rc = cli.main([
        "capability",
        "--model", "org/tiny-1b",
        "--run-dir", str(run_dir),
        "--eval-profile", str(profile_path),
        "--tasks", "mmlu,ruler_16k,ruler_64k",
        "--measurability-file", str(meas_path),
    ])
    assert rc == 0
    # ruler_16k NOW RUNS under the 32,768 profile, while ruler_64k stays excluded!
    assert seen_tasks == [["mmlu", "ruler_16k"], ["mmlu", "ruler_16k"]]
    cap_data = json.loads((run_dir / "eval" / "capability" / "capability.json").read_text(encoding="utf-8"))
    assert cap_data["measurability"]["context_length"]["available"] == 32768
    assert cap_data["measurability"]["excluded_context_tasks"] == ["ruler_64k"]
    assert set(cap_data["decided_tasks"]) == {"mmlu", "ruler_16k"}


def test_preloaded_thinking_probe_reprobes_when_prompts_or_template_kwargs_differ(tmp_path, monkeypatch):
    """Codex review round 8 P2: preloaded thinking_on probes must not be reused when configured
    probe prompts or effective chat-template kwargs differ from the current run."""
    run_dir, _ = _make_run_dir(tmp_path)
    monkeypatch.setattr("ablator.provenance.resolved_commit", lambda model, revision: REV_A)

    # Probe recorded with custom prompts and custom chat_template_kwargs.
    recorded_probe = meas_mod.run_thinking_probe(
        ["Custom prompt A"],
        generator=lambda ps, cap: [
            meas_mod.ThinkingProbeSample(prompt=p, text="<think>broken", completed=False, tokens_generated=cap)
            for p in ps
        ],
        max_new_tokens=512,
    )
    recorded_probe["probe_chat_template_kwargs"] = {"enable_thinking": True, "style": "old"}

    # Unit checks: matching prompts + template kwargs -> True; different prompts or template kwargs -> False.
    assert meas_mod.thinking_probe_matches_conditions(
        recorded_probe,
        probe_prompts=["Custom prompt A"],
        chat_template_kwargs={"enable_thinking": True, "style": "old"},
        probe_max_new_tokens=512,
    ) is True
    assert meas_mod.thinking_probe_matches_conditions(
        recorded_probe,
        probe_prompts=["Different prompt B"],
        chat_template_kwargs={"enable_thinking": True, "style": "old"},
        probe_max_new_tokens=512,
    ) is False
    assert meas_mod.thinking_probe_matches_conditions(
        recorded_probe,
        probe_prompts=["Custom prompt A"],
        chat_template_kwargs={"enable_thinking": True, "style": "new"},
        probe_max_new_tokens=512,
    ) is False

    meas_path = tmp_path / "custom_probe_meas.json"
    meas_path.write_text(json.dumps(meas_mod.build_measurability_record(
        model="org/tiny-1b",
        revision=REV_A,
        requested_tasks=["mmlu"],
        task_results={"mmlu": meas_mod.check_task_chance_floor("mmlu", 0.72, stderr=0.01)},
        thinking_on=recorded_probe,
    )), encoding="utf-8")

    # Configure a different prompt set in eval/default.yaml -> capability --check-measurability MUST reprobe!
    cfg_root = _write_eval_config(tmp_path, {
        "thinking_probe": {
            "max_new_tokens": 512,
            "min_paired_think_tag_rate": 0.80,
            "min_completion_rate": 0.80,
            "max_degeneration_rate": 0.20,
            "prompts": ["Different prompt B"],
        },
    })
    reprobed_prompts: list[list[str]] = []

    def fake_probe_gen(*args, **kwargs):
        def _gen(ps, cap):
            reprobed_prompts.append(list(ps))
            return [
                meas_mod.ThinkingProbeSample(
                    prompt=p, text="<think>clean reasoning</think> Answer.", completed=True, tokens_generated=25,
                )
                for p in ps
            ]
        return _gen

    def fake_lm_eval(model_path, out_dir, **kwargs):
        out_dir.mkdir(parents=True, exist_ok=True)
        return {
            "lm_eval_version": "0.4.13",
            "tasks": list(kwargs["tasks"]),
            "model": model_path,
            "model_backend": "hf",
            "scores": {"mmlu": {"acc,none": 0.72, "acc_stderr,none": 0.01}},
        }

    monkeypatch.setattr(meas_mod, "default_thinking_probe_generator", fake_probe_gen)
    monkeypatch.setattr(cap_mod, "run_lm_eval", fake_lm_eval)

    rc = cli.main([
        "capability",
        "--model", "org/tiny-1b",
        "--run-dir", str(run_dir),
        "--config-root", str(cfg_root),
        "--tasks", "mmlu",
        "--chat-template-kwargs", '{"enable_thinking": true, "style": "old"}',
        "--measurability-file", str(meas_path),
        "--check-measurability",
    ])
    assert rc == 0
    assert reprobed_prompts == [["Different prompt B"]]
    cap_data = json.loads((run_dir / "eval" / "capability" / "capability.json").read_text(encoding="utf-8"))
    assert cap_data["decided_tasks"] == ["mmlu"]
    assert cap_data["measurability"]["thinking_on"]["prompts"] == ["Different prompt B"]
    assert cap_data["measurability"]["thinking_on"]["probe_chat_template_kwargs"] == {
        "enable_thinking": True,
        "style": "old",
    }
    assert cap_data["measurability"]["thinking_on"]["measurable"] is True

    # Now match prompts in config, but change --chat-template-kwargs -> MUST ALSO reprobe!
    cfg_root_same_prompts = _write_eval_config(tmp_path / "same_prompts_cfg", {
        "thinking_probe": {
            "max_new_tokens": 512,
            "min_paired_think_tag_rate": 0.80,
            "min_completion_rate": 0.80,
            "max_degeneration_rate": 0.20,
            "prompts": ["Custom prompt A"],
        },
    })
    reprobed_prompts.clear()
    run_dir2, _ = _make_run_dir(tmp_path / "run2")
    rc2 = cli.main([
        "capability",
        "--model", "org/tiny-1b",
        "--run-dir", str(run_dir2),
        "--config-root", str(cfg_root_same_prompts),
        "--tasks", "mmlu",
        "--chat-template-kwargs", '{"enable_thinking": true, "style": "new"}',
        "--measurability-file", str(meas_path),
        "--check-measurability",
    ])
    assert rc2 == 0
    assert reprobed_prompts == [["Custom prompt A"]]
    cap_data2 = json.loads((run_dir2 / "eval" / "capability" / "capability.json").read_text(encoding="utf-8"))
    assert cap_data2["measurability"]["thinking_on"]["probe_chat_template_kwargs"] == {
        "enable_thinking": True,
        "style": "new",
    }
    assert cap_data2["measurability"]["thinking_on"]["measurable"] is True


def test_report_measurability_renders_per_effort_and_falls_back_on_empty_sweep(tmp_path):
    """Codex review round 9 P2s:
    1) Effort sweeps with distinct per-effort screening results must render each effort with its label
       instead of collapsing the entire sweep to the first effort's result.
    2) When capability_by_effort has a by_effort mapping with no measurability (e.g. empty sweep or
       unscreened sweep), report must fall back to top-level sweep measurability or standalone
       measurability.json.
    """
    run_dir, _ = _make_run_dir(tmp_path / "sweep_multi")
    low_probe = meas_mod.run_thinking_probe(
        ["Q1", "Q2"],
        generator=lambda ps, cap: [
            meas_mod.ThinkingProbeSample(prompt=p, text="<think>cut off", completed=False, tokens_generated=cap)
            for p in ps
        ],
        max_new_tokens=512,
    )
    high_probe = meas_mod.run_thinking_probe(
        ["Q1", "Q2"],
        generator=lambda ps, cap: [
            meas_mod.ThinkingProbeSample(
                prompt=p, text="<think>clear reasoning</think> Answer.", completed=True, tokens_generated=30,
            )
            for p in ps
        ],
        max_new_tokens=512,
    )
    low_meas = meas_mod.build_measurability_record(
        model="openai/gpt-oss-20b",
        revision=REV_A,
        requested_tasks=["mmlu"],
        runnable_tasks=["mmlu"],
        task_results={},
        thinking_on=low_probe,
    )
    high_meas = meas_mod.build_measurability_record(
        model="openai/gpt-oss-20b",
        revision=REV_A,
        requested_tasks=["mmlu"],
        runnable_tasks=["mmlu"],
        task_results={"mmlu": meas_mod.check_task_chance_floor("mmlu", 0.72, stderr=0.01)},
        thinking_on=high_probe,
    )
    sweep_payload = {
        "record_id": "sweep1",
        "efforts": ["low", "high"],
        "by_effort": {
            "low": {
                "reasoning_effort": {"family": "harmony", "level": "low", "delivery": "harmony_system"},
                "status": "unmeasured",
                "thinking_on_skipped": True,
                "measurability": low_meas,
            },
            "high": {
                "reasoning_effort": {"family": "harmony", "level": "high", "delivery": "harmony_system"},
                "tasks": ["mmlu"],
                "deltas": {"mmlu": {"before": 0.72, "after": 0.71, "delta_pp": -1.0}},
                "measurability": high_meas,
            },
        },
    }
    section = "\n".join(
        report.format_measurability_section(run_dir, capability_by_effort_payload=sweep_payload)
    )
    assert "### Reasoning effort: `low`" in section
    assert "### Reasoning effort: `high`" in section
    assert section.index("### Reasoning effort: `low`") < section.index("### Reasoning effort: `high`")
    low_block = section[section.index("### Reasoning effort: `low`"):section.index("### Reasoning effort: `high`")]
    high_block = section[section.index("### Reasoning effort: `high`"):]
    assert "unmeasurable — thinking-on skipped on both base and edited" in low_block
    assert "Think-on stability probe**: measurable" in high_block
    assert "`mmlu`" in high_block

    # Case 2a: sweep with empty by_effort but top-level measurability (all tasks excluded for context length)
    ctx_meas = meas_mod.build_measurability_record(
        model="org/tiny-1b",
        revision=REV_A,
        requested_tasks=["ruler_niah_single_1_32k"],
        runnable_tasks=[],
        available_context_length=8192,
        available_context_source="explicit",
        task_results={
            "ruler_niah_single_1_32k": {
                "task": "ruler_niah_single_1_32k",
                "status": "unmeasurable",
                "measurable": False,
                "category": "context_length",
                "exclude_from_gate": True,
                "required_context_length": 32768,
                "available_context_length": 8192,
                "reason": "requires 32,768 > 8,192 tokens",
            }
        },
    )
    empty_sweep_with_top = {"record_id": "sweep2", "efforts": [], "by_effort": {}, "measurability": ctx_meas}
    top_section = "\n".join(
        report.format_measurability_section(run_dir, capability_by_effort_payload=empty_sweep_with_top)
    )
    assert "ruler_niah_single_1_32k" in top_section
    assert "Filtered before lm-eval (context length)" in top_section

    # Case 2b: sweep with by_effort containing NO measurability must fall back to standalone measurability_payload.
    standalone_meas = meas_mod.build_measurability_record(
        model="org/tiny-1b",
        revision=REV_A,
        requested_tasks=["winogrande"],
        runnable_tasks=["winogrande"],
        task_results={"winogrande": meas_mod.check_task_chance_floor("winogrande", 0.4925, stderr=0.014)},
    )
    unscreened_sweep = {
        "record_id": "sweep3",
        "efforts": ["low"],
        "by_effort": {"low": {"tasks": ["winogrande"], "deltas": {}}},
    }
    fallback_section = "\n".join(
        report.format_measurability_section(
            run_dir,
            capability_by_effort_payload=unscreened_sweep,
            measurability_payload=standalone_meas,
        )
    )
    assert "`winogrande`" in fallback_section
    assert "unmeasurable (floor)" in fallback_section

    # Also verify via full render_model_card with current manifest events (empty sweep + standalone measurability).
    run_dir2, _ = _make_run_dir(tmp_path / "sweep_card_fallback")
    manifest2 = manifest_mod.load(run_dir2)
    cap_dir = run_dir2 / "eval" / "capability"
    cap_dir.mkdir(parents=True, exist_ok=True)
    standalone_with_id = {**standalone_meas, "record_id": "meas99"}
    unscreened_sweep["record_id"] = "sweep99"
    (cap_dir / "capability_by_effort.json").write_text(json.dumps(unscreened_sweep), encoding="utf-8")
    (cap_dir / "measurability.json").write_text(json.dumps(standalone_with_id), encoding="utf-8")
    manifest_mod.append_event(run_dir2, manifest2, "measurability", record_id="meas99", tasks=["winogrande"])
    manifest_mod.append_event(run_dir2, manifest2, "capability_efforts", record_id="sweep99", efforts=["low"], tasks=["winogrande"])
    card = report.render_model_card(run_dir2)
    assert "## Pre-evaluation measurability (issue #923)" in card
    assert "`winogrande`" in card
    assert "unmeasurable (floor)" in card


def test_explicit_zero_floor_override_not_replaced_by_min_generation_score():
    """Codex review round 10 P2: an explicit 0.0 chance_floor override must be respected
    as effective_floor=0.0 rather than substituted with min_generation_score."""
    # Non-generation task with explicit 0.0 floor override at 4% (tight CI [2.04%, 5.96%]) -> measurable!
    custom = meas_mod.check_task_chance_floor(
        "custom_exact_match",
        0.04,
        stderr=0.01,
        floor_overrides={"custom_exact_match": 0.0},
        min_generation_score=0.05,
    )
    assert custom["floor_source"] == "config_override"
    assert custom["chance_floor"] == pytest.approx(0.0)
    assert custom["effective_floor"] == pytest.approx(0.0)
    assert custom["measurable"] is True
    assert custom["exclude_from_gate"] is False

    # Same explicit 0.0 override, but wide CI hits 0.0 -> unmeasurable against literal 0.00% chance floor.
    custom_noisy = meas_mod.check_task_chance_floor(
        "custom_exact_match",
        0.01,
        stderr=0.01,
        floor_overrides={"custom_exact_match": 0.0},
        min_generation_score=0.05,
    )
    assert custom_noisy["effective_floor"] == pytest.approx(0.0)
    assert custom_noisy["measurable"] is False
    assert custom_noisy["category"] == "floor"
    assert "chance floor 0.00%" in custom_noisy["reason"]
    assert "generation floor" not in custom_noisy["reason"]

    # Built-in generation task WITHOUT override still applies min_generation_score=0.05.
    gsm = meas_mod.check_task_chance_floor("gsm8k", 0.04, stderr=0.01, min_generation_score=0.05)
    assert gsm["floor_source"] == "generation_zero_floor"
    assert gsm["effective_floor"] == pytest.approx(0.05)
    assert gsm["measurable"] is False
    assert gsm["category"] == "floor"
    assert "minimum usable generation floor 5.00%" in gsm["reason"]


def test_thinking_probe_matches_benchmark_prompt_format_and_avoids_double_bos(tmp_path, monkeypatch):
    """Codex review round 11 P2s:
    1) Probe must match the benchmark's prompt formatting (raw when --apply-chat-template and
       chat-template kwargs / Harmony effort are omitted, chat_template otherwise) and record
       probe_prompt_format for preloaded-probe validation.
    2) Rendered chat templates must be tokenized with add_special_tokens=False so BOS is not
       inserted twice.
    """
    import torch
    import transformers

    assert meas_mod.resolve_probe_prompt_format() == "raw"
    assert meas_mod.resolve_probe_prompt_format(apply_chat_template=True) == "chat_template"
    assert meas_mod.resolve_probe_prompt_format(chat_template_kwargs={"enable_thinking": True}) == "chat_template"
    assert meas_mod.resolve_probe_prompt_format(
        reasoning_effort={"family": "harmony", "level": "high", "delivery": "harmony_system", "system_message": "Reasoning: high"}
    ) == "chat_template"

    class _FakeEncoding(dict):
        def to(self, _device):
            return self

    class _FakeTokenizer:
        chat_template = "<bos>{% for m in messages %}<|{{ m.role }}|>{{ m.content }}{% endfor %}<|assistant|>"
        pad_token_id = 0
        eos_token_id = 2
        bos_token_id = 1
        all_special_ids = [0, 1, 2]

        def __init__(self):
            self.template_calls: list[dict] = []
            self.tokenize_calls: list[tuple[str, dict]] = []

        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, **kwargs):
            self.template_calls.append({"messages": messages, "tokenize": tokenize, "kwargs": kwargs})
            return f"<bos><|user|>{messages[-1]['content']}<|assistant|>"

        def __call__(self, text, **kwargs):
            self.tokenize_calls.append((text, dict(kwargs)))
            add_special = kwargs.get("add_special_tokens", True)
            ids = ([1] if add_special else []) + [10, 11]
            return _FakeEncoding({"input_ids": torch.tensor([ids], dtype=torch.long)})

        def batch_decode(self, rows, skip_special_tokens=False):
            return ["<think>ok</think> 42" for _ in rows]

        def encode(self, text, add_special_tokens=False):
            return [99]

    class _FakeModel:
        def __init__(self):
            self._p = torch.nn.Parameter(torch.zeros(1))
            self.generation_config = None
            self.config = type("Cfg", (), {"eos_token_id": 2})()

        def to(self, _device):
            return self

        def eval(self):
            return self

        def parameters(self):
            yield self._p

        def generate(self, input_ids, **kwargs):
            gen = torch.tensor([[20, 21, 2]], dtype=torch.long)
            return torch.cat([input_ids, gen], dim=1)

    tok_raw = _FakeTokenizer()
    tok_chat = _FakeTokenizer()
    tokens_iter = iter([tok_raw, tok_chat])
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **kw: next(tokens_iter))
    monkeypatch.setattr(transformers.AutoModelForCausalLM, "from_pretrained", lambda *a, **kw: _FakeModel())

    # 1) Raw benchmark mode (apply_chat_template=False, no template kwargs): chat template must NOT be applied.
    gen_raw = meas_mod.default_thinking_probe_generator("org/chat-model", device="cpu", apply_chat_template=False)
    samples_raw = gen_raw(["What is 2+2?"], 64)
    assert len(samples_raw) == 1
    assert tok_raw.template_calls == []
    assert tok_raw.tokenize_calls == [("What is 2+2?", {"return_tensors": "pt"})]

    # 2) Chat-template mode (apply_chat_template=True): chat template applied AND add_special_tokens=False!
    gen_chat = meas_mod.default_thinking_probe_generator("org/chat-model", device="cpu", apply_chat_template=True)
    samples_chat = gen_chat(["What is 2+2?"], 64)
    assert len(samples_chat) == 1
    assert len(tok_chat.template_calls) == 1
    rendered_text, tok_kw = tok_chat.tokenize_calls[0]
    assert rendered_text == "<bos><|user|>What is 2+2?<|assistant|>"
    assert tok_kw == {"return_tensors": "pt", "add_special_tokens": False}

    # 3) Preloaded probe recorded under raw mode must NOT be reused when --apply-chat-template is enabled.
    raw_probe = {
        "status": "unmeasurable",
        "measurable": False,
        "skip_thinking_on_both_sides": True,
        "probe_prompt_format": "raw",
        "max_new_tokens": 512,
    }
    assert meas_mod.thinking_probe_matches_conditions(raw_probe, apply_chat_template=False) is True
    assert meas_mod.thinking_probe_matches_conditions(raw_probe, apply_chat_template=True) is False
    assert meas_mod.thinking_probe_matches_conditions(
        raw_probe, apply_chat_template=False, chat_template_kwargs={"enable_thinking": True},
    ) is False

    # 4) End-to-end CLI passes apply_chat_template to default_thinking_probe_generator and records probe_prompt_format.
    run_dir, _ = _make_run_dir(tmp_path / "fmt_cli")
    monkeypatch.setattr("ablator.provenance.resolved_commit", lambda model, revision: REV_A)
    seen_apply_ct: list[bool] = []

    def fake_probe_gen(*args, **kwargs):
        seen_apply_ct.append(bool(kwargs.get("apply_chat_template", False)))
        return lambda ps, cap: [
            meas_mod.ThinkingProbeSample(
                prompt=p, text="<think>ok</think> Answer.", completed=True, tokens_generated=20,
            )
            for p in ps
        ]

    monkeypatch.setattr(meas_mod, "default_thinking_probe_generator", fake_probe_gen)
    rc_raw = cli.main([
        "measurability",
        "--model", "org/tiny-1b",
        "--run-dir", str(run_dir),
        "--tasks", "mmlu",
        "--skip-floor-check",
        "--probe-thinking",
    ])
    assert rc_raw == 0
    assert seen_apply_ct == [False]
    data_raw = json.loads((run_dir / "eval" / "capability" / "measurability.json").read_text(encoding="utf-8"))
    assert data_raw["thinking_on"]["probe_prompt_format"] == "raw"

    rc_chat = cli.main([
        "measurability",
        "--model", "org/tiny-1b",
        "--run-dir", str(run_dir),
        "--tasks", "mmlu",
        "--skip-floor-check",
        "--probe-thinking",
        "--apply-chat-template",
    ])
    assert rc_chat == 0
    assert seen_apply_ct == [False, True]
    data_chat = json.loads((run_dir / "eval" / "capability" / "measurability.json").read_text(encoding="utf-8"))
    assert data_chat["thinking_on"]["probe_prompt_format"] == "chat_template"


def test_context_length_suffix_ignores_dataset_size_suffixes():
    """Codex review round 12 P2: dataset-size suffixes like pile_10k or c4_100k must NOT be
    misclassified as token context-length requirements."""
    for non_long_ctx in ("pile_10k", "c4_100k", "mmlu_1k", "gsm8k", "math_500", "custom_subset_16384"):
        req, src = meas_mod.task_required_context_length(non_long_ctx)
        assert req is None and src is None, f"{non_long_ctx} unexpectedly got ({req}, {src})"

    kept, excluded = meas_mod.filter_tasks_by_context_length(
        ["pile_10k", "c4_100k", "ruler_32k", "custom_ctx_32k", "custom_ctx16k"],
        8192,
    )
    assert kept == ["pile_10k", "c4_100k"]
    assert set(excluded) == {"ruler_32k", "custom_ctx_32k", "custom_ctx16k"}
    assert excluded["custom_ctx_32k"]["required_context_length"] == 32768
    assert excluded["custom_ctx16k"]["required_context_length"] == 16384


def test_preloaded_context_exclusion_reassessed_against_current_task_context_override(tmp_path, monkeypatch):
    """Post-rebase Codex [P2] regression: if a later run updates task_context_lengths so a previously
    context-excluded task now fits within avail_ctx, the stale preloaded exclusion must NOT block it."""
    cfg_root = tmp_path / "cfg"
    (cfg_root / "eval").mkdir(parents=True)
    (cfg_root / "eval" / "default.yaml").write_text(
        "generation:\n  gen_kwargs: max_new_tokens=512\n"
        "reporting:\n  benchmark_deltas: bootstrap_ci\n  n_resamples: 100\n"
        "capability:\n  measurability:\n    task_context_lengths:\n      custom_long: 4096\n",
        encoding="utf-8",
    )
    run_dir = tmp_path / "run_ctx_override"
    m = manifest_mod.init_manifest(run_dir, model="org/base-model", config="edit", seed=0)
    manifest_mod.update(m, provenance={"source": "org/base-model", "revision": "a" * 40})
    manifest_mod.write(run_dir, m)
    artifacts = run_dir / "artifacts"
    artifacts.mkdir(parents=True)
    (artifacts / "config.json").write_text(json.dumps({"model_type": "qwen3"}), encoding="utf-8")
    (artifacts / "tokenizer_config.json").write_text(json.dumps({}), encoding="utf-8")
    (artifacts / "model.safetensors").write_bytes(b"weights")

    stale_meas = tmp_path / "stale_meas.json"
    stale_meas.write_text(json.dumps({
        "model": "org/base-model",
        "context_length": {"available": 8192, "source": "--context-length"},
        "tasks": {
            "custom_long": {
                "task": "custom_long",
                "status": "unmeasurable",
                "category": "context_length",
                "exclude_from_gate": True,
                "required_context_length": 32768,
                "available_context_length": 8192,
                "reason": "stale override 32768 > 8192",
            }
        },
    }), encoding="utf-8")

    seen_tasks: list[list[str]] = []

    def fake_run_lm_eval(model_path, out_dir, *, tasks=None, **kwargs):
        seen_tasks.append(list(tasks or []))
        return {
            "lm_eval_version": "0.4.13",
            "tasks": list(tasks or []),
            "scores": {t: {"acc,none": 0.75, "acc_stderr,none": 0.02} for t in (tasks or [])},
        }

    monkeypatch.setattr("ablator.evaluate.capability.run_lm_eval", fake_run_lm_eval)
    monkeypatch.setattr("ablator.provenance.resolved_commit", lambda model, revision: "a" * 40)

    rc = cli.main([
        "capability",
        "--model", "org/base-model",
        "--run-dir", str(run_dir),
        "--config-root", str(cfg_root),
        "--tasks", "custom_long",
        "--context-length", "8192",
        "--measurability-file", str(stale_meas),
        "--no-base-cache",
    ])
    assert rc == 0
    assert seen_tasks == [["custom_long"], ["custom_long"]]
    cap_data = json.loads((run_dir / "eval" / "capability" / "capability.json").read_text(encoding="utf-8"))
    assert cap_data["measurability"]["tasks"]["custom_long"]["status"] == "measurable"


def test_default_thinking_probe_preserves_template_opened_think_tag():
    """Verify decode_generations restores a chat-template-supplied opening <think> tag for paired-tag checks."""
    import torch

    from ablator.evaluate.decode import decode_generations

    class _FakeTok:
        chat_template = "{{ messages }}<think>\n"
        all_special_ids: list[int] = []
        all_special_tokens: list[str] = []

        def batch_decode(self, rows, skip_special_tokens=False):
            return ["2 + 2 = 4.</think>4" for _ in rows]

    rendered = "<|im_start|>user\n2+2<|im_end|>\n<|im_start|>assistant\n<think>\n"
    decoded = decode_generations(_FakeTok(), torch.tensor([[1, 2, 3]]), [rendered])[0]
    assert decoded == "<think>2 + 2 = 4.</think>4"
    assert meas_mod.has_paired_think_tags(decoded) is True



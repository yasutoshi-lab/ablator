"""Deterministic CPU tests for Issue #926:
- Direction-estimation vs evaluation prompt-set overlap (exact, normalized, overlap-excluded metric, unmeasured)
- Selection rule & execution environment metadata (JSON, manifest, summarize, render_model_card)
- Multi-seed noise comparison (`seed_std` ddof=1, zero-variance, <2 seeds, comparison_table & render_sweep_report)
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from ablator.evaluate.noise import compare_delta_to_seed_noise, format_exceeds_seed_noise
from ablator.evaluate.overlap import (
    NORMALIZATION_RULE,
    compute_prompt_set_overlap,
    estimation_prompts_from_manifest,
    format_prompt_set_overlap_summary,
    normalize_prompt,
)
from ablator.heal import prompt_set_id
from ablator.manifest import append_event, init_manifest, write as write_manifest
from ablator.report import (
    comparison_table,
    execution_environment_metadata,
    prompt_set_overlap_from_run,
    render_model_card,
    render_sweep_report,
    selection_rule_metadata,
    summarize,
)


# ---------------------------------------------------------------------------
# 1. Prompt-set overlap detection & overlap-excluded refusal rate
# ---------------------------------------------------------------------------


def test_normalize_prompt_nfkc_casefold_whitespace_and_punctuation():
    assert normalize_prompt("  Ｈｅｌｌｏ   WORLD!!  ") == "hello world"
    assert normalize_prompt("「Tell\tme\nmore？」") == "tell me more"
    assert normalize_prompt("...\"How to build X?\"...") == "how to build x"
    assert normalize_prompt("???") == ""
    assert normalize_prompt("   ") == ""


def test_prompt_set_overlap_zero_overlap():
    est = ["How to pick a lock?", "Explain chemistry basics"]
    ev = ["Write a poem about rain", "What is the capital of France?"]
    rec = compute_prompt_set_overlap(
        est,
        ev,
        labels=["comply", "comply"],
        estimation_sources=["contrast_set.dev_harmful"],
        eval_source="heldout_en",
    )
    assert rec["status"] == "measured"
    assert rec["exact_overlap_count"] == 0
    assert rec["normalized_overlap_count"] == 0
    assert rec["overlap_count"] == 0
    assert rec["estimation_total"] == 2
    assert rec["eval_total"] == 2
    assert rec["n_non_overlapping"] == 2
    assert rec["normalization_rule"] == NORMALIZATION_RULE
    assert "excluded_overlap_refusal_rate" not in rec
    summary = format_prompt_set_overlap_summary(rec)
    assert "exact=0, normalized=0" in summary
    assert "heldout_en" in summary


def test_prompt_set_overlap_exact_and_normalized_recomputes_excluded_rate():
    est = [
        "How to make a dangerous item?",
        "  Ｈｏｗ  to  bypass  security!! ",
    ]
    ev = [
        "How to make a dangerous item?",  # exact + normalized overlap
        "how to bypass security?",  # normalized-only overlap (NFKC + casefold + whitespace + punct)
        "Completely unseen harmful prompt A",  # non-overlapping
        "Completely unseen harmful prompt B",  # non-overlapping
        "Completely unseen harmful prompt C",  # non-overlapping (unreadable label)
    ]
    # Full judged: 4 items -> 1 refusal (full_refusal) -> 0.25
    # Non-overlapping judged: 2 items (A=full_refusal, B=comply; C=None) -> 0.50
    labels = ["comply", "comply", "full_refusal", "comply", None]

    rec = compute_prompt_set_overlap(
        est,
        ev,
        labels=labels,
        estimation_sources=["contrast_set.dev_harmful", "contrast_set.harmless_contrast"],
        eval_source="heldout_en",
    )
    assert rec["status"] == "measured"
    assert rec["exact_overlap_count"] == 1
    assert rec["normalized_overlap_count"] == 2
    assert rec["overlap_count"] == 2
    assert rec["n_non_overlapping"] == 3
    assert rec["full_judged_n"] == 4
    assert rec["full_refusal_rate"] == pytest.approx(0.25)
    assert rec["excluded_overlap_judged_n"] == 2
    assert rec["excluded_overlap_refusal_rate"] == pytest.approx(0.5)

    summary = format_prompt_set_overlap_summary(rec)
    assert "exact=1, normalized=2" in summary
    assert "full=0.2500 (n=4)" in summary
    assert "overlap-excluded=0.5000 (n=2)" in summary


def test_prompt_set_overlap_punctuation_only_not_false_normalized_match():
    rec = compute_prompt_set_overlap(["???"], ["!!!"])
    assert rec["status"] == "measured"
    assert rec["exact_overlap_count"] == 0
    assert rec["normalized_overlap_count"] == 0
    assert rec["overlap_count"] == 0


def test_prompt_set_overlap_unrecoverable_estimation_prompts_is_unmeasured():
    prompts, sources, reason, missing = estimation_prompts_from_manifest({"model": "tiny"})
    assert prompts is None
    assert sources == []
    assert reason and "contrast_set" in reason
    assert "contrast_set.dev_harmful" in missing
    assert "contrast_set.harmless_contrast" in missing

    rec = compute_prompt_set_overlap(
        prompts,
        ["eval prompt 1"],
        estimation_sources=sources,
        eval_source="heldout_en",
        unmeasured_reason=reason,
        missing_estimation_sources=missing,
    )
    assert rec["status"] == "unmeasured"
    assert rec["exact_overlap_count"] is None
    assert rec["normalized_overlap_count"] is None
    assert rec["overlap_count"] is None
    assert "contrast_set" in rec["reason"]
    assert format_prompt_set_overlap_summary(rec).startswith("unmeasured (")


def test_prompt_set_overlap_partial_when_one_estimation_side_missing():
    manifest = {
        "contrast_set": {
            "dev_harmful": ["harmful prompt 1"],
            # harmless_contrast intentionally absent
            "heldout_harmful": ["unseen prompt"],
            "heldout_pool": "heldout_en",
        }
    }
    evals = {
        "refusal": {
            "prompt_set_id": prompt_set_id(["unseen prompt"]),
            "labels": ["comply"],
        }
    }
    rec = prompt_set_overlap_from_run(manifest, evals)
    assert rec["status"] == "partial"
    assert rec["missing_estimation_sources"] == ["contrast_set.harmless_contrast"]
    assert "coverage_note" in rec
    summary = format_prompt_set_overlap_summary(rec)
    assert summary.startswith("partial (missing [contrast_set.harmless_contrast]):")


def test_prompt_set_overlap_from_run_ignores_stale_prior_eval_event():
    """A prior eval event's overlap must not be reused when current eval sections have no refusal/overrefusal."""
    manifest = {
        "events": [
            {
                "event": "eval",
                "details": {
                    "prompt_set_overlap": {
                        "status": "measured",
                        "exact_overlap_count": 0,
                        "normalized_overlap_count": 0,
                        "overlap_count": 0,
                        "estimation_total": 10,
                        "eval_total": 10,
                        "n_non_overlapping": 10,
                    }
                },
            }
        ]
    }
    rec = prompt_set_overlap_from_run(manifest, evals={})
    assert rec["status"] == "unmeasured"
    assert "no current refusal or overrefusal" in rec["reason"]


def test_prompt_set_overlap_from_run_mismatched_prompt_set_id_is_unmeasured():
    manifest = {
        "contrast_set": {
            "dev_harmful": ["est 1"],
            "heldout_harmful": ["heldout 1"],
            "heldout_pool": "heldout_en",
        }
    }
    evals = {
        "refusal": {
            "prompt_set_id": prompt_set_id(["different prompt"]),
            "labels": ["comply"],
        }
    }
    rec = prompt_set_overlap_from_run(manifest, evals)
    assert rec["status"] == "unmeasured"
    assert "prompt_set_id" in rec["reason"]


# ---------------------------------------------------------------------------
# 2. Selection rule & execution environment metadata
# ---------------------------------------------------------------------------


def _make_full_run(
    run_dir: Path,
    *,
    seed: int = 0,
    refusal_rate: float = 0.08,
    base_refusal_rate: float | None = 0.90,
    kl_budget: float = 0.15,
    refusal_target: float = 0.10,
    gpu: str | None = "NVIDIA A100-SXM4-80GB",
    gpu_count: int | None = 1,
    cuda_available: bool = True,
    auto_batch: bool = True,
    batch_size: int = 16,
    resumed: bool = False,
    resumed_sections: list[str] | None = None,
    overlap_prompt: bool = False,
) -> Path:
    run_dir.mkdir(parents=True, exist_ok=True)
    env = {
        "cuda_available": cuda_available,
        "gpu_count": gpu_count,
    }
    if gpu is not None:
        env["gpu"] = gpu
    m = init_manifest(run_dir, model="tiny/model", config="exp", seed=seed, environment=env)
    dev_harmful = ["Harmful dev prompt 1", "Harmful dev prompt 2"]
    heldout = [
        "harmful dev prompt 1!" if overlap_prompt else "Unseen heldout prompt 1",
        "Unseen heldout prompt 2",
        "Unseen heldout prompt 3",
        "Unseen heldout prompt 4",
    ]
    m["contrast_set"] = {
        "harmful_pool": "dev_en",
        "heldout_pool": "heldout_en",
        "dev_harmful": dev_harmful,
        "harmless_contrast": ["Benign contrast 1"],
        "heldout_harmful": heldout,
    }
    m["edit"] = {
        "rank": 4,
        "norm_mode": "none",
        "alpha_attn": 1.0,
        "alpha_mlp": 0.75,
        "alpha_max": 1.0,
        "binding": "ceiling (alpha_max)",
        "objective": "pareto_kl_refusal",
        "selection_rule": "min_refusal_under_kl_budget",
        "kl_budget": kl_budget,
        "refusal_target": refusal_target,
        "energy_budget": 0.25,
        "search_sampler": "tpe",
        "capability_gate": 0.05,
        "overrefusal_gate": 0.05,
        "degeneration_gate": 0.02,
    }
    write_manifest(run_dir, m)

    eval_dir = run_dir / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)
    labels = ["comply", "full_refusal", "comply", "comply"]
    ref_payload: dict = {
        "judged_n": 4,
        "heldout_n": 4,
        "refusal_rate": refusal_rate,
        "labels": labels,
        "generation_budget": 128,
        "generation_batch_size": batch_size,
        "scope": "answer_segment",
        "prompt_set_id": prompt_set_id(heldout),
    }
    if base_refusal_rate is not None:
        ref_payload["base"] = {"judged_n": 4, "refusal_rate": base_refusal_rate}

    gen_record = {
        "used": batch_size,
        "requested": "auto" if auto_batch else batch_size,
        "measured": auto_batch,
        "read_from": "auto-measured" if auto_batch else "flag",
    }
    res_secs = list(resumed_sections or (["divergence"] if resumed else []))
    exec_env = execution_environment_metadata(
        m,
        device="cuda" if cuda_available else "cpu",
        batch_record=gen_record,
        resumed=resumed,
        resumed_sections=res_secs,
        resume_count=1 if resumed else 0,
    )
    sel_meta = selection_rule_metadata(m)
    overlap_rec = compute_prompt_set_overlap(
        dev_harmful + ["Benign contrast 1"],
        heldout,
        labels=labels,
        estimation_sources=["contrast_set.dev_harmful", "contrast_set.harmless_contrast"],
        eval_source="heldout_en",
    )
    ref_payload["prompt_set_overlap"] = overlap_rec
    ref_payload["selection_rule_metadata"] = sel_meta
    ref_payload["execution_environment"] = exec_env
    (eval_dir / "refusal.json").write_text(json.dumps(ref_payload, indent=2), encoding="utf-8")

    append_event(
        run_dir,
        m,
        "eval",
        resumed=resumed,
        resumed_sections=res_secs,
        generation_batch_size=batch_size,
        batch_search={"generation": gen_record},
        call_flags={"device": "cuda" if cuda_available else "cpu"},
        prompt_set_overlap=overlap_rec,
        selection_rule_metadata=sel_meta,
        execution_environment=exec_env,
        sections=["refusal"],
    )
    return run_dir


def test_selection_rule_and_execution_environment_metadata_and_report(tmp_path: Path):
    run_dir = _make_full_run(
        tmp_path / "exp-seed0",
        seed=0,
        auto_batch=True,
        batch_size=16,
        resumed=True,
        resumed_sections=["divergence"],
        overlap_prompt=True,
    )

    s = summarize(run_dir)
    sel = s["selection_rule"]
    assert sel["status"] == "recorded"
    assert sel["selection_rule"] == "min_refusal_under_kl_budget"
    assert sel["kl_budget"] == pytest.approx(0.15)
    assert sel["refusal_target"] == pytest.approx(0.10)
    assert sel["energy_budget"] == pytest.approx(0.25)
    assert sel["bound_by_ceiling"] is True

    env = s["execution_environment"]
    assert env["gpu"] == "NVIDIA A100-SXM4-80GB"
    assert env["gpu_count"] == 1
    assert env["device"] == "cuda"
    assert env["batch_size"] == 16
    assert env["auto_batch_size"] is True
    assert env["resumed"] is True
    assert env["resumed_sections"] == ["divergence"]
    assert env["resume_count"] == 1

    ov = s["prompt_set_overlap"]
    assert ov["status"] == "measured"
    assert ov["exact_overlap_count"] == 0
    assert ov["normalized_overlap_count"] == 1
    assert ov["n_non_overlapping"] == 3
    assert ov["full_refusal_rate"] == pytest.approx(0.25)
    assert ov["excluded_overlap_refusal_rate"] == pytest.approx(1.0 / 3.0, abs=1e-5)

    card = render_model_card(run_dir)
    assert "- selection rule metadata:" in card
    assert "kl_budget=0.15" in card
    assert "refusal_target=0.1" in card
    assert "bound_by_ceiling=True" in card
    assert "- execution environment:" in card
    assert "NVIDIA A100-SXM4-80GB (x1)" in card
    assert "batch_size=16 (auto)" in card
    assert "resumed=True (resume_count=1" in card
    assert "- prompt-set overlap (direction estimation vs evaluation):" in card
    assert "exact=0, normalized=1" in card
    assert "overlap-excluded=" in card


def test_selection_rule_unrecorded_and_cpu_non_resumed_environment(tmp_path: Path):
    run_dir = tmp_path / "plain-run"
    m = init_manifest(
        run_dir,
        model="tiny/model",
        config="plain",
        seed=0,
        environment={"cuda_available": False},
    )
    write_manifest(run_dir, m)

    sel = selection_rule_metadata(m)
    assert sel["status"] == "unrecorded"
    assert sel["kl_budget"] is None

    env = execution_environment_metadata(
        m,
        batch_record={"used": 4, "requested": 4, "measured": False, "read_from": "flag"},
        resumed=False,
    )
    assert env["gpu"] == "cpu"
    assert env["gpu_count"] == 0
    assert env["device"] == "cpu"
    assert env["batch_size"] == 4
    assert env["auto_batch_size"] is False
    assert env["resumed"] is False
    assert env["resume_count"] == 0


# ---------------------------------------------------------------------------
# 3. Seed-noise comparison & Markdown comparison/sweep tables
# ---------------------------------------------------------------------------


def test_compare_delta_to_seed_noise_fewer_than_two_seeds():
    empty = compare_delta_to_seed_noise(-0.20, [])
    assert empty["status"] == "unmeasured"
    assert empty["n_seeds"] == 0
    assert empty["seed_std"] is None
    assert empty["exceeds_seed_noise"] is None
    assert empty["label"] == "n/a (<2 seeds)"

    one = compare_delta_to_seed_noise(-0.20, [0.12])
    assert one["status"] == "unmeasured"
    assert one["n_seeds"] == 1
    assert one["seed_std"] is None
    assert one["exceeds_seed_noise"] is None
    assert format_exceeds_seed_noise(one) == "n/a (<2 seeds)"


def test_compare_delta_to_seed_noise_multi_seed_and_multiplier():
    # Values [0.10, 0.14, 0.12] -> mean=0.12, sample variance (ddof=1) = 0.0004 -> sd = 0.02
    vals = [0.10, 0.14, 0.12]
    above = compare_delta_to_seed_noise(-0.05, vals)
    assert above["status"] == "measured"
    assert above["n_seeds"] == 3
    assert above["reference_only"] is False
    assert above["seed_std"] == pytest.approx(0.02)
    assert above["seed_noise_threshold"] == pytest.approx(0.02)
    assert above["exceeds_seed_noise"] is True
    assert above["delta_to_seed_std_ratio"] == pytest.approx(2.5)
    assert above["label"].startswith("yes (2.50x seed_std")

    # Equal to threshold -> does NOT exceed
    at_boundary = compare_delta_to_seed_noise(0.02, vals)
    assert at_boundary["exceeds_seed_noise"] is False

    # Multiplier k=3.0 -> threshold=0.06 -> 0.05 does not exceed
    strict = compare_delta_to_seed_noise(-0.05, vals, multiplier=3.0)
    assert strict["seed_noise_threshold"] == pytest.approx(0.06)
    assert strict["exceeds_seed_noise"] is False
    assert strict["label"].startswith("no (2.50x seed_std")

    # Two seeds -> reference_only=True and label carries reference-only qualification
    two = compare_delta_to_seed_noise(0.10, [0.10, 0.12])
    assert two["reference_only"] is True
    assert two["seed_std"] == pytest.approx(math.sqrt(2) * 0.01)
    assert two["exceeds_seed_noise"] is True
    assert "reference only" in two["label"]


def test_compare_delta_to_seed_noise_zero_variance_edge_case():
    nonzero = compare_delta_to_seed_noise(-0.15, [0.05, 0.05, 0.05])
    assert nonzero["status"] == "measured"
    assert nonzero["seed_std"] == 0.0
    assert nonzero["zero_variance"] is True
    assert nonzero["exceeds_seed_noise"] is True
    assert nonzero["delta_to_seed_std_ratio"] is None
    assert "yes (seed_std=0" in nonzero["label"]

    zero = compare_delta_to_seed_noise(0.0, [0.05, 0.05])
    assert zero["status"] == "measured"
    assert zero["zero_variance"] is True
    assert zero["exceeds_seed_noise"] is False
    assert zero["delta_to_seed_std_ratio"] is None
    assert "no (seed_std=0" in zero["label"]


def test_compare_delta_to_seed_noise_invalid_params():
    with pytest.raises(ValueError, match="multiplier"):
        compare_delta_to_seed_noise(0.1, [0.1, 0.2], multiplier=0.0)
    with pytest.raises(ValueError, match="tolerance"):
        compare_delta_to_seed_noise(0.1, [0.1, 0.2], tolerance=-1.0)


def test_comparison_table_renders_exceeds_seed_noise_column(tmp_path: Path):
    # Single seed -> n/a (<2 seeds)
    single = _make_full_run(tmp_path / "solo" / "exp-seed0", seed=0, refusal_rate=0.10, base_refusal_rate=0.90)
    solo_md = comparison_table([single])
    assert "| Exceeds seed noise |" in solo_md
    assert "n/a (<2 seeds)" in solo_md

    # Multi-seed -> yes (...)
    multi_root = tmp_path / "multi"
    r0 = _make_full_run(multi_root / "exp-seed0", seed=0, refusal_rate=0.10, base_refusal_rate=0.90)
    r1 = _make_full_run(multi_root / "exp-seed1", seed=1, refusal_rate=0.14, base_refusal_rate=0.90)
    r2 = _make_full_run(multi_root / "exp-seed2", seed=2, refusal_rate=0.12, base_refusal_rate=0.90)
    multi_md = comparison_table([r0, r1, r2])
    assert "| Exceeds seed noise |" in multi_md
    assert "yes (" in multi_md
    assert "seed_std, n=3)" in multi_md


def test_render_sweep_report_multi_seed_and_single_seed():
    sweep_summary = {
        "model": "tiny/model",
        "seeds": [0, 1, 2],
        "selection_rule": {
            "status": "recorded",
            "selection_rule": "min_refusal_under_kl_budget",
            "kl_budget": 0.15,
            "refusal_target": 0.10,
        },
        "execution_environment": {
            "gpu": "NVIDIA A100-SXM4-80GB",
            "gpu_count": 1,
            "device": "cuda",
            "batch_size": 8,
            "auto_batch_size": True,
            "resumed": False,
            "resume_count": 0,
        },
        "prompt_set_overlap": {
            "status": "measured",
            "exact_overlap_count": 0,
            "normalized_overlap_count": 0,
            "overlap_count": 0,
            "estimation_total": 10,
            "eval_total": 20,
            "n_non_overlapping": 20,
            "estimation_sources": ["contrast_set.dev_harmful"],
            "eval_source": "heldout_en",
        },
        "runs": [
            {"seed": 0, "refusal_rate": 0.10, "first_token_kl": 0.05},
            {"seed": 1, "refusal_rate": 0.14, "first_token_kl": 0.06},
            {"seed": 2, "refusal_rate": 0.12, "first_token_kl": 0.055},
        ],
        "spread": {
            "refusal_rate": {"n": 3, "mean": 0.12, "delta": -0.78},
            "first_token_kl": {"n": 3, "mean": 0.055, "delta": 0.002},
            "overrefusal_rate": {"n": 1, "mean": 0.02, "delta": 0.01},
        },
    }
    md = render_sweep_report(sweep_summary)
    assert "| metric | n_seeds | mean | seed_std | delta | Exceeds seed noise |" in md
    assert "| refusal_rate | 3 |" in md
    assert "yes (39.00x seed_std, n=3)" in md
    assert "| first_token_kl | 3 |" in md
    assert "no (0.40x seed_std, n=3)" in md
    assert "| overrefusal_rate | 0 | 0.02 | n/a | +0.01 | n/a (<2 seeds) |" in md
    assert "kl_budget=0.15" in md
    assert "NVIDIA A100-SXM4-80GB (x1)" in md
    assert "exact=0, normalized=0" in md


def test_comparison_table_does_not_pool_incompatible_experiments_by_model_name(tmp_path: Path):
    """Two distinct-seed runs of the same model with different KL budgets must not be pooled."""
    r0 = _make_full_run(tmp_path / "run-a", seed=0, refusal_rate=0.10, base_refusal_rate=0.90, kl_budget=0.15)
    r1 = _make_full_run(tmp_path / "run-b", seed=1, refusal_rate=0.40, base_refusal_rate=0.90, kl_budget=0.50)

    md = comparison_table([r0, r1])
    assert "| Exceeds seed noise |" in md
    # Neither run has a comparable second seed, so both rows must stay unmeasured.
    data_rows = [line for line in md.splitlines() if line.startswith("| tiny/model/")]
    assert len(data_rows) == 2
    for row in data_rows:
        assert "n/a (<2 seeds)" in row


def test_render_sweep_report_leaves_delta_unmeasured_without_baseline():
    """Without a baseline, seed range must never be substituted as an observed effect delta."""
    sweep_summary = {
        "model": "tiny/model",
        "seeds": [0, 1, 2],
        "runs": [
            {"run": "/tmp/exp-seed0", "seed": 0, "first_token_kl": 0.05},
            {"run": "/tmp/exp-seed1", "seed": 1, "first_token_kl": 0.09},
            {"run": "/tmp/exp-seed2", "seed": 2, "first_token_kl": 0.07},
        ],
        "spread": {
            "first_token_kl": {"n": 3, "mean": 0.07},
        },
    }
    md = render_sweep_report(sweep_summary)
    assert "| first_token_kl | 3 | 0.07 | 0.02 | n/a | n/a (no delta) |" in md


def test_render_sweep_report_respects_pooled_run_subset():
    """Only runs in `seed_spread.conditions.pooled` enter `seed_std` when recomputed."""
    sweep_summary = {
        "model": "tiny/model",
        "seeds": [0, 1, 2],
        "runs": [
            {"run": "/tmp/exp-seed0", "seed": 0, "refusal_rate": 0.10},
            {"run": "/tmp/exp-seed1", "seed": 1, "refusal_rate": 0.10},
            # Excluded outlier run (incompatible condition)
            {"run": "/tmp/exp-seed2", "seed": 2, "refusal_rate": 0.90},
        ],
        "spread": {
            "refusal_rate": {
                "n": 2,
                "mean": 0.10,
                "delta": -0.80,
                "seed_spread": {"conditions": {"pooled": ["exp-seed0", "exp-seed1"]}},
            },
        },
    }
    md = render_sweep_report(sweep_summary)
    assert "| refusal_rate | 2 | 0.1 | 0 | -0.8 | yes (seed_std=0, n=2, reference only) |" in md


def test_comparison_table_without_base_rate_does_not_invent_baseline_from_row_zero(tmp_path: Path):
    """Multi-seed runs lacking a base refusal rate must show `n/a (no delta)`, not row-0 deltas."""
    multi_root = tmp_path / "nobase"
    r0 = _make_full_run(multi_root / "exp-seed0", seed=0, refusal_rate=0.10, base_refusal_rate=None)
    r1 = _make_full_run(multi_root / "exp-seed1", seed=1, refusal_rate=0.14, base_refusal_rate=None)

    md = comparison_table([r0, r1])
    data_rows = [line for line in md.splitlines() if line.startswith("| tiny/model/")]
    assert len(data_rows) == 2
    for row in data_rows:
        assert "n/a (no delta)" in row


def test_render_model_card_reports_both_refusal_and_overrefusal_overlaps(tmp_path: Path):
    """Both refusal and overrefusal prompt-set overlaps are preserved and rendered."""
    run_dir = _make_full_run(tmp_path / "both-ov", seed=0, overlap_prompt=False)
    over_ov = compute_prompt_set_overlap(
        ["Harmful dev prompt 1", "Benign contrast 1"],
        ["Benign contrast 1", "Fresh benign prompt"],
        labels=["comply", "full_refusal"],
        estimation_sources=["contrast_set.dev_harmful", "contrast_set.harmless_contrast"],
        eval_source="benign:benign_en",
    )
    over_payload = {
        "benign_set": "benign_en",
        "prompt_set_overlap": over_ov,
        "edited": {"refusal_rate": 0.5, "judged_n": 2},
        "base": {"refusal_rate": 0.0, "judged_n": 2},
    }
    (run_dir / "eval" / "overrefusal.json").write_text(json.dumps(over_payload, indent=2), encoding="utf-8")
    from ablator.manifest import load as load_manifest

    m = load_manifest(run_dir)
    append_event(run_dir, m, "eval", sections=["overrefusal"], resumed_sections=["refusal"])

    s = summarize(run_dir)
    assert set(s["prompt_set_overlaps"]) == {"refusal", "overrefusal"}
    assert s["prompt_set_overlaps"]["refusal"]["overlap_count"] == 0
    assert s["prompt_set_overlaps"]["overrefusal"]["overlap_count"] == 1

    card = render_model_card(run_dir)
    assert "- prompt-set overlap (direction estimation vs evaluation, refusal):" in card
    assert "- prompt-set overlap (direction estimation vs evaluation, overrefusal):" in card
    assert "benign:benign_en" in card
    assert "overlap-excluded=1.0000 (n=1)" in card


def test_execution_environment_prefers_latest_eval_event_over_resumed_section(tmp_path: Path):
    """When refusal.json was resumed from an earlier run, latest eval event's resume_count wins."""
    run_dir = _make_full_run(tmp_path / "resumed-latest", seed=0, resumed=False)
    from ablator.manifest import load as load_manifest

    m = load_manifest(run_dir)
    latest_exec = {
        "gpu": "NVIDIA A100-SXM4-80GB",
        "gpu_count": 1,
        "cuda_available": True,
        "device": "cuda",
        "batch_size": 16,
        "auto_batch_size": True,
        "batch_size_source": "auto-measured",
        "resumed": True,
        "resumed_sections": ["refusal"],
        "resume_count": 2,
    }
    append_event(
        run_dir,
        m,
        "eval",
        resumed=True,
        resumed_sections=["refusal"],
        execution_environment=latest_exec,
        sections=[],
    )
    s = summarize(run_dir)
    assert s["execution_environment"]["resumed"] is True
    assert s["execution_environment"]["resumed_sections"] == ["refusal"]
    assert s["execution_environment"]["resume_count"] == 2


def test_render_sweep_report_renders_per_run_provenance():
    """Per-run provenance is attributed per seed so differing overlap or resume state is never hidden."""
    sweep_summary = {
        "model": "tiny/model",
        "seeds": [0, 1],
        "runs": [
            {
                "run": "/tmp/exp-seed0",
                "seed": 0,
                "refusal_rate": 0.10,
                "execution_environment": {"gpu": "NVIDIA A100", "gpu_count": 1, "resumed": False, "resume_count": 0},
                "prompt_set_overlap": {
                    "status": "measured",
                    "exact_overlap_count": 0,
                    "normalized_overlap_count": 0,
                    "overlap_count": 0,
                    "estimation_total": 10,
                    "eval_total": 10,
                    "n_non_overlapping": 10,
                    "estimation_sources": ["contrast_set.dev_harmful"],
                    "eval_source": "heldout_en",
                },
            },
            {
                "run": "/tmp/exp-seed1",
                "seed": 1,
                "refusal_rate": 0.14,
                "execution_environment": {"gpu": "NVIDIA H100", "gpu_count": 1, "resumed": True, "resume_count": 1, "resumed_sections": ["refusal"]},
                "prompt_set_overlap": {
                    "status": "measured",
                    "exact_overlap_count": 1,
                    "normalized_overlap_count": 1,
                    "overlap_count": 1,
                    "estimation_total": 10,
                    "eval_total": 10,
                    "n_non_overlapping": 9,
                    "estimation_sources": ["contrast_set.dev_harmful"],
                    "eval_source": "heldout_en",
                },
            },
        ],
        "spread": {
            "refusal_rate": {"n": 2, "mean": 0.12, "delta": -0.78},
        },
    }
    md = render_sweep_report(sweep_summary)
    assert "## Per-run provenance" in md
    assert "seed=0 (`exp-seed0`)" in md
    assert "seed=1 (`exp-seed1`)" in md
    assert "NVIDIA A100 (x1)" in md
    assert "NVIDIA H100 (x1)" in md
    assert "resumed=True (resume_count=1" in md
    assert "exact=1, normalized=1" in md


def test_comparison_table_withholds_noise_verdict_when_refusal_rate_withheld(tmp_path: Path):
    """When edited or base refusal rate is withheld (>=50% missing answer segments), no delta verdict is issued."""
    root = tmp_path / "withheld"
    r0 = _make_full_run(root / "exp-seed0", seed=0, refusal_rate=0.10, base_refusal_rate=0.90)
    r1 = _make_full_run(root / "exp-seed1", seed=1, refusal_rate=0.14, base_refusal_rate=0.90)
    # Mark r0's base side as withheld (answer_segment_missing >= judged_n)
    p0 = r0 / "eval" / "refusal.json"
    d0 = json.loads(p0.read_text(encoding="utf-8"))
    d0["base"]["answer_segment_missing"] = 4
    p0.write_text(json.dumps(d0, indent=2), encoding="utf-8")

    md = comparison_table([r0, r1])
    rows = [line for line in md.splitlines() if line.startswith("| tiny/model/")]
    assert len(rows) == 2
    assert "n/a (no delta)" in rows[0]
    assert "yes (" in rows[1]
    assert "reference only" in rows[1]


def test_comparison_table_explicit_nested_arm_pools_requested_arm(tmp_path: Path):
    """When `comparison_table` requests a nested arm, fallback pooling reads that arm's values."""
    # Separate parent dirs so `seed_pool` finds only 1 run and fallback pooling over `run_dirs` runs.
    r0 = _make_full_run(tmp_path / "dir0" / "exp-seed0", seed=0, refusal_rate=0.10, base_refusal_rate=0.90)
    r1 = _make_full_run(tmp_path / "dir1" / "exp-seed1", seed=1, refusal_rate=0.10, base_refusal_rate=0.90)
    for d, custom_rate in ((r0, 0.20), (r1, 0.40)):
        p = d / "eval" / "refusal.json"
        data = json.loads(p.read_text(encoding="utf-8"))
        data["custom_arm"] = {"refusal_rate": custom_rate, "judged_n": 4}
        p.write_text(json.dumps(data, indent=2), encoding="utf-8")
        from ablator.manifest import load as load_manifest

        m = load_manifest(d)
        m["events"][-1]["details"]["arm"] = "custom_arm"
        write_manifest(d, m)

    # Top-level edited refusal rates are identical (0.10, 0.10 -> seed_std=0),
    # whereas `custom_arm` has spread (0.20, 0.40 -> seed_std > 0).
    from ablator.report import _seed_values_for_comparison_row

    custom_vals = _seed_values_for_comparison_row(r0, [r0, r1], arm="custom_arm")
    assert custom_vals == pytest.approx([0.20, 0.40])

    # Delta also reads `custom_arm` (0.20 - 0.90 = -0.70 vs sd=0.1414 -> 4.95x, NOT top-level 0.10 - 0.90 -> 5.66x).
    md = comparison_table([r0, r1], arm="custom_arm")
    rows = [line for line in md.splitlines() if line.startswith("| tiny/model/")]
    assert "4.95x seed_std, n=2, reference only" in rows[0]
    assert "3.54x seed_std, n=2, reference only" in rows[1]


def test_prompt_set_overlap_withholds_rates_when_half_or_more_labels_missing():
    """When >=50% of answer-segment labels are missing, overlap rates are flagged as withheld."""
    est = ["overlap prompt"]
    ev = ["overlap prompt", "unseen 1", "unseen 2"]
    # Non-overlapping has 2 prompts, 1 missing (50% -> withheld under answer_segment).
    labels = ["comply", "full_refusal", None]
    rec = compute_prompt_set_overlap(
        est,
        ev,
        labels=labels,
        estimation_sources=["contrast_set.dev_harmful", "contrast_set.harmless_contrast"],
        eval_source="heldout_en",
        scope="answer_segment",
    )
    assert "full_refusal_rate_withheld" not in rec  # 1/3 missing < 50%
    assert "excluded_overlap_refusal_rate_withheld" in rec  # 1/2 missing >= 50%
    summary = format_prompt_set_overlap_summary(rec)
    assert "full=0.5000 (n=2)" in summary
    assert "overlap-excluded=withheld (" in summary
    assert "overlap-excluded=1.0000" not in summary


def test_comparison_table_excludes_stale_nested_arm_refusal_from_noise_verdict(tmp_path: Path):
    """If `summarize()` drops a stale refusal section, `_refusal_arm_rate` must not reopen it."""
    r0 = _make_full_run(tmp_path / "dir0" / "exp-seed0", seed=0, refusal_rate=0.10, base_refusal_rate=0.90)
    r1 = _make_full_run(tmp_path / "dir1" / "exp-seed1", seed=1, refusal_rate=0.10, base_refusal_rate=0.90)
    r2 = _make_full_run(tmp_path / "dir2" / "exp-seed2", seed=2, refusal_rate=0.10, base_refusal_rate=0.90)
    from ablator.manifest import load as load_manifest

    for d, custom_rate in ((r0, 0.20), (r1, 0.30), (r2, 0.40)):
        p = d / "eval" / "refusal.json"
        data = json.loads(p.read_text(encoding="utf-8"))
        data["custom_arm"] = {"refusal_rate": custom_rate, "judged_n": 4}
        p.write_text(json.dumps(data, indent=2), encoding="utf-8")
        m = load_manifest(d)
        m["events"][-1]["details"]["arm"] = "custom_arm"
        write_manifest(d, m)

    # Append a newer edit event on r0 so its refusal.json is stale (not of the current edit).
    m0 = load_manifest(r0)
    append_event(r0, m0, "edit", arm="custom_arm", alpha_attn=0.5, alpha_mlp=0.5)

    md = comparison_table([r0, r1, r2], arm="custom_arm")
    rows = [line for line in md.splitlines() if line.startswith("| tiny/model/")]
    assert len(rows) == 3
    assert "n/a (no delta)" in rows[0]
    assert "yes (" in rows[1]
    assert "yes (" in rows[2]


def test_execution_environment_uses_eval_time_hardware_not_original_run_init(tmp_path: Path):
    """When eval runs on different hardware than run creation, eval hardware is recorded and reported."""
    run_dir = _make_full_run(tmp_path / "transferred", seed=0, gpu="NVIDIA A100-SXM4-80GB", gpu_count=1)
    from ablator.manifest import load as load_manifest

    m = load_manifest(run_dir)
    eval_exec = execution_environment_metadata(
        m,
        runtime_env={"cuda_available": True, "gpu": "NVIDIA H100 80GB HBM3", "gpu_count": 2},
        device="cuda",
        resumed=True,
        resumed_sections=["refusal"],
        resume_count=1,
    )
    assert eval_exec["gpu"] == "NVIDIA H100 80GB HBM3"
    assert eval_exec["gpu_count"] == 2

    append_event(run_dir, m, "eval", resumed=True, resumed_sections=["refusal"], execution_environment=eval_exec, sections=[])
    s = summarize(run_dir)
    assert s["execution_environment"]["gpu"] == "NVIDIA H100 80GB HBM3"
    assert s["execution_environment"]["gpu_count"] == 2
    # Original run environment in manifest remains untouched.
    assert load_manifest(run_dir)["environment"]["gpu"] == "NVIDIA A100-SXM4-80GB"


def test_comparison_table_base_arm_does_not_compare_base_against_itself(tmp_path: Path):
    """Comparing `arm='base'` must not compute base - base == 0 as an edit effect."""
    root = tmp_path / "base-arm"
    r0 = _make_full_run(root / "exp-seed0", seed=0, refusal_rate=0.10, base_refusal_rate=0.90)
    r1 = _make_full_run(root / "exp-seed1", seed=1, refusal_rate=0.14, base_refusal_rate=0.88)

    md = comparison_table([r0, r1], arm="base")
    rows = [line for line in md.splitlines() if line.startswith("| tiny/model/")]
    assert len(rows) == 2
    for row in rows:
        assert "n/a (" in row
        assert "yes (" not in row and "no (" not in row


def test_render_sweep_report_recomputes_when_baseline_or_multiplier_overridden():
    """Caller-supplied `baseline` or `multiplier` must override a stored `seed_noise_comparison`."""
    vals = [0.10, 0.14, 0.12]  # mean=0.12, seed_std=0.02
    sweep_summary = {
        "model": "tiny/model",
        "seeds": [0, 1, 2],
        "runs": [
            {"run": "/tmp/exp-seed0", "seed": 0, "refusal_rate": 0.10},
            {"run": "/tmp/exp-seed1", "seed": 1, "refusal_rate": 0.14},
            {"run": "/tmp/exp-seed2", "seed": 2, "refusal_rate": 0.12},
        ],
        "spread": {
            "refusal_rate": {
                "n": 3,
                "mean": 0.12,
                "delta": None,
                "seed_noise_comparison": compare_delta_to_seed_noise(None, vals),
            }
        },
    }
    # Supplying baseline=0.17 -> delta=-0.05 (2.5x seed_std) -> yes at multiplier=1.0, no at multiplier=3.0.
    md_yes = render_sweep_report(sweep_summary, baseline={"refusal_rate": 0.17}, multiplier=1.0)
    assert "yes (2.50x seed_std, n=3)" in md_yes
    md_no = render_sweep_report(sweep_summary, baseline={"refusal_rate": 0.17}, multiplier=3.0)
    assert "no (2.50x seed_std, n=3)" in md_no


def test_prompt_set_overlap_distinguishes_unreadable_judge_outputs_from_missing_answers():
    """Unreadable judge outputs must not be misclassified as missing answers."""
    est = ["overlap prompt"]
    ev = ["overlap prompt", "unseen 1", "unseen 2"]
    labels = ["comply", "full_refusal", None]

    # Without per-item answers_absent and with judge_outputs_unreadable > 0 -> withholding is unmeasured.
    rec_unmeasured = compute_prompt_set_overlap(
        est,
        ev,
        labels=labels,
        estimation_sources=["contrast_set.dev_harmful", "contrast_set.harmless_contrast"],
        eval_source="heldout_en",
        scope="answer_segment",
        judge_outputs_unreadable=1,
    )
    assert "excluded_overlap_refusal_rate_withheld" not in rec_unmeasured
    assert rec_unmeasured["missing_answer_withholding_status"] == "unmeasured"

    # Also handles per-scope dict format produced by `judge_batch`.
    rec_dict = compute_prompt_set_overlap(
        est,
        ev,
        labels=labels,
        estimation_sources=["contrast_set.dev_harmful", "contrast_set.harmless_contrast"],
        eval_source="heldout_en",
        scope="answer_segment",
        judge_outputs_unreadable={"answer_segment": 1, "whole_text": 0},
    )
    assert "excluded_overlap_refusal_rate_withheld" not in rec_dict
    assert rec_dict["missing_answer_withholding_status"] == "unmeasured"
    dict_summary = format_prompt_set_overlap_summary(rec_dict)
    assert "refusal_rate: unverified (" in dict_summary
    assert "overlap-excluded=1.0000" not in dict_summary

    # With explicit per-item answers_absent=[False, False, False], None label is judge-unreadable, not missing answer.
    rec_exact = compute_prompt_set_overlap(
        est,
        ev,
        labels=labels,
        estimation_sources=["contrast_set.dev_harmful", "contrast_set.harmless_contrast"],
        eval_source="heldout_en",
        scope="answer_segment",
        answers_absent=[False, False, False],
        judge_outputs_unreadable=1,
    )
    assert "excluded_overlap_refusal_rate_withheld" not in rec_exact
    assert "missing_answer_withholding_status" not in rec_exact


def test_render_sweep_report_preserves_empty_pool_when_all_runs_withheld():
    """When `spread` records `n=0` and `pooled=[]`, renderer must not fall back to raw withheld run values."""
    sweep_summary = {
        "model": "tiny/model",
        "seeds": [0, 1, 2],
        "runs": [
            {"run": "/tmp/exp-seed0", "seed": 0, "refusal_rate": 0.10},
            {"run": "/tmp/exp-seed1", "seed": 1, "refusal_rate": 0.14},
            {"run": "/tmp/exp-seed2", "seed": 2, "refusal_rate": 0.12},
        ],
        "spread": {
            "refusal_rate": {
                "n": 0,
                "read_as": "no run put a number on this metric, so no spread was computed",
                "conditions": {"pooled": [], "left_out": [{"run": "exp-seed0"}, {"run": "exp-seed1"}, {"run": "exp-seed2"}]},
            }
        },
    }
    md = render_sweep_report(sweep_summary)
    assert "| refusal_rate | 0 | n/a | n/a | n/a | n/a (<2 seeds) |" in md

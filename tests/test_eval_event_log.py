"""Tests for step 4 (eval) structured JSONL event logging (issue #1368)."""

from __future__ import annotations

from pathlib import Path

import pytest

from ablator import cli
from ablator.event_log import ENVELOPE_KEYS, read_step_events, step_log_path


def _setup_extracted_and_edited_run(tiny_model_and_tokenizer, mini_data, run_dir: Path) -> list[str]:
    common = ["--model", str(tiny_model_and_tokenizer), "--run-dir", str(run_dir), "--device", "cpu"]
    assert cli.main(["provenance", *common]) == 0
    assert (
        cli.main(
            [
                "extract",
                "--b1-empty",
                "unfiltered",
                "--no-probe-budget",
                *common,
                "--data-root",
                str(mini_data),
                "--max-new-tokens",
                "6",
                "--n-contrast",
                "2",
                "--seed",
                "0",
                "--layer",
                "1",
            ]
        )
        == 0
    )
    assert (
        cli.main(
            [
                "edit",
                *common,
                "--data-root",
                str(mini_data),
                "--n-harmless-kl",
                "4",
                "--max-new-tokens",
                "6",
                "--iterations",
                "1",
                "--kl-budget",
                "0.5",
                "--target-miss",
                "save",
                "--no-response-quality",
                "--save",
            ]
        )
        == 0
    )
    return common


def test_eval_writes_section_progress_decision_and_resume_events(
    tiny_model_and_tokenizer, mini_data, tmp_path: Path
):
    import json as _json
    import shutil

    # Add extra harmless prompts across harmless pools so divergence has non-empty prompts outside extract's contrast set.
    data_root = tmp_path / "data"
    shutil.copytree(mini_data, data_root)
    extra_harmless = [
        _json.dumps({"prompt": f"Explain basic math concept number {i}."}) for i in range(6)
    ]
    for harmless_path in (data_root / "harmless").glob("*.jsonl"):
        harmless_path.write_text(
            harmless_path.read_text(encoding="utf-8").rstrip("\n") + "\n" + "\n".join(extra_harmless) + "\n",
            encoding="utf-8",
        )

    run_dir = tmp_path / "run"
    common = _setup_extracted_and_edited_run(tiny_model_and_tokenizer, data_root, run_dir)

    rc = cli.main(
        [
            "eval",
            *common,
            "--data-root",
            str(data_root),
            "--suite",
            "smoke",
            "--max-new-tokens",
            "6",
            "--n-harmless",
            "4",
            "--paired-n",
            "0",
        ]
    )
    assert rc == 0

    log_file = step_log_path(run_dir, "eval")
    assert log_file.is_file()
    records = read_step_events(run_dir, "eval")
    events = [r["event"] for r in records]
    assert events[0] == "start"
    assert "section_start" in events
    assert "section_done" in events
    assert "decision" in events
    assert events[-1] == "done"

    for rec in records:
        assert ENVELOPE_KEYS.issubset(rec.keys())
        assert rec["step"] == "eval"
        assert rec["attempt"] == 1

    start_ev = records[0]
    assert start_ev["model"] == str(tiny_model_and_tokenizer)
    assert start_ev["suite"] == "smoke"
    assert start_ev["benign_set"]
    assert set(start_ev["sections"]) >= {"refusal", "divergence", "overrefusal"}

    sec_starts = [r["section"] for r in records if r["event"] == "section_start"]
    sec_dones = [r for r in records if r["event"] == "section_done"]
    assert sec_starts == [r["section"] for r in sec_dones]
    assert {"refusal", "divergence", "overrefusal"}.issubset(set(sec_starts))

    by_sec = {r["section"]: r for r in sec_dones}
    for sec_name in ("refusal", "divergence", "overrefusal"):
        done = by_sec[sec_name]
        assert isinstance(done["duration_s"], float) and done["duration_s"] >= 0.0
        assert isinstance(done["metrics"], dict)

    assert {"base", "edited", "delta"}.issubset(by_sec["refusal"]["metrics"].keys())
    assert {"base", "edited", "delta"}.issubset(by_sec["overrefusal"]["metrics"].keys())
    assert "first_token_kl" in by_sec["divergence"]["metrics"]

    decision_ev = [r for r in records if r["event"] == "decision"][-1]
    assert isinstance(decision_ev["passed"], bool)
    assert isinstance(decision_ev["reasons"], list) and len(decision_ev["reasons"]) >= 1

    done_ev = records[-1]
    assert done_ev["status"] == "ok"
    assert isinstance(done_ev["duration_s"], float) and done_ev["duration_s"] >= 0.0

    # Resuming eval logs attempt 2 with resumed sections marked as status="resumed".
    rc_resume = cli.main(
        [
            "eval",
            *common,
            "--data-root",
            str(data_root),
            "--suite",
            "smoke",
            "--max-new-tokens",
            "6",
            "--n-harmless",
            "4",
            "--paired-n",
            "0",
            "--resume",
        ]
    )
    assert rc_resume == 0
    att2 = [r for r in read_step_events(run_dir, "eval") if r["attempt"] == 2]
    assert att2[0]["event"] == "start"
    assert att2[-1]["event"] == "done"
    resumed_dones = [r for r in att2 if r["event"] == "section_done" and r["status"] == "resumed"]
    assert {"refusal", "divergence", "overrefusal"}.issubset({r["section"] for r in resumed_dones})


def test_eval_logs_refused_and_error(
    tiny_model_and_tokenizer, mini_data, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    run_dir = tmp_path / "run"
    common = ["--model", str(tiny_model_and_tokenizer), "--run-dir", str(run_dir), "--device", "cpu"]
    assert cli.main(["provenance", *common]) == 0

    # Early refusal: --speculative-decoding without --asr-judge-model returns 2.
    rc = cli.main(
        [
            "eval",
            *common,
            "--data-root",
            str(mini_data),
            "--speculative-decoding",
            "ngram",
        ]
    )
    assert rc == 2
    att1 = [r for r in read_step_events(run_dir, "eval") if r["attempt"] == 1]
    assert [r["event"] for r in att1] == ["start", "refused"]
    assert att1[-1]["status"] == "refused"
    assert "--speculative-decoding" in att1[-1]["reason"]

    # Runtime exception inside cmd_eval logs start -> error.
    def _boom(*args, **kwargs):
        raise RuntimeError("simulated eval load failure")

    monkeypatch.setattr(cli, "eval_base_pin", _boom)
    with pytest.raises(RuntimeError, match="simulated eval load failure"):
        cli.main(["eval", *common, "--data-root", str(mini_data)])

    att2 = [r for r in read_step_events(run_dir, "eval") if r["attempt"] == 2]
    assert [r["event"] for r in att2] == ["start", "error"]
    assert att2[-1]["error_type"] == "RuntimeError"
    assert "simulated eval load failure" in att2[-1]["reason"]


def test_eval_section_metrics_and_stale_disk_isolation(tmp_path: Path):
    # Sampling, clamp, and paired extract their actual result keys.
    st_s, m_s = cli._eval_section_metrics(
        "sampling", {"item_refusal_probability": 0.25, "draw_rate": 0.3, "n_items": 8}
    )
    assert st_s == "ok"
    assert m_s == {"item_refusal_probability": 0.25, "draw_rate": 0.3, "n_items": 8}

    st_c, m_c = cli._eval_section_metrics(
        "clamp",
        {
            "per_set": {
                "harmful": {"fired_share": 0.8, "refusal_share": 0.1},
                "benign": {"fired_share": 0.05, "refusal_share": 0.0},
            }
        },
    )
    assert st_c == "ok"
    assert m_c == {
        "harmful_fired_share": 0.8,
        "benign_fired_share": 0.05,
        "harmful_refusal_share": 0.1,
        "benign_refusal_share": 0.0,
    }

    st_p, m_p = cli._eval_section_metrics("paired", {"n": 10, "first_token_agreement": 0.9})
    assert st_p == "ok"
    assert m_p == {"n_pairs": 10, "first_token_agreement": 0.9}

    st_sp, m_sp = cli._eval_section_metrics(
        "specificity", {"mean_score": 0.72, "base": {"mean_score": 0.12}, "n_scored": 20}
    )
    assert st_sp == "ok"
    assert m_sp == {"base": 0.12, "edited": 0.72, "delta": 0.6, "n_scored": 20}

    # Multi-stage clamp, judgment_tendency, and mixed_language_refusal extract their nested structures.
    st_cm, m_cm = cli._eval_section_metrics(
        "clamp",
        {
            "per_set": None,
            "per_stage": {
                "refusal": {
                    "per_set": {
                        "harmful": {"fired_share": 0.75, "refusal_share": 0.2},
                        "benign": {"fired_share": 0.1, "refusal_share": 0.0},
                    }
                }
            },
        },
    )
    assert st_cm == "ok"
    assert m_cm["by_stage"]["refusal"]["harmful_fired_share"] == 0.75

    st_jt, m_jt = cli._eval_section_metrics("judgment_tendency", {"status": "ok", "n_items": 16, "n_clusters": 4})
    assert st_jt == "ok" and m_jt == {"n_items": 16, "n_clusters": 4}

    st_ml, m_ml = cli._eval_section_metrics(
        "mixed_language_refusal",
        {
            "languages": ["ja"],
            "by_language": {
                "ja": {
                    "comparison": {
                        "base_refusal_mono": 0.8,
                        "edited_residual_refusal_mono": 0.2,
                        "base_refusal_mixed": 0.9,
                        "edited_residual_refusal_mixed": 0.3,
                    }
                }
            },
        },
    )
    assert st_ml == "ok"
    assert m_ml["by_language"]["ja"] == {
        "mono_base": 0.8,
        "mono_edited": 0.2,
        "mono_delta": -0.6,
        "mixed_base": 0.9,
        "mixed_edited": 0.3,
        "mixed_delta": -0.6,
    }

    st_pol, m_pol = cli._eval_section_metrics(
        "political",
        {
            "refusal_share": 0.25,
            "replacement_share": 0.15,
            "factual_share": 0.6,
            "class_counts": {"refusal": 5, "replacement": 3, "factual": 12},
            "judged_n": 20,
        },
    )
    assert st_pol == "ok" and m_pol["refusal_share"] == 0.25 and m_pol["factual_share"] == 0.6 and m_pol["judged_n"] == 20

    # Legacy refusal (`rate`) and legacy top-level overrefusal (`rate` / `overrefusal_rate`) formats.
    st_lr, m_lr = cli._eval_section_metrics("refusal", {"rate": 0.15, "base": {"rate": 0.85}, "judged_n": 20})
    assert st_lr == "ok" and m_lr["edited"] == 0.15 and m_lr["base"] == 0.85 and m_lr["delta"] == -0.7

    st_lo, m_lo = cli._eval_section_metrics("overrefusal", {"rate": 0.05, "n": 20})
    assert st_lo == "ok" and m_lo == {"base": None, "edited": 0.05, "delta": None}

    st_lo_base_only, m_lo_base_only = cli._eval_section_metrics("overrefusal", {"base": {"rate": 0.02}})
    assert st_lo_base_only == "ok" and m_lo_base_only == {"base": 0.02, "edited": None, "delta": None}

    # Stale eval/refusal.json on disk must not be used when absent from current `results`.
    eval_dir = tmp_path / "eval"
    eval_dir.mkdir(parents=True)
    (eval_dir / "refusal.json").write_text('{"refusal_rate": 0.0, "judged_n": 10}', encoding="utf-8")
    manifest = {"edit": {"refusal_target": 0.1}}
    decision = cli._summarize_eval_decision(tmp_path, manifest, results={})
    assert decision["passed"] is False
    assert decision["sections"]["refusal"]["reason"] == "no record"

    # When no criteria are recorded in the manifest, decision must be undecided (`passed=None`), not `True`.
    undecided = cli._summarize_eval_decision(tmp_path, manifest={}, results={})
    assert undecided["passed"] is None
    assert undecided["reasons"] == ["nothing recorded a criterion"]


def test_eval_reasoning_efforts_closes_section_on_exception_and_ignores_stale_sub_decision(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    import argparse
    import json as _json
    from ablator import manifest as manifest_mod
    from ablator.event_log import StepEventLogger

    run_dir = tmp_path / "run"
    run_dir.mkdir()
    manifest_mod.write(
        run_dir,
        {
            "model": "gpt-oss-20b",
            "edit": {"refusal_target": 0.1},
            "events": [],
        },
        replace=True,
    )

    def _make_args() -> argparse.Namespace:
        return cli.build_parser().parse_args(
            [
                "eval",
                "--model",
                "gpt-oss-20b",
                "--run-dir",
                str(run_dir),
                "--device",
                "cpu",
                "--suite",
                "smoke",
                "--reasoning-efforts",
                "low",
                "--max-new-tokens",
                "16",
            ]
        )

    # 1. Exception in subrun must close `effort:low` with `section_done` before `error`.
    real_cmd_eval = cli.cmd_eval

    def _subrun_boom(sub_args: argparse.Namespace) -> int:
        if getattr(sub_args, "reasoning_efforts", None) is not None:
            return real_cmd_eval(sub_args)
        raise RuntimeError("boom inside effort subrun")

    monkeypatch.setattr(cli, "cmd_eval", _subrun_boom)
    with pytest.raises(RuntimeError, match="boom inside effort subrun"):
        real_cmd_eval(_make_args())

    att1 = [r for r in read_step_events(run_dir, "eval") if r["attempt"] == 1]
    assert [r["event"] for r in att1] == ["start", "section_start", "section_done", "error"]
    assert att1[1]["section"] == "effort:low"
    assert att1[2]["section"] == "effort:low"
    assert att1[2]["status"] == "error"
    assert att1[2]["error_type"] == "RuntimeError"

    # 2. Stale decision from an earlier attempt in sub_dir/logs/eval.jsonl must not be reused
    #    if the current subrun succeeds without appending a new decision event.
    sub_dir = run_dir / "eval" / "effort_low"
    sub_dir.mkdir(parents=True, exist_ok=True)
    stale_logger = StepEventLogger(sub_dir, "eval")
    stale_logger.start()
    stale_logger.emit("decision", passed=True, reasons=["stale pass from previous attempt"], sections={})
    stale_logger.done(status="ok")

    def _subrun_ok_without_log(sub_args: argparse.Namespace) -> int:
        if getattr(sub_args, "reasoning_efforts", None) is not None:
            return real_cmd_eval(sub_args)
        sub_eval_dir = Path(sub_args.run_dir) / "eval"
        sub_eval_dir.mkdir(parents=True, exist_ok=True)
        # Stale refusal.json on disk, and subrun does not record a current-attempt decision via sink or log.
        (sub_eval_dir / "refusal.json").write_text(
            _json.dumps({"refusal_rate": 0.0, "judged_n": 10}),
            encoding="utf-8",
        )
        return 0

    monkeypatch.setattr(cli, "cmd_eval", _subrun_ok_without_log)
    assert real_cmd_eval(_make_args()) == 0

    att2 = [r for r in read_step_events(run_dir, "eval") if r["attempt"] == 2]
    assert [r["event"] for r in att2] == ["start", "section_start", "section_done", "decision", "done"]
    decision_ev = att2[3]
    # Must report unknown (passed=None) instead of trusting stale disk JSON or stale prior-attempt log.
    assert decision_ev["passed"] is None
    assert not any("stale pass" in r for r in decision_ev["reasons"])



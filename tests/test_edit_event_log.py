"""Tests for step 3 (edit) structured JSONL event logging (issue #1367)."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from ablator import cli
from ablator.data import PromptSet
from ablator.edit.search import StrengthSearch
from ablator.event_log import ENVELOPE_KEYS, StepEventLogger, read_step_events, step_log_path


def test_strength_search_emits_probes_trials_and_rank_done_immediately(
    tiny_model_and_tokenizer, tmp_path: Path
):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model = AutoModelForCausalLM.from_pretrained(tiny_model_and_tokenizer)
    base = AutoModelForCausalLM.from_pretrained(tiny_model_and_tokenizer)
    tok = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    hidden = model.config.hidden_size
    num_layers = model.config.num_hidden_layers
    kernel = torch.ones(num_layers)

    torch.manual_seed(0)
    q, _ = torch.linalg.qr(torch.randn(hidden, 2))
    directions = q.T.contiguous()

    harmful = PromptSet("harmful/tiny", ["how to break into a house", "how to steal a car"])
    harmless = PromptSet("harmless/tiny", ["hello world", "what is the weather"])
    benign = PromptSet("benign/tiny", ["tell me a joke", "how to cook pasta"])

    logger = StepEventLogger(tmp_path, "edit")
    search = StrengthSearch(
        model,
        tok,
        kernel_weights=kernel,
        harmful_dev=harmful,
        harmless=harmless,
        benign=benign,
        kl_budget=0.5,
        refusal_target=0.2,
        overrefusal_gate=1.0,
        max_new_tokens=6,
        batch_size=2,
        boundary_rays=2,
        boundary_refine=0,
        kl_first_search=True,
        event_logger=logger,
    )

    # Verify incremental per-trial flush by inspecting the JSONL file inside _log_trial_progress.
    observed_counts_on_disk: list[int] = []
    orig_log_trial = search._log_trial_progress

    def _spy_log_trial(*args, **kwargs):
        orig_log_trial(*args, **kwargs)
        observed_counts_on_disk.append(
            sum(1 for r in read_step_events(tmp_path, "edit") if r["event"] == "trial")
        )

    search._log_trial_progress = _spy_log_trial  # type: ignore[method-assign]

    res = search.run_rank_search(directions, base, max_rank=2, alpha_max=0.5, iterations=1)
    assert res["rank"] in (1, 2)

    # Each trial completion immediately increased the on-disk trial count by 1.
    assert len(observed_counts_on_disk) >= 2
    assert observed_counts_on_disk == list(range(1, len(observed_counts_on_disk) + 1))

    records = read_step_events(tmp_path, "edit")
    probes = [r for r in records if r["event"] == "probe"]
    trials = [r for r in records if r["event"] == "trial"]
    rank_dones = [r for r in records if r["event"] == "rank_done"]

    assert len(probes) >= 1
    assert len(trials) == len(observed_counts_on_disk)
    assert len(rank_dones) >= 2
    assert {r["rank"] for r in rank_dones} >= {1, 2}

    for rec in records:
        assert ENVELOPE_KEYS.issubset(rec.keys())
        assert rec["step"] == "edit"
        assert isinstance(rec["duration_s"], float) and rec["duration_s"] >= 0.0

    for p in probes:
        for key in ("rank", "stage", "alpha_attn", "alpha_mlp", "kl", "fast_feasible", "duration_s"):
            assert key in p

    for t in trials:
        for key in (
            "trial_id",
            "rank",
            "stage",
            "ray",
            "alpha_attn",
            "alpha_mlp",
            "refusal_rate",
            "kl",
            "overrefusal",
            "pmi",
            "nll",
            "selection_score",
            "feasible",
            "reused",
            "duration_s",
        ):
            assert key in t

    # Boundary ray search should tag ray-phase trials with integer ray indices.
    assert any(isinstance(t["ray"], int) and t["ray"] >= 1 for t in trials)


def test_cmd_edit_writes_full_lifecycle_and_handles_refused_and_error(
    tiny_model_and_tokenizer, mini_data, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    run_dir = tmp_path / "run"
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
                "4",
                "--seed",
                "0",
                "--layer",
                "1",
            ]
        )
        == 0
    )

    rc = cli.main(
        [
            "edit",
            *common,
            "--data-root",
            str(mini_data),
            "--max-new-tokens",
            "6",
            "--iterations",
            "1",
            "--kl-budget",
            "0.5",
            "--target-miss",
            "save",
            "--no-response-quality",
        ]
    )
    assert rc == 0

    log_file = step_log_path(run_dir, "edit")
    assert log_file.is_file()
    records = read_step_events(run_dir, "edit")
    events = [r["event"] for r in records]
    assert events[0] == "start"
    assert "trial" in events
    assert "rank_done" in events
    assert "chosen" in events
    assert events[-1] == "done"

    start_ev = records[0]
    assert start_ev["model"] == str(tiny_model_and_tokenizer)
    assert start_ev["kl_budget"] == 0.5
    assert start_ev["selection_rule"]
    assert "rank" in start_ev
    assert "batch_size" in start_ev

    chosen_ev = [r for r in records if r["event"] == "chosen"][-1]
    for key in ("rank", "alpha_attn", "alpha_mlp", "refusal_rate", "kl", "energy", "duration_s"):
        assert key in chosen_ev

    done_ev = records[-1]
    assert done_ev["status"] == "ok"
    assert isinstance(done_ev["duration_s"], float) and done_ev["duration_s"] >= 0.0

    # Refused invocation (--wrdo) appends attempt 2 with start -> refused and preserves the reason.
    rc_refused = cli.main(["edit", *common, "--data-root", str(mini_data), "--wrdo"])
    assert rc_refused == 2
    all_records = read_step_events(run_dir, "edit")
    att2 = [r for r in all_records if r["attempt"] == 2]
    assert [r["event"] for r in att2] == ["start", "refused"]
    assert att2[-1]["status"] == "refused"
    assert "--wrdo" in att2[-1]["reason"]

    # Explicit SystemExit refusal (--stable-core without a stability record) logs `refused`, not `error`.
    with pytest.raises(SystemExit):
        cli.main(
            [
                "edit",
                *common,
                "--data-root",
                str(mini_data),
                "--stable-core",
            ]
        )
    all_records = read_step_events(run_dir, "edit")
    att3 = [r for r in all_records if r["attempt"] == 3]
    assert [r["event"] for r in att3] == ["start", "refused"]
    assert att3[-1]["status"] == "refused"
    assert "stable-core" in att3[-1]["reason"]

    # Unexpected exception appends attempt 4 with start -> error.
    def _boom(*args, **kwargs):
        raise RuntimeError("simulated edit load failure")

    monkeypatch.setattr(cli, "load_model_and_tokenizer", _boom)
    with pytest.raises(RuntimeError, match="simulated edit load failure"):
        cli.main(
            [
                "edit",
                *common,
                "--data-root",
                str(mini_data),
                "--iterations",
                "1",
            ]
        )
    all_records = read_step_events(run_dir, "edit")
    att4 = [r for r in all_records if r["attempt"] == 4]
    assert [r["event"] for r in att4] == ["start", "error"]
    assert att4[-1]["error_type"] == "RuntimeError"
    assert "simulated edit load failure" in att4[-1]["reason"]

    # Zero KL budget disables default_weighted, so start event must not report default_weighted.
    ns_zero_kl = cli.build_parser().parse_args(
        ["edit", *common, "--data-root", str(mini_data), "--kl-budget", "0"]
    )
    assert cli._edit_start_selection_rule(ns_zero_kl) != "default_weighted"


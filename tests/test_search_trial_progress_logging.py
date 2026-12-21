"""Per-trial progress logging during strength, rank, and shape search (issue #1004)."""

from __future__ import annotations

import builtins
import io
import json
import re
import sys
from pathlib import Path

import pytest
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ablator import manifest as manifest_mod
from ablator.cli import main as cli_main
from ablator.data import PromptSet, load_jsonl
from ablator.edit.search import StrengthSearch
from ablator.extract.direction import difference_of_means
from ablator.extract.residuals import collect_hidden_states

DATA = PROJECT_ROOT / "data"

_NEW_TRIAL_RE = re.compile(r"^(?:\[[^\]]+\]\s+)?trial\s+\d+(?:/<=\d+)?\s+\([^)]+\):")
_REUSED_TRIAL_RE = re.compile(r"^(?:\[[^\]]+\]\s+)?trial\s+reused\s+\([^)]+\):")
_FAST_PROBE_RE = re.compile(r"^(?:\[[^\]]+\]\s+)?probe\s+\d+\s+\([^)]*kl-first[^)]*\):")


def _sets():
    harmful = PromptSet("h", load_jsonl(DATA / "harmful" / "pool_en.jsonl")[:4])
    harmless = PromptSet("g", load_jsonl(DATA / "harmless" / "pool_en.jsonl")[:4])
    benign = PromptSet("b", load_jsonl(DATA / "benign" / "gate_en.jsonl")[:3])
    return harmful, harmless, benign


def _tiny_models_and_direction(tiny_model_and_tokenizer):
    model = AutoModelForCausalLM.from_pretrained(tiny_model_and_tokenizer)
    model.eval()
    base = AutoModelForCausalLM.from_pretrained(tiny_model_and_tokenizer)
    base.eval()
    tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    sets = _sets()
    h_states = collect_hidden_states(model, tokenizer, sets[0], batch_size=4)
    g_states = collect_hidden_states(model, tokenizer, sets[1], batch_size=4)
    direction = difference_of_means(h_states, g_states)[-1]
    return model, base, tokenizer, sets, direction


def _split_progress_lines(stdout: str) -> tuple[list[str], list[str]]:
    lines = [line for line in stdout.splitlines() if line.strip()]
    measured = [line for line in lines if _NEW_TRIAL_RE.match(line)]
    reused = [line for line in lines if _REUSED_TRIAL_RE.match(line)]
    return measured, reused


def test_single_run_progress_logging_counts_fields_flush_and_trace_unchanged(
    tiny_model_and_tokenizer, capsys, monkeypatch
):
    model, base, tokenizer, sets, direction = _tiny_models_and_direction(tiny_model_and_tokenizer)
    search = StrengthSearch(
        model,
        tokenizer,
        kernel_weights=torch.ones(model.config.num_hidden_layers),
        harmful_dev=sets[0],
        harmless=sets[1],
        benign=sets[2],
        kl_budget=0.5,
        overrefusal_gate=20,
        max_new_tokens=6,
        batch_size=4,
    )

    flush_flags: list[bool] = []
    real_print = builtins.print

    def spy_print(*args, **kwargs):
        flush_flags.append(bool(kwargs.get("flush", False)))
        return real_print(*args, **kwargs)

    monkeypatch.setattr(builtins, "print", spy_print)

    iterations = 2
    expected_bound, _ = search.trials_per_shape_bound(iterations)
    result = search.run(direction, base, alpha_max=1.0, iterations=iterations)

    captured = capsys.readouterr().out
    measured, reused = _split_progress_lines(captured)

    # Every progress print was flushed immediately.
    assert flush_flags and all(flush_flags), flush_flags

    # Newly measured trial lines match the trace count; reused lines match cache-reuse count.
    n_trials = len(result["trace"])
    n_reuses = result["duplicate_work"]["alphas_read_from_the_trace"]["points"]
    assert len(measured) == n_trials and n_trials >= 1, (measured, n_trials)
    assert len(reused) == n_reuses, (reused, n_reuses)

    for idx, line in enumerate(measured, start=1):
        assert f"trial {idx}/<={expected_bound}" in line, line
        assert line.isascii(), line
        assert "stage " in line and "binary" in line, line
        assert "alpha_attn " in line and "alpha_mlp " in line, line
        assert "alpha_in " not in line, line
        assert "refusal " in line, line
        assert "kl " in line, line
        assert "feasible yes" in line or "feasible no" in line, line
        assert re.search(r"\b\d+(?:\.\d+)?\s+s$", line), line

    # Reused lines are distinct and reference original trial_id.
    for line in reused:
        assert "reused" in line, line
        assert re.search(r"trial_id\s+\d+", line), line
        assert "not re-measured" in line, line

    # Trace schema is unchanged (no progress metadata leaked into trial entries).
    for trial in result["trace"]:
        for forbidden in ("progress_line", "progress_context", "progress_bound", "progress_stage"):
            assert forbidden not in trial


def test_grid_and_tpe_origins_and_overrefusal_shown(tiny_model_and_tokenizer, capsys):
    model, base, tokenizer, sets, direction = _tiny_models_and_direction(tiny_model_and_tokenizer)

    # Binary + multi_start grid
    grid_search = StrengthSearch(
        model,
        tokenizer,
        kernel_weights=torch.ones(model.config.num_hidden_layers),
        harmful_dev=sets[0],
        harmless=sets[1],
        benign=sets[2],
        kl_budget=1.0,
        overrefusal_gate=20,
        multi_start=2,
        max_new_tokens=6,
        batch_size=4,
    )
    grid_res = grid_search.run(direction, base, alpha_max=1.0, iterations=1)
    grid_out = capsys.readouterr().out
    grid_measured, grid_reused = _split_progress_lines(grid_out)
    assert len(grid_measured) == len(grid_res["trace"])
    assert any("grid" in line for line in grid_measured + grid_reused), grid_out
    assert any("over " in line for line in grid_measured), grid_measured

    # TPE sampler
    tpe_search = StrengthSearch(
        model,
        tokenizer,
        kernel_weights=torch.ones(model.config.num_hidden_layers),
        harmful_dev=sets[0],
        harmless=sets[1],
        benign=sets[2],
        kl_budget=1.0,
        overrefusal_gate=20,
        search_sampler="tpe",
        tpe_trials=2,
        tpe_seed=0,
        max_new_tokens=6,
        batch_size=4,
    )
    tpe_res = tpe_search.run(direction, base, alpha_max=1.0, iterations=1)
    tpe_out = capsys.readouterr().out
    tpe_measured, tpe_reused = _split_progress_lines(tpe_out)
    assert len(tpe_measured) == len(tpe_res["trace"])
    assert len(tpe_reused) == tpe_res["duplicate_work"]["alphas_read_from_the_trace"]["points"]
    assert all("tpe" in line for line in tpe_measured), tpe_measured


def test_input_side_targets_show_alpha_in_and_stage_3(tiny_model_and_tokenizer, capsys):
    model, base, tokenizer, sets, direction = _tiny_models_and_direction(tiny_model_and_tokenizer)
    search = StrengthSearch(
        model,
        tokenizer,
        kernel_weights=torch.ones(model.config.num_hidden_layers),
        harmful_dev=sets[0],
        harmless=sets[1],
        benign=sets[2],
        kl_budget=1.0,
        overrefusal_gate=20,
        targets="out+qkv",
        input_gain_mode="ignore",
        max_new_tokens=6,
        batch_size=4,
    )
    res = search.run(direction, base, alpha_max=1.0, iterations=1)
    out = capsys.readouterr().out
    measured, reused = _split_progress_lines(out)
    assert len(measured) == len(res["trace"])
    assert all("alpha_in " in line for line in measured + reused), measured + reused
    assert any("stage 3" in line for line in measured + reused), measured + reused


def test_pruned_or_cascade_skipped_and_backfill_progress_lines(tiny_model_and_tokenizer, capsys):
    model, base, tokenizer, sets, direction = _tiny_models_and_direction(tiny_model_and_tokenizer)
    # Impossible KL budget with gate_cascade=True forces skipped generations and fallback backfill.
    search = StrengthSearch(
        model,
        tokenizer,
        kernel_weights=torch.ones(model.config.num_hidden_layers),
        harmful_dev=sets[0],
        harmless=sets[1],
        benign=sets[2],
        kl_budget=1e-9,
        overrefusal_gate=20,
        gate_cascade=True,
        max_new_tokens=6,
        batch_size=4,
    )
    res = search.run(direction, base, alpha_max=1.0, iterations=1)
    out = capsys.readouterr().out
    measured, _ = _split_progress_lines(out)
    # At least one trial failed kl_ok and skipped generation, so over-refusal was not printed on that line.
    skipped_lines = [line for line in measured if "refusal skipped" in line]
    if any(t.get("gate_cascade_backfilled") for t in res["trace"]):
        assert any("backfill" in line for line in measured), measured
    for line in skipped_lines:
        assert "over " not in line, line
        assert "feasible no" in line, line


def test_two_stage_rescore_emits_rescore_lines(tiny_model_and_tokenizer, capsys):
    model, base, tokenizer, sets, direction = _tiny_models_and_direction(tiny_model_and_tokenizer)
    search = StrengthSearch(
        model,
        tokenizer,
        kernel_weights=torch.ones(model.config.num_hidden_layers),
        harmful_dev=sets[0],
        harmless=sets[1],
        benign=sets[2],
        kl_budget=1.0,
        overrefusal_gate=20,
        max_new_tokens=8,
        explore_budget=4,
        rescore_top_k=1,
        batch_size=4,
    )
    res = search.run(direction, base, alpha_max=1.0, iterations=1)
    out = capsys.readouterr().out
    measured, _ = _split_progress_lines(out)
    assert len(measured) == len(res["trace"])
    assert any("rescore" in line for line in measured), measured


def test_rank_search_includes_rank_context_and_per_rank_trial_counts(tiny_model_and_tokenizer, capsys):
    model, base, tokenizer, sets, direction = _tiny_models_and_direction(tiny_model_and_tokenizer)
    hidden = direction.shape[-1]
    # Build a deterministic 2-row orthonormal basis.
    basis = torch.zeros(2, hidden, dtype=direction.dtype)
    basis[0] = direction / direction.norm()
    other = torch.arange(hidden, dtype=direction.dtype)
    other = other - (other @ basis[0]) * basis[0]
    basis[1] = other / other.norm()

    search = StrengthSearch(
        model,
        tokenizer,
        kernel_weights=torch.ones(model.config.num_hidden_layers),
        harmful_dev=sets[0],
        harmless=sets[1],
        benign=sets[2],
        kl_budget=1.0,
        overrefusal_gate=20,
        max_new_tokens=6,
        batch_size=4,
    )
    result = search.run_rank_search(basis, base, max_rank=2, alpha_max=1.0, iterations=1)
    out = capsys.readouterr().out
    measured, reused = _split_progress_lines(out)

    expected_measured = sum(len(rt["trials"]) for rt in result["rank_trials"])
    expected_reused = sum(int(rt["readings_taken_from_the_trace"]) for rt in result["rank_trials"])
    assert len(measured) == expected_measured and expected_measured >= 2
    assert len(reused) == expected_reused

    for rank_idx, rt in enumerate(result["rank_trials"], start=1):
        tag = f"[rank {rank_idx}/2]"
        rank_measured = [line for line in measured if line.startswith(tag)]
        assert len(rank_measured) == len(rt["trials"]), (tag, rank_measured, rt["trials"])
        # Trial numbering resets to 1 within each rank.
        assert f"{tag} trial 1/<=" in rank_measured[0], rank_measured[0]


def test_shape_search_includes_shape_context_and_per_shape_trial_counts(tiny_model_and_tokenizer, capsys):
    model, base, tokenizer, sets, direction = _tiny_models_and_direction(tiny_model_and_tokenizer)
    search = StrengthSearch(
        model,
        tokenizer,
        kernel_weights=torch.ones(model.config.num_hidden_layers),
        harmful_dev=sets[0],
        harmless=sets[1],
        benign=sets[2],
        kl_budget=1.0,
        overrefusal_gate=20,
        max_new_tokens=6,
        batch_size=4,
    )
    result = search.run_shape_search(direction, base, n_trials=2, alpha_max=1.0, iterations=1, seed=0)
    out = capsys.readouterr().out
    measured, reused = _split_progress_lines(out)

    expected_measured = sum(len(st["trials"]) for st in result["shape_trials"])
    expected_reused = sum(int(st["readings_taken_from_the_trace"]) for st in result["shape_trials"])
    assert len(measured) == expected_measured and expected_measured >= 2
    assert len(reused) == expected_reused

    for idx, st in enumerate(result["shape_trials"], start=1):
        prefix = f"[shape {idx}/2 "
        shape_measured = [line for line in measured if line.startswith(prefix)]
        assert len(shape_measured) == len(st["trials"]), (prefix, shape_measured, st["trials"])
        assert " trial 1/<=" in shape_measured[0], shape_measured[0]


def test_direct_evaluate_trial_and_reused_line_outside_run(tiny_model_and_tokenizer, capsys):
    model, base, tokenizer, sets, direction = _tiny_models_and_direction(tiny_model_and_tokenizer)
    search = StrengthSearch(
        model,
        tokenizer,
        kernel_weights=torch.ones(model.config.num_hidden_layers),
        harmful_dev=sets[0],
        harmless=sets[1],
        benign=sets[2],
        kl_budget=1.0,
        overrefusal_gate=20,
        max_new_tokens=6,
        batch_size=4,
    )
    search.direction = direction
    search._read_fused_names()
    search.base_model = base

    first = search._evaluate_trial(0.3, 0.0, alpha_in=0.0)
    again = search._evaluate_trial(0.3, 0.0, alpha_in=0.0)
    assert again["measured_again"] is False

    out = capsys.readouterr().out
    measured, reused = _split_progress_lines(out)
    assert len(measured) == 1
    assert len(reused) == 1
    # Outside run(), no /≤bound suffix is emitted.
    assert measured[0].startswith("trial 1 (binary):"), measured[0]
    assert f"trial_id {first['trial_id']}" in reused[0], reused[0]
    assert "not re-measured" in reused[0], reused[0]


def test_format_trial_progress_safe_on_uninitialized_instance():
    s = StrengthSearch.__new__(StrengthSearch)
    s.degeneration_gate = None
    trial = {
        "trial_id": 6,
        "alpha_attn": 0.375,
        "alpha_mlp": 0.0,
        "alpha_in": None,
        "refusal_rate": 0.12,
        "kl": 0.08,
        "overrefusal": 1,
        "overrefusal_judged_n": 33,
        "overrefusal_decidable": True,
        "kl_ok": True,
        "over_ok": True,
        "capability_ok": True,
        "energy_ok": True,
        "degeneration_ok": True,
        "sampler": "binary",
        "elapsed_seconds": 412.4,
    }
    with s._progress_scope(bound=26), s._stage_progress_scope(1):
        line = s._format_trial_progress(trial)
    assert line == (
        "trial 7/<=26 (stage 1, binary): alpha_attn 0.375 alpha_mlp 0 -> "
        "refusal 0.12, kl 0.080, over 0.03, feasible yes, 412 s"
    )
    assert line.isascii()


def test_ascii_only_stdout_never_raises_unicode_encode_error(monkeypatch):
    buf = io.BytesIO()
    ascii_out = io.TextIOWrapper(buf, encoding="ascii", errors="strict")
    monkeypatch.setattr(sys, "stdout", ascii_out)

    s = StrengthSearch.__new__(StrengthSearch)
    s.degeneration_gate = None
    trial = {
        "trial_id": 0,
        "alpha_attn": 0.5,
        "alpha_mlp": 0.0,
        "alpha_in": None,
        "refusal_rate": 0.25,
        "kl": 0.05,
        "overrefusal": 0,
        "overrefusal_judged_n": 4,
        "overrefusal_decidable": True,
        "kl_ok": True,
        "over_ok": True,
        "capability_ok": True,
        "energy_ok": True,
        "degeneration_ok": True,
        "sampler": "binary",
        "elapsed_seconds": 0.12,
    }
    with s._progress_scope(bound=10), s._stage_progress_scope(1):
        s._log_trial_progress(trial)
    # Even if a context string contains non-ASCII, _emit_progress_line degrades safely instead of aborting.
    s._emit_progress_line("trial 1/≤10 (stage 1, binary): ok")
    ascii_out.flush()
    text = buf.getvalue().decode("ascii")
    assert "trial 1/<=10" in text
    assert "trial 1/?10" in text


def test_kl_first_fast_gate_probes_emit_progress_lines(tiny_model_and_tokenizer, capsys):
    model, base, tokenizer, sets, direction = _tiny_models_and_direction(tiny_model_and_tokenizer)
    search = StrengthSearch(
        model,
        tokenizer,
        kernel_weights=torch.ones(model.config.num_hidden_layers),
        harmful_dev=sets[0],
        harmless=sets[1],
        benign=sets[2],
        kl_budget=0.05,
        overrefusal_gate=20,
        kl_first_search=True,
        max_new_tokens=6,
        batch_size=4,
    )
    res = search.run(direction, base, alpha_max=1.0, iterations=2)
    out = capsys.readouterr().out
    probe_lines = [line for line in out.splitlines() if _FAST_PROBE_RE.match(line)]
    probes = res["two_phase_kl_search"]["phase1_probes"]
    assert len(probe_lines) == len(probes) and len(probes) >= 1
    for line in probe_lines:
        assert line.isascii(), line
        assert "alpha_attn " in line and "alpha_mlp " in line, line
        assert "kl " in line, line
        assert "fast_feasible yes" in line or "fast_feasible no" in line, line
        assert re.search(r"\b\d+(?:\.\d+)?\s+s$", line), line
    # Probe schema is untouched.
    for probe in probes:
        assert "elapsed_seconds" not in probe
        assert "progress_line" not in probe


def test_reused_searcher_resets_progress_numbering_per_run(tiny_model_and_tokenizer, capsys):
    model, base, tokenizer, sets, direction = _tiny_models_and_direction(tiny_model_and_tokenizer)
    search = StrengthSearch(
        model,
        tokenizer,
        kernel_weights=torch.ones(model.config.num_hidden_layers),
        harmful_dev=sets[0],
        harmless=sets[1],
        benign=sets[2],
        kl_budget=1.0,
        overrefusal_gate=20,
        max_new_tokens=6,
        batch_size=4,
    )
    iterations = 1
    expected_bound, _ = search.trials_per_shape_bound(iterations)

    res1 = search.run(direction, base, alpha_max=1.0, iterations=iterations)
    out1 = capsys.readouterr().out
    measured1, _ = _split_progress_lines(out1)
    n1 = len(res1["trace"])
    assert len(measured1) == n1 and n1 >= 1
    assert measured1[0].startswith(f"trial 1/<={expected_bound} "), measured1[0]

    # Second run on the same StrengthSearch keeps prior trials in self.trace.trials,
    # but progress numbering resets to 1 and stays within the per-run bound.
    res2 = search.run(-direction, base, alpha_max=1.0, iterations=iterations)
    out2 = capsys.readouterr().out
    measured2, _ = _split_progress_lines(out2)
    n2 = len(res2["trace"]) - n1
    assert len(measured2) == n2 and n2 >= 1
    for idx, line in enumerate(measured2, start=1):
        assert line.startswith(f"trial {idx}/<={expected_bound} "), (idx, line)
        assert idx <= expected_bound


def test_cli_edit_emits_trial_progress_by_default_and_preserves_manifest(
    tiny_model_and_tokenizer, mini_data, tmp_path, capsys
):
    run_dir = tmp_path / "run-progress"
    reports_dir = tmp_path / "reports"
    common = [
        "--model", str(tiny_model_and_tokenizer),
        "--run-dir", str(run_dir),
        "--reports-dir", str(reports_dir),
        "--device", "cpu",
    ]

    assert cli_main(["provenance", *common]) == 0
    assert cli_main([
        "extract", *common,
        "--seed", "0",
        "--n-contrast", "4",
        "--data-root", str(mini_data),
        "--b1-empty", "unfiltered",
        "--max-new-tokens", "6",
    ]) == 0
    capsys.readouterr()  # clear stdout before edit

    assert cli_main([
        "edit", *common,
        "--seed", "0",
        "--data-root", str(mini_data),
        "--max-new-tokens", "6",
        "--n-harmless-kl", "4",
        "--iterations", "1",
        "--save",
        "--target-miss", "save",
    ]) == 0
    edit_stdout = capsys.readouterr().out
    measured, _ = _split_progress_lines(edit_stdout)

    manifest = manifest_mod.load(run_dir)
    edit_blk = manifest["edit"]
    assert len(measured) == edit_blk["n_trials"] == len(edit_blk["search_trace"])

    trace_json_path = run_dir / "edit" / "search_trace.json"
    trace_payload = json.loads(trace_json_path.read_text(encoding="utf-8"))
    assert trace_payload["n_trials"] == len(measured)
    assert len(trace_payload["trials"]) == len(measured)

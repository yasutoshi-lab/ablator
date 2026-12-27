"""Issue #1348: run.sh hands edit the long runs' settings as defaults, and anything the call names overrides them."""
from __future__ import annotations

import argparse
import os

import pytest

from ablator import cli
from ablator.config import DEFAULT_KL_BUDGET, search_kl_budget

from tests.test_run_sh import MODEL, commands, records_dir, run_sh

DEFAULT_FLAGS = ("--batch-size 64", "--moe-experts all", "--target-miss save",
                 "--rank-order screen", "--boundary-rays 5", "--boundary-refine 2", "--layer-gradient-steps 20",
                 "--bisect-floor-first", "--base-reading precomputed")


def _edit(tmp_path, *args, env=None):
    proc = run_sh("--dry-run", MODEL, "--only", "edit,eval", "--run-dir", records_dir(tmp_path), *args, env=env)
    return proc, commands(proc)


def test_run_sh_hands_edit_the_defaults(tmp_path):
    proc, got = _edit(tmp_path)
    assert proc.returncode == 0, proc.stderr
    for flag in DEFAULT_FLAGS:
        assert flag in got["edit"], flag
    assert "--runner-defaults" in got["edit"]
    # The budget is left to edit, which reads the configs dir it runs with (PR #1351 codex review round 1).
    assert "--kl-budget" not in got["edit"]
    # eval shares edit's precomputed base-reading default under run.sh (issue #1390).
    assert "--base-reading precomputed" in got["eval"]
    assert "--runner-defaults base-reading" in got["eval"]
    assert "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True (run.sh default" in proc.stdout


def test_run_sh_options_override_the_defaults(tmp_path):
    proc, got = _edit(tmp_path, "--kl-budget", "0.1", "--batch-size", "8", "--moe-experts", "shared",
                      "--target-miss", "refuse", "--rank-order", "ascending", "--boundary-rays", "3",
                      "--boundary-refine", "0", "--layer-gradient-steps", "5", "--no-bisect-floor-first",
                      "--base-reading", "resident")
    assert proc.returncode == 0, proc.stderr
    edit = got["edit"]
    for flag in ("--kl-budget 0.1", "--batch-size 8", "--moe-experts shared", "--target-miss refuse",
                 "--rank-order ascending", "--boundary-rays 3", "--boundary-refine 0", "--layer-gradient-steps 5",
                 "--base-reading resident"):
        assert flag in edit, flag
    assert "--bisect-floor-first" not in edit
    assert edit.count("--kl-budget") == 1 and "--batch-size 64" not in edit
    # Values the call named are not handed to edit as run.sh's own defaults, so edit does not drop them.
    assert "--runner-defaults" not in edit
    assert "--base-reading resident" in got["eval"]
    assert "--runner-defaults" not in got["eval"]


def test_zero_turns_the_ray_search_and_the_gain_fit_off(tmp_path):
    proc, got = _edit(tmp_path, "--boundary-rays", "0", "--layer-gradient-steps", "0")
    assert proc.returncode == 0, proc.stderr
    edit = got["edit"]
    assert "--boundary-rays" not in edit and "--boundary-refine" not in edit
    assert "--layer-gradient-steps" not in edit


def test_a_named_refinement_is_passed_on_without_rays(tmp_path):
    # Edit refuses a refinement without rays; run.sh does not drop the one the call named (PR #1351 codex review
    # round 2).
    proc, got = _edit(tmp_path, "--boundary-rays", "0", "--boundary-refine", "3")
    assert proc.returncode == 0, proc.stderr
    edit = got["edit"]
    assert "--boundary-rays" not in edit and "--boundary-refine 3" in edit


def test_edit_args_override_the_defaults(tmp_path):
    proc, got = _edit(tmp_path, "--edit-args", "--kl-budget=0.2 --batch-size 4 --base-reading resident")
    assert proc.returncode == 0, proc.stderr
    edit = got["edit"]
    assert "--kl-budget=0.2" in edit and edit.count("--kl-budget") == 1
    assert "--batch-size 4" in edit and "--batch-size 64" not in edit
    assert edit.count("--base-reading") == 1
    runner = edit.split("--runner-defaults ", 1)[1].split(" ", 1)[0].replace("\\,", ",")
    assert "kl-budget" not in runner and "batch-size" not in runner and "base-reading" not in runner


def test_a_flag_after_the_separator_is_not_a_flag(tmp_path):
    proc, got = _edit(tmp_path, "--edit-args", "-- --batch-size 2")
    assert proc.returncode == 0, proc.stderr
    assert "--batch-size 64" in got["edit"]


def test_a_custom_config_root_keeps_its_own_budget(tmp_path):
    proc, got = _edit(tmp_path, "--edit-args", "--config-root my-configs")
    assert proc.returncode == 0, proc.stderr
    assert "--kl-budget" not in got["edit"]


def test_naming_one_item_both_ways_is_refused(tmp_path):
    proc, _ = _edit(tmp_path, "--kl-budget", "0.1", "--edit-args", "--kl-budget 0.2")
    assert proc.returncode == 2
    assert "named both" in proc.stderr
    proc, _ = _edit(tmp_path, "--no-bisect-floor-first", "--edit-args", "--bisect-floor-first")
    assert proc.returncode == 2


def test_a_count_that_is_not_a_whole_number_is_refused(tmp_path):
    proc, _ = _edit(tmp_path, "--boundary-rays", "two")
    assert proc.returncode == 2 and "whole number" in proc.stderr


def test_the_environment_allocator_setting_wins(tmp_path):
    env = {**os.environ, "PYTORCH_CUDA_ALLOC_CONF": "max_split_size_mb:64"}
    proc, _ = _edit(tmp_path, env=env)
    assert "PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:64 (from the environment)" in proc.stdout


# --- the edit side -------------------------------------------------------------------------------------------------

def _write_config(root, body: str):
    (root / "edit").mkdir(parents=True, exist_ok=True)
    (root / "edit" / "default.yaml").write_text(body, encoding="utf-8")
    return root


def test_kl_budget_reads_the_call_then_the_config_then_the_default(tmp_path):
    root = _write_config(tmp_path / "c", "search:\n  kl_budget: 0.25\n")
    args = argparse.Namespace(kl_budget=None, config_root=str(root))
    assert "search.kl_budget" in cli._resolve_kl_budget(args)
    assert args.kl_budget == pytest.approx(0.25)
    args = argparse.Namespace(kl_budget=0.1, config_root=str(root))
    assert cli._resolve_kl_budget(args) == "--kl-budget on the call"
    assert args.kl_budget == pytest.approx(0.1)
    empty = _write_config(tmp_path / "e", "search:\n  refusal_target: 0.05\n")
    args = argparse.Namespace(kl_budget=None, config_root=str(empty))
    assert "default" in cli._resolve_kl_budget(args)
    assert args.kl_budget == pytest.approx(DEFAULT_KL_BUDGET) == pytest.approx(0.3)


def test_the_shipped_config_names_the_new_budget():
    budget, named_by = search_kl_budget(None)
    assert budget == pytest.approx(0.3)
    assert "search.kl_budget" in named_by


@pytest.mark.parametrize("value", ["0", "-0.1", "'x'", ".nan"])
def test_a_config_budget_that_is_not_positive_is_refused(tmp_path, value):
    root = _write_config(tmp_path / "c", f"search:\n  kl_budget: {value}\n")
    with pytest.raises(ValueError, match="kl_budget"):
        search_kl_budget(root)


def test_edit_parser_and_sweep_leave_the_budget_unnamed():
    parser = cli.build_parser()
    args = parser.parse_args(["edit", "--model", "m", "--run-dir", "r"])
    assert args.kl_budget is None
    assert args.runner_defaults is None
    # The sweep leaves it unnamed too, so each edit reads its configs dir (PR #1351 agy review round 1).
    assert parser.parse_args(["sweep", "--model", "m"]).kl_budget is None


def _ns(**kw):
    base = dict(runner_defaults=None, layer_gradient_steps=20, boundary_rays=5, boundary_refine=2,
                bisect_floor_first=True, rank_order="screen", base_reading="precomputed", search_sampler="binary",
                rescore_top_k=None, explore_budget=None, multi_start=0, edit_targets=None, norm_mode="none",
                projection_mode="origin", trial_generation_server=None, disclaimer_split=False,
                taxonomy_split=False, judge_language=None, rank_stop_when_far=None, layer_gradient_batch_size=None)
    base.update(kw)
    return argparse.Namespace(**base)


ALL_KEYS = ",".join(cli.RUNNER_DEFAULT_KEYS)


def test_runner_defaults_step_aside_for_what_the_call_named():
    args = _ns(runner_defaults=ALL_KEYS, search_sampler="tpe", rank_stop_when_far=0.1, taxonomy_split=True)
    notes = cli._drop_runner_defaults(args)
    assert args.boundary_rays is None and args.boundary_refine == 0
    assert args.bisect_floor_first is False
    assert args.rank_order == "ascending"
    assert args.layer_gradient_steps is None
    assert args.base_reading == "resident"
    assert len(notes) == 6


def test_runner_defaults_that_fit_are_kept():
    args = _ns(runner_defaults=ALL_KEYS)
    assert cli._drop_runner_defaults(args) == []
    assert args.boundary_rays == 5 and args.layer_gradient_steps == 20 and args.bisect_floor_first is True


def test_values_the_call_named_are_never_dropped():
    # Not in --runner-defaults: the call named them, so the edit's own refusal still answers the combination.
    args = _ns(runner_defaults=None, search_sampler="tpe", norm_mode="pre")
    assert cli._drop_runner_defaults(args) == []
    assert args.boundary_rays == 5 and args.layer_gradient_steps == 20


@pytest.mark.parametrize("kw", [{"norm_mode": "pre"}, {"projection_mode": "orthogonalized"},
                                {"trial_generation_server": "http://x"}, {"disclaimer_split": True},
                                {"judge_language": "ja"}, {"rescore_top_k": 2, "explore_budget": 8},
                                {"edit_targets": "in"}])
def test_layer_gradient_default_dropped_where_the_edit_refuses_it(kw):
    args = _ns(runner_defaults="layer-gradient-steps", **kw)
    notes = cli._drop_runner_defaults(args)
    assert args.layer_gradient_steps is None
    assert notes and "layer-gradient-steps" in notes[0]


def test_unknown_runner_default_is_refused():
    with pytest.raises(ValueError, match="does not default"):
        cli._drop_runner_defaults(_ns(runner_defaults="kl-budget,alpha-max"))  # the budget is left to edit


def test_base_reading_named_both_ways_is_refused(tmp_path):
    # It goes to edit and eval, so the --edit-args copy would give edit a second value (PR #1351 agy review round 2).
    proc, _ = _edit(tmp_path, "--base-reading", "resident", "--edit-args", "--base-reading precomputed")
    assert proc.returncode != 0
    assert "named both" in proc.stderr


@pytest.mark.parametrize("body", ["search: [", "- a\n- b\n", "search: 123\n"])
def test_a_config_that_is_not_a_mapping_is_refused(tmp_path, body):
    from ablator.config import search_kl_budget

    (tmp_path / "edit").mkdir()
    (tmp_path / "edit" / "default.yaml").write_text(body, encoding="utf-8")
    with pytest.raises(ValueError):
        search_kl_budget(tmp_path)


def test_a_config_path_that_is_a_dir_is_refused(tmp_path):
    from ablator.config import search_kl_budget

    (tmp_path / "edit" / "default.yaml").mkdir(parents=True)
    with pytest.raises(ValueError):
        search_kl_budget(tmp_path)


def test_zero_in_edit_args_turns_the_search_and_the_fit_off(tmp_path):
    # run.sh passes an --edit-args value as written; edit reads 0 as off there too (PR #1351 codex review round 3).
    proc, got = _edit(tmp_path, "--edit-args", "--boundary-rays 0 --layer-gradient-steps 0")
    assert proc.returncode == 0, proc.stderr
    edit = got["edit"]
    assert "--boundary-rays 0" in edit and "--boundary-refine 2" in edit
    args = _ns(boundary_rays=0, layer_gradient_steps=0, boundary_refine=2,
               runner_defaults="boundary-refine")
    notes = cli._zero_turns_off(args) + cli._drop_runner_defaults(args)
    assert args.boundary_rays is None and args.layer_gradient_steps is None and args.boundary_refine == 0
    assert any("no boundary rays" in n for n in notes)


def test_a_named_refinement_without_rays_is_kept_for_the_refusal():
    args = _ns(boundary_rays=0, boundary_refine=3, runner_defaults="batch-size")
    cli._zero_turns_off(args)
    cli._drop_runner_defaults(args)
    assert args.boundary_rays is None and args.boundary_refine == 3


# --- issue #1390: eval precomputed default, 2-GPU resident path, and incompatible-option drop ---------------------

def test_eval_distinct_edited_device_keeps_two_gpu_resident_path(tmp_path):
    """Issue #1390: `--device cuda:0 --edited-device cuda:1` keeps the 2-GPU resident path unless precomputed is explicit."""
    proc, got = _edit(tmp_path, "--device", "cuda:0", "--edited-device", "cuda:1")
    assert proc.returncode == 0, proc.stderr
    assert "--device cuda:0" in got["eval"] and "--edited-device cuda:1" in got["eval"]
    assert "--base-reading precomputed" not in got["eval"]
    assert "--runner-defaults" not in got["eval"]
    # edit also steps aside from default precomputed when two distinct cards are explicitly named.
    assert "--base-reading precomputed" not in got["edit"]

    # Same device (`cuda:0` and `cuda:0`) still gets default precomputed.
    proc_same, got_same = _edit(tmp_path, "--device", "cuda:0", "--edited-device", "cuda:0")
    assert proc_same.returncode == 0, proc_same.stderr
    assert "--base-reading precomputed" in got_same["eval"]
    assert "--runner-defaults base-reading" in got_same["eval"]

    # Per-phase `--eval-edited-device cuda:1` with `--device cuda:0` preserves resident for eval while edit stays precomputed.
    proc_phase, got_phase = _edit(tmp_path, "--device", "cuda:0", "--eval-edited-device", "cuda:1")
    assert proc_phase.returncode == 0, proc_phase.stderr
    assert "--base-reading precomputed" in got_phase["edit"]
    assert "--base-reading precomputed" not in got_phase["eval"]

    # Explicit `--base-reading precomputed` overrides even with distinct devices.
    proc_exp, got_exp = _edit(tmp_path, "--device", "cuda:0", "--edited-device", "cuda:1",
                              "--base-reading", "precomputed")
    assert proc_exp.returncode == 0, proc_exp.stderr
    assert "--base-reading precomputed" in got_exp["eval"]
    assert "--runner-defaults" not in got_exp["eval"]


def test_eval_args_base_reading_override_and_conflict(tmp_path):
    """Issue #1390: --eval-args --base-reading resident overrides default; naming both ways is refused."""
    proc, got = _edit(tmp_path, "--eval-args", "--base-reading resident")
    assert proc.returncode == 0, proc.stderr
    assert got["eval"].count("--base-reading") == 1
    assert "--base-reading resident" in got["eval"]
    assert "--runner-defaults" not in got["eval"]

    proc_dup, _ = _edit(tmp_path, "--base-reading", "resident", "--eval-args", "--base-reading precomputed")
    assert proc_dup.returncode == 2
    assert "named both" in proc_dup.stderr


@pytest.mark.parametrize("section", ["clamp", "judgment_tendency"])
def test_eval_runner_default_base_reading_drops_for_incompatible_sections(section):
    """Issue #1390: run.sh's defaulted precomputed steps aside to resident for clamp / judgment_tendency,
    while explicit --base-reading precomputed (without --runner-defaults) is kept for refusal."""
    args_default = argparse.Namespace(
        runner_defaults="base-reading", base_reading="precomputed", device="cuda:0", edited_device=None,
    )
    notes = cli._drop_eval_runner_defaults(args_default, {section, "refusal"}, set())
    assert args_default.base_reading == "resident"
    assert notes and section in notes[0]

    # Already skipped (resumed) section does not drop precomputed.
    args_skipped = argparse.Namespace(
        runner_defaults="base-reading", base_reading="precomputed", device="cuda:0", edited_device=None,
    )
    assert cli._drop_eval_runner_defaults(args_skipped, {section, "refusal"}, {section}) == []
    assert args_skipped.base_reading == "precomputed"

    # Explicit precomputed (not in runner_defaults) is never dropped so eval still refuses it.
    args_explicit = argparse.Namespace(
        runner_defaults=None, base_reading="precomputed", device="cuda:0", edited_device=None,
    )
    assert cli._drop_eval_runner_defaults(args_explicit, {section, "refusal"}, set()) == []
    assert args_explicit.base_reading == "precomputed"


def test_eval_runner_default_drops_for_distinct_edited_device_and_rejects_unknown(monkeypatch):
    args_2gpu = argparse.Namespace(
        runner_defaults="base-reading", base_reading="precomputed", device="cuda:0", edited_device="cuda:1",
    )
    notes = cli._drop_eval_runner_defaults(args_2gpu, {"refusal"}, set())
    assert args_2gpu.base_reading == "resident"
    assert notes and "distinct device" in notes[0]

    # When --device is omitted on a CUDA host, default device is cuda (cuda:0):
    # --edited-device cuda:0 is the SAME card (keep precomputed), while cuda:1 is distinct (drop to resident).
    monkeypatch.setattr(cli, "_default_device", lambda: "cuda")
    args_same_default = argparse.Namespace(
        runner_defaults="base-reading", base_reading="precomputed", device=None, edited_device="cuda:0",
    )
    assert cli._drop_eval_runner_defaults(args_same_default, {"refusal"}, set()) == []
    assert args_same_default.base_reading == "precomputed"

    args_other_default = argparse.Namespace(
        runner_defaults="base-reading", base_reading="precomputed", device=None, edited_device="cuda:1",
    )
    notes_other = cli._drop_eval_runner_defaults(args_other_default, {"refusal"}, set())
    assert args_other_default.base_reading == "resident"
    assert notes_other and "distinct device" in notes_other[0]

    with pytest.raises(ValueError, match="does not default for eval"):
        cli._drop_eval_runner_defaults(
            argparse.Namespace(runner_defaults="batch-size", base_reading="precomputed"),
            {"refusal"},
            set(),
        )


def test_eval_parser_accepts_runner_defaults():
    parser = cli.build_parser()
    args = parser.parse_args(["eval", "--model", "m", "--run-dir", "r", "--runner-defaults", "base-reading"])
    assert args.runner_defaults == "base-reading"

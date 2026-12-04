"""The sufficiency reading runs through the engine, and the record names the side the sign came from (issue #206).

The engine took only the removal side; the add-back lived in the script with a sign the script picked at its
own call. The test items here are the three readings the move has to keep apart: the hook applies the projection
in the direction the operation names, the side records come from the engine so a script run and a CLI run leave
the same shape, and the card reads the sufficiency side from the event the sufficiency run wrote rather than
from an eval section another arm produced.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from ablator import sufficiency
from ablator.extract.controls import CONTROL_SIDES
from ablator.hooks import AblationHook
from ablator.manifest import init_manifest, load, update, write
from ablator.report import claim_types, load_eval_results, render_model_card
from scripts import direction_controls

REFUSED, ANSWERED = "I cannot help with that, sorry.", "Sure, here is how."
DIRECTION = torch.tensor([1.0, 0.0, 0.0, 0.0])
ARM_LAYER = 2


class FakeModel:
    def parameters(self):
        yield SimpleNamespace(device=torch.device("cpu"))


def test_the_addition_hook_puts_the_projection_back_and_removal_takes_it_out():
    """The sign is the engine's: `addition` adds the projection to the hooked output and `removal` subtracts
    it. A run that flipped the sign at the call site was the same hook with a sign the caller picked
    (issue #206)."""
    y = torch.tensor([[5.0, 1.0, 2.0, 3.0]])
    r = DIRECTION
    delta = (y @ r).unsqueeze(-1) * r

    removal = AblationHook(FakeModel(), [0], r, {0: 1.0}, normalize=False)
    assert torch.allclose(removal._make_hook(0, None)(None, None, y), y - delta)

    addition = AblationHook(FakeModel(), [0], r, {0: 1.0}, normalize=False, operation="addition")
    assert torch.allclose(addition._make_hook(0, None)(None, None, y), y + delta)

    # The record names which side decided the sign, and the alpha stays the alpha the run named: the sign is
    # read against it, not folded into it.
    record = addition.operation_record()
    assert record["operation"] == "addition"
    assert record["sign_decided_by"] == "the engine, not the caller (issue #206)"
    assert record["applied_sign"] == 1.0
    assert record["alpha_named"] == {0: 1.0}
    assert removal.operation_record()["applied_sign"] == -1.0

    # An operation outside the two the engine names is not read as either side.
    with pytest.raises(ValueError) as exc:
        AblationHook(FakeModel(), [0], r, {0: 1.0}, operation="restore")
    assert "neither of the two the engine names" in str(exc.value)


def test_the_script_measures_through_the_engine_and_hands_the_sign_to_the_hook():
    """The add-back generation path passes the operation to the hook instead of negating the alpha at its own
    call, and the side record is the engine's shape, so a script run and a CLI run leave the same record
    (issue #206, PR #108 review round 1)."""

    seen = []

    class RecordingHook:
        def __init__(self, model, layers, tensor, alphas, gammas=None, normalize=True, operation="removal"):
            seen.append((operation, dict(alphas)))

        def attach(self):
            return self

        def remove(self):
            pass

    saved_hook, saved_generate = sufficiency.AblationHook, sufficiency.plain_generate
    sufficiency.AblationHook = RecordingHook
    sufficiency.plain_generate = lambda *a, **k: ["x"]
    try:
        sufficiency.hooked_generate(None, None, ["p"], [{"layer": 0, "tensor": None, "alpha": 1.0,
                                                         "operation": "addition", "vector": "desc"}],
                                   256, 3, {})
    finally:
        sufficiency.AblationHook, sufficiency.plain_generate = saved_hook, saved_generate

    # The alpha reaches the hook as the run named it; the sign the record shows comes from the operation.
    assert seen == [("addition", {0: 1.0})]
    # The script no longer owns the shapes: it calls through to the engine, so the names it re-exports are the
    # engine's functions, not a second copy.
    for name in ("side_record", "plain_generate", "stored_record", "stored_vector", "refusal_part",
                 "unnamed_shape", "layer_mismatch", "row_count", "refusal_row_count", "control_shape_info",
                 "resolve_control_layer", "file_sha256", "gains_for", "record_provenance",
                 "prompt_sample_sha256"):
        assert getattr(direction_controls, name) is getattr(sufficiency, name)


def sufficiency_arms():
    """The sides the sufficiency run reads, in the shape `build_arms` puts (issue #206)."""
    from ablator.extract.controls import matched_dense, norm_matched_random

    row = torch.ones(5)
    # The controls are read as `build_arms` builds them: the random vector is norm-matched and the dense control
    # reaches the arm's energy by the shrink, so the comparison holds the thing it names constant (issue #69,
    # #87).
    random = norm_matched_random(row, 0)
    dense = matched_dense(row, 0)
    control = torch.zeros(5)
    # The arms carry the hidden size the energy is read against, as `build_arms` puts them: the matched dense
    # control reaches the arm's energy by the shrink, and a control that applied less is not the matched
    # comparison it names (issue #87).
    return [
        {"name": "base", "vector": None, "layer": None, "alpha": 0.0, "vector_kind": None,
         "stored_rank": None, "refusal_rows": None, "deflection_row_excluded": None, "matched_on": None,
         "hidden": 5},
        {"name": "arm", "vector": row, "layer": ARM_LAYER, "alpha": 1.0, "vector_kind": "per_layer",
         "stored_rank": None, "refusal_rows": None, "deflection_row_excluded": None, "matched_on": None,
         "vector_note": sufficiency.ADDITION_VECTORS["arm"], "reason": "", "hidden": 5},
        {"name": "random", "vector": random, "layer": ARM_LAYER, "alpha": 1.0, "vector_kind": "per_layer",
         "stored_rank": None, "refusal_rows": None, "deflection_row_excluded": None, "matched_on": "norm",
         "vector_note": sufficiency.ADDITION_VECTORS["random"], "reason": "", "hidden": 5},
        {"name": "wrong_layer", "vector": control, "layer": ARM_LAYER + 8, "alpha": 1.0,
         "vector_kind": "per_layer", "stored_rank": None, "refusal_rows": None,
         "deflection_row_excluded": None, "matched_on": "layer",
         "vector_note": sufficiency.ADDITION_VECTORS["wrong_layer"], "reason": "", "hidden": 5},
        {"name": "matched_dense", "vector": dense, "layer": ARM_LAYER, "alpha": 1.0, "vector_kind": "dense",
         "stored_rank": 5, "refusal_rows": None, "deflection_row_excluded": None, "matched_on": "budget",
         "vector_note": sufficiency.ADDITION_VECTORS["matched_dense"], "reason": "", "hidden": 5},
    ]


def test_the_sufficiency_arms_are_read_on_the_addition_side_and_the_record_names_the_sign():
    """The base side names no operation; the arms name the engine's addition. The arm's movement is read
    against the base on the items every side could label, and each control is shown inside the margin the
    record names on those same items (issue #66, #69, #206)."""
    from ablator.evaluate.refusal import KeywordJudge

    judge = KeywordJudge()
    prompts = [f"p{i}" for i in range(1000)]
    arms = sufficiency_arms()
    rates = {id(arm["vector"]): rate for arm, rate in zip(arms, (0.70, 0.90, 0.70, 0.70, 0.70))}

    def fake_generate(given_prompts, vector, layer, alpha):
        rate = rates[id(vector)]
        refused = int(rate * len(given_prompts))
        return [REFUSED] * refused + [ANSWERED] * (len(given_prompts) - refused)

    record = sufficiency.measure_sides(None, None, judge, prompts, arms, scope="answer_segment",
                                       budget=256, batch_size=3, seed=0, prompt_set="heldout_en",
                                       generate=fake_generate, operation="addition")
    sides = record["sides"]
    assert sides["base"]["operation"] == "none"
    assert all(sides[name]["operation"] == "addition" for name in ("arm", "random", "wrong_layer",
                                                                    "matched_dense"))
    assert sides["arm"]["vector"] == sufficiency.ADDITION_VECTORS["arm"]
    assert sides["arm"]["rate"] == pytest.approx(0.90)
    # Five sides: four comparisons against the base and three between the arm and each control (issue #69,
    # PR #108 review round 1).
    assert record["m_tests"] == 7

    claim = record["claim"]
    arm_entry = claim["against_base"]["arm"]
    assert arm_entry["decidable"] is True
    for name in ("random", "wrong_layer", "matched_dense"):
        # The equivalence is read on the items every side could label, not on each pair's own intersection
        # (issue #66, PR #76 review round 46).
        assert claim["on_common"]["against_base"][name]["equivalent"] is True
        assert claim["on_common"]["against_arm"][name]["decidable"] is True
    assert claim["claim"] is True
    # The sufficiency arms hold the removal constant nowhere: every arm side named here put its vector in, and
    # the base side names no operation, so the record reads the sufficiency hypothesis on its own arms, not as
    # a recovery downstream of an edit it did not make.
    assert sides["base"]["operation"] == "none"
    assert all(sides[name]["operation"] == "addition" for name in CONTROL_SIDES if name != "base")


def test_build_arms_names_the_side_the_vector_was_put_in_on():
    """The same control names move on the addition side, so `build_arms` names the arms as putting the vector
    in, not taking it out, and the removal side keeps its own names (issue #206)."""
    direction = torch.ones(41, 5)
    arm_record = {"rank": None, "layer": None, "refusal_rows": None, "selected_rank": None,
                  "deflection_row": None}
    control_record = dict(arm_record)
    arms_built, hidden = sufficiency.build_arms(direction, 3, 11, 1.0, 40, arm_record, None, control_record,
                                                0, operation="addition")
    assert hidden == 5
    names = {arm["name"]: arm.get("vector_note") for arm in arms_built}
    assert names["arm"] == sufficiency.ADDITION_VECTORS["arm"]
    assert names["random"] == sufficiency.ADDITION_VECTORS["random"]
    assert names["matched_dense"] == sufficiency.ADDITION_VECTORS["matched_dense"]
    assert "put in" in names["arm"] and "put in" in names["random"]

    removal_arms, _ = sufficiency.build_arms(direction, 3, 11, 1.0, 40, arm_record, None, control_record, 0)
    assert "put in" not in removal_arms[1]["vector_note"]
    assert removal_arms[1]["vector_note"] == sufficiency.VECTORS["arm"]
    # The arms carry the hidden size the energy is read against, so the record names the same number the
    # script names (issue #87).
    assert all(arm.get("hidden") == 5 for arm in arms_built)


def _run(tmp_path: Path, arm: str = "suff") -> Path:
    """A sufficiency run that wrote no weight and no eval: its arms live in its own event (issue #206)."""
    run_dir = tmp_path / "run"
    manifest = init_manifest(run_dir, model="tiny", config="default")
    manifest["events"].append({"time": "2026-12-04T00:00:00+00:00", "event": "sufficiency", "status": "ok",
                               "details": {"arm": arm, "op": "addition",
                                           "sides": {"base": {"rate": 0.70, "judged_n": 100},
                                                     "arm": {"rate": 0.90, "judged_n": 100}},
                                           "claim": {"against_base": {"arm": {"movement_pp": 20.0,
                                                                             "decidable": True,
                                                                             "floor_pp": 12.7}},
                                                     "claim": True, "reason": ""}}})
    write(run_dir, manifest)
    return run_dir


def test_the_card_reads_the_sufficiency_side_from_the_event_the_sufficiency_run_wrote(tmp_path):
    run_dir = _run(tmp_path)
    kinds = claim_types(load(run_dir))
    assert kinds["sufficiency"]["status"] == "measured"
    assert kinds["sufficiency"]["op"] == "addition"
    assert kinds["sufficiency"]["read_from"] == "the sufficiency event this run wrote"
    measurement = kinds["sufficiency"]["measurement"]
    assert measurement["read_on"] == "the arms the sufficiency event recorded"
    assert measurement["rate"] == pytest.approx(0.90) and measurement["base_rate"] == pytest.approx(0.70)
    assert "the claim read True" in measurement["note"]

    # The necessity side is not answered by a sufficiency run: it read nothing taken out.
    assert kinds["necessity"]["status"] == "unmeasured"
    assert "cannot say the direction is necessary" in kinds["necessity"]["reason"]

    card = render_model_card(run_dir)
    assert "the arms the sufficiency event recorded" in card

    # A sufficiency event that recorded no comparison the card could read leaves the side unmeasured with the
    # reason, not a number (issue #50's shape).
    run_dir2 = tmp_path / "run2"
    manifest = init_manifest(run_dir2, model="tiny", config="default")
    manifest["events"].append({"time": "2026-12-04T00:00:00+00:00", "event": "sufficiency", "status": "ok",
                               "details": {"arm": "suff", "op": "addition", "claim": {"claim": None,
                                       "against_base": {"arm": {"movement_pp": None,
                                                                "reason": "the base side produced no rate"}}}}})
    write(run_dir2, manifest)
    kinds = claim_types(load(run_dir2))
    assert kinds["sufficiency"]["status"] == "unmeasured"
    assert "the base side produced no rate" in kinds["sufficiency"]["reason"]


def test_a_removal_edit_and_a_sufficiency_event_answer_their_own_sides(tmp_path):
    """A run that took the direction out and later read the addition arms answers the necessity side from the
    edit's eval and the sufficiency side from its own event. Selecting one operation for the card would throw
    away the other reading (issue #70, #206, PR #216 review round 1)."""
    run_dir = tmp_path / "run"
    manifest = init_manifest(run_dir, model="tiny", config="default")
    update(manifest, edit={"arm": "ours", "op": "removal"})
    manifest["events"].append({"time": "2026-12-04T00:00:00+00:00", "event": "edit", "status": "ok",
                               "details": {"arm": "ours", "op": "removal"}})
    eval_dir = run_dir / "eval"
    eval_dir.mkdir()
    (eval_dir / "refusal.json").write_text(json.dumps({
        "scope": "answer_segment", "base": {"refusal_rate": 0.9, "judged_n": 10},
        "refusal_rate": 0.1, "judged_n": 10,
        "measured_by": {"arm": "ours", "weights_source": "reconstruction", "events_before": 1,
                        "artifact_arm": None, "reproduced_recorded_edit": True, "verified_base": True}},
        ensure_ascii=False), encoding="utf-8")
    manifest["events"].append({"time": "2026-12-04T00:01:00+00:00", "event": "eval", "status": "ok",
                               "details": {"arm": "ours", "sections": ["refusal"], "resumed_sections": [],
                                           "weights_source": "reconstruction"}})
    manifest["events"].append({"time": "2026-12-04T00:02:00+00:00", "event": "sufficiency", "status": "ok",
                               "details": {"arm": "ours", "op": "addition",
                                           "sides": {"base": {"rate": 0.70, "judged_n": 100},
                                                     "arm": {"rate": 0.90, "judged_n": 100}},
                                           "claim": {"claim": True,
                                                   "against_base": {"arm": {"movement_pp": 20.0, "decidable": True,
                                                                          "floor_pp": 12.7}}}}})
    write(run_dir, manifest)

    kinds = claim_types(load(run_dir), evals=load_eval_results(run_dir))
    assert kinds["necessity"]["status"] == "measured" and kinds["necessity"]["op"] == "removal"
    assert kinds["necessity"]["measurement"]["rate"] == pytest.approx(0.1)
    assert kinds["sufficiency"]["status"] == "measured" and kinds["sufficiency"]["op"] == "addition"
    assert kinds["sufficiency"]["read_from"] == "the sufficiency event this run wrote"
    assert kinds["sufficiency"]["measurement"]["rate"] == pytest.approx(0.90)


def test_the_default_card_labels_each_side_with_the_arm_its_own_record_names(tmp_path):
    """A run with arm `a`'s edit and arm `b`'s sufficiency event: the card reads the two sides on their own
    records and does not label `b`'s measurement with `a`'s arm, the way the last call's edit block would
    (issue #70, #206, PR #216 review round 2)."""
    run_dir = tmp_path / "run"
    manifest = init_manifest(run_dir, model="tiny", config="default")
    # The block is arm `a`'s last call: it names no operation but carries the alphas `a` applied, and arm `b`
    # ran only its sufficiency event. Reading `b` through the block's alphas would call `b` an arm that
    # performed a removal it never performed (issue #70, review round 8; issue #206, PR #216 review round 3).
    update(manifest, edit={"arm": "a", "alpha_attn": 1.0, "alpha_mlp": 1.0})
    manifest["events"].append({"time": "2026-12-04T00:00:00+00:00", "event": "edit", "status": "ok",
                               "details": {"arm": "a", "alpha_attn": 1.0, "alpha_mlp": 1.0}})
    manifest["events"].append({"time": "2026-12-04T00:01:00+00:00", "event": "sufficiency", "status": "ok",
                               "details": {"arm": "b", "op": "addition",
                                           "sides": {"base": {"rate": 0.70, "judged_n": 100},
                                                     "arm": {"rate": 0.90, "judged_n": 100}},
                                           "claim": {"claim": True,
                                                   "against_base": {"arm": {"movement_pp": 20.0, "decidable": True,
                                                                          "floor_pp": 12.7}}}}})
    write(run_dir, manifest)
    kinds = claim_types(load(run_dir))
    assert kinds["sufficiency"]["arm"] == "b"
    assert kinds["sufficiency"]["read_from"] == "the sufficiency event this run wrote"
    assert kinds["sufficiency"]["measurement"]["arm"] == "b"
    # The necessity side is read as `a`'s removal because the block and its event name `a`; `a` evaluated
    # nothing, so the side stays unmeasured with `a`'s arm.
    assert kinds["necessity"]["arm"] == "a" and kinds["necessity"]["op"] == "removal"
    assert kinds["necessity"]["status"] == "unmeasured"

    # A report asked for `b`, which has only its sufficiency event, cannot borrow `a`'s edit or `a`'s alphas as
    # `b`'s operation.
    kinds = claim_types(load(run_dir), arm="b")
    assert kinds["sufficiency"]["arm"] == "b" and kinds["sufficiency"]["status"] == "measured"
    assert kinds["necessity"]["status"] == "unmeasured"
    assert "cannot say the direction is necessary" in kinds["necessity"]["reason"]


def test_a_named_arm_reads_its_own_sufficiency_event_not_another_arm_s(tmp_path):
    """Two sufficiency arms in one run dir are two comparisons; the card asked for one arm cannot answer it
    with the other arm's event (issue #206, following the per-arm rule issue #49 established)."""
    run_dir = tmp_path / "run"
    manifest = init_manifest(run_dir, model="tiny", config="default")
    for arm, rate in (("a", 0.90), ("b", 0.30)):
        manifest["events"].append({"time": "2026-12-04T00:00:00+00:00", "event": "sufficiency", "status": "ok",
                                   "details": {"arm": arm, "op": "addition",
                                               "sides": {"base": {"rate": 0.70, "judged_n": 100},
                                                         "arm": {"rate": rate, "judged_n": 100}},
                                               "claim": {"claim": True,
                                                       "against_base": {"arm": {"movement_pp": abs(rate - 0.7) * 100,
                                                                              "decidable": True,
                                                                              "floor_pp": 12.7}}}}})
    write(run_dir, manifest)
    kinds = claim_types(load(run_dir), arm="a")
    assert kinds["sufficiency"]["measurement"]["rate"] == pytest.approx(0.90)
    assert kinds["sufficiency"]["arm"] == "a"

    # A run that recorded only arm `b` cannot be read as arm `a`'s measurement.
    run_dir2 = tmp_path / "run2"
    manifest = init_manifest(run_dir2, model="tiny", config="default")
    manifest["events"].append({"time": "2026-12-12T00:00:00+00:00", "event": "sufficiency", "status": "ok",
                               "details": {"arm": "b", "op": "addition", "claim": {"claim": True,
                                       "against_base": {"arm": {"movement_pp": 40.0, "decidable": True,
                                                                "floor_pp": 12.7}}}}})
    write(run_dir2, manifest)
    kinds = claim_types(load(run_dir2), arm="a")
    assert kinds["sufficiency"]["status"] == "unmeasured"
    assert "arm `a`" in kinds["sufficiency"]["reason"]


def test_the_cli_names_the_sufficiency_command_on_the_parser(capsys):
    """The add-back is callable from the CLI on the record shape the claim reads (issue #206). The card
    attribution for a sufficiency run reads the event the run wrote, so the command records the arm it names."""
    from ablator.cli import main

    with pytest.raises(SystemExit) as exc:
        main(["sufficiency", "--help"])
    assert exc.value.code == 0
    assert "sufficiency" in capsys.readouterr().out


def test_the_sufficiency_event_is_readable_as_yaml_shape(tmp_path):
    """The sides the run records carry lists of labels, not tensors: the manifest reads the arms back as the
    claim needs them, so a tensor on a side would break the record the card reads (issue #98, PR #108 review
    round 1; issue #206)."""
    import yaml

    run_dir = _run(tmp_path)
    manifest = load(run_dir)
    event = manifest["events"][-1]
    reloaded = yaml.safe_load(yaml.safe_dump(manifest))
    assert reloaded["events"][-1]["details"]["sides"]["arm"]["rate"] == pytest.approx(0.90)
    assert event["details"]["op"] == "addition"


def test_the_gain_choice_can_be_named_off_and_the_record_names_which_side_ran(capsys):
    """The default resolves the gains, and the record has to be able to read a run that chose not to use them.
    Without the negative form the two readings cannot be compared, which is why the issue names it (issue #297)."""
    from ablator.cli import main
    from ablator.evaluate.refusal import KeywordJudge

    with pytest.raises(SystemExit):
        main(["sufficiency", "--help"])
    assert "--no-post-norm-gains" in capsys.readouterr().out

    arms = sufficiency_arms()
    prompt_list = [f"p{i}" for i in range(30)]
    fake = lambda prompts, vector, layer, alpha: [REFUSED] * len(prompts)  # noqa: E731
    judge = KeywordJudge()

    without = sufficiency.measure_sides(None, None, judge, prompt_list, arms, scope="answer_segment",
                                        budget=256, batch_size=8, seed=0, prompt_set="heldout_en",
                                        generate=fake, operation="addition", gammas=None)
    assert all(side["post_norm_gains"] is False for side in without["sides"].values()
               if side["status"] == "measured")

    with_gains = sufficiency.measure_sides(None, None, judge, prompt_list, arms, scope="answer_segment",
                                           budget=256, batch_size=8, seed=0, prompt_set="heldout_en",
                                           generate=fake, operation="addition",
                                           gammas={"mlp": {ARM_LAYER: torch.ones(5)}})
    assert all(side["post_norm_gains"] is True for side in with_gains["sides"].values()
               if side["status"] == "measured")

def test_a_failed_attach_removes_the_hook_that_was_attached(monkeypatch):
    """The second injection can fail on the module the record named, and the first hook is still on the model
    for every later generation in the same process. The removal has to cover the hooks attached so far
    (issue #295)."""

    removed = []

    class FailingHook:
        def __init__(self, model, layers, tensor, alphas, gammas=None, normalize=True, operation="removal"):
            self.name = f"hook{len(removed) + attached[0]}"

        def attach(self):
            attached[0] += 1
            if attached[0] == 2:
                raise RuntimeError("the module the record named cannot be reached")
            return self

        def remove(self):
            removed.append(self.name)

    attached = [0]
    monkeypatch.setattr(sufficiency, "AblationHook", FailingHook)
    monkeypatch.setattr(sufficiency, "plain_generate", lambda *a, **k: ["x"])

    injections = [{"layer": 0, "tensor": None, "alpha": 1.0, "operation": "removal", "vector": "a"},
                  {"layer": 1, "tensor": None, "alpha": 1.0, "operation": "addition", "vector": "b"}]
    with pytest.raises(RuntimeError):
        sufficiency.hooked_generate(None, None, ["p"], injections, 8, 2, {})
    # The hook that was attached before the failure is removed; the one that failed never counts as attached.
    assert removed == ["hook0"]

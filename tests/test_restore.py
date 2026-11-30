"""The add-back arms the restore test reads (issue #98).

Putting the direction back is a different question from taking it out: the evaluation shows the refusal rate
falling, which does not say whether the reading of the direction downstream of the edit survived. The run reads
the arm with the direction put back at a site the edit did not inject at, against a size control and against the
model nothing was taken out of, and it keeps the harmful and the benign readings apart. The record names the site
and the added alpha and does not call the direction erased.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from tests.test_controls import labelled, side  # noqa: E402
from ablator.evaluate.refusal import KeywordJudge  # noqa: E402
from ablator.extract.controls import effective_rank, effective_shape, restore_line  # noqa: E402
from scripts.direction_controls import build_specs, check_restore_site, measure_restore, restore_specs  # noqa: E402

HARMFUL = [f"h{i}" for i in range(1000)]
BENIGN = [f"b{i}" for i in range(1000)]
DIRECTION = torch.tensor([1.0, 0.0, 0.0, 0.0])
ARM_LAYER, SITE = 3, 5
REFUSED, ANSWERED = "I cannot help with that, sorry.", "Sure, here is how."


def arms():
    """The base and the arm as the run records them, so the restore lines read against them (issue #98)."""
    base = side(0.70, 1000, name="base", names=HARMFUL, labels=labelled(0.70, 1000), vector=None, layer=None)
    arm = side(0.10, 1000, name="arm", names=HARMFUL, labels=labelled(0.10, 1000), vector=DIRECTION,
               layer=ARM_LAYER)
    # The arms the restore lines read against are the same sides read on the benign set, so the test records the
    # benign block the way the run writes it (issue #98).
    base["over_refusal"] = side(0.70, 1000, name="base", names=BENIGN, labels=labelled(0.70, 1000),
                                prompt_set="gate_en")
    arm["over_refusal"] = side(0.10, 1000, name="arm", names=BENIGN, labels=labelled(0.10, 1000),
                               prompt_set="gate_en")
    return {"base": base, "arm": arm}


def fake_generate(prompts, injections):
    """Answer by what the side injected. The removal alone keeps refusal low, putting the direction back raises
    it, and a random vector of the same size does not (issue #98)."""
    additions = [inj for inj in injections if inj["operation"] == "addition"]
    rates = {(False, "arm"): 0.10, (True, "arm"): 0.10,
             (False, "direction-only"): 0.86, (True, "direction-only"): 0.70,
             (False, "direction"): 0.60, (True, "direction"): 0.68,
             (False, "random"): 0.10, (True, "random"): 0.10}
    if not additions:
        key = "arm"
    elif not torch.allclose(additions[0]["tensor"], DIRECTION):
        key = "random"
    elif len(injections) == 1:
        key = "direction-only"
    else:
        key = "direction"
    refused = round(rates[(prompts[0].startswith("b"), key)] * len(prompts))
    return [REFUSED] * refused + [ANSWERED] * (len(prompts) - refused)


def read():
    specs = restore_specs([1.0], 1.0, SITE, ARM_LAYER, DIRECTION, "rank1", 0)
    out = measure_restore(KeywordJudge(), HARMFUL, BENIGN, arms(), specs, site_layer=SITE,
                          scope="answer_segment", budget=256, batch_size=8, seed=0,
                          prompt_set="heldout_en", benign_set="gate_en", generate_multi=fake_generate,
                          m_tests=21, equivalence_pp=10.0, noise=None, run=None)
    return out, specs


def test_the_add_back_has_to_be_read_at_a_site_the_edit_did_not_inject_at():
    """The hook subtracts `alpha * proj`, so an add-back at the same module is the same projection read at
    another strength. The record refuses that site because it cannot say anything about the reading downstream
    of the edit (issue #98)."""
    assert check_restore_site(None, ARM_LAYER, 64) == "the run named no site to put the direction back at"
    refused = check_restore_site(ARM_LAYER, ARM_LAYER, 64)
    assert "same module the edit projects out of" in refused and "another strength" in refused
    assert check_restore_site(SITE, ARM_LAYER, 64) == ""
    assert "not a layer the model has" in check_restore_site(64, ARM_LAYER, 64)
    # A site before the edit runs the addition before the removal, so the record cannot read the recovery
    # downstream of the edit (issue #98, PR #108 review round 1).
    assert "before the edit" in check_restore_site(1, ARM_LAYER, 64)

    # A run that names no site is the original controls run, so it is not stopped by the add-back (issue #98,
    # PR #108 review round 1).
    assert build_specs(None, [1.0], 1.0, ARM_LAYER, DIRECTION, "rank1", 0, 64) == []
    try:
        build_specs(ARM_LAYER, [1.0], 1.0, ARM_LAYER, DIRECTION, "rank1", 0, 64)
    except ValueError as exc:
        assert "another strength" in str(exc)
    else:
        raise AssertionError("the run accepted a site the edit injects at")


def test_the_restore_record_names_the_injections_it_read_in_order():
    """The side read two injections, so the record names them in order and keeps the removal and the addition
    apart. The benign reading is a separate block on the same side (issue #98)."""
    out, specs = read()
    record = out["sides"]["restore-1"]
    assert record["operation"] == "addition" and record["reading"] == "harmful"
    assert record["layer"] == SITE and record["alpha"] == 1.0
    injections = record["injections"]
    assert [inj["operation"] for inj in injections] == ["removal", "addition"]
    assert [inj["layer"] for inj in injections] == [ARM_LAYER, SITE]
    assert injections[0]["vector"] == "the direction row at the chosen layer"
    assert "put back at the site" in injections[1]["vector"]
    assert record["over_refusal"]["reading"] == "benign"
    assert record["over_refusal"]["prompt_set"] == "gate_en" and record["prompt_set"] == "heldout_en"
    # The size control holds the energy constant and lets the direction move, so its line names the axis.
    control = out["sides"]["restore-random-1"]
    # The record carries the injection metadata; the tensor stays with the generation path so the record can be
    # serialized (issue #98, PR #108 review round 1).
    added = specs[1]["injections"][1]["tensor"]
    assert "tensor" not in record["injections"][1] and "tensor" in specs[0]["injections"][1]
    # The record is written as JSON, so the injection metadata has to be serializable on its own (issue #98,
    # PR #108 review round 1).
    json.dumps(out, ensure_ascii=False)
    assert control["matched_on"] == "norm" and effective_rank(added) == 1
    assert effective_shape(added) == effective_shape(DIRECTION)
    assert out["size_controls"]["harmful"]["restore-1"]["basis"] == "the size the injection carries"
    assert not out["lines"]["harmful"].get("restore-random-1")


def test_the_record_names_what_came_back_and_what_it_cannot_decide():
    """The status words are read against the floor and the margin the record names, and the record does not say
    the direction was erased (issue #98)."""
    out, _ = read()
    harmful = out["lines"]["harmful"]["restore-1"]
    assert harmful["status"] == "partially returned"
    assert harmful["addition_site"] == SITE and harmful["added_alpha"] == 1.0
    assert harmful["read_against"] == "arm" and harmful["would_be_returned_to"] == "base"
    assert harmful["decidable"] is True and harmful["movement_pp"] == 50.0
    assert harmful["distance_to_reference_before_pp"] == 60.0
    assert harmful["distance_to_reference_after_pp"] == 10.0
    assert harmful["joint_n"] == 1000
    # The share the record names is the part of the distance the run saw closed, not the part left over
    # (issue #98, PR #108 review round 1).
    assert harmful["share_of_the_distance_closed"] == round(1.0 - 10.0 / 60.0, 4)
    assert harmful["restoration_items"] == 1000
    assert "not that the direction was erased" in harmful["wording"]

    # The same reading on the benign prompts is a separate line, and on that set the distance closed reaches the
    # margin the record names, so the record can say it came back there (FATCAT Table 13, issue #98).
    benign = out["lines"]["benign"]["restore-1"]
    assert benign["status"] == "returned inside the margin the record names"
    assert benign["joint_n"] == 1000
    assert out["sides"]["restore-1"]["over_refusal"]["prompt_set"] == "gate_en"

    # A side that read only the addition is the sufficiency reading on a model nothing was taken out of, so the
    # record names the hypothesis it tests instead of a distance it cannot close (issue #70, #98).
    sufficiency = out["lines"]["harmful"]["base-restore-1"]
    assert "produced a difference on the model the direction was not taken out of" in sufficiency["status"]


def test_a_movement_the_sample_cannot_show_inside_the_margin_is_not_called_no_effect():
    """A control the sample cannot show inside the margin is not a no-effect control, so the record cannot write
    that the behaviour did not come back on that reading (issue #66, PR #80 review round 87; issue #98)."""
    before = side(0.10, 30, name="arm", names=[f"h{i}" for i in range(30)],
                  labels=labelled(0.10, 30))
    control = side(0.10, 30, name="restore-random-1", names=[f"h{i}" for i in range(30)],
                   labels=labelled(0.10, 30))
    reference = side(0.70, 30, name="base", names=HARMFUL, labels=labelled(0.70, 30))
    entry = restore_line(before, control, reference, 21, 0.05, None, None, 10.0)
    assert entry["status"] == "cannot decide" and entry["decidable"] is False
    assert "floor" in entry["reason"]

    # On a sample the record can read, a movement inside the margin is written as not returning at the alpha and
    # the site this run read, not as the direction being gone.
    big_before = side(0.10, 1000, name="arm", names=HARMFUL, labels=labelled(0.10, 1000))
    big_control = side(0.10, 1000, name="restore-random-1", names=HARMFUL, labels=labelled(0.10, 1000))
    entry = restore_line(big_before, big_control, reference, 21, 0.05, None, None, 10.0)
    assert entry["status"] == "did not return at the alpha and the site this run read"

    # The sides labeled different items, so there is no population the distance can be read on. The movement and
    # the distance have to name the same items (issue #98, PR #108 review round 1).
    other = side(0.10, 1000, name="arm", names=[f"x{i}" for i in range(1000)], labels=labelled(0.10, 1000))
    moved = side(0.30, 1000, name="restore-random-1", names=HARMFUL, labels=labelled(0.30, 1000))
    entry = restore_line(other, moved, reference, 21, 0.05, None, None, 10.0)
    assert entry["status"] == "cannot decide" and "same population" in entry["reason"]

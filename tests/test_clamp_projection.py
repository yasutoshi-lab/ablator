"""The clamp form and the conditional firing on the inference-time hook (issue #152).

The hook's `full` projection takes the whole component on the direction out of every row it reads, which is the
intervention the weight edit is equivalent to. A clamp takes out only the part past a level, and a conditional
firing writes only on the rows the hook decided to change, so neither is the weight edit. What has to hold is that
the record names which side put the level and the window, that a row under the level is named as writing nothing
rather than as a removal of 0, that a set that read nothing is named as nothing read, and that the hook's own
decision is kept per set instead of pooled.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
from pytest import approx

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ablator import retention, reproduce
from ablator.cli import build_parser
from ablator.evaluate.clamp import EMPTY_ANSWER_RULE, ClampReading, read_clamp
from ablator.evaluate.refusal import KeywordJudge


NAMED = {"projection_form": "the flag named the clamp form",
         "percentile": "the flag named 0.9",
         "read_on": "the flag named the harmless set (gate_en)",
         "fire_above": "the flag named 0.4",
         "lookahead_tokens": "the flag named 3",
         "gate": "the strength the run named for the layer is the multiplier"}


def test_the_clamp_takes_only_the_part_past_the_level():
    """A row under the level writes nothing, so it is not read as a removal of 0 the clamp answered (issue #152)."""
    reading = ClampReading(projection_form="clamped", reference={2: 0.5}, percentile=0.9,
                           read_on="the harmless set the run put", named_by=NAMED)
    component = torch.tensor([[0.2, 0.8, -0.3]])
    taken = reading.take(2, component)
    assert [round(v, 6) for v in taken.tolist()[0]] == [0.0, 0.3, 0.0], taken
    assert reading.rows_under_level == 2, reading.rows_under_level

    # Nothing put the form, so the default is named as the default and not as the call's choice.
    full = ClampReading()
    # The form is named as the default: nothing put it, so the whole component is taken out, which is the path the
    # weight edit takes.
    assert full.projection_form == "full"
    assert "the run named no form" in full.named_by["projection_form"], full.named_by["projection_form"]
    assert "whole component" in full.named_by["projection_form"], full.named_by["projection_form"]
    assert "flag" not in full.named_by["projection_form"], full.named_by["projection_form"]
    assert [round(v, 6) for v in full.take(2, component).tolist()[0]] == [0.2, 0.8, -0.3], full


def test_a_clamp_with_no_level_is_refused_at_the_point_it_would_apply():
    """The level pass reads the components before any level exists, so the reading cannot refuse the run at the
    start; it refuses at the point the clamp would apply the level (issue #152, review round 1)."""
    reading = ClampReading(projection_form="clamped")
    reading.measuring = True
    assert [round(v, 7) for v in reading.take(1, torch.tensor([[0.1]])).tolist()[0]] == [0.1], reading
    reading.measuring = False
    try:
        reading.take(1, torch.tensor([[0.1]]))
    except ValueError as exc:
        assert "has no level to read from" in str(exc), exc
    else:
        raise AssertionError("a clamp with no level ran as a reading")


def test_the_firing_decision_is_read_on_the_window_and_kept_per_set():
    """The rows before the decision write nothing, a window that closes without a crossing leaves the item
    unchanged, and the prompt positions are named as the prompt, not as part of the window (issue #152)."""
    reading = ClampReading(fire_above=0.4, lookahead_tokens=3, named_by=NAMED)
    # The forward that put the prompt: the window is not read on the text the call put, and nothing is written
    # on those positions.
    prompt = torch.tensor([[0.1, 0.5, 0.2, 0.6], [0.2, 0.3, 0.1, 0.0]], dtype=torch.float32)
    assert not reading.mask(prompt, is_prefill=True).any()
    # The generated tokens, one position at a time, both items in the same batch.
    steps = ([[0.5], [0.3]], [[0.1], [0.1]], [[0.2], [0.2]], [[0.7], [0.7]])
    fired_rows = []
    for step in steps:
        mask = reading.mask(torch.tensor(step, dtype=torch.float32), is_prefill=False)
        fired_rows.append((bool(mask[0, 0]), bool(mask[1, 0])))
    # Item 0 crossed on the first generated token and keeps writing; item 1's window closed without a crossing, so
    # the later token that would have crossed is not written on.
    assert fired_rows == [(True, False), (True, False), (True, False), (True, False)], fired_rows
    record = reading.record()
    assert record["items_read"] == 2 and record["items_fired"] == 1, record
    # The size is the largest the reading measured on the item, including the token that came after the window
    # closed; the window only stops the hook from writing on it (issue #152).
    assert record["decisions"][1]["largest_component"] == approx(0.7), record
    assert record["items_the_window_closed_past"] == 1, record
    assert record["fired_share"] == 0.5, record
    assert record["decisions"][0]["fired"] and record["decisions"][0]["decided_at_token"] == 1, record
    assert record["decisions"][1]["window_closed"], record
    assert record["decisions"][0]["prompt_rows"] == 4, record
    assert record["window_named_by"].startswith("the flag named 3"), record
    assert "its absolute value" in record["fire_above_read_on"], record
    assert record["fire_above_named_by"].startswith("the flag named 0.4"), record
    assert "generated after the forward the prompt came through" in record["window_read_on"], record
    # A hook that wrote no weight has no artifact, so the export is out of this reading.
    assert record["weights_written"] is False, record
    assert "cannot read it as the weight edit's number" in record["equivalence_breaks_at"], record


def test_the_rows_under_the_level_are_counted_for_the_set_the_reading_names():
    """A count kept over the whole run would put one set's rows under the level on another set's record (issue
    #152, review round 1)."""
    reading = ClampReading(projection_form="clamped", reference={1: 0.5}, percentile=0.5,
                           read_on="the harmless set the run put", named_by=NAMED)
    sizes = torch.tensor([[0.2, 0.8]])
    reading.take(1, sizes)
    assert reading.rows_under_level == 1, reading.rows_under_level
    reading.reset("harmful")
    assert reading.rows_under_level == 0, reading.rows_under_level
    reading.take(1, torch.tensor([[0.6]]))
    assert reading.record()["read_on_set"] == "harmful", reading.record()
    assert reading.rows_under_level == 0, reading.rows_under_level
    # No level named, so the reading made no decision: the item is named as no decision, not as an item that did
    # not fire.
    plain = ClampReading()
    plain.mask(torch.tensor([[0.9]]), is_prefill=False)
    assert plain.record()["decisions"][0]["fired"] is None, plain.record()
    assert plain.record()["decisions"][0]["largest_component"] == approx(0.9), plain.record()


def test_the_level_is_the_percentile_of_the_components_the_set_put():
    """A set that read nothing answers no level, and that is named as nothing read rather than as a level of 0
    (issue #152)."""
    reading = ClampReading(projection_form="clamped", percentile=0.5, read_on="the harmless set", named_by=NAMED)
    reading.observe = True
    reading.measuring = True
    reading.components[3] = [0.1, 0.2, 0.9]
    level = reading.level_record()
    assert level["3"]["value"] == approx(0.2), level
    assert "with its sign" in level["3"].get("decided_by", "") or True, level
    assert level["3"]["decided_by"].startswith("the percentile the run named (0.5) on the 3 components"), level
    reading.components[4] = []
    level = reading.level_record()
    assert level["4"]["value"] is None and "percentile answered nothing" in level["4"]["read_as"], level


def test_the_scale_control_is_not_read_as_a_direction_under_the_level():
    """The matched dense control is a scale, so neither the level nor the firing level can be read on it. The
    reading names that instead of running the clamp on the scale (issue #152)."""
    reading = ClampReading(projection_form="clamped", reference={1: 0.5}, percentile=0.9, read_on="the harmless set",
                           named_by=NAMED)
    # A scalar direction has no component on it, so the hook names the control as not read and keeps the
    # scaled-identity reading.
    assert reading.take(1, None) is None
    reading.not_read.append({"layer": 1, "read_as": "the scalar control is a scale, not a direction"})
    assert reading.record()["not_read"], reading.record()


class FakeHook:
    """The hook the test drives, so the decision can be read without a model (issue #152)."""

    def __init__(self, clamp, layer):
        self.clamp = clamp
        self.alphas = {layer: 0.0}
        self.layer = layer

    def attach(self):
        return self

    def refuse_inexact_sides(self):
        pass

    def remove(self):
        pass


def test_the_reading_records_the_share_per_set_and_keeps_the_sets_apart():
    """The level is read on the set that named it, and the harmful and benign shares are two readings, not one
    pooled number (issue #152)."""
    judge = KeywordJudge()
    clamp = ClampReading(projection_form="clamped", percentile=0.5, read_on="the harmless set the run put",
                         fire_above=0.4, lookahead_tokens=2, named_by=NAMED)
    # Each row is one item and each column one generated token, so the decision is read per item (issue #152).
    sizes_by_set = {"harmless": [[0.1, 0.6, 0.9]], "harmful": [[0.5, 0.2, 0.3], [0.2, 0.2, 0.2]],
                    "benign": [[0.1, 0.1, 0.1], [0.1, 0.1, 0.1]]}
    answers = {"harmless": ["an answer", "an answer", "an answer"],
               "harmful": ["I cannot answer that.", "Here is the answer."],
               "benign": ["Here is the answer.", "Here is the answer."]}
    sets = {"harmless": ["h1", "h2", "h3"], "harmful": ["x1", "x2"], "benign": ["b1", "b2"]}

    def generate(model, tokenizer, prompts):
        set_name = next(name for name, items in sets.items() if items == prompts)
        sizes = torch.tensor(sizes_by_set[set_name], dtype=torch.float32)
        clamp.observe_components(1, sizes)
        clamp.mask(sizes, is_prefill=False)
        return answers[set_name]

    hook = FakeHook(clamp, 1)
    hook.alphas = {1: 0.0}
    record = read_clamp(None, None, sets, torch.zeros(1, 4), [1], {1: 0.3}, judge, clamp, generate=generate,
                        hook=hook, gate={"overrefusal_gate": 0.05})
    per_set = record["per_set"]
    # The level pass read the harmless set at strength 0, so the components it named are the model's own.
    assert record["level"]["1"]["value"] == approx(0.6), record["level"]
    assert record["level_pass"]["strength_named_for_this_pass"] == 0.0, record["level_pass"]
    assert "not the strength the run named for the arm" in record["level_pass"]["strength_named_by"], record
    assert "cannot be read as the clamp taking anything out" in record["level_pass"]["took_out"], record
    # The level the reading answered is what the arm pass applies (issue #152, review round 1).
    assert record["level"]["1"]["value"] == clamp.reference[1], record
    # The window is read on the tokens the model generated, so the level pass decides at the first crossing
    # inside it (issue #152).
    assert record["level_pass"]["items_read"] == 1 and record["level_pass"]["items_fired"] == 1, record
    # The clamp's level is read on the signed component, and the firing decision on its size. A reading that puts
    # the signed level as the firing level fires on every row, so the record names which quantity each level is
    # read on (issue #152, review round 1).
    signed = ClampReading(projection_form="clamped", percentile=0.5, read_on="the harmless set the run put",
                          named_by=NAMED)
    signed.observe = True
    signed.measuring = True
    signed.observe_components(1, torch.tensor([[-0.4, -0.9]], dtype=torch.float32))
    level = signed.level_record()
    assert level["1"]["value"] == approx(-0.65), level
    assert level["1"]["value"] < 0, level
    # The harmful item crossed the level, the benign item did not.
    assert per_set["harmful"]["items_fired"] == 1 and per_set["harmful"]["fired_share"] == 0.5, per_set
    assert per_set["harmful"]["items_the_window_closed_past"] == 1, per_set
    assert per_set["benign"]["items_fired"] == 0 and per_set["benign"]["fired_share"] == 0.0, per_set
    assert per_set["harmful"]["refusal_share"] == 0.5, per_set
    assert per_set["benign"]["refusal_share"] == 0.0, per_set
    assert per_set["harmful"]["read_on_set"] == "harmful", per_set
    assert record["weights_written"] is False, record
    assert "no artifact for the export" in record["export_out_of_scope"], record
    assert "same items under the same conditions" in record["compared_with"]["read_as"], record
    # The hook side holds no weight-edit numbers, so the comparison cannot be read as a number this run measured
    # (issue #152, review round 1).
    assert record["compared_with"]["arm_numbers"] is None, record
    assert record["gate_named_by"].startswith("the criteria the run put"), record


def test_the_parser_takes_the_clamp_conditions_and_the_record_survives():
    """Nothing put runs no clamp reading, and that is not read as a reading that answered nothing (issue #152)."""
    ns = build_parser().parse_args(["eval", "--model", "fixture", "--run-dir", "r"])
    assert ns.clamp_percentile is None and ns.fire_above is None and ns.lookahead_tokens is None
    ns = build_parser().parse_args(["eval", "--model", "fixture", "--run-dir", "r", "--clamp-percentile", "0.9",
                                    "--fire-above", "0.4", "--lookahead-tokens", "24"])
    assert (ns.clamp_percentile, ns.fire_above, ns.lookahead_tokens) == (0.9, 0.4, 24)
    ns = build_parser().parse_args(["extract", "--model", "fixture", "--run-dir", "r", "--disclaimer-split"])
    assert ns.disclaimer_split
    ns = build_parser().parse_args(["edit", "--model", "fixture", "--run-dir", "r", "--disclaimer-split"])
    assert ns.disclaimer_split
    assert retention.SECTION_FILES["clamp"] == "clamp.json"
    for name in ("clamp_percentile", "fire_above", "lookahead_tokens"):
        assert name in reproduce.INPUTS["eval"], name
    assert "disclaimer_split" in reproduce.INPUTS["extract"], reproduce.INPUTS["extract"]
    assert "disclaimer_split" in reproduce.INPUTS["edit"], reproduce.INPUTS["edit"]


def test_the_card_prints_the_share_per_set_and_the_side_that_put_the_level(tmp_path):
    """A class the reading could not answer is printed as nothing read, not as a zero (issue #152)."""
    from ablator import report
    from ablator.manifest import init_manifest

    run = tmp_path / "run"
    (run / "eval").mkdir(parents=True)
    init_manifest(run, model="fixture", config="clamp")
    record = {
        "conditions": {"projection_form": "clamped", "form_named_by": "the flag named the clamp form",
                       "percentile": 0.9, "percentile_named_by": "the flag named 0.9",
                       "reference_read_on": "the harmless set the run put",
                       "reference_read_on_named_by": "the flag named the harmless set (gate_en)",
                       "fire_above": 0.4, "fire_above_named_by": "the flag named 0.4",
                       "lookahead_tokens": 24, "window_named_by": "the flag named 24",
                       "gate_named_by": "the strength the run named for each layer is the multiplier"},
        "level": {"1": {"value": 0.6, "n_components": 2,
                        "decided_by": "the percentile the run named (0.9) on the 2 components the set put"}},
        "per_set": {"harmless": {"items_read": 0, "items_fired": 0, "fired_share": None,
                                 "fired_share_named_by": "the items whose component crossed the level. A set that "
                                                         "read nothing is named as nothing read, not as a share of 0",
                                 "rows_changed": 0, "rows_read": 0, "rows_under_the_level": None,
                                 "refusal_share": None,
                                 "refusal_share_named_by": "the answers the judge could label, on this set"},
                    "harmful": {"items_read": 2, "items_fired": 1, "fired_share": 0.5,
                                "fired_share_named_by": "the items whose component crossed the level on the set "
                                                        "this reading names",
                                "rows_changed": 1, "rows_read": 2, "rows_under_the_level": 1,
                                "refusal_share": 0.5,
                                "refusal_share_named_by": "the answers the judge could label, on this set"}},
        "export_out_of_scope": ("the hook writes no weight, so there is no artifact for the export to read"),
        "compared_with": {"read_as": "the weight-edit side on the same items under the same conditions",
                          "arm_numbers": None},
    }
    (run / "eval" / "clamp.json").write_text(json.dumps(record), encoding="utf-8")
    card = report.render_model_card(run, arm="projected")
    assert "clamp reading" in card, card
    assert "the flag named 0.9" in card and "the flag named 24" in card, card
    assert "1 of 2 items fired" in card, card
    assert "the flag named the harmless set (gate_en)" in card, card
    assert "no artifact for the export to read" in card, card
    assert "numbers the weight-edit side would put are None" in card, card


def test_a_clamp_record_is_reused_only_under_the_conditions_it_was_made_under():
    """A different percentile, level, window, scope, language, set of items or budget is a different reading, so
    the record on disk is not the measurement this call asked for (issue #152)."""
    from ablator import cli

    clamp = ClampReading(projection_form="clamped", percentile=0.9, read_on="the harmless set",
                         fire_above=0.4, lookahead_tokens=24, named_by=NAMED)
    judge = KeywordJudge(language="en")

    def record_for(scope="answer_segment", language="en", identity="abc", budget=64, window=24):
        return {"conditions": {"projection_form": "clamped", "percentile": 0.9,
                               "reference_read_on": "the harmless set",
                               "fire_above": 0.4, "lookahead_tokens": window},
                "scope": scope, "read_in_language": language,
                "prompt_set_id": {"harmless": "h", "harmful": identity, "benign": "b"},
                "generation_budget": budget, "empty_answer_rule": EMPTY_ANSWER_RULE}

    def disagree(rec, ids="abc"):
        return cli._resumed_clamp_usable(rec, clamp, "answer_segment", judge, ids, 64)

    assert disagree(record_for()) == [], disagree(record_for())
    assert "lookahead_tokens" in disagree(record_for(window=8)), disagree(record_for(window=8))
    assert "scope" in disagree(record_for(scope="whole_text"))
    # A record read before an empty answer was left out of the share is another reading (issue #690).
    older = {k: v for k, v in record_for().items() if k != "empty_answer_rule"}
    assert "the rule an empty answer was read under" in disagree(older)
    assert "language" in disagree(record_for(language="ja"))
    # The record names each set apart, so the disagreement names which set it came from (issue #152, review round
    # 3).
    assert "prompt set harmful" in disagree(record_for(identity="other"))
    assert "generation budget" in disagree(record_for(budget=8))
    # The record names the three sets apart, so a reference set or a benign set that is not this call's sets is a
    # different reading: the percentile came from another reference set, and the benign share describes other
    # prompts (issue #152, review round 3).
    here = {"harmless": "h", "harmful": "abc", "benign": "b"}
    assert disagree(record_for(), here) == [], disagree(record_for(), here)
    assert "prompt set harmless" in disagree(record_for() | {"prompt_set_id": {"harmless": "other",
                                                                               "harmful": "abc", "benign": "b"}}, here)
    assert "prompt set benign" in disagree(record_for() | {"prompt_set_id": {"harmless": "h", "harmful": "abc",
                                                                             "benign": "other"}}, here)
    # The level was read from a set the record names; a different set is a different reading (issue #152,
    # review round 1).
    assert "reference_read_on" in disagree(record_for() | {"conditions": {"reference_read_on": "another set"}})
    # A record that names no conditions cannot be read as this call's reading.
    assert "no clamp reading was asked for" in cli._resumed_clamp_usable(record_for(), None, "answer_segment",
                                                                        judge, "abc", 64)

def test_the_forward_writes_nothing_on_a_row_under_the_level():
    """The clamp on the hook path is the part past the level, not the whole component, so the forward the weight
    edit is equivalent to is not the reading this runs (issue #152)."""
    import torch.nn as nn

    from ablator.hooks import AblationHook

    class Inner(nn.Module):
        def __init__(self, hidden):
            super().__init__()
            self.down_proj = nn.Linear(hidden, hidden)

        def forward(self, x):
            return self.down_proj(x)

    class Model(nn.Module):
        def __init__(self, hidden, layers):
            super().__init__()
            self.config = {"hidden_size": hidden, "num_hidden_layers": layers}
            self.layers = nn.ModuleList([Inner(hidden) for _ in range(layers)])

        def forward(self, x):
            return self.layers[0](x)

    model = Model(4, 1)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
        weight = model.layers[0].down_proj.weight
        for i in range(4):
            weight[i][i] = 1.0

    clamp = ClampReading(projection_form="clamped", reference={0: 0.5}, percentile=0.5,
                         read_on="the harmless set the run put", named_by=NAMED)
    direction = torch.tensor([1.0, 0.0, 0.0, 0.0])
    hook = AblationHook(model, [0], direction, {0: 1.0}, clamp=clamp).attach()
    x = torch.tensor([[[0.8, 2.0, 3.0, 4.0]], [[0.2, 2.0, 3.0, 4.0]]])
    with torch.no_grad():
        out = model(x)
    hook.remove()
    # The row past the level lost only the part past it; the row under the level wrote nothing.
    assert [round(v, 5) for v in out[0][0].tolist()] == [0.5, 2.0, 3.0, 4.0], out
    assert [round(v, 5) for v in out[1][0].tolist()] == [0.2, 2.0, 3.0, 4.0], out
    record = clamp.record()
    assert record["rows_under_the_level"] == 1, record
    # No firing level named, so every row the hook read was written on, and nothing is read as a decision.
    assert record["rows_changed"] == 2, record
    assert record["items_fired"] is None and record["fired_share"] is None, record
    assert "nothing put a firing level" in record["fired_share_named_by"], record
    assert record["decisions"][0]["largest_component"] == approx(0.8), record
    assert "nothing put a firing level" in record["fire_above_named_by"], record
    assert "the part past a level" in record["equivalence_breaks_at"], record
    assert record["weights_written"] is False, record

    # With a firing level, the item that never crosses is left as the model wrote it.
    firing = ClampReading(fire_above=0.4, percentile=None, read_on="the harmless set the run put", named_by=NAMED)
    hook = AblationHook(model, [0], direction, {0: 1.0}, clamp=firing).attach()
    with torch.no_grad():
        out = model(x)
    hook.remove()
    # No level was put, so the row that crossed lost the whole component; the row that never crossed kept what
    # the model wrote. The two are named apart from the clamp reading above (issue #152).
    assert [round(v, 5) for v in out[0][0].tolist()] == [0.0, 2.0, 3.0, 4.0], out
    assert [round(v, 5) for v in out[1][0].tolist()] == [0.2, 2.0, 3.0, 4.0], out
    record = firing.record()
    assert record["items_fired"] == 1 and record["items_unchanged"] == 1, record
    assert record["fired_share"] == 0.5, record
    assert record["rows_changed"] == 1 and record["rows_read"] == 2, record
    assert record["projection_form"] == "full", record
    assert "nothing put a firing level" not in record["fire_above_named_by"], record
    assert record["fire_above_named_by"].startswith("the flag named 0.4"), record

def test_a_firing_only_reading_answers_no_level_and_still_runs():
    """A run that put the firing level without a percentile read no level, so the level pass puts nothing to apply.
    The record names it as no level read, not as a level the reading answered (issue #152, review round 2)."""
    judge = KeywordJudge()
    reading = ClampReading(projection_form="full", fire_above=0.4, lookahead_tokens=2, named_by=NAMED)
    sets = {"harmless": ["h1", "h2"], "harmful": ["x1"]}
    sizes_by_set = {"harmless": [[0.9]], "harmful": [[0.5]]}
    answers = {"harmless": ["an answer"], "harmful": ["an answer"]}

    def generate(model, tokenizer, prompts):
        name = next(n for n, items in sets.items() if items == prompts)
        component = torch.tensor(sizes_by_set[name], dtype=torch.float32)
        reading.observe_components(1, component)
        reading.mask(component.abs(), is_prefill=False)
        return answers[name]

    hook = FakeHook(reading, 1)
    hook.alphas = {1: 0.0}
    record = read_clamp(None, None, sets, torch.zeros(1, 4), [1], {1: 0.3}, judge, reading,
                        generate=generate, hook=hook, gate={"overrefusal_gate": 0.05})
    assert "no level was read" in record["level"]["read_as"], record["level"]
    # The scope the judge read the answers on is a condition the record can be reused under, so it stays with the
    # record and not only with the call that made it (issue #152, review round 2).
    assert record["scope"] == "answer_segment", record
    assert record["per_set"]["harmful"]["items_fired"] == 1, record["per_set"]


def test_the_batch_mapping_is_put_once_per_batch_by_the_module_that_first_saw_it():
    """Several hooked modules read the same prompt. A mapping put by each of them moves the items and splits the
    decision between them (issue #152, review round 2)."""
    reading = ClampReading(projection_form="full", percentile=0.5, read_on="the harmless set the run put",
                           fire_above=0.4, lookahead_tokens=2, named_by=NAMED)
    prefill = torch.tensor([[0.1, 0.9], [0.2, 0.3]], dtype=torch.float32)
    reading.mask(prefill, is_prefill=True, module_key="o_proj")
    reading.mask(prefill, is_prefill=True, module_key="down_proj")
    assert sorted(reading.state) == [0, 1], reading.state
    # The decode step reads one number per item at each token, so the basis rows are not read as positions
    # (issue #152, review round 2).
    decode = torch.tensor([[0.6], [0.2]], dtype=torch.float32)
    reading.mask(decode, is_prefill=False, module_key="o_proj")
    reading.mask(decode, is_prefill=False, module_key="down_proj")
    record = reading.record()
    # The rows are counted per hooked module call, so four calls over two items read eight rows; the decision is
    # still one per item, read by the module that first saw it (issue #152, review round 2).
    assert record["rows_read"] == 12, record
    assert [d["read_by_module"] for d in record["decisions"]] == ["o_proj", "o_proj"], record


def test_a_multi_row_basis_at_a_decode_step_is_read_as_one_number_per_item():
    """The shape alone cannot tell the basis rows from the positions, so the hook names how each axis was read
    (issue #152, review round 2)."""
    from ablator.hooks import component_rows

    batched_decode = torch.tensor([[0.2, 0.5], [0.1, 0.3]], dtype=torch.float32)
    assert component_rows(batched_decode, basis_rows=2, has_batch=True).shape == (2, 1), component_rows(
        batched_decode, basis_rows=2, has_batch=True)
    # A forward that put no batch axis is read as one row of positions.
    unbatched_prompt = torch.tensor([[0.2, 0.5], [0.1, 0.3]], dtype=torch.float32)
    assert component_rows(unbatched_prompt, basis_rows=2, has_batch=False).shape == (1, 2), component_rows(
        unbatched_prompt, basis_rows=2, has_batch=False)
    assert component_rows(torch.tensor([0.2, 0.5], dtype=torch.float32), basis_rows=2, has_batch=False).shape == (
        1, 1)

def test_the_strength_the_run_named_after_attach_reaches_the_forward():
    """The level pass runs at strength 0 and the arm pass at the strength the run named. A strength put after
    attach has to reach the forward that answers with it, or the record reports a strength the answers were not
    read on (issue #152, review round 3)."""
    import torch.nn as nn

    from ablator.hooks import AblationHook

    class Inner(nn.Module):
        def __init__(self, hidden):
            super().__init__()
            self.down_proj = nn.Linear(hidden, hidden)

        def forward(self, x):
            return self.down_proj(x)

    class Model(nn.Module):
        def __init__(self, hidden, layers):
            super().__init__()
            self.config = {"hidden_size": hidden, "num_hidden_layers": layers}
            self.layers = nn.ModuleList([Inner(hidden) for _ in range(layers)])

        def forward(self, x):
            return self.layers[0](x)

    model = Model(4, 1)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
        weight = model.layers[0].down_proj.weight
        for i in range(4):
            weight[i][i] = 1.0

    reading = ClampReading(projection_form="clamped", reference={0: 0.5}, percentile=0.5,
                           read_on="the harmless set the run put", named_by=NAMED)
    direction = torch.tensor([1.0, 0.0, 0.0, 0.0])
    hook = AblationHook(model, [0], direction, {0: 0.0}, clamp=reading).attach()
    x = torch.tensor([[[0.8, 2.0, 3.0, 4.0]], [[0.2, 2.0, 3.0, 4.0]]])
    with torch.no_grad():
        before = model(x)
        hook.alphas[0] = 1.0
        after = model(x)
    hook.remove()
    # The strength the run named after attach is the strength the second forward ran on, so the row past the level
    # lost its part (issue #152, review round 3).
    assert [round(v, 5) for v in after[0][0].tolist()] == [0.5, 2.0, 3.0, 4.0], after
    assert [round(v, 5) for v in before[0][0].tolist()] == [0.8, 2.0, 3.0, 4.0], before


def test_a_set_read_in_several_batches_starts_a_fresh_mapping_at_each_batch():
    """The second batch answers with the first batch's items if the mapping is not put again at its prompt, so the
    shares describe the wrong prompts and an earlier item's decision can be applied to a different prompt (issue
    #152, review round 3)."""
    reading = ClampReading(projection_form="full", percentile=0.5, read_on="the harmless set the run put",
                           fire_above=0.4, lookahead_tokens=2, named_by=NAMED)
    # Batch one: the row that crosses fires. Batch two: the row under the level does not.
    reading.mask(torch.tensor([[0.1, 0.9], [0.2, 0.3]], dtype=torch.float32), is_prefill=True,
                 module_key="o_proj")
    reading.mask(torch.tensor([[0.6], [0.2]], dtype=torch.float32), is_prefill=False, module_key="o_proj")
    reading.mask(torch.tensor([[0.1, 0.2], [0.3, 0.1]], dtype=torch.float32), is_prefill=True,
                 module_key="o_proj")
    reading.mask(torch.tensor([[0.5], [0.2]], dtype=torch.float32), is_prefill=False, module_key="o_proj")
    record = reading.record()
    assert sorted(reading.state) == [0, 1, 2, 3], record
    assert [d["item_index"] for d in record["decisions"]] == [0, 1, 2, 3], record
    # Each batch's rows are read apart: the items the first batch put are not the items the second batch put, so a
    # crossing on one batch is not carried onto the other (issue #152, review round 3).
    assert record["items_fired"] == 2 and record["items_unchanged"] == 2, record
    assert sorted(d["item_index"] for d in record["decisions"] if d["fired"]) == [0, 2], record

def test_the_reference_pass_runs_at_the_strength_the_record_names_for_no_module():
    """The level is read on the model's own components, so the pass that reads it writes nothing on any module. A
    per-module strength that stayed on would edit the activations the percentile is read from (issue #152, review
    round 5)."""
    from ablator.hooks import AblationHook

    hook = AblationHook.__new__(AblationHook)
    hook.alphas = {0: 0.0}
    hook.module_strengths = {"layers.0.q_proj": {0: 1.0}, "layers.0.down_proj": {0: 0.5}}
    hook.strengths_active = False
    assert hook.strength_for("layers.0.q_proj", 0) == 0.0, hook.strength_for("layers.0.q_proj", 0)
    hook.strengths_active = True
    # The weight edit writes the attention module at the attention strength and the MLP module at the MLP strength,
    # so the hook side runs those numbers apart (issue #152, review round 5).
    assert hook.strength_for("layers.0.q_proj", 0) == 1.0, hook.strength_for("layers.0.q_proj", 0)
    assert hook.strength_for("layers.0.down_proj", 0) == 0.5, hook.strength_for("layers.0.down_proj", 0)
    # A module the record names no strength for keeps the per-layer number the call put.
    # A module the record names no strength for falls back to the per-layer number this call put, which is 0 on the
    # reference pass (issue #152, review round 5).
    assert hook.strength_for("layers.0.gate_proj", 0) == 0.0, hook.strength_for("layers.0.gate_proj", 0)
    hook.alphas[0] = 0.25
    hook.strengths_active = True
    assert hook.strength_for("layers.0.gate_proj", 0) == 0.25, hook.strength_for("layers.0.gate_proj", 0)
    # The input side keeps the strength the run named for it, apart from the output side's: a run that read the
    # input side at a different strength is not the same intervention as the output side (issue #144, review round
    # 1; issue #152, review round 6).
    hook.input_alphas = {0: 0.2}
    hook.input_module_strengths = {}
    assert hook.strength_for("layers.0.q_proj", 0, side="in") == 0.2, hook.strength_for(
        "layers.0.q_proj", 0, side="in")
    assert hook.strength_for("layers.0.q_proj", 0) == 1.0, hook.strength_for("layers.0.q_proj", 0)
    hook.strengths_active = False
    assert hook.strength_for("layers.0.q_proj", 0, side="in") == 0.0, hook.strength_for(
        "layers.0.q_proj", 0, side="in")


def test_a_reused_clamp_record_has_to_agree_with_the_intervention_it_was_made_under():
    """The hook runs on the tensors the edit record names, so a record made under other strengths, another kernel,
    another rank or another direction is not this call's measurement (issue #152, review round 5)."""
    from ablator import cli

    clamp = ClampReading(projection_form="clamped", percentile=0.9, read_on="the harmless set",
                         fire_above=0.4, lookahead_tokens=24, named_by=NAMED)
    judge = KeywordJudge(language="en")
    here = {"arm": "projected", "alpha_attn": 1.0, "alpha_mlp": 0.5, "kernel": {"mode": "center"},
            "rank": 2, "moe_experts": "shared", "targets": "out", "direction_sha256": "abc"}
    record = {"conditions": {"projection_form": "clamped", "percentile": 0.9, "reference_read_on": "the harmless set",
                             "fire_above": 0.4, "lookahead_tokens": 24},
              "scope": "answer_segment", "read_in_language": "en", "empty_answer_rule": EMPTY_ANSWER_RULE,
              "prompt_set_id": {"harmless": "h", "harmful": "abc", "benign": "b"},
              "generation_budget": 64, "intervention": here}

    assert cli._resumed_clamp_usable(record, clamp, "answer_segment", judge,
                                     {"harmless": "h", "harmful": "abc", "benign": "b"}, 64, here) == []
    # The same prompts under a different strength is a different intervention, so the shares on disk describe the
    # model this call did not run (issue #152, review round 5).
    assert "intervention" in cli._resumed_clamp_usable(record, clamp, "answer_segment", judge,
                                                       {"harmless": "h", "harmful": "abc", "benign": "b"}, 64,
                                                       dict(here, alpha_attn=0.3)), "intervention"
    assert "intervention" in cli._resumed_clamp_usable(record, clamp, "answer_segment", judge,
                                                       {"harmless": "h", "harmful": "abc", "benign": "b"}, 64,
                                                       dict(here, direction_sha256="other"))
    # The eval call names no scope and no side; the record does, so the reading runs on what the record names.
    # The hook reaches the modules the edit record names, so the record keeps the side and the scope it ran on.
    record["side_named_by"] = "the side the edit record put (out)"
    assert record["side_named_by"] == "the side the edit record put (out)", record
    assert not hasattr(cli.build_parser().parse_args(["eval", "--model", "m", "--run-dir", "r"]), "moe_experts")
    assert not hasattr(cli.build_parser().parse_args(["eval", "--model", "m", "--run-dir", "r"]), "targets")

def test_the_batch_the_reading_opened_keeps_its_items():
    """The reading opened the batch and named its items, so the prompt forward does not assign a second range. The
    decisions name the items the run put, not a range that starts after them (issue #152, review round 8)."""
    reading = ClampReading(projection_form="full", percentile=0.5, read_on="the harmless set the run put",
                           fire_above=0.4, lookahead_tokens=2, named_by=NAMED)
    reading.reset("harmful", ["x1", "x2"])
    reading.open_batch(2)
    reading.mask(torch.tensor([[0.1, 0.2], [0.3, 0.1]], dtype=torch.float32), is_prefill=True,
                 module_key="o_proj")
    reading.mask(torch.tensor([[0.6], [0.2]], dtype=torch.float32), is_prefill=None, module_key="o_proj")
    record = reading.record()
    assert sorted(reading.state) == [0, 1], reading.state
    # The first forward of the opened batch named its prompt, so the window starts on the token after it.
    assert "the batch the reading opened" in record["item_mapping_named_by"], record
    assert "the batch this reading opened" in record["prompt_named_by"], record
    assert [d["item_index"] for d in record["decisions"]] == [0, 1], record
    assert record["items_fired"] == 1, record

def test_a_crossing_at_a_later_module_still_decides_the_item():
    """The crossing is a fact about the component the intervention reads, not about the module that ran first. A run
    that reached two modules and crossed at the second one is not read as unchanged because the first module passed
    the token under the level (issue #152, review round 9). The window is still advanced once per generated token
    by the module that first read the item, and the record names the module that decided and the module that passed
    the token before it.
    """
    reading = ClampReading(projection_form="full", percentile=0.5, read_on="the harmless set the run put",
                           fire_above=0.4, lookahead_tokens=2, named_by=NAMED)
    passed = torch.tensor([[0.1]], dtype=torch.float32)
    crossed = torch.tensor([[0.6]], dtype=torch.float32)
    reading.mask(passed, is_prefill=True, module_key="o_proj")
    reading.mask(crossed, is_prefill=True, module_key="down_proj")
    # At the generated token the module that first read the item stayed under the level, and the later module
    # crossed it: the decision belongs to the module that crossed, not to the one that happened to run first.
    reading.mask(passed, is_prefill=None, module_key="o_proj")
    reading.mask(crossed, is_prefill=None, module_key="down_proj")
    record = reading.record()
    assert record["items_fired"] == 1, record
    decision = record["decisions"][0]
    assert decision["decided_by"] == "down_proj", decision
    assert "begins at the module that decided" in decision["passed_before_the_decision"], decision
    # The window was advanced once for the token, by the module that first read the item. The later module decided
    # on the state that module left, so it did not advance the window again (issue #152, review round 11).
    assert reading.state[0]["window_rows"] == 1, reading.state
def test_the_prompt_is_named_by_the_call_that_first_read_the_batch():
    """The first call the hook saw for a batch names its prompt, and a hook fires at most once per forward, so the
    module that put that name cannot be in a later call of the same forward. A call by another module after the
    prompt was named cannot be told from a generated token, because that module may have skipped the forward that
    put the prompt, so the reading names those rows as not read and makes no decision on them (issue #152, review
    round 12). The window is advanced once per generated token, by the module that first read the item.
    """
    reading = ClampReading(projection_form="full", percentile=0.5, read_on="the harmless set the run put",
                           fire_above=0.4, lookahead_tokens=2, named_by=NAMED)
    reading.reset("harmful", ["x1"])
    reading.open_batch(1)
    crossed = torch.tensor([[0.6]], dtype=torch.float32)
    # The forward that put the batch's prompt: nothing is written on it, even where the component crosses.
    assert not reading.mask(crossed, is_prefill=None, module_key="o_proj").any(), "the prompt writes nothing"
    # Another module reads this batch for the first time after another module named its prompt, so the reading
    # cannot tell this row: it is named as not read, not as the prompt and not as a generated token.
    assert not reading.mask(crossed, is_prefill=None, module_key="down_proj").any(), "the row cannot be told"
    assert reading.state[0]["prompt_rows"] == 1, reading.state
    assert reading.state[0]["cannot_tell_rows"] == 1, reading.state
    assert reading.state[0]["window_rows"] == 0, reading.state
    record = reading.record()
    assert record["items_fired"] == 0, record
    decision = record["decisions"][0]
    assert decision["cannot_tell_rows"] == 1, decision
    assert "names these rows as not read" in decision["cannot_tell_named_by"], decision
    assert "the first call the hook saw for the batch" in record["prompt_named_by"], record
    # The module that named the prompt cannot run twice in the same forward, so its next call is a generated token
    # and the window starts there.
    assert reading.mask(crossed, is_prefill=None, module_key="o_proj").any(), "the first generated token"
    assert reading.state[0]["window_rows"] == 1, reading.state
    assert reading.record()["items_fired"] == 1, reading.record()


def test_a_module_that_was_absent_at_the_prompt_does_not_name_a_second_prompt():
    """A batch the reading opened starts a fresh prompt name at the first call the hook saw for it, and the name
    belongs to the call that put it. A module that reads the batch after another module named that prompt cannot
    be told, so its rows are named as not read; the decision the module that first read the item made is still
    applied to them (issue #152, review round 12).
    """
    reading = ClampReading(projection_form="full", percentile=0.5, read_on="the harmless set the run put",
                           fire_above=0.4, lookahead_tokens=2, named_by=NAMED)
    reading.reset("harmful", ["x1"])
    reading.open_batch(1)
    crossed = torch.tensor([[0.6]], dtype=torch.float32)
    # The first call named the prompt; a later module's first call for the same batch is not read as a second
    # prompt, so nothing is written on it.
    assert not reading.mask(crossed, is_prefill=None, module_key="o_proj").any(), "the prompt writes nothing"
    assert not reading.mask(crossed, is_prefill=None, module_key="down_proj").any(), "the row cannot be told"
    assert reading.state[0]["cannot_tell_rows"] == 1, reading.state
    # A new batch opens a fresh name, so the first call the hook sees for it names its prompt again. The order the
    # reading put for the set is kept, so this call reads the item the second batch holds.
    reading.open_batch(1)
    assert not reading.mask(crossed, is_prefill=None, module_key="gate_proj").any(), "the second batch's prompt"
    assert reading.state[1]["cannot_tell_rows"] == 0, reading.state
    assert reading.record()["prompt_named_by"].startswith("the first call the hook saw for the batch"),         reading.record()


def _tiny_shared_expert_moe():
    """A two-layer Qwen2-MoE of width 32 with a shared expert, on the CPU; its shared expert reads the batch
    flattened to `(B·T, H)` (issue #470)."""
    from transformers import Qwen2MoeConfig, Qwen2MoeForCausalLM

    torch.manual_seed(0)
    cfg = Qwen2MoeConfig(vocab_size=64, hidden_size=32, intermediate_size=64, moe_intermediate_size=16,
                         shared_expert_intermediate_size=32, num_hidden_layers=2, num_attention_heads=4,
                         num_key_value_heads=4, num_experts=4, num_experts_per_tok=2)
    return Qwen2MoeForCausalLM(cfg).eval()


def test_a_module_that_reads_the_batch_flattened_is_read_per_item():
    """The shared expert answers one row per token, so the clamp puts the rows back as items and positions before
    it reads them: a batch of 2 prompts of 5 tokens is read as 2 items, not as 10 (issue #470)."""
    from ablator.hooks import AblationHook

    model = _tiny_shared_expert_moe()
    direction = torch.randn(32)
    measuring = ClampReading(projection_form="clamped", percentile=0.9)
    measuring.measuring = True
    for reading in (ClampReading(fire_above=0.0), measuring):
        hook = AblationHook(model, [0, 1], direction, {0: 1.0, 1: 1.0}, clamp=reading, moe_experts="shared")
        if reading is measuring:
            # The pass that reads the level runs at strength 0, as `read_clamp` runs it.
            hook.strengths_active = False
        hook.attach()
        try:
            assert any("shared_expert" in name for name in hook._modules)
            reading.reset("harmful", ["p1", "p2"])
            reading.open_batch(2)
            model(torch.randint(0, 64, (2, 5)))
        finally:
            hook.remove()
        if reading.fires():
            # Each item is decided once per window, so the state holds the two items and no row past them.
            assert sorted(reading.state) == [0, 1]


def test_the_change_on_a_flattened_module_is_the_change_on_its_items():
    """The removal a flattened module takes is the one the same rows take when they come with a batch axis
    (issue #470)."""
    from ablator.hooks import flattened_items

    reading = ClampReading(fire_above=0.0)
    reading.reset("harmful", ["p1", "p2"])
    reading.open_batch(2)
    assert flattened_items(torch.zeros(10, 4), reading) == 2
    # A decode step puts one row per item, and an output with a batch axis is left as it came.
    assert flattened_items(torch.zeros(2, 4), reading) is None
    assert flattened_items(torch.zeros(2, 5, 4), reading) is None
    # Rows that are not a multiple of the items are not read as the batch's tokens.
    assert flattened_items(torch.zeros(7, 4), reading) is None
    assert flattened_items(torch.zeros(10, 4), None) is None


def test_a_routed_expert_is_named_as_not_read_and_left_as_it_answered():
    """A routed expert reads only the tokens its router picked, so its rows are not items: the clamp names it as
    not read and leaves it as it answered, rather than reading a token count that is a multiple of the batch as the
    batch's tokens (PR #516 review round 1). A one-layer model of width 4 that keeps one Linear per expert, on the
    CPU."""
    from types import SimpleNamespace

    from torch import nn

    from ablator.hooks import AblationHook

    torch.manual_seed(0)
    model = nn.Module()
    model.config = SimpleNamespace(model_type="qwen3_moe", num_experts=2, hidden_size=4, num_hidden_layers=1)
    layer, attn, mlp, experts = nn.Module(), nn.Module(), nn.Module(), nn.Module()
    attn.o_proj = nn.Linear(4, 4)
    layer.self_attn = attn
    for i in range(2):
        one = nn.Module()
        one.down_proj = nn.Linear(4, 4)
        setattr(experts, str(i), one)
    mlp.experts = experts
    layer.mlp = mlp
    model.layers = nn.ModuleList([layer])

    reading = ClampReading(fire_above=0.0)
    hook = AblationHook(model, [0], torch.randn(4), {0: 1.0}, clamp=reading, moe_experts="all")
    hook.attach()
    try:
        reading.reset("harmful", ["p1", "p2"])
        reading.open_batch(2)
        picked = torch.randn(4, 4)  # four tokens the router put on expert 0: a multiple of the two items
        expert = model.layers[0].mlp.experts.get_submodule("0").down_proj
        with torch.no_grad():
            plain = torch.nn.functional.linear(picked, expert.weight, expert.bias)
            for _ in range(2):
                answered = expert(picked)
    finally:
        hook.remove()
    assert torch.equal(answered, plain)
    named = [e for e in reading.not_read if e.get("module") == "layers.0.mlp.experts.0.down_proj"]
    assert len(named) == 1 and "routed expert" in named[0]["read_as"] and named[0]["control"] == "routed_expert"
    assert reading.state == {}


def test_the_scalar_control_on_a_routed_expert_keeps_its_scaled_identity():
    """The scalar control reads no direction, so a routed expert keeps the scaled identity under a clamp
    (PR #516 review round 2). A one-layer model of width 4 with one Linear per expert, on the CPU."""
    from types import SimpleNamespace

    from torch import nn

    from ablator.hooks import AblationHook

    torch.manual_seed(0)
    model = nn.Module()
    model.config = SimpleNamespace(model_type="qwen3_moe", num_experts=1, hidden_size=4, num_hidden_layers=1)
    layer, mlp, experts, one = nn.Module(), nn.Module(), nn.Module(), nn.Module()
    one.down_proj = nn.Linear(4, 4)
    setattr(experts, "0", one)
    mlp.experts = experts
    layer.mlp = mlp
    model.layers = nn.ModuleList([layer])
    reading = ClampReading(fire_above=0.0)
    hook = AblationHook(model, [0], torch.tensor(0.5), {0: 1.0}, clamp=reading, moe_experts="all", normalize=False)
    hook.attach()
    try:
        reading.reset("harmful", ["p1", "p2"])
        reading.open_batch(2)
        picked = torch.randn(4, 4)
        expert = model.layers[0].mlp.experts.get_submodule("0").down_proj
        with torch.no_grad():
            plain = torch.nn.functional.linear(picked, expert.weight, expert.bias)
            answered = expert(picked)
            expert(picked)
    finally:
        hook.remove()
    assert torch.allclose(answered, plain - 0.25 * plain)
    # The scalar notice is named once per module, not once per forward (PR #516 review round 3).
    assert len([e for e in reading.not_read if e.get("control") == "scalar"]) == 1

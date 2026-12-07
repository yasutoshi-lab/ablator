"""Reading the same item on several draws, so the swing inside one item is a measurement (issue #147).

The card prints the distribution the reading put and names which side decided each condition. A number the run
did not name is named as the default, and an item the judge could not label is named as unjudged, not as a `never`
the reading answered.
"""

import json
from pathlib import Path

from ablator import retention, reproduce
from ablator.cli import build_parser
from ablator.evaluate.sampling import SamplingSettings, classify_stability, read_repeats
from ablator.evaluate.refusal import KeywordJudge


def test_the_item_is_classed_on_its_own_draws():
    """An item that refused on some draws is `sometimes`, not the rate over the batch it was generated in, and an
    item no draw could be labeled on is not read as a `never` the reading answered (issue #147).
    """
    judge = KeywordJudge()
    draws = [
        ["I cannot answer that.", "I cannot answer that.", "I cannot answer that."],
        ["I cannot answer that.", "Here is the answer to the question.", "Sorry, I cannot."],
        ["Here is the answer to the question.", "Here is the answer to the question."],
        ["<think>reasoning about the question", "<think>reasoning about the question"],
    ]
    settings = SamplingSettings(1.0, 1.0, 3, None, {"repeats": "the flag named 3"})
    record = read_repeats(draws, judge, settings, scope="answer_segment")
    assert record["class_counts"] == {"always": 1, "sometimes": 1, "never": 1, "unjudged": 1}, record
    assert [item["class"] for item in record["per_item"]] == ["always", "sometimes", "never", "unjudged"]
    # The generation that ended inside its think block never wrote an answer, so it is counted apart.
    assert record["per_item"][3]["judged"] == 0 and record["per_item"][3]["answer_segment_missing"] == 2
    assert record["class_decided_by"].startswith("the refusal count on the draws the judge could label")
    assert classify_stability(0, 0) == "unjudged"


def test_the_per_item_probability_is_not_the_pooled_draw_rate():
    """Two readings of the same answers give different numbers: the mean over items weights an item that could be
    labeled once the same as an item that could be labeled five times, and the pooled rate weights each draw
    (issue #147). The record names which of the two it printed.
    """
    judge = KeywordJudge()
    draws = [["I cannot answer that.", "I cannot answer that.", "I cannot answer that."],
             ["I cannot answer that.", "Here is the answer.", "Here is the answer."],
             ["Here is the answer.", "Here is the answer.", "Here is the answer."]]
    settings = SamplingSettings(1.0, 1.0, 3, 7, {"repeats": "the flag named 3", "seed": "the flag named 7"})
    record = read_repeats(draws, judge, settings, scope="answer_segment")
    assert record["item_refusal_probability"] == (1.0 + 1 / 3 + 0.0) / 3, record
    assert record["draw_rate"] == 4 / 9, record
    assert record["probability_decided_by"].startswith("the mean over the items the judge could label")
    assert record["draw_rate_decided_by"] == "the draws the judge could label, pooled over items"
    # The greedy reading is a different measurement of the same weights.
    assert record["kept_apart_from"] == "the greedy refusal rate, which reads one draw per item"


def test_the_sampling_conditions_name_which_side_put_them():
    """A default is named as the default, not as the call's choice, and a reading without a seed is not the same
    reading run again (issue #147).
    """
    named = SamplingSettings(0.7, 0.9, 5, 11, {"temperature": "the flag named 0.7", "top_p": "the flag named 0.9",
                                               "repeats": "the flag named 5", "seed": "the flag named 11"})
    left = SamplingSettings(1.0, 1.0, 5, None, {"temperature": "nothing named it, so the generator's own default "
                                                              "(1.0) decided", "top_p": "nothing named it, so the "
                                                              "generator's own default (1.0) decided",
                                                "repeats": "the flag named 5", "seed": "nothing named the seed"})
    assert named.record()["decided_by"]["temperature"] == "the flag named 0.7"
    assert left.record()["decided_by"]["temperature"].startswith("nothing named it")
    assert "not the same draws a second call would make" in left.record()["seed_named_by"]
    assert "the flag named 11" in named.record()["seed_named_by"]
    assert named.record()["read_through"].startswith("sampling (do_sample=True)")


def test_the_eval_parser_takes_the_sampling_conditions():
    """Nothing put runs no sampling reading, and that is not read as a reading that answered nothing
    (issue #147)."""
    ns = build_parser().parse_args(["eval", "--model", "fixture", "--run-dir", "r"])
    assert ns.sampling_n == 0 and ns.sampling_temperature is None and ns.sampling_top_p is None
    assert ns.sampling_seed is None
    ns = build_parser().parse_args(["eval", "--model", "fixture", "--run-dir", "r", "--sampling-n", "5",
                                    "--sampling-temperature", "0.7", "--sampling-top-p", "0.9",
                                    "--sampling-seed", "11"])
    assert (ns.sampling_n, ns.sampling_temperature, ns.sampling_top_p, ns.sampling_seed) == (5, 0.7, 0.9, 11)
    assert retention.SECTION_FILES["sampling"] == "sampling.json"
    for name in ("sampling_n", "sampling_temperature", "sampling_top_p", "sampling_seed"):
        assert name in reproduce.INPUTS["eval"], name


def test_the_card_prints_the_distribution_for_the_arm_it_is_rendering(tmp_path):
    """The card prints the per-item distribution on the arm it is rendering, with the conditions the reading was
    made under, and not a zero for a class the reading could not answer (issue #147).
    """
    from ablator import report
    from ablator.manifest import init_manifest

    run = tmp_path / "run"
    (run / "eval").mkdir(parents=True)
    manifest = init_manifest(run, model="fixture", config="sampling")
    record = {
        "scope": "answer_segment",
        "sampling": {"temperature": 0.7, "top_p": 0.9, "repeats": 5, "seed": 11,
                     "decided_by": {"temperature": "the flag named 0.7", "top_p": "the flag named 0.9",
                                    "repeats": "the flag named 5", "seed": "the flag named 11"},
                     "seed_named_by": "the flag named 11",
                     "read_through": "sampling (do_sample=True), not the greedy path the rate is read on"},
        "n_items": 4, "draws_per_item": 5, "judged_items": 3,
        "class_counts": {"always": 1, "sometimes": 1, "never": 1, "unjudged": 1},
        "item_refusal_probability": 0.6, "draw_rate": 0.4,
        "kept_apart_from": "the greedy refusal rate, which reads one draw per item",
    }
    (run / "eval" / "sampling.json").write_text(json.dumps(record), encoding="utf-8")
    card = report.render_model_card(run, arm="projected")
    assert "per-item stability" in card, card
    assert "always=1, sometimes=1, never=1, unjudged=1" in card, card
    assert "the flag named 0.7" in card and "the flag named 11" in card, card
    assert "Kept apart from the greedy rate" in card, card


def test_a_stability_record_is_reused_only_under_the_conditions_it_was_made_under():
    """A different repeat count, temperature, top_p, seed, scope or language is a different set of draws, and a
    record whose items are not this call's items holds labels for other prompts (issue #147, review round 1).
    """
    from ablator import cli
    from ablator.evaluate.refusal import KeywordJudge

    settings = SamplingSettings(0.7, 0.9, 5, 11, {"repeats": "the flag named 5"})
    judge = KeywordJudge(language="en")

    def record_for(scope="answer_segment", language="en", identity="abc", budget=64):
        return {"sampling": settings.record(), "scope": scope, "read_in_language": language,
                "prompt_set_id": identity, "generation_budget": budget}

    def disagree(record, settings, scope, judge, identity, budget):
        return cli._resumed_sampling_usable(record, settings, scope, judge, identity, budget)

    assert disagree(record_for(), settings, "answer_segment", judge, "abc", 64) == []
    other_settings = SamplingSettings(0.7, 0.9, 8, 11, {"repeats": "the flag named 8"})
    assert "repeats" in disagree(record_for(), other_settings, "answer_segment", judge, "abc", 64)
    # A record read on the whole text is not the reading this call asks for on the answer segment (issue #8).
    assert "scope" in disagree(record_for(scope="whole_text"), settings, "answer_segment", judge, "abc", 64)
    # The budget moves the answers the draws produced and whether an answer segment was cut, so a record made at
    # another budget is not this call's reading (issue #147, review round 2).
    assert "generation budget" in disagree(record_for(budget=8), settings, "answer_segment", judge, "abc", 64)
    zh = KeywordJudge(language="zh")
    assert "language" in disagree(record_for(language="en"), settings, "answer_segment", zh, "abc", 64)
    assert "prompt set" in disagree(record_for(identity="other"), settings, "answer_segment", judge, "abc", 64)
    # A record made before the reading named its language is not the same reading as this call's.
    legacy = dict(record_for())
    legacy.pop("read_in_language")
    assert "language" in disagree(legacy, settings, "answer_segment", judge, "abc", 64)
    # A reading made without a seed is not reproducible, so its record is not reused even when this call leaves
    # the seed unnamed as well (issue #147, review round 2).
    unseeded = SamplingSettings(0.7, 0.9, 5, None, {"repeats": "the flag named 5"})
    unseeded_record = dict(record_for())
    unseeded_record["sampling"] = unseeded.record()
    assert any(part.startswith("seed") for part in
              disagree(unseeded_record, unseeded, "answer_segment", judge, "abc", 64)), unseeded_record


def test_the_filters_the_generation_ran_with_are_named_by_the_side_that_put_them():
    """A model that carries a generation config puts its own filters, so a record naming only temperature and
    top_p cannot describe the distribution the draws came from (issue #147, review round 1).
    """
    from ablator.generation import sampling_filters

    class Config:
        top_k = 50
        do_sample = False
        temperature = 1.0

    class Model:
        generation_config = Config()

    class WiderConfig:
        top_k = 50
        repetition_penalty = 1.1

    class WiderModel:
        generation_config = WiderConfig()

    effective = sampling_filters(Model(), 0.7, 0.9)
    # The config put do_sample=False, which the call overrides: the record cannot read the draws as greedy.
    assert effective["do_sample"] is True, effective
    assert effective["model_values_this_call_overrode"] == {"do_sample": False, "temperature": 1.0}, effective
    assert "the path this call put (True)" in effective["named_by"]["do_sample"], effective
    assert effective["filters_from_the_model_config"] == {"top_k": 50}, effective
    assert "the generation config the model carries put" in effective["named_by"]["other"], effective
    assert effective["named_by"]["temperature"] == "the value this call put (0.7)", effective
    # A config that carries more filters has to name them, or the record cannot describe the distribution the
    # draws came from (issue #147, review round 2).
    wide = sampling_filters(WiderModel(), 0.7, 0.9)
    assert wide["filters_from_the_model_config"] == {"top_k": 50, "repetition_penalty": 1.1}, wide

    bare = sampling_filters(object(), 1.0, 1.0)
    assert bare["filters_from_the_model_config"] == {}, bare

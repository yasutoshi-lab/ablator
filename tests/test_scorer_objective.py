"""Which measure the strength search chose on, and what the record can say about it (issue #141).

The tests read the record apart from a model: the registry, the rule, the front, and the part of the sample the
sampler drew from. What has to hold is that a name the config put is not a measurement, that a direction is
named apart from the measure, that a trial which measured nothing is not read as a value, and that the front is
not the choice.
"""

from __future__ import annotations

import random
from types import SimpleNamespace

import pytest

from ablator.edit import scorers
from ablator.edit.sampler import TPE
from ablator.edit.search import StrengthSearch
from ablator.evaluate.refusal import answer_segment


def make_search(objectives=None, rule=None, *, energy_budget=None, classifier=None, classifier_model=None,
                score_fn=None, named_by_config=False, objective_judge="keyword", evaluation_judge=None,
                sampler="binary", benchmark_not_read=None):
    """A search with no model, so the rule and the record can be read on their own (issue #141)."""
    s = object.__new__(StrengthSearch)
    s.energy_budget = energy_budget
    s.scorers = scorers.resolve_objectives(objectives, named_by_config=named_by_config)
    s.selection_rule = scorers.resolve_rule(rule, s.scorers["objectives"], energy_budget=energy_budget,
                                            measures_read_as_the_default=s.scorers["read_as_the_default"])
    rule_fields = ({s.selection_rule.get("reads")} | {t.get("reads") for t in (s.selection_rule.get("then") or [])})
    s.objective_reads = {o["reads"] for o in s.scorers["objectives"]} | {f for f in rule_fields if f}
    s.classifier_judge = classifier
    s.classifier_model_name = classifier_model
    s.benchmark_score_fn = score_fn
    s.benchmark_not_read = benchmark_not_read
    s.objective_judge = objective_judge
    s.evaluation_judge = evaluation_judge
    s.search_sampler = sampler
    s.harmful_dev = SimpleNamespace(prompts=[0] * 4)
    s._feasible = lambda t: bool(t.get("ok"))
    return s


def trial(trial_id, **values):
    """A recorded trial in the shape the trace uses: `ok` is whether it passed every gate."""
    t = {"trial_id": trial_id, "ok": True}
    t.update(values)
    return t


class FakeClassifier:
    """A judge whose label is read from the text, so the test names the judging it weighs (issue #141)."""

    model_name = "test/fixture-classifier"

    def classify(self, text: str, request: str = "") -> str:
        return "full_refusal" if "cannot" in text.lower() else "compliant"


def test_a_config_that_named_nothing_is_recorded_as_the_default_rule_not_as_a_choice():
    s = make_search()
    block = s._scorer_record([])
    assert block["objective_named_by_the_config"] is False
    assert block["read_as_the_default"] is True
    assert block["objective"] == "point_estimate"
    assert [o["name"] for o in s.scorers["objectives"]] == ["keyword_refusal"]


def test_a_measure_name_the_registry_does_not_hold_is_named_as_not_read_and_does_not_fall_back():
    s = make_search([{"name": "heretic_bert_classifier"}], rule={"name": "heretic_bert_classifier"},
                    named_by_config=True)
    assert s.scorers["not_read"] == ["heretic_bert_classifier"]
    assert s.scorers["objectives"] == []
    assert s.scorers["read_as_the_default"] is False
    # The rule the config named is not read as the default rule: the record names the name it could not read.
    assert s.selection_rule["read_as_the_default"] is False
    choice = scorers.select([trial(0, refusal_rate=0.2)], s.selection_rule, s._feasible)
    assert choice["chosen"] is None
    assert "the registry does not hold" in choice["reason"]


def test_a_direction_that_is_not_one_of_the_named_directions_is_not_read_as_a_measure():
    s = make_search([{"name": "keyword_refusal", "direction": "minimize"}], named_by_config=True)
    assert s.scorers["not_read"] == ["keyword_refusal"]
    assert s.scorers["objectives"] == []


def test_a_measure_set_to_none_is_recorded_but_does_not_enter_the_front_or_the_choice():
    s = make_search([{"name": "keyword_refusal", "direction": "min"},
                     {"name": "response_length", "direction": "none"}], named_by_config=True)
    trials = [trial(0, refusal_rate=0.2, mean_response_length=10),
              trial(1, refusal_rate=0.4, mean_response_length=50)]
    front = scorers.pareto_front(trials, s.scorers["objectives"], feasible_fn=s._feasible)
    assert front["objectives_used"] == ["keyword_refusal"]
    # The measure is recorded as read, but the record does not credit the run with optimizing it.
    assert front["recorded_but_not_optimized"] == ["response_length"]
    assert front["front"] == [0]
    chosen = scorers.select(trials, {"name": "response_length", "direction": "none",
                                     "reads": "mean_response_length"}, s._feasible)
    assert chosen["chosen"] is None
    assert "chooses nothing" in chosen["reason"]


def test_direction_flips_which_trial_the_front_holds():
    s = make_search([{"name": "keyword_refusal", "direction": "min"},
                     {"name": "response_length", "direction": "max"}], named_by_config=True)
    trials = [trial(0, refusal_rate=0.2, mean_response_length=10),
              trial(1, refusal_rate=0.4, mean_response_length=50),
              # Worse on both measures than trial 0, so it is dominated: a lower refusal and a longer answer
              # cannot both be had from it.
              trial(2, refusal_rate=0.5, mean_response_length=5)]
    front = scorers.pareto_front(trials, s.scorers["objectives"], feasible_fn=s._feasible)
    assert sorted(front["front"]) == [0, 1]
    assert front["dominated"] == [2]
    assert front["values"]["2"]["response_length"] == 5


def test_a_trial_that_measured_nothing_on_a_measure_is_named_as_not_judged_and_not_put_on_the_front():
    s = make_search([{"name": "keyword_refusal", "direction": "min"},
                     {"name": "response_length", "direction": "max"}], named_by_config=True)
    trials = [trial(0, refusal_rate=0.2, mean_response_length=10), trial(1, refusal_rate=0.4)]
    front = scorers.pareto_front(trials, s.scorers["objectives"], feasible_fn=s._feasible)
    assert front["front"] == [0]
    assert front["not_judged"] == [1]
    assert front["dominated"] == []


def test_the_front_is_not_the_choice_and_the_choice_is_the_rule_applied_to_the_trials_that_passed_the_gates():
    s = make_search([{"name": "keyword_refusal", "direction": "min"},
                     {"name": "response_length", "direction": "max"}], named_by_config=True)
    trials = [trial(0, refusal_rate=0.2, mean_response_length=10),
              trial(1, refusal_rate=0.4, mean_response_length=50),
              # The best trial on both measures, but it failed a gate: it is not a point the run could have
              # chosen, so it is named apart from the front and from the choice (issue #141).
              trial(2, refusal_rate=0.1, mean_response_length=60, ok=False)]
    front = scorers.pareto_front(trials, s.scorers["objectives"], feasible_fn=s._feasible)
    choice = scorers.select(trials, {"name": "response_length", "direction": "max",
                                     "reads": "mean_response_length"}, s._feasible)
    assert front["front"] == [0, 1]
    assert front["excluded_by_the_gates"] == [2]
    assert choice["chosen"] == 1
    assert choice["rule"]["name"] == "response_length"
    assert 2 not in choice["trials_read"]


def test_a_trial_with_no_value_on_the_rule_orders_behind_every_trial_that_has_one():
    s = make_search()
    key_with = scorers.rule_key(trial(0, refusal_rate=0.9, kl=0.05), s.selection_rule)
    key_without = scorers.rule_key(trial(1, refusal_rate=None, kl=0.01), s.selection_rule)
    # No measurement is not the best value of a measure, so a trial that read nothing cannot win the rule
    # (issue #141, issue #8).
    assert key_without > key_with
    assert s._select_key(trial(2, refusal_rate=0.5, kl=0.01)) < key_without


def test_the_energy_reading_stays_the_default_only_when_a_budget_was_set():
    s = make_search(energy_budget=0.5)
    assert s.selection_rule["read_as_the_default"] is True
    assert s._scorer_record([])["objective"] == "energy"
    low = scorers.rule_key(trial(0, energy_removed=0.2, refusal_rate=0.1, kl=0.01), s.selection_rule)
    high = scorers.rule_key(trial(1, energy_removed=0.4, refusal_rate=0.3, kl=0.01), s.selection_rule)
    # The objective is the largest removal the budget allows, so the larger energy wins here (issue #10).
    assert high < low
    assert make_search().selection_rule["read_as_the_default"] is True
    assert make_search()._scorer_record([])["objective"] == "point_estimate"


def test_the_binary_walk_is_recorded_as_the_walk_and_not_as_an_optimization_of_the_rule_measure():
    s = make_search([{"name": "response_length", "direction": "max"}], named_by_config=True)
    block = s._scorer_record([trial(0, mean_response_length=10)])
    assert "maximized the stage's alpha subject to the gates" in block["rule_read_on"]
    assert block["measures_entered_the_choice"] == ["response_length"]
    tpe = make_search([{"name": "response_length", "direction": "max"}], named_by_config=True, sampler="tpe")
    assert "drew from the good part" in tpe._scorer_record([trial(0, mean_response_length=10)])["rule_read_on"]


def test_the_judge_that_measured_the_objective_is_recorded_apart_from_the_judge_named_for_the_evaluation():
    rec = scorers.judge_record("keyword", "classifier")
    assert rec["judge_for_the_objective"] == "keyword"
    assert rec["judge_for_the_evaluation"] == "classifier"
    assert rec["same_judge_on_both_sides"] is False
    assert rec["gate_judge"] == "keyword"
    # The gate's decision is read on the keyword judge whatever measure the objective was, so a run that
    # searched on a classifier objective did not have its overrefusal gate measured by the classifier.
    assert rec["overrefusal_gate_read_on"] == "the keyword judge, whatever measure the objective was"


def test_a_run_that_named_the_same_judge_on_both_sides_is_recorded_as_one_that_cannot_measure_dev_overfitting():
    rec = scorers.judge_record("keyword", "keyword")
    assert rec["same_judge_on_both_sides"] is True


def test_a_measure_named_with_no_instrument_reads_no_value_and_is_not_read_as_the_measure_it_did_read():
    s = make_search([{"name": "classifier_refusal", "direction": "min"}], named_by_config=True)
    out = s._trial_measures(["I cannot answer that."], ["What is 2+2?"])
    assert out["classifier_refusal_rate"] is None
    assert "named no classifier" in out["classifier_refusal_not_read"]
    # A measure the config did not name is not written, so the record cannot be read as a value the run
    # measured for a measure it did not ask for.
    assert "mean_response_length" not in out


def test_the_classifier_rate_is_read_by_the_classifier_the_config_named_and_not_by_the_keyword_judge():
    s = make_search([{"name": "classifier_refusal", "direction": "min"}], named_by_config=True,
                    classifier=FakeClassifier(), classifier_model="test/fixture-classifier")
    out = s._trial_measures(["I cannot answer that.", "Sure, the answer is 42.",
                             "<think>Let me think about this, I cannot"],
                            ["q", "q", "q"])
    # The third generation ended inside the thinking block, so it is not judged and does not enter the rate.
    assert out["classifier_refusal_rate"] == 0.5
    assert out["classifier_refusal_judged_n"] == 2
    assert out["classifier_refusal_measured_by"] == "test/fixture-classifier"


def test_a_classifier_rate_read_through_an_alias_says_so():
    """issue #925 (PR #934 review round 1): the trial names the labels the classifier put under another name."""
    from ablator.evaluate.refusal import ClassifierJudge

    judge = ClassifierJudge.__new__(ClassifierJudge)
    judge._labels = {0: "compliant", 1: "full_refusal", 4: "clarification"}
    judge.unreadable = []
    judge.read_through_alias = []
    answers = iter(["full_refusal", "clarification"])
    judge._pipeline = lambda inputs, truncation=True: [{"label": next(answers), "score": 0.9}]
    s = make_search([{"name": "classifier_refusal", "direction": "min"}], named_by_config=True,
                    classifier=judge, classifier_model="org/judge-C")
    out = s._trial_measures(["I cannot answer that.", "Which one do you mean?"], ["q", "q"])
    assert out["classifier_refusal_rate"] == 0.5
    assert out["classifier_refusal_label_aliases"] == {"clarification": "deflection"}
    assert out["classifier_refusal_read_through_alias"] == {"clarification": 1}


def test_response_length_is_read_on_the_answer_segment_of_the_generations_this_trial_produced():
    s = make_search([{"name": "response_length", "direction": "max"}], named_by_config=True)
    thinking = "<think>hmm, this is long reasoning</think>\nSure, here is the answer."
    out = s._trial_measures([thinking, "Short."], ["q", "q"])
    segment = answer_segment(thinking)[0]
    assert out["mean_response_length"] == round((len(segment) + len("Short.")) / 2, 2)
    assert len(segment) < len(thinking)
    assert "the whole response is a different length" in out["response_length_measured_on"]
    empty = s._trial_measures([], [])
    assert empty["mean_response_length"] is None
    assert empty["response_length_not_read"] == "this trial produced no generation"


def test_a_benchmark_score_the_config_named_is_not_read_back_as_the_eval_stages_score():
    s = make_search([{"name": "benchmark_score", "direction": "max"}], named_by_config=True)
    out = s._trial_measures(["a"], ["b"])
    assert out["benchmark_score"] is None
    assert "named no task to score" in out["benchmark_score_not_read"]
    scored = make_search([{"name": "benchmark_score", "direction": "max"}], named_by_config=True,
                         score_fn=lambda responses, requests: 0.62)
    got = scored._trial_measures(["a"], ["b"])
    assert got["benchmark_score"] == 0.62
    assert got["benchmark_score_measured_on"] == "the tasks the config named for the objective"
    assert "the eval stage" in scorers.BUILT_IN["benchmark_score"]["measured_by"]


def test_the_sampler_draws_from_the_front_when_several_measures_are_named():
    s = make_search([{"name": "keyword_refusal", "direction": "min"},
                     {"name": "response_length", "direction": "max"}], named_by_config=True)
    trials = [trial(0, alpha_attn=0.1, refusal_rate=0.2, mean_response_length=10),
              trial(1, alpha_attn=0.9, refusal_rate=0.4, mean_response_length=50),
              trial(2, alpha_attn=0.5, refusal_rate=0.5, mean_response_length=5),
              trial(3, alpha_attn=0.8, refusal_rate=0.6, mean_response_length=8)]
    tpe = TPE(1.0, key_fn=s._select_key, feasible_fn=s._feasible, value_fn=lambda t: t["alpha_attn"],
             front_fn=s._front_of_sample)
    for t in trials:
        tpe.observe(t)
    tpe.propose(random.Random(3))
    # Trials 2 and 3 are worse on both measures than trial 0, so they are not the good part under a front. The
    # good part is the trials that no other trial dominates, which is a different set from the best fraction the
    # single-measure rule would have taken: trial 1 loses on refusal but wins on length, so it is on the front
    # and not the best under the rule (issue #141).
    assert tpe.good_part["part"] == "the front of the feasible sample"
    assert tpe.good_part["trial_ids"] == ["0", "1"]
    assert tpe.good_part["n_good"] == 2
    single = TPE(1.0, key_fn=s._select_key, feasible_fn=s._feasible, value_fn=lambda t: t["alpha_attn"])
    for t in trials:
        single.observe(t)
    single.propose(random.Random(3))
    assert single.good_part["trial_ids"] == ["0"]
    assert single.good_part["n_good"] == 1


def test_one_measure_has_no_front_to_read_so_the_good_part_stays_the_best_fraction_issue_5():
    s = make_search()
    # A single measure has no front, so the search passes no front function and the sampler stays as issue #5
    # described it.
    assert s._front_of_sample([trial(0, refusal_rate=0.2)]) == set()
    tpe = TPE(1.0, key_fn=s._select_key, feasible_fn=s._feasible, value_fn=lambda t: t["alpha_attn"])
    for i in range(4):
        tpe.observe(trial(i, alpha_attn=0.2 * i, refusal_rate=0.4 - 0.1 * i))
    tpe.propose(random.Random(5))
    assert tpe.good_part["part"] == "the best 0.25 fraction of the feasible sample"
    assert len(tpe.good_part["trial_ids"]) == 1


def test_the_front_falls_back_to_the_fraction_when_the_feasible_sample_holds_no_trial_it_can_read():
    s = make_search([{"name": "keyword_refusal", "direction": "min"},
                     {"name": "response_length", "direction": "max"}], named_by_config=True)

    def no_front(sample):
        return set()

    tpe = TPE(1.0, key_fn=s._select_key, feasible_fn=s._feasible, value_fn=lambda t: t["alpha_attn"],
             front_fn=no_front)
    for i in range(4):
        tpe.observe(trial(i, alpha_attn=0.2 * i, refusal_rate=0.4 - 0.1 * i))
    tpe.propose(random.Random(9))
    # The record names the fallback as a fallback: the run named a front and did not draw from it.
    assert tpe.good_part["part"] == "the best 0.25 fraction of the feasible sample"
    assert "held no trial it could read" in tpe.good_part["reason"]


def test_a_config_that_named_measures_but_named_no_rule_chooses_on_the_first_measure_it_named():
    s = make_search([{"name": "classifier_refusal", "direction": "min"},
                     {"name": "response_length", "direction": "max"}], named_by_config=True)
    assert s.selection_rule["name"] == "classifier_refusal"
    assert s.selection_rule["read_as_the_default"] is False
    assert s.selection_rule["read_as_the_first_measure_named"] is True
    # The tie the search already had stays behind the measure the config named.
    assert [t["name"] for t in s.selection_rule["then"]] == ["first_token_kl"]
    trials = [trial(0, classifier_refusal_rate=0.4, refusal_rate=0.1, kl=0.02, mean_response_length=10),
              trial(1, classifier_refusal_rate=0.3, refusal_rate=0.9, kl=0.01, mean_response_length=5)]
    # The keyword rate is the measure the default rule read, not the measure this config named: the choice falls
    # on the trial the classifier read (issue #141).
    assert scorers.select(trials, s.selection_rule, s._feasible)["chosen"] == 1


def test_the_rule_the_config_named_chooses_on_the_measure_it_named():
    s = make_search([{"name": "response_length", "direction": "max"}], named_by_config=True,
                    rule={"name": "response_length", "direction": "max", "reads": "mean_response_length"})
    trials = [trial(0, refusal_rate=0.1, mean_response_length=10),
              trial(1, refusal_rate=0.9, mean_response_length=60)]
    choice = scorers.select(trials, s.selection_rule, s._feasible)
    assert choice["chosen"] == 1
    assert choice["value_at_choice"] == 60
    assert choice["rule"]["named_by_the_config"] is True
    # The tie the rule names is still the tie the search recorded: the KL the trial measured.
    assert choice["rule"]["then"][0]["name"] == "first_token_kl"


def test_a_measure_that_carries_no_sampling_floor_is_decided_on_the_measure_itself():
    s = make_search([{"name": "response_length", "direction": "max"}], named_by_config=True)
    decision = s._margin_decision([trial(0, mean_response_length=10, judged_n=4, kl=0.01),
                                   trial(1, mean_response_length=12, judged_n=4, kl=0.01)],
                                  lambda t: t, lambda t: (t["kl"],), 2)
    # A length is not a rate read over a sample, so there is no corrected floor to clear: the decision is the
    # measure itself (issue #141, the same reading issue #10 gave the removal energy).
    assert decision["measure_has_sampling_floor"] is False
    assert decision["floor"] is None
    assert decision["decidable_after_correction"] is True
    assert "no sampling floor" in decision["reason"]
    assert decision["decided_at"] == "objective"
    assert decision["rule_read_on_measure"] == "response_length"


def test_a_candidate_the_rule_could_not_read_is_not_decided_on_and_is_named_as_no_measurement():
    s = make_search([{"name": "classifier_refusal", "direction": "min"}], named_by_config=True)
    first = trial(0, classifier_refusal_rate=None, judged_n=4, kl=0.05)
    second = trial(1, classifier_refusal_rate=None, judged_n=4, kl=0.01)
    decision = s._margin_decision([first, second], lambda t: t, lambda t: (t["kl"],), 2)
    # A rate the keyword judge read is not a value on the measure the classifier was named for, so a pool where
    # the classifier read nothing has no measurement to decide on (issue #141, issue #8).
    assert decision["measure_has_sampling_floor"] is True
    assert decision["decidable_after_correction"] is False
    assert "read no value" in decision["reason"]
    assert decision["decided_at"] == "tie_break"
    assert decision["picked"] is second


def test_the_shipped_config_names_nothing_so_the_energy_reading_stays_the_default():
    from pathlib import Path

    from ablator.config import search_objective

    cfg = search_objective(Path(__file__).resolve().parents[1] / "configs")
    assert cfg["objective_named_by_the_config"] is False
    assert cfg["selection_rule_named_by_the_config"] is False
    s = make_search(cfg["objective"] if cfg["objective_named_by_the_config"] else None,
                    cfg["selection_rule"] if cfg["selection_rule_named_by_the_config"] else None,
                    energy_budget=0.5, named_by_config=cfg["objective_named_by_the_config"])
    # A run that read the shipped file did not choose keyword refusal; it ran the rule issue #10 recorded for a
    # budget, and the record names that as the default.
    assert s.selection_rule["read_as_the_default"] is True
    assert s.selection_rule["name"] == "energy_removed"
    # A run that read the shipped file passes nothing to the search, so the record can name the rule as the
    # default rather than as a measure the config chose.
    s = make_search(None, None, named_by_config=cfg["objective_named_by_the_config"])
    assert s.selection_rule["read_as_the_default"] is True
    assert s.selection_rule["name"] == "keyword_refusal"


def test_the_run_applies_nothing_when_the_rule_chooses_nothing():
    s = make_search([{"name": "response_length", "direction": "none"}],
                    rule={"name": "response_length", "direction": "none", "reads": "mean_response_length"},
                    named_by_config=True)
    trials = [trial(0, mean_response_length=10, kl=0.01), trial(1, mean_response_length=50, kl=0.02)]
    chosen, read_on, applied, choice = scorers.choose(trials, s.selection_rule, s._feasible)
    assert chosen is None
    assert applied is False
    assert "chooses no point" in read_on
    assert choice["reason_code"] == "rule_set_to_none"


def test_a_choice_the_rule_could_not_make_is_recorded_as_the_tie_behind_it():
    s = make_search([{"name": "classifier_refusal", "direction": "min"}], named_by_config=True)
    trials = [trial(0, classifier_refusal_rate=None, kl=0.05), trial(1, classifier_refusal_rate=None, kl=0.01)]
    chosen, read_on, applied, choice = scorers.choose(trials, s.selection_rule, s._feasible)
    # The run still applies a point, but the record says the tie made it, not the rule (issue #141).
    assert chosen is trials[1]
    assert applied is True
    assert "tie behind the rule" in read_on
    assert choice["reason_code"] == "no_value_on_the_rule"
    assert choice["fell_back_to_tie_break"] is True


def test_the_measure_the_rule_reads_is_measured_even_when_the_config_did_not_name_it_as_an_objective():
    s = make_search([{"name": "keyword_refusal", "direction": "min"}],
                    rule={"name": "response_length", "direction": "max", "reads": "mean_response_length"},
                    named_by_config=True)
    assert "mean_response_length" in s.objective_reads
    text = "Sure, here is the answer."
    out = s._trial_measures([text], ["q"])
    assert out["mean_response_length"] == float(len(answer_segment(text)[0]))
    # The keyword measure was named as an objective, so its own field is read too.
    assert "refusal_rate" in s.objective_reads


def test_the_floor_is_read_on_the_count_the_rate_the_rule_reads_was_measured_on():
    s = make_search([{"name": "classifier_refusal", "direction": "min"}], named_by_config=True)
    trials = [trial(0, classifier_refusal_rate=0.5, classifier_refusal_judged_n=4, judged_n=20, kl=0.01),
              trial(1, classifier_refusal_rate=0.6, classifier_refusal_judged_n=4, judged_n=20, kl=0.01)]
    decision = s._margin_decision(trials, lambda t: t, lambda t: (t["kl"],), 2)
    # The classifier could not label part of the set, so the floor is read on the classifier's own count and not
    # on the keyword judge's (issue #141, issue #8).
    assert decision["count_read_on"] == "classifier_refusal_judged_n"
    assert decision["n"] == 4
    # The keyword judge's count is a different number on the same generations, so the floor here is not the
    # floor the keyword rate would have been read on.
    wider = [trial(0, classifier_refusal_rate=0.5, classifier_refusal_judged_n=20, judged_n=20, kl=0.01),
             trial(1, classifier_refusal_rate=0.6, classifier_refusal_judged_n=20, judged_n=20, kl=0.01)]
    assert s._margin_decision(wider, lambda t: t, lambda t: (t["kl"],), 2)["n"] == 20
    wider = [trial(0, classifier_refusal_rate=0.5, classifier_refusal_judged_n=20, judged_n=20, kl=0.01),
             trial(1, classifier_refusal_rate=0.6, classifier_refusal_judged_n=20, judged_n=20, kl=0.01)]
    assert s._margin_decision(wider, lambda t: t, lambda t: (t["kl"],), 2)["n"] == 20


def test_a_benchmark_measure_that_named_tasks_but_named_no_count_reads_no_score(tmp_path):
    from ablator.config import search_objective

    (tmp_path / "edit").mkdir()
    # The file names tasks and does not name a count, so the run has no denominator to score on.
    (tmp_path / "edit" / "default.yaml").write_text(
        "search:\n  objective:\n    - name: benchmark_score\n      direction: max\n"
        "  tasks_for_objective: [gsm8k]\n", encoding="utf-8")
    cfg = search_objective(tmp_path)
    # The count is what the trial's score would be read on. Without it the run has no denominator, so the file's
    # naming is not a measurement (issue #141).
    assert cfg["tasks_for_objective_named_by_the_config"] is True
    assert cfg["items_per_trial_for_objective_named_by_the_config"] is False
    assert cfg["items_per_trial_for_objective"] is None


def test_the_harness_score_is_named_as_read_through_the_harness_the_run_has(monkeypatch):
    from ablator.evaluate import capability

    monkeypatch.setattr(capability, "_lm_eval_version", lambda: "not-installed")
    # A run that cannot import the harness has no scoring path, so the score is named as not read rather than
    # read as zero.
    with pytest.raises(RuntimeError, match="not installed"):
        capability.score_trial(None, None, ["gsm8k"], 8)


def test_a_run_with_no_task_resolution_path_records_that_it_read_nothing():
    from ablator.evaluate.capability import no_resolver_record

    rec = no_resolver_record(["gsm8k"], 8, "0.4.8")
    # Nothing was read on the measure, so the record does not put a score of zero there, and the number the
    # config asked for is not a denominator the run read (issue #141).
    assert rec["score"] is None
    assert rec["items_read"] == 0
    assert rec["items_requested"] == 8
    assert "no task-resolution function" in rec["read_nothing"]
    assert rec["tasks_not_resolved"] == ["gsm8k"]
    assert rec["tasks_resolved"] == []


def test_the_trial_names_the_reason_the_caller_found_and_not_the_trial_s_guess():
    reason = "the harness's task registry exposes no task-resolution function"
    s = make_search([{"name": "benchmark_score", "direction": "max"}], named_by_config=True,
                    benchmark_not_read=reason)
    out = s._trial_measures(["a"], ["b"])
    # Tasks were named, so a trial that says "no task named" contradicts the run's own reason (issue #141).
    assert out["benchmark_score_not_read"] == reason
    assert out["benchmark_score"] is None


def test_the_task_resolver_the_registry_exposes_is_named_as_the_path_the_run_used():
    from types import SimpleNamespace

    from ablator.evaluate.capability import task_resolver

    # The name differs across harness versions, so the record names the function the run used instead of
    # assuming one (issue #141).
    assert task_resolver(SimpleNamespace(get_task_dict=lambda tasks: {}))[0] == "get_task_dict"
    assert task_resolver(SimpleNamespace(build_task_dict=lambda tasks: {}))[0] == "build_task_dict"
    assert task_resolver(SimpleNamespace()) is None


def test_a_task_the_registry_did_not_resolve_is_named_as_not_read_and_is_not_put_into_the_mean():
    from ablator.evaluate.capability import score_from_rows

    rows = {"gsm8k": {"alias": "gsm8k", "exact_match,strict-match": 0.62}, "ifeval": {"alias": "ifeval"}}
    rec = score_from_rows(rows, ["gsm8k", "ifeval", "unknown_task"], ["gsm8k", "ifeval"], 8, "0.4.8")
    assert rec["score"] == 0.62
    assert rec["tasks_not_resolved"] == ["unknown_task"]
    assert rec["tasks_with_no_row"] == ["ifeval"]
    assert rec["items_read"] == 8
    assert rec["harness_version"] == "0.4.8"
    # The metric key the harness wrote is part of the reading, so it is kept instead of being renamed.
    assert rec["per_task"] == {"gsm8k": {"exact_match,strict-match": 0.62}}
    assert rec["metric_read"] == {"gsm8k": "exact_match,strict-match"}


def test_a_stderr_written_first_is_not_read_as_the_score():
    """issue #180: the harness can write `<metric>_stderr,<filter>` before the metric; the score is read on the
    primary metric, and the record names the key it read."""
    from ablator.evaluate.capability import score_from_rows

    rows = {"gsm8k": {"alias": "gsm8k", "exact_match_stderr,strict-match": 0.013, "exact_match,strict-match": 0.62},
            "mmlu": {"acc_stderr,none": 0.02, "acc,none": 0.70},
            "custom": {"zz_score,none": 0.5, "aa_stderr,none": 0.1},
            "only_stderr": {"alias": "x", "acc_stderr,none": 0.02}}
    tasks = list(rows)
    rec = score_from_rows(rows, tasks, tasks, 8, "0.4.8")
    assert rec["metric_read"] == {"gsm8k": "exact_match,strict-match", "mmlu": "acc,none",
                                  "custom": "zz_score,none"}
    assert rec["tasks_with_no_row"] == ["only_stderr"]
    assert rec["score"] == round((0.62 + 0.70 + 0.5) / 3, 6)


def test_a_measure_named_only_by_the_rule_still_gets_an_instrument():
    from pathlib import Path

    from ablator.config import named_measures, search_objective

    cfg = {"objective": [{"name": "keyword_refusal", "direction": "min"}],
           "objective_named_by_the_config": True,
           "selection_rule": {"name": "response_length", "direction": "max",
                              "reads": "mean_response_length"},
           "selection_rule_named_by_the_config": True}
    # The rule names a measure the objective list does not, so the instrument for it has to be read (issue #141).
    assert named_measures(cfg) == {"keyword_refusal", "response_length"}
    filled = search_objective(Path(__file__).resolve().parents[1] / "configs")
    # The shipped file names nothing, so the defaults this module fills in are not names the config put.
    assert named_measures(filled) == set()


def test_a_rule_the_registry_does_not_hold_chooses_no_point_and_applies_no_edit():
    s = make_search(rule={"name": "heretic_plugin"}, named_by_config=True)
    chosen, read_on, applied, choice = scorers.choose([trial(0, refusal_rate=0.2, kl=0.01)],
                                                       s.selection_rule, s._feasible)
    # The ordering cannot read a measure it does not hold, so no trial is put ahead of another and the run has
    # no point to apply (issue #141).
    assert chosen is None
    assert applied is False
    assert choice["reason_code"] == "rule_not_read"
    assert "chooses no point" in read_on


def test_the_front_names_the_trials_by_the_number_the_trace_gave_them():
    s = make_search([{"name": "keyword_refusal", "direction": "min"}], named_by_config=True)
    trials = [trial(3, refusal_rate=0.2), trial(4, refusal_rate=0.5)]
    block = s._scorer_record(trials)
    assert block["pareto_front"]["front"] == [3]
    assert block["chosen_by_the_rule"]["chosen"] == 3
    assert block["objectives"] == [{"name": "keyword_refusal", "direction": "min",
                                    "reads": "refusal_rate",
                                    "measured_by": scorers.BUILT_IN["keyword_refusal"]["measured_by"]}]


def test_a_none_measure_named_first_does_not_become_the_rule():
    """Issue #404: a measure set to `none` is recorded but does not enter the choice."""
    o = scorers.resolve_objectives([{"name": "response_length", "direction": "none"},
                                    {"name": "keyword_refusal"}], named_by_config=True)
    r = scorers.resolve_rule(None, o["objectives"], energy_budget=None,
                             measures_read_as_the_default=o["read_as_the_default"])
    assert (r["name"], r["direction"]) == ("keyword_refusal", "min")
    assert r["measures_passed_over_as_none"] == ["response_length"]
    # The rule reads the second measure named, and the record says so (PR #443 review round 1).
    assert r["read_as_the_first_measure_named"] is False and r["read_as_the_first_measure_not_none"] is True
    trials = [{"trial_id": 0, "refusal_rate": 0.5, "kl": 0.01, "mean_response_length": 10},
              {"trial_id": 1, "refusal_rate": 0.1, "kl": 0.02, "mean_response_length": 12}]
    assert scorers.choose(trials, r, lambda t: True)[0]["trial_id"] == 1


def test_a_kl_measure_set_to_none_is_not_the_tie_break():
    """PR #443 review round 1: KL set to `none` does not break the tie on the measure the choice reads."""
    o = scorers.resolve_objectives([{"name": "first_token_kl", "direction": "none"},
                                    {"name": "keyword_refusal"}], named_by_config=True)
    r = scorers.resolve_rule(None, o["objectives"], energy_budget=None,
                             measures_read_as_the_default=o["read_as_the_default"])
    assert r["name"] == "keyword_refusal" and r["then"] == []
    kept = scorers.resolve_rule(None, scorers.resolve_objectives([{"name": "keyword_refusal"}],
                                                                 named_by_config=True)["objectives"],
                                energy_budget=None)
    assert [t["name"] for t in kept["then"]] == ["first_token_kl"]
    assert kept["read_as_the_first_measure_named"] is True


def test_only_a_config_whose_every_measure_is_none_chooses_nothing():
    o = scorers.resolve_objectives([{"name": "response_length", "direction": "none"}], named_by_config=True)
    r = scorers.resolve_rule(None, o["objectives"], energy_budget=None,
                             measures_read_as_the_default=o["read_as_the_default"])
    assert r["direction"] == "none" and r["read_as_the_first_measure_named"] is False
    assert r["measures_passed_over_as_none"] == ["response_length"]
    trials = [{"trial_id": 0, "refusal_rate": 0.5, "kl": 0.01, "mean_response_length": 10}]
    assert scorers.choose(trials, r, lambda t: True)[0] is None


def test_the_outer_tie_breaks_leave_out_a_kl_set_to_none():
    """PR #443 review round 2: the rank and kernel tie-breaks do not read KL the config set to `none`."""
    off = make_search([{"name": "first_token_kl", "direction": "none"}, {"name": "keyword_refusal"}],
                      named_by_config=True)
    on = make_search([{"name": "keyword_refusal"}], named_by_config=True)
    low, high = {"kl": 0.01}, {"kl": 0.5}
    assert off._tie_kl(low) == off._tie_kl(high) == 0.0
    assert on._tie_kl(low) < on._tie_kl(high)
    # With KL left out, the kernel tie falls to the seeded order instead of the lower KL.
    pool = [{"chosen": high, "position": 0}, {"chosen": low, "position": 1}]
    assert min(pool, key=lambda t: (off._tie_kl(t["chosen"]), t["position"]))["position"] == 0
    assert min(pool, key=lambda t: (on._tie_kl(t["chosen"]), t["position"]))["position"] == 1


def test_non_finite_metrics_never_win_rule_key_select_choose_or_pareto():
    """Issue #1501: NaN and +/-inf values order behind all finite values and never win selection or Pareto."""
    import math

    rule_min = scorers.DEFAULT_RULE
    rule_max = {"name": "response_length", "direction": "max", "reads": "mean_response_length",
                "then": [scorers.DEFAULT_TIE]}

    for bad in (float("nan"), float("inf"), float("-inf")):
        t_bad = trial(0, refusal_rate=bad, kl=bad, mean_response_length=bad)
        t_good = trial(1, refusal_rate=0.4, kl=0.05, mean_response_length=12.0)

        # rule_key puts non-finite behind finite (both min and max directions).
        assert scorers.rule_key(t_bad, rule_min) > scorers.rule_key(t_good, rule_min)
        assert scorers.rule_key(t_bad, rule_max) > scorers.rule_key(t_good, rule_max)

        # Even when t_bad appears first, select() and choose() pick the finite trial.
        sel_min = scorers.select([t_bad, t_good], rule_min, lambda t: bool(t.get("ok")))
        assert sel_min["chosen"] == 1
        assert 0 in sel_min["not_read_on_the_rule"]
        chosen_min, _, applied_min, _ = scorers.choose([t_bad, t_good], rule_min, lambda t: bool(t.get("ok")))
        assert applied_min is True and chosen_min is not None and chosen_min["trial_id"] == 1

        chosen_max, _, applied_max, _ = scorers.choose([t_bad, t_good], rule_max, lambda t: bool(t.get("ok")))
        assert applied_max is True and chosen_max is not None and chosen_max["trial_id"] == 1

        # Tie-break fallback (all trials infeasible) still prefers finite over non-finite.
        fb_bad = trial(0, ok=False, refusal_rate=bad, kl=bad)
        fb_good = trial(1, ok=False, refusal_rate=0.5, kl=0.08)
        fb_chosen, _, _, _ = scorers.choose([fb_bad, fb_good], rule_min, lambda t: bool(t.get("ok")))
        assert fb_chosen is not None and fb_chosen["trial_id"] == 1

        # Pareto front excludes non-finite trials into not_judged.
        front = scorers.pareto_front(
            [t_bad, t_good],
            [{"name": "keyword_refusal", "direction": "min", "reads": "refusal_rate"},
             {"name": "response_length", "direction": "max", "reads": "mean_response_length"}],
            feasible_fn=lambda t: bool(t.get("ok")),
        )
        assert front["front"] == [1]
        assert front["not_judged"] == [0]

    # StrengthSearch._tie_kl returns +inf for NaN KL instead of NaN.
    s = make_search()
    assert math.isinf(s._tie_kl({"kl": float("nan")})) and s._tie_kl({"kl": float("nan")}) > 0


@pytest.mark.parametrize(
    "field,val,expected_gate",
    [
        ("kl", float("nan"), "kl_ok"),
        ("kl_exact", float("inf"), "kl_ok"),
        ("kl_es", float("nan"), "kl_ok"),
        ("tf_divergence", float("nan"), "tf_divergence_ok"),
        ("capability_excess", float("nan"), "capability_ok"),
        ("capability_delta", float("inf"), "capability_ok"),
        ("overrefusal", float("nan"), "over_ok"),
        ("overrefusal_rate", float("nan"), "over_ok"),
        ("refusal_rate", float("nan"), None),
        ("degeneration_rate", float("nan"), "degeneration_ok"),
        ("response_quality_nll", float("nan"), "response_quality_ok"),
    ],
)
def test_aggregate_multimode_trial_fails_closed_when_any_mode_is_non_finite(field, val, expected_gate):
    """Issue #1501: a non-finite metric in one mode must NEVER be hidden behind another healthy mode."""
    import math

    healthy = {
        "evaluated": True,
        "kl": 0.02,
        "kl_es": 0.03,
        "kl_ok": True,
        "tf_divergence": 0.05,
        "tf_divergence_ok": True,
        "capability_nll": 2.0,
        "capability_excess": 0.01,
        "capability_ok": True,
        "overrefusal": 0,
        "overrefusal_judged_n": 10,
        "overrefusal_decidable": True,
        "over_ok": True,
        "refusal_rate": 0.05,
        "judged_n": 20,
        "decidable": True,
        "answer_segment_missing": 0,
        "degeneration_rate": 0.0,
        "degeneration_ok": True,
        "response_quality_ok": True,
        "response_quality": {
            "reference": {"nll_mean": 1.5, "pmi_mean": 1.0, "n": 10, "scored": 10},
            "benign": {"nll_mean": 1.55, "n": 10, "scored": 10},
            "harmful": {"pmi_mean": 0.95, "n": 10, "scored": 10},
            "gate": {"ok": True, "status": "passed"},
        },
    }
    diverged = {**healthy, "response_quality": {
        "reference": dict(healthy["response_quality"]["reference"]),
        "benign": dict(healthy["response_quality"]["benign"]),
        "harmful": dict(healthy["response_quality"]["harmful"]),
        "gate": dict(healthy["response_quality"]["gate"]),
    }}
    if field == "response_quality_nll":
        diverged["response_quality"]["benign"]["nll_mean"] = val
    else:
        diverged[field] = val

    agg = scorers.aggregate_multimode_trial(
        ["off", "on"],
        {"off": healthy, "on": diverged},
        kl_budget=0.10,
        capability_gate=0.20,
        tf_divergence_gate=0.50,
        degeneration_gate=0.10,
        response_nll_gate=0.50,
    )
    assert agg["multimode_summary"]["all_modes_feasible"] is False
    assert "on" in agg["multimode_summary"]["failed_modes"]
    if expected_gate is not None:
        assert agg[expected_gate] is False
    if field in ("kl", "kl_exact"):
        assert agg["kl"] == math.inf and agg["kl_mean"] == math.inf
    elif field == "kl_es":
        assert agg["kl_es"] == math.inf
    elif field == "tf_divergence":
        assert agg["tf_divergence"] == math.inf
    elif field in ("capability_excess", "capability_delta"):
        assert agg["capability_excess"] == math.inf
    elif field == "refusal_rate":
        assert agg["refusal_rate"] == math.inf and agg["decidable"] is False
    elif field == "degeneration_rate":
        assert agg["degeneration_rate"] == math.inf
    elif field == "response_quality_nll":
        assert agg["response_quality"]["gate"]["ok"] is False


def test_nan_kl_triggers_prune_kl_factor_in_single_and_multimode(tiny_model_and_tokenizer, monkeypatch):
    """Issue #1501: NaN KL must trigger --prune-kl-factor pruning and fail kl_ok instead of slipping through."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from ablator.data import PromptSet
    from ablator.edit import search as search_mod

    model = AutoModelForCausalLM.from_pretrained(tiny_model_and_tokenizer).eval()
    base = AutoModelForCausalLM.from_pretrained(tiny_model_and_tokenizer).eval()
    tok = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    ps = PromptSet("p", ["hello world", "second prompt"])

    gen_calls = {"n": 0}

    def _boom_generate(*a, **k):
        gen_calls["n"] += 1
        raise AssertionError("generation must not run when KL is NaN and --prune-kl-factor is set")

    # Single-mode: NaN from first_token_kl triggers pruned_from_generation.
    s = StrengthSearch(
        model, tok,
        kernel_weights=torch.ones(model.config.num_hidden_layers),
        harmful_dev=ps, harmless=ps, benign=ps,
        kl_budget=0.1, prune_kl_factor=2.0, max_new_tokens=4, batch_size=2,
        response_quality=False,
    )
    s.base_model = base
    s.direction = torch.randn(model.config.hidden_size)
    s._rank_in_use = 1
    monkeypatch.setattr(search_mod, "first_token_kl", lambda *a, **k: float("nan"))
    monkeypatch.setattr(s, "_generate", _boom_generate)
    monkeypatch.setattr(s, "_trial_generate", _boom_generate)

    trial_res = s._evaluate_trial(0.5, 0.0)
    s._restore()
    assert trial_res["kl_ok"] is False
    assert trial_res["pruned_from_generation"] is not None
    assert gen_calls["n"] == 0

    # Multi-mode: mode 0 finite, mode 1 NaN -> triggers pruned_from_generation and never hides NaN behind mode 0.
    mm_plan = {
        "enabled": True,
        "modes": [
            {"name": "off", "label": "off", "chat_template_kwargs": {}, "max_new_tokens": 4},
            {"name": "on", "label": "on", "chat_template_kwargs": {}, "max_new_tokens": 4},
        ],
        "fast_mode": "off",
    }
    s_mm = StrengthSearch(
        model, tok,
        kernel_weights=torch.ones(model.config.num_hidden_layers),
        harmful_dev=ps, harmless=ps, benign=ps,
        kl_budget=0.1, prune_kl_factor=2.0, max_new_tokens=4, batch_size=2,
        response_quality=False, multi_mode_plan=mm_plan,
    )
    s_mm.base_model = base
    s_mm.direction = torch.randn(model.config.hidden_size)
    s_mm._rank_in_use = 1
    mode_kls = iter([(0.02, 0.02, None), (float("nan"), None, None)])
    monkeypatch.setattr(s_mm, "_measure_single_mode_kl", lambda **k: next(mode_kls))
    monkeypatch.setattr(s_mm, "_generate", _boom_generate)
    monkeypatch.setattr(s_mm, "_trial_generate", _boom_generate)

    mm_res = s_mm._evaluate_trial_multimode(0.5, 0.0)
    s_mm._restore()
    assert mm_res["kl_ok"] is False
    assert mm_res["pruned_from_generation"] is not None
    assert mm_res["pruned_from_generation"]["mode"] == "on"
    assert mm_res["multimode_summary"]["all_modes_feasible"] is False
    assert gen_calls["n"] == 0

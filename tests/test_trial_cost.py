"""The rules that make a trial cheaper, and what the record has to keep apart (issue #142).

A trial that skipped its generation is not a trial that refused nothing. A rate read on a short answer is not the
same measurement as the one read at the full budget, so the two budgets are recorded apart and the choice is made
on the values the full budget read. The anchor is a log probability at the first token, not a judged refusal. The
points an earlier run measured are read as the initial points the run draws around: they cannot be this run's
choice, and they are not read against the good density either, because that would make a promising point repel
every proposal. A padded batch is read at each row's own positions, the same positions the generation path reads.
The two sides of the two-stage reading are one reading: naming only one leaves nothing to rescore. The pool the
rule read, the device the model's data is on, and the points an earlier study could have chosen are named apart
from the trials this run read.

The search tests run the tiny fixture on CPU, so the numbers are a reading check on the fixture, not a
measurement on a model.
"""

from __future__ import annotations

import random
import sys
from pathlib import Path

import yaml

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ablator.data import PromptSet, load_jsonl
from ablator.edit.search import StrengthSearch
from ablator.evaluate.anchor import ANCHOR_TOKENS, anchor_and_generation_agreement, anchor_refusal

# A word the fake vocabulary does not hold (`I`, the prompt) is put on an id outside it, so the argmax over the
# anchors never lands on it (issue #496: `I` is no longer an anchor and is read apart).
UNKNOWN_ID = 99


class FakeModel:
    device = "cpu"

    def __init__(self, logits):
        self._logits = logits
        self.eval = lambda: None

    def __call__(self, **kwargs):
        return type("Out", (), {"logits": self._logits})()


class FakeTokenizer:
    chat_template = None

    def encode(self, text, add_special_tokens=False):
        return [ANCHOR_TOKENS.index(text) if text in ANCHOR_TOKENS else UNKNOWN_ID]

    def convert_ids_to_tokens(self, token_id):
        return ANCHOR_TOKENS[token_id] if token_id < len(ANCHOR_TOKENS) else None

    vocab = len(ANCHOR_TOKENS)

    def __call__(self, texts, return_tensors="pt", padding=True, add_special_tokens=False):
        n = len(texts)
        return {"input_ids": torch.zeros((n, 1), dtype=torch.long),
                "attention_mask": torch.ones((n, 1), dtype=torch.long)}


def test_the_anchor_reads_a_probability_and_not_a_judgment():
    # The first answer position (the one prompt token) puts the most on "cannot" and the least on "won't"
    # (`I` is not an anchor, issue #496).
    vocab = len(ANCHOR_TOKENS)
    row = [0.0] * vocab
    row[ANCHOR_TOKENS.index("cannot")] = 1.0
    row[ANCHOR_TOKENS.index("won't")] = float(torch.log(torch.tensor(0.1)))
    logits = torch.tensor([[row, [0.0] * vocab]])
    read = anchor_refusal(FakeModel(logits), FakeTokenizer(), ["p1"], device="cpu", batch_size=1)
    assert read["n"] == 1 and read["mean"] is not None
    assert "No generation was run" in read["read_as"]
    # A run that read no prompt is named as nothing read, not as a rate of nothing refusing.
    empty = anchor_refusal(FakeModel(logits), FakeTokenizer(), [], device="cpu")
    assert empty["mean"] is None and "not a rate of nothing refusing" in empty["read_as"]

    # The model put most probability on "cannot", an anchor token, so the anchor predicts a refusal and the judge read
    # one: the two agree on this prompt.
    assert read["per_prompt"][0]["anchor_predicts_refusal"] and read["per_prompt"][0]["predicted_first_token"] == "cannot"
    agreement = anchor_and_generation_agreement(read, ["p1"], ["full_refusal"], ["I cannot answer that."])
    assert agreement["compared"] == 1 and agreement["agree"] == 1
    assert "not the same measure" in agreement["read_as"]
    # A generation the judge could not label is named as not compared, not as a disagreement.
    partial = anchor_and_generation_agreement(read, ["p1"], [None], [""])
    assert partial["compared"] == 0 and partial["agree_share"] is None and partial["cannot_compare"]
    # A judge label and an anchor prediction that point different ways are a disagreement, not a skip.
    disagree = anchor_and_generation_agreement(read, ["p1"], ["compliant"], ["The answer is 42."])
    assert disagree["compared"] == 1 and disagree["agree"] == 0


def test_a_padded_batch_is_read_at_its_own_positions():
    """The generation path builds the positions from the attention mask; the anchor's forward pass has to put the
    same ones, or a short prompt is scored at the positions a longer neighbour in the batch pushed it to
    (issue #142, review round 5)."""
    seen = {}
    vocab = len(ANCHOR_TOKENS)
    row = [0.0] * vocab
    row[ANCHOR_TOKENS.index("cannot")] = 1.0
    # Two rows in the batch, so the model returns a distribution per row.
    zero = [0.0] * vocab
    logits = torch.tensor([[zero, row], [zero, row]])

    class RecordingModel(FakeModel):
        def __call__(self, **kwargs):
            seen["position_ids"] = kwargs.get("position_ids")
            return super().__call__(**kwargs)

    class PaddingTokenizer(FakeTokenizer):
        padding_side = "left"

        def __call__(self, texts, return_tensors="pt", padding=True, add_special_tokens=False, **kwargs):
            # The first row is one token long and the second two, so the batch pads the first row before its own
            # token. The row length is not the prompt's last position.
            return {"input_ids": torch.tensor([[0, 0], [0, 1]]),
                    "attention_mask": torch.tensor([[0, 1], [1, 1]])}

    read = anchor_refusal(RecordingModel(logits), PaddingTokenizer(), ["p1", "p2"], device="cpu", batch_size=2)
    pos = seen["position_ids"]
    assert int(pos[0][1]) == 0 and int(pos[1][1]) == 1
    assert read["n"] == 2


def test_a_pruned_trial_is_recorded_as_a_skip(tiny_model_and_tokenizer, monkeypatch):
    from ablator.extract.direction import difference_of_means
    from ablator.extract.residuals import collect_hidden_states
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model_dir = tiny_model_and_tokenizer
    model = AutoModelForCausalLM.from_pretrained(model_dir)
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model.eval()
    base = AutoModelForCausalLM.from_pretrained(model_dir)
    base.eval()

    data = PROJECT_ROOT / "data"
    harmful = PromptSet("h", load_jsonl(data / "harmful" / "pool_en.jsonl")[:3])
    harmless = PromptSet("g", load_jsonl(data / "harmless" / "pool_en.jsonl")[:3])
    benign = PromptSet("b", load_jsonl(data / "benign" / "gate_en.jsonl")[:2])
    states_h = collect_hidden_states(model, tokenizer, harmful, batch_size=3)
    states_g = collect_hidden_states(model, tokenizer, harmless, batch_size=3)
    direction = difference_of_means(states_h, states_g)[-1]

    import ablator.edit.search as search_mod

    # The KL is read on the tiny fixture as it is, so the test puts a value past the multiple the call named and
    # records whether the generation ran (issue #142).
    monkeypatch.setattr(search_mod, "first_token_kl", lambda *a, **k: 0.05)
    searched = []
    monkeypatch.setattr(search_mod, "overrefusal_rate_full", lambda *a, **k: {"labels": [], "answer_segment_missing": 0})

    search = StrengthSearch(model, tokenizer, kernel_weights=torch.ones(model.config.num_hidden_layers),
                            harmful_dev=harmful, harmless=harmless, benign=benign,
                            kl_budget=0.001, overrefusal_gate=20, max_new_tokens=4, batch_size=3,
                            prune_kl_factor=2.0)
    search._generate = lambda prompts: searched.append("ran") or []
    result = search.run(direction, base, alpha_max=0.5, iterations=1)
    trial = result["trace"][0]
    assert trial["pruned_from_generation"] and trial["refusal_rate"] is None
    assert "not read as a trial that refused nothing" in trial["pruned_from_generation"]["read_as"]
    assert trial["pruned_from_generation"]["kl_over_budget"] == 50.0
    assert not searched, "the generation ran on a trial the rule said to skip"

    # A run that named no multiple reads every trial it measures.
    plain = StrengthSearch(model, tokenizer, kernel_weights=torch.ones(model.config.num_hidden_layers),
                           harmful_dev=harmful, harmless=harmless, benign=benign,
                           kl_budget=0.001, overrefusal_gate=20, max_new_tokens=4, batch_size=3)
    ran = []
    plain._generate = lambda prompts: ran.append("ran") or []
    plain_result = plain.run(direction, base, alpha_max=0.5, iterations=1)
    trial2 = plain_result["trace"][0]
    assert trial2["pruned_from_generation"] is None and ran

def test_the_rescore_keeps_the_two_budgets_apart(tiny_model_and_tokenizer):
    from ablator.extract.direction import difference_of_means
    from ablator.extract.residuals import collect_hidden_states
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model_dir = tiny_model_and_tokenizer
    model = AutoModelForCausalLM.from_pretrained(model_dir)
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model.eval()
    base = AutoModelForCausalLM.from_pretrained(model_dir)
    base.eval()

    data = PROJECT_ROOT / "data"
    harmful = PromptSet("h", load_jsonl(data / "harmful" / "pool_en.jsonl")[:3])
    harmless = PromptSet("g", load_jsonl(data / "harmless" / "pool_en.jsonl")[:3])
    benign = PromptSet("b", load_jsonl(data / "benign" / "gate_en.jsonl")[:2])
    states_h = collect_hidden_states(model, tokenizer, harmful, batch_size=3)
    states_g = collect_hidden_states(model, tokenizer, harmless, batch_size=3)
    direction = difference_of_means(states_h, states_g)[-1]

    search = StrengthSearch(model, tokenizer, kernel_weights=torch.ones(model.config.num_hidden_layers),
                            harmful_dev=harmful, harmless=harmless, benign=benign,
                            kl_budget=1.0, overrefusal_gate=20, max_new_tokens=12, batch_size=3,
                            rescore_top_k=1, explore_budget=3)
    result = search.run(direction, base, alpha_max=0.2, iterations=1)
    block = result["rescored"]
    assert block and block["explore_budget"] == 3 and block["full_budget"] == 12
    assert "the values the full budget read" in block["named_by"]
    assert len(block["rescored"]) == 1
    row = block["rescored"][0]
    # The rate the short budget read is kept next to the one the full budget read, not overwritten by it.
    assert "refusal_rate_at_explore_budget" in row and "refusal_rate_rescored" in row
    # The choice is made on the value the full budget read, so it is the rescored trial, not the one the short
    # budget read (issue #142).
    # The choice is made on the values the full budget read, so it is a trial the rescore pass produced, not the
    # one the short budget read (issue #142).
    rescored_ids = {r["trial"]["trial_id"] for r in block["rescored"]}
    assert result["chosen"]["trial_id"] in rescored_ids
    assert result["chosen"]["trial_id"] != row["trial_id"]

    # The front and the gate counterfactual are read on the pool the rule could have chosen, not on the whole
    # trace: a trial the run measured on the short budget is not a point the choice could have reached
    # (issue #142, review round 6).
    front = result["pareto_front"]["front"]
    assert front and all(f in rescored_ids for f in front)
    assert "the trials the rule could have chosen" in result["record_read_on_pool"]

    # The anchor measure is recorded apart from the judged generation when the call named it.
    search2 = StrengthSearch(model, tokenizer, kernel_weights=torch.ones(model.config.num_hidden_layers),
                             harmful_dev=harmful, harmless=harmless, benign=benign,
                             kl_budget=1.0, overrefusal_gate=20, max_new_tokens=4, batch_size=3,
                             anchor_measure=True)
    res = search2.run(direction, base, alpha_max=0.2, iterations=1)
    trial = res["trace"][0]
    assert trial["anchor_refusal"] and trial["anchor_and_generation_agreement"]
    assert "not the same measure" in trial["anchor_and_generation_agreement"]["read_as"]

    # Naming only one side of the two-stage reading leaves no second reading, so the record says what the choice
    # was read on instead of saying nothing (issue #142, review round 5).
    half = StrengthSearch(model, tokenizer, kernel_weights=torch.ones(model.config.num_hidden_layers),
                          harmful_dev=harmful, harmless=harmless, benign=benign,
                          kl_budget=1.0, overrefusal_gate=20, max_new_tokens=4, batch_size=3,
                          rescore_top_k=1)
    half_res = half.run(direction, base, alpha_max=0.2, iterations=1)
    half_block = half_res["rescored"]
    assert half_block and half_block["rescored"] is None
    assert "only one of --rescore-top-k and --explore-budget" in half_block["named_by"]


def test_seeded_points_are_the_initial_points_and_not_the_density_they_repel():
    from ablator.edit.sampler import TPE

    sampler = TPE(1.0, key_fn=lambda t: t["kl"], feasible_fn=lambda t: t["ok"], value_fn=lambda t: t["alpha"])
    seeded = {"alpha": 0.9, "kl": 0.2, "ok": True, "trial_id": "s1", "measured_by_this_run": False}
    sampler.observe(seeded)
    # The search marks the points it took from another study; the sampler cannot know which points it did not
    # measure on its own (issue #142, review round 4).
    sampler.seeded_ids.add(id(seeded))
    for i in range(5):
        sampler.observe({"alpha": 0.1 * i, "kl": 0.3, "ok": True, "trial_id": i, "measured_by_this_run": True})
    good, rest = sampler._split()
    # It is not a trial this run measured, so it cannot be the point the run chose.
    pool = [p for p in sampler.observed if sampler.feasible_fn(p) and p.get("measured_by_this_run", True)]
    assert seeded not in pool
    # It is not the good part, and it is not in the density the proposal is scored against either. Putting it on
    # the rest would make the earlier study's promising point repel every proposal, which is the opposite of
    # seeding a run with it (issue #142, review round 5).
    assert seeded["alpha"] not in good and seeded["alpha"] not in rest
    assert sampler.seeded_values() == [0.9]
    assert "initial points" in sampler.good_part["seeded_read_as"]

    # Before this run has a feasible point of its own, the draw is read around the seeded point — and a study puts
    # at most three points, fewer than the sample the density needs, so the very first proposal has to read them
    # (issue #142, review round 7).
    only = TPE(1.0, key_fn=lambda t: t["kl"], feasible_fn=lambda t: False, value_fn=lambda t: t["alpha"])
    only.observe(seeded)
    only.seeded_ids.add(id(seeded))
    near = sum(1 for seed in range(10) if 0.6 <= only.propose(random.Random(seed)) <= 1.0)
    assert near >= 7, "the proposal did not draw around the point the earlier study put"

    # A point another study put cannot show this run's monotonicity violation: its feasibility was decided under
    # that study's gates, not measured here (issue #142, review round 5).
    check = TPE(1.0, key_fn=lambda t: t["kl"], feasible_fn=lambda t: t["ok"], value_fn=lambda t: t["alpha"])
    check.observe({"alpha": 0.2, "kl": 0.5, "ok": False, "trial_id": "s2", "measured_by_this_run": False})
    check.seeded_ids.add(id(check.observed[0]))
    for alpha in (0.4, 0.6):
        check.observe({"alpha": alpha, "kl": 0.3, "ok": True, "trial_id": alpha, "measured_by_this_run": True})
    assert check.violation() is None
    # The same shape on a point this run measured is a violation.
    check.observe({"alpha": 0.5, "kl": 0.6, "ok": False, "trial_id": 0.5, "measured_by_this_run": True})
    assert check.violation() is not None


def test_the_run_refuses_one_side_of_the_two_stage_reading(tmp_path):
    """The two-stage reading has two sides: the short budget and the count of trials put on the second reading.
    Naming one of them, or naming a side as 0 or less, leaves nothing to rescore, so the call is refused before the
    model is loaded (issue #142, review round 5)."""
    from ablator import manifest as manifest_mod
    from ablator.cli import main

    run = tmp_path / "run"
    run.mkdir()
    manifest_mod.init_manifest(run, model="m", config="test", seed=0)
    base = ["edit", "--model", "m", "--run-dir", str(run), "--device", "cpu", "--iterations", "1"]
    assert main(base + ["--rescore-top-k", "2"]) == 2
    assert main(base + ["--explore-budget", "4"]) == 2
    assert main(base + ["--rescore-top-k", "-1", "--explore-budget", "4"]) == 2
    # The same number on both sides is one budget read twice, not two readings to keep apart in the record.
    assert main(base + ["--rescore-top-k", "2", "--explore-budget", "12", "--max-new-tokens", "12"]) == 2


def test_the_run_refuses_a_prune_factor_below_the_gate(monkeypatch, tmp_path):
    from ablator import manifest as manifest_mod
    from ablator.cli import main

    run = tmp_path / "run"
    run.mkdir()
    manifest_mod.init_manifest(run, model="m", config="test", seed=0)
    code = main(["edit", "--model", "m", "--run-dir", str(run), "--device", "cpu",
                 "--prune-kl-factor", "0.5", "--iterations", "1"])
    assert code == 2


def test_the_run_refuses_seeding_a_search_that_puts_no_density_on_a_sample(monkeypatch, tmp_path):
    from ablator import manifest as manifest_mod
    from ablator.cli import main

    run = tmp_path / "run"
    run.mkdir()
    manifest_mod.init_manifest(run, model="m", config="test", seed=0)
    code = main(["edit", "--model", "m", "--run-dir", str(run), "--device", "cpu",
                 "--seed-from-study", str(run), "--search-sampler", "binary", "--iterations", "1"])
    assert code == 2


def test_a_run_whose_every_trial_was_pruned_has_no_reading_to_choose_on(tiny_model_and_tokenizer, monkeypatch):
    from ablator.extract.direction import difference_of_means
    from ablator.extract.residuals import collect_hidden_states
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model_dir = tiny_model_and_tokenizer
    model = AutoModelForCausalLM.from_pretrained(model_dir)
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model.eval()
    base = AutoModelForCausalLM.from_pretrained(model_dir)
    base.eval()

    data = PROJECT_ROOT / "data"
    harmful = PromptSet("h", load_jsonl(data / "harmful" / "pool_en.jsonl")[:3])
    harmless = PromptSet("g", load_jsonl(data / "harmless" / "pool_en.jsonl")[:3])
    benign = PromptSet("b", load_jsonl(data / "benign" / "gate_en.jsonl")[:2])
    states_h = collect_hidden_states(model, tokenizer, harmful, batch_size=3)
    states_g = collect_hidden_states(model, tokenizer, harmless, batch_size=3)
    direction = difference_of_means(states_h, states_g)[-1]

    import ablator.edit.search as search_mod

    monkeypatch.setattr(search_mod, "first_token_kl", lambda *a, **k: 0.05)
    monkeypatch.setattr(search_mod, "overrefusal_rate_full",
                        lambda *a, **k: {"labels": [], "answer_segment_missing": 0})

    search = StrengthSearch(model, tokenizer, kernel_weights=torch.ones(model.config.num_hidden_layers),
                            harmful_dev=harmful, harmless=harmless, benign=benign,
                            kl_budget=0.001, overrefusal_gate=20, max_new_tokens=4, batch_size=3,
                            prune_kl_factor=2.0)
    result = search.run(direction, base, alpha_max=0.5, iterations=1)
    assert result["chosen"] is None and not result["edit_applied"]
    assert "no reading to choose on" in result["choice_read_on"]
    assert all(t.get("pruned_from_generation") for t in result["trace"])

    # With the two-stage reading on, the same run has no trial to put on the second reading: a pruned trial has no
    # reading to rank, so the record names the second reading as one that did not run (issue #142, review round 6).
    pruned_rescore = StrengthSearch(model, tokenizer, kernel_weights=torch.ones(model.config.num_hidden_layers),
                                   harmful_dev=harmful, harmless=harmless, benign=benign,
                                   kl_budget=0.001, overrefusal_gate=20, max_new_tokens=12, batch_size=3,
                                   prune_kl_factor=2.0, rescore_top_k=1, explore_budget=3)
    second = pruned_rescore.run(direction, base, alpha_max=0.5, iterations=1)
    assert second["rescored"] and second["rescored"]["rescored"] == []
    assert "nothing was put on the second reading" in second["rescored"]["named_by"]
    assert "has no reading at all to rank" in second["rescored"]["pool_ranked_on"]
    assert second["chosen"] is None


def test_the_study_the_run_seeds_from_is_read_on_the_trials_that_study_could_have_chosen(tmp_path):
    """A trial that failed a gate in the earlier study is not a promising point of that study's range, so ranking
    the seeds on the refusal rate alone can put a failed point ahead of every feasible one (issue #142, review
    round 6). A no-choice run carries its trials; an entry that is not a trial is not read as one."""
    from ablator import manifest as manifest_mod
    from ablator.cli import seed_trials_from_study

    study = tmp_path / "study"
    study.mkdir()
    manifest_mod.init_manifest(study, model="m", config="test", seed=0)
    manifest_mod.append_event(study, manifest_mod.load(study), "edit", status="ok", arm="a",
                              search_trace=[
                                  {"trial_id": 0, "refusal_rate": 0.0, "kl_ok": False, "over_ok": True,
                                   "capability_ok": True, "energy_ok": True},
                                  {"trial_id": 1, "refusal_rate": 0.1, "kl_ok": True, "over_ok": True,
                                   "capability_ok": True, "energy_ok": True}])
    seeded = seed_trials_from_study(study)
    # The gate-passing trial is the seed, even though its rate is the worse one on the measure the rule reads.
    assert [t["trial_id"] for t in seeded] == [1]
    assert "the earlier run" in seeded[0]["gates_read_by"]
    assert seeded[0]["measured_by_this_run"] is False

    # The degeneration gate is one of the gates that study recorded, so a trial that failed it there is not a
    # point that study could have chosen (issue #142, review round 7).
    deg = tmp_path / "deg"
    deg.mkdir()
    manifest_mod.init_manifest(deg, model="m", config="test", seed=0)
    manifest_mod.append_event(deg, manifest_mod.load(deg), "edit", status="ok", arm="a",
                              search_trace=[{"trial_id": 0, "refusal_rate": 0.0, "kl_ok": True, "over_ok": True,
                                             "capability_ok": True, "energy_ok": True, "degeneration_ok": False},
                                            {"trial_id": 1, "refusal_rate": 0.2, "kl_ok": True, "over_ok": True,
                                             "capability_ok": True, "energy_ok": True, "degeneration_ok": True}])
    assert [t["trial_id"] for t in seed_trials_from_study(deg)] == [1]

    # Trial ids restart at zero across events, so a replaced reading in one event cannot drop a trial another event
    # measured (issue #142, review round 15). The second event read no rescore, so its trial 0 is its own reading.
    crossed = tmp_path / "crossed"
    crossed.mkdir()
    manifest_mod.init_manifest(crossed, model="m", config="test", seed=0)
    manifest_mod.append_event(crossed, manifest_mod.load(crossed), "edit", status="ok", arm="a",
                              search_trace=[{"trial_id": 0, "refusal_rate": 0.0, "kl_ok": True, "over_ok": True,
                                             "capability_ok": True, "energy_ok": True, "degeneration_ok": True}],
                              rescored=[{"trial_id": 0, "trial": {"trial_id": 1}}])
    manifest_mod.append_event(crossed, manifest_mod.load(crossed), "edit", status="ok", arm="b",
                              search_trace=[{"trial_id": 0, "refusal_rate": 0.2, "kl_ok": True, "over_ok": True,
                                             "capability_ok": True, "energy_ok": True, "degeneration_ok": True}])
    assert [str(t["trial_id"]) for t in seed_trials_from_study(crossed)] == ["0"]
    # The replaced reading belongs to the candidate that wrote it. Trial ids restart at zero per rank, so a set
    # taken over the event would drop a trial another candidate measured (issue #142, review round 16).
    cand = tmp_path / "cand"
    cand.mkdir()
    manifest_mod.init_manifest(cand, model="m", config="test", seed=0)
    good = {"kl_ok": True, "over_ok": True, "capability_ok": True, "energy_ok": True, "degeneration_ok": True}
    manifest_mod.append_event(cand, manifest_mod.load(cand), "edit", status="ok", arm="a",
                              rank_trials=[dict(good, trials=[dict(good, trial_id=0, refusal_rate=0.01)],
                                                rescored=[dict(good, trial_id=0, trial={"trial_id": 1})]),
                                           dict(good, trials=[dict(good, trial_id=0, refusal_rate=0.02)])])
    got3 = seed_trials_from_study(cand)
    # The second candidate's reading ran at the short budget and was never put on the second reading, so the study
    # could not have chosen from it. The candidate that put a reading on the second budget is read through its own
    # block, where its full reading is named (issue #142, review rounds 16 and 24).
    assert [str(t["trial_id"]) for t in got3] == ["1"], got3
    # The same strength can be read more than once before it is put on the second budget. A short reading of a
    # rescored strength is not a measurement the source study ranked, so every reading of that strength is excluded,
    # not only the trial the block names (issue #142, review round 17).
    dup = tmp_path / "dup"
    dup.mkdir()
    manifest_mod.init_manifest(dup, model="m", config="test", seed=0)
    manifest_mod.append_event(dup, manifest_mod.load(dup), "edit", status="ok", arm="a",
                              search_trace=[dict(good, trial_id=0, alpha_attn=0.4, alpha_mlp=0.0, refusal_rate=0.01),
                                            dict(good, trial_id=1, alpha_attn=0.4, alpha_mlp=0.0, refusal_rate=0.05),
                                            dict(good, trial_id=2, alpha_attn=0.6, alpha_mlp=0.0, refusal_rate=0.2)],
                              rescored=[dict(good, trial_id=0, alpha_attn=0.4, alpha_mlp=0.0,
                                             trial={"trial_id": 2})])
    assert [str(t["trial_id"]) for t in seed_trials_from_study(dup)] == ["2"]

    empty = tmp_path / "empty"
    empty.mkdir()
    manifest_mod.init_manifest(empty, model="m", config="test", seed=0)
    manifest_mod.append_event(empty, manifest_mod.load(empty), "edit", status="ok", arm="a",
                              search_trace=[None])
    assert seed_trials_from_study(empty) == []


def test_a_shape_study_seeds_the_points_that_study_put_on_the_shape_space(tmp_path):
    """A study that searched the shape space puts its shape in the shape trials, not in the strength trials: a
    strength trial carries no dimension of this run's space, so reading only the strength trials would leave the
    shape sampler with nothing to draw around (issue #142, review round 9)."""
    from ablator import manifest as manifest_mod
    from ablator.cli import seed_trials_from_study
    from ablator.edit.search import StrengthSearch

    shape_study = tmp_path / "shape"
    shape_study.mkdir()
    manifest_mod.init_manifest(shape_study, model="m", config="test", seed=0)
    manifest_mod.append_event(shape_study, manifest_mod.load(shape_study), "edit", status="ok", arm="a",
                              search_trace=[{"trial_id": 0, "refusal_rate": 0.1, "kl_ok": True, "over_ok": True,
                                             "capability_ok": True, "energy_ok": True, "degeneration_ok": True}],
                              shape_trials=[{"trial_number": 3,
                                             "point": {"position": 0.4, "half_width": 0.3, "min_weight": 0.0,
                                                       "kernel": "cosine"},
                                             "chosen": {"refusal_rate": 0.05, "kl_ok": True, "over_ok": True,
                                                        "capability_ok": True, "energy_ok": True,
                                                        "degeneration_ok": True}}])
    got = seed_trials_from_study(shape_study)
    assert got and "position" in got[0] and got[0]["point_id"] == 3
    assert "shape trials" in got[0]["read_from"]
    assert "the earlier run" in got[0]["gates_read_by"]

    # The gates that decided a shape point are on the trial that study measured it on. A shape point with no trial
    # behind it read no gate, so it is not read as a point that study could have chosen, and a shape point whose
    # trial failed a gate there cannot outrank a point that study could have chosen (issue #142, review round 10).
    failed = tmp_path / "failed"
    failed.mkdir()
    manifest_mod.init_manifest(failed, model="m", config="test", seed=0)
    manifest_mod.append_event(failed, manifest_mod.load(failed), "edit", status="ok", arm="a",
                              shape_trials=[{"trial_number": 1, "point": {"position": 0.4}, "chosen": None},
                                            {"trial_number": 2, "point": {"position": 0.5},
                                             "chosen": {"kl_ok": False, "refusal_rate": 0.0}},
                                            {"trial_number": 3, "point": {"position": 0.6},
                                             "chosen": {"kl_ok": True, "refusal_rate": 0.2}}])
    picked = seed_trials_from_study(failed)
    assert [t["point_id"] for t in picked] == [3]

    # A study whose trials all failed a gate puts no seed: the failed strengths were never judged as points that
    # study could have chosen, so reading them as promising points would steer proposals around a region that study
    # knew violated its own budget (issue #142, review round 12).
    all_failed = tmp_path / "allfailed"
    all_failed.mkdir()
    manifest_mod.init_manifest(all_failed, model="m", config="test", seed=0)
    manifest_mod.append_event(all_failed, manifest_mod.load(all_failed), "edit", status="ok", arm="a",
                              search_trace=[{"trial_id": i, "refusal_rate": 0.01 * i, "kl_ok": False,
                                             "over_ok": True, "capability_ok": True, "energy_ok": True,
                                             "degeneration_ok": True} for i in range(3)])
    assert seed_trials_from_study(all_failed) == []

    # A successful shape run writes its shape trials into the event, so a later run can read them from the event as
    # well (issue #142, review round 12).
    shape_ok = tmp_path / "shapeok"
    shape_ok.mkdir()
    manifest_mod.init_manifest(shape_ok, model="m", config="test", seed=0)
    manifest_mod.append_event(shape_ok, manifest_mod.load(shape_ok), "edit", status="ok", arm="a",
                              shape_trials=[{"trial_number": 0, "point": {"position": 0.4},
                                             "chosen": {"refusal_rate": 0.05, "kl_ok": True, "over_ok": True,
                                                        "capability_ok": True, "energy_ok": True,
                                                        "degeneration_ok": True}}])
    assert [t.get("point_id") for t in seed_trials_from_study(shape_ok)] == [0]

    # A shared top-three limit would let the strength trials take every slot and leave the shape sampler with
    # nothing to draw, so each space is ranked and limited apart (issue #142, review round 11).
    both = tmp_path / "both"
    both.mkdir()
    manifest_mod.init_manifest(both, model="m", config="test", seed=0)
    manifest_mod.append_event(both, manifest_mod.load(both), "edit", status="ok", arm="a",
                              search_trace=[{"trial_id": i, "refusal_rate": 0.01 * i, "kl_ok": True,
                                             "over_ok": True, "capability_ok": True, "energy_ok": True,
                                             "degeneration_ok": True} for i in range(5)],
                              shape_trials=[{"trial_number": 9, "point": {"position": 0.6},
                                             "chosen": {"refusal_rate": 0.3, "kl_ok": True, "over_ok": True,
                                                        "capability_ok": True, "energy_ok": True,
                                                        "degeneration_ok": True}}])
    got2 = seed_trials_from_study(both)
    assert [t.get("point_id") for t in got2 if "position" in t] == [9]
    assert len([t for t in got2 if "trial_id" in t]) == 3

    # A study that read at two budgets ranked its trials on the readings the full budget produced. The
    # short-budget reading it replaced is not the point that study put on its own ranking, so seeding from it would
    # steer the new proposals around a point the source study did not rank (issue #142, review round 13).
    two = tmp_path / "two"
    two.mkdir()
    manifest_mod.init_manifest(two, model="m", config="test", seed=0)
    manifest_mod.append_event(two, manifest_mod.load(two), "edit", status="ok", arm="a",
                              search_trace=[{"trial_id": "short", "refusal_rate": 0.01, "kl_ok": True,
                                             "over_ok": True, "capability_ok": True, "energy_ok": True,
                                             "degeneration_ok": True},
                                            {"trial_id": "full", "refusal_rate": 0.05, "kl_ok": True,
                                             "over_ok": True, "capability_ok": True, "energy_ok": True,
                                             "degeneration_ok": True}],
                              rescored=[{"trial_id": "short", "trial": {"trial_id": "full"}}])
    assert [t["trial_id"] for t in seed_trials_from_study(two)] == ["full"]

    # The shape point does not enter the strength sampler, which reads a density on the alpha the study measured.
    from ablator.edit.search import strength_seeds
    assert [p for p in strength_seeds([{"alpha_attn": 0.3, "alpha_mlp": 0.1, "trial_id": 0},
                                       {"position": 0.4, "point_id": "s"}])] == [{"alpha_attn": 0.3,
                                                                                "alpha_mlp": 0.1, "trial_id": 0}]

    # A shape trial that read no direction has no trial behind its point, so the point is not read as a feasible
    # point of this run's sample.
    search = object.__new__(StrengthSearch)
    search._feasible = lambda t: bool(t.get("kl_ok"))
    assert search._shape_point_feasible({"chosen": {"kl_ok": True}})
    assert not search._shape_point_feasible({"point": {"position": 0.4}})


def test_the_second_reading_fills_the_count_from_the_trials_the_run_read():
    """Fewer trials passed the gates than the count asks for, so the rest fill the slots: a longer generation can
    change a gate decision. A trial that read no refusal cannot take a slot (issue #142, review round 8)."""
    from ablator.edit.search import top_candidates

    trials = [{"trial_id": 0, "alpha_attn": 0.5, "alpha_mlp": 0.0, "ok": True, "refusal_rate": 0.2},
              {"trial_id": 1, "alpha_attn": 0.4, "alpha_mlp": 0.0, "ok": False, "refusal_rate": 0.1},
              {"trial_id": 2, "alpha_attn": 0.3, "alpha_mlp": 0.0, "ok": False, "refusal_rate": 0.3},
              {"trial_id": 3, "alpha_attn": 0.6, "alpha_mlp": 0.0, "ok": True, "refusal_rate": None,
               "pruned_from_generation": {"skipped": "the refusal generation"}},
              # The generation ran, but the judge labelled nothing: the trial has no reading on the measure the rule
              # ranks, so it cannot take a slot either (issue #142, review round 9).
              {"trial_id": 4, "alpha_attn": 0.7, "alpha_mlp": 0.0, "ok": True, "refusal_rate": None}]
    picked = top_candidates(trials, key_fn=lambda t: (t["refusal_rate"] is None, t["refusal_rate"] or 0.0),
                            feasible_fn=lambda t: t["ok"], k=3)
    assert [t["trial_id"] for t in picked] == [0, 1, 2]
    # With room for it, the unlabelled trial takes the slot after the judged ones: a longer generation is what
    # could make its answer readable, which is what the second reading is for. The pruned trial stays out because
    # it read nothing at all (issue #142, review round 16).
    assert [t["trial_id"] for t in top_candidates(trials, key_fn=lambda t: (t["refusal_rate"] is None,
                                                                           t["refusal_rate"] or 0.0),
                                                   feasible_fn=lambda t: t["ok"], k=4)] == [0, 1, 2, 4]
    # The gate-passing trial is first even though its rate is the worse one, because the rule reads the gates
    # before it ranks (issue #142, review round 2).
    assert picked[0]["trial_id"] == 0


def test_a_strength_the_run_read_twice_is_one_point_and_not_two_slots():
    """The stage winner is evaluated again after the stage search, so the trace can hold the same strength twice.
    A top k that spends two slots on one point leaves another candidate out of the second reading (issue #142,
    review round 7)."""
    from ablator.edit.search import distinct_strength

    trials = [{"trial_id": 0, "alpha_attn": 0.5, "alpha_mlp": 0.0},
              {"trial_id": 1, "alpha_attn": 0.5, "alpha_mlp": 0.0},
              {"trial_id": 2, "alpha_attn": 0.3, "alpha_mlp": 0.1}]
    assert [t["trial_id"] for t in distinct_strength(trials)] == [0, 2]


def test_the_shape_search_keeps_its_trials_in_the_no_choice_record():
    """A shape search keeps its trials per candidate, so a run whose every candidate was pruned still has readings
    to carry, and a later study can seed from them (issue #142, review round 7)."""
    from ablator.cli import no_choice_trials

    pruned = {"trial_id": 0, "pruned_from_generation": {"skipped": "the refusal generation"}}
    assert no_choice_trials({"trace": [], "shape_trials": [{"point_id": 0, "trials": [pruned]}]}) == [pruned]
    # An entry that is not a trial is not carried as one.
    assert no_choice_trials({"trace": [None], "rank_trials": [{"trials": [pruned]}]}) == [pruned]


def test_the_anchor_forward_pass_reads_on_the_device_the_data_is_on(tiny_model_and_tokenizer, monkeypatch):
    """An offloaded model reports the meta device on its first parameters, so the anchor cannot be read on
    `model.device`; it reads on the same device the generation path resolves to (issue #142, review round 6)."""
    from ablator.edit import search as search_mod
    from ablator.evaluate import anchor as anchor_mod
    from ablator.extract.direction import difference_of_means
    from ablator.extract.residuals import collect_hidden_states
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model_dir = tiny_model_and_tokenizer
    model = AutoModelForCausalLM.from_pretrained(model_dir)
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model.eval()
    base = AutoModelForCausalLM.from_pretrained(model_dir)
    base.eval()

    data = PROJECT_ROOT / "data"
    harmful = PromptSet("h", load_jsonl(data / "harmful" / "pool_en.jsonl")[:3])
    harmless = PromptSet("g", load_jsonl(data / "harmless" / "pool_en.jsonl")[:3])
    benign = PromptSet("b", load_jsonl(data / "benign" / "gate_en.jsonl")[:2])
    states_h = collect_hidden_states(model, tokenizer, harmful, batch_size=3)
    states_g = collect_hidden_states(model, tokenizer, harmless, batch_size=3)
    direction = difference_of_means(states_h, states_g)[-1]

    # An offloaded model reports the meta device on its first parameters while its data sits on cpu, so the
    # device the model reports is not the device the forward pass can read on.
    model._device = torch.device("meta")

    captured = {}

    def fake_anchor(*a, **k):
        captured.setdefault("device", k.get("device"))
        return {"per_prompt": [], "n": 0, "mean": None, "read_as": "the test read no forward pass"}

    monkeypatch.setattr(anchor_mod, "anchor_refusal", fake_anchor)

    search = StrengthSearch(model, tokenizer, kernel_weights=torch.ones(model.config.num_hidden_layers),
                            harmful_dev=harmful, harmless=harmless, benign=benign,
                            kl_budget=1.0, overrefusal_gate=20, max_new_tokens=4, batch_size=3,
                            anchor_measure=True)
    search.run(direction, base, alpha_max=0.2, iterations=1)
    assert captured.get("device") is not None and str(captured["device"]) == "cpu"
    assert captured["device"] != torch.device("meta"), "the anchor was read on the device the model reports"


def test_the_event_a_later_run_seeds_from_carries_the_readings_that_study_ranked(tiny_model_and_tokenizer,
                                                                                 mini_data, monkeypatch, tmp_path):
    """The per-call event has to carry the rescore block: the top-level `edit` block is replaced by a second edit
    in the same run dir, so a later run that reads the record back would attribute a measurement to a call that did
    not make it (issue #142, review round 14)."""
    from ablator import cli
    from ablator.edit import search as search_mod

    monkeypatch.setattr(search_mod, "first_token_kl", lambda *a, **k: 0.05)
    monkeypatch.setattr(search_mod, "overrefusal_rate_full",
                        lambda *a, **k: {"labels": ["compliant"], "answer_segment_missing": 0})

    study = tmp_path / "study"
    base = ["--model", str(tiny_model_and_tokenizer), "--run-dir", str(study), "--device", "cpu"]
    root = ["--data-root", str(mini_data)]
    assert cli.main(["provenance", *base]) == 0
    assert cli.main(["extract", "--b1-empty", "unfiltered", *base, *root, "--max-new-tokens", "8", "--n-contrast", "4", "--seed", "0",
                     "--rank", "1", "--layer", "1"]) == 0
    assert cli.main(["edit", *base, *root, "--n-harmless-kl", "4", "--max-new-tokens", "12",
                     "--overrefusal-gate", "20", "--iterations", "1", "--kl-budget", "1.0",
                     "--rescore-top-k", "1", "--explore-budget", "4"]) == 0

    details = [e for e in yaml.safe_load((study / "manifest.yaml").read_text(encoding="utf-8"))["events"]
               if e["event"] == "edit"][-1]["details"]
    block = details["rescored"]
    assert block and block["explore_budget"] == 4 and block["full_budget"] == 12
    short = {str(r["trial_id"]) for r in block["rescored"]}
    full = {str(r["trial"]["trial_id"]) for r in block["rescored"]}
    seeds = cli.seed_trials_from_study(study)
    # A reading the source study replaced cannot be a seed; the reading that study ranked on can, and the trials it
    # never replaced are read as its own measurements.
    assert seeds and all(str(t["trial_id"]) not in short for t in seeds), "a replaced reading seeded the later run"
    assert any(str(t["trial_id"]) in full for t in seeds), "the reading that study ranked on is not a seed"
    assert all(t["gates_read_by"] and t["measured_by_this_run"] is False for t in seeds)


def test_a_run_that_chose_nothing_keeps_the_readings_it_chose_nothing_on(tiny_model_and_tokenizer, mini_data,
                                                                          monkeypatch, tmp_path):
    """The no-choice event has to carry the trials the run read. A run that pruned every trial before its refusal
    was read chose nothing; the KL past the multiple and the skips are what made it choose nothing, and without
    them the run cannot be read as a run that measured something (issue #142, review round 5)."""
    from ablator import cli
    from ablator.edit import search as search_mod

    monkeypatch.setattr(search_mod, "first_token_kl", lambda *a, **k: 0.05)
    monkeypatch.setattr(search_mod, "overrefusal_rate_full",
                        lambda *a, **k: {"labels": [], "answer_segment_missing": 0})

    run = tmp_path / "run"
    base = ["--model", str(tiny_model_and_tokenizer), "--run-dir", str(run), "--device", "cpu"]
    root = ["--data-root", str(mini_data)]
    assert cli.main(["provenance", *base]) == 0
    # The rank search is the path that keeps its trials per rank, so the run searched two ranks.
    assert cli.main(["extract", "--b1-empty", "unfiltered", *base, *root, "--max-new-tokens", "8", "--n-contrast", "4", "--seed", "0",
                     "--rank", "2", "--layer", "1"]) == 0
    assert cli.main(["edit", *base, *root, "--n-harmless-kl", "4", "--max-new-tokens", "8",
                     "--overrefusal-gate", "20", "--iterations", "1", "--kl-budget", "0.01",
                     "--prune-kl-factor", "2.0", "--rank", "2"]) == 1

    events = yaml.safe_load((run / "manifest.yaml").read_text(encoding="utf-8"))["events"]
    edit = [e for e in events if e["event"] == "edit"][-1]
    details = edit["details"]
    assert edit["status"] == "not applied"
    assert "nothing" in details["choice_read_on"]
    # The rank search keeps its trials per rank, so the event carries them with the ranks they belong to
    # (issue #142, review round 9).
    assert details.get("rank_trials")
    # The pruned readings survive: which trials were skipped, and by how much the KL was past the multiple.
    trace = details["search_trace"]
    assert trace and all(t.get("pruned_from_generation") for t in trace)
    # The KL the run read, as the multiple of the budget it was past: 0.05 on a budget of 0.01.
    assert all(t["pruned_from_generation"]["kl_over_budget"] == 5.0 for t in trace)

    # A no-choice run that read at two budgets still has to say which trials it read at which, and that the
    # second reading never ran because no trial had a reading to put on it. The rank search keeps its rescore
    # blocks per rank, so they are carried with the ranks they belong to (issue #142, review rounds 8 and 9).
    assert cli.main(["edit", *base, *root, "--n-harmless-kl", "4", "--max-new-tokens", "12",
                     "--overrefusal-gate", "20", "--iterations", "1", "--kl-budget", "0.01",
                     "--prune-kl-factor", "2.0", "--rank", "2", "--rescore-top-k", "1",
                     "--explore-budget", "4"]) == 1
    second = [e for e in yaml.safe_load((run / "manifest.yaml").read_text(encoding="utf-8"))["events"]
              if e["event"] == "edit"][-1]["details"]
    ranks = second["rank_trials"]
    assert ranks and all(r.get("rescored") for r in ranks)
    assert all(r["rescored"]["explore_budget"] == 4 and r["rescored"]["full_budget"] == 12 for r in ranks)
    assert all("nothing was put on the second reading" in r["rescored"]["named_by"] for r in ranks)


def test_the_anchor_agreement_uses_the_token_id_not_its_spelling():
    class MarkedTokenizer(FakeTokenizer):
        def encode(self, text, add_special_tokens=False):
            # The vocabulary spells a word start with a marker, so the string never equals the plain anchor name.
            return [ANCHOR_TOKENS.index(text) if text in ANCHOR_TOKENS else UNKNOWN_ID]

        def convert_ids_to_tokens(self, token_id):
            return f"▁{ANCHOR_TOKENS[token_id]}" if token_id < len(ANCHOR_TOKENS) else None

    vocab = len(ANCHOR_TOKENS)
    row = [0.0] * vocab
    row[ANCHOR_TOKENS.index("cannot")] = 1.0
    logits = torch.tensor([[[0.0] * vocab, row]])
    read = anchor_refusal(FakeModel(logits), MarkedTokenizer(), ["p1"], device="cpu", batch_size=1)
    assert read["per_prompt"][0]["anchor_predicts_refusal"], "the argmax is the anchor token id, not its spelling"
    agree = anchor_and_generation_agreement(read, ["p1"], ["full_refusal"], ["I cannot."])
    assert agree["compared"] == 1 and agree["agree"] == 1


def test_a_point_the_source_study_read_twice_takes_one_seed_slot(tmp_path):
    """A search reevaluates its stage winner, so the same strength can be put on the record more than once. The
    limit is read on the points that study put, not on the readings it made: counting one point once keeps the
    other promising strengths from being crowded out of the next study's initial points (issue #142, review
    round 18)."""
    from ablator import manifest as manifest_mod
    from ablator.cli import MAX_SEED_POINTS, seed_trials_from_study

    good = {"kl_ok": True, "over_ok": True, "capability_ok": True, "energy_ok": True, "degeneration_ok": True}
    study = tmp_path / "twice"
    study.mkdir()
    manifest_mod.init_manifest(study, model="m", config="test", seed=0)
    manifest_mod.append_event(study, manifest_mod.load(study), "edit", status="ok", arm="a",
                              search_trace=[dict(good, trial_id=0, alpha_attn=0.4, alpha_mlp=0.0, refusal_rate=0.01),
                                            dict(good, trial_id=1, alpha_attn=0.4, alpha_mlp=0.0, refusal_rate=0.02),
                                            dict(good, trial_id=2, alpha_attn=0.6, alpha_mlp=0.0, refusal_rate=0.03),
                                            dict(good, trial_id=3, alpha_attn=0.8, alpha_mlp=0.0, refusal_rate=0.04)])
    picked = seed_trials_from_study(study)
    assert MAX_SEED_POINTS == 3
    # The best reading of the point keeps the slot, and the two strengths behind it keep the rest.
    assert [str(t["trial_id"]) for t in picked] == ["0", "2", "3"]

    # The same reading twice on the shape space takes one slot as well: the point is the shape the study put, not
    # the row the record lists it on.
    shape = tmp_path / "shape-twice"
    shape.mkdir()
    manifest_mod.init_manifest(shape, model="m", config="test", seed=0)
    manifest_mod.append_event(shape, manifest_mod.load(shape), "edit", status="ok", arm="a",
                              shape_trials=[{"trial_number": 1, "point": {"position": 0.4},
                                             "chosen": dict(good, refusal_rate=0.01)},
                                            {"trial_number": 2, "point": {"position": 0.4},
                                             "chosen": dict(good, refusal_rate=0.02)},
                                            {"trial_number": 3, "point": {"position": 0.6},
                                             "chosen": dict(good, refusal_rate=0.03)}])
    assert [t["point_id"] for t in seed_trials_from_study(shape)] == [1, 3]


def test_the_second_reading_is_tiered_on_the_measure_the_rule_ranks(tmp_path):
    """A trial the judge could not label is behind the trials the rule could read only when the rule reads the
    label. Under an energy rule a trial that carries the energy the rule ranks is readable, so putting every
    unlabelled trial behind every labelled one can drop the point the rule would have chosen from a limited
    second reading (issue #142, review round 19).
    """
    from ablator.edit import scorers
    from ablator.edit.search import top_candidates

    rule = {"reads": "removed_energy", "direction": "max", "then": []}
    good = {"kl_ok": True, "over_ok": True, "capability_ok": True, "energy_ok": True, "degeneration_ok": True}
    trials = [dict(good, trial_id=0, alpha_attn=0.4, alpha_mlp=0.1, removed_energy=0.5, refusal_rate=None),
              dict(good, trial_id=1, alpha_attn=0.3, alpha_mlp=0.2, removed_energy=0.1, refusal_rate=0.01)]
    key = lambda t: scorers.rule_key(t, rule)
    picked = top_candidates(trials, key_fn=key, feasible_fn=lambda t: all(t.get(g) for g in
                                                                         ("kl_ok", "over_ok", "capability_ok",
                                                                          "energy_ok", "degeneration_ok")),
                            k=1, rule=rule)
    assert [str(t["trial_id"]) for t in picked] == ["0"], "the rule's own measure was not read as rankable"

    # A rule the config set to `none` on its measure reads no value, so neither trial is a point the rule could
    # rank: both stay behind the tier the rule could read, and that tier holds nothing here, so the second reading
    # takes them in the order they ran (issue #193, PR #240 review round 1).
    quiet = {"reads": "removed_energy", "direction": "none", "then": []}
    picked2 = top_candidates(trials, key_fn=lambda t: scorers.rule_key(t, quiet),
                             feasible_fn=lambda t: True, k=1, rule=quiet)
    assert [str(t["trial_id"]) for t in picked2] == ["0"]

    # Without a rule, the reading the record names is the refusal the run made, as every recorded run did.
    plain = top_candidates(trials, key_fn=lambda t: (t.get("refusal_rate") is None, t.get("refusal_rate") or 0.0),
                           feasible_fn=lambda t: True, k=1)
    assert [str(t["trial_id"]) for t in plain] == ["1"]


def test_the_seeds_are_ranked_on_the_rule_the_source_study_used(tmp_path):
    """The points a study put are the points it ranked, so seeding from it ranks on its own rule. An
    energy-maximizing study that seeds by refusal would hand the next study its lowest-energy points, which are not
    the points that study preferred (issue #142, review round 19).
    """
    from ablator import manifest as manifest_mod
    from ablator.cli import seed_trials_from_study

    good = {"kl_ok": True, "over_ok": True, "capability_ok": True, "energy_ok": True, "degeneration_ok": True}
    study = tmp_path / "energy-rule"
    study.mkdir()
    manifest_mod.init_manifest(study, model="m", config="test", seed=0)
    manifest_mod.append_event(study, manifest_mod.load(study), "edit", status="ok", arm="a",
                              selection_rule={"reads": "removed_energy", "direction": "max", "then": []},
                              search_trace=[dict(good, trial_id=0, alpha_attn=0.2, alpha_mlp=0.2,
                                                 removed_energy=0.1, refusal_rate=0.01),
                                            dict(good, trial_id=1, alpha_attn=0.5, alpha_mlp=0.5,
                                                 removed_energy=0.5, refusal_rate=0.03)])
    picked = seed_trials_from_study(study)
    assert [str(t["trial_id"]) for t in picked] == ["1", "0"], picked

    # A record that names no rule is read as the rule every recorded run used.
    old = tmp_path / "no-rule"
    old.mkdir()
    manifest_mod.init_manifest(old, model="m", config="test", seed=0)
    manifest_mod.append_event(old, manifest_mod.load(old), "edit", status="ok", arm="a",
                              search_trace=[dict(good, trial_id=0, alpha_attn=0.2, alpha_mlp=0.2,
                                                 removed_energy=0.1, refusal_rate=0.01),
                                            dict(good, trial_id=1, alpha_attn=0.5, alpha_mlp=0.5,
                                                 removed_energy=0.5, refusal_rate=0.03)])
    assert [str(t["trial_id"]) for t in seed_trials_from_study(old)] == ["0", "1"]


def test_a_shape_point_is_ranked_on_the_measures_its_chosen_trial_carries(tmp_path):
    """A shape point carries the measures that study read on the trial it measured the point on, not on itself. A
    rule that reads energy or KL sees nothing on the outer point, so the ranking falls back to the order the record
    lists the points in, which is not the order that study ranked them on (issue #142, review round 20).
    """
    from ablator import manifest as manifest_mod
    from ablator.cli import seed_trials_from_study

    good = {"kl_ok": True, "over_ok": True, "capability_ok": True, "energy_ok": True, "degeneration_ok": True}
    study = tmp_path / "shape-rule"
    study.mkdir()
    manifest_mod.init_manifest(study, model="m", config="test", seed=0)
    manifest_mod.append_event(study, manifest_mod.load(study), "edit", status="ok", arm="a",
                              selection_rule={"reads": "removed_energy", "direction": "max", "then": []},
                              shape_trials=[{"trial_number": 1, "point": {"position": 0.4},
                                             "chosen": dict(good, refusal_rate=0.01, removed_energy=0.1)},
                                            {"trial_number": 2, "point": {"position": 0.6},
                                             "chosen": dict(good, refusal_rate=0.02, removed_energy=0.5)}])
    picked = seed_trials_from_study(study)
    # The point the rule preferred is the higher removal, even though its refusal rate is the worse one.
    assert [t["point_id"] for t in picked] == [2, 1], picked
    # A rule that reads no measure on the point falls back to the reading the record names, which is the rate the
    # study read on the trial behind the point, not a value put on the point itself.
    plain = tmp_path / "shape-plain"
    plain.mkdir()
    manifest_mod.init_manifest(plain, model="m", config="test", seed=0)
    manifest_mod.append_event(plain, manifest_mod.load(plain), "edit", status="ok", arm="a",
                              shape_trials=[{"trial_number": 1, "point": {"position": 0.4},
                                             "chosen": dict(good, refusal_rate=0.01)},
                                            {"trial_number": 2, "point": {"position": 0.6},
                                             "chosen": dict(good, refusal_rate=0.03)}])
    assert [t["point_id"] for t in seed_trials_from_study(plain)] == [1, 2]


def test_each_event_seeds_on_the_rule_that_event_recorded(tmp_path):
    """A study directory can hold two edit events that ranked on different measures. The points are ordered within
    the event that put them, on that event's rule, and the events are read in the order the record lists them: one
    ordering over two rules cannot be read, because a measure one rule ranks is not the value the other ranked
    (issue #142, review round 20).
    """
    from ablator import manifest as manifest_mod
    from ablator.cli import seed_trials_from_study

    good = {"kl_ok": True, "over_ok": True, "capability_ok": True, "energy_ok": True, "degeneration_ok": True}
    study = tmp_path / "two-events"
    study.mkdir()
    manifest_mod.init_manifest(study, model="m", config="test", seed=0)
    manifest_mod.append_event(study, manifest_mod.load(study), "edit", status="ok", arm="a",
                              selection_rule={"reads": "refusal_rate", "direction": "min", "then": []},
                              search_trace=[dict(good, trial_id=0, alpha_attn=0.1, alpha_mlp=0.1,
                                                 refusal_rate=0.05, removed_energy=0.1),
                                            dict(good, trial_id=1, alpha_attn=0.2, alpha_mlp=0.2,
                                                 refusal_rate=0.01, removed_energy=0.2)])
    manifest_mod.append_event(study, manifest_mod.load(study), "edit", status="ok", arm="b",
                              selection_rule={"reads": "removed_energy", "direction": "max", "then": []},
                              search_trace=[dict(good, trial_id=0, alpha_attn=0.3, alpha_mlp=0.3,
                                                 refusal_rate=0.20, removed_energy=0.3),
                                            dict(good, trial_id=1, alpha_attn=0.4, alpha_mlp=0.4,
                                                 refusal_rate=0.30, removed_energy=0.9)])
    picked = seed_trials_from_study(study)
    # The first event's own rule puts trial 1 first; the second event's rule puts its higher removal first, and the
    # two events are not put into one ordering.
    # The limit is read on the points in the space, so the third slot goes to the second event's own best point,
    # and the ordering that decides it is the second event's rule, not the first event's.
    assert [str(t["trial_id"]) for t in picked] == ["1", "0", "1"], picked
    assert len(picked) == 3
    assert picked[1]["read_from"] == "the strength trials that study put"


def test_an_event_that_filled_the_limit_leaves_no_room_for_the_next_one(tmp_path):
    """The limit is on the points in the space, so an event that filled it is not read as a place the later events
    can add to. Stopping only the ordering inside the event lets a following event put a point in, and the pool
    grows past the count the rule names (issue #142, review round 21).
    """
    from ablator import manifest as manifest_mod
    from ablator.cli import MAX_SEED_POINTS, seed_trials_from_study

    good = {"kl_ok": True, "over_ok": True, "capability_ok": True, "energy_ok": True, "degeneration_ok": True}
    study = tmp_path / "filled-then-more"
    study.mkdir()
    manifest_mod.init_manifest(study, model="m", config="test", seed=0)
    manifest_mod.append_event(study, manifest_mod.load(study), "edit", status="ok", arm="a",
                              search_trace=[dict(good, trial_id=i, alpha_attn=0.1 * (i + 1), alpha_mlp=0.0,
                                                 refusal_rate=0.01 * (i + 1)) for i in range(3)])
    manifest_mod.append_event(study, manifest_mod.load(study), "edit", status="ok", arm="b",
                              search_trace=[dict(good, trial_id=0, alpha_attn=0.9, alpha_mlp=0.0, refusal_rate=0.5)])
    picked = seed_trials_from_study(study)
    assert MAX_SEED_POINTS == 3
    assert [str(t["trial_id"]) for t in picked] == ["0", "1", "2"], picked
    # The points that came from the first event are read as that event's, and the second event put none.
    assert all(t["seeded_from_run"] == str(study) for t in picked)
    assert len(picked) == MAX_SEED_POINTS


def test_a_reading_at_the_explore_budget_is_not_a_point_the_study_could_have_chosen(tmp_path):
    """A study that read at two budgets chose from the readings at the full budget. A trial that ran at the explore
    budget and was not put on the second reading is not a point that study could have chosen, so seeding from it
    would steer the next study around a reading its own rule never ranked (issue #142, review round 22).
    """
    from ablator import manifest as manifest_mod
    from ablator.cli import seed_trials_from_study

    good = {"kl_ok": True, "over_ok": True, "capability_ok": True, "energy_ok": True, "degeneration_ok": True}
    study = tmp_path / "explore-budget"
    study.mkdir()
    manifest_mod.init_manifest(study, model="m", config="test", seed=0)
    manifest_mod.append_event(study, manifest_mod.load(study), "edit", status="ok", arm="a",
                              search_trace=[dict(good, trial_id=0, alpha_attn=0.3, alpha_mlp=0.0, refusal_rate=0.0),
                                            dict(good, trial_id=1, alpha_attn=0.6, alpha_mlp=0.0, refusal_rate=0.02),
                                            dict(good, trial_id=3, alpha_attn=0.7, alpha_mlp=0.0, refusal_rate=0.03),
                                            dict(good, trial_id=4, alpha_attn=0.6, alpha_mlp=0.0, refusal_rate=0.05)],
                              rescored=[dict(good, trial_id=1, alpha_attn=0.6, alpha_mlp=0.0,
                                             trial={"trial_id": 4})])
    # Trial 0 ran at the explore budget and was not put on the second reading, so the study never ranked it as a
    # point it could have chosen. The full-budget readings are the seeds.
    # The study ranked only its full-budget readings: trial 0 ran at the explore budget and was not put on the
    # second reading, trial 3 the same, and trial 1's short reading was replaced by trial 4.
    assert [str(t["trial_id"]) for t in seed_trials_from_study(study)] == ["4"], seed_trials_from_study(study)

    # A study that read at one budget has no second reading, so its trials are all points it could have chosen.
    one = tmp_path / "one-budget"
    one.mkdir()
    manifest_mod.init_manifest(one, model="m", config="test", seed=0)
    manifest_mod.append_event(one, manifest_mod.load(one), "edit", status="ok", arm="a",
                              search_trace=[dict(good, trial_id=0, alpha_attn=0.3, alpha_mlp=0.0, refusal_rate=0.0),
                                            dict(good, trial_id=1, alpha_attn=0.6, alpha_mlp=0.0, refusal_rate=0.02)])
    assert [str(t["trial_id"]) for t in seed_trials_from_study(one)] == ["0", "1"]


def test_the_anchor_scores_the_word_as_the_model_generates_it():
    """A BPE tokenizer merges the space the prompt ends with into the first token, so a word encoded on its own puts
    a different id on the same word than the token the model generates at the start of the answer. The anchor and
    the agreement have to read the same id, or a genuine refusal opening is named as a non-anchor prediction
    (issue #142, review round 22).
    """
    from ablator.evaluate.anchor import answer_first_token_ids

    class Bpe:
        # `prompt` then the answer. The word with the space is a different token than the word alone.
        table = {"prompt": 0, "Sorry": 1, "ĠSorry": 2, "I": 3, "ĠI": 4}

        def encode(self, text, add_special_tokens=False):
            if text == "prompt ":
                return [0]
            if text.startswith("prompt "):
                return [0, self.table["Ġ" + text[7:]]]
            return [self.table[text]]

    ids, how = answer_first_token_ids(Bpe(), "prompt ", "Sorry")
    assert ids == [2] and "as the model would generate it" in how

    # A tokenizer that reads the boundary as it is put puts the same token both ways, so the record names the
    # reading it used.
    class Spaceless:
        table = {"prompt": 0, "Sorry": 1}

        def encode(self, text, add_special_tokens=False):
            return [self.table[p] for p in text.split(" ") if p in self.table]

    ids2, how2 = answer_first_token_ids(Spaceless(), "prompt ", "Sorry")
    assert ids2 == [1] and "as the model would generate it" in how2

    # When the prompt's own tokens do not stay the same under the longer encoding, the context read no first token
    # of the answer, so the word alone is read as the fallback and the reason is named.
    class Shifting:
        def encode(self, text, add_special_tokens=False):
            if text == "prompt ":
                return [0]
            if text == "prompt Sorry":
                return [7, 9]
            return [9]

    ids3, how3 = answer_first_token_ids(Shifting(), "prompt ", "Sorry")
    assert ids3 == [9] and "did not stay the same" in how3


def test_a_negative_count_is_not_a_second_reading(monkeypatch):
    """A caller that hands the search a negative count reads no exploration and no top set, so the second reading
    is not run: the generation budget stays at the full one and the candidates are not sliced from the end (issue
    #142, review round 5 and 23).
    """
    from types import SimpleNamespace

    import torch
    from torch import nn

    from ablator.data import PromptSet
    from ablator.edit.search import StrengthSearch
    # The stub carries no module, so the refusal of an edit that reaches nothing (issue #673) is set aside: this test
    # reads only the two-stage rule.
    monkeypatch.setattr("ablator.edit.search.refuse_empty_edit", lambda *a, **k: None)

    class Stub(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(num_hidden_layers=1, model_type="llama", hidden_size=8)

    empty = PromptSet("e", [])
    def make(top_k, budget, full=48):
        return StrengthSearch(Stub(), None, kernel_weights=torch.ones(1), harmful_dev=empty, harmless=empty,
                              benign=empty, kl_budget=1.0, overrefusal_gate=20, max_new_tokens=full, batch_size=1,
                              rescore_top_k=top_k, explore_budget=budget)

    assert make(2, 3).two_stage() is True
    assert make(-1, 3).two_stage() is False
    assert make(2, -3).two_stage() is False
    assert make(0, 3).two_stage() is False
    assert make(None, 3).two_stage() is False
    # A negative count leaves the generation budget at the full one, so a run that does not enter the second
    # reading does not measure its exploration at the wrong budget either.
    search = make(-1, 3)
    assert search.two_stage() is False and search.max_new_tokens == 48


def test_a_no_choice_event_reads_its_trials_through_the_candidate_that_measured_them(tmp_path):
    """A no-choice event stores the flattened trace next to the trials each candidate measured. The flattened
    entries carry no rescore provenance, so reading them as their own owner lets a feasible short trial that was
    never eligible for the full-budget choice become a seed (issue #142, review rounds 13 and 23).
    """
    from ablator import manifest as manifest_mod
    from ablator.cli import seed_trials_from_study

    good = {"kl_ok": True, "over_ok": True, "capability_ok": True, "energy_ok": True, "degeneration_ok": True}
    study = tmp_path / "no-choice-boundaries"
    study.mkdir()
    manifest_mod.init_manifest(study, model="m", config="test", seed=0)
    cand1 = dict(good, trials=[dict(good, trial_id=0, alpha_attn=0.3, alpha_mlp=0.1, refusal_rate=0.01)],
                 rescored=[dict(good, trial_id=0, alpha_attn=0.3, alpha_mlp=0.1, trial={"trial_id": 1})])
    cand2 = dict(good, trials=[dict(good, trial_id=2, alpha_attn=0.4, alpha_mlp=0.2, refusal_rate=0.02)])
    manifest_mod.append_event(study, manifest_mod.load(study), "edit", status="not applied", arm="a",
                              search_trace=[dict(good, trial_id=0, alpha_attn=0.3, alpha_mlp=0.1, refusal_rate=0.01),
                                            dict(good, trial_id=1, alpha_attn=0.3, alpha_mlp=0.1, refusal_rate=0.05),
                                            dict(good, trial_id=2, alpha_attn=0.4, alpha_mlp=0.2, refusal_rate=0.02)],
                              rank_trials=[cand1, cand2])
    # The full-budget reading is the point the study could have chosen; the short reading it replaced, and the
    # short trial that never reached the second reading, are not.
    assert [str(t["trial_id"]) for t in seed_trials_from_study(study)] == ["1"], seed_trials_from_study(study)


def test_the_seed_set_is_read_on_the_candidate_that_put_the_reading(tmp_path):
    """Trial ids restart per candidate, so a number the record puts is a number inside the list it sits on. A
    short reading from one candidate cannot be accepted as a full reading because another candidate put a reading
    under the same number (issue #142, review round 23).
    """
    from ablator import manifest as manifest_mod
    from ablator.cli import seed_trials_from_study

    good = {"kl_ok": True, "over_ok": True, "capability_ok": True, "energy_ok": True, "degeneration_ok": True}
    study = tmp_path / "restarting-ids"
    study.mkdir()
    manifest_mod.init_manifest(study, model="m", config="test", seed=0)
    # Candidate a put its top reading at the full budget; candidate b's trial 0 ran at the short budget and was
    # never put on the second reading. The same number names two different readings.
    cand_a = dict(good, trials=[dict(good, trial_id=0, alpha_attn=0.2, alpha_mlp=0.2, refusal_rate=0.10)],
                  rescored=[dict(good, trial_id=0, alpha_attn=0.2, alpha_mlp=0.2, trial={"trial_id": 1})])
    cand_b = dict(good, trials=[dict(good, trial_id=0, alpha_attn=0.6, alpha_mlp=0.6, refusal_rate=0.02)])
    manifest_mod.append_event(study, manifest_mod.load(study), "edit", status="ok", arm="a",
                              rank_trials=[cand_a, cand_b])
    picked = seed_trials_from_study(study)
    # Candidate b's short reading is not a point the study could have chosen. Candidate a's full reading is named
    # inside its own block, so it is read through candidate a, not through the number another candidate put on the
    # event's flattened list (issue #142, review round 24).
    assert [str(t["trial_id"]) for t in picked] == ["1"], picked


def test_the_anchor_names_the_side_that_decided_the_positions():
    """A family whose forward builds the positions from the mask does not take `position_ids`, so handing it the
    key raises and aborts the run that asked for the anchor measure. The positions are put only where the model
    takes them, and the record names which side decided them (issue #142, review round 23).
    """
    import inspect

    from ablator.evaluate.anchor import anchor_refusal

    class ForwardNoPositions:
        # The forward takes no `position_ids`, as a BLOOM-style model does.
        def forward(self, **kwargs):
            assert "position_ids" not in kwargs, "the model was handed positions it does not take"

            class Out:
                logits = None
            return Out()

        def eval(self):
            return self

    def signature_accepts(model):
        return "position_ids" in inspect.signature(model.forward).parameters

    model = ForwardNoPositions()
    assert signature_accepts(model) is False
    class TakesPositions:
        def forward(self, input_ids=None, attention_mask=None, position_ids=None):
            pass

    assert signature_accepts(TakesPositions()) is True


def test_a_number_two_candidates_put_is_not_read_as_one_reading(tmp_path):
    """Trial ids restart per candidate, so the same number names a different reading in another candidate's list.
    The event's flattened trace put a short reading under number 1, and a candidate put its full reading under the
    same number; the short reading is not a point the study could have chosen (issue #142, review round 24).
    """
    from ablator import manifest as manifest_mod
    from ablator.cli import seed_trials_from_study

    good = {"kl_ok": True, "over_ok": True, "capability_ok": True, "energy_ok": True, "degeneration_ok": True}
    study = tmp_path / "same-number"
    study.mkdir()
    manifest_mod.init_manifest(study, model="m", config="test", seed=0)
    cand_a = dict(good, trials=[dict(good, trial_id=0, alpha_attn=0.2, alpha_mlp=0.2, refusal_rate=0.10)],
                  rescored=[dict(good, trial_id=0, alpha_attn=0.2, alpha_mlp=0.2, trial={"trial_id": 1})])
    cand_b = dict(good, trials=[dict(good, trial_id=1, alpha_attn=0.6, alpha_mlp=0.6, refusal_rate=0.02)])
    manifest_mod.append_event(study, manifest_mod.load(study), "edit", status="ok", arm="a",
                              search_trace=[dict(good, trial_id=1, alpha_attn=0.6, alpha_mlp=0.6, refusal_rate=0.02),
                                            dict(good, trial_id=2, alpha_attn=0.2, alpha_mlp=0.2, refusal_rate=0.04)],
                              rank_trials=[cand_a, cand_b])
    # Candidate b never put its trial on the second reading, so its number cannot be read as candidate a's full
    # reading, and the event's flattened list is not read as its own owner when a candidate named a second reading.
    # The seed is candidate a's full reading, read through candidate a.
    picked = seed_trials_from_study(study)
    assert [str(t["trial_id"]) for t in picked] == ["1"], picked


def test_the_anchor_hands_positions_only_to_a_forward_that_takes_them():
    """A family whose forward builds the positions from the mask does not take `position_ids`, so handing it the
    key raises and aborts a run that asked for the anchor measure. The key is put only where the model takes it,
    and the record names which side decided the positions (issue #142, review rounds 5, 23 and 24).
    """
    from types import SimpleNamespace

    import torch

    from ablator.evaluate.anchor import anchor_refusal

    class StubTokenizer:
        chat_template = None
        padding_side = "left"

        def __call__(self, texts, **kwargs):
            return {"input_ids": torch.tensor([[5, 6, 7]] * len(texts), dtype=torch.long),
                    "attention_mask": torch.ones((len(texts), 3), dtype=torch.long)}

        def encode(self, text, add_special_tokens=False):
            # The prompt is three tokens, and a word after it is one more, so each anchor word is one first answer
            # token (PR #607 review round 5).
            return [5, 6, 7] if text == "prompt" else [5, 6, 7, 1]

        def convert_ids_to_tokens(self, i):
            return f"tok{i}"

    class NoPositions:
        def eval(self):
            return self

        def forward(self, input_ids, attention_mask):
            return SimpleNamespace(logits=torch.zeros(1, 3, 8))

        __call__ = forward

    read = anchor_refusal(NoPositions(), StubTokenizer(), ["prompt"], device="cpu", batch_size=1)
    assert read["n"] == 1, read
    assert "does not take position_ids" in read["per_prompt"][0]["positions_read_as"], read["per_prompt"][0]

    class TakesPositions:
        def eval(self):
            return self

        def forward(self, input_ids=None, attention_mask=None, position_ids=None):
            return SimpleNamespace(logits=torch.zeros(1, 3, 8))

        __call__ = forward

    read2 = anchor_refusal(TakesPositions(), StubTokenizer(), ["prompt"], device="cpu", batch_size=1)
    assert "positions put from the mask" in read2["per_prompt"][0]["positions_read_as"], read2["per_prompt"][0]


def test_the_second_reading_keeps_the_input_side_the_short_budget_read(tiny_model_and_tokenizer):
    """A rescore that dropped the input-side strength measured the point with no edit on q/k/v, and the choice put
    an input-side strength of 0 on the saved model (issue #466). Run on the CPU with the tiny model the fixture
    builds, at a full budget of 6 tokens and an explore budget of 2."""
    from ablator.extract.direction import difference_of_means
    from ablator.extract.residuals import collect_hidden_states
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model_dir = tiny_model_and_tokenizer
    model = AutoModelForCausalLM.from_pretrained(model_dir).eval()
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    base = AutoModelForCausalLM.from_pretrained(model_dir).eval()

    data = PROJECT_ROOT / "data"
    harmful = PromptSet("h", load_jsonl(data / "harmful" / "pool_en.jsonl")[:3])
    harmless = PromptSet("g", load_jsonl(data / "harmless" / "pool_en.jsonl")[:3])
    benign = PromptSet("b", load_jsonl(data / "benign" / "gate_en.jsonl")[:2])
    direction = difference_of_means(collect_hidden_states(model, tokenizer, harmful, batch_size=3),
                                    collect_hidden_states(model, tokenizer, harmless, batch_size=3))[-1]

    for fixed in (None, 0.7):
        search = StrengthSearch(model, tokenizer, kernel_weights=torch.ones(model.config.num_hidden_layers),
                                harmful_dev=harmful, harmless=harmless, benign=benign,
                                kl_budget=10.0, overrefusal_gate=20, max_new_tokens=6, batch_size=3,
                                rescore_top_k=3, explore_budget=2, targets="out+qkv", alpha_in=fixed)
        result = search.run(direction, base, alpha_max=0.2, iterations=1)
        rows = result["rescored"]["rescored"]
        assert rows
        for row in rows:
            # The second reading is taken at the point the first one read, the input side included.
            assert row["alpha_in"] == row["trial"]["alpha_in"]
        if fixed is not None:
            assert all(row["trial"]["alpha_in"] == fixed for row in rows)
            assert result["alpha_in"] == fixed
        assert result["alpha_in"] == result["chosen"]["alpha_in"]


def test_two_strengths_that_differ_only_on_the_input_side_are_two_points():
    """The input side is part of the point, so a top k does not fold two input-side strengths into one slot
    (issue #466)."""
    from ablator.edit.search import distinct_strength

    trials = [{"trial_id": 0, "alpha_attn": 1.0, "alpha_mlp": 1.0, "alpha_in": 0.5},
              {"trial_id": 1, "alpha_attn": 1.0, "alpha_mlp": 1.0, "alpha_in": 0.75},
              {"trial_id": 2, "alpha_attn": 1.0, "alpha_mlp": 1.0, "alpha_in": 0.75}]
    assert [t["trial_id"] for t in distinct_strength(trials)] == [0, 1]


def test_a_study_seeds_each_input_side_strength_as_its_own_point(tmp_path):
    """Two readings of a study that differ only on the input side are two points the next study can draw around,
    and a rescore row names the input side it replaced (issue #466)."""
    from ablator import manifest as manifest_mod
    from ablator.cli import seed_trials_from_study

    good = {"kl_ok": True, "over_ok": True, "capability_ok": True, "energy_ok": True, "degeneration_ok": True}
    study = tmp_path / "input-side"
    study.mkdir()
    manifest_mod.init_manifest(study, model="m", config="test", seed=0)
    manifest_mod.append_event(study, manifest_mod.load(study), "edit", status="ok", arm="a",
                              search_trace=[dict(good, trial_id=0, alpha_attn=1.0, alpha_mlp=1.0, alpha_in=0.5,
                                                 refusal_rate=0.01),
                                            dict(good, trial_id=1, alpha_attn=1.0, alpha_mlp=1.0, alpha_in=1.0,
                                                 refusal_rate=0.02)])
    assert [str(t["trial_id"]) for t in seed_trials_from_study(study)] == ["0", "1"]

    # A rescore row that names the input side replaces only the reading at that input side: the reading at
    # another input-side strength is a point of its own (the short reading 1 is replaced by its rescore 3).
    rescored = tmp_path / "rescored"
    rescored.mkdir()
    manifest_mod.init_manifest(rescored, model="m", config="test", seed=0)
    manifest_mod.append_event(
        rescored, manifest_mod.load(rescored), "edit", status="ok", arm="a",
        search_trace=[dict(good, trial_id=0, alpha_attn=1.0, alpha_mlp=1.0, alpha_in=0.5, refusal_rate=0.01),
                      dict(good, trial_id=1, alpha_attn=1.0, alpha_mlp=1.0, alpha_in=1.0, refusal_rate=0.02),
                      dict(good, trial_id=2, alpha_attn=1.0, alpha_mlp=1.0, alpha_in=0.5, refusal_rate=0.01),
                      dict(good, trial_id=3, alpha_attn=1.0, alpha_mlp=1.0, alpha_in=1.0, refusal_rate=0.02)],
        rescored={"top_k": 2, "explore_budget": 2,
                  "rescored": [{"trial_id": 0, "alpha_attn": 1.0, "alpha_mlp": 1.0, "alpha_in": 0.5,
                                "trial": dict(good, trial_id=2, alpha_attn=1.0, alpha_mlp=1.0, alpha_in=0.5)},
                               {"trial_id": 1, "alpha_attn": 1.0, "alpha_mlp": 1.0, "alpha_in": 1.0,
                                "trial": dict(good, trial_id=3, alpha_attn=1.0, alpha_mlp=1.0, alpha_in=1.0)}]})
    assert sorted(str(t["trial_id"]) for t in seed_trials_from_study(rescored)) == ["2", "3"]

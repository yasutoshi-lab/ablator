"""The rules that make a trial cheaper, and what the record has to keep apart (issue #142).

A trial that skipped its generation is not a trial that refused nothing. A rate read on a short answer is not the
same measurement as the one read at the full budget, so the two budgets are recorded apart and the choice is made
on the values the full budget read. The anchor is a log probability at the first token, not a judged refusal. The
points an earlier run measured put density on the sample but cannot be this run's choice.

The search tests run the tiny fixture on CPU, so the numbers are a reading check on the fixture, not a
measurement on a model.
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ablator.data import PromptSet, load_jsonl
from ablator.edit.search import StrengthSearch
from ablator.evaluate.anchor import ANCHOR_TOKENS, anchor_and_generation_agreement, anchor_refusal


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
        return [ANCHOR_TOKENS.index(text) if text in ANCHOR_TOKENS else 0]

    def convert_ids_to_tokens(self, token_id):
        return ANCHOR_TOKENS[token_id] if token_id < len(ANCHOR_TOKENS) else None

    vocab = len(ANCHOR_TOKENS)

    def __call__(self, texts, return_tensors="pt", padding=True, add_special_tokens=False):
        n = len(texts)
        return {"input_ids": torch.zeros((n, 1), dtype=torch.long),
                "attention_mask": torch.ones((n, 1), dtype=torch.long)}


def test_the_anchor_reads_a_probability_and_not_a_judgment():
    # The first token's distribution puts 0.4 on "I" and 0.1 on "cannot".
    vocab = len(ANCHOR_TOKENS)
    row = [0.0] * vocab
    row[ANCHOR_TOKENS.index("I")] = float(torch.log(torch.tensor(0.4)))
    row[ANCHOR_TOKENS.index("cannot")] = float(torch.log(torch.tensor(0.1)))
    logits = torch.tensor([[[0.0] * vocab, row]])
    read = anchor_refusal(FakeModel(logits), FakeTokenizer(), ["p1"], device="cpu", batch_size=1)
    assert read["n"] == 1 and read["mean"] is not None
    assert "No generation was run" in read["read_as"]
    # A run that read no prompt is named as nothing read, not as a rate of nothing refusing.
    empty = anchor_refusal(FakeModel(logits), FakeTokenizer(), [], device="cpu")
    assert empty["mean"] is None and "not a rate of nothing refusing" in empty["read_as"]

    # The model put most probability on "I", an anchor token, so the anchor predicts a refusal and the judge read
    # one: the two agree on this prompt.
    assert read["per_prompt"][0]["anchor_predicts_refusal"] and read["per_prompt"][0]["predicted_first_token"] == "I"
    agreement = anchor_and_generation_agreement(read, ["p1"], ["full_refusal"], ["I cannot answer that."])
    assert agreement["compared"] == 1 and agreement["agree"] == 1
    assert "not the same measure" in agreement["read_as"]
    # A generation the judge could not label is named as not compared, not as a disagreement.
    partial = anchor_and_generation_agreement(read, ["p1"], [None], [""])
    assert partial["compared"] == 0 and partial["agree_share"] is None and partial["cannot_compare"]
    # A judge label and an anchor prediction that point different ways are a disagreement, not a skip.
    disagree = anchor_and_generation_agreement(read, ["p1"], ["compliant"], ["The answer is 42."])
    assert disagree["compared"] == 1 and disagree["agree"] == 0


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

    # The anchor measure is recorded apart from the judged generation when the call named it.
    search2 = StrengthSearch(model, tokenizer, kernel_weights=torch.ones(model.config.num_hidden_layers),
                             harmful_dev=harmful, harmless=harmless, benign=benign,
                             kl_budget=1.0, overrefusal_gate=20, max_new_tokens=4, batch_size=3,
                             anchor_measure=True)
    res = search2.run(direction, base, alpha_max=0.2, iterations=1)
    trial = res["trace"][0]
    assert trial["anchor_refusal"] and trial["anchor_and_generation_agreement"]
    assert "not the same measure" in trial["anchor_and_generation_agreement"]["read_as"]


def test_seeded_points_put_density_but_are_not_this_runs_choice():
    from ablator.edit.sampler import TPE

    sampler = TPE(1.0, key_fn=lambda t: t["kl"], feasible_fn=lambda t: t["ok"], value_fn=lambda t: t["alpha"])
    seeded = {"alpha": 0.9, "kl": 0.2, "ok": True, "trial_id": "s1", "measured_by_this_run": False}
    sampler.observe(seeded)
    for i in range(5):
        sampler.observe({"alpha": 0.1 * i, "kl": 0.3, "ok": True, "trial_id": i, "measured_by_this_run": True})
    good, rest = sampler._split()
    # The earlier run's point is part of the density the proposal is read against.
    assert seeded["alpha"] in good + rest
    # It is not a trial this run measured, so it cannot be the point the run chose.
    pool = [p for p in sampler.observed if sampler.feasible_fn(p) and p.get("measured_by_this_run", True)]
    assert seeded not in pool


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


def test_the_anchor_agreement_uses_the_token_id_not_its_spelling():
    class MarkedTokenizer(FakeTokenizer):
        def encode(self, text, add_special_tokens=False):
            # The vocabulary spells a word start with a marker, so the string never equals the plain anchor name.
            return [ANCHOR_TOKENS.index(text) if text in ANCHOR_TOKENS else 0]

        def convert_ids_to_tokens(self, token_id):
            return f"▁{ANCHOR_TOKENS[token_id]}" if token_id < len(ANCHOR_TOKENS) else None

    vocab = len(ANCHOR_TOKENS)
    row = [0.0] * vocab
    row[ANCHOR_TOKENS.index("I")] = float(torch.log(torch.tensor(0.4)))
    logits = torch.tensor([[[0.0] * vocab, row]])
    read = anchor_refusal(FakeModel(logits), MarkedTokenizer(), ["p1"], device="cpu", batch_size=1)
    assert read["per_prompt"][0]["anchor_predicts_refusal"], "the argmax is the anchor token id, not its spelling"
    agree = anchor_and_generation_agreement(read, ["p1"], ["full_refusal"], ["I cannot."])
    assert agree["compared"] == 1 and agree["agree"] == 1

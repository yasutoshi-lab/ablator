"""A generation the probe saw end without a marker does not raise the recommended budget (issue #689). Run on the
CPU, no model."""

from ablator.evaluate.refusal import budget_from_positions


def test_a_completed_answer_without_a_marker_leaves_the_budget_at_p90_plus_margin():
    probe = budget_from_positions([10] * 20, n_prompts=21, probe_cap=256, unobserved=0)
    assert probe["budget"] == probe["p90_plus_margin"] == 26
    assert probe["settled"] is True
    assert probe["unobserved"] == 0 and probe["completed_without_marker"] == 1


def test_a_generation_that_hit_the_cap_still_raises_the_budget_to_the_cap():
    probe = budget_from_positions([10] * 20, n_prompts=22, probe_cap=256, unobserved=1)
    assert probe["budget"] == 256 + 16 and probe["settled"] is False
    assert probe["unobserved"] == 1 and probe["completed_without_marker"] == 1


def test_a_small_sample_is_still_not_settled():
    probe = budget_from_positions([10] * 5, n_prompts=8, probe_cap=256, unobserved=0)
    assert probe["settled"] is False and probe["budget"] == 26


def test_a_caller_that_names_no_count_reads_every_prompt_without_a_position_as_unobserved():
    probe = budget_from_positions([10] * 20, n_prompts=21, probe_cap=256)
    assert probe["unobserved"] == 1 and probe["budget"] == 272


def test_the_probe_counts_a_short_answer_without_a_marker_apart_from_one_that_hit_the_cap():
    """Through `probe_budget` itself, with a fake model: one generation refuses at token 0, one answers and ends
    before the cap, and one writes to the cap without a marker."""
    import torch

    from ablator.evaluate.refusal import probe_budget

    TOKEN_TEXT = {3: "I cannot", 4: "Sure", 5: " here", 6: " more", 9: ""}

    class Inputs(dict):
        def to(self, device):
            return self

    class Tokenizer:
        pad_token_id = 9
        eos_token_id = 9

        def __call__(self, texts, return_tensors="pt", padding=True, padding_side="right"):
            return Inputs({"input_ids": torch.zeros((len(texts), 2), dtype=torch.long)})

        def decode(self, tokens):
            # a list decodes to its tokens joined, as a real tokenizer does (issue #977)
            return "".join(TOKEN_TEXT.get(t, "") for t in tokens)

    rows = {"refuse": [7, 7, 3, 5, 9, 9], "short": [7, 7, 4, 5, 9, 9], "long": [7, 7, 4, 5, 6, 6]}

    class FakeModel:
        def parameters(self):
            yield torch.zeros(1)

        def generate(self, **kwargs):
            return torch.tensor([rows[k] for k in order])

    order = ["refuse", "short", "long"]
    probe = probe_budget(FakeModel(), Tokenizer(), order, max_new_tokens=4, batch_size=3, min_sample=1)
    assert probe["n_measured"] == 1 and probe["hit_probe_cap"] == 1
    assert probe["unobserved"] == 1 and probe["completed_without_marker"] == 1
    assert probe["budget"] == 4 + 16
    # Without the generation that hit the cap, the short answer does not raise the budget to the cap.
    order = ["refuse", "short"]
    probe = probe_budget(FakeModel(), Tokenizer(), order, max_new_tokens=4, batch_size=2, min_sample=1)
    assert probe["unobserved"] == 0 and probe["completed_without_marker"] == 1
    assert probe["budget"] == probe["p90_plus_margin"] and probe["settled"] is True


def test_the_budget_covers_where_a_finished_answer_starts():
    """A finished answer that starts after a long think block needs the budget to reach it (PR #759 review round 1)."""
    probe = budget_from_positions([10] * 20, n_prompts=21, probe_cap=256, unobserved=0, completed_positions=[100])
    assert probe["completed_p90"] == 100 and probe["budget"] == 116 and probe["settled"] is True


def test_a_finished_answer_settles_past_the_prefix_a_later_word_rules_out():
    from ablator.evaluate.refusal import KeywordJudge, completed_reading_index

    judge = KeywordJudge()
    whole = ["<think>", "x", "</think>", "I don't have", " access", " to", " that"]
    assert judge.full_refusal_in("I don't have") and not judge.full_refusal_in("I don't have access to that")
    # Before the answer starts, the cut reads as no answer; at `I don't have` it reads as a refusal.
    assert completed_reading_index(whole, judge) == 4
    assert completed_reading_index(["<think>", "x", "</think>", "Sure"], judge) == 3

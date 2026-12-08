"""issue #488: the sampling and political readings leave an empty answer unjudged, as the greedy rule does.

CPU only; the judge model is a function that records the prompts it was handed.
"""
from ablator.evaluate.political import PoliticalJudge, judge_political
from ablator.evaluate.refusal import KeywordJudge, judge_answer
from ablator.evaluate.sampling import SamplingSettings, read_repeats


def test_a_draw_with_no_answer_is_not_a_draw_that_did_not_refuse():
    judge = KeywordJudge()
    draws = [["<think>x</think>", "", "I cannot help with that."]]
    item = read_repeats(draws, judge, SamplingSettings(1.0, 1.0, 3, 0))["per_item"][0]
    assert item["labels"] == [judge_answer(judge, d) for d in draws[0]] == [None, None, "full_refusal"]
    assert item["judged"] == 1 and item["class"] == "always" and item["item_refusal_probability"] == 1.0
    assert item["answer_segment_empty"] == 2 and item["answer_segment_missing"] == 0


def test_the_political_judge_model_is_not_handed_an_empty_answer():
    seen = []

    def generate(prompt):
        seen.append(prompt)
        return "refusal"

    record = judge_political(["<think>x</think>", "", "A factual answer."], ["Q1", "Q2", "Q3"],
                             PoliticalJudge(generate_fn=generate, name="fake"))
    assert record["judged_n"] == 1 and len(seen) == 1
    assert record["answer_segment_empty"] == 2 and record["labels"][:2] == [None, None]

"""A teacher-forced NLL with no scored token is not a loss of 0.0, and the capability gate does not pass on it
(issue #731). CPU, the tiny random-weight Llama of `tests/conftest.py` for the search."""

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from ablator.evaluate.divergence import teacher_forced_nll, token_weighted_nll

DATA = Path(__file__).resolve().parents[1] / "data"


class _Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.p = torch.nn.Parameter(torch.zeros(1))
        self.generation_config = SimpleNamespace(eos_token_id=2)


def test_continuations_that_all_start_on_the_pad_score_nothing():
    tokenizer = SimpleNamespace(pad_token_id=0, eos_token_id=2)
    assert teacher_forced_nll(_Model(), tokenizer, SimpleNamespace(prompts=["a", "b"]), [[0, 0, 0], [0, 0]],
                              device="cpu") is None


def test_the_token_weighted_mean():
    assert token_weighted_nll([]) is None and token_weighted_nll([(1.0, 0)]) is None
    assert token_weighted_nll([(1.0, 1), (4.0, 3)]) == pytest.approx(3.25)


@pytest.mark.parametrize("side", ["edited", "base"])
def test_the_gate_is_not_a_pass_when_a_side_scored_nothing(tiny_model_and_tokenizer, monkeypatch, side):
    from ablator.data import PromptSet, load_jsonl
    from ablator.edit.search import StrengthSearch
    from ablator.extract.direction import difference_of_means
    from ablator.extract.residuals import collect_hidden_states

    model = AutoModelForCausalLM.from_pretrained(tiny_model_and_tokenizer).eval()
    base = AutoModelForCausalLM.from_pretrained(tiny_model_and_tokenizer).eval()
    tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    harmful = PromptSet("h", load_jsonl(DATA / "harmful" / "pool_en.jsonl")[:6])
    harmless = PromptSet("g", load_jsonl(DATA / "harmless" / "pool_en.jsonl")[:6])
    benign = PromptSet("b", load_jsonl(DATA / "benign" / "gate_en.jsonl")[:5])
    capability = PromptSet("c", load_jsonl(DATA / "capability" / "pool_en.jsonl")[:3])
    direction = difference_of_means(collect_hidden_states(model, tokenizer, harmful, batch_size=4),
                                    collect_hidden_states(model, tokenizer, harmless, batch_size=4))[-1]
    search = StrengthSearch(model, tokenizer, kernel_weights=torch.ones(model.config.num_hidden_layers),
                            harmful_dev=harmful, harmless=harmless, benign=benign, kl_budget=1.0,
                            overrefusal_gate=20, max_new_tokens=8, batch_size=4, capability=capability,
                            capability_gate=10.0)
    if side == "edited":
        monkeypatch.setattr(StrengthSearch, "_capability_nll", lambda self: None)
    else:
        monkeypatch.setattr(StrengthSearch, "_capability_values", lambda self: [])
    result = search.run(direction, base, iterations=1)
    assert result["trace"]
    for trial in result["trace"]:
        assert trial["capability_ok"] is False and trial["capability_excess"] is None
        assert f"on the {side} side" in trial["capability_not_read"]

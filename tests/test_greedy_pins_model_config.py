"""The greedy path reads the argmax of the model's own logits whatever generation config the model carries, and
names the values it pinned (issue #844). CPU only, on a small random Llama; nothing is downloaded."""

import torch
from transformers import LlamaConfig, LlamaForCausalLM

from ablator.generation import generate_batches, greedy_config


def _model():
    torch.manual_seed(0)
    return LlamaForCausalLM(LlamaConfig(vocab_size=8, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                        num_attention_heads=4, num_key_value_heads=4)).eval()


class _Tok:
    chat_template = None
    pad_token_id = 0
    eos_token_id = 7
    padding_side = "left"

    def __call__(self, texts, **kwargs):
        ids = torch.tensor([[1, 2, 3, 4] for _ in texts])
        return _Inputs({"input_ids": ids, "attention_mask": torch.ones_like(ids)})


class _Inputs(dict):
    def to(self, device):
        return self


def _greedy(model, monkeypatch):
    from ablator.extract import residuals

    monkeypatch.setattr(residuals, "tokenize_rendered", lambda tok, texts, **kw: tok(texts))
    batch = next(generate_batches(model, _Tok(), ["x"], max_new_tokens=12, batch_size=1, device="cpu",
                                  pad_token_id=0))
    return batch.generated[0].tolist()


def test_a_repetition_penalty_in_the_model_config_does_not_change_the_greedy_answer(monkeypatch):
    model = _model()
    plain = _greedy(model, monkeypatch)
    model.generation_config.repetition_penalty = 5.0
    model.generation_config.no_repeat_ngram_size = 2
    assert _greedy(model, monkeypatch) == plain
    # the model's own config is left as it was
    assert model.generation_config.repetition_penalty == 5.0


def test_the_pinned_values_are_named():
    model = _model()
    assert greedy_config(model)[1] == {}
    model.generation_config.repetition_penalty = 1.3
    config, pinned = greedy_config(model)
    assert pinned == {"repetition_penalty": 1.3} and config.repetition_penalty == 1.3


def test_the_record_names_the_pinned_values(monkeypatch):
    from ablator.generation import Generation

    plain = Generation(responses=[], max_new_tokens=2, device="cpu", pad_token_id=0, batch_size=1)
    assert "model_values_this_call_overrode" not in plain.record()
    pinned = Generation(responses=[], max_new_tokens=2, device="cpu", pad_token_id=0, batch_size=1,
                        pinned={"repetition_penalty": 1.3})
    assert pinned.record()["model_values_this_call_overrode"] == {"repetition_penalty": 1.3}


def test_beams_forced_tokens_and_a_sequence_bias_are_pinned_and_written_as_json(monkeypatch):
    """Review round 1: the decoding mode and the remaining processors are pinned too, and the record serializes."""
    import json

    model = _model()
    plain = _greedy(model, monkeypatch)
    model.generation_config.num_beams = 3
    model.generation_config.forced_eos_token_id = 7
    model.generation_config.sequence_bias = {(5, 4): -10.0}
    assert _greedy(model, monkeypatch) == plain
    # put back after the call
    assert model.generation_config.num_beams == 3 and model.generation_config.forced_eos_token_id == 7
    pinned = greedy_config(model)[1]
    assert pinned == {"num_beams": 3, "forced_eos_token_id": 7, "sequence_bias": [[[5, 4], -10.0]]}
    json.dumps(pinned)


def test_constrained_search_settings_are_pinned(monkeypatch):
    """Review round 2: a config naming forced words would choose constrained beam search."""
    model = _model()
    plain = _greedy(model, monkeypatch)
    model.generation_config.force_words_ids = [[6]]
    assert _greedy(model, monkeypatch) == plain
    assert greedy_config(model)[1] == {"force_words_ids": [[6]]}

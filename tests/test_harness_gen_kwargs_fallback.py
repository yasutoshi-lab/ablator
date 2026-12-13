"""With no lm-eval to ask, the config `--gen_kwargs` names is read by ablator's own rules; with one, the harness's
reading answers (issue #817). The host is named here: the plugin is replaced, not read from the venv."""
from __future__ import annotations

from types import SimpleNamespace

from ablator import config


def test_no_lm_eval_falls_back_to_ablators_reading(monkeypatch):
    monkeypatch.setattr(config, "_lm_eval_plugin", lambda: None)
    assert config.harness_gen_kwargs(["max_new_tokens=64", "temperature=0"]) == {"max_new_tokens": 64,
                                                                                  "temperature": 0}
    assert config.harness_cap({"max_new_tokens": 64}, "hf") == 64


def test_the_harness_answers_when_it_can_be_asked(monkeypatch):
    asked = []
    harness = SimpleNamespace(cli_gen_kwargs=lambda tokens: asked.append(tokens) or {"max_new_tokens": "123"},
                              cap=lambda gen, backend: 123)
    monkeypatch.setattr(config, "_lm_eval_plugin", lambda: harness)
    assert config.harness_gen_kwargs(['max_new_tokens="123"']) == {"max_new_tokens": "123"}
    assert asked == [['max_new_tokens="123"']]
    assert config.harness_cap({"max_new_tokens": "123"}, "hf") == 123


def test_a_harness_that_answers_nothing_leaves_ablators_reading(monkeypatch):
    harness = SimpleNamespace(cli_gen_kwargs=lambda tokens: None, cap=lambda gen, backend: None)
    monkeypatch.setattr(config, "_lm_eval_plugin", lambda: harness)
    assert config.harness_gen_kwargs(["max_new_tokens=64"]) == {"max_new_tokens": 64}
    assert config.harness_cap({"max_tokens": 64}, "local-completions") == 64

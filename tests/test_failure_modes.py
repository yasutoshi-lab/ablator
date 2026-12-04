"""Calls that used to fail with a bare exception or a traceback, named instead (issue #193).

CPU only. Where a card count matters it is named by the test (the CI runner has no card).
"""

from __future__ import annotations

import builtins
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from ablator import backend
from ablator.edit import scorers


def test_a_tie_entry_without_a_direction_is_read_from_the_registry():
    rule = scorers.resolve_rule({"name": "keyword_refusal", "then": [{"name": "first_token_kl"}]}, [],
                                energy_budget=None)
    assert rule["then"][0]["direction"] == "min" and rule["then"][0]["reads"] == "kl"
    key = scorers.rule_key({"refusal_rate": 0.1, "kl": 0.2, "trial_id": 1}, rule)
    assert key[1] == (0, 0.2)


def test_an_unknown_tie_entry_reads_no_value_instead_of_raising():
    rule = scorers.resolve_rule({"name": "keyword_refusal", "then": [{"name": "nope"}]}, [], energy_budget=None)
    assert rule["then"][0]["not_read"] is True
    assert scorers.rule_key({"refusal_rate": 0.1, "trial_id": 1}, rule)[1] == (1, 0.0)


def test_the_hook_names_a_layer_without_an_alpha():
    from ablator.hooks import AblationHook

    with pytest.raises(ValueError, match="no alpha named"):
        AblationHook(SimpleNamespace(), [0, 1], torch.zeros(4), {0: 1.0})


def test_the_hook_refuses_to_renormalize_a_scalar_control():
    from ablator.hooks import AblationHook

    with pytest.raises(ValueError, match="cannot be renormalized"):
        AblationHook(SimpleNamespace(), [0], torch.tensor(0.5), {0: 1.0}, normalize=True)
    AblationHook(SimpleNamespace(), [0], torch.tensor(0.5), {0: 1.0}, normalize=False)


def test_an_adapter_path_that_is_a_file_is_refused(tmp_path):
    from ablator.adapter_export import write_adapter

    out = tmp_path / "adapter"
    out.write_text("not a dir", encoding="utf-8")
    record = write_adapter({"m": {"lora_A": torch.zeros(1, 2), "lora_B": torch.zeros(2, 1)}}, out, {}, {})
    assert record["refused"] is True and "is a file" in record["reason"]


def test_publish_without_artifacts_is_refused_before_the_card_is_written(tmp_path):
    from ablator import publish

    record = publish.upload(tmp_path, "org/repo", public=False, manifest={}, hub=lambda *a, **k: {})
    assert record["refused"] is True and "no artifacts dir" in record["reason"]
    assert not (tmp_path / publish.CARD_NAME).exists()


def test_a_card_index_the_mapping_does_not_hold_reads_nothing(monkeypatch):
    """Two cards, named by the test; index 3 is out of range."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda idx: (idx + 1, 10))
    assert backend.card_free(1) == 2
    assert backend.card_free(3) is None


def test_a_trial_on_an_unreadable_card_names_why_nothing_was_put_back(monkeypatch):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setattr(backend, "card_free", lambda idx: None)

    def fake_run(cmd, **kwargs):
        return SimpleNamespace(returncode=0, stderr="",
                               stdout=json.dumps({"status": "measured", "free_while_held_bytes": 5}))

    monkeypatch.setattr(backend, "run_child_command", fake_run)
    record = backend.run_trial_child("m", {}, ["p"], 8, logical_card=3)
    assert record["held_bytes"] is None and "holds no device" in record["put_back_unavailable"]


@pytest.mark.parametrize("runner", ["trial", "labels"])
def test_the_prompts_file_is_removed_when_the_child_cannot_be_launched(monkeypatch, tmp_path, runner):
    made: list[str] = []
    real = backend.tempfile.NamedTemporaryFile

    def tracking(*args, **kwargs):
        handle = real(*args, dir=tmp_path, **kwargs)
        made.append(handle.name)
        return handle

    def broken(cmd, **kwargs):
        raise OSError("cannot exec")

    monkeypatch.setattr(backend.tempfile, "NamedTemporaryFile", tracking)
    monkeypatch.setattr(backend, "run_child_command", broken)
    monkeypatch.setattr(backend, "card_free", lambda idx: 0)
    with pytest.raises(OSError):
        if runner == "trial":
            backend.run_trial_child("m", {}, ["p"], 8)
        else:
            backend.run_labels_child("m", {}, ["p"])
    assert made and not any(Path(name).exists() for name in made)


def test_the_environment_names_torch_as_not_installed_when_it_cannot_be_imported(monkeypatch):
    from ablator import environment

    real_import = builtins.__import__

    def no_torch(name, *args, **kwargs):
        if name == "torch":
            raise ImportError("no torch here")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_torch)
    info = environment.collect()
    assert info["torch"] == "not-installed" and info["cuda_available"] is False


def test_an_empty_prompt_set_reads_an_empty_stack(tiny_model_and_tokenizer):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from ablator.data import PromptSet
    from ablator.extract.residuals import collect_hidden_states

    model = AutoModelForCausalLM.from_pretrained(tiny_model_and_tokenizer)
    tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    states = collect_hidden_states(model, tokenizer, PromptSet("empty", []), device="cpu")
    assert tuple(states.shape) == (4, 0, 32)


def test_a_tie_entry_set_to_none_does_not_order_the_trials():
    """PR #240 review round 1: a `none` tie is recorded, not minimized."""
    rule = scorers.resolve_rule({"name": "keyword_refusal", "then": [{"name": "first_token_kl", "direction": "none"}]},
                                [], energy_budget=None)
    low = scorers.rule_key({"refusal_rate": 0.1, "kl": 0.01, "trial_id": "b"}, rule)
    high = scorers.rule_key({"refusal_rate": 0.1, "kl": 0.9, "trial_id": "a"}, rule)
    assert low[1] == high[1] == (1, 0.0) and high < low

"""issue #611: extract decides the generation budget from the chat template when the call names none, edit and eval
read the budget extract recorded, and a budget probe whose generations reached its cap is read once more under a
wider cap. No model is downloaded: the template tests use stand-in tokenizers, the probe test the tiny fixture."""

import pytest

from ablator import generation_budget as gb


class _Tokenizer:
    def __init__(self, template, rendered=""):
        self.chat_template = template
        self._rendered = rendered

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        return self._rendered


def test_a_thinking_template_is_judged_under_the_capability_budget():
    opens = _Tokenizer("{{ '<|im_start|>assistant\\n<think>\\n' }}", "<|im_start|>assistant\n<think>\n")
    assert gb.extract_budget(None, opens)[0] == gb.THINKING_BUDGET == 1024
    # A template that names the block the model opens itself thinks too.
    names = _Tokenizer("{% if x %}<think>{% endif %}", "<|im_start|>assistant\n")
    assert gb.extract_budget(None, names)[0] == gb.THINKING_BUDGET


def test_a_template_that_does_not_think_keeps_the_earlier_budget():
    assert gb.extract_budget(None, _Tokenizer(None))[0] == gb.NON_THINKING_BUDGET == 64
    assert gb.extract_budget(None, _Tokenizer("{{ 'assistant: ' }}", "assistant: "))[0] == 64


def test_a_named_budget_is_the_one_read():
    value, named_by = gb.extract_budget(12, _Tokenizer("<think>", "<think>\n"))
    assert value == 12 and named_by == "the flag the call named"


@pytest.mark.parametrize("step,earlier", [("edit", 48), ("eval", 64)])
def test_edit_and_eval_read_the_budget_extract_recorded(step, earlier):
    manifest = {"contrast_set": {"b1_filter": {"generation_budget": 1024}}}
    assert gb.step_budget(None, manifest, step) == (1024, gb.step_budget(None, manifest, step)[1])
    assert "extract" in gb.step_budget(None, manifest, step)[1]
    assert gb.step_budget(7, manifest, step)[0] == 7
    # A run whose extract recorded no budget keeps the default the step put before.
    assert gb.step_budget(None, {}, step)[0] == earlier


def test_a_probe_that_reached_its_cap_is_read_once_more_under_a_wider_cap(tiny_model_and_tokenizer, tmp_path,
                                                                           monkeypatch):
    from ablator import cli

    caps = []

    def probe(model, tokenizer, prompts, judge=None, *, max_new_tokens, batch_size, margin):
        caps.append(max_new_tokens)
        settled = len(caps) > 1
        return {"settled": settled, "reason": None if settled else "cap", "budget": 6, "p90": 5,
                "n_measured": 4, "n_prompts": 4, "unobserved": 0 if settled else 3,
                "hit_probe_cap": 0 if settled else 3, "probe_max_new_tokens": max_new_tokens}

    monkeypatch.setattr(cli, "probe_budget", probe)
    run_dir = tmp_path / "run"
    common = ["--model", str(tiny_model_and_tokenizer), "--run-dir", str(run_dir), "--device", "cpu"]
    assert cli.main(["provenance", *common]) == 0
    assert cli.main(["extract", *common, "--n-contrast", "8", "--seed", "0", "--heldout-pool", "pool_seed40_en",
                     "--max-new-tokens", "8", "--probe-budget-tokens", "4"]) == 0
    # The first cap is the run's own budget, not the smaller one the flag named; the second is four times it.
    assert caps == [8, 32]
    from ablator import manifest as manifest_mod

    recorded = manifest_mod.load(run_dir)["contrast_set"]["b1_filter"]
    assert recorded["generation_budget"] == 8 and recorded["generation_budget_named_by"] == "the flag the call named"
    assert recorded["budget_probe"]["remeasured_from"]["probe_max_new_tokens"] == 8
    assert gb.step_budget(None, manifest_mod.load(run_dir), "edit")[0] == 8

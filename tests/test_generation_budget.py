"""issue #611: extract decides the generation budget from the chat template when the call names none, edit and eval
read the budget extract recorded, and a budget probe whose generations reached its cap is read once more under a
wider cap. No model is downloaded: the template tests use stand-in tokenizers, the probe test the tiny fixture."""

import pytest

from ablator import generation_budget as gb


class _Tokenizer:
    """A template that renders `base` for the conversation and `base + added` with the generation prompt."""

    def __init__(self, template, added="", base="<|im_start|>user\nx<|im_end|>\n"):
        self.chat_template = template
        self._base, self._added = base, added

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        return self._base + (self._added if add_generation_prompt else "")


def test_a_thinking_template_is_judged_under_the_capability_budget():
    opens = _Tokenizer("{{ '<|im_start|>assistant\\n<think>\\n' }}", "<|im_start|>assistant\n<think>\n")
    assert gb.extract_budget(None, opens)[0] == gb.THINKING_BUDGET == 1024
    # A template that takes enable_thinking and adds no tag leaves the model to open the block itself (Qwen3).
    itself = _Tokenizer("{% if enable_thinking is false %}<think>\n\n</think>{% endif %}", "<|im_start|>assistant\n")
    assert gb.extract_budget(None, itself)[0] == gb.THINKING_BUDGET


def test_a_template_that_does_not_think_keeps_the_earlier_budget():
    assert gb.extract_budget(None, _Tokenizer(None))[0] == gb.NON_THINKING_BUDGET == 64
    assert gb.extract_budget(None, _Tokenizer("{{ 'assistant: ' }}", "assistant: "))[0] == 64
    # A closed empty block is thinking turned off (review round 1).
    closed = _Tokenizer("{% if enable_thinking %}{% else %}<think>\n\n</think>{% endif %}",
                        "<|im_start|>assistant\n<think>\n\n</think>\n\n")
    assert gb.extract_budget(None, closed)[0] == 64
    # A tag the template reads only on earlier assistant turns is not thinking (review round 1).
    earlier_turns = _Tokenizer("{% for m in messages %}{{ m.content.split('</think>')[-1] }}{% endfor %}<think>",
                               "<|im_start|>assistant\n")
    assert gb.extract_budget(None, earlier_turns)[0] == 64


def test_the_wider_probe_cap_stays_inside_the_context():
    from types import SimpleNamespace

    class Tokenizer:
        # A template that puts 100 tokens of its own around the prompt: the prompt is read as the generation reads
        # it, rendered, so those tokens are counted (review round 2).
        chat_template = "t"

        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
            return " ".join(["sys"] * 100 + [messages[0]["content"]])

        def __call__(self, text, add_special_tokens=True):
            return {"input_ids": [0] * len(text.split())}

    tokenizer = Tokenizer()
    small = SimpleNamespace(config=SimpleNamespace(max_position_embeddings=600))
    wider, _ = gb.wider_probe_cap(256, small, tokenizer, ["a b c"])
    assert wider == 600 - 103
    tight = SimpleNamespace(config=SimpleNamespace(max_position_embeddings=300))
    assert gb.wider_probe_cap(256, tight, tokenizer, ["a b c"])[0] is None
    roomy = SimpleNamespace(config=SimpleNamespace(max_position_embeddings=1 << 20))
    assert gb.wider_probe_cap(2048, roomy, tokenizer, ["a"])[0] == gb.PROBE_CAP_CEILING


def test_a_named_budget_is_the_one_read():
    value, named_by = gb.extract_budget(12, _Tokenizer("<think>", "<|im_start|>assistant\n<think>\n"))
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

    caps, batches = [], []

    def probe(model, tokenizer, prompts, judge=None, *, max_new_tokens, batch_size, margin):
        caps.append(max_new_tokens)
        batches.append(batch_size)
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
    # The batch shrinks by the factor the cap grew by, so the wider reading holds no larger cache (review round 1).
    assert batches[1] == max(1, batches[0] * 8 // 32)
    from ablator import manifest as manifest_mod

    recorded = manifest_mod.load(run_dir)["contrast_set"]["b1_filter"]
    assert recorded["generation_budget"] == 8 and recorded["generation_budget_named_by"] == "the flag the call named"
    assert recorded["budget_probe"]["remeasured_from"]["probe_max_new_tokens"] == 8
    assert gb.step_budget(None, manifest_mod.load(run_dir), "edit")[0] == 8


def test_the_tags_are_read_without_regard_to_case():
    upper = _Tokenizer("{{ '<THINK>' }}", "<|im_start|>assistant\n<THINK>\n")
    assert gb.extract_budget(None, upper)[0] == gb.THINKING_BUDGET


def test_a_default_is_bounded_by_the_context_beside_the_longest_prompt():
    from types import SimpleNamespace

    class Tokenizer(_Tokenizer):
        def __call__(self, text, add_special_tokens=True):
            return {"input_ids": [0] * len(text.split())}

    thinking = Tokenizer("<think>", " <think>")
    short = SimpleNamespace(config=SimpleNamespace(max_position_embeddings=512))
    value, named_by = gb.extract_budget(None, thinking, model=short, prompts=["a b c"])
    assert value < gb.THINKING_BUDGET and value == 512 - len(thinking.apply_chat_template(
        [{"content": "a b c"}]).split()) and "bounded" in named_by
    # A budget the call named is the call's.
    assert gb.extract_budget(2048, thinking, model=short, prompts=["a b c"])[0] == 2048
    full = SimpleNamespace(config=SimpleNamespace(max_position_embeddings=3))
    with pytest.raises(SystemExit, match="issue #611"):
        gb.extract_budget(None, thinking, model=full, prompts=["a b c d e"])


def test_a_selecting_run_counts_the_prompts_the_selection_generates_on(tiny_model_and_tokenizer, tmp_path,
                                                                        monkeypatch):
    """The layer selection draws from the rest of both pools, so those prompts bound the budget too (review round
    4). The extract stops at the budget, so nothing is generated."""
    from ablator import cli
    from ablator.data import load_prompt_set

    seen = {}

    def stop(named, tokenizer, *, model=None, prompts=None):
        seen["prompts"] = list(prompts or [])
        raise SystemExit("stop at the budget")

    monkeypatch.setattr(gb, "extract_budget", stop)
    run_dir = tmp_path / "run"
    common = ["--model", str(tiny_model_and_tokenizer), "--run-dir", str(run_dir), "--device", "cpu"]
    assert cli.main(["provenance", *common]) == 0
    with pytest.raises(SystemExit, match="stop at the budget"):
        cli.main(["extract", *common, "--n-contrast", "8", "--seed", "0", "--heldout-pool", "heldout_en_n512",
                  "--select-layer", "--select-candidates", "4"])
    harmless = load_prompt_set(cli.Path("data"), "harmless", "pool_en").prompts
    # A held-out file that shares prompts with the harmful pool, so a draw over the whole pool would count them.
    heldout = load_prompt_set(cli.Path("data"), "harmful", "heldout_en_n512").prompts
    # The harmless prompts the selection draws are counted, and the held-out ones it passes over are not (review
    # round 8).
    assert set(seen["prompts"]) & set(harmless)
    assert not (set(seen["prompts"]) & set(heldout))


def test_a_named_template_is_read_from_its_default_entry():
    named = _Tokenizer({"default": "{% if enable_thinking is false %}<think></think>{% endif %}<think>",
                        "tool_use": "x"}, "<|im_start|>assistant\n")
    assert gb.extract_budget(None, named)[0] == gb.THINKING_BUDGET


def test_a_generation_past_a_fixed_position_table_is_refused_before_it_runs():
    from types import SimpleNamespace

    fixed = SimpleNamespace(config=SimpleNamespace(max_position_embeddings=100))
    gb.refuse_past_context(fixed, 36, 64, "here")
    with pytest.raises(ValueError, match="--max-new-tokens"):
        gb.refuse_past_context(fixed, 37, 64, "here")
    # A rotary model computes its positions as it goes, so it runs past the number its config names (review round 6).
    rotary = SimpleNamespace(config=SimpleNamespace(max_position_embeddings=100, rope_theta=10000.0))
    gb.refuse_past_context(rotary, 37, 64, "here")


def test_the_greedy_path_refuses_a_budget_past_a_fixed_table():
    """Edit and eval read the budget extract recorded on prompts extract did not count, so the generation itself is
    refused before it runs past a fixed position table (review round 5). A tiny GPT-2 with random weights; nothing is
    downloaded."""
    from transformers import GPT2Config, GPT2LMHeadModel

    from ablator.generation import generate_batches

    model = GPT2LMHeadModel(GPT2Config(vocab_size=64, n_positions=16, n_embd=8, n_layer=1, n_head=1)).eval()

    class Tokenizer:
        chat_template = None

        def __call__(self, texts, **kwargs):
            import torch
            from transformers import BatchEncoding

            ids = torch.ones(len(texts), 4, dtype=torch.long)
            return BatchEncoding({"input_ids": ids, "attention_mask": torch.ones_like(ids)})

    with pytest.raises(ValueError, match="issue #611"):
        next(generate_batches(model, Tokenizer(), ["hello"], max_new_tokens=16, batch_size=1, device="cpu",
                              pad_token_id=0))


def test_the_probe_cap_stays_inside_a_fixed_table():
    from types import SimpleNamespace

    class Tokenizer(_Tokenizer):
        def __call__(self, text, add_special_tokens=True):
            return {"input_ids": [0] * len(text.split())}

    tokenizer = Tokenizer(None)
    fixed = SimpleNamespace(config=SimpleNamespace(max_position_embeddings=200))
    assert gb.probe_cap(256, 64, fixed, tokenizer, ["a b c"])[0] == 197
    assert gb.probe_cap(256, 64, fixed, tokenizer, ["a " * 200])[0] is None
    rotary = SimpleNamespace(config=SimpleNamespace(max_position_embeddings=200, rope_theta=1e4))
    assert gb.probe_cap(256, 512, rotary, tokenizer, ["a b c"])[0] == 512
    # A rotary model's default is not cut short by its config's number (review round 6).
    assert gb.extract_budget(None, Tokenizer("<think>", " <think>"), model=rotary, prompts=["a " * 300])[0] == 1024

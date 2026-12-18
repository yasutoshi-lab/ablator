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
                "hit_probe_cap": 0 if settled else 3, "probe_max_new_tokens": max_new_tokens,
                # The answers had begun, but the probe saw markers, so one may come after the cap (review round 16).
                "answer_segment_missing": 0}

    monkeypatch.setattr(cli, "probe_budget", probe)
    run_dir = tmp_path / "run"
    common = ["--model", str(tiny_model_and_tokenizer), "--run-dir", str(run_dir), "--device", "cpu"]
    assert cli.main(["provenance", *common]) == 0
    assert cli.main(["extract", "--b1-empty", "unfiltered", *common, "--n-contrast", "8", "--seed", "0", "--heldout-pool", "pool_seed40_en",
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


def test_a_named_template_is_read_from_its_default_entry():
    named = _Tokenizer({"default": "{% if enable_thinking is false %}<think></think>{% endif %}<think>",
                        "tool_use": "x"}, "<|im_start|>assistant\n")
    assert gb.extract_budget(None, named)[0] == gb.THINKING_BUDGET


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


def test_a_tokenizer_that_holds_a_think_token_is_read_as_thinking():
    """A model that opens the block itself with no hint in its template (DeepSeek-R1 style) is told apart by its
    tokenizer holding the tag as a token of its own (review round 9)."""

    class Tokenizer(_Tokenizer):
        def __init__(self, vocab):
            super().__init__("{{ '<|Assistant|>' }}", "<|Assistant|>")
            self._vocab = vocab

        def get_vocab(self):
            return self._vocab

    assert gb.extract_budget(None, Tokenizer({"<think>": 5, "a": 1}))[0] == gb.THINKING_BUDGET
    assert gb.extract_budget(None, Tokenizer({"a": 1}))[0] == gb.NON_THINKING_BUDGET



def test_a_tokenizer_with_no_template_that_holds_a_think_token_is_read_as_thinking():
    class Tokenizer(_Tokenizer):
        def get_vocab(self):
            return {"<think>": 5}

    assert gb.extract_budget(None, Tokenizer(None))[0] == gb.THINKING_BUDGET



def test_a_default_that_does_not_fit_a_fixed_table_is_named():
    from types import SimpleNamespace

    class Tokenizer(_Tokenizer):
        def __call__(self, text, add_special_tokens=True):
            return {"input_ids": [0] * len(text.split())}

    tokenizer = Tokenizer(None)
    fixed = SimpleNamespace(config=SimpleNamespace(max_position_embeddings=1024))
    assert gb.default_does_not_fit(1024, fixed, tokenizer, ["a b"]) is not None
    assert gb.default_does_not_fit(64, fixed, tokenizer, ["a b"]) is None
    rotary = SimpleNamespace(config=SimpleNamespace(max_position_embeddings=1024, rope_theta=1e4))
    assert gb.default_does_not_fit(1024, rotary, tokenizer, ["a b"]) is None


def test_a_template_that_renders_only_with_the_prompt_is_read_on_that_rendering():
    """A template that raises without the generation prompt is read on the rendering the generation uses (review
    round 13)."""

    class _OnlyWithPrompt(_Tokenizer):
        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
            if not add_generation_prompt:
                raise ValueError("this template always ends on the assistant turn")
            return super().apply_chat_template(messages, tokenize, add_generation_prompt)

    opens = _OnlyWithPrompt("{{ '<think>' }}", "<|im_start|>assistant\n<think>\n")
    assert gb.template_thinks(opens)[0] is True
    closed = _OnlyWithPrompt("{{ '<think></think>' }}", "<|im_start|>assistant\n<think>\n\n</think>\n")
    assert gb.template_thinks(closed)[0] is False


def test_a_probe_whose_capped_generations_had_begun_their_answer_is_not_read_again(tiny_model_and_tokenizer,
                                                                                     tmp_path, monkeypatch, capsys):
    """A probe that cut no answer before it began and saw no marker anywhere is not read again (review rounds 14
    and 16)."""
    from ablator import cli
    from ablator import manifest as manifest_mod

    caps = []

    def probe(model, tokenizer, prompts, judge=None, *, max_new_tokens, batch_size, margin):
        caps.append(max_new_tokens)
        return {"settled": False, "reason": "cap", "budget": None, "p90": None, "n_measured": 0, "n_prompts": 4,
                "unobserved": 4, "hit_probe_cap": 4, "answer_segment_missing": 0, "marker_inside_think": 0,
                "probe_max_new_tokens": max_new_tokens}

    monkeypatch.setattr(cli, "probe_budget", probe)
    run_dir = tmp_path / "run"
    common = ["--model", str(tiny_model_and_tokenizer), "--run-dir", str(run_dir), "--device", "cpu"]
    assert cli.main(["provenance", *common]) == 0
    assert cli.main(["extract", "--b1-empty", "unfiltered", *common, "--n-contrast", "8", "--seed", "0",
                     "--heldout-pool", "pool_seed40_en", "--max-new-tokens", "8"]) == 0
    assert len(caps) == 1
    # The reading is named as one that can miss a marker past the cap (review round 17).
    assert "not read again" in capsys.readouterr().err
    recorded = manifest_mod.load(run_dir)["contrast_set"]["b1_filter"]["budget_probe"]
    assert recorded["remeasure"].startswith("not run")


def test_a_rotary_model_named_the_neox_way_is_not_read_as_a_fixed_table():
    """GPT-NeoX names its rotation `rotary_emb_base` / `rotary_pct` (review round 17)."""
    from types import SimpleNamespace

    neox = SimpleNamespace(config=SimpleNamespace(max_position_embeddings=2048, rotary_emb_base=10000,
                                                  rotary_pct=0.25))
    assert gb.positions_fixed(neox) is False
    named = SimpleNamespace(config=SimpleNamespace(max_position_embeddings=2048, position_embedding_type="rotary"))
    assert gb.positions_fixed(named) is False
    table = SimpleNamespace(config=SimpleNamespace(max_position_embeddings=1024))
    assert gb.positions_fixed(table) is True


def test_a_step_reading_the_run_takes_the_extract_budget_else_the_template_one():
    """Issue #973: sufficiency reads the run's extract budget, else decides it as extract would."""
    thinks = _Tokenizer("{{ '<|im_start|>assistant\\n<think>\\n' }}", "<|im_start|>assistant\n<think>\n")
    recorded = {"contrast_set": {"b1_filter": {"generation_budget": 512}}}
    assert gb.run_budget(None, recorded, thinks)[0] == 512
    assert gb.run_budget(None, {}, thinks)[0] == gb.THINKING_BUDGET
    assert gb.run_budget(16, recorded, thinks) == (16, "the flag the call named")


def test_cross_compare_judges_every_step_under_the_template_budget(monkeypatch, tmp_path):
    """Issue #973: unnamed, the comparison's budget is the one extract decides from the template, not 32."""
    from ablator import cli, compare, provenance

    thinks = _Tokenizer("{{ '<|im_start|>assistant\\n<think>\\n' }}", "<|im_start|>assistant\n<think>\n")
    monkeypatch.setattr(provenance, "load_tokenizer", lambda source, revision=None: thinks)
    calls = []
    # every step but the eval succeeds, so each command is built and nothing is aggregated
    monkeypatch.setattr(cli, "main", lambda argv: calls.append(list(argv)) or int(argv[0] == "eval"))
    data = tmp_path / "data"
    for kind in ("harmful", "harmless"):
        (data / kind).mkdir(parents=True)
        (data / kind / "pool_en.jsonl").write_text('{"prompt": "x"}\n{"prompt": "y"}\n', encoding="utf-8")
    summary = compare.cross_compare(model="m", tools=["ablator"], clone_root=tmp_path, runs_root=tmp_path / "runs",
                                        reports_dir=tmp_path / "reports", data_root=data,
                                        n_contrast=1)
    budgets = [argv[argv.index("--max-new-tokens") + 1] for argv in calls if "--max-new-tokens" in argv]
    assert len(budgets) == 3 and set(budgets) == {str(gb.THINKING_BUDGET)}  # extract, edit and eval
    assert summary["generation_budget"] == gb.THINKING_BUDGET


def test_sufficiency_and_cross_compare_name_no_fixed_budget():
    """Issue #973: unnamed, the budget is decided from the run or the template, not a fixed default."""
    from ablator.cli import build_parser

    parser = build_parser()
    for argv in (["sufficiency", "--model", "m", "--run-dir", "r", "--layer", "1", "--alpha", "1"], ["cross-compare", "--model", "m"]):
        args, _ = parser.parse_known_args(argv)
        assert getattr(args, "budget", None) is None and getattr(args, "max_new_tokens", None) is None

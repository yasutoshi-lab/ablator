"""A generation config that names several ends is read through the chat template's end of an assistant turn,
and a list the template does not settle is named as not settled (issue #719). CPU only, on a stand-in tokenizer
whose ids the test writes: 1 is the document EOS, 106 the end of a turn."""

from types import SimpleNamespace

from ablator.evaluate.paired import (TURN_END_FROM_TEMPLATE, TURN_END_NOT_SETTLED,
                                     response_terminator)


SPECIAL = {"<eos>": 1, "<eot>": 106, "<sep>": 107}


class Tok:
    """Reads whitespace-separated words; the special words are the ids the test names."""
    eos_token_id = 1

    def __init__(self, template="t", turn_end="<eot>", footer=""):
        self.chat_template = template
        self.turn_end = turn_end
        self.footer = footer

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [SPECIAL.get(w, 50 + len(w)) for w in text.split()]}

    def render(self, probe):
        return f"<bos> user hi <eot> model {probe}" + (f" {self.turn_end}" if self.turn_end else "") + \
            " nl" + (f" {self.footer}" if self.footer else "")

    def apply_chat_template(self, messages, tokenize=True):
        return self.render(messages[-1]["content"])


def _model(eos):
    return SimpleNamespace(generation_config=SimpleNamespace(eos_token_id=eos))


def test_the_template_settles_the_end_of_a_turn():
    assert response_terminator(Tok(), _model([1, 106])) == (106, TURN_END_FROM_TEMPLATE)


def test_a_list_the_template_does_not_settle_is_named_as_not_settled():
    value, source = response_terminator(Tok(turn_end=None), _model([1, 106]))
    assert value is None and source.startswith(TURN_END_NOT_SETTLED)
    value, source = response_terminator(Tok(template=None), _model([1, 106]))
    assert value is None and "no chat template" in source


def test_an_int_and_a_one_id_list_are_read_as_before():
    assert response_terminator(Tok(), _model(106)) == (106, "generation_config")
    assert response_terminator(Tok(), _model([106])) == (106, "generation_config")
    assert response_terminator(Tok(), _model(None)) == (1, "tokenizer.eos_token_id")


def test_heal_does_not_train_on_an_end_the_template_does_not_settle(tmp_path, monkeypatch, capsys):
    import pytest
    import transformers

    from ablator import cli, heal
    from ablator import manifest as manifest_mod
    from tests.test_heal_train_no_artifact import _run

    run_dir = _run(tmp_path, monkeypatch, with_artifact=True)
    monkeypatch.setattr(cli, "load_artifact_model", lambda path, **k: (_model([1, 106]), k.get("max_memory")))
    monkeypatch.setattr(cli, "largest_shard_file", lambda *a, **k: None)
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained",
                        lambda *a, **k: Tok(turn_end=None))
    monkeypatch.setattr(cli, "ensure_pad_token", lambda tok: None)
    monkeypatch.setattr(heal, "train_lora", lambda *a, **k: pytest.fail("heal trained on an unsettled end"))
    assert cli.main(["heal", "--model", "test-model", "--run-dir", str(run_dir), "--train"]) == 1
    assert "issue #719" in capsys.readouterr().err
    event = manifest_mod.load(run_dir)["events"][-1]
    assert event["event"] == "heal" and event["status"] == "refused" and event["details"]["trained"] is False


def test_an_end_written_after_another_delimiter_is_not_read_as_the_turn_end():
    """PR #792 review round 1: a configured id in a footer after a delimiter the list does not name."""
    value, source = response_terminator(Tok(turn_end="<sep>", footer="<eos>"), _model([1, 106]))
    assert value is None and source.startswith(TURN_END_NOT_SETTLED)


def test_the_turn_is_found_in_the_rendered_text():
    """PR #792 review rounds 1 and 2: the end the user turn carries is not read, and the probe is found as text, so a
    template that glues text to it is still read."""
    class Glued(Tok):
        def render(self, probe):
            return f"<bos> user hi <eot> model:{probe} <eot> nl"

    assert response_terminator(Glued(), _model([1, 106])) == (106, TURN_END_FROM_TEMPLATE)

    class Dropped(Tok):
        def render(self, probe):
            return "<bos> user hi <eot> model <eot> nl"

    value, source = response_terminator(Dropped(), _model([1, 106]))
    assert value is None and "does not hold the assistant turn's text" in source


def test_the_training_function_refuses_an_unsettled_end(monkeypatch):
    """PR #792 review round 1: a caller other than the CLI does not train on the document EOS either."""
    import sys
    import types

    import pytest

    from ablator import heal

    monkeypatch.setitem(sys.modules, "peft", types.ModuleType("peft"))
    with pytest.raises(ValueError, match="issue #719"):
        heal.train_lora(_model([1, 106]), Tok(turn_end=None), [{"prompt": "p", "target": "t"}])

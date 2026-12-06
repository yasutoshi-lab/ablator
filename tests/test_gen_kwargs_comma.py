"""Issue #409: gen kwargs separated by commas are read as the same items as gen kwargs separated by spaces, and a
budget that is not an integer stops the run with the value named."""

from __future__ import annotations

import pytest

from ablator.config import generation_budget, parse_gen_kwargs


def test_commas_and_spaces_read_as_the_same_items():
    spaced = parse_gen_kwargs("max_new_tokens=1024 do_sample=False")
    assert parse_gen_kwargs("max_new_tokens=1024,do_sample=False") == spaced
    assert parse_gen_kwargs("max_new_tokens=1024, do_sample=False") == spaced
    assert spaced == {"max_new_tokens": 1024, "do_sample": False}


def _harness_split_top_level(args: str) -> list[str]:
    """lm-eval's `split_top_level` (lm_eval/_cli/utils.py, v0.4.13 and main), copied as the harness has it."""
    parts, buf, depth, quote = [], [], 0, None
    for char in args:
        if quote is not None:
            if char == quote:
                quote = None
        elif char in "\"'":
            quote = char
        elif char in "[({":
            depth += 1
        elif char in "])}":
            depth = max(depth - 1, 0)
        elif char == "," and depth == 0:
            parts.append("".join(buf))
            buf = []
            continue
        buf.append(char)
    parts.append("".join(buf))
    return [part for part in parts if part]


def _harness_items(text: str) -> dict[str, str] | None:
    """What the harness CLI reads from `--gen_kwargs *text.split()`: each token through `key_val_to_dict`. An item
    with no `=` makes the harness raise, answered here as None."""
    out = {}
    for token in text.split():
        for item in _harness_split_top_level(token):
            if "=" not in item:
                return None
            k, v = item.split("=", 1)
            out[k] = v
    return out


@pytest.mark.parametrize("text", ["max_new_tokens=1024,do_sample=False", "until=['a','b'],max_new_tokens=8",
                                  "max_new_tokens=128,until='stop,max_new_tokens=8'",
                                  "until=foo,bar max_new_tokens=16", "until=['a', 'b'] max_new_tokens=8",
                                  "max_new_tokens=128,max_new_tokens", "until=don't,max_new_tokens=128"])
def test_the_budget_is_the_one_the_harness_cli_reads(text):
    """PR #449 review round 7: the budget the run plans and records is the one the harness CLI received, and a
    text the harness refuses is refused here first."""
    harness = _harness_items(text)
    if harness is None:
        with pytest.raises(ValueError, match="not `key=value`"):
            generation_budget(text)
        return
    expected = harness.get("max_new_tokens")
    assert generation_budget(text) == (int(expected) if expected is not None else None)


def test_the_budget_is_an_integer_or_the_run_stops_naming_it():
    assert generation_budget("max_new_tokens=1024,do_sample=False") == 1024
    assert generation_budget("do_sample=False") is None
    for text in ("max_new_tokens=1k", "max_new_tokens=1.5", "max_new_tokens=0", "max_new_tokens=true"):
        with pytest.raises(ValueError, match="max_new_tokens="):
            generation_budget(text)


def test_capability_stops_on_a_budget_it_cannot_read(tmp_path, capsys):
    from ablator.cli import main
    from ablator.manifest import init_manifest

    run_dir = tmp_path / "run"
    init_manifest(run_dir, model="m", config="capability", seed=0)
    code = main(["capability", "--model", "m", "--run-dir", str(run_dir), "--gen-kwargs", "max_new_tokens=lots"])
    assert code == 2
    assert "max_new_tokens='lots'" in capsys.readouterr().err


def test_a_json_object_is_read_as_the_harness_cli_reads_it():
    """PR #449 review round 8: `MergeDictAction` reads a first token that is a JSON object and passes over the rest."""
    assert generation_budget('{"max_new_tokens":1024}') == 1024
    assert parse_gen_kwargs('{"max_new_tokens":1024,"do_sample":false}') == {"max_new_tokens": 1024,
                                                                             "do_sample": False}
    assert generation_budget('{"max_new_tokens":1024} max_new_tokens=8') == 1024


def test_a_budget_named_as_null_stops_the_run():
    """PR #449 review round 9: a null budget is not a budget left out."""
    with pytest.raises(ValueError, match="null"):
        generation_budget('{"max_new_tokens":null}')
    assert generation_budget('{"do_sample":false}') is None


def test_an_integer_literal_is_read_as_the_harness_cli_reads_it():
    """PR #449 review round 10: the harness reads `0x400` through `ast.literal_eval` as 1024."""
    assert generation_budget("max_new_tokens=0x400") == 1024
    assert parse_gen_kwargs("max_new_tokens=0b10,stop=abc") == {"max_new_tokens": 2, "stop": "abc"}
    with pytest.raises(ValueError, match="max_new_tokens="):
        generation_budget("max_new_tokens=[1024]")

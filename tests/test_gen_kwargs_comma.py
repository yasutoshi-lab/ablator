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


def test_a_comma_inside_a_value_stays_in_the_value():
    """PR #449 review round 1: two different stop lists are two settings."""
    a = parse_gen_kwargs("until=['a','b'],max_new_tokens=8")
    b = parse_gen_kwargs("until=['a','c'],max_new_tokens=8")
    assert a == {"until": "['a','b']", "max_new_tokens": 8}
    assert a != b
    # Text inside a quoted value is not read as another key (round 2).
    quoted = parse_gen_kwargs("max_new_tokens=128,until='stop,max_new_tokens=8'")
    assert quoted == {"max_new_tokens": 128, "until": "'stop,max_new_tokens=8'"}
    assert generation_budget("max_new_tokens=128,until='stop,max_new_tokens=8'") == 128
    assert parse_gen_kwargs("until=['a', 'b'] max_new_tokens=8") == {"until": "['a', 'b']", "max_new_tokens": 8}
    # A comma in an unquoted value that starts no key stays in the value, and an escaped quote does not close one
    # (round 3).
    assert parse_gen_kwargs("until=foo,bar") != parse_gen_kwargs("until=foo,baz")
    assert parse_gen_kwargs("until=foo,bar,max_new_tokens=8") == {"until": "foo,bar", "max_new_tokens": 8}
    assert generation_budget("until='don\\'t',max_new_tokens=128") == 128
    # An apostrophe inside an unquoted word is a letter, and a quote that never closes hides nothing (round 4).
    assert parse_gen_kwargs("until=don't max_new_tokens=128") == {"until": "don't", "max_new_tokens": 128}
    assert generation_budget("until='open max_new_tokens=128") == 128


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

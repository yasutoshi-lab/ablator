"""The configs dir a call reads does not depend on the working directory, and a dir without the file a call reads
is refused instead of running on the code's defaults (issue #992). CPU only; every refusal comes before a model is
loaded."""

from pathlib import Path

import pytest
import yaml

from ablator import config
from ablator.cli import main

CHECKOUT_CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def test_the_default_is_the_checkouts_configs_from_any_working_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert config.default_config_root() == CHECKOUT_CONFIGS
    assert config.config_file_problem(None, "eval/default.yaml") is None
    assert config.reporting() == config.reporting(CHECKOUT_CONFIGS)


def test_a_named_configs_dir_is_read(tmp_path):
    (tmp_path / "eval").mkdir()
    (tmp_path / "eval" / "default.yaml").write_text(
        yaml.safe_dump({"capability": {"gen_kwargs": "max_new_tokens=4096"}}), encoding="utf-8")
    assert config.generation(tmp_path)["budget"] == 4096
    assert config.config_file_problem(tmp_path, "edit/default.yaml") is not None


@pytest.mark.parametrize("argv", [
    ["capability", "--model", "m", "--run-dir", "{run}", "--config-root", "{empty}"],
    ["sweep", "--model", "m", "--config-root", "{empty}"],
])
def test_a_configs_dir_without_the_file_is_refused(tmp_path, capsys, argv):
    empty = tmp_path / "empty"
    empty.mkdir()
    run = tmp_path / "run"
    argv = [a.format(run=run, empty=empty) for a in argv]
    assert main(argv) == 2
    assert "issue #992" in capsys.readouterr().err


def test_an_edit_on_a_configs_dir_without_the_file_is_refused(tmp_path, capsys):
    from ablator import manifest as manifest_mod

    run = tmp_path / "run"
    manifest_mod.init_manifest(run, model="m", config="c", seed=0)
    empty = tmp_path / "empty"
    empty.mkdir()
    assert main(["edit", "--model", "m", "--run-dir", str(run), "--config-root", str(empty)]) == 2
    assert "edit/default.yaml" in capsys.readouterr().err


def test_gen_kwargs_json_with_whitespace_and_merge_dict_action():
    """Issue #1515 (Defect 3): standard whitespace-containing JSON gen_kwargs parse cleanly everywhere."""
    from ablator import capability_cache as ccache

    spaced_json = '{ "max_new_tokens": 1024, "do_sample": false }'
    compact_json = '{"max_new_tokens":1024,"do_sample":false}'

    assert config._gen_kwargs_json(spaced_json) == {"max_new_tokens": 1024, "do_sample": False}
    assert config.parse_gen_kwargs(spaced_json) == {"max_new_tokens": 1024, "do_sample": False}
    assert config.generation_budget(spaced_json) == 1024
    assert config.hand_cap_to_backend([spaced_json], "hf") == ['{"max_gen_toks":1024,"do_sample":false}']
    assert config.hand_cap_to_backend(spaced_json.split(), "hf") == ['{"max_gen_toks":1024,"do_sample":false}']
    assert config.harness_gen_kwargs(spaced_json.split()) == {"max_new_tokens": 1024, "do_sample": False}
    assert ccache._canonical_gen_kwargs(spaced_json) == ccache._canonical_gen_kwargs(compact_json)

    # Preserve PR #449 MergeDictAction case where JSON object is followed by extra whitespace-separated tokens.
    assert config._gen_kwargs_json('{"max_new_tokens":1024} extra_token') == {"max_new_tokens": 1024}
    assert config.generation_budget('{"max_new_tokens":1024} extra_token') == 1024
    assert config.hand_cap_to_backend(['{"max_new_tokens": 1024}', "extra_token"], "vllm") == ['{"max_gen_toks":1024}']

    # Conflicting budget aliases inside whitespace JSON are still refused.
    with pytest.raises(ValueError):
        config.generation_budget('{ "max_new_tokens": 1024, "max_tokens": 512 }')
    with pytest.raises(ValueError):
        config.hand_cap_to_backend(['{ "max_new_tokens": 1024, "max_tokens": 512 }'], "hf")

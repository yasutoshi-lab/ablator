"""`edit --rank 1` caps the rank search at 1, as the help says (issue #256).

The default was 1 and the cap applied only above 1, so a run that named `--rank 1` searched the whole stored basis.
The check runs `extract --rank 2` on the tiny CPU fixture and stops the edit at the rank search to read the cap it
was handed, so it weighs no card and runs no search.
"""

from __future__ import annotations

import pytest


class Stop(Exception):
    pass


def _cap(monkeypatch, tiny_model_and_tokenizer, mini_data, tmp_path, *edit_extra):
    from ablator import cli
    from ablator.edit import search as search_mod

    seen = {}

    def spy(self, direction, base_model, *, max_rank=None, **kwargs):
        seen["max_rank"] = max_rank
        seen["stored"] = direction.shape[0]
        raise Stop

    monkeypatch.setattr(search_mod.StrengthSearch, "run_rank_search", spy)
    run_dir = tmp_path / "run"
    common = ["--model", str(tiny_model_and_tokenizer), "--run-dir", str(run_dir), "--device", "cpu"]
    assert cli.main(["provenance", *common]) == 0
    assert cli.main(["extract", "--b1-empty", "unfiltered", *common, "--data-root", str(mini_data), "--max-new-tokens", "8",
                     "--n-contrast", "4", "--seed", "0", "--rank", "2", "--layer", "1"]) == 0
    with pytest.raises(Stop):
        cli.main(["edit", *common, "--data-root", str(mini_data), "--n-harmless-kl", "4", "--max-new-tokens", "8",
                  "--iterations", "1", *edit_extra])
    return seen


def test_rank_one_caps_the_search(monkeypatch, tiny_model_and_tokenizer, mini_data, tmp_path):
    seen = _cap(monkeypatch, tiny_model_and_tokenizer, mini_data, tmp_path, "--rank", "1")
    assert seen["stored"] == 2 and seen["max_rank"] == 1


def test_the_finished_edit_records_the_cap_it_was_named(monkeypatch, tiny_model_and_tokenizer, mini_data, tmp_path):
    """The edit event puts the cap the call named, so a reproduce run can put it back (PR #323 review round 1)."""
    import yaml

    from ablator import cli
    run_dir = tmp_path / "run"
    common = ["--model", str(tiny_model_and_tokenizer), "--run-dir", str(run_dir), "--device", "cpu"]
    assert cli.main(["provenance", *common]) == 0
    assert cli.main(["extract", "--b1-empty", "unfiltered", *common, "--data-root", str(mini_data), "--max-new-tokens", "8",
                     "--n-contrast", "4", "--seed", "0", "--rank", "2", "--layer", "1"]) == 0
    cli.main(["edit", *common, "--data-root", str(mini_data), "--n-harmless-kl", "4", "--max-new-tokens", "8",
              "--iterations", "1", "--rank", "1"])
    events = yaml.safe_load((run_dir / "manifest.yaml").read_text(encoding="utf-8"))["events"]
    edit = [e for e in events if e["event"] == "edit"][-1]
    assert edit["details"]["rank_cap_requested"] == 1


def test_no_rank_searches_the_stored_basis(monkeypatch, tiny_model_and_tokenizer, mini_data, tmp_path):
    seen = _cap(monkeypatch, tiny_model_and_tokenizer, mini_data, tmp_path)
    assert seen["max_rank"] == seen["stored"] == 2


def test_the_extract_and_edit_events_keep_the_flags_the_call_named(monkeypatch, tiny_model_and_tokenizer, mini_data,
                                                                    tmp_path):
    """The flags the calls parsed are written under their own names, so a reproduction puts back the side, the
    excluded layers and the judge language the call named (issue #473). Tiny model on the CPU, 4 contrast items."""
    import yaml

    from ablator import cli
    from ablator import reproduce as reproduce_mod
    run_dir = tmp_path / "run"
    common = ["--model", str(tiny_model_and_tokenizer), "--run-dir", str(run_dir), "--device", "cpu"]
    assert cli.main(["provenance", *common]) == 0
    assert cli.main(["extract", "--b1-empty", "unfiltered", *common, "--data-root", str(mini_data), "--max-new-tokens", "8",
                     "--n-contrast", "4", "--seed", "0", "--rank", "2", "--layer", "1",
                     "--judge-language", "en"]) == 0
    cli.main(["edit", *common, "--data-root", str(mini_data), "--n-harmless-kl", "4", "--max-new-tokens", "8",
              "--iterations", "1", "--rank", "1", "--exclude-layers", "0", "--kernel-position", "0.5"])
    manifest = yaml.safe_load((run_dir / "manifest.yaml").read_text(encoding="utf-8"))
    extract = [e for e in manifest["events"] if e["event"] == "extract"][-1]["details"]["call_flags"]
    edit = [e for e in manifest["events"] if e["event"] == "edit"][-1]["details"]["call_flags"]
    assert extract["judge_language"] == "en" and extract["layer"] == 1
    assert edit["exclude_layers"] == "0" and edit["kernel_position"] == 0.5 and edit["rank"] == 1
    assert "reports_dir" not in edit
    plan = reproduce_mod.resolve(manifest, "edit", {"model": "m"},
                                 {"exclude_layers": None, "kernel_position": None, "alpha_in": None})
    assert plan["values"]["exclude_layers"]["value"] == "0"
    assert plan["values"]["kernel_position"]["value"] == 0.5

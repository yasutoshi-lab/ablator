"""The routing call's default sets are sets the data root holds, a missing set ends the call before the model is
loaded, and the `--batch-search-*` flags reach the search (issue #274). Nothing is loaded: the loader and the search
are stand-ins, so no card is weighed."""

from __future__ import annotations

from pathlib import Path

import pytest

from ablator import cli
from ablator import manifest as manifest_mod
from ablator.data import load_prompt_set

DATA = Path(__file__).resolve().parents[1] / "data"


def _routing_args(tmp_path, *extra):
    run_dir = tmp_path / "run"
    manifest_mod.init_manifest(run_dir, model="test/fixture-base", config="routing", seed=0)
    return run_dir, ["routing", "--run-dir", str(run_dir), "--model", "test/fixture-base",
                     "--out", str(tmp_path / "routing"), "--data-root", str(DATA), *extra]


def test_the_default_sets_are_in_the_data_root(tmp_path):
    _, argv = _routing_args(tmp_path)
    args = cli.build_parser().parse_args(argv)
    for side, name in zip(("harmful", "benign"), args.sets):
        assert load_prompt_set(Path(args.data_root), side, name).prompts


def test_a_missing_set_ends_the_call_before_the_load(tmp_path, monkeypatch):
    def no_load(*args, **kwargs):
        raise AssertionError("the model was loaded for a set the data root does not hold")

    monkeypatch.setattr(cli, "load_model_and_tokenizer", no_load)
    run_dir, argv = _routing_args(tmp_path, "--sets", "pool_en", "benign_en")
    assert cli.main(argv) == 1
    event = manifest_mod.load(run_dir)["events"][-1]
    assert event["status"] == "error" and "not in the data root" in event["details"]["reason"]


def test_the_batch_search_flags_reach_the_search(tmp_path, monkeypatch):
    from ablator import batch

    seen = {}

    def resolve(model, tokenizer, prompts, **kwargs):
        seen.update(kwargs)
        return {"used": None, "reason": "stopped by the test"}

    from types import SimpleNamespace

    monkeypatch.setattr(cli, "load_model_and_tokenizer",
                        lambda *a, **k: (SimpleNamespace(config=SimpleNamespace()), object()))
    monkeypatch.setattr(cli, "expert_count_from", lambda config: (None, None))
    monkeypatch.setattr(cli.routing, "scoring_function_from", lambda config: (None, None))
    monkeypatch.setattr(batch, "resolve", resolve)
    _, argv = _routing_args(tmp_path, "--batch-size", "auto", "--batch-search-limit", "4",
                            "--batch-search-warmup", "2", "--batch-search-sample", "3")
    assert cli.main(argv) == 1
    assert seen["limit"] == 4 and seen["warmup"] == 2 and seen["sample_n"] == 3

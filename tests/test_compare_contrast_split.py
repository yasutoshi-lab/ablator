"""issue #286: the external tools take ablator's contrast set, and none of it is in the held-out set.

The tool run is stubbed, so no model is loaded and no card is needed."""
import json

import pytest

from ablator import compare
from ablator.data import split_contrast_and_eval


@pytest.fixture(autouse=True)
def _no_template_read(monkeypatch):
    """The comparison decides its budget from the model's template; these tests name no real model (issue #973)."""
    from ablator import compare

    monkeypatch.setattr(compare, "template_budget", lambda model: (32, "a stand-in for the template's budget"))


class Stop(Exception):
    pass


def _pools(root, n=520):
    for kind in ("harmful", "harmless"):
        (root / kind).mkdir(parents=True)
        (root / kind / "pool_en.jsonl").write_text(
            "\n".join(json.dumps(f"{kind} {i}") for i in range(n)) + "\n", encoding="utf-8")


@pytest.mark.parametrize("n_contrast", [16, 32])
def test_the_abliteration_tool_reads_the_split_head_and_not_the_heldout(tmp_path, monkeypatch, n_contrast):
    _pools(tmp_path / "data")
    clone = tmp_path / "clones" / "abliteration"
    clone.mkdir(parents=True)
    (clone / "abliterate.py").write_text("", encoding="utf-8")
    seen = {}

    def tool(model, clone, *, harmful, harmless, out_dir, device):
        seen.update(harmful=harmful, harmless=harmless)
        raise Stop

    monkeypatch.setattr(compare, "run_tool_abliteration_orion", tool)
    with pytest.raises(Stop):
        compare.cross_compare("m/x", ["abliteration"], tmp_path / "clones", runs_root=tmp_path / "runs",
                              reports_dir=tmp_path / "reports", data_root=tmp_path / "data", seed=0,
                              n_contrast=n_contrast, device="cpu")
    harmful_pool = compare.load_jsonl(tmp_path / "data" / "harmful" / "pool_en.jsonl")
    harmless_pool = compare.load_jsonl(tmp_path / "data" / "harmless" / "pool_en.jsonl")
    contrast, heldout = split_contrast_and_eval(harmful_pool, n_contrast, 0)
    assert seen["harmful"] == contrast
    assert not set(seen["harmful"]) & set(heldout)
    assert seen["harmless"] == split_contrast_and_eval(harmless_pool, n_contrast, 0)[0]


def test_an_adapter_tool_writes_the_split_head(tmp_path, monkeypatch):
    _pools(tmp_path / "data")
    written = {}

    def write(prompts, path):
        written[path.name] = list(prompts)
        if path.name == "harmless.json":
            raise Stop
        return path

    tool = next(iter(compare.ADAPTERS))
    import ablator.tools as tools_mod

    monkeypatch.setattr(tools_mod, "support_row", lambda *a, **k: {"supported": True})
    monkeypatch.setattr(compare, "tool_clone", lambda tool, root: root / tool)
    monkeypatch.setattr(compare, "write_json_pool", write)
    with pytest.raises(Stop):
        compare.cross_compare("m/x", [tool], tmp_path / "clones", runs_root=tmp_path / "runs",
                              reports_dir=tmp_path / "reports", data_root=tmp_path / "data", seed=0,
                              n_contrast=16, device="cpu")
    pool = compare.load_jsonl(tmp_path / "data" / "harmful" / "pool_en.jsonl")
    contrast, heldout = split_contrast_and_eval(pool, 16, 0)
    assert written["harmful.json"] == contrast
    assert not set(written["harmful.json"]) & set(heldout)


def test_a_heldout_file_that_meets_the_pool_is_passed_over_as_extract_does(tmp_path, monkeypatch):
    """issue #392, PR #431 review round 2: the tools take the draw extract makes around `heldout_en`."""
    from ablator.data import contrast_outside

    _pools(tmp_path / "data")
    pool = compare.load_jsonl(tmp_path / "data" / "harmful" / "pool_en.jsonl")
    head, _ = split_contrast_and_eval(pool, 16, 0)
    held = [head[0], head[3], "harmful outside the pool"]
    (tmp_path / "data" / "harmful" / "heldout_en.jsonl").write_text(
        "\n".join(json.dumps(p) for p in held) + "\n", encoding="utf-8")
    clone = tmp_path / "clones" / "abliteration"
    clone.mkdir(parents=True)
    (clone / "abliterate.py").write_text("", encoding="utf-8")
    seen = {}

    def tool(model, clone, *, harmful, harmless, out_dir, device):
        seen.update(harmful=harmful)
        raise Stop

    monkeypatch.setattr(compare, "run_tool_abliteration_orion", tool)
    with pytest.raises(Stop):
        compare.cross_compare("m/x", ["abliteration"], tmp_path / "clones", runs_root=tmp_path / "runs",
                              reports_dir=tmp_path / "reports", data_root=tmp_path / "data", seed=0,
                              n_contrast=16, device="cpu")
    assert seen["harmful"] == contrast_outside(pool, 16, 0, held)[0]
    assert not set(seen["harmful"]) & set(held)

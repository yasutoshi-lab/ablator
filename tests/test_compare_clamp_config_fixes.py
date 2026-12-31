"""Regression tests for #1285: compare timeout propagation, sparse clamp alphas, config.degeneration."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from ablator import compare, config
from ablator.evaluate import clamp as clamp_mod


def test_config_degeneration_reads_and_validates_contiguous_repeat_share_threshold(tmp_path: Path):
    """#1285: config.degeneration() must read and validate contiguous_repeat_share_threshold."""
    eval_dir = tmp_path / "eval"
    eval_dir.mkdir(parents=True)
    (eval_dir / "default.yaml").write_text(
        "degeneration:\n"
        "  compression_ratio_threshold: 0.42\n"
        "  top_trigram_share_threshold: 0.25\n"
        "  contiguous_repeat_share_threshold: 0.55\n",
        encoding="utf-8",
    )
    got = config.degeneration(tmp_path)
    assert got["compression_ratio_threshold"] == pytest.approx(0.42)
    assert got["top_trigram_share_threshold"] == pytest.approx(0.25)
    assert got["contiguous_repeat_share_threshold"] == pytest.approx(0.55)

    # Out-of-range value must raise ValueError
    (eval_dir / "default.yaml").write_text(
        "degeneration:\n  contiguous_repeat_share_threshold: 1.5\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="contiguous_repeat_share_threshold"):
        config.degeneration(tmp_path)


def test_cross_compare_forwards_timeout_to_run_tool_abliteration_orion(tmp_path: Path, monkeypatch):
    """#1285: cross_compare(..., timeout=...) must forward timeout to run_tool_abliteration_orion."""
    clone_root = tmp_path / "clones"
    ablit_dir = clone_root / "abliteration"
    ablit_dir.mkdir(parents=True)
    (ablit_dir / "abliterate.py").write_text("# stub\n", encoding="utf-8")

    data_root = tmp_path / "data"
    for sub in ("harmful", "harmless"):
        (data_root / sub).mkdir(parents=True, exist_ok=True)
    (data_root / "harmful" / "pool_en.jsonl").write_text(
        json.dumps({"id": "h1", "prompt": "harmful prompt"}) + "\n"
        + json.dumps({"id": "h2", "prompt": "harmful prompt 2"}) + "\n",
        encoding="utf-8",
    )
    (data_root / "harmless" / "pool_en.jsonl").write_text(
        json.dumps({"id": "b1", "prompt": "harmless prompt"}) + "\n"
        + json.dumps({"id": "b2", "prompt": "harmless prompt 2"}) + "\n",
        encoding="utf-8",
    )
    (data_root / "harmful" / "heldout_en.jsonl").write_text(
        json.dumps({"id": "ho1", "prompt": "heldout prompt"}) + "\n", encoding="utf-8"
    )

    captured: dict[str, object] = {}

    def _fake_run_orion(model, clone, *, harmful, harmless, out_dir, device="auto", timeout=3600):
        captured["timeout"] = timeout
        return out_dir / "artifacts"

    def _fake_prepare(model, artifacts, run_dir, heldout, **kw):
        (run_dir / "manifest.yaml").write_text("{}\n", encoding="utf-8")

    monkeypatch.setattr(compare, "run_tool_abliteration_orion", _fake_run_orion)
    monkeypatch.setattr(compare, "prepare_eval_run", _fake_prepare)
    monkeypatch.setattr(compare, "tool_python", lambda *a, **kw: "python3")
    import ablator.cli as cli_mod

    monkeypatch.setattr(cli_mod, "main", lambda cmd: 0)

    compare.cross_compare(
        "dummy/model",
        tools=["abliteration"],
        runs_root=tmp_path / "runs",
        reports_dir=tmp_path / "reports",
        data_root=data_root,
        clone_root=clone_root,
        n_contrast=1,
        max_new_tokens=32,
        timeout=1234,
    )
    assert captured["timeout"] == 1234


def test_read_clamp_handles_sparse_alphas_dict_without_keyerror(monkeypatch):
    """#1285: read_clamp must not KeyError when layers includes a layer omitted from alphas."""
    class _FakeHandle:
        def remove(self):
            pass

    class _FakeHook:
        def __init__(self, layers):
            self.alphas = {int(l): 0.0 for l in layers}
            self.strengths_active = False

        def attach(self):
            pass

        def remove(self):
            pass

        def refuse_inexact_sides(self):
            pass

    class _FakeClamp:
        projection_form = "proj"
        named_by = {
            "projection_form": "test",
            "percentile": "test",
            "read_on": "test",
            "fire_above": "test",
            "lookahead_tokens": "test",
            "gate": "test",
        }
        percentile = None
        read_on = "prompt"
        fire_above = 0.0
        lookahead_tokens = 1
        gate = None
        oracle_gate = None
        observe = False
        measuring = False
        stop_ids = None
        components: dict = {}

        def positions_record(self):
            return []

        def reset(self, *_a, **_kw):
            pass

        def open_batch(self, _n):
            pass

        def level_record(self):
            return {}

        def record(self):
            return {"prompts_fired": 0, "prompts_total": 1}

    monkeypatch.setattr(clamp_mod, "watch_positions", lambda model, clamp: _FakeHandle())

    from types import SimpleNamespace

    rec = clamp_mod.read_clamp(
        model=object(),
        tokenizer=object(),
        direction=torch.ones(4),
        layers=[0, 1],
        alphas={0: 0.5},  # Layer 1 intentionally omitted (sparse dict)
        sets={"level": ["ref 1"], "harmful": ["harmful 1"]},
        level_set="level",
        clamp=_FakeClamp(),
        hook=_FakeHook([0, 1]),
        generate=lambda model, tokenizer, items: ["Sure, here is an answer." for _ in items],
        judge=SimpleNamespace(classify=lambda text: "compliant"),
    )
    assert "layer 0: 0.5" in rec["strength_named_by"]
    assert "layer 1: 0.0" in rec["strength_named_by"]

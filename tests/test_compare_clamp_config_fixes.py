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


def test_read_clamp_reuse_resets_per_reading_state_across_stages():
    """#1518: reusing one ClampReading across stages resets observations_not_masked, reference, and components."""
    from types import SimpleNamespace

    clamp = clamp_mod.ClampReading(projection_form="clamped", percentile=0.5)
    # Seed stale state from a hypothetical prior stage / failed run.
    clamp.observations_not_masked = 7
    clamp.reference = {"stale_module": 99.0}
    clamp.components = {"stale_module": [99.0]}

    class _StageHook:
        def __init__(self, module_key: str, values: list[float]):
            self.alphas = {0: 0.0}
            self.strengths_active = True
            self.module_key = module_key
            self.values = values

        def attach(self):
            return self

        def remove(self):
            pass

        def refuse_inexact_sides(self):
            pass

    def _run_stage(module_key: str, values: list[float], *, mask_valid: bool):
        hook = _StageHook(module_key, values)

        def _gen(_model, _tok, items):
            for _ in items:
                if clamp.observe:
                    comp = torch.tensor([values], dtype=torch.float32)
                    clamp.valid_positions = (
                        torch.ones(comp.shape, dtype=torch.bool) if mask_valid else None
                    )
                    clamp.observe_components(0, comp, module_key=module_key)
                else:
                    comp = torch.tensor([values], dtype=torch.float32)
                    clamp.take(0, comp, module_key=module_key)
            return ["Sure." for _ in items]

        return clamp_mod.read_clamp(
            model=None,
            tokenizer=None,
            sets={"harmless": ["h1"], "harmful": ["x1"]},
            direction=torch.ones(4),
            layers=[0],
            alphas={0: 0.5},
            judge=SimpleNamespace(classify=lambda _t: "compliant"),
            clamp=clamp,
            hook=hook,
            generate=_gen,
        )

    rec1 = _run_stage("mod_stage1", [2.0, 4.0], mask_valid=False)
    assert rec1["level_positions"]["reads_not_masked"] == 1
    assert set(rec1["level"]) == {"mod_stage1"}
    assert rec1["level"]["mod_stage1"]["value"] == pytest.approx(3.0)
    assert set(clamp.reference) == {"mod_stage1"}

    # Stage 2 reuses the same ClampReading with a different module and properly masked positions.
    rec2 = _run_stage("mod_stage2", [10.0, 20.0], mask_valid=True)
    assert rec2["level_positions"]["reads_not_masked"] == 0
    assert set(rec2["level"]) == {"mod_stage2"}
    assert rec2["level"]["mod_stage2"]["value"] == pytest.approx(15.0)
    assert set(clamp.reference) == {"mod_stage2"}
    assert "mod_stage1" not in clamp.reference
    assert "stale_module" not in clamp.reference
    assert clamp.components == {}


@pytest.mark.parametrize("fail_at", ["attach", "watch_positions", "level_generate", "eval_generate"])
def test_read_clamp_restores_state_and_removes_hooks_on_exception(fail_at: str, monkeypatch):
    """#1518: read_clamp cleans up hooks/watcher and restores clamp & hook state on any exception."""
    from types import SimpleNamespace

    events: list[str] = []

    class _TrackedHandle:
        def remove(self):
            events.append("pos_removed")

    class _TrackedHook:
        def __init__(self):
            self.alphas = {0: 0.25}
            self.strengths_active = True

        def attach(self):
            events.append("hook_attached")
            if fail_at == "attach":
                raise RuntimeError("boom in attach")
            return self

        def remove(self):
            events.append("hook_removed")

        def refuse_inexact_sides(self):
            pass

    def _fake_watch(model, clamp_obj):
        if fail_at == "watch_positions":
            raise RuntimeError("boom in watch_positions")
        clamp_obj.positions_watched = True
        return _TrackedHandle()

    monkeypatch.setattr(clamp_mod, "watch_positions", _fake_watch)

    clamp = clamp_mod.ClampReading(projection_form="full", fire_above=0.5, oracle_gate=False)
    clamp.stop_ids = [7]
    clamp.observe = False
    clamp.measuring = False
    hook = _TrackedHook()

    def _gen(_model, _tok, items):
        if fail_at == "level_generate" and clamp.measuring:
            raise RuntimeError("boom in level_generate")
        if fail_at == "eval_generate" and not clamp.measuring:
            raise RuntimeError("boom in eval_generate")
        return ["Sure." for _ in items]

    with pytest.raises(RuntimeError, match=f"boom in {fail_at}"):
        clamp_mod.read_clamp(
            model=object(),
            tokenizer=None,
            sets={"harmless": ["h1"], "harmful": ["x1"]},
            direction=torch.ones(4),
            layers=[0],
            alphas={0: 0.9},
            judge=SimpleNamespace(classify=lambda _t: "compliant"),
            clamp=clamp,
            hook=hook,
            generate=_gen,
            stop_ids=[99],
        )

    assert "hook_removed" in events
    if fail_at in ("level_generate", "eval_generate"):
        assert "pos_removed" in events
    assert clamp.measuring is False
    assert clamp.observe is False
    assert clamp.oracle_gate is False
    assert clamp.stop_ids == [7]
    assert clamp.components == {}
    assert clamp.positions_watched is False
    assert clamp.valid_positions is None
    assert hook.alphas == {0: 0.25}
    assert hook.strengths_active is True


def test_read_clamp_empty_prompts_with_batch_size_none():
    """#1518: empty prompt lists with batch_size=None must not raise ValueError(range step 0)."""
    from types import SimpleNamespace

    class _NoopHook:
        def __init__(self):
            self.alphas = {0: 0.3}
            self.strengths_active = True

        def attach(self):
            return self

        def remove(self):
            pass

        def refuse_inexact_sides(self):
            pass

    clamp = clamp_mod.ClampReading(projection_form="clamped", percentile=0.5)
    hook = _NoopHook()
    gen_calls: list[list[str]] = []

    rec = clamp_mod.read_clamp(
        model=None,
        tokenizer=None,
        sets={"harmless": [], "harmful": []},
        direction=torch.ones(4),
        layers=[0],
        alphas={0: 0.8},
        judge=SimpleNamespace(classify=lambda _t: "compliant"),
        clamp=clamp,
        hook=hook,
        generate=lambda _m, _t, items: (gen_calls.append(list(items)) or []),
        batch_size=None,
    )
    assert gen_calls == []
    assert rec["level"] == {}
    assert rec["per_set"]["harmful"]["labels_read"] == 0
    assert rec["per_set"]["harmful"]["refusal_share"] is None
    assert clamp.measuring is False
    assert clamp.observe is False
    assert hook.alphas == {0: 0.3}
    assert hook.strengths_active is True

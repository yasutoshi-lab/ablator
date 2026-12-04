"""The capability path plans its vLLM settings the way the judge path does (issue #281).

The plan was made on every card the host has, at `budget + 1024` whatever the model's own window, and a call whose
generation kwargs named no budget raised inside the planner. The snapshots here are written by hand, so the tests
weigh no card: the cards they plan on are the ones the test names.
"""

from __future__ import annotations

import json
from pathlib import Path

from ablator import backend
from ablator.evaluate import capability

GIB = 2 ** 30


def snap(cards, ram_gib=46):
    return {"gpus": [{"index": i, "free_bytes": free, "total_bytes": total,
                      "headroom_bytes": backend.headroom_bytes(total)}
                     for i, (free, total) in enumerate(cards)],
            "ram_available_bytes": ram_gib * GIB, "read_at": 1000.0, "clock": "monotonic",
            "device_count": len(cards)}


def test_the_context_is_no_wider_than_the_models_window(monkeypatch):
    monkeypatch.setattr(backend, "vllm_available", lambda: True)
    decision = backend.derive_settings("vllm", "model", 4096, snapshot=snap([(48 * GIB, 49 * GIB)]),
                                       size=8 * GIB, native_context=4096)
    assert decision["backend"] == "vllm" and decision["chosen"]["max_model_len"] <= 4096
    assert decision["native_context"] == 4096


def test_the_plan_is_made_on_the_card_the_run_named(monkeypatch):
    monkeypatch.setattr(backend, "vllm_available", lambda: True)
    two = snap([(20 * GIB, 24 * GIB), (20 * GIB, 24 * GIB)])
    decision = backend.derive_settings("vllm", "model", 256, snapshot=two, size=30 * GIB, logical_card=1)
    assert decision["cards_planned_on"] == [1]
    settings = decision["chosen"].get("settings") or decision["chosen"]
    assert backend.cards_spanned(settings) == 1
    missing = backend.derive_settings("vllm", "model", 256, snapshot=two, size=8 * GIB, logical_card=3)
    assert missing["backend"] == "hf" and "(3) is not in the snapshot" in missing["fallback_reason"]


def test_a_call_without_a_budget_is_not_planned(monkeypatch, tmp_path):
    monkeypatch.setattr(backend, "vllm_available", lambda: True)
    decision = backend.derive_settings("vllm", "model", None, snapshot=snap([(48 * GIB, 49 * GIB)]), size=8 * GIB)
    assert decision["backend"] == "hf" and decision["chosen"] is None

    from ablator import cli
    from ablator import manifest as manifest_mod

    run_dir = tmp_path / "run"
    manifest_mod.init_manifest(run_dir, model="org/model", config="capability", seed=0)
    (run_dir / "artifacts").mkdir()
    called = []
    monkeypatch.setattr(capability, "run_lm_eval", lambda *a, **k: called.append(a))
    args = cli.build_parser().parse_args(["capability", "--model", "org/model", "--run-dir", str(run_dir),
                                          "--backend", "vllm", "--gen-kwargs", "temperature=0"])
    assert cli.cmd_capability(args) == 1 and not called


def test_the_harness_sees_only_the_card_it_was_planned_on(tmp_path, monkeypatch):
    monkeypatch.setattr(capability, "_lm_eval_version", lambda: "0.4.13")
    envs = []

    def fake_run(cmd, **kwargs):
        envs.append(kwargs.get("env"))
        out = Path(cmd[cmd.index("--output_path") + 1])
        out.mkdir(parents=True, exist_ok=True)
        (out / "lm_eval_results.json").write_text(json.dumps({"results": {}}), encoding="utf-8")

        class Proc:
            returncode = 0
            stderr = ""

        return Proc()

    monkeypatch.setattr(capability.subprocess, "run", fake_run)
    record = capability.run_lm_eval("org/model", tmp_path / "out", model_args="pretrained=org/model",
                                    model_backend="vllm", visible_card=1)
    assert envs[-1]["CUDA_VISIBLE_DEVICES"] == "1" and record["visible_card"] == 1
    capability.run_lm_eval("org/model", tmp_path / "out2")
    assert envs[-1] is None

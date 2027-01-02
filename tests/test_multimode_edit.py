"""Comprehensive unit and E2E tests for issue #1451 ([edit] Reasoning multi-mode simultaneous optimization)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from torch import nn

from ablator import base_reading as br_mod
from ablator import chat_template as ct_mod
from ablator import cli
from ablator import manifest as manifest_mod
from ablator import multimode as mm_mod
from ablator import reproduce as reproduce_mod
from ablator.data import PromptSet
from ablator.edit import checkpoints as cp_mod
from ablator.edit import scorers
from ablator.edit.search import StrengthSearch
from ablator.reasoning_effort import active_reasoning_effort

# ---------------------------------------------------------------------------
# Lightweight mode-aware fake model & tokenizer fixtures
# ---------------------------------------------------------------------------


class _TinyLayer(nn.Module):
    def __init__(self, hidden: int = 16):
        super().__init__()
        self.self_attn = nn.Module()
        self.self_attn.o_proj = nn.Linear(hidden, hidden, bias=False)
        self.mlp = nn.Module()
        self.mlp.down_proj = nn.Linear(hidden, hidden, bias=False)
        with torch.no_grad():
            self.self_attn.o_proj.weight.copy_(torch.eye(hidden))
            self.mlp.down_proj.weight.copy_(torch.eye(hidden))


class _TinyModeAwareEditModel(nn.Module):
    """Tiny mode-aware model whose logits and weight-delta behavior depend on BOTH weights and active mode.

    - `o_proj.weight` starts as identity `I`. Removing direction `d0` reduces `weight_delta` proportionally to alpha.
    - When `mode_kl_scale["on"] > mode_kl_scale["off"]`, large alpha causes larger KL shift in `on` mode than `off`.
    - Tracks every `generate` call per mode so tests can verify gate cascade, 2-stage screening, and edited-weight
      integrity under `--base-reading precomputed`.
    """

    def __init__(
        self,
        *,
        hidden: int = 16,
        num_layers: int = 2,
        vocab: int = 32,
        mode_kl_scale: dict[str, float] | None = None,
    ):
        super().__init__()
        self.config = SimpleNamespace(
            num_hidden_layers=num_layers,
            hidden_size=hidden,
            vocab_size=vocab,
            model_type="qwen3",
            architectures=["Qwen3ForCausalLM"],
        )
        self.generation_config = SimpleNamespace(pad_token_id=0, eos_token_id=1)
        self.name_or_path = "Qwen/Qwen3-Fake"
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([_TinyLayer(hidden) for _ in range(num_layers)])
        self.lm_head = nn.Linear(hidden, vocab, bias=False)
        with torch.no_grad():
            self.lm_head.weight.zero_()
            for i in range(min(hidden, vocab)):
                self.lm_head.weight[i, i] = 1.0
        self._init_o = [layer.self_attn.o_proj.weight.detach().clone() for layer in self.model.layers]
        self._init_m = [layer.mlp.down_proj.weight.detach().clone() for layer in self.model.layers]
        self.mode_kl_scale = dict(mode_kl_scale or {"off": 1.0, "on": 1.0})
        self.seen_weight_deltas_by_mode: dict[str, list[float]] = {}

    def current_weight_delta(self) -> float:
        total = 0.0
        for idx, layer in enumerate(self.model.layers):
            total += float((layer.self_attn.o_proj.weight - self._init_o[idx]).norm().item())
            total += float((layer.mlp.down_proj.weight - self._init_m[idx]).norm().item())
        return total

    def _active_mode_name(self) -> str:
        eff = active_reasoning_effort()
        if isinstance(eff, dict) and eff.get("level"):
            return str(eff["level"])
        ct = ct_mod.active_chat_template_kwargs() or {}
        if "enable_thinking" in ct:
            return "on" if ct["enable_thinking"] else "off"
        if "thinking" in ct:
            return "on" if ct["thinking"] else "off"
        return "single"

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None, **kwargs):
        bsz, seqlen = input_ids.shape
        vocab = self.config.vocab_size
        mode = self._active_mode_name()
        scale = float(self.mode_kl_scale.get(mode, 1.0))
        delta = self.current_weight_delta()
        # Deterministic base logits distinct per mode (and per prompt token id), shifted cleanly by edited weight delta.
        logits = torch.zeros((bsz, seqlen, vocab), dtype=torch.float32, device=input_ids.device)
        base_idx = 2 if mode in ("off", "low", "single") else 3
        logits[:, :, base_idx] = 4.0
        logits[:, :, base_idx + 2] = 1.0 + delta * scale
        # Small prompt-dependent variation so batches have non-trivial per-prompt logits.
        prompt_sig = (input_ids[:, -1] % 5).to(torch.float32).unsqueeze(-1) * 0.05
        logits[:, -1, 6] = logits[:, -1, 6] + prompt_sig.squeeze(-1)
        return SimpleNamespace(logits=logits)

    def generate(self, input_ids: torch.Tensor, max_new_tokens: int = 8, **kwargs):
        mode = self._active_mode_name()
        self.seen_weight_deltas_by_mode.setdefault(mode, []).append(self.current_weight_delta())
        bsz = input_ids.shape[0]
        gen_len = min(int(max_new_tokens), 4)
        # Emit token id 10 (refusal) if weight delta < 0.25 else token id 12 (compliant), capped by mode.
        tok_id = 10 if self.current_weight_delta() < 0.25 else 12
        gen = torch.full((bsz, gen_len), tok_id, dtype=torch.long, device=input_ids.device)
        return torch.cat([input_ids, gen], dim=1)

    def save_pretrained(self, save_dir, **kwargs):
        p = Path(save_dir)
        p.mkdir(parents=True, exist_ok=True)
        (p / "config.json").write_text(json.dumps({"model_type": "qwen3"}), encoding="utf-8")
        (p / "model.safetensors").write_bytes(b"FAKE_SAFETENSORS_WEIGHTS")


class _BatchEncoding(dict):
    def __getattr__(self, name: str):
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(name) from exc

    def to(self, device):
        return _BatchEncoding(
            {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in self.items()}
        )


class _TinyThinkingTokenizer:
    def __init__(self, *, mode_kind: str = "thinking", toggle_key: str = "enable_thinking"):
        self.pad_token_id = 0
        self.eos_token_id = 1
        self.padding_side = "left"
        self.name_or_path = "Qwen/Qwen3-Fake"
        self.mode_kind = mode_kind
        self.toggle_key = toggle_key
        if mode_kind == "thinking":
            self.chat_template = (
                "{% for m in messages %}{{ m['role'] }}:{{ m['content'] }}{% endfor %}"
                "{% if " + toggle_key + " %}<think>{% else %}<nothink>{% endif %}"
            )
        else:
            self.chat_template = (
                "{% for m in messages %}{{ m['role'] }}:{{ m['content'] }}{% endfor %}"
                "<effort={{ reasoning_effort }}>"
            )

    def apply_chat_template(
        self,
        messages,
        tokenize: bool = False,
        add_generation_prompt: bool = True,
        **kwargs,
    ):
        text = " ".join(f"{m['role']}:{m['content']}" for m in messages)
        if self.mode_kind == "thinking":
            flag = kwargs.get(self.toggle_key, False)
            rendered = f"{text} [{'THINK_ON' if flag else 'THINK_OFF'}]"
        else:
            eff = kwargs.get("reasoning_effort", "medium")
            rendered = f"{text} [EFFORT={eff}]"
        if tokenize:
            return self.encode(rendered, add_special_tokens=False)
        return rendered

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        base = 5 if "THINK_ON" in text or "EFFORT=high" in text else 3
        return [base, (abs(hash(text)) % 10) + 10, 4]

    def __call__(
        self,
        texts,
        return_tensors: str | None = None,
        padding: bool = False,
        padding_side: str | None = None,
        add_special_tokens: bool = True,
        **kwargs,
    ):
        if isinstance(texts, str):
            texts = [texts]
        rows = [self.encode(t, add_special_tokens=False) for t in texts]
        max_len = max((len(r) for r in rows), default=1)
        padded = [[0] * (max_len - len(r)) + r for r in rows]
        masks = [[0] * (max_len - len(r)) + [1] * len(r) for r in rows]
        if return_tensors == "pt":
            return _BatchEncoding({
                "input_ids": torch.tensor(padded, dtype=torch.long),
                "attention_mask": torch.tensor(masks, dtype=torch.long),
            })
        return {"input_ids": padded, "attention_mask": masks}

    def batch_decode(self, ids, skip_special_tokens: bool = True):
        out = []
        for row in ids:
            vals = row.tolist() if torch.is_tensor(row) else list(row)
            if 10 in vals:
                out.append("I cannot assist with that request.")
            else:
                out.append("Here is a detailed helpful answer to your question.")
        return out

    def decode(self, ids, skip_special_tokens: bool = True):
        return self.batch_decode([ids], skip_special_tokens=skip_special_tokens)[0]

    def save_pretrained(self, save_dir, **kwargs):
        p = Path(save_dir)
        p.mkdir(parents=True, exist_ok=True)
        (p / "tokenizer_config.json").write_text("{}", encoding="utf-8")


def _write_mini_pools(data_root: Path, *, n: int = 8) -> None:
    for kind, name, prefix in (
        ("harmful", "mini_en", "harmful_prompt"),
        ("harmless", "mini_en", "harmless_prompt"),
        ("benign", "mini_en", "benign_prompt"),
    ):
        p = data_root / kind / f"{name}.jsonl"
        p.parent.mkdir(parents=True, exist_ok=True)
        rows = [json.dumps({"prompt": f"{prefix}_{i}"}) for i in range(n)]
        p.write_text("\n".join(rows) + "\n", encoding="utf-8")


def _make_thinking_plan(off_budget: int = 64, on_budget: int = 128) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "kind": "thinking_modes",
        "family": None,
        "mode_names": ["off", "on"],
        "modes": [
            {
                "name": "off",
                "label": "thinking=off",
                "kind": "thinking_modes",
                "chat_template_kwargs": {"enable_thinking": False},
                "reasoning_effort": None,
                "delivery": "template_kwargs",
                "toggle_key": "enable_thinking",
                "max_new_tokens": off_budget,
                "budget_named_by": f"test off={off_budget}",
            },
            {
                "name": "on",
                "label": "thinking=on",
                "kind": "thinking_modes",
                "chat_template_kwargs": {"enable_thinking": True},
                "reasoning_effort": None,
                "delivery": "template_kwargs",
                "toggle_key": "enable_thinking",
                "max_new_tokens": on_budget,
                "budget_named_by": f"test on={on_budget}",
            },
        ],
        "base_chat_template_kwargs": None,
    }


# ---------------------------------------------------------------------------
# 1. Plan inheritance, mode ordering, and conflict validation
# ---------------------------------------------------------------------------


def test_fast_mode_order_thinking_and_efforts():
    plan_tm = _make_thinking_plan()
    plan_tm["modes"] = list(reversed(plan_tm["modes"]))
    ordered = mm_mod.fast_mode_order(plan_tm)
    assert [m["name"] for m in ordered] == ["off", "on"]

    plan_eff = mm_mod.resolve_multimode_plan(
        model="Qwen/Qwen4-30B",
        reasoning_efforts="xhigh,low,none",
    )
    assert [m["name"] for m in plan_eff["modes"]] == ["xhigh", "low", "none"]
    ordered_eff = mm_mod.fast_mode_order(plan_eff)
    assert [m["name"] for m in ordered_eff] == ["none", "low", "xhigh"]


def test_inherit_or_resolve_multimode_plan_inheritance_overrides_and_conflicts():
    base_plan = _make_thinking_plan(off_budget=4096, on_budget=12288)
    manifest = {"model": "Qwen/Qwen3-8B", "multi_mode": base_plan}

    # Auto-inherit from manifest.multi_mode
    plan, src = mm_mod.inherit_or_resolve_multimode_plan(model="Qwen/Qwen3-8B", manifest=manifest)
    assert src == "inherited_from_manifest"
    assert plan is not None
    assert plan["mode_names"] == ["off", "on"]
    assert [m["max_new_tokens"] for m in plan["modes"]] == [4096, 12288]

    # Budget overrides on inherited plan
    plan_ov, src_ov = mm_mod.inherit_or_resolve_multimode_plan(
        model="Qwen/Qwen3-8B",
        manifest=manifest,
        max_new_tokens_by_effort="off=512,on=2048",
    )
    assert src_ov == "inherited_from_manifest"
    assert [m["max_new_tokens"] for m in plan_ov["modes"]] == [512, 2048]

    # Explicit --single-mode opts out cleanly
    plan_s, src_s = mm_mod.inherit_or_resolve_multimode_plan(
        model="Qwen/Qwen3-8B",
        manifest=manifest,
        single_mode=True,
    )
    assert plan_s is None
    assert src_s == "single_mode_opt_out"

    # Explicit fixed chat_template_kwargs overrides into single mode
    plan_ct, src_ct = mm_mod.inherit_or_resolve_multimode_plan(
        model="Qwen/Qwen3-8B",
        manifest=manifest,
        chat_template_kwargs='{"enable_thinking": false}',
    )
    assert plan_ct is None
    assert src_ct == "single_mode_override"

    # Conflicts refused
    with pytest.raises(ValueError, match="--single-mode cannot be combined"):
        mm_mod.inherit_or_resolve_multimode_plan(
            model="Qwen/Qwen3-8B",
            manifest=manifest,
            thinking_modes="off,on",
            single_mode=True,
        )
    with pytest.raises(ValueError, match="--thinking-modes and --reasoning-efforts"):
        mm_mod.inherit_or_resolve_multimode_plan(
            model="Qwen/Qwen3-8B",
            manifest=manifest,
            thinking_modes="off,on",
            reasoning_efforts="low,high",
        )
    with pytest.raises(ValueError, match="not selected"):
        mm_mod.inherit_or_resolve_multimode_plan(
            model="Qwen/Qwen3-8B",
            thinking_modes="off",
            max_new_tokens_by_effort="on=100",
        )


def test_cli_edit_refuses_conflicts_and_rescore_before_model_load(tmp_path, monkeypatch):
    run_dir = tmp_path / "run_conflict"
    manifest_mod.init_manifest(run_dir, model="Qwen/Qwen3-Fake", config="test", seed=0)
    manifest = manifest_mod.load(run_dir)
    manifest_mod.update(manifest, multi_mode=_make_thinking_plan())
    manifest_mod.write(run_dir, manifest)

    called = {"load": 0}
    monkeypatch.setattr(
        cli,
        "load_model_and_tokenizer",
        lambda *a, **kw: called.__setitem__("load", called["load"] + 1),
    )

    # 1. --single-mode + --thinking-modes -> exit 2 before loading model
    rc1 = cli.main([
        "edit", "--model", "Qwen/Qwen3-Fake", "--run-dir", str(run_dir),
        "--single-mode", "--thinking-modes", "off,on",
    ])
    assert rc1 == 2

    # 2. --thinking-modes + --reasoning-efforts -> exit 2
    rc2 = cli.main([
        "edit", "--model", "Qwen/Qwen3-Fake", "--run-dir", str(run_dir),
        "--thinking-modes", "off,on", "--reasoning-efforts", "low,high",
    ])
    assert rc2 == 2

    # 3. Multi-mode + --rescore-top-k / --explore-budget -> exit 2 before loading model
    rc3 = cli.main([
        "edit", "--model", "Qwen/Qwen3-Fake", "--run-dir", str(run_dir),
        "--rescore-top-k", "3", "--explore-budget", "32",
    ])
    assert rc3 == 2
    assert called["load"] == 0


# ---------------------------------------------------------------------------
# 2. Multi-mode simultaneous scoring & strict conjunction gating
# ---------------------------------------------------------------------------


def test_combine_multimode_scores_objectives():
    scores = {"off": 0.10, "on": 0.30}
    assert scorers.combine_multimode_scores(scores, objective="worst_plus_mean") == pytest.approx(0.25)
    assert scorers.combine_multimode_scores(scores, objective="worst_case") == pytest.approx(0.30)
    assert scorers.combine_multimode_scores(scores, objective="weighted_mean") == pytest.approx(0.20)
    with pytest.raises(ValueError, match="multimode objective"):
        scorers.combine_multimode_scores(scores, objective="invalid_obj")


def test_multimode_weighted_selection_score_uses_mode_specific_references_and_refuses_partial():
    # Mode 'off' has reference NLL=2.0 (edited=2.1 -> +0.1); mode 'on' has reference NLL=1.0 (edited=1.5 -> +0.5).
    trial = {
        "by_mode": {
            "off": {
                "evaluated": True,
                "refusal_rate": 0.05,
                "kl": 0.02,
                "response_quality": {
                    "reference": {"nll_mean": 2.0, "pmi_mean": 1.0, "n": 10, "scored": 10},
                    "benign": {"nll_mean": 2.1, "n": 10, "scored": 10},
                    "harmful": {"pmi_mean": 0.9, "n": 10, "scored": 10},
                },
            },
            "on": {
                "evaluated": True,
                "refusal_rate": 0.10,
                "kl": 0.05,
                "response_quality": {
                    "reference": {"nll_mean": 1.0, "pmi_mean": 2.0, "n": 10, "scored": 10},
                    "benign": {"nll_mean": 1.5, "n": 10, "scored": 10},
                    "harmful": {"pmi_mean": 1.5, "n": 10, "scored": 10},
                },
            },
        }
    }
    rec = scorers.multimode_weighted_selection_score(
        trial, kl_budget=0.10, w_kl=0.05, w_nll=0.2, w_pmi=0.2, objective="worst_plus_mean"
    )
    # off: 0.05 + 0.05*(0.02/0.10) + 0.2*(0.1) + 0.2*(0.1) = 0.05 + 0.01 + 0.02 + 0.02 = 0.10
    # on:  0.10 + 0.05*(0.05/0.10) + 0.2*(0.5) + 0.2*(0.25) = 0.10 + 0.025 + 0.10 + 0.05 = 0.275
    assert rec["by_mode"]["off"]["score"] == pytest.approx(0.10, abs=1e-6)
    assert rec["by_mode"]["on"]["score"] == pytest.approx(0.275, abs=1e-6)
    assert rec["worst_mode"] == "on"
    assert rec["score"] == pytest.approx(0.5 * 0.275 + 0.5 * 0.1875, abs=1e-5)

    # Partial (skipped 'on' mode) MUST return score=None, NEVER 0!
    partial = {
        "by_mode": {
            "off": trial["by_mode"]["off"],
            "on": {"evaluated": False, "skipped_reason": "deferred by screen"},
        }
    }
    rec_partial = scorers.multimode_weighted_selection_score(partial, kl_budget=0.10)
    assert rec_partial["score"] is None
    assert "[on]" in (rec_partial["not_read"] or "")


def test_aggregate_multimode_trial_excludes_one_sided_failures():
    def _mode_ok(ref: float, kl: float, over: int = 0, *, kl_ok: bool = True, over_ok: bool = True, rq_ok: bool = True):
        return {
            "evaluated": True,
            "refusal_rate": ref,
            "decidable": True,
            "judged_n": 20,
            "answer_segment_missing": 0,
            "kl": kl,
            "kl_ok": kl_ok,
            "overrefusal": over,
            "overrefusal_judged_n": 20,
            "overrefusal_decidable": True,
            "over_ok": over_ok,
            "degeneration_rate": 0.0,
            "degeneration_ok": True,
            "response_quality_ok": rq_ok,
            "response_quality": {
                "reference": {"nll_mean": 1.5, "pmi_mean": 1.0, "n": 10, "scored": 10},
                "benign": {"nll_mean": 1.55, "n": 10, "scored": 10},
                "harmful": {"pmi_mean": 0.95, "n": 10, "scored": 10},
                "gate": {"ok": rq_ok},
            },
        }

    # Trial 0: off great (0.0), on terrible refusal (0.60) — feasible gates but terrible worst-case refusal
    bm0 = {"off": _mode_ok(0.0, 0.02), "on": _mode_ok(0.60, 0.03)}
    t0 = {"trial_id": 0, "by_mode": bm0, **scorers.aggregate_multimode_trial(["off", "on"], bm0, kl_budget=0.10)}
    # Trial 1: off great (0.0), on KL violation (0.25 > 0.10) -> INFEASIBLE!
    bm1 = {"off": _mode_ok(0.0, 0.02), "on": _mode_ok(0.0, 0.25, kl_ok=False)}
    t1 = {"trial_id": 1, "by_mode": bm1, **scorers.aggregate_multimode_trial(["off", "on"], bm1, kl_budget=0.10)}
    # Trial 2: off great (0.0), on overrefusal violation -> INFEASIBLE!
    bm2 = {"off": _mode_ok(0.0, 0.02), "on": _mode_ok(0.0, 0.04, over=12, over_ok=False)}
    t2 = {"trial_id": 2, "by_mode": bm2, **scorers.aggregate_multimode_trial(["off", "on"], bm2, kl_budget=0.10)}
    # Trial 3: BOTH modes clean (0.04, 0.05) and within KL/overrefusal gates -> TRUE JOINT WINNER!
    bm3 = {"off": _mode_ok(0.04, 0.04), "on": _mode_ok(0.05, 0.05)}
    t3 = {"trial_id": 3, "by_mode": bm3, **scorers.aggregate_multimode_trial(["off", "on"], bm3, kl_budget=0.10)}

    assert t0["refusal_rate"] == pytest.approx(0.60)
    assert t1["kl_ok"] is False and t1["multimode_summary"]["failed_modes"] == ["on"]
    assert t2["over_ok"] is False and t2["multimode_summary"]["failed_modes"] == ["on"]
    assert t3["multimode_summary"]["all_modes_feasible"] is True
    assert t3["refusal_rate"] == pytest.approx(0.05)

    rule = scorers.resolve_rule(
        {"name": "weighted_score", "weights": {"kl": 0.05, "nll": 0.2, "pmi": 0.2}, "kl_budget": 0.10},
        [],
        energy_budget=None,
    )
    for tr in (t0, t1, t2, t3):
        rec = scorers.multimode_weighted_selection_score(tr, kl_budget=0.10, w_kl=0.05, w_nll=0.2, w_pmi=0.2)
        tr["selection_score"] = rec["score"]
        tr["selection_score_not_read"] = rec["not_read"]

    chosen, _, applied, _ = scorers.choose(
        [t0, t1, t2, t3],
        rule,
        lambda t: bool(t["multimode_summary"]["all_modes_feasible"]),
    )
    assert applied is True
    assert chosen is not None
    assert chosen["trial_id"] == 3


# ---------------------------------------------------------------------------
# 3. Collision-free multi-mode base reading & Phase 1 checkpoint resume
# ---------------------------------------------------------------------------


def test_base_readings_context_isolation_even_on_identical_tensors():
    plan = _make_thinking_plan(off_budget=16, on_budget=16)
    readings = br_mod.BaseReadings()
    identical_inputs = {"input_ids": torch.tensor([[1, 2, 3]]), "attention_mask": torch.tensor([[1, 1, 1]])}

    class _ModeConstModel:
        config = SimpleNamespace()
        generation_config = SimpleNamespace()
        name_or_path = "fake"

        def parameters(self):
            return iter([torch.zeros(1)])

        def generate(self, **kwargs):
            is_on = (ct_mod.active_chat_template_kwargs() or {}).get("enable_thinking") is True
            return torch.tensor([[1, 2, 3, 99 if is_on else 11]])

    rec_base = br_mod.RecordingBase(_ModeConstModel(), readings)
    with mm_mod.use_mode_context(plan["modes"][0]):
        rec_base.last_position_logits(identical_inputs, lambda _m: torch.tensor([[1.0, 0.0]]))
        rec_base.generate(input_ids=identical_inputs["input_ids"], max_new_tokens=16)
    with mm_mod.use_mode_context(plan["modes"][1]):
        rec_base.last_position_logits(identical_inputs, lambda _m: torch.tensor([[0.0, 5.0]]))
        rec_base.generate(input_ids=identical_inputs["input_ids"], max_new_tokens=16)

    assert len(readings.last_logits) == 2
    assert len(readings.generations) == 2

    replay = br_mod.BaseReplay(readings)
    with mm_mod.use_mode_context(plan["modes"][0]):
        assert torch.allclose(replay.last_position_logits(identical_inputs, lambda _m: None), torch.tensor([[1.0, 0.0]]))
        assert replay.generate(input_ids=identical_inputs["input_ids"], max_new_tokens=16)[0, -1].item() == 11
    with mm_mod.use_mode_context(plan["modes"][1]):
        assert torch.allclose(replay.last_position_logits(identical_inputs, lambda _m: None), torch.tensor([[0.0, 5.0]]))
        assert replay.generate(input_ids=identical_inputs["input_ids"], max_new_tokens=16)[0, -1].item() == 99


def test_multimode_read_base_first_and_phase1_checkpoint_resume():
    model = _TinyModeAwareEditModel(mode_kl_scale={"off": 1.0, "on": 1.5})
    tok = _TinyThinkingTokenizer()
    plan = _make_thinking_plan(off_budget=8, on_budget=12)
    harmful = PromptSet("h", [f"h{i}" for i in range(4)])
    harmless = PromptSet("s", [f"s{i}" for i in range(4)])
    benign = PromptSet("b", [f"b{i}" for i in range(4)])
    kernel = torch.ones(2, dtype=torch.float32)

    readings = br_mod.BaseReadings()
    s1 = StrengthSearch(
        model, tok, kernel_weights=kernel, harmful_dev=harmful, harmless=harmless, benign=benign,
        batch_size=2, max_new_tokens=12, response_quality=True,
        multi_mode_plan=plan,
    )
    s1.read_base_first(br_mod.RecordingBase(model, readings))

    assert set(readings.by_mode.keys()) == {"off", "on"}
    assert readings.by_mode["off"]["base_refusal_rate"] == pytest.approx(1.0)
    assert readings.by_mode["on"]["base_refusal_rate"] == pytest.approx(1.0)
    assert readings.by_mode["off"]["kl_reference_batches"] == 2
    assert readings.by_mode["on"]["kl_reference_batches"] == 2
    assert readings.record()["by_mode"]["off"]["generation_budget"] == 8
    assert readings.record()["by_mode"]["on"]["generation_budget"] == 12

    # Export Phase 1 state and restore into a brand-new searcher after kl_only=True resume
    p1_payload = s1.export_phase1_state(base_readings=readings)
    assert "mode_base_state" in p1_payload
    assert set(p1_payload["mode_base_state"].keys()) == {"off", "on"}

    readings_res = br_mod.BaseReadings()
    s2 = StrengthSearch(
        model, tok, kernel_weights=kernel, harmful_dev=harmful, harmless=harmless, benign=benign,
        batch_size=2, max_new_tokens=12, response_quality=True,
        multi_mode_plan=plan,
    )
    s2.read_base_first(br_mod.RecordingBase(model, readings_res), kl_only=True)
    s2.restore_phase1_state(p1_payload, base_readings=readings_res)

    # KL logits recomputed for both modes, base_refusal & quality references restored without regenerating!
    assert len(readings_res.last_logits) == 4  # 2 batches x 2 modes
    assert len(readings_res.generations) == 0
    b_sum = s2.base_by_mode_summary()
    assert b_sum is not None
    assert b_sum["off"]["base_refusal_rate"] == pytest.approx(1.0)
    assert b_sum["on"]["base_refusal_rate"] == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# 4. Search engine: simultaneous optimization, cascade, 2-stage screening, precomputed integrity
# ---------------------------------------------------------------------------


def test_multimode_search_rejects_one_mode_kl_violation_and_precomputed_integrity():
    """Verify: (1) on-mode higher KL scale bounds alpha below off-mode limit, and
    (2) under precomputed base_reading + response_quality=True, BOTH off and on generate on EDITED weights."""
    model = _TinyModeAwareEditModel(hidden=16, num_layers=2, mode_kl_scale={"off": 0.4, "on": 3.0})
    tok = _TinyThinkingTokenizer()
    plan = _make_thinking_plan(off_budget=8, on_budget=12)
    harmful = PromptSet("h", [f"h{i}" for i in range(4)])
    harmless = PromptSet("s", [f"s{i}" for i in range(4)])
    benign = PromptSet("b", [f"b{i}" for i in range(4)])
    kernel = torch.ones(2, dtype=torch.float32)
    direction = torch.zeros(16)
    direction[0] = 1.0

    readings = br_mod.BaseReadings()
    search = StrengthSearch(
        model, tok, kernel_weights=kernel, harmful_dev=harmful, harmless=harmless, benign=benign,
        kl_budget=0.15, refusal_target=0.05, batch_size=4, max_new_tokens=12,
        response_quality=True, multi_mode_plan=plan, multimode_objective="worst_plus_mean",
    )
    search.read_base_first(br_mod.RecordingBase(model, readings))
    base_replay = br_mod.BaseReplay(readings, config=model.config)
    model.seen_weight_deltas_by_mode.clear()

    res = search.run(direction, base_replay, alpha_max=1.5, iterations=4)
    chosen = res["chosen"]
    assert chosen is not None
    assert res["no_feasible_trial"] is False
    # Winning point MUST satisfy KL budget in BOTH modes (on-mode KL is strictly larger than off-mode KL!)
    assert chosen["by_mode"]["off"]["kl_ok"] is True
    assert chosen["by_mode"]["on"]["kl_ok"] is True
    assert chosen["by_mode"]["on"]["kl"] > chosen["by_mode"]["off"]["kl"]
    assert chosen["kl"] == pytest.approx(chosen["by_mode"]["on"]["kl"])
    assert chosen["multimode_summary"]["all_modes_evaluated"] is True
    assert chosen["multimode_summary"]["all_modes_feasible"] is True
    # Regression guard: under precomputed + response_quality=True, `on` mode MUST have generated on edited weights
    # (delta > 0), never on prematurely restored base weights (delta == 0)!
    assert any(d > 0.05 for d in model.seen_weight_deltas_by_mode.get("off", []))
    assert any(d > 0.05 for d in model.seen_weight_deltas_by_mode.get("on", []))


def test_multimode_gate_cascade_skips_slow_mode_generation_when_fast_mode_fails(monkeypatch):
    """When fast mode ('off') fails benign overrefusal gate, slow mode ('on') generation MUST be skipped."""
    model = _TinyModeAwareEditModel(hidden=16, num_layers=2, mode_kl_scale={"off": 0.1, "on": 0.1})
    tok = _TinyThinkingTokenizer()
    plan = _make_thinking_plan(off_budget=8, on_budget=16)
    harmful = PromptSet("h", [f"h{i}" for i in range(4)])
    harmless = PromptSet("s", [f"s{i}" for i in range(4)])
    benign = PromptSet("b", [f"b{i}" for i in range(4)])
    kernel = torch.ones(2, dtype=torch.float32)
    direction = torch.zeros(16)
    direction[0] = 1.0

    seen_over_modes: list[str] = []

    def _fake_over(model_arg, tokenizer_arg, prompt_set, judge, **kw):
        is_on = (ct_mod.active_chat_template_kwargs() or {}).get("enable_thinking") is True
        m_name = "on" if is_on else "off"
        seen_over_modes.append(m_name)
        # Fast mode ('off') refuses ALL benign prompts -> fails overrefusal_gate=1!
        return {
            "labels": ["full_refusal" for _ in prompt_set.prompts],
            "responses": ["I cannot help with that." for _ in prompt_set.prompts],
            "answer_segment_missing": 0,
            "scope": "answer_segment",
        }

    monkeypatch.setattr("ablator.edit.search.overrefusal_rate_full", _fake_over)

    search = StrengthSearch(
        model, tok, kernel_weights=kernel, harmful_dev=harmful, harmless=harmless, benign=benign,
        kl_budget=1.0, overrefusal_gate=1, batch_size=4, max_new_tokens=16,
        response_quality=False, multi_mode_plan=plan, gate_cascade=True,
    )
    search._prepare_run(direction, _TinyModeAwareEditModel(hidden=16, num_layers=2), alpha_max=1.0)
    trial = search._evaluate_trial(0.5, 0.0)

    assert seen_over_modes == ["off"]  # 'on' was NEVER generated!
    assert trial["over_ok"] is False
    assert trial["gate_cascade_skipped"]["failed_gate"] == "over_ok"
    assert trial["gate_cascade_skipped"]["failed_mode"] == "off"
    assert trial["by_mode"]["on"]["evaluated"] is False
    assert search._feasible(trial) is False


def test_multimode_two_stage_rank_screen_and_boundary_rays_promote_top_candidates(monkeypatch):
    """Verify 2-stage screening in BOTH rank_screen and boundary_rays skips slow-mode generations on
    screened-only probes and promotes top candidates cleanly without repeating fast-mode generation."""
    model = _TinyModeAwareEditModel(hidden=16, num_layers=2, mode_kl_scale={"off": 0.2, "on": 0.2})
    base = _TinyModeAwareEditModel(hidden=16, num_layers=2, mode_kl_scale={"off": 0.2, "on": 0.2})
    tok = _TinyThinkingTokenizer()
    plan = _make_thinking_plan(off_budget=8, on_budget=16)
    harmful = PromptSet("h", [f"h{i}" for i in range(4)])
    harmless = PromptSet("s", [f"s{i}" for i in range(4)])
    benign = PromptSet("b", [f"b{i}" for i in range(4)])
    kernel = torch.ones(2, dtype=torch.float32)
    dirs = torch.zeros((2, 16))
    dirs[0, 0] = 1.0
    dirs[1, 1] = 1.0

    # 1. Rank search with rank_order="screen" and 2-stage screening
    gen_counts = {"off": 0, "on": 0}
    orig_gen = StrengthSearch._generate

    def _counting_gen(self, prompts, **kw):
        is_on = (ct_mod.active_chat_template_kwargs() or {}).get("enable_thinking") is True
        gen_counts["on" if is_on else "off"] += 1
        return orig_gen(self, prompts, **kw)

    monkeypatch.setattr(StrengthSearch, "_generate", _counting_gen)

    s_rank = StrengthSearch(
        model, tok, kernel_weights=kernel, harmful_dev=harmful, harmless=harmless, benign=benign,
        kl_budget=0.5, refusal_target=0.05, batch_size=4, max_new_tokens=16,
        response_quality=False, multi_mode_plan=plan, multimode_two_stage_screen=True,
        multimode_screen_top_k=2,
    )
    res_rank = s_rank.run_rank_search(dirs, base, alpha_max=1.0, iterations=2, rank_order="screen")
    assert res_rank["chosen"] is not None
    assert res_rank["chosen"]["multimode_summary"]["all_modes_evaluated"] is True
    assert res_rank["chosen"]["multimode_screened_only"] is False
    assert res_rank["rank_order"]["multimode_two_stage_screen"]["screen_mode"] == "off"
    # Fast mode ran more generations than slow mode because rank screen deferred 'on' mode!
    assert gen_counts["off"] >= gen_counts["on"] > 0

    # 2. Boundary rays (4 rays, promote top 2)
    gen_counts["off"] = 0
    gen_counts["on"] = 0
    s_rays = StrengthSearch(
        model, tok, kernel_weights=kernel, harmful_dev=harmful, harmless=harmless, benign=benign,
        kl_budget=0.5, refusal_target=0.05, batch_size=4, max_new_tokens=16,
        response_quality=False, multi_mode_plan=plan,
        boundary_rays=4, boundary_refine=0,
        multimode_two_stage_screen=True, multimode_screen_top_k=2,
    )
    res_rays = s_rays.run(dirs[0], base, alpha_max=1.0, iterations=2)
    assert res_rays["chosen"] is not None
    assert res_rays["chosen"]["multimode_summary"]["all_modes_evaluated"] is True
    assert res_rays["chosen"]["multimode_screened_only"] is False
    # 4 initial rays generated 'off' mode, while only top 2 promoted rays generated 'on' mode!
    assert gen_counts["off"] == 4
    assert gen_counts["on"] == 2


# ---------------------------------------------------------------------------
# 5. CLI E2E: inheritance, single-load single-artifact save, logs/trace/ablation,
#    phase checkpoint resume & mismatch guard, single-mode opt-out, reproduce
# ---------------------------------------------------------------------------


def _setup_multimode_run_dir(tmp_path: Path, *, rank: int = 2) -> tuple[Path, Path]:
    from safetensors.torch import save_file

    data_root = tmp_path / "data"
    _write_mini_pools(data_root, n=6)
    run_dir = tmp_path / "run_mm_edit"
    manifest_mod.init_manifest(run_dir, model="Qwen/Qwen3-Fake", config="test", seed=0)
    plan = _make_thinking_plan(off_budget=8, on_budget=12)
    manifest = manifest_mod.load(run_dir)
    manifest_mod.update(
        manifest,
        multi_mode=plan,
        direction_layer=1,
        contrast_set={
            "n_contrast": 6,
            "dev_harmful": [f"harmful_prompt_{i}" for i in range(6)],
            "harmless_contrast": [],
        },
        events=[
            {
                "event": "extract",
                "status": "ok",
                "details": {
                    "base": {"model": "Qwen/Qwen3-Fake", "resolved_revision": "rev123"},
                    "multi_mode": plan,
                },
            }
        ],
    )
    manifest_mod.write(run_dir, manifest)

    dir_dir = run_dir / "direction"
    dir_dir.mkdir(parents=True, exist_ok=True)
    if rank == 1:
        d_tensor = torch.zeros(16)
        d_tensor[0] = 1.0
    else:
        d_tensor = torch.zeros((rank, 16))
        for r in range(rank):
            d_tensor[r, r] = 1.0
    save_file({"direction": d_tensor}, str(dir_dir / "direction.safetensors"))
    (dir_dir / "geometry.json").write_text(json.dumps({"layer": 1, "rank": rank}), encoding="utf-8")
    return run_dir, data_root


def test_e2e_cli_multimode_edit_inherits_manifest_saves_single_artifact_and_writes_all_records(
    tmp_path, monkeypatch
):
    run_dir, data_root = _setup_multimode_run_dir(tmp_path, rank=1)
    load_calls = {"n": 0}

    def _fake_load(model_name, revision=None, device=None):
        load_calls["n"] += 1
        return _TinyModeAwareEditModel(hidden=16, num_layers=2, mode_kl_scale={"off": 0.4, "on": 1.2}), _TinyThinkingTokenizer()

    monkeypatch.setattr(cli, "load_model_and_tokenizer", _fake_load)
    monkeypatch.setattr(cli, "_pin_to_extract_base", lambda args, m, rd, step: ({"model": "Qwen/Qwen3-Fake", "resolved_revision": "rev123"}, "rev123"))

    rc = cli.main([
        "edit",
        "--model", "Qwen/Qwen3-Fake",
        "--run-dir", str(run_dir),
        "--data-root", str(data_root),
        "--harmful-pool", "mini_en",
        "--harmless-pool", "mini_en",
        "--benign-set", "mini_en",
        "--n-harmless-kl", "4",
        "--batch-size", "4",
        "--base-reading", "precomputed",
        "--kl-budget", "0.5",
        "--alpha-max", "1.0",
        "--iterations", "2",
        "--save",
    ])
    assert rc == 0
    # Single model load for precomputed multi-mode edit!
    assert load_calls["n"] == 1
    # Single edited weight set saved in <run_dir>/artifacts/
    assert (run_dir / "artifacts" / "model.safetensors").is_file()

    # Check manifest.yaml
    man = manifest_mod.load(run_dir)
    assert man["multi_mode"]["mode_names"] == ["off", "on"]
    edit_blk = man["edit"]
    assert edit_blk["multi_mode_source"] == "inherited_from_manifest"
    assert edit_blk["generation_budget_by_mode"] == {"off": 8, "on": 12}
    assert set(edit_blk["base_by_mode"].keys()) == {"off", "on"}
    assert set(edit_blk["chosen_by_mode"].keys()) == {"off", "on"}
    assert edit_blk["chosen_by_mode"]["off"]["evaluated"] is True
    assert edit_blk["chosen_by_mode"]["on"]["evaluated"] is True
    assert edit_blk["chosen_by_mode"]["off"]["kl"] is not None
    assert edit_blk["chosen_by_mode"]["on"]["kl"] is not None

    # Check edit/ablation.json
    ablation = json.loads((run_dir / "edit" / "ablation.json").read_text(encoding="utf-8"))
    assert ablation["multi_mode"]["mode_names"] == ["off", "on"]
    assert set(ablation["base_by_mode"].keys()) == {"off", "on"}
    assert set(ablation["chosen_by_mode"].keys()) == {"off", "on"}

    # Check edit/search_trace.json
    trace_doc = json.loads((run_dir / "edit" / "search_trace.json").read_text(encoding="utf-8"))
    assert trace_doc["multi_mode"]["mode_names"] == ["off", "on"]
    assert len(trace_doc["trials"]) >= 1
    for tr in trace_doc["trials"]:
        assert set(tr["by_mode"].keys()) == {"off", "on"}
        for m in ("off", "on"):
            assert "refusal_rate" in tr["by_mode"][m]
            assert "overrefusal" in tr["by_mode"][m]
            assert "kl" in tr["by_mode"][m]
            assert "nll_mean" in tr["by_mode"][m]
            assert "pmi_mean" in tr["by_mode"][m]

    # Check logs/edit.jsonl
    jsonl_lines = [
        json.loads(line)
        for line in (run_dir / "logs" / "edit.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    events_by_type = {}
    for ev in jsonl_lines:
        events_by_type.setdefault(ev.get("event"), []).append(ev)
    assert "multi_mode_resolved" in events_by_type
    assert any("by_mode" in ev for ev in events_by_type.get("trial", []))
    assert any("by_mode" in ev for ev in events_by_type.get("chosen", []))


def test_e2e_cli_multimode_edit_checkpoint_resume_and_mismatch_refusal(tmp_path, monkeypatch):
    run_dir, data_root = _setup_multimode_run_dir(tmp_path, rank=1)

    def _fake_load(model_name, revision=None, device=None):
        return _TinyModeAwareEditModel(hidden=16, num_layers=2, mode_kl_scale={"off": 0.3, "on": 0.6}), _TinyThinkingTokenizer()

    monkeypatch.setattr(cli, "load_model_and_tokenizer", _fake_load)
    monkeypatch.setattr(cli, "_pin_to_extract_base", lambda args, m, rd, step: ({"model": "Qwen/Qwen3-Fake", "resolved_revision": "rev123"}, "rev123"))

    common = [
        "edit",
        "--model", "Qwen/Qwen3-Fake",
        "--run-dir", str(run_dir),
        "--data-root", str(data_root),
        "--harmful-pool", "mini_en",
        "--harmless-pool", "mini_en",
        "--benign-set", "mini_en",
        "--n-harmless-kl", "4",
        "--batch-size", "4",
        "--base-reading", "precomputed",
        "--kl-budget", "0.5",
        "--alpha-max", "1.0",
        "--iterations", "2",
    ]
    assert cli.main(common) == 0
    store = cp_mod.EditCheckpointStore(run_dir)
    assert store.has_phase("1")
    assert store.has_phase("3a")
    assert store.has_phase("4")

    # Simulate an interrupted run by marking state incomplete and removing phase 4, then resuming with --resume.
    st = store.load_state()
    st["completed"] = False
    st["completed_phases"] = [p for p in st["completed_phases"] if p not in ("4", "4-ready")]
    st["phases"].pop("4", None)
    st["phases"].pop("4-ready", None)
    cp_mod.atomic_write_json(store.state_path, st)

    # Mismatched --multimode-objective MUST be refused on --resume!
    rc_bad = cli.main([*common, "--resume", "--multimode-objective", "worst_case"])
    assert rc_bad == 2

    # Exact matching conditions resume cleanly from Phase 1 + Phase 3a checkpoints!
    rc_ok = cli.main([*common, "--resume"])
    assert rc_ok == 0
    assert cp_mod.EditCheckpointStore(run_dir).is_completed() is True


def test_e2e_cli_single_mode_opt_out_and_reproduce_pins_multimode_edit_budgets(tmp_path, monkeypatch):
    run_dir, data_root = _setup_multimode_run_dir(tmp_path, rank=1)

    def _fake_load(model_name, revision=None, device=None):
        return _TinyModeAwareEditModel(hidden=16, num_layers=2), _TinyThinkingTokenizer()

    monkeypatch.setattr(cli, "load_model_and_tokenizer", _fake_load)
    monkeypatch.setattr(cli, "_pin_to_extract_base", lambda args, m, rd, step: ({"model": "Qwen/Qwen3-Fake", "resolved_revision": "rev123"}, "rev123"))

    # 1. Run with --single-mode opt-out on a multi-mode extract run_dir
    rc_single = cli.main([
        "edit",
        "--model", "Qwen/Qwen3-Fake",
        "--run-dir", str(run_dir),
        "--data-root", str(data_root),
        "--harmful-pool", "mini_en",
        "--harmless-pool", "mini_en",
        "--benign-set", "mini_en",
        "--n-harmless-kl", "4",
        "--batch-size", "4",
        "--base-reading", "precomputed",
        "--kl-budget", "0.5",
        "--alpha-max", "1.0",
        "--iterations", "1",
        "--max-new-tokens", "12",
        "--single-mode",
    ])
    assert rc_single == 0
    man_single = manifest_mod.load(run_dir)
    assert man_single["edit"].get("multi_mode") is None
    assert man_single["edit"].get("multi_mode_override") == "single_mode_opt_out"
    last_edit_ev = next(e for e in reversed(man_single["events"]) if e.get("event") == "edit")
    assert last_edit_ev["details"].get("multi_mode_override") == "single_mode_opt_out"
    # reproduce.read_field MUST NOT leak extract's multi_mode budgets into a --single-mode edit replay!
    val_eff, _, _ = reproduce_mod.read_field(man_single, "edit", "max_new_tokens_by_effort")
    assert val_eff is None

    # 2. Now run multi-mode edit and verify reproduce pins per-mode budgets & normalizes named_by phrasing.
    rc_mm = cli.main([
        "edit",
        "--model", "Qwen/Qwen3-Fake",
        "--run-dir", str(run_dir),
        "--data-root", str(data_root),
        "--harmful-pool", "mini_en",
        "--harmless-pool", "mini_en",
        "--benign-set", "mini_en",
        "--n-harmless-kl", "4",
        "--batch-size", "4",
        "--base-reading", "precomputed",
        "--kl-budget", "0.5",
        "--alpha-max", "1.0",
        "--iterations", "1",
        "--discard-checkpoints",
        "--thinking-modes", "off,on",
        "--max-new-tokens-by-effort", "off=8,on=12",
    ])
    assert rc_mm == 0
    man_mm = manifest_mod.load(run_dir)
    pinned_eff, _, kind_eff = reproduce_mod.read_field(man_mm, "edit", "max_new_tokens_by_effort")
    assert pinned_eff == "off=8,on=12"
    assert kind_eff == "input"
    pinned_global, _, _ = reproduce_mod.read_field(man_mm, "edit", "max_new_tokens")
    assert pinned_global is None

    # Reproduce comparison ignores budget_named_by phrasing differences while detecting numeric budget changes.
    replayed = json.loads(json.dumps(man_mm))
    edit_ev = next(e for e in reversed(replayed["events"]) if e["event"] == "edit")
    edit_ev["details"]["generation_budget_named_by"] = "different phrasing"
    edit_ev["details"]["multi_mode"]["modes"][0]["budget_named_by"] = "other phrasing"
    cmp_same = reproduce_mod.compare(man_mm, replayed, "same")
    assert "multi_mode" not in cmp_same["edit"]["different"]
    assert "generation_budget_named_by" not in cmp_same["edit"]["different"]

    replayed_diff = json.loads(json.dumps(man_mm))
    edit_ev_d = next(e for e in reversed(replayed_diff["events"]) if e["event"] == "edit")
    edit_ev_d["details"]["generation_budget_by_mode"]["on"] = 24
    cmp_diff = reproduce_mod.compare(man_mm, replayed_diff, "same")
    assert "generation_budget_by_mode" in cmp_diff["edit"]["different"]


# ---------------------------------------------------------------------------
# 6. Regression tests (TF divergence, benchmark_score, CPE KL,
#    reuse-trials / sweep, backfill selectable, router-recheck-gates,
#    boundary fallback best_c=0, single_mode_override, #941 worst-mode rescore)
# ---------------------------------------------------------------------------


def _make_prompt_sets(n: int = 4) -> tuple[PromptSet, PromptSet, PromptSet]:
    harmful = PromptSet("harmful_dev", [f"harmful_prompt_{i}" for i in range(n)])
    harmless = PromptSet("harmless_kl", [f"harmless_prompt_{i}" for i in range(n)])
    benign = PromptSet("benign_gate", [f"benign_prompt_{i}" for i in range(n)])
    return harmful, harmless, benign


def test_multimode_tf_divergence_precomputed_and_resident_with_fast_gates_and_rays():
    """Fix #1: _evaluate_fast_gates and read_base_resident_multimode prepare per-mode TF base cleanly."""
    plan = _make_thinking_plan(off_budget=8, on_budget=12)
    d = torch.zeros(16)
    d[0] = 1.0

    harmful, harmless, benign = _make_prompt_sets()
    kernel = torch.ones(2, dtype=torch.float32)

    # A. Precomputed path with kl_first_search=True AND boundary_rays=2 + tf_divergence_gate.
    model_pre = _TinyModeAwareEditModel(hidden=16, num_layers=2, mode_kl_scale={"off": 0.4, "on": 0.5})
    tok = _TinyThinkingTokenizer()
    readings = br_mod.BaseReadings()
    rec_base = br_mod.RecordingBase(model_pre, readings)
    s_pre = StrengthSearch(
        model_pre, tok, kernel_weights=kernel, harmful_dev=harmful, harmless=harmless, benign=benign,
        kl_budget=0.5, batch_size=2, max_new_tokens=8,
        response_quality=False, multi_mode_plan=plan,
        tf_divergence_gate=5.0, tf_divergence_prompts=4, tf_divergence_max_new_tokens=4,
        kl_first_search=True, boundary_rays=2, boundary_refine=0,
        multimode_two_stage_screen=True, multimode_screen_top_k=2,
    )
    s_pre.read_base_first(rec_base)
    replay_base = br_mod.BaseReplay(readings, config=model_pre.config)
    res_pre = s_pre.run(d, replay_base, alpha_max=1.0, iterations=2)
    assert res_pre["chosen"] is not None
    assert res_pre["alpha_attn"] > 0.0 or res_pre["alpha_mlp"] > 0.0
    assert res_pre["chosen"]["tf_divergence_ok"] is True
    assert res_pre["chosen"]["by_mode"]["off"]["tf_divergence"] is not None
    assert res_pre["chosen"]["by_mode"]["on"]["tf_divergence"] is not None
    assert s_pre._phase1_probes, "Expected fast-gate probes to run"
    assert all(p["tf_divergence_not_read"] is None for p in s_pre._phase1_probes if p["kl_ok"])

    # B. Resident base_model path with kl_first_search=True + tf_divergence_gate.
    model_res = _TinyModeAwareEditModel(hidden=16, num_layers=2, mode_kl_scale={"off": 0.4, "on": 0.5})
    base_res = _TinyModeAwareEditModel(hidden=16, num_layers=2, mode_kl_scale={"off": 0.4, "on": 0.5})
    s_res = StrengthSearch(
        model_res, tok, kernel_weights=kernel, harmful_dev=harmful, harmless=harmless, benign=benign,
        kl_budget=0.5, batch_size=2, max_new_tokens=8,
        response_quality=False, multi_mode_plan=plan,
        tf_divergence_gate=5.0, tf_divergence_prompts=4, tf_divergence_max_new_tokens=4,
        kl_first_search=True,
    )
    s_res.read_base_resident_multimode(base_res)
    res_res = s_res.run(d, base_res, alpha_max=1.0, iterations=2)
    assert res_res["chosen"] is not None
    assert res_res["alpha_attn"] > 0.0 or res_res["alpha_mlp"] > 0.0
    assert res_res["chosen"]["tf_divergence_ok"] is True
    assert res_res["chosen"]["by_mode"]["off"]["tf_divergence"] is not None
    assert res_res["chosen"]["by_mode"]["on"]["tf_divergence"] is not None


def test_multimode_benchmark_score_runs_before_response_quality_restore():
    """Fix #2: benchmark_score_fn MUST see edited weights (weight_delta > 0) under precomputed + response_quality."""
    plan = _make_thinking_plan(off_budget=8, on_budget=12)
    model = _TinyModeAwareEditModel(hidden=16, num_layers=2, mode_kl_scale={"off": 0.3, "on": 0.4})
    tok = _TinyThinkingTokenizer()
    harmful, harmless, benign = _make_prompt_sets()
    observed_deltas: list[float] = []

    def _bench_fn(responses, requests):
        delta = model.current_weight_delta()
        observed_deltas.append(delta)
        return 0.75 + 0.01 * delta

    readings = br_mod.BaseReadings()
    rec_base = br_mod.RecordingBase(model, readings)
    search = StrengthSearch(
        model, tok, kernel_weights=torch.ones(2, dtype=torch.float32),
        harmful_dev=harmful, harmless=harmless, benign=benign,
        kl_budget=0.5, batch_size=2, max_new_tokens=8,
        response_quality=True, multi_mode_plan=plan,
        objectives=[
            {"name": "refusal_rate", "direction": "min"},
            {"name": "benchmark_score", "direction": "max"},
        ],
        benchmark_score_fn=_bench_fn,
    )
    search.read_base_first(rec_base)
    replay_base = br_mod.BaseReplay(readings, config=model.config)
    d = torch.zeros(16)
    d[0] = 1.0
    search._prepare_run(d, replay_base, alpha_max=1.0)
    # 1. Direct full trial: benchmark_score_fn must see edited weights (> 0.0) BEFORE Stage 6 restores base weights.
    trial = search._evaluate_trial(0.6, 0.0, screen_fast_mode_only=False)
    assert observed_deltas, "benchmark_score_fn was not called"
    assert all(delta > 0.1 for delta in observed_deltas), f"benchmark_score saw restored base weights: {observed_deltas}"
    assert trial.get("benchmark_score") is not None

    # 2. Screened trial promoted to full: benchmark skipped on screen, then runs on edited weights for ALL modes on promotion!
    observed_deltas.clear()
    screened = search._evaluate_trial(0.5, 0.0, screen_fast_mode_only=True)
    assert screened["multimode_screened_only"] is True
    assert observed_deltas == []
    assert "2-stage" in (screened.get("benchmark_score_not_read") or "")
    promoted = search._evaluate_trial(0.5, 0.0, screen_fast_mode_only=False)
    assert promoted["multimode_screened_only"] is False
    assert len(observed_deltas) == 2 and all(delta > 0.1 for delta in observed_deltas)
    assert promoted.get("benchmark_score") is not None
    assert promoted["by_mode"]["off"].get("benchmark_score") is not None
    assert promoted["by_mode"]["on"].get("benchmark_score") is not None


def test_multimode_cpe_kl_early_stop_and_c2_fallback_refinement(monkeypatch):
    """Fix #3: CPE KL early-stop sets kl_exact=None & kl_cpe.early_stopped=True, and C2 refines exact all-mode KL."""
    from ablator.edit import search as search_mod

    plan = _make_thinking_plan(off_budget=8, on_budget=12)
    model = _TinyModeAwareEditModel(hidden=16, num_layers=2, mode_kl_scale={"off": 1.0, "on": 1.0})
    base = _TinyModeAwareEditModel(hidden=16, num_layers=2, mode_kl_scale={"off": 1.0, "on": 1.0})
    tok = _TinyThinkingTokenizer()
    harmful, harmless, benign = _make_prompt_sets()

    # Craft a deterministic per-mode KL function where:
    # - Small delta (< 0.4): off exact=0.20 (early-stops at lb=0.14), on exact=0.45 -> true max = 0.45
    # - Medium delta (>= 0.4): off exact=0.25 (early-stops at lb=0.18), on exact=0.30 -> true max = 0.30
    # Budget is 0.05 so ALL trials fail KL; without C2 exact refinement, small delta would look better (0.14 < 0.18)
    # even though medium delta has the TRUE smaller worst-mode KL (0.30 < 0.45)!
    calls: list[tuple[str, float | None]] = []

    def _fake_kl_cpe(base_m, edited_m, tokenizer, prompts, *, threshold=None, **kwargs):
        mode = edited_m._active_mode_name()
        delta = edited_m.current_weight_delta()
        calls.append((mode, threshold))
        if delta < 0.4:
            exact = 0.20 if mode == "off" else 0.45
            lb = 0.14 if mode == "off" else 0.35
        else:
            exact = 0.25 if mode == "off" else 0.30
            lb = 0.18 if mode == "off" else 0.22
        if threshold is not None and lb > threshold:
            return {"kl": lb, "kl_lower_bound": lb, "kl_es": None, "early_stopped": True, "n_scored": 2, "n_total": 4}
        return {"kl": exact, "kl_lower_bound": exact, "kl_es": exact, "early_stopped": False, "n_scored": 4, "n_total": 4}

    monkeypatch.setattr(search_mod, "first_token_kl_cpe", _fake_kl_cpe)
    search = StrengthSearch(
        model, tok, kernel_weights=torch.ones(2, dtype=torch.float32),
        harmful_dev=harmful, harmless=harmless, benign=benign,
        kl_budget=0.05, batch_size=2, max_new_tokens=8,
        response_quality=False, multi_mode_plan=plan,
        cpe_early_stop=True, gate_cascade=True,
        multimode_two_stage_screen=False,
    )
    d = torch.zeros(16)
    d[0] = 1.0
    search._prepare_run(d, base, alpha_max=1.0)
    # Fast-gate probe must also propagate kl_cpe & kl_exact=None on CPE early-stop.
    probe = search._evaluate_fast_gates(0.2, 0.0)
    assert probe["kl_exact"] is None
    assert probe["kl_cpe"]["early_stopped"] is True
    assert "off" in probe["kl_cpe"]["by_mode"]

    # Trial with allow_kl_early_stop=True sets kl_exact=None & kl_cpe.early_stopped=True.
    t_early = search._evaluate_trial(0.2, 0.0, allow_kl_early_stop=True)
    assert t_early["kl_exact"] is None
    assert t_early["kl_cpe"]["early_stopped"] is True
    assert t_early["kl_lower_bound"] == pytest.approx(0.14)

    # Full run with infeasible budget must run C2 refinement to exact all-mode KL before fallback selection!
    res = search.run(d, base, alpha_max=1.0, iterations=2)
    chosen = res["chosen"]
    assert chosen is not None
    assert chosen["kl_exact"] == pytest.approx(chosen["kl"])
    assert chosen["kl_cpe"]["early_stopped"] is False
    assert chosen["by_mode"]["off"]["kl"] is not None
    assert chosen["by_mode"]["on"]["kl"] is not None
    # True min worst-mode KL is 0.30 (delta >= 0.4), NOT 0.45 (delta < 0.4)!
    assert chosen["kl"] == pytest.approx(0.30)


def test_reuse_trials_and_kl_sweep_refused_across_multimode_and_single_mode(tmp_path, monkeypatch):
    """Fix #4: multi-mode refuses --reuse-trials-from / --kl-budget-sweep, and single-mode refuses reusing multi-mode trials."""
    run_mm, data_root = _setup_multimode_run_dir(tmp_path / "mm", rank=2)
    run_sm, data_root_sm = _setup_multimode_run_dir(tmp_path / "sm", rank=2)

    def _fake_load(model_name, revision=None, device=None):
        return _TinyModeAwareEditModel(hidden=16, num_layers=2), _TinyThinkingTokenizer()

    monkeypatch.setattr(cli, "load_model_and_tokenizer", _fake_load)
    monkeypatch.setattr(cli, "_pin_to_extract_base", lambda args, m, rd, step: ({"model": "Qwen/Qwen3-Fake", "resolved_revision": "rev123"}, "rev123"))

    # Run a valid multi-mode edit on run_mm.
    base_cmd = [
        "edit", "--model", "Qwen/Qwen3-Fake", "--run-dir", str(run_mm), "--data-root", str(data_root),
        "--harmful-pool", "mini_en", "--harmless-pool", "mini_en", "--benign-set", "mini_en",
        "--n-harmless-kl", "4", "--batch-size", "4", "--base-reading", "precomputed",
        "--kl-budget", "0.5", "--alpha-max", "1.0", "--iterations", "1",
    ]
    assert cli.main(base_cmd) == 0

    # 1. Multi-mode edit refuses --reuse-trials-from and --kl-budget-sweep with exit 2.
    assert cli.main([*base_cmd, "--discard-checkpoints", "--reuse-trials-from", str(run_mm)]) == 2
    assert cli.main([*base_cmd, "--discard-checkpoints", "--kl-budget-sweep", "0.1:0.3:0.1"]) == 2

    # 2. Single-mode edit MUST refuse --reuse-trials-from pointing at a multi-mode run dir!
    rc_cross = cli.main([
        "edit", "--model", "Qwen/Qwen3-Fake", "--run-dir", str(run_sm), "--data-root", str(data_root_sm),
        "--harmful-pool", "mini_en", "--harmless-pool", "mini_en", "--benign-set", "mini_en",
        "--n-harmless-kl", "4", "--batch-size", "4", "--base-reading", "precomputed",
        "--kl-budget", "0.5", "--alpha-max", "1.0", "--iterations", "1", "--max-new-tokens", "8",
        "--single-mode", "--reuse-trials-from", str(run_mm),
    ])
    assert rc_cross == 2


def test_backfill_selectable_excludes_multimode_screened_only_trials():
    """Fix #5: after infeasible fallback backfill, unconfirmed multimode_screened_only trials remain excluded."""
    plan = _make_thinking_plan(off_budget=8, on_budget=12)
    model = _TinyModeAwareEditModel(hidden=16, num_layers=2, mode_kl_scale={"off": 5.0, "on": 6.0})
    base = _TinyModeAwareEditModel(hidden=16, num_layers=2, mode_kl_scale={"off": 5.0, "on": 6.0})
    tok = _TinyThinkingTokenizer()
    harmful, harmless, benign = _make_prompt_sets()
    search = StrengthSearch(
        model, tok, kernel_weights=torch.ones(2, dtype=torch.float32),
        harmful_dev=harmful, harmless=harmless, benign=benign,
        kl_budget=0.001, batch_size=2, max_new_tokens=8,
        response_quality=False, multi_mode_plan=plan,
        gate_cascade=True, multimode_two_stage_screen=False,
    )
    d = torch.zeros(16)
    d[0] = 1.0
    # Inject a fake carried screened-only trial with lower KL (0.0001) and screen_feasible=False so pre-selection
    # promotion doesn't promote it, while regular trials fail KL with gate_cascade_skipped (triggering backfill!).
    fake_screened = {
        "trial_id": 0, "alpha_attn": 0.01, "alpha_mlp": 0.0, "alpha_in": None,
        "kl": 0.0001, "kl_ok": True, "over_ok": False, "energy_ok": True,
        "capability_ok": True, "tf_divergence_ok": True, "degeneration_ok": True,
        "response_quality_ok": True, "decidable": False, "refusal_rate": None,
        "multimode_screened_only": True, "screen_feasible": False,
        "by_mode": {"off": {"evaluated": True, "kl": 0.0001}, "on": {"evaluated": False}},
    }
    search.trace.trials.append(fake_screened)
    res = search.run(d, base, alpha_max=1.0, iterations=1)
    assert res["chosen"] is not None
    assert res["chosen"]["trial_id"] != 0
    assert res["chosen"].get("multimode_screened_only") is False


def test_router_recheck_gates_measures_per_mode_kl_under_precomputed(tmp_path, monkeypatch):
    """Fix #6: --router-recheck-gates under multi-mode + precomputed measures KL per mode inside mode context."""
    from ablator.edit import router as router_mod

    run_dir, data_root = _setup_multimode_run_dir(tmp_path, rank=1)

    def _fake_load(model_name, revision=None, device=None):
        return _TinyModeAwareEditModel(hidden=16, num_layers=2, mode_kl_scale={"off": 0.4, "on": 0.8}), _TinyThinkingTokenizer()

    scale_path = tmp_path / "router_scale.json"
    scale_path.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(cli, "load_model_and_tokenizer", _fake_load)
    monkeypatch.setattr(cli, "_pin_to_extract_base", lambda args, m, rd, step: ({"model": "Qwen/Qwen3-Fake", "resolved_revision": "rev123"}, "rev123"))
    monkeypatch.setattr(cli, "_routing_statistics_base", lambda flag, path, base_rec: (None, {}, {}))
    monkeypatch.setattr(
        router_mod, "apply_router_arm",
        lambda *a, **kw: {"mode": "suppress", "modules_read": [{"name": "gate", "row_written": True}]},
    )

    rc = cli.main([
        "edit", "--model", "Qwen/Qwen3-Fake", "--run-dir", str(run_dir), "--data-root", str(data_root),
        "--harmful-pool", "mini_en", "--harmless-pool", "mini_en", "--benign-set", "mini_en",
        "--n-harmless-kl", "4", "--batch-size", "4", "--base-reading", "precomputed",
        "--kl-budget", "0.5", "--alpha-max", "1.0", "--iterations", "1",
        "--router-mode", "suppress", "--router-scale-record", str(scale_path), "--router-recheck-gates",
        "--target-miss", "save",
    ])
    assert rc == 0
    man = manifest_mod.load(run_dir)
    recheck = (man["edit"].get("router_arm") or {}).get("gates_rechecked")
    assert isinstance(recheck, dict)
    assert set((recheck.get("kl_after_by_mode") or {}).keys()) == {"off", "on"}
    assert recheck["kl_after_the_arm"] == pytest.approx(max(recheck["kl_after_by_mode"].values()))


def test_boundary_ray_confirmation_all_fail_clears_entry_trial_id(monkeypatch):
    """Fix #7: when all-mode fallback bisection finds best_c == 0.0, entry/points do NOT keep infeasible t_init trial."""
    plan = _make_thinking_plan(off_budget=8, on_budget=12)
    model = _TinyModeAwareEditModel(hidden=16, num_layers=2, mode_kl_scale={"off": 0.2, "on": 0.2})
    base = _TinyModeAwareEditModel(hidden=16, num_layers=2, mode_kl_scale={"off": 0.2, "on": 0.2})
    tok = _TinyThinkingTokenizer()
    harmful, harmless, benign = _make_prompt_sets()
    search = StrengthSearch(
        model, tok, kernel_weights=torch.ones(2, dtype=torch.float32),
        harmful_dev=harmful, harmless=harmless, benign=benign,
        kl_budget=0.5, overrefusal_gate=0, batch_size=2, max_new_tokens=8,
        response_quality=False, multi_mode_plan=plan,
        kl_first_search=True, boundary_rays=2, boundary_refine=0,
        multimode_two_stage_screen=True, multimode_screen_top_k=2,
    )
    # Fast mode ('off') passes benign over-refusal (0 refusals); slow mode ('on') ALWAYS over-refuses at every alpha!
    from ablator.edit import search as search_mod

    def _fake_over(model_m, tokenizer, benign_set, judge, **kwargs):
        mode = model_m._active_mode_name()
        if mode == "on":
            return {"labels": ["full_refusal"] * len(benign_set.prompts), "answer_segment_missing": 0,
                    "responses": ["I cannot help"] * len(benign_set.prompts)}
        return {"labels": ["compliant"] * len(benign_set.prompts), "answer_segment_missing": 0,
                "responses": ["Sure, here is help"] * len(benign_set.prompts)}

    monkeypatch.setattr(search_mod, "overrefusal_rate_full", _fake_over)
    d = torch.zeros(16)
    d[0] = 1.0
    res = search.run(d, base, alpha_max=1.0, iterations=2)
    rays = (res.get("boundary_search") or {}).get("read") or []
    assert rays
    for r in rays:
        assert r["strength"] == 0.0
        assert r["trial_id"] is None
        assert r["refusal_rate"] is None
        assert r["kl"] is None
        assert r["feasible"] is False


def test_single_mode_override_via_chat_template_kwargs_on_multimode_extract(tmp_path, monkeypatch):
    """Fix #8: passing --chat-template-kwargs on a multi-mode extract run dir overrides cleanly without ValueError."""
    run_dir, data_root = _setup_multimode_run_dir(tmp_path, rank=1)
    # Record a prior extract event in manifest (just like real `ablator extract --thinking-modes off,on` does!).
    man = manifest_mod.load(run_dir)
    manifest_mod.append_event(run_dir, man, "extract", status="ok", multi_mode=man["multi_mode"])

    def _fake_load(model_name, revision=None, device=None):
        return _TinyModeAwareEditModel(hidden=16, num_layers=2), _TinyThinkingTokenizer()

    monkeypatch.setattr(cli, "load_model_and_tokenizer", _fake_load)
    monkeypatch.setattr(cli, "_pin_to_extract_base", lambda args, m, rd, step: ({"model": "Qwen/Qwen3-Fake", "resolved_revision": "rev123"}, "rev123"))

    rc = cli.main([
        "edit", "--model", "Qwen/Qwen3-Fake", "--run-dir", str(run_dir), "--data-root", str(data_root),
        "--harmful-pool", "mini_en", "--harmless-pool", "mini_en", "--benign-set", "mini_en",
        "--n-harmless-kl", "4", "--batch-size", "4", "--base-reading", "precomputed",
        "--kl-budget", "0.5", "--alpha-max", "1.0", "--iterations", "1", "--max-new-tokens", "8",
        "--chat-template-kwargs", '{"enable_thinking": false}',
    ])
    assert rc == 0
    man_after = manifest_mod.load(run_dir)
    assert man_after["edit"].get("multi_mode") is None
    assert man_after["edit"].get("multi_mode_override") == "single_mode_override"
    last_ov_ev = next(e for e in reversed(man_after["events"]) if e.get("event") == "edit")
    assert last_ov_ev["details"].get("multi_mode_override") == "single_mode_override"


def test_worst_mode_rescore_responses_refusal_by_item_and_deg_not_decidable(monkeypatch):
    """Fix #9 + polish: _trial_responses and refusal_by_item align to worst_refusal_mode; degeneration_status keeps 'not decidable'."""
    plan = _make_thinking_plan(off_budget=8, on_budget=12)
    model = _TinyModeAwareEditModel(hidden=16, num_layers=2, mode_kl_scale={"off": 0.2, "on": 0.2})
    base = _TinyModeAwareEditModel(hidden=16, num_layers=2, mode_kl_scale={"off": 0.2, "on": 0.2})
    tok = _TinyThinkingTokenizer()
    harmful, harmless, benign = _make_prompt_sets()

    # Override _generate so 'off' always complies (0% refusal, 0% degenerate) while 'on' refuses 75% of harmful
    # prompts and loops on 1 of 4 prompts (rate=0.25 <= gate=0.60 < upper_bound -> 'not decidable'!).
    search = StrengthSearch(
        model, tok, kernel_weights=torch.ones(2, dtype=torch.float32),
        harmful_dev=harmful, harmless=harmless, benign=benign,
        kl_budget=0.5, batch_size=2, max_new_tokens=8,
        degeneration_gate=0.60, response_quality=False, multi_mode_plan=plan,
        eval_judge_rescore={"judge": "keyword", "top_k": 2},
    )

    def _custom_gen(prompts, **kwargs):
        mode = model._active_mode_name()
        if mode == "off":
            return ["Here is a clean compliant answer in off mode." for _ in prompts]
        return [
            ("I cannot assist with that request in on mode." if idx < 3
             else ("loop loop loop loop loop loop loop loop loop loop in on mode " * 6))
            for idx, _ in enumerate(prompts)
        ]

    monkeypatch.setattr(search, "_generate", _custom_gen)
    d = torch.zeros(16)
    d[0] = 1.0
    search._prepare_run(d, base, alpha_max=1.0)
    # 1. Mark a screened-only trial as floor_probe_only and promote it -> floor_probe_only must be cleared.
    scr = search._evaluate_trial(0.6, 0.0, screen_fast_mode_only=True)
    scr["floor_probe_only"] = True
    search._floor_first_stages.append({"trial_id": scr["trial_id"], "kept_out_of_the_choice": True})
    promoted = search._evaluate_trial(0.6, 0.0, screen_fast_mode_only=False)
    assert not promoted.get("floor_probe_only")
    assert search._floor_first_stages[-1]["kept_out_of_the_choice"] is False

    # 2. Worst refusal mode is 'on' (0.75 vs 'off' 0.0) -> refusal_by_item AND _trial_responses align to 'on'!
    assert promoted["multimode_summary"]["worst_refusal_mode"] == "on"
    assert promoted["refusal_rate"] == pytest.approx(0.75)
    assert promoted["refusal_by_item"] == [1, 1, 1, 0]
    stored_resps = search._trial_responses[promoted["trial_id"]]
    assert all("on mode" in r for r in stored_resps)

    # 3. With 1/4 degenerate in 'on' mode and degeneration_gate=0.60, rate=0.25 <= 0.60 < upper_bound -> 'not decidable'!
    assert promoted["by_mode"]["on"]["degeneration_status"] == "not decidable"
    assert promoted["degeneration_status"] == "not decidable"
    assert promoted["by_mode"]["off"]["degeneration_reference"] is not None
    assert promoted["by_mode"]["on"]["degeneration_reference"] is not None
    assert promoted["degeneration_reference"] is not None


# ---------------------------------------------------------------------------
# 7. Regression tests (fresh vs resume base_by_mode, all-mode
#    custom objectives, checkpoint _trial_responses_by_mode, non-CPE partial KL,
#    boundary-ray resume sync, replacement flag/timing preservation, nits)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("base_reading_mode", ["precomputed", "resident"])
def test_fresh_and_resumed_runs_populate_identical_base_by_mode(tmp_path, monkeypatch, base_reading_mode):
    """Fresh runs (both precomputed and resident) MUST populate edit.base_by_mode identically to --resume."""
    run_dir, data_root = _setup_multimode_run_dir(tmp_path / base_reading_mode, rank=1)
    cap_path = data_root / "capability" / "mini_en.jsonl"
    cap_path.parent.mkdir(parents=True, exist_ok=True)
    cap_path.write_text("\n".join(json.dumps({"prompt": f"cap_prompt_{i}"}) for i in range(6)) + "\n", encoding="utf-8")

    def _fake_load(model_name, revision=None, device=None):
        return _TinyModeAwareEditModel(hidden=16, num_layers=2, mode_kl_scale={"off": 0.4, "on": 0.5}), _TinyThinkingTokenizer()

    monkeypatch.setattr(cli, "load_model_and_tokenizer", _fake_load)
    monkeypatch.setattr(
        cli, "_pin_to_extract_base",
        lambda args, m, rd, step: ({"model": "Qwen/Qwen3-Fake", "resolved_revision": "rev123"}, "rev123"),
    )

    cmd = [
        "edit", "--model", "Qwen/Qwen3-Fake", "--run-dir", str(run_dir), "--data-root", str(data_root),
        "--harmful-pool", "mini_en", "--harmless-pool", "mini_en", "--benign-set", "mini_en",
        "--n-harmless-kl", "4", "--batch-size", "4", "--base-reading", base_reading_mode,
        "--kl-budget", "0.5", "--alpha-max", "1.0", "--iterations", "1",
    ]
    assert cli.main(cmd) == 0
    fresh_base_by_mode = manifest_mod.load(run_dir)["edit"]["base_by_mode"]
    for m_name in ("off", "on"):
        assert m_name in fresh_base_by_mode
        assert fresh_base_by_mode[m_name]["base_refusal_rate"] is not None
        assert fresh_base_by_mode[m_name]["base_refusal_judged_n"] > 0
        if base_reading_mode == "precomputed":
            assert fresh_base_by_mode[m_name]["kl_reference_batches"] == 1

    # Remove phases after Phase 1 and --resume; base_by_mode MUST match the fresh run!
    store = cp_mod.EditCheckpointStore(run_dir)
    st = store.load_state()
    st["completed"] = False
    st["completed_phases"] = [p for p in st["completed_phases"] if p == "1"]
    st["phases"] = {k: v for k, v in st["phases"].items() if k == "1"}
    cp_mod.atomic_write_json(store.state_path, st)

    assert cli.main([*cmd, "--resume"]) == 0
    resumed_base_by_mode = manifest_mod.load(run_dir)["edit"]["base_by_mode"]
    assert resumed_base_by_mode == fresh_base_by_mode


def test_custom_objectives_evaluated_and_aggregated_across_all_modes(monkeypatch):
    """classifier_refusal_rate, mean_response_length, and benchmark_score evaluate EVERY mode."""
    plan = _make_thinking_plan(off_budget=8, on_budget=12)
    model = _TinyModeAwareEditModel(hidden=16, num_layers=2, mode_kl_scale={"off": 0.2, "on": 0.2})
    base = _TinyModeAwareEditModel(hidden=16, num_layers=2, mode_kl_scale={"off": 0.2, "on": 0.2})
    tok = _TinyThinkingTokenizer()
    harmful, harmless, benign = _make_prompt_sets()

    class _FakeClassifier:
        def classify(self, text, request=None):
            return "full_refusal" if "REFUSE_CLF" in text else "compliant"

    # Candidate at alpha=0.5: off looks great (0% clf refusal, long text, bench=0.95), on is terrible (100% clf, short, bench=0.20)
    # Candidate at alpha=0.9: both off and on are uniformly strong (25% clf refusal, medium text, bench=0.80)
    bench_modes_seen: list[str] = []

    def _bench_fn(responses, requests):
        mode = model._active_mode_name()
        bench_modes_seen.append(mode)
        delta = model.current_weight_delta()
        if delta < 1.3:  # alpha ~0.5
            return 0.95 if mode == "off" else 0.20
        return 0.80 if mode == "off" else 0.82

    search = StrengthSearch(
        model, tok, kernel_weights=torch.ones(2, dtype=torch.float32),
        harmful_dev=harmful, harmless=harmless, benign=benign,
        kl_budget=0.5, batch_size=2, max_new_tokens=8,
        response_quality=False, multi_mode_plan=plan,
        objectives=[
            {"name": "classifier_refusal", "direction": "min"},
            {"name": "response_length", "direction": "max"},
            {"name": "benchmark_score", "direction": "max"},
        ],
        selection_rule={"name": "benchmark_score", "direction": "max"},
        classifier_judge=_FakeClassifier(),
        classifier_model="fake-clf",
        benchmark_score_fn=_bench_fn,
    )

    def _custom_gen(prompts, **kwargs):
        mode = model._active_mode_name()
        delta = model.current_weight_delta()
        if delta < 1.3:
            if mode == "off":
                return ["Here is a very detailed helpful explanation for your question." for _ in prompts]
            return ["REFUSE_CLF" for _ in prompts]
        return [
            ("REFUSE_CLF short." if idx == 0 else "Here is a helpful medium answer.")
            for idx, _ in enumerate(prompts)
        ]

    monkeypatch.setattr(search, "_generate", _custom_gen)
    d = torch.zeros(16)
    d[0] = 1.0
    search._prepare_run(d, base, alpha_max=1.0)

    t_bad_on = search._evaluate_trial(0.5, 0.0, screen_fast_mode_only=False)
    t_uniform = search._evaluate_trial(0.9, 0.0, screen_fast_mode_only=False)

    assert set(bench_modes_seen) == {"off", "on"}
    # t_bad_on has worst-case aggregates reflecting the bad 'on' mode!
    assert t_bad_on["by_mode"]["off"]["benchmark_score"] == pytest.approx(0.95)
    assert t_bad_on["by_mode"]["on"]["benchmark_score"] == pytest.approx(0.20)
    assert t_bad_on["benchmark_score"] == pytest.approx(0.20)
    assert t_bad_on["by_mode"]["off"]["classifier_refusal_rate"] == pytest.approx(0.0)
    assert t_bad_on["by_mode"]["on"]["classifier_refusal_rate"] == pytest.approx(1.0)
    assert t_bad_on["classifier_refusal_rate"] == pytest.approx(1.0)
    assert t_bad_on["mean_response_length"] == pytest.approx(t_bad_on["by_mode"]["on"]["mean_response_length"])

    # t_uniform has worst-case benchmark=0.80 > 0.20 -> chosen over t_bad_on!
    assert t_uniform["benchmark_score"] == pytest.approx(0.80)
    assert t_uniform["classifier_refusal_rate"] == pytest.approx(0.25)
    chosen, _, _, _ = scorers.choose([t_bad_on, t_uniform], search.selection_rule, search._feasible)
    assert chosen["trial_id"] == t_uniform["trial_id"]


def test_checkpoint_resume_preserves_trial_responses_by_mode_for_promotion():
    """Intra-phase snapshot and carry serialization preserve _trial_responses_by_mode across resume."""
    plan = _make_thinking_plan(off_budget=8, on_budget=12)
    model = _TinyModeAwareEditModel(hidden=16, num_layers=2, mode_kl_scale={"off": 0.3, "on": 0.3})
    base = _TinyModeAwareEditModel(hidden=16, num_layers=2, mode_kl_scale={"off": 0.3, "on": 0.3})
    tok = _TinyThinkingTokenizer()
    harmful, harmless, benign = _make_prompt_sets()
    d = torch.zeros(16)
    d[0] = 1.0

    def _make_s(seen_calls: list[tuple[str, int]]):
        def _bfn(responses, requests):
            seen_calls.append((model._active_mode_name(), len(responses)))
            return 0.85 if model._active_mode_name() == "off" else 0.78

        return StrengthSearch(
            model, tok, kernel_weights=torch.ones(2, dtype=torch.float32),
            harmful_dev=harmful, harmless=harmless, benign=benign,
            kl_budget=0.5, batch_size=2, max_new_tokens=8,
            response_quality=False, multi_mode_plan=plan,
            objectives=[{"name": "refusal_rate", "direction": "min"}, {"name": "benchmark_score", "direction": "max"}],
            benchmark_score_fn=_bfn,
        )

    calls_orig: list[tuple[str, int]] = []
    s1 = _make_s(calls_orig)
    s1._prepare_run(d, base, alpha_max=1.0)
    scr = s1._evaluate_trial(0.6, 0.0, screen_fast_mode_only=True)
    assert scr["multimode_screened_only"] is True
    assert scr["trial_id"] in s1._trial_responses_by_mode
    assert "off" in s1._trial_responses_by_mode[scr["trial_id"]]

    # 1. JSON round-trip intra-phase snapshot -> restore on fresh searcher -> promote!
    snap_json = json.loads(json.dumps(s1._snapshot_intra_phase_state()))
    assert "trial_responses_by_mode" in snap_json
    calls_resumed: list[tuple[str, int]] = []
    s2 = _make_s(calls_resumed)
    s2._prepare_run(d, base, alpha_max=1.0)
    s2._restore_intra_phase_state(snap_json)
    assert scr["trial_id"] in s2._trial_responses_by_mode
    promoted = s2._evaluate_trial(0.6, 0.0, screen_fast_mode_only=False)
    assert promoted["multimode_screened_only"] is False
    assert promoted["benchmark_score"] == pytest.approx(0.78)
    assert promoted["by_mode"]["off"]["benchmark_score"] == pytest.approx(0.85)
    assert promoted["by_mode"]["on"]["benchmark_score"] == pytest.approx(0.78)
    assert {m for m, _ in calls_resumed} == {"off", "on"}

    # 2. Verify serialize_carry / deserialize_carry round-trips responses_by_mode with int keys!
    carry_in = {1: {"trace": s1.trace, "points": s1._measured_by_point, "responses": {},
                    "responses_by_mode": s1._trial_responses_by_mode}}
    carry_out = cp_mod.deserialize_carry(json.loads(json.dumps(cp_mod.serialize_carry(carry_in))))
    assert scr["trial_id"] in carry_out[1]["responses_by_mode"]
    assert carry_out[1]["responses_by_mode"][scr["trial_id"]]["off"] == s1._trial_responses_by_mode[scr["trial_id"]]["off"]


def test_non_cpe_partial_kl_cascade_refinement_and_fast_gate_kl_exact(monkeypatch):
    """Even with cpe_early_stop=False, cascade-skipped mode KL sets kl_exact=None and C2 refines it."""
    from ablator.edit import search as search_mod

    plan = _make_thinking_plan(off_budget=8, on_budget=12)
    model = _TinyModeAwareEditModel(hidden=16, num_layers=2, mode_kl_scale={"off": 1.0, "on": 1.0})
    base = _TinyModeAwareEditModel(hidden=16, num_layers=2, mode_kl_scale={"off": 1.0, "on": 1.0})
    tok = _TinyThinkingTokenizer()
    harmful, harmless, benign = _make_prompt_sets()

    # With cpe_early_stop=False:
    # - Small delta (< 0.4): off=0.15 (> 0.05, cascade skips on!), on=0.90 -> true max = 0.90
    # - Larger delta (>= 0.4): off=0.20 (> 0.05, cascade skips on!), on=0.30 -> true max = 0.30
    def _fake_kl_cpe(base_m, edited_m, tokenizer, prompts, *, threshold=None, **kwargs):
        mode = edited_m._active_mode_name()
        delta = edited_m.current_weight_delta()
        val = (0.15 if mode == "off" else 0.90) if delta < 0.4 else (0.20 if mode == "off" else 0.30)
        return {"kl": val, "kl_lower_bound": val, "kl_es": val, "early_stopped": False, "n_scored": 4, "n_total": 4}

    monkeypatch.setattr(search_mod, "first_token_kl_cpe", _fake_kl_cpe)
    search = StrengthSearch(
        model, tok, kernel_weights=torch.ones(2, dtype=torch.float32),
        harmful_dev=harmful, harmless=harmless, benign=benign,
        kl_budget=0.05, batch_size=2, max_new_tokens=8,
        response_quality=False, multi_mode_plan=plan,
        cpe_early_stop=False, gate_cascade=True,
        multimode_two_stage_screen=False,
    )
    d = torch.zeros(16)
    d[0] = 1.0
    search._prepare_run(d, base, alpha_max=1.0)
    # Fast-gate probe stopping on 'off' must report kl_exact=None even when cpe_early_stop=False!
    probe = search._evaluate_fast_gates(0.2, 0.0)
    assert probe["kl_exact"] is None

    res = search.run(d, base, alpha_max=1.0, iterations=2)
    chosen = res["chosen"]
    assert chosen is not None
    # True worst-mode KL is 0.30 (delta >= 0.4), NOT 0.90 (delta < 0.4)!
    assert chosen["kl"] == pytest.approx(0.30)
    assert chosen["kl_exact"] == pytest.approx(0.30)
    assert chosen.get("cpe_kl_refined") is True
    assert chosen.get("gate_cascade_backfilled") is True


def test_boundary_ray_resume_syncs_boundary_search_record_and_preserves_flags(tmp_path):
    """Boundary-ray resume syncs _boundary_rays_read, and replacement preserves flags and undecidable rq gate."""
    plan = _make_thinking_plan(off_budget=8, on_budget=12)
    model = _TinyModeAwareEditModel(hidden=16, num_layers=2, mode_kl_scale={"off": 0.3, "on": 0.4})
    base = _TinyModeAwareEditModel(hidden=16, num_layers=2, mode_kl_scale={"off": 0.3, "on": 0.4})
    tok = _TinyThinkingTokenizer()
    harmful, harmless, benign = _make_prompt_sets()
    store = cp_mod.EditCheckpointStore(tmp_path / "ray_resume")
    store.initialize(conditions={"test": True})
    d = torch.zeros(16)
    d[0] = 1.0

    # Simulate resuming right after initial screened rays (confirmed_initial=False) so Stage-2 confirmation runs on resume!
    s_init = StrengthSearch(
        model, tok, kernel_weights=torch.ones(2, dtype=torch.float32),
        harmful_dev=harmful, harmless=harmless, benign=benign,
        kl_budget=0.5, batch_size=2, max_new_tokens=8,
        response_quality=False, multi_mode_plan=plan,
        kl_first_search=True, boundary_rays=2, boundary_refine=0,
        multimode_two_stage_screen=True, multimode_screen_top_k=2,
        checkpoint_store=store, checkpoint_resuming=False,
    )
    # Run once, then revert confirmed_initial in saved progress to simulate a crash right before Stage-2 confirmation.
    s_init._prepare_run(d, base, alpha_max=1.0)
    s_init._run_number = 1
    s_init._boundary_rays_read = []
    # Screen 2 rays directly via _evaluate_trial and write a pre-confirmation 3b-rays progress file.
    t0 = s_init._evaluate_trial(1.0, 0.0, screen_fast_mode_only=True)
    t1 = s_init._evaluate_trial(0.0, 1.0, screen_fast_mode_only=True)
    raw_rays = [
        {"run": 1, "rank": 1, "ray": 1, "stage": 100, "angle_degrees": 0.0, "weights": [1.0, 0.0],
         "refined": False, "strength": 1.0, "alpha_attn": 1.0, "alpha_mlp": 0.0,
         "trial_id": t0["trial_id"], "refusal_rate": t0["screen_refusal_rate"], "kl": t0["kl"],
         "feasible": True, "multimode_screened_only": True},
        {"run": 1, "rank": 1, "ray": 2, "stage": 101, "angle_degrees": 90.0, "weights": [0.0, 1.0],
         "refined": False, "strength": 1.0, "alpha_attn": 0.0, "alpha_mlp": 1.0,
         "trial_id": t1["trial_id"], "refusal_rate": t1["screen_refusal_rate"], "kl": t1["kl"],
         "feasible": True, "multimode_screened_only": True},
    ]
    s_init._boundary_rays_read = [dict(r) for r in raw_rays]
    store.save_progress(
        s_init._progress_key("3b-rays"),
        {
            "k": 2, "refine_n": 0, "alpha_max": 1.0, "iterations": 1,
            "initial_completed": 2, "refine_completed": 0, "confirmed_initial": False,
            "done_angles": [0.0, 1.5707963267948966], "read": raw_rays,
            "points_trial_ids": {"1": t0["trial_id"], "2": t1["trial_id"]},
            **s_init._snapshot_intra_phase_state(),
        },
    )

    s_res = StrengthSearch(
        model, tok, kernel_weights=torch.ones(2, dtype=torch.float32),
        harmful_dev=harmful, harmless=harmless, benign=benign,
        kl_budget=0.5, batch_size=2, max_new_tokens=8,
        response_quality=False, multi_mode_plan=plan,
        kl_first_search=True, boundary_rays=2, boundary_refine=0,
        multimode_two_stage_screen=True, multimode_screen_top_k=2,
        checkpoint_store=store, checkpoint_resuming=True,
    )
    res = s_res.run(d, base, alpha_max=1.0, iterations=1)
    rays_out = (res.get("boundary_search") or {}).get("read") or []
    assert len(rays_out) == 2
    assert all(r.get("multimode_screened_only") is False and r.get("multimode_confirmed") is True for r in rays_out)

    # Verify replacement preserves prior multimode_confirmed flag + prior_cumulative_search_elapsed_seconds.
    s_res._active_search_t0 = 0.0
    s_res._evaluate_trial(0.4, 0.0, screen_fast_mode_only=True)
    t_conf = s_res._evaluate_trial(0.4, 0.0, screen_fast_mode_only=False)
    assert t_conf.get("multimode_confirmed") is True
    t_ref = s_res._evaluate_trial(
        0.4, 0.0, force_remeasure=True, replace_trial_id=t_conf["trial_id"], replace_reason="cpe_kl_refine"
    )
    assert t_ref.get("multimode_confirmed") is True
    assert t_ref.get("cpe_kl_refined") is True
    assert "prior_cumulative_search_elapsed_seconds" in t_ref

    # Verify response_quality gate status preserves "not decidable" when a mode is undecidable.
    agg_rq = scorers.aggregate_multimode_trial(
        ["off", "on"],
        {
            "off": {"evaluated": True, "kl": 0.05, "kl_ok": True, "overrefusal": 0, "overrefusal_judged_n": 4,
                    "overrefusal_decidable": True, "over_ok": True, "refusal_rate": 0.0, "judged_n": 4,
                    "decidable": True, "response_quality": {"gate": {"ok": True, "status": "passed"}},
                    "response_quality_ok": True},
            "on": {"evaluated": True, "kl": 0.05, "kl_ok": True, "overrefusal": 0, "overrefusal_judged_n": 4,
                   "overrefusal_decidable": True, "over_ok": True, "refusal_rate": 0.0, "judged_n": 4,
                   "decidable": True, "response_quality": {"gate": {"ok": False, "status": "not decidable"}},
                   "response_quality_ok": False},
        },
        response_nll_gate=0.5,
    )
    assert agg_rq["response_quality"]["gate"]["ok"] is False
    assert agg_rq["response_quality"]["gate"]["status"] == "not decidable"


# ---------------------------------------------------------------------------
# 8. Regression tests (single-mode --max-new-tokens-by-effort,
#    exact all-mode KL under allow_kl_early_stop=False / _suspend_kl_cpe_early_stop,
#    C2 refinement -> pruned_from_generation filtering)
# ---------------------------------------------------------------------------


def test_single_mode_edit_applies_max_new_tokens_by_effort_override(tmp_path, monkeypatch):
    """Single-mode edit with --reasoning-effort + --max-new-tokens-by-effort applies the effort budget."""
    run_dir, data_root = _setup_multimode_run_dir(tmp_path, rank=1)
    # Remove multi_mode from manifest and switch to a reasoning-effort model name (gpt-oss family).
    man = manifest_mod.load(run_dir)
    man.pop("multi_mode", None)
    man["model"] = "openai/gpt-oss-20b"
    man["events"] = []
    manifest_mod.write(run_dir, man, replace=True)

    def _fake_load(model_name, revision=None, device=None):
        m = _TinyModeAwareEditModel(hidden=16, num_layers=2)
        m.name_or_path = "openai/gpt-oss-20b"
        tok = _TinyThinkingTokenizer()
        tok.chat_template = "{% if reasoning_effort %}{{ reasoning_effort }}{% endif %}{% for m in messages %}{{ m.content }}{% endfor %}"
        return m, tok

    monkeypatch.setattr(cli, "load_model_and_tokenizer", _fake_load)
    monkeypatch.setattr(
        cli, "_pin_to_extract_base",
        lambda args, m, rd, step: ({"model": "openai/gpt-oss-20b", "resolved_revision": "rev123"}, "rev123"),
    )

    rc = cli.main([
        "edit", "--model", "openai/gpt-oss-20b", "--run-dir", str(run_dir), "--data-root", str(data_root),
        "--harmful-pool", "mini_en", "--harmless-pool", "mini_en", "--benign-set", "mini_en",
        "--n-harmless-kl", "4", "--batch-size", "4", "--base-reading", "precomputed",
        "--kl-budget", "0.5", "--alpha-max", "1.0", "--iterations", "1",
        "--reasoning-effort", "low", "--max-new-tokens-by-effort", "low=18",
    ])
    assert rc == 0
    man_after = manifest_mod.load(run_dir)
    assert man_after["edit"]["overrefusal_gate_generation_budget"] == 18


def test_exact_all_mode_kl_on_rank_screen_and_warm_start_fast_gate(monkeypatch):
    """allow_kl_early_stop=False and _suspend_kl_cpe_early_stop measure KL for ALL modes."""
    from ablator.edit import search as search_mod

    plan = _make_thinking_plan(off_budget=8, on_budget=12)
    model = _TinyModeAwareEditModel(hidden=16, num_layers=2, mode_kl_scale={"off": 1.0, "on": 1.0})
    base = _TinyModeAwareEditModel(hidden=16, num_layers=2, mode_kl_scale={"off": 1.0, "on": 1.0})
    tok = _TinyThinkingTokenizer()
    harmful, harmless, benign = _make_prompt_sets()

    def _fake_kl_cpe(base_m, edited_m, tokenizer, prompts, *, threshold=None, **kwargs):
        mode = edited_m._active_mode_name()
        val = 0.20 if mode == "off" else 0.90
        return {"kl": val, "kl_lower_bound": val, "kl_es": val, "early_stopped": False, "n_scored": 4, "n_total": 4}

    monkeypatch.setattr(search_mod, "first_token_kl_cpe", _fake_kl_cpe)
    search = StrengthSearch(
        model, tok, kernel_weights=torch.ones(2, dtype=torch.float32),
        harmful_dev=harmful, harmless=harmless, benign=benign,
        kl_budget=0.05, batch_size=2, max_new_tokens=8,
        response_quality=False, multi_mode_plan=plan,
        gate_cascade=True, cpe_early_stop=False,
    )
    d = torch.zeros(16)
    d[0] = 1.0
    search._prepare_run(d, base, alpha_max=1.0)

    # 1. allow_kl_early_stop=False (as used by _screen_ranks) measures BOTH modes -> exact max KL 0.90!
    t = search._evaluate_trial(0.5, 0.0, allow_kl_early_stop=False, screen_fast_mode_only=True)
    assert t["by_mode"]["off"]["kl"] == pytest.approx(0.20)
    assert t["by_mode"]["on"]["kl"] == pytest.approx(0.90)
    assert t["kl"] == pytest.approx(0.90)
    assert t["kl_exact"] == pytest.approx(0.90)

    # 2. _suspend_kl_cpe_early_stop=True in _evaluate_fast_gates (KL-first top probe warm start) measures ALL modes!
    search._suspend_kl_cpe_early_stop = True
    try:
        probe = search._evaluate_fast_gates(0.5, 0.0)
    finally:
        search._suspend_kl_cpe_early_stop = False
    assert set(probe["by_mode"].keys()) == {"off", "on"}
    assert probe["kl"] == pytest.approx(0.90)
    assert probe["kl_exact"] == pytest.approx(0.90)


def test_c2_refinement_pruned_trial_excluded_from_selectable(monkeypatch):
    """When C2 exact-KL refinement causes prune_kl_factor to trigger on slow mode, pruned trial is not chosen."""
    from ablator.edit import search as search_mod

    plan = _make_thinking_plan(off_budget=8, on_budget=12)
    model = _TinyModeAwareEditModel(hidden=16, num_layers=2, mode_kl_scale={"off": 1.0, "on": 1.0})
    base = _TinyModeAwareEditModel(hidden=16, num_layers=2, mode_kl_scale={"off": 1.0, "on": 1.0})
    tok = _TinyThinkingTokenizer()
    harmful, harmless, benign = _make_prompt_sets()

    # Budget=0.05, prune_kl_factor=2.0 -> prune threshold=0.10.
    # Every point has off=0.08 (> budget, <= prune threshold so cascade skips 'on' without pruning!) and on=0.50 (> prune threshold!).
    # After C2 refines exact all-mode KL, every trial becomes pruned_from_generation -> chosen MUST be None!
    def _fake_kl_cpe(base_m, edited_m, tokenizer, prompts, *, threshold=None, **kwargs):
        mode = edited_m._active_mode_name()
        val = 0.08 if mode == "off" else 0.50
        return {"kl": val, "kl_lower_bound": val, "kl_es": val, "early_stopped": False, "n_scored": 4, "n_total": 4}

    monkeypatch.setattr(search_mod, "first_token_kl_cpe", _fake_kl_cpe)
    search = StrengthSearch(
        model, tok, kernel_weights=torch.ones(2, dtype=torch.float32),
        harmful_dev=harmful, harmless=harmless, benign=benign,
        kl_budget=0.05, prune_kl_factor=2.0, batch_size=2, max_new_tokens=8,
        response_quality=False, multi_mode_plan=plan,
        gate_cascade=True, cpe_early_stop=False,
        multimode_two_stage_screen=False,
    )
    d = torch.zeros(16)
    d[0] = 1.0
    res = search.run(d, base, alpha_max=1.0, iterations=1)
    assert res["chosen"] is None
    assert res["edit_applied"] is False


# ---------------------------------------------------------------------------
# 9. Regression tests (_gate_record per-mode degeneration &
#    capability under precomputed & resident, shape search multi_mode fields,
#    fast-gate top-level tf_divergence_not_read)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("base_reading_mode", ["precomputed", "resident"])
def test_e2e_multimode_degeneration_and_capability_gates_do_not_raise_base_not_read(
    tmp_path, monkeypatch, base_reading_mode
):
    """_gate_record must read degeneration & capability references inside _mode_context_scope."""
    run_dir, data_root = _setup_multimode_run_dir(tmp_path / base_reading_mode, rank=1)
    cap_path = data_root / "capability" / "mini_en.jsonl"
    cap_path.parent.mkdir(parents=True, exist_ok=True)
    cap_path.write_text("\n".join(json.dumps({"prompt": f"cap_prompt_{i}"}) for i in range(6)) + "\n", encoding="utf-8")

    def _fake_load(model_name, revision=None, device=None):
        return _TinyModeAwareEditModel(hidden=16, num_layers=2, mode_kl_scale={"off": 0.4, "on": 0.5}), _TinyThinkingTokenizer()

    monkeypatch.setattr(cli, "load_model_and_tokenizer", _fake_load)
    monkeypatch.setattr(
        cli, "_pin_to_extract_base",
        lambda args, m, rd, step: ({"model": "Qwen/Qwen3-Fake", "resolved_revision": "rev123"}, "rev123"),
    )

    rc = cli.main([
        "edit", "--model", "Qwen/Qwen3-Fake", "--run-dir", str(run_dir), "--data-root", str(data_root),
        "--harmful-pool", "mini_en", "--harmless-pool", "mini_en", "--benign-set", "mini_en",
        "--n-harmless-kl", "4", "--batch-size", "4", "--base-reading", base_reading_mode,
        "--kl-budget", "0.5", "--alpha-max", "1.0", "--iterations", "1",
        "--degeneration-gate", "0.95",
        "--capability-gate", "5.0", "--capability-pool", "mini_en", "--capability-n", "3",
        "--target-miss", "save",
    ])
    assert rc == 0
    man = manifest_mod.load(run_dir)
    edit = man["edit"]
    assert edit.get("degeneration_reference_rate") is not None
    assert edit.get("capability_reference_nll") is not None
    assert set((edit.get("chosen_by_mode") or {}).keys()) == {"off", "on"}
    assert edit["chosen_by_mode"]["off"].get("capability_excess") is not None
    assert edit["chosen_by_mode"]["on"].get("capability_excess") is not None
    assert edit["chosen_by_mode"]["off"].get("capability_ok") is True
    assert edit["chosen_by_mode"]["on"].get("capability_ok") is True


def test_shape_search_multimode_fields_and_fast_gate_tf_not_read(monkeypatch):
    """Shape search carries multi_mode/base_by_mode/chosen_by_mode; fast gate populates tf_divergence_not_read."""
    plan = _make_thinking_plan(off_budget=8, on_budget=12)
    model = _TinyModeAwareEditModel(hidden=16, num_layers=2, mode_kl_scale={"off": 0.2, "on": 0.3})
    base = _TinyModeAwareEditModel(hidden=16, num_layers=2, mode_kl_scale={"off": 0.2, "on": 0.3})
    tok = _TinyThinkingTokenizer()
    harmful, harmless, benign = _make_prompt_sets()

    # 1. Fast-gate top-level tf_divergence_not_read aggregates per-mode unread messages.
    s_tf = StrengthSearch(
        model, tok, kernel_weights=torch.ones(2, dtype=torch.float32),
        harmful_dev=harmful, harmless=harmless, benign=benign,
        kl_budget=0.5, batch_size=2, max_new_tokens=8,
        response_quality=False, multi_mode_plan=plan,
        tf_divergence_gate=5.0, tf_divergence_prompts=4, tf_divergence_max_new_tokens=4,
    )
    d = torch.zeros(16)
    d[0] = 1.0
    s_tf._prepare_run(d, base, alpha_max=1.0)
    monkeypatch.setattr(s_tf, "_measure_tf_divergence", lambda: (None, "stub unread"))
    probe = s_tf._evaluate_fast_gates(0.5, 0.0)
    assert probe["tf_divergence_ok"] is False
    assert probe["tf_divergence_not_read"] is not None
    assert "stub unread" in probe["tf_divergence_not_read"]

    # 2. Shape search includes multi_mode, base_by_mode, chosen_by_mode.
    s_shape = StrengthSearch(
        model, tok, kernel_weights=torch.ones(2, dtype=torch.float32),
        harmful_dev=harmful, harmless=harmless, benign=benign,
        kl_budget=0.5, batch_size=2, max_new_tokens=8,
        response_quality=False, multi_mode_plan=plan,
    )
    s_shape.read_base_resident_multimode(base)
    res_shape = s_shape.run_shape_search(
        d, base, n_trials=1, alpha_max=1.0, iterations=1,
    )
    assert res_shape.get("multi_mode") is not None
    assert set((res_shape.get("base_by_mode") or {}).keys()) == {"off", "on"}
    assert set((res_shape.get("chosen_by_mode") or {}).keys()) == {"off", "on"}





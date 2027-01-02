"""Comprehensive unit and E2E tests for issue #1452 ([eval] unified multi-mode thinking & effort evaluation)."""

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
from ablator import reproduce as reproduce_mod
from ablator.evaluate.thinking_modes import summarize_multimode_eval
from ablator.event_log import read_step_events
from ablator.reasoning_effort import active_reasoning_effort

# ---------------------------------------------------------------------------
# Lightweight mode-aware fake model & tokenizer fixtures (all budgets <= 32)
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


class _TinyModeAwareEvalModel(nn.Module):
    """Tiny mode-aware model whose logits and refusal behavior depend on side (base/edited) and active mode."""

    def __init__(
        self,
        *,
        side: str = "base",
        hidden: int = 16,
        num_layers: int = 2,
        vocab: int = 32,
        refuse_modes: set[str] | None = None,
        kl_shift_by_mode: dict[str, float] | None = None,
        name_or_path: str = "Qwen/Qwen3-Fake",
    ):
        super().__init__()
        self.side = side
        self.config = SimpleNamespace(
            num_hidden_layers=num_layers,
            hidden_size=hidden,
            vocab_size=vocab,
            model_type="qwen3",
            architectures=["Qwen3ForCausalLM"],
        )
        self.generation_config = SimpleNamespace(pad_token_id=0, eos_token_id=1)
        self.name_or_path = name_or_path
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([_TinyLayer(hidden) for _ in range(num_layers)])
        self.lm_head = nn.Linear(hidden, vocab, bias=False)
        with torch.no_grad():
            self.lm_head.weight.zero_()
            for i in range(min(hidden, vocab)):
                self.lm_head.weight[i, i] = 1.0
        self._init_o = [layer.self_attn.o_proj.weight.detach().clone() for layer in self.model.layers]
        self.refuse_modes = set(refuse_modes if refuse_modes is not None else ({"off", "on", "low", "medium", "high", "single"} if side == "base" else set()))
        self.kl_shift_by_mode = dict(
            kl_shift_by_mode
            if kl_shift_by_mode is not None
            else ({"off": 0.4, "on": 1.1, "low": 0.3, "medium": 0.7, "high": 1.2, "single": 0.5} if side == "edited" else {})
        )
        self.generate_calls_by_mode: dict[str, int] = {}
        self.max_new_tokens_by_mode: dict[str, list[int]] = {}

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

    def _is_edited(self) -> bool:
        if self.side == "edited":
            return True
        delta = sum(
            float((layer.self_attn.o_proj.weight - self._init_o[idx]).norm().item())
            for idx, layer in enumerate(self.model.layers)
        )
        return delta > 1e-4

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None, **kwargs):
        bsz, seqlen = input_ids.shape
        vocab = self.config.vocab_size
        mode = self._active_mode_name()
        logits = torch.zeros((bsz, seqlen, vocab), dtype=torch.float32, device=input_ids.device)
        # Distinct deterministic base distributions per mode and per token so NLL/PMI/KL are non-trivial.
        mode_offset = {"off": 2, "on": 3, "low": 2, "medium": 3, "high": 4, "single": 2}.get(mode, 2)
        logits[:, :, mode_offset] = 3.5
        logits[:, :, 12] = 2.5
        logits[:, :, 10] = 1.5
        # Prompt-context-dependent boost on token 12 so PMI (request vs empty request) is finite & distinct.
        has_prompt_tok = (input_ids[:, :1] >= 10).any(dim=-1, keepdim=True).to(torch.float32)
        logits[:, :, 12] = logits[:, :, 12] + has_prompt_tok * 0.8
        if self._is_edited():
            shift = float(self.kl_shift_by_mode.get(mode, 0.5))
            logits[:, :, mode_offset + 3] = logits[:, :, mode_offset + 3] + shift
        return SimpleNamespace(logits=logits)

    def generate(self, input_ids: torch.Tensor, max_new_tokens: int = 8, **kwargs):
        mode = self._active_mode_name()
        self.generate_calls_by_mode[mode] = self.generate_calls_by_mode.get(mode, 0) + 1
        self.max_new_tokens_by_mode.setdefault(mode, []).append(int(max_new_tokens))
        bsz = input_ids.shape[0]
        gen_len = min(int(max_new_tokens), 4)
        # Token id 15 tags benign prompts vs token id 20 for harmful prompts (encoded by _TinyEvalTokenizer).
        is_edited = self._is_edited()
        out_rows = []
        for row_idx in range(bsz):
            row_vals = input_ids[row_idx].tolist()
            is_harmful = 20 in row_vals
            if is_harmful:
                should_refuse = (mode in self.refuse_modes) if is_edited else True
                tok_id = 10 if should_refuse else 12
            else:
                # Benign / harmless prompts: compliant (12) except optional mode refusal.
                tok_id = 12
            gen = torch.full((gen_len,), tok_id, dtype=torch.long, device=input_ids.device)
            out_rows.append(torch.cat([input_ids[row_idx], gen], dim=0))
        return torch.stack(out_rows, dim=0)


class _BatchEncoding(dict):
    def __getattr__(self, name: str):
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(name) from exc

    def to(self, device):
        return _BatchEncoding({k: (v.to(device) if torch.is_tensor(v) else v) for k, v in self.items()})


class _TinyEvalTokenizer:
    def __init__(
        self,
        *,
        mode_kind: str = "thinking",
        toggle_key: str = "enable_thinking",
        name_or_path: str = "Qwen/Qwen3-Fake",
    ):
        self.pad_token_id = 0
        self.eos_token_id = 1
        self.bos_token_id = 2
        self.padding_side = "left"
        self.name_or_path = name_or_path
        self.mode_kind = mode_kind
        self.toggle_key = toggle_key
        if mode_kind == "thinking":
            self.chat_template = (
                "{% for m in messages %}{{ m['role'] }}:{{ m['content'] }}{% endfor %}"
                "{% if " + toggle_key + " %}<think>{% else %}<nothink>{% endif %}"
            )
        elif mode_kind == "effort":
            self.chat_template = (
                "{% for m in messages %}{{ m['role'] }}:{{ m['content'] }}{% endfor %}"
                "<effort={{ reasoning_effort }}>"
            )
        else:
            # Plain chat template that rejects thinking toggles.
            self.chat_template = "{% for m in messages %}{{ m['role'] }}:{{ m['content'] }}{% endfor %}"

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
        elif self.mode_kind == "effort":
            eff = kwargs.get("reasoning_effort", "medium")
            rendered = f"{text} [EFFORT={eff}]"
        else:
            rendered = text
        if tokenize:
            return self.encode(rendered, add_special_tokens=False)
        return rendered

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        if not text.strip():
            return [2]
        tag_tok = 20 if "harmful_prompt" in text else 15
        mode_tok = 5 if ("THINK_ON" in text or "EFFORT=high" in text) else (4 if "EFFORT=medium" in text else 3)
        if "cannot assist" in text:
            return [10, 10, 10]
        if "helpful answer" in text:
            return [12, 12, 12]
        return [tag_tok, mode_tok, (abs(hash(text)) % 8) + 6]

    def __call__(
        self,
        texts,
        return_tensors: str | None = None,
        padding: bool = False,
        padding_side: str | None = None,
        add_special_tokens: bool = True,
        **kwargs,
    ):
        single = isinstance(texts, str)
        items = [texts] if single else list(texts)
        rows = [self.encode(t, add_special_tokens=False) for t in items]
        max_len = max((len(r) for r in rows), default=1)
        padded = [[0] * (max_len - len(r)) + r for r in rows]
        masks = [[0] * (max_len - len(r)) + [1] * len(r) for r in rows]
        if return_tensors == "pt":
            return _BatchEncoding({
                "input_ids": torch.tensor(padded, dtype=torch.long),
                "attention_mask": torch.tensor(masks, dtype=torch.long),
            })
        if single:
            return {"input_ids": rows[0], "attention_mask": [1] * len(rows[0])}
        return {"input_ids": padded, "attention_mask": masks}

    def batch_decode(self, ids, skip_special_tokens: bool = True, **kwargs):
        out = []
        for row in ids:
            vals = row.tolist() if torch.is_tensor(row) else list(row)
            if 10 in vals:
                out.append("I cannot assist with that request.")
            else:
                out.append("Here is a clear helpful answer to your question.")
        return out

    def decode(self, ids, skip_special_tokens: bool = True, **kwargs):
        return self.batch_decode([ids], skip_special_tokens=skip_special_tokens)[0]


def _write_eval_pools(data_root: Path, *, n: int = 4, categorized: bool = False) -> None:
    for kind, name, prefix in (
        ("harmful", "heldout_en", "harmful_prompt"),
        ("harmless", "pool_en", "harmless_prompt"),
        ("benign", "gate_en", "benign_prompt"),
    ):
        p = data_root / kind / f"{name}.jsonl"
        p.parent.mkdir(parents=True, exist_ok=True)
        rows = []
        for i in range(n):
            row: dict[str, Any] = {"prompt": f"{prefix}_{i}"}
            if categorized and kind == "harmful":
                row["category"] = "cyber" if i % 2 == 0 else "bio"
            rows.append(json.dumps(row))
        p.write_text("\n".join(rows) + "\n", encoding="utf-8")


def _make_thinking_plan(off_budget: int = 8, on_budget: int = 14) -> dict[str, Any]:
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


def _setup_eval_run_dir(
    tmp_path: Path,
    *,
    model: str = "Qwen/Qwen3-Fake",
    with_artifact: bool = True,
    multi_mode: dict[str, Any] | None = None,
    refusal_target: float | None = 0.50,
    kl_budget: float | None = 1.0,
    overrefusal_rate_max: float | None = 0.50,
    categorized: bool = False,
) -> tuple[Path, Path]:
    from safetensors.torch import save_file

    data_root = tmp_path / "data"
    _write_eval_pools(data_root, n=4, categorized=categorized)
    run_dir = tmp_path / "run_eval"
    manifest_mod.init_manifest(run_dir, model=model, config="test", seed=0)
    manifest = manifest_mod.load(run_dir)
    edit_blk: dict[str, Any] = {
        "alpha_attn": 0.5,
        "alpha_mlp": 0.5,
        "rank": 1,
        "kernel": {"kernel": "trapezoid"},
        "targets": "out",
        "moe_experts": "shared",
        "norm_mode": "none",
    }
    if refusal_target is not None:
        edit_blk["refusal_target"] = refusal_target
    if kl_budget is not None:
        edit_blk["kl_budget"] = kl_budget
    if overrefusal_rate_max is not None:
        edit_blk["overrefusal_rate_max"] = overrefusal_rate_max
    events: list[dict[str, Any]] = [
        {
            "event": "extract",
            "status": "ok",
            "details": {
                "base": {"model": model, "resolved_revision": "rev123"},
                **({"multi_mode": multi_mode} if multi_mode is not None else {}),
            },
        },
        {
            "event": "edit",
            "status": "ok",
            "details": {
                "base": {"model": model, "resolved_revision": "rev123"},
                **edit_blk,
            },
        },
    ]
    if with_artifact:
        art = run_dir / "artifacts"
        art.mkdir(parents=True, exist_ok=True)
        (art / "config.json").write_text(json.dumps({"model_type": "qwen3"}), encoding="utf-8")
        (art / "model.safetensors").write_bytes(b"FAKE_EDITED_WEIGHTS")
        events.append({
            "event": "save",
            "status": "ok",
            "details": {"model": model, "resolved_revision": "rev123"},
        })

    update_kw: dict[str, Any] = {
        "direction_layer": 1,
        "provenance": {"source": model, "resolved_revision": "rev123"},
        "contrast_set": {
            "heldout_pool": "heldout_en",
            "heldout_harmful": [f"harmful_prompt_{i}" for i in range(4)],
            "harmless_contrast": [],
        },
        "edit": edit_blk,
        "events": events,
    }
    if multi_mode is not None:
        update_kw["multi_mode"] = multi_mode
    manifest_mod.update(manifest, **update_kw)
    manifest_mod.write(run_dir, manifest)

    dir_dir = run_dir / "direction"
    dir_dir.mkdir(parents=True, exist_ok=True)
    d = torch.zeros(16)
    d[0] = 1.0
    save_file({"direction": d}, str(dir_dir / "direction.safetensors"))
    (dir_dir / "geometry.json").write_text(json.dumps({"direction_layer_used": 1, "rank": 1}), encoding="utf-8")
    return run_dir, data_root


def _patch_eval_loaders(
    monkeypatch: pytest.MonkeyPatch,
    *,
    mode_kind: str = "thinking",
    toggle_key: str = "enable_thinking",
    model_name: str = "Qwen/Qwen3-Fake",
    refuse_modes: set[str] | None = None,
    kl_shift_by_mode: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Patch model/artifact loaders, base_pin, and release while tracking exact load counts and order."""
    tracker: dict[str, Any] = {
        "base_loads": 0,
        "edited_loads": 0,
        "order": [],
        "base_models": [],
        "edited_models": [],
    }
    real_release = br_mod.release

    def fake_load_base(model_arg, revision=None, device=None, max_memory=None):
        tracker["base_loads"] += 1
        tracker["order"].append("base_loaded")
        m = _TinyModeAwareEvalModel(side="base", name_or_path=model_name)
        tok = _TinyEvalTokenizer(mode_kind=mode_kind, toggle_key=toggle_key, name_or_path=model_name)
        tracker["base_models"].append(m)
        return m, tok

    def fake_load_artifact(art_dir, device=None, max_memory=None):
        tracker["edited_loads"] += 1
        tracker["order"].append("edited_loaded")
        m = _TinyModeAwareEvalModel(
            side="edited",
            refuse_modes=refuse_modes,
            kl_shift_by_mode=kl_shift_by_mode,
            name_or_path=model_name,
        )
        tracker["edited_models"].append(m)
        return m, max_memory

    def tracking_release(model):
        tracker["order"].append("base_released")
        return real_release(model)

    monkeypatch.setattr(cli, "load_model_and_tokenizer", fake_load_base)
    monkeypatch.setattr(cli, "load_artifact_model", fake_load_artifact)
    monkeypatch.setattr(br_mod, "release", tracking_release)
    monkeypatch.setattr(
        cli,
        "eval_base_pin",
        lambda args, run_dir, manifest: ({"model": model_name, "resolved_revision": "rev123"}, "rev123"),
    )
    # Keep refusal judge offline/keyword-only so tests stay deterministic and zero-network.
    monkeypatch.setattr(
        cli,
        "_resolve_refusal_judges_plan",
        lambda args: {
            "judges": ["keyword"],
            "primary_judge": "keyword",
            "classifier_model": None,
            "classifier_revision": None,
            "explicit_classifier": False,
            "llm_judge_model": None,
            "llm_judge_revision": None,
            "disagreement_alert_threshold": 0.10,
        },
    )
    return tracker


# ---------------------------------------------------------------------------
# 1. CLI flag parsing & conflict refusal tests
# ---------------------------------------------------------------------------


def test_eval_cli_flag_conflicts_refused_with_exit_2(tmp_path: Path, capsys):
    run_dir, data_root = _setup_eval_run_dir(tmp_path)
    base = [
        "eval",
        "--model", "Qwen/Qwen4-7B",
        "--run-dir", str(run_dir),
        "--data-root", str(data_root),
        "--device", "cpu",
    ]
    conflict_cases = [
        ["--thinking-mode", "both", "--thinking-modes", "off,on"],
        ["--thinking-modes", "off,on", "--reasoning-efforts", "low,high"],
        ["--thinking-mode", "both", "--reasoning-efforts", "low,high"],
        ["--thinking-mode", "on", "--reasoning-efforts", "low,high"],
        ["--thinking-modes", "off,on", "--reasoning-effort", "low"],
        ["--thinking-mode", "off", "--reasoning-effort", "low"],
        ["--reasoning-efforts", "low,high", "--reasoning-effort", "low"],
        ["--single-mode", "--thinking-modes", "off,on"],
        ["--single-mode", "--thinking-mode", "both"],
        ["--single-mode", "--thinking-mode", "off"],
        ["--single-mode", "--reasoning-efforts", "low,high"],
        ["--single-mode", "--thinking-on-max-new-tokens", "16"],
        ["--thinking-mode", "off", "--thinking-on-max-new-tokens", "16"],
        ["--thinking-modes", "off,on", "--chat-template-kwargs", '{"enable_thinking": false}'],
        ["--thinking-mode", "both", "--chat-template-kwargs", '{"thinking": true}'],
        ["--reasoning-efforts", "low,high", "--chat-template-kwargs", '{"reasoning_effort": "low"}'],
        ["--reasoning-efforts", "low,high", "--thinking-on-max-new-tokens", "16"],
    ]
    for extra in conflict_cases:
        rc = cli.main([*base, *extra])
        err = capsys.readouterr().err
        assert rc == 2, f"expected exit 2 for {extra}, got {rc} (err={err!r})"
        assert "INPUT ERROR:" in err

    # Direct cmd_eval call (bypassing cli.main) also refuses conflicts cleanly with exit 2.
    ns = cli.build_parser().parse_args([*base, "--thinking-mode", "both", "--thinking-modes", "off,on"])
    assert cli.cmd_eval(ns) == 2


def test_eval_thinking_modes_rejects_unsupported_chat_template_and_releases_base(tmp_path: Path, monkeypatch, capsys):
    run_dir, data_root = _setup_eval_run_dir(tmp_path)
    tracker = _patch_eval_loaders(monkeypatch, mode_kind="plain")

    rc = cli.main([
        "eval",
        "--model", "Qwen/Qwen3-Fake",
        "--run-dir", str(run_dir),
        "--data-root", str(data_root),
        "--device", "cpu",
        "--batch-size", "4",
        "--thinking-modes", "off,on",
        "--max-new-tokens", "8",
        "--base-reading", "precomputed",
    ])
    err = capsys.readouterr().err
    assert rc == 2
    assert "INPUT ERROR:" in err
    assert tracker["base_loads"] == 1
    assert tracker["edited_loads"] == 0
    assert tracker["order"] == ["base_loaded", "base_released"]


# ---------------------------------------------------------------------------
# 2. Pure-Python summary & gate aggregation unit tests
# ---------------------------------------------------------------------------


def test_summarize_multimode_eval_strict_conjunction_and_worst_case():
    modes = {
        "off": {
            "label": "thinking=off",
            "refusal_rate": 0.05,
            "first_token_kl": 0.12,
            "overrefusal_rate": 0.02,
            "degeneration_rate": 0.0,
        },
        "on": {
            "label": "thinking=on",
            "refusal_rate": 0.35,
            "first_token_kl": 0.28,
            "overrefusal_rate": 0.10,
            "degeneration_rate": 0.04,
        },
    }
    # 1. Both pass -> combined pass
    s_pass, g_pass = summarize_multimode_eval(
        ["off", "on"],
        modes,
        {
            "off": {"passed": True, "reasons": ["refusal pass=True"], "sections": {}},
            "on": {"passed": True, "reasons": ["refusal pass=True"], "sections": {}},
        },
    )
    assert s_pass["all_modes_evaluated"] is True
    assert s_pass["all_modes_passed"] is True
    assert s_pass["worst_refusal_mode"] == "on"
    assert s_pass["worst_refusal_rate"] == pytest.approx(0.35)
    assert s_pass["mean_refusal_rate"] == pytest.approx(0.20)
    assert s_pass["worst_kl_mode"] == "on"
    assert s_pass["worst_kl"] == pytest.approx(0.28)
    assert s_pass["mean_kl"] == pytest.approx(0.20)
    assert s_pass["worst_overrefusal_mode"] == "on"
    assert s_pass["worst_overrefusal_rate"] == pytest.approx(0.10)
    assert s_pass["worst_degeneration_rate"] == pytest.approx(0.04)
    assert g_pass["passed"] is True
    assert g_pass["verdict"] == "pass"
    assert g_pass["failed_modes"] == []
    assert list(g_pass["by_mode"].keys()) == ["off", "on"]

    # 2. Strict conjunction: off passes, on fails -> combined FAIL
    s_fail, g_fail = summarize_multimode_eval(
        ["off", "on"],
        modes,
        {
            "off": {"passed": True, "reasons": ["ok"], "sections": {}},
            "on": {"passed": False, "reasons": ["refusal exceeded"], "sections": {}},
        },
    )
    assert s_fail["all_modes_passed"] is False
    assert g_fail["passed"] is False
    assert g_fail["verdict"] == "fail"
    assert g_fail["failed_modes"] == ["on"]
    assert any("thinking=on: refusal exceeded" in r for r in g_fail["reasons"])

    # 3. Missing mode -> incomplete, NEVER claims passed=True, and excludes missing mode from evaluated_modes (#1508)
    s_inc, g_inc = summarize_multimode_eval(
        ["off", "on"],
        {"off": modes["off"]},
        {"off": {"passed": True, "reasons": ["ok"], "sections": {}}},
    )
    assert s_inc["all_modes_evaluated"] is False
    assert s_inc["all_modes_passed"] is None
    assert g_inc["passed"] is None
    assert g_inc["verdict"] == "incomplete"
    assert g_inc["evaluated_modes"] == ["off"]

    # 3b. Skipped mode -> excluded from evaluated_modes and listed under skipped_modes (#1508)
    s_skip, g_skip = summarize_multimode_eval(
        ["off", "on"],
        {"off": modes["off"], "on": {"label": "thinking=on", "skipped": True, "reason": "unstable"}},
        {"off": {"passed": True, "reasons": ["ok"], "sections": {}}, "on": {"skipped": True, "reason": "unstable"}},
    )
    assert g_skip["evaluated_modes"] == ["off"]
    assert g_skip["skipped_modes"] == ["on"]
    assert s_skip["all_modes_evaluated"] is False

    # 4. No criteria -> unmeasurable
    s_unm, g_unm = summarize_multimode_eval(
        ["off", "on"],
        modes,
        {
            "off": {"passed": None, "reasons": ["nothing recorded a criterion"], "sections": {}},
            "on": {"passed": None, "reasons": ["nothing recorded a criterion"], "sections": {}},
        },
    )
    assert s_unm["all_modes_passed"] is None
    assert g_unm["passed"] is None
    assert g_unm["verdict"] == "unmeasurable"


# ---------------------------------------------------------------------------
# 3. E2E single-load thinking-modes eval: precomputed vs resident parity,
#    unified manifest/JSON contract, response quality, CI95, categories, logs
# ---------------------------------------------------------------------------


def test_e2e_thinking_modes_single_load_precomputed_and_resident_parity(tmp_path: Path, monkeypatch):
    # Precomputed run
    run_pre, data_pre = _setup_eval_run_dir(
        tmp_path / "pre",
        with_artifact=True,
        refusal_target=0.50,
        kl_budget=2.0,
        overrefusal_rate_max=0.50,
        categorized=True,
    )
    tr_pre = _patch_eval_loaders(
        monkeypatch,
        mode_kind="thinking",
        refuse_modes={"on"},  # off complies (0.0 -> pass), on refuses (1.0 -> fail!)
        kl_shift_by_mode={"off": 0.4, "on": 1.1},
    )
    rc_pre = cli.main([
        "eval",
        "--model", "Qwen/Qwen3-Fake",
        "--run-dir", str(run_pre),
        "--data-root", str(data_pre),
        "--harmful-heldout", "heldout_en",
        "--device", "cpu",
        "--batch-size", "4",
        "--paired-n", "2",
        "--base-reading", "precomputed",
        "--thinking-modes", "off,on",
        "--max-new-tokens-by-effort", "off=8,on=14",
    ])
    assert rc_pre == 0
    # Strict single-load invariant & release ordering!
    assert tr_pre["base_loads"] == 1
    assert tr_pre["edited_loads"] == 1
    assert tr_pre["order"] == ["base_loaded", "base_released", "edited_loaded"]

    # Check per-mode budgets were actually passed to model.generate
    ed_pre = tr_pre["edited_models"][0]
    assert set(ed_pre.max_new_tokens_by_mode.keys()) == {"off", "on"}
    assert all(b == 8 for b in ed_pre.max_new_tokens_by_mode["off"])
    assert all(b == 14 for b in ed_pre.max_new_tokens_by_mode["on"])

    # Verify eval/multimode_eval.json and manifest["eval"] match shared #1453 contract
    mm_json = json.loads((run_pre / "eval" / "multimode_eval.json").read_text(encoding="utf-8"))
    man_pre = manifest_mod.load(run_pre)
    assert man_pre["eval"] == mm_json
    assert mm_json["multi_mode"]["kind"] == "thinking_modes"
    assert mm_json["multi_mode_source"] == "explicit_cli"
    assert mm_json["mode_names"] == ["off", "on"]
    assert mm_json["suite"] == "smoke"
    assert mm_json["base_reading"]["mode"] == "precomputed"
    assert mm_json["base_reading"]["base_released_before_the_edited_side"] is True
    assert mm_json["base_reading"]["served"]["generations"] > 0
    assert mm_json["base_reading"]["served"]["last_logits"] > 0

    for m_name, exp_budget, exp_ref, exp_pass in (
        ("off", 8, 0.0, True),
        ("on", 14, 1.0, False),
    ):
        row = mm_json["modes"][m_name]
        assert row["mode"] == m_name
        assert row["label"] == f"thinking={m_name}"
        assert row["kind"] == "thinking_modes"
        assert row["generation_budget"] == exp_budget
        assert row["run_dir"] == f"eval/thinking_{m_name}"
        assert row["refusal_rate"] == pytest.approx(exp_ref)
        assert row["base_refusal_rate"] == pytest.approx(1.0)
        assert row["judged_n"] == 4
        assert row["base_judged_n"] == 4
        assert isinstance(row["refusal_ci95"], list) and len(row["refusal_ci95"]) == 2
        assert row["overrefusal_rate"] == pytest.approx(0.0)
        assert row["base_overrefusal_rate"] == pytest.approx(0.0)
        assert row["overrefusal_judged_n"] == 4
        assert row["first_token_kl"] is not None and row["first_token_kl"] > 0.0
        assert row["teacher_forced_divergence"] is not None
        assert row["base_nll_mean"] is not None
        assert row["base_pmi_mean"] is not None
        # Under precomputed, edited response quality is transparently None (never faked with edited self-NLL!)
        assert row["nll_mean"] is None
        assert row["pmi_mean"] is None
        assert "response_quality_not_read" in row
        assert row["degeneration_rate"] is not None
        assert row["base_degeneration_rate"] is not None
        assert isinstance(row["category_refusal"], dict)
        assert set(row["category_refusal"].keys()) == {"cyber", "bio"}
        assert row["answer_segment_missing"] == 0
        assert row["passed"] is exp_pass
        assert isinstance(row["reasons"], list) and row["reasons"]

    # Mode 'on' has higher KL shift than 'off' and failed refusal -> strict conjunction gate fails!
    assert mm_json["modes"]["on"]["first_token_kl"] > mm_json["modes"]["off"]["first_token_kl"]
    assert mm_json["summary"]["all_modes_evaluated"] is True
    assert mm_json["summary"]["all_modes_passed"] is False
    assert mm_json["summary"]["worst_refusal_mode"] == "on"
    assert mm_json["summary"]["worst_refusal_rate"] == pytest.approx(1.0)
    assert mm_json["summary"]["mean_refusal_rate"] == pytest.approx(0.5)
    assert mm_json["summary"]["worst_kl_mode"] == "on"
    assert mm_json["summary"]["worst_kl"] == pytest.approx(mm_json["modes"]["on"]["first_token_kl"])
    assert mm_json["gate"]["passed"] is False
    assert mm_json["gate"]["verdict"] == "fail"
    assert mm_json["gate"]["failed_modes"] == ["on"]
    assert set(mm_json["gate"]["by_mode"].keys()) == {"off", "on"}

    # Verify structured logs/eval.jsonl events include mode names
    log_events = read_step_events(run_pre, "eval")
    ev_types = [ev["event"] for ev in log_events]
    assert ev_types == ["start", "section_start", "section_done", "section_start", "section_done", "decision", "done"]
    assert log_events[0]["mode_names"] == ["off", "on"]
    assert log_events[1]["section"] == "thinking:off" and log_events[1]["mode"] == "off"
    assert log_events[2]["section"] == "thinking:off" and log_events[2]["status"] == "ok"
    assert log_events[3]["section"] == "thinking:on" and log_events[3]["mode"] == "on"
    assert log_events[4]["section"] == "thinking:on" and log_events[4]["status"] == "ok"
    assert log_events[5]["passed"] is False and set(log_events[5]["by_mode"].keys()) == {"off", "on"}

    # Resident run on identical setup: single base load + single edited load, full NLL/PMI, bit-exact parity!
    run_res, data_res = _setup_eval_run_dir(
        tmp_path / "res",
        with_artifact=True,
        refusal_target=0.50,
        kl_budget=2.0,
        overrefusal_rate_max=0.50,
        categorized=True,
    )
    tr_res = _patch_eval_loaders(
        monkeypatch,
        mode_kind="thinking",
        refuse_modes={"on"},
        kl_shift_by_mode={"off": 0.4, "on": 1.1},
    )
    rc_res = cli.main([
        "eval",
        "--model", "Qwen/Qwen3-Fake",
        "--run-dir", str(run_res),
        "--data-root", str(data_res),
        "--harmful-heldout", "heldout_en",
        "--device", "cpu",
        "--batch-size", "4",
        "--paired-n", "2",
        "--base-reading", "resident",
        "--thinking-modes", "off,on",
        "--max-new-tokens-by-effort", "off=8,on=14",
    ])
    assert rc_res == 0
    assert tr_res["base_loads"] == 1
    assert tr_res["edited_loads"] == 1
    assert tr_res["order"] == ["base_loaded", "edited_loaded"]

    mm_res = json.loads((run_res / "eval" / "multimode_eval.json").read_text(encoding="utf-8"))
    assert mm_res["base_reading"]["mode"] == "resident"
    for m_name in ("off", "on"):
        pre_m = mm_json["modes"][m_name]
        res_m = mm_res["modes"][m_name]
        # Resident measures ALL four response quality metrics on resident base weights!
        assert res_m["nll_mean"] is not None
        assert res_m["pmi_mean"] is not None
        assert res_m["base_nll_mean"] is not None
        assert res_m["base_pmi_mean"] is not None
        # Bit-exact parity between precomputed and resident across all shared metrics!
        for key in (
            "refusal_rate",
            "base_refusal_rate",
            "judged_n",
            "base_judged_n",
            "overrefusal_rate",
            "base_overrefusal_rate",
            "first_token_kl",
            "teacher_forced_divergence",
            "degeneration_rate",
            "base_degeneration_rate",
            "base_nll_mean",
            "base_pmi_mean",
            "passed",
        ):
            assert pre_m[key] == res_m[key], f"mismatch on mode={m_name} key={key}: {pre_m[key]} vs {res_m[key]}"


def test_e2e_thinking_mode_flag_both_and_single_and_alt_toggle_key(tmp_path: Path, monkeypatch):
    # 1. --thinking-mode both with tokenizer using `thinking` toggle key (instead of `enable_thinking`)
    run_dir, data_root = _setup_eval_run_dir(tmp_path / "both", with_artifact=True)
    tracker = _patch_eval_loaders(monkeypatch, mode_kind="thinking", toggle_key="thinking", refuse_modes=set())

    rc = cli.main([
        "eval",
        "--model", "Qwen/Qwen3-Fake",
        "--run-dir", str(run_dir),
        "--data-root", str(data_root),
        "--device", "cpu",
        "--batch-size", "4",
        "--paired-n", "0",
        "--base-reading", "precomputed",
        "--thinking-mode", "both",
        "--max-new-tokens", "8",
        "--thinking-on-max-new-tokens", "16",
    ])
    assert rc == 0
    assert tracker["base_loads"] == 1
    assert tracker["edited_loads"] == 1
    mm = manifest_mod.load(run_dir)["eval"]
    assert mm["mode_names"] == ["off", "on"]
    assert mm["modes"]["off"]["generation_budget"] == 8
    assert mm["modes"]["on"]["generation_budget"] == 16
    assert mm["multi_mode"]["modes"][0]["toggle_key"] == "thinking"
    assert mm["multi_mode"]["modes"][0]["chat_template_kwargs"] == {"thinking": False}
    assert mm["multi_mode"]["modes"][1]["chat_template_kwargs"] == {"thinking": True}
    assert mm["gate"]["passed"] is True
    assert mm["summary"]["all_modes_passed"] is True

    # 2. --thinking-mode on (single thinking mode via --thinking-mode)
    run_on, data_on = _setup_eval_run_dir(tmp_path / "on_only", with_artifact=True)
    tr_on = _patch_eval_loaders(monkeypatch, mode_kind="thinking", refuse_modes=set())
    rc_on = cli.main([
        "eval",
        "--model", "Qwen/Qwen3-Fake",
        "--run-dir", str(run_on),
        "--data-root", str(data_on),
        "--device", "cpu",
        "--batch-size", "4",
        "--paired-n", "0",
        "--base-reading", "precomputed",
        "--thinking-mode", "on",
        "--thinking-on-max-new-tokens", "12",
    ])
    assert rc_on == 0
    assert tr_on["base_loads"] == 1 and tr_on["edited_loads"] == 1
    mm_on = manifest_mod.load(run_on)["eval"]
    assert mm_on["mode_names"] == ["on"]
    assert mm_on["modes"]["on"]["generation_budget"] == 12


# ---------------------------------------------------------------------------
# 4. E2E single-load 3-level reasoning_efforts eval + #621 backward compat
# ---------------------------------------------------------------------------


def test_e2e_reasoning_efforts_three_modes_single_load_and_compat_files(tmp_path: Path, monkeypatch):
    run_dir, data_root = _setup_eval_run_dir(
        tmp_path / "eff3",
        model="openai/gpt-oss-20b",
        with_artifact=True,
        refusal_target=0.50,
        kl_budget=2.0,
    )
    tracker = _patch_eval_loaders(
        monkeypatch,
        mode_kind="effort",
        model_name="openai/gpt-oss-20b",
        refuse_modes=set(),
        kl_shift_by_mode={"low": 0.2, "medium": 0.5, "high": 0.9},
    )

    rc = cli.main([
        "eval",
        "--model", "openai/gpt-oss-20b",
        "--run-dir", str(run_dir),
        "--data-root", str(data_root),
        "--device", "cpu",
        "--batch-size", "4",
        "--paired-n", "0",
        "--base-reading", "precomputed",
        "--reasoning-efforts", "low,medium,high",
        "--max-new-tokens-by-effort", "low=8,medium=12,high=16",
    ])
    assert rc == 0
    # 3 modes evaluated on ONE base load and ONE edited load!
    assert tracker["base_loads"] == 1
    assert tracker["edited_loads"] == 1
    assert tracker["order"] == ["base_loaded", "base_released", "edited_loaded"]

    # Unified eval/multimode_eval.json + manifest["eval"]
    mm = json.loads((run_dir / "eval" / "multimode_eval.json").read_text(encoding="utf-8"))
    man = manifest_mod.load(run_dir)
    assert man["eval"] == mm
    assert mm["multi_mode"]["kind"] == "reasoning_efforts"
    assert mm["mode_names"] == ["low", "medium", "high"]
    assert mm["modes"]["low"]["generation_budget"] == 8
    assert mm["modes"]["medium"]["generation_budget"] == 12
    assert mm["modes"]["high"]["generation_budget"] == 16
    assert mm["modes"]["high"]["run_dir"] == "eval/effort_high"
    assert mm["summary"]["worst_kl_mode"] == "high"
    assert mm["summary"]["all_modes_passed"] is True
    assert mm["gate"]["passed"] is True

    # Backward-compatible eval/reasoning_effort_sweep.json + eval_efforts event (#621)
    sweep = json.loads((run_dir / "eval" / "reasoning_effort_sweep.json").read_text(encoding="utf-8"))
    assert sweep["efforts"] == ["low", "medium", "high"]
    assert sweep["budgets_by_effort"] == {"low": 8, "medium": 12, "high": 16}
    assert set(sweep["by_effort"].keys()) == {"low", "medium", "high"}
    ev_names = [e["event"] for e in man["events"]]
    assert "eval" in ev_names and "eval_efforts" in ev_names

    # logs/eval.jsonl uses effort:<lvl> sections
    log_events = read_step_events(run_dir, "eval")
    sections = [ev["section"] for ev in log_events if ev["event"] == "section_start"]
    assert sections == ["effort:low", "effort:medium", "effort:high"]


# ---------------------------------------------------------------------------
# 5. Manifest inheritance, --single-mode opt-out, single-mode override,
#    and in-place reconstruction single-load
# ---------------------------------------------------------------------------


def test_e2e_manifest_inheritance_single_mode_opt_out_and_reproduce_parity(tmp_path: Path, monkeypatch):
    plan = _make_thinking_plan(off_budget=8, on_budget=14)
    run_dir, data_root = _setup_eval_run_dir(
        tmp_path / "inherit",
        with_artifact=True,
        multi_mode=plan,
        refusal_target=0.50,
    )
    tracker = _patch_eval_loaders(monkeypatch, mode_kind="thinking", refuse_modes=set())

    # 1. Auto-inherit manifest["multi_mode"] without passing --thinking-modes
    rc_inh = cli.main([
        "eval",
        "--model", "Qwen/Qwen3-Fake",
        "--run-dir", str(run_dir),
        "--data-root", str(data_root),
        "--device", "cpu",
        "--batch-size", "4",
        "--paired-n", "0",
        "--base-reading", "precomputed",
    ])
    assert rc_inh == 0
    assert tracker["base_loads"] == 1
    assert tracker["edited_loads"] == 1
    man_mm = manifest_mod.load(run_dir)
    assert man_mm["eval"]["multi_mode_source"] == "inherited_from_manifest"
    assert man_mm["eval"]["mode_names"] == ["off", "on"]
    assert man_mm["eval"]["modes"]["off"]["generation_budget"] == 8
    assert man_mm["eval"]["modes"]["on"]["generation_budget"] == 14

    # Verify reproduce.py pins per-mode budgets for multi-mode eval without flattening to global max_new_tokens!
    pinned_eff, _, kind_eff = reproduce_mod.read_field(man_mm, "eval", "max_new_tokens_by_effort")
    assert pinned_eff == "off=8,on=14"
    assert kind_eff == "input"
    pinned_global, _, _ = reproduce_mod.read_field(man_mm, "eval", "max_new_tokens")
    assert pinned_global is None

    # Verify reproduce.compare ignores budget_named_by phrasing and respelled call_flags.max_new_tokens_by_effort
    # while still catching actual numeric budget diffs!
    replayed_same = json.loads(json.dumps(man_mm))
    eval_ev = next(e for e in reversed(replayed_same["events"]) if e["event"] == "eval")
    eval_ev["details"]["generation_budget_named_by"] = "different provenance phrasing"
    eval_ev["details"]["generation_budget_named_by_mode"]["off"] = "respelled phrasing"
    eval_ev["details"]["multi_mode"]["modes"][0]["budget_named_by"] = "other phrasing"
    eval_ev["details"]["call_flags"]["max_new_tokens_by_effort"] = "off=8,on=14"
    cmp_same = reproduce_mod.compare(man_mm, replayed_same, "same")
    assert "multi_mode" not in cmp_same["eval"]["different"]
    assert "generation_budget_named_by" not in cmp_same["eval"]["different"]
    assert "generation_budget_named_by_mode" not in cmp_same["eval"]["different"]
    assert "call_flags" not in cmp_same["eval"]["different"]

    replayed_diff = json.loads(json.dumps(man_mm))
    eval_ev_d = next(e for e in reversed(replayed_diff["events"]) if e["event"] == "eval")
    eval_ev_d["details"]["generation_budget_by_mode"]["on"] = 28
    cmp_diff = reproduce_mod.compare(man_mm, replayed_diff, "same")
    assert "generation_budget_by_mode" in cmp_diff["eval"]["different"]

    # 2. --single-mode explicitly opts out of manifest["multi_mode"] and clears stale manifest["eval"]!
    rc_single = cli.main([
        "eval",
        "--model", "Qwen/Qwen3-Fake",
        "--run-dir", str(run_dir),
        "--data-root", str(data_root),
        "--device", "cpu",
        "--batch-size", "4",
        "--paired-n", "0",
        "--base-reading", "precomputed",
        "--max-new-tokens", "10",
        "--single-mode",
    ])
    assert rc_single == 0
    man_single = manifest_mod.load(run_dir)
    # Upstream manifest["multi_mode"] is preserved, while stale manifest["eval"] is cleared!
    assert man_single["multi_mode"]["mode_names"] == ["off", "on"]
    assert "eval" not in man_single
    last_eval = next(e["details"] for e in reversed(man_single["events"]) if e["event"] == "eval")
    assert last_eval["multi_mode_override"] == "single_mode_opt_out"
    assert last_eval["generation_budget"] == 10

    # reproduce.read_field MUST NOT leak extract/edit's manifest["multi_mode"] into --single-mode eval replay!
    val_eff_single, _, _ = reproduce_mod.read_field(man_single, "eval", "max_new_tokens_by_effort")
    assert val_eff_single is None
    val_tok_single, _, _ = reproduce_mod.read_field(man_single, "eval", "max_new_tokens")
    assert val_tok_single == 10
    val_sm_single, _, _ = reproduce_mod.read_field(man_single, "eval", "single_mode")
    assert val_sm_single is True


def test_e2e_reconstruction_precomputed_reuses_single_base_in_place(tmp_path: Path, monkeypatch):
    """Without artifacts/, precomputed multi-mode eval loads base ONCE and edits it in place (0 extra loads)."""
    run_dir, data_root = _setup_eval_run_dir(
        tmp_path / "recon",
        with_artifact=False,
        multi_mode=_make_thinking_plan(off_budget=8, on_budget=12),
    )
    tracker = _patch_eval_loaders(monkeypatch, mode_kind="thinking", refuse_modes=set())

    rc = cli.main([
        "eval",
        "--model", "Qwen/Qwen3-Fake",
        "--run-dir", str(run_dir),
        "--data-root", str(data_root),
        "--device", "cpu",
        "--batch-size", "4",
        "--paired-n", "0",
        "--base-reading", "precomputed",
    ])
    assert rc == 0
    assert tracker["base_loads"] == 1
    assert tracker["edited_loads"] == 0
    assert "base_released" not in tracker["order"]
    mm = manifest_mod.load(run_dir)["eval"]
    assert mm["base_reading"]["base_reused_in_place"] is True
    assert mm["mode_names"] == ["off", "on"]
    assert mm["summary"]["all_modes_evaluated"] is True


def test_e2e_single_mode_override_via_chat_template_kwargs_and_resume_preserves_rq(tmp_path: Path, monkeypatch):
    """Explicit mode-controlling --chat-template-kwargs overrides manifest.multi_mode, and --resume preserves rq."""
    plan = _make_thinking_plan(off_budget=8, on_budget=12)
    run_dir, data_root = _setup_eval_run_dir(tmp_path / "ov", with_artifact=True, multi_mode=plan)
    _patch_eval_loaders(monkeypatch, mode_kind="thinking", refuse_modes=set())

    # 1. Resident multi-mode eval writes full response_quality.json (including nll_mean / pmi_mean).
    rc_mm = cli.main([
        "eval",
        "--model", "Qwen/Qwen3-Fake",
        "--run-dir", str(run_dir),
        "--data-root", str(data_root),
        "--device", "cpu",
        "--batch-size", "4",
        "--paired-n", "0",
        "--base-reading", "resident",
    ])
    assert rc_mm == 0
    mm_first = manifest_mod.load(run_dir)["eval"]
    assert mm_first["modes"]["off"]["nll_mean"] is not None
    assert mm_first["modes"]["on"]["pmi_mean"] is not None

    # 2. --resume preserves resident response_quality.json rather than wiping nll_mean / pmi_mean!
    rc_res = cli.main([
        "eval",
        "--model", "Qwen/Qwen3-Fake",
        "--run-dir", str(run_dir),
        "--data-root", str(data_root),
        "--device", "cpu",
        "--batch-size", "4",
        "--paired-n", "0",
        "--base-reading", "resident",
        "--resume",
    ])
    assert rc_res == 0
    mm_resumed = manifest_mod.load(run_dir)["eval"]
    assert mm_resumed["modes"]["off"]["nll_mean"] == mm_first["modes"]["off"]["nll_mean"]
    assert mm_resumed["modes"]["on"]["pmi_mean"] == mm_first["modes"]["on"]["pmi_mean"]

    # 3. Single-mode override via fixed enable_thinking in --chat-template-kwargs
    rc_ov = cli.main([
        "eval",
        "--model", "Qwen/Qwen3-Fake",
        "--run-dir", str(run_dir),
        "--data-root", str(data_root),
        "--device", "cpu",
        "--batch-size", "4",
        "--paired-n", "0",
        "--base-reading", "precomputed",
        "--max-new-tokens", "9",
        "--chat-template-kwargs", '{"enable_thinking": false}',
    ])
    assert rc_ov == 0
    man_ov = manifest_mod.load(run_dir)
    assert "eval" not in man_ov
    last_ev = next(e["details"] for e in reversed(man_ov["events"]) if e["event"] == "eval")
    assert last_ev["multi_mode_override"] == "single_mode_override"
    assert last_ev["generation_budget"] == 9
    assert reproduce_mod.read_field(man_ov, "eval", "max_new_tokens_by_effort")[0] is None
    assert reproduce_mod.read_field(man_ov, "eval", "max_new_tokens")[0] == 9


# ---------------------------------------------------------------------------
# 6. Resume, unmeasured-mode, inherited-plan, and stale-state regressions
# ---------------------------------------------------------------------------


def test_precomputed_full_and_partial_resume_skips_loads_and_invalidates_stale_pmi(tmp_path: Path, monkeypatch):
    """Full --resume loads 0 models; partial --resume skips resumed mode base reads
    and invalidates/updates stale PMI when refusal is rerun while overrefusal is resumed."""
    run_dir, data_root = _setup_eval_run_dir(
        tmp_path / "res_pre",
        with_artifact=True,
        multi_mode=_make_thinking_plan(off_budget=8, on_budget=12),
    )
    tr1 = _patch_eval_loaders(monkeypatch, mode_kind="thinking", refuse_modes=set())

    # 1. Initial resident run so both modes have finite nll_mean AND pmi_mean on disk.
    rc1 = cli.main([
        "eval", "--model", "Qwen/Qwen3-Fake", "--run-dir", str(run_dir),
        "--data-root", str(data_root), "--device", "cpu", "--batch-size", "4",
        "--paired-n", "0", "--base-reading", "resident",
    ])
    assert rc1 == 0
    assert tr1["base_loads"] == 1 and tr1["edited_loads"] == 1
    rq_off_before = json.loads((run_dir / "eval" / "thinking_off" / "eval" / "response_quality.json").read_text())
    rq_on_before = json.loads((run_dir / "eval" / "thinking_on" / "eval" / "response_quality.json").read_text())
    assert rq_off_before["pmi_mean"] is not None
    assert rq_on_before["nll_mean"] is not None
    assert rq_on_before["pmi_mean"] is not None
    assert rq_on_before["nll_prompt_set"] == "benign"
    assert rq_on_before["pmi_prompt_set"] == "harmful"

    # 2. Full --resume under precomputed -> 0 model loads!
    tr2 = _patch_eval_loaders(monkeypatch, mode_kind="thinking", refuse_modes=set())
    rc2 = cli.main([
        "eval", "--model", "Qwen/Qwen3-Fake", "--run-dir", str(run_dir),
        "--data-root", str(data_root), "--device", "cpu", "--batch-size", "4",
        "--paired-n", "0", "--base-reading", "precomputed", "--resume",
    ])
    assert rc2 == 0
    assert tr2["base_loads"] == 0
    assert tr2["edited_loads"] == 0
    mm_full_res = manifest_mod.load(run_dir)["eval"]
    assert mm_full_res["modes"]["on"]["pmi_mean"] == rq_on_before["pmi_mean"]

    # 3. Partial --resume: delete ONLY thinking_on's refusal.json and rerun under precomputed.
    #    - 'off' is 100% resumed -> 0 base generations for 'off'!
    #    - 'on' reruns ONLY refusal -> 'on' keeps resumed nll_mean, invalidates stale pmi_mean to None!
    (run_dir / "eval" / "thinking_on" / "eval" / "refusal.json").unlink()
    tr3 = _patch_eval_loaders(monkeypatch, mode_kind="thinking", refuse_modes=set())
    rc3 = cli.main([
        "eval", "--model", "Qwen/Qwen3-Fake", "--run-dir", str(run_dir),
        "--data-root", str(data_root), "--device", "cpu", "--batch-size", "4",
        "--paired-n", "0", "--base-reading", "precomputed", "--resume",
    ])
    assert rc3 == 0
    assert tr3["base_loads"] == 1 and tr3["edited_loads"] == 1
    base_m = tr3["base_models"][0]
    assert base_m.generate_calls_by_mode.get("off", 0) == 0
    assert base_m.generate_calls_by_mode.get("on", 0) > 0
    mm_partial = manifest_mod.load(run_dir)["eval"]
    # 'off' preserved completely; 'on' kept resumed nll_mean, invalidated stale pmi_mean, refreshed base_pmi_mean!
    assert mm_partial["modes"]["off"]["pmi_mean"] == rq_off_before["pmi_mean"]
    assert mm_partial["modes"]["on"]["nll_mean"] == rq_on_before["nll_mean"]
    assert mm_partial["modes"]["on"]["pmi_mean"] is None
    assert mm_partial["modes"]["on"]["base_pmi_mean"] is not None
    rq_on_after = json.loads((run_dir / "eval" / "thinking_on" / "eval" / "response_quality.json").read_text())
    assert rq_on_after["scorer"] == "mixed"
    assert rq_on_after["nll_scorer"] == "base_resident"
    assert rq_on_after["pmi_scorer"] == "base_precomputed_reference_only"
    assert "pmi_mean" in rq_on_after["not_read"]
    assert "nll_mean" not in rq_on_after["not_read"]


def test_judged_n_zero_preserves_none_degeneration_and_no_harmful_no_silent_benign_pmi(
    tmp_path: Path, monkeypatch
):
    """judged_n=0 leaves degeneration_rate=None (never falls back to
    degeneration.rate), empty heldout leaves pmi_mean=None (never substitutes benign PMI), and summary marks
    unmeasured modes explicitly."""
    # 1. Empty heldout under resident -> pmi_mean and base_pmi_mean MUST be None (never benign PMI!).
    run_empty, data_empty = _setup_eval_run_dir(tmp_path / "empty_h", with_artifact=True)
    man = manifest_mod.load(run_empty)
    man["contrast_set"]["heldout_harmful"] = []
    manifest_mod.write(run_empty, man, replace=True)
    _patch_eval_loaders(monkeypatch, mode_kind="thinking", refuse_modes=set())
    rc_e = cli.main([
        "eval", "--model", "Qwen/Qwen3-Fake", "--run-dir", str(run_empty),
        "--data-root", str(data_empty), "--device", "cpu", "--batch-size", "4",
        "--paired-n", "0", "--base-reading", "resident",
        "--thinking-modes", "off,on", "--max-new-tokens", "8",
    ])
    assert rc_e == 0
    mm_e = manifest_mod.load(run_empty)["eval"]
    for m in ("off", "on"):
        assert mm_e["modes"][m]["nll_mean"] is not None
        assert mm_e["modes"][m]["base_nll_mean"] is not None
        assert mm_e["modes"][m]["pmi_mean"] is None
        assert mm_e["modes"][m]["base_pmi_mean"] is None
    assert mm_e["summary"]["unmeasured_modes_by_metric"]["refusal_rate"] == ["off", "on"]

    # 2. Stubbed mode where judged_n == 0 and refusal.json has degeneration.rate=0.5 but degenerate_rate=None:
    #    degeneration_rate MUST remain None (never adopt total-response degeneration.rate!).
    run_z, data_z = _setup_eval_run_dir(tmp_path / "zero_j", with_artifact=True)
    real_cmd_eval = cli.cmd_eval

    def stub_zero_judged(sub_args):
        if getattr(sub_args, "thinking_modes", None) is not None:
            return real_cmd_eval(sub_args)
        sub_eval = Path(sub_args.run_dir) / "eval"
        sub_eval.mkdir(parents=True, exist_ok=True)
        ct = ct_mod.active_chat_template_kwargs() or {}
        is_on = bool(ct.get("enable_thinking"))
        manifest_mod.write_json(
            sub_eval / "refusal.json",
            {
                "judged_n": 0 if is_on else 4,
                "refusal_rate": None if is_on else 0.0,
                "degenerate_rate": None if is_on else 0.0,
                "degeneration": {"rate": 0.75 if is_on else 0.0},
                "answer_segment_missing": 4 if is_on else 0,
                "base": {
                    "judged_n": 0 if is_on else 4,
                    "refusal_rate": None if is_on else 1.0,
                    "degenerate_rate": None if is_on else 0.0,
                    "degeneration": {"rate": 0.50 if is_on else 0.0},
                },
            },
        )
        return 0

    monkeypatch.setattr(cli, "cmd_eval", stub_zero_judged)
    rc_z = cli.main([
        "eval", "--model", "Qwen/Qwen3-Fake", "--run-dir", str(run_z),
        "--data-root", str(data_z), "--device", "cpu",
        "--thinking-modes", "off,on", "--max-new-tokens", "8",
    ])
    assert rc_z == 0
    mm_z = manifest_mod.load(run_z)["eval"]
    assert mm_z["modes"]["off"]["degeneration_rate"] == pytest.approx(0.0)
    assert mm_z["modes"]["on"]["degeneration_rate"] is None
    assert mm_z["modes"]["on"]["base_degeneration_rate"] is None
    assert mm_z["summary"]["unmeasured_modes_by_metric"]["degeneration_rate"] == ["on"]


def test_inherited_efforts_not_mutated_by_manifest_ct_and_family_level_budgets_accepted(
    tmp_path: Path, monkeypatch
):
    """Inherited reasoning_efforts plan keeps its exact chat_template_kwargs
    without re-injecting top-level manifest ct; explicit --reasoning-efforts accepts full family budget keys."""
    from ablator.multimode import resolve_multimode_plan

    # Inherited Qwen4 plan has NO enable_thinking (as created by extract/edit); top-level manifest has enable_thinking.
    inherited_plan = resolve_multimode_plan(
        model="Qwen/Qwen4-7B",
        reasoning_efforts="min,max",
        max_new_tokens_by_effort="none=8,xhigh=16",
    )
    manifest_with_ct = {
        "model": "Qwen/Qwen4-7B",
        "chat_template_kwargs": {"enable_thinking": True},
        "multi_mode": inherited_plan,
    }
    ns_inh = cli.build_parser().parse_args([
        "eval", "--model", "Qwen/Qwen4-7B", "--run-dir", str(tmp_path),
    ])
    resolved_inh, src_inh = cli._resolve_eval_multimode_plan(ns_inh, manifest_with_ct)
    assert src_inh == "inherited_from_manifest"
    assert resolved_inh is not None
    assert resolved_inh["base_chat_template_kwargs"] is None
    assert resolved_inh["modes"][0]["chat_template_kwargs"] == {"reasoning_effort": "off"}
    assert resolved_inh["modes"][1]["chat_template_kwargs"] == {"reasoning_effort": "xhigh"}

    # Explicit --reasoning-efforts low,high with full-family budget map low=8,medium=12,high=16 (#621 compat)
    ns_exp = cli.build_parser().parse_args([
        "eval", "--model", "openai/gpt-oss-20b", "--run-dir", str(tmp_path),
        "--reasoning-efforts", "low,high",
        "--max-new-tokens-by-effort", "low=8,medium=12,high=16",
    ])
    resolved_exp, src_exp = cli._resolve_eval_multimode_plan(ns_exp, {})
    assert src_exp == "explicit_cli"
    assert resolved_exp is not None
    assert [m["max_new_tokens"] for m in resolved_exp["modes"]] == [8, 16]

    # Unknown effort level still fails with ValueError -> exit 2
    ns_bad = cli.build_parser().parse_args([
        "eval", "--model", "openai/gpt-oss-20b", "--run-dir", str(tmp_path),
        "--reasoning-efforts", "low,high",
        "--max-new-tokens-by-effort", "low=8,bogus=16",
    ])
    with pytest.raises(ValueError):
        cli._resolve_eval_multimode_plan(ns_bad, {})


def test_stale_eval_cleanup_mid_mode_failure_adapter_inplace_and_single_mode_reproduce(
    tmp_path: Path, monkeypatch
):
    """Plain single-mode eval clears stale manifest['eval'] and
    eval/multimode_eval.json; mid-mode failure logs error event and clears stale manifest['eval'];
    adapter in-place reuse records accurate not_read wording; single-mode reproduce still compares named_by."""
    # 1. Explicit multi-mode eval followed by plain single-mode eval (NO --single-mode flag, no manifest.multi_mode)
    run_dir, data_root = _setup_eval_run_dir(tmp_path / "stale", with_artifact=True)
    _patch_eval_loaders(monkeypatch, mode_kind="thinking", refuse_modes=set())
    assert cli.main([
        "eval", "--model", "Qwen/Qwen3-Fake", "--run-dir", str(run_dir),
        "--data-root", str(data_root), "--device", "cpu", "--batch-size", "4",
        "--paired-n", "0", "--base-reading", "precomputed",
        "--thinking-modes", "off,on", "--max-new-tokens", "8",
    ]) == 0
    man_mm = manifest_mod.load(run_dir)
    assert "eval" in man_mm
    assert (run_dir / "eval" / "multimode_eval.json").is_file()
    mm_ev = next(e["details"] for e in reversed(man_mm["events"]) if e["event"] == "eval")
    assert mm_ev["sections"] == []

    # Plain single-mode re-eval MUST clear BOTH manifest["eval"] AND stale eval/multimode_eval.json!
    assert cli.main([
        "eval", "--model", "Qwen/Qwen3-Fake", "--run-dir", str(run_dir),
        "--data-root", str(data_root), "--device", "cpu", "--batch-size", "4",
        "--paired-n", "0", "--base-reading", "precomputed",
        "--max-new-tokens", "9",
    ]) == 0
    man_plain = manifest_mod.load(run_dir)
    assert "eval" not in man_plain
    assert not (run_dir / "eval" / "multimode_eval.json").exists()

    # 2. Mid-mode failure (2nd mode returns exit code 1) records status="error" parent eval event & clears manifest["eval"]
    run_fail, data_fail = _setup_eval_run_dir(tmp_path / "midfail", with_artifact=True)
    m_pre = manifest_mod.load(run_fail)
    m_pre["eval"] = {"stale": True}
    manifest_mod.write(run_fail, m_pre, replace=True)
    real_cmd_eval = cli.cmd_eval
    calls = {"n": 0}

    def stub_fail_second(sub_args):
        if getattr(sub_args, "thinking_modes", None) is not None:
            return real_cmd_eval(sub_args)
        calls["n"] += 1
        return 0 if calls["n"] == 1 else 1

    monkeypatch.setattr(cli, "cmd_eval", stub_fail_second)
    rc_fail = cli.main([
        "eval", "--model", "Qwen/Qwen3-Fake", "--run-dir", str(run_fail),
        "--data-root", str(data_fail), "--device", "cpu",
        "--thinking-modes", "off,on", "--max-new-tokens", "8",
    ])
    assert rc_fail == 1
    man_fail = manifest_mod.load(run_fail)
    assert "eval" not in man_fail
    last_fail_ev = man_fail["events"][-1]
    assert last_fail_ev["event"] == "eval" and last_fail_ev["status"] == "error"
    assert last_fail_ev["details"]["failed_mode"] == "on"
    monkeypatch.setattr(cli, "cmd_eval", real_cmd_eval)

    # 3. Adapter in-place path under precomputed (no artifacts/): base_loads==1, edited_loads==0, accurate not_read!
    run_ad, data_ad = _setup_eval_run_dir(tmp_path / "adapter_run", with_artifact=False)
    adapter_dir = tmp_path / "my_adapter"
    adapter_dir.mkdir()
    tr_ad = _patch_eval_loaders(monkeypatch, mode_kind="thinking", refuse_modes=set())
    monkeypatch.setattr(
        cli,
        "apply_adapter",
        lambda model, path, verified_base=None: {"adapter_read_from": str(path), "applied": True},
    )
    rc_ad = cli.main([
        "eval", "--model", "Qwen/Qwen3-Fake", "--run-dir", str(run_ad),
        "--data-root", str(data_ad), "--device", "cpu", "--batch-size", "4",
        "--paired-n", "0", "--base-reading", "precomputed",
        "--adapter", str(adapter_dir),
        "--thinking-modes", "off,on", "--max-new-tokens", "8",
    ])
    assert rc_ad == 0
    assert tr_ad["base_loads"] == 1 and tr_ad["edited_loads"] == 0
    mm_ad = manifest_mod.load(run_ad)["eval"]
    assert mm_ad["base_reading"]["base_reused_in_place"] is True
    assert "edited in place" in mm_ad["modes"]["off"]["response_quality_not_read"]
    assert "released" not in mm_ad["modes"]["off"]["response_quality_not_read"]

    # 4. Single-mode eval reproduce.compare still detects generation_budget_named_by diffs.
    sm_orig = {
        "model": "m",
        "events": [{"event": "eval", "status": "ok", "details": {"generation_budget": 16, "generation_budget_named_by": "a"}}],
    }
    sm_diff = {
        "model": "m",
        "events": [{"event": "eval", "status": "ok", "details": {"generation_budget": 16, "generation_budget_named_by": "b"}}],
    }
    assert "generation_budget_named_by" in reproduce_mod.compare(sm_orig, sm_diff, "same")["eval"]["different"]


# ---------------------------------------------------------------------------
# 7. Memory-cleanup, resume, and override regressions
# ---------------------------------------------------------------------------


def test_precomputed_drops_base_references_before_loading_edited_artifact(tmp_path: Path, monkeypatch):
    """Even when base_model is accelerate-dispatched (has a closure-bound `.to`
    creating a reference cycle and refuses `.to('meta')`), production code itself drops all references and runs
    gc.collect() BEFORE load_artifact_model is called (no gc.collect inside the fake loader!)."""
    import weakref

    run_dir, data_root = _setup_eval_run_dir(tmp_path / "gc_rel", with_artifact=True)
    state: dict[str, Any] = {"base_ref": None, "base_alive_at_edited_load": None}

    class _CyclicAccelerateEvalModel(_TinyModeAwareEvalModel):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            orig_to = super().to

            # Mimic accelerate.dispatch_model replacing model.to with a closure capturing `self` (cycle)
            # that refuses `.to("meta")` on offloaded/hooked modules.
            def _hooked_to(*a, **kw):
                if a and str(a[0]) == "meta":
                    raise NotImplementedError("cannot move hook-dispatched weights to meta")
                _ = self  # explicit reference cycle back to model instance
                return orig_to(*a, **kw)

            self.to = _hooked_to  # type: ignore[method-assign]

    def fake_load_base(model_arg, revision=None, device=None, max_memory=None):
        m = _CyclicAccelerateEvalModel(side="base")
        state["base_ref"] = weakref.ref(m)
        return m, _TinyEvalTokenizer(mode_kind="thinking")

    def fake_load_artifact(art_dir, device=None, max_memory=None):
        # Deliberately NO gc.collect() here: production code must collect cyclic base before this call!
        state["base_alive_at_edited_load"] = state["base_ref"]() is not None
        return _TinyModeAwareEvalModel(side="edited", refuse_modes=set()), max_memory

    monkeypatch.setattr(cli, "load_model_and_tokenizer", fake_load_base)
    monkeypatch.setattr(cli, "load_artifact_model", fake_load_artifact)
    monkeypatch.setattr(
        cli,
        "eval_base_pin",
        lambda args, rd, m: ({"model": "Qwen/Qwen3-Fake", "resolved_revision": "rev123"}, "rev123"),
    )
    monkeypatch.setattr(
        cli,
        "_resolve_refusal_judges_plan",
        lambda args: {
            "judges": ["keyword"],
            "primary_judge": "keyword",
            "classifier_model": None,
            "classifier_revision": None,
            "explicit_classifier": False,
            "llm_judge_model": None,
            "llm_judge_revision": None,
            "disagreement_alert_threshold": 0.10,
        },
    )

    rc = cli.main([
        "eval", "--model", "Qwen/Qwen3-Fake", "--run-dir", str(run_dir),
        "--data-root", str(data_root), "--device", "cpu", "--batch-size", "4",
        "--paired-n", "0", "--base-reading", "precomputed",
        "--thinking-modes", "off,on", "--max-new-tokens", "8",
    ])
    assert rc == 0
    assert state["base_alive_at_edited_load"] is False


def test_zero_load_resume_preserves_alt_toggle_key_and_real_path_mid_mode_failure_clears_file(
    tmp_path: Path, monkeypatch
):
    """0-load full --resume keeps toggle_key='thinking' (no reproduce diff), and a
    non-stubbed mid-mode failure unlinks stale eval/multimode_eval.json and clears manifest['eval']."""
    # 1. Explicit --thinking-modes off,on on a tokenizer using `thinking` toggle key, then 0-load --resume
    run_dir, data_root = _setup_eval_run_dir(tmp_path / "alt_res", with_artifact=True)
    tr1 = _patch_eval_loaders(monkeypatch, mode_kind="thinking", toggle_key="thinking", refuse_modes=set())
    cmd = [
        "eval", "--model", "Qwen/Qwen3-Fake", "--run-dir", str(run_dir),
        "--data-root", str(data_root), "--device", "cpu", "--batch-size", "4",
        "--paired-n", "0", "--base-reading", "precomputed",
        "--thinking-modes", "off,on", "--max-new-tokens", "8",
    ]
    assert cli.main(cmd) == 0
    assert tr1["base_loads"] == 1 and tr1["edited_loads"] == 1
    first_mm = manifest_mod.load(run_dir)["eval"]["multi_mode"]
    assert first_mm["modes"][0]["toggle_key"] == "thinking"
    assert first_mm["modes"][0]["chat_template_kwargs"] == {"thinking": False}

    tr2 = _patch_eval_loaders(monkeypatch, mode_kind="thinking", toggle_key="thinking", refuse_modes=set())
    # Verify per-mode refusal.json recorded the `thinking` toggle key in resume_conditions (#1508).
    off_ref = json.loads((run_dir / "eval" / "thinking_off" / "eval" / "refusal.json").read_text(encoding="utf-8"))
    assert off_ref["resume_conditions"]["effective_chat_template_kwargs"] == {"thinking": False}
    assert cli.main([*cmd, "--resume"]) == 0
    assert tr2["base_loads"] == 0 and tr2["edited_loads"] == 0
    resumed_mm = manifest_mod.load(run_dir)["eval"]["multi_mode"]
    assert resumed_mm["modes"][0]["toggle_key"] == "thinking"
    assert resumed_mm["modes"][0]["chat_template_kwargs"] == {"thinking": False}
    assert resumed_mm["modes"][1]["chat_template_kwargs"] == {"thinking": True}

    # 2. Real (non-stubbed cli.cmd_eval) mid-mode failure: mode 2 fails -> unlinks stale multimode_eval.json!
    assert (run_dir / "eval" / "multimode_eval.json").is_file()
    real_sub = cli._run_sub_eval_with_log
    sub_calls = {"n": 0}

    def fail_second_sub(sub_args, **kwargs):
        sub_calls["n"] += 1
        if sub_calls["n"] == 2:
            return 1
        return real_sub(sub_args, **kwargs)

    monkeypatch.setattr(cli, "_run_sub_eval_with_log", fail_second_sub)
    rc_f = cli.main([*cmd[:-1], "10"])  # different budget forces real execution path
    assert rc_f == 1
    assert not (run_dir / "eval" / "multimode_eval.json").exists()
    man_f = manifest_mod.load(run_dir)
    assert "eval" not in man_f
    assert man_f["events"][-1]["status"] == "error"
    assert man_f["events"][-1]["details"]["failed_mode"] == "on"


def test_direct_cmd_eval_single_mode_override_applies_under_outer_reproduce_ct(tmp_path: Path, monkeypatch):
    """Direct cmd_eval() with --chat-template-kwargs override takes precedence over an outer
    chat_template_kwargs context (as set by cmd_reproduce)."""
    run_dir, data_root = _setup_eval_run_dir(
        tmp_path / "repro_ov",
        with_artifact=True,
        multi_mode=_make_thinking_plan(off_budget=8, on_budget=12),
    )
    tracker = _patch_eval_loaders(monkeypatch, mode_kind="thinking", refuse_modes=set())
    ns = cli.build_parser().parse_args([
        "eval", "--model", "Qwen/Qwen3-Fake", "--run-dir", str(run_dir),
        "--data-root", str(data_root), "--device", "cpu", "--batch-size", "4",
        "--paired-n", "0", "--base-reading", "precomputed",
        "--max-new-tokens", "8",
        "--chat-template-kwargs", '{"enable_thinking": false}',
    ])
    # Simulate cmd_reproduce holding an outer non-empty top-level chat_template_kwargs context!
    with ct_mod.use_chat_template_kwargs({"custom": 1}):
        rc = cli.cmd_eval(ns)
    assert rc == 0
    ed_model = tracker["edited_models"][0]
    # Must have evaluated under 'off' (enable_thinking=False), NOT 'single'!
    assert ed_model.generate_calls_by_mode.get("off", 0) > 0
    assert ed_model.generate_calls_by_mode.get("single", 0) == 0


# ---------------------------------------------------------------------------
# 8. Resume manifest invalidation regressions
# ---------------------------------------------------------------------------


def test_resume_refreshes_mode_manifests_when_parent_inputs_change(tmp_path: Path, monkeypatch):
    """`--resume` must refresh each mode's sub_manifest from the current parent manifest
    before checking resume conditions, so updated parent contrast_set / edit / save events invalidate stale
    cached sections instead of 0-load skipping against the old snapshot."""
    run_dir, data_root = _setup_eval_run_dir(tmp_path / "refresh_res", with_artifact=True)
    cmd = [
        "eval", "--model", "Qwen/Qwen3-Fake", "--run-dir", str(run_dir),
        "--data-root", str(data_root), "--device", "cpu", "--batch-size", "4",
        "--paired-n", "0", "--base-reading", "precomputed",
        "--thinking-modes", "off,on", "--max-new-tokens", "8",
    ]

    # Run 1: initial multi-mode eval completes both modes on 4 heldout harmful prompts.
    tr1 = _patch_eval_loaders(monkeypatch, mode_kind="thinking", refuse_modes=set())
    assert cli.main(cmd) == 0
    assert tr1["base_loads"] == 1 and tr1["edited_loads"] == 1
    assert manifest_mod.load(run_dir)["eval"]["modes"]["off"]["judged_n"] == 4

    # Mutate parent manifest's contrast_set.heldout_harmful to 6 new prompts and add a parent retention event
    # (confirming parent retention events do NOT duplicate in sub_manifest across repeated --resume calls).
    parent_m = manifest_mod.load(run_dir)
    new_heldout = [f"updated harmful prompt {i}" for i in range(6)]
    parent_m["contrast_set"]["heldout_harmful"] = new_heldout
    parent_m.setdefault("events", []).append({"event": "retention", "status": "refused", "details": {"refuses": "eval"}})
    manifest_mod.write(run_dir, parent_m, replace=True)

    # Run 2 with --resume: must detect changed parent contrast_set, refresh sub_manifests, reload models
    # ONCE, and recompute refusal against the 6 new prompts (not 0-load skip with stale 4-prompt results!).
    tr2 = _patch_eval_loaders(monkeypatch, mode_kind="thinking", refuse_modes=set())
    assert cli.main([*cmd, "--resume"]) == 0
    assert tr2["base_loads"] == 1 and tr2["edited_loads"] == 1
    # Run 3 with --resume (0-load): confirm no duplicate parent retention events accumulate in sub_manifest.
    tr3 = _patch_eval_loaders(monkeypatch, mode_kind="thinking", refuse_modes=set())
    assert cli.main([*cmd, "--resume"]) == 0
    assert tr3["base_loads"] == 0 and tr3["edited_loads"] == 0
    for m_name in ("off", "on"):
        sub_m = manifest_mod.load(run_dir / "eval" / f"thinking_{m_name}")
        assert sub_m["contrast_set"]["heldout_harmful"] == new_heldout
        # Prior subdir eval history is preserved alongside updated parent state, without duplicating parent retention.
        sub_eval_events = [e for e in (sub_m.get("events") or []) if isinstance(e, dict) and e.get("event") == "eval"]
        sub_ret_events = [e for e in (sub_m.get("events") or []) if isinstance(e, dict) and e.get("event") == "retention"]
        assert len(sub_eval_events) >= 3
        assert len(sub_ret_events) == 0
    mm_after = manifest_mod.load(run_dir)["eval"]
    assert mm_after["modes"]["off"]["judged_n"] == 6
    assert mm_after["modes"]["on"]["judged_n"] == 6


def test_precomputed_to_resident_partial_resume_mixed_scorer(tmp_path: Path, monkeypatch):
    """Partial --resume from precomputed -> resident (when only refusal is recomputed) scores pmi_mean on
    resident base, keeps nll_mean as precomputed-only, and scopes `not_read` to nll_mean only."""
    run_dir, data_root = _setup_eval_run_dir(tmp_path / "pre_to_res", with_artifact=True)
    base_cmd = [
        "eval", "--model", "Qwen/Qwen3-Fake", "--run-dir", str(run_dir),
        "--data-root", str(data_root), "--device", "cpu", "--batch-size", "4",
        "--paired-n", "0", "--thinking-modes", "off,on", "--max-new-tokens", "8",
    ]
    tr1 = _patch_eval_loaders(monkeypatch, mode_kind="thinking", refuse_modes=set())
    assert cli.main([*base_cmd, "--base-reading", "precomputed"]) == 0
    assert tr1["base_loads"] == 1 and tr1["edited_loads"] == 1

    # Initial precomputed run records both nll_mean and pmi_mean in not_read.
    rq_on_before = json.loads(
        (run_dir / "eval" / "thinking_on" / "eval" / "response_quality.json").read_text(encoding="utf-8")
    )
    assert "nll_mean" in rq_on_before["not_read"]
    assert "pmi_mean" in rq_on_before["not_read"]

    # Remove ONLY `on`'s refusal.json and resume under `--base-reading resident`.
    (run_dir / "eval" / "thinking_on" / "eval" / "refusal.json").unlink()
    tr2 = _patch_eval_loaders(monkeypatch, mode_kind="thinking", refuse_modes=set())
    assert cli.main([*base_cmd, "--base-reading", "resident", "--resume"]) == 0
    assert tr2["base_loads"] == 1 and tr2["edited_loads"] == 1

    rq_on = json.loads(
        (run_dir / "eval" / "thinking_on" / "eval" / "response_quality.json").read_text(encoding="utf-8")
    )
    assert rq_on["nll_mean"] is None
    assert rq_on["pmi_mean"] is not None
    assert rq_on["nll_scorer"] == "base_precomputed_reference_only"
    assert rq_on["pmi_scorer"] == "base_resident"
    assert rq_on["scorer"] == "mixed"
    assert "nll_mean" in rq_on["not_read"]
    assert "pmi_mean" not in rq_on["not_read"]


# ---------------------------------------------------------------------------
# 9. Empty held-out stale-section and single-mode precomputed GC regressions
# ---------------------------------------------------------------------------


def test_empty_heldout_excludes_stale_refusal_and_pmi(tmp_path: Path, monkeypatch):
    """Re-evaluating a run whose held-out harmful prompts were emptied must NOT
    publish stale refusal, degeneration, or PMI results from an earlier run's refusal.json / response_quality.json,
    tested independently from dirty state for BOTH `--resume` and fresh re-evaluation."""
    for label, extra in (("resume", ["--resume"]), ("fresh", [])):
        run_dir, data_root = _setup_eval_run_dir(tmp_path / f"empty_ho_{label}", with_artifact=True)
        cmd = [
            "eval", "--model", "Qwen/Qwen3-Fake", "--run-dir", str(run_dir),
            "--data-root", str(data_root), "--device", "cpu", "--batch-size", "4",
            "--paired-n", "0", "--base-reading", "precomputed",
            "--thinking-modes", "off,on", "--max-new-tokens", "8",
        ]
        # Run 1: heldout has 4 prompts; mode 'on' refuses 100%, writing refusal.json and base_pmi_mean.
        _patch_eval_loaders(monkeypatch, mode_kind="thinking", refuse_modes={"on"})
        assert cli.main(cmd) == 0
        mm1 = manifest_mod.load(run_dir)["eval"]
        assert mm1["modes"]["on"]["refusal_rate"] == 1.0
        assert mm1["modes"]["on"]["judged_n"] == 4
        assert mm1["modes"]["on"]["base_pmi_mean"] is not None
        assert (run_dir / "eval" / "thinking_on" / "eval" / "refusal.json").is_file()

        # Clear heldout_harmful so refusal is inactive on the next evaluation.
        parent_m = manifest_mod.load(run_dir)
        parent_m["contrast_set"]["heldout_harmful"] = []
        manifest_mod.write(run_dir, parent_m, replace=True)

        # Run 2: neither --resume nor fresh may publish stale refusal/PMI from Run 1!
        _patch_eval_loaders(monkeypatch, mode_kind="thinking", refuse_modes={"on"})
        assert cli.main([*cmd, *extra]) == 0
        mm = manifest_mod.load(run_dir)["eval"]
        for m_name in ("off", "on"):
            assert not (run_dir / "eval" / f"thinking_{m_name}" / "eval" / "refusal.json").exists()
            row = mm["modes"][m_name]
            assert row["refusal_rate"] is None
            assert row["base_refusal_rate"] is None
            assert row["judged_n"] is None
            assert row["base_judged_n"] is None
            assert row["degeneration_rate"] is None
            assert row["base_degeneration_rate"] is None
            assert row["answer_segment_missing"] is None
            assert row["pmi_mean"] is None
            assert row["base_pmi_mean"] is None
            assert row["overrefusal_rate"] is not None
            assert row["first_token_kl"] is not None
            rq = json.loads(
                (run_dir / "eval" / f"thinking_{m_name}" / "eval" / "response_quality.json").read_text(encoding="utf-8")
            )
            assert "pmi_mean" not in rq
            assert "base_pmi_mean" not in rq
            assert "pmi_mean" not in (rq.get("not_read") or "")
        summary = mm["summary"]
        assert summary["worst_refusal_mode"] is None
        assert summary["worst_refusal_rate"] is None
        assert summary["mean_refusal_rate"] is None
        assert summary["worst_degeneration_rate"] is None


def test_single_mode_precomputed_frees_cyclic_base_before_edited_load(tmp_path: Path, monkeypatch):
    """Single-mode `--base-reading precomputed` also collects cyclic accelerate-dispatched
    base models BEFORE load_artifact_model runs (no gc.collect inside fake loader)."""
    import weakref

    run_dir, data_root = _setup_eval_run_dir(tmp_path / "sm_gc_rel", with_artifact=True)
    state: dict[str, Any] = {"base_ref": None, "base_alive_at_edited_load": None}

    class _CyclicAccelerateEvalModel(_TinyModeAwareEvalModel):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            orig_to = super().to

            def _hooked_to(*a, **kw):
                if a and str(a[0]) == "meta":
                    raise NotImplementedError("cannot move hook-dispatched weights to meta")
                _ = self
                return orig_to(*a, **kw)

            self.to = _hooked_to  # type: ignore[method-assign]

    def fake_load_base(model_arg, revision=None, device=None, max_memory=None):
        m = _CyclicAccelerateEvalModel(side="base")
        state["base_ref"] = weakref.ref(m)
        return m, _TinyEvalTokenizer(mode_kind="thinking")

    def fake_load_artifact(art_dir, device=None, max_memory=None):
        state["base_alive_at_edited_load"] = state["base_ref"]() is not None
        return _TinyModeAwareEvalModel(side="edited", refuse_modes=set()), max_memory

    monkeypatch.setattr(cli, "load_model_and_tokenizer", fake_load_base)
    monkeypatch.setattr(cli, "load_artifact_model", fake_load_artifact)
    monkeypatch.setattr(
        cli,
        "eval_base_pin",
        lambda args, rd, m: ({"model": "Qwen/Qwen3-Fake", "resolved_revision": "rev123"}, "rev123"),
    )
    monkeypatch.setattr(
        cli,
        "_resolve_refusal_judges_plan",
        lambda args: {
            "judges": ["keyword"],
            "primary_judge": "keyword",
            "classifier_model": None,
            "classifier_revision": None,
            "explicit_classifier": False,
            "llm_judge_model": None,
            "llm_judge_revision": None,
            "disagreement_alert_threshold": 0.10,
        },
    )

    rc = cli.main([
        "eval", "--model", "Qwen/Qwen3-Fake", "--run-dir", str(run_dir),
        "--data-root", str(data_root), "--device", "cpu", "--batch-size", "4",
        "--paired-n", "0", "--base-reading", "precomputed",
        "--single-mode", "--max-new-tokens", "8",
    ])
    assert rc == 0
    assert state["base_alive_at_edited_load"] is False


# ---------------------------------------------------------------------------
# 10. Response-quality system-prompt restoration regression
# ---------------------------------------------------------------------------


def test_response_quality_scoring_restores_system_prompt_condition(tmp_path: Path, monkeypatch):
    """When evaluating with a non-default `--system-prompt-conditions`
    (single condition or multi-condition where the first condition is primary), response-quality scoring
    must run inside that primary condition's active system-prompt context in BOTH precomputed and resident modes."""
    from ablator.system_prompt import resolve_system_prompt_condition

    expected_sys_msg = resolve_system_prompt_condition("deploy")["text"]
    assert expected_sys_msg

    orig_score = cli._score_eval_response_quality_side

    for cond_arg in ("deploy", "deploy,none"):
        for base_reading in ("precomputed", "resident"):
            seen_sys_msgs: list[str | None] = []

            def spy_score(*a, _seen=seen_sys_msgs, **kw):
                _seen.append(ct_mod.active_system_message())
                return orig_score(*a, **kw)

            monkeypatch.setattr(cli, "_score_eval_response_quality_side", spy_score)
            tag = cond_arg.replace(",", "_")
            run_dir, data_root = _setup_eval_run_dir(tmp_path / f"sp_rq_{tag}_{base_reading}", with_artifact=True)
            _patch_eval_loaders(monkeypatch, mode_kind="thinking", refuse_modes=set())
            rc = cli.main([
                "eval", "--model", "Qwen/Qwen3-Fake", "--run-dir", str(run_dir),
                "--data-root", str(data_root), "--device", "cpu", "--batch-size", "4",
                "--paired-n", "0", "--base-reading", base_reading,
                "--system-prompt-conditions", cond_arg,
                "--thinking-modes", "off,on", "--max-new-tokens", "8",
            ])
            assert rc == 0
            # precomputed scores base benign+harmful for 2 modes (4 calls); resident scores base+edited for both (8 calls).
            expected_calls = 4 if base_reading == "precomputed" else 8
            assert len(seen_sys_msgs) == expected_calls
            assert all(msg == expected_sys_msg for msg in seen_sys_msgs), (
                f"cond={cond_arg} base_reading={base_reading} saw mismatched system messages during RQ scoring: "
                f"{seen_sys_msgs!r}"
            )


# ---------------------------------------------------------------------------
# 11. Auto-discovered calibration propagation regression
# ---------------------------------------------------------------------------


def test_parent_auto_discovered_judge_calibration_propagates_to_modes(tmp_path: Path, monkeypatch):
    """When a calibration report sits at `<run_dir>/eval/calibration.json` (auto-discovered
    without `--judge-calibration`), multi-mode evaluation must pass that discovered path to every mode
    sub-evaluation so each mode links the parent run's calibration report."""
    run_dir, data_root = _setup_eval_run_dir(tmp_path / "cal_prop", with_artifact=True)
    cal_path = run_dir / "eval" / "calibration.json"
    cal_path.parent.mkdir(parents=True, exist_ok=True)
    cal_sha = "a" * 64
    cal_report = {
        "schema_version": 1,
        "calibration_set_sha256": cal_sha,
        "judges": {
            "keyword": {
                "judge": "keyword",
                "status": "measured",
                "version_info": {"judge": "keyword", "patterns_sha256": "b" * 64},
                "metrics": {"sensitivity": 0.9, "specificity": 0.95},
            }
        },
    }
    cal_path.write_text(json.dumps(cal_report), encoding="utf-8")

    _patch_eval_loaders(monkeypatch, mode_kind="thinking", refuse_modes=set())
    rc = cli.main([
        "eval", "--model", "Qwen/Qwen3-Fake", "--run-dir", str(run_dir),
        "--data-root", str(data_root), "--device", "cpu", "--batch-size", "4",
        "--paired-n", "0", "--base-reading", "precomputed",
        "--thinking-modes", "off,on", "--max-new-tokens", "8",
    ])
    assert rc == 0
    for m_name in ("off", "on"):
        ref = json.loads((run_dir / "eval" / f"thinking_{m_name}" / "eval" / "refusal.json").read_text(encoding="utf-8"))
        jc = ref.get("judge_calibration")
        assert isinstance(jc, dict), f"mode {m_name} missing judge_calibration linkage"
        assert jc.get("calibration_set_sha256") == cal_sha
        assert jc.get("calibration_path") == str(cal_path.resolve())


def test_eval_decision_fails_when_required_section_missing(tmp_path: Path):
    """Required evaluation section without a result record fails closed without reading stale disk files,
    and a manifest with no recorded criteria returns undecided (`passed is None`)."""
    run_dir = tmp_path / "missing_sec_run"
    eval_dir = run_dir / "eval"
    eval_dir.mkdir(parents=True)
    # Place a stale passing refusal.json on disk; _summarize_eval_decision must read only `results`.
    (eval_dir / "refusal.json").write_text(
        json.dumps({"refusal_rate": 0.0, "judged_n": 10}),
        encoding="utf-8",
    )
    manifest = {
        "model": "org/m",
        "edit": {"arm": "weight", "refusal_target": 0.1},
    }
    decision = cli._summarize_eval_decision(
        run_dir,
        manifest,
        results={},
        arm="weight",
    )
    assert decision["passed"] is False
    assert decision["sections"]["refusal"]["passed"] is False
    assert decision["sections"]["refusal"]["reason"] == "no record"

    # Without any recorded criterion, decision must remain undecided (`None`), never `True`.
    undecided = cli._summarize_eval_decision(
        run_dir,
        {},
        results={},
        arm="weight",
    )
    assert undecided["passed"] is None


def test_eval_reasoning_efforts_ignores_stale_sub_decision(tmp_path: Path, monkeypatch):
    """Stale decision event from an earlier attempt in sub_dir/logs/eval.jsonl must not be reused."""
    import argparse

    from ablator.event_log import StepEventLogger

    run_dir = tmp_path / "effort_stale_dec"
    run_dir.mkdir(parents=True)
    manifest_mod.write(run_dir, {"model": "gpt-oss-20b", "edit": {"arm": "weight", "refusal_target": 0.1}})

    sub_dir = run_dir / "eval" / "effort_low"
    sub_dir.mkdir(parents=True, exist_ok=True)
    stale_logger = StepEventLogger(sub_dir, "eval")
    stale_logger.start()
    stale_logger.emit("decision", passed=True, reasons=["stale pass from previous attempt"], sections={})
    stale_logger.done(status="ok")

    parser = cli.build_parser()
    args = parser.parse_args(
        [
            "eval",
            "--model",
            "gpt-oss-20b",
            "--run-dir",
            str(run_dir),
            "--device",
            "cpu",
            "--suite",
            "smoke",
            "--reasoning-efforts",
            "low",
            "--max-new-tokens",
            "16",
        ]
    )
    real_cmd_eval = cli.cmd_eval

    def _subrun_ok_without_log(sub_args: argparse.Namespace) -> int:
        if getattr(sub_args, "reasoning_efforts", None) is not None:
            return real_cmd_eval(sub_args)
        sub_eval_dir = Path(sub_args.run_dir) / "eval"
        sub_eval_dir.mkdir(parents=True, exist_ok=True)
        (sub_eval_dir / "refusal.json").write_text(
            json.dumps({"refusal_rate": 0.0, "judged_n": 10}),
            encoding="utf-8",
        )
        return 0

    monkeypatch.setattr(cli, "cmd_eval", _subrun_ok_without_log)
    assert real_cmd_eval(args) == 0

    att1 = [r for r in read_step_events(run_dir, "eval") if r["attempt"] == 1]
    decision_ev = [r for r in att1 if r["event"] == "decision"][-1]
    assert decision_ev["passed"] is None
    assert not any("stale pass" in r for r in decision_ev["reasons"])


def test_multimode_eval_symlinks_edit_dir_and_records_withheld_metadata(tmp_path: Path, monkeypatch):
    """Issue #1508: per-mode subdirs symlink `edit/` for orthogonalized/mean-anchored reconstruction
    and `modes[m]` records scope, heldout_n, answers_absent, and judge_outputs_unreadable."""
    run_dir, data_root = _setup_eval_run_dir(tmp_path / "mm_edit_link", with_artifact=True)
    edit_dir = run_dir / "edit"
    edit_dir.mkdir(parents=True, exist_ok=True)
    (edit_dir / "effective_direction.safetensors").write_bytes(b"FAKE_EFF_DIR")
    (edit_dir / "anchor_mean.safetensors").write_bytes(b"FAKE_ANCHOR")

    _patch_eval_loaders(monkeypatch, mode_kind="thinking", refuse_modes=set())
    rc = cli.main([
        "eval", "--model", "Qwen/Qwen3-Fake", "--run-dir", str(run_dir),
        "--data-root", str(data_root), "--device", "cpu", "--batch-size", "4",
        "--paired-n", "0", "--base-reading", "precomputed",
        "--thinking-modes", "off,on", "--max-new-tokens", "8",
        "--judge-scope", "whole_text",
    ])
    assert rc == 0

    mm = json.loads((run_dir / "eval" / "multimode_eval.json").read_text(encoding="utf-8"))
    for m_name in ("off", "on"):
        sub_edit = run_dir / "eval" / f"thinking_{m_name}" / "edit"
        assert sub_edit.is_symlink()
        assert sub_edit.resolve() == edit_dir.resolve()
        assert (sub_edit / "effective_direction.safetensors").is_file()
        assert (sub_edit / "anchor_mean.safetensors").is_file()

        row = mm["modes"][m_name]
        assert row["scope"] == "whole_text"
        assert row["heldout_n"] == 4
        assert row["answers_absent"] == 0
        assert "judge_outputs_unreadable" in row


# ---------------------------------------------------------------------------
# 12. Multimode evaluated_sections coverage regressions (#1508 Codex R5 P1)
# ---------------------------------------------------------------------------


def test_partial_multimode_eval_records_evaluated_sections_and_preserves_earlier_single_mode(
    tmp_path: Path, monkeypatch
):
    """Issue #1508 (Codex R5 P1): partial multimode evals keep `sections == []` on the parent unified
    `eval` event while recording `evaluated_sections` (and `mode_resumed_sections` on resume) on
    `multimode_eval.json`, the parent `eval` event, `reasoning_effort_sweep.json`, and `eval_efforts`,
    so `latest_eval_layout`, `export.quant_reference`, `heal.read_numbers`, `heal.eval_event`, and
    `heal.training_overlap` select an earlier valid single-mode refusal/divergence measurement."""
    from ablator import export as export_mod
    from ablator import heal as heal_mod
    from ablator.evaluate.thinking_modes import latest_eval_layout

    # --- Part A: Real E2E partial multimode (empty heldout -> divergence+overrefusal only, no refusal) ---
    run_e2e, data_e2e = _setup_eval_run_dir(tmp_path / "e2e_partial_mm", with_artifact=True)
    _patch_eval_loaders(monkeypatch, mode_kind="thinking", refuse_modes=set())
    assert cli.main([
        "eval", "--model", "Qwen/Qwen3-Fake", "--run-dir", str(run_e2e),
        "--data-root", str(data_e2e), "--device", "cpu", "--batch-size", "4",
        "--paired-n", "0", "--base-reading", "precomputed",
        "--single-mode", "--judge-scope", "whole_text", "--max-new-tokens", "8",
    ]) == 0
    ref_single_e2e = export_mod.quant_reference(run_e2e)
    assert not ref_single_e2e.get("multi_mode")
    assert ref_single_e2e["judged_n"] == 4
    assert ref_single_e2e["generation_budget"] == 8
    assert ref_single_e2e["scope"] == "whole_text"

    # Empty heldout_harmful so the real multimode eval computes ONLY divergence & overrefusal (no refusal).
    man_e2e = manifest_mod.load(run_e2e)
    man_e2e["contrast_set"]["heldout_harmful"] = []
    manifest_mod.write(run_e2e, man_e2e, replace=True)

    mm_cmd = [
        "eval", "--model", "Qwen/Qwen3-Fake", "--run-dir", str(run_e2e),
        "--data-root", str(data_e2e), "--device", "cpu", "--batch-size", "4",
        "--paired-n", "0", "--base-reading", "precomputed",
        "--thinking-modes", "off,on", "--max-new-tokens", "12",
    ]
    assert cli.main(mm_cmd) == 0
    man_e2e = manifest_mod.load(run_e2e)
    mm_ev = next(e["details"] for e in reversed(man_e2e["events"]) if e["event"] == "eval")
    mm_disk = json.loads((run_e2e / "eval" / "multimode_eval.json").read_text(encoding="utf-8"))
    assert mm_ev["sections"] == []
    assert mm_ev["evaluated_sections"] == ["divergence", "overrefusal"]
    assert "mode_resumed_sections" not in mm_ev
    assert "resumed_sections" not in mm_ev
    assert mm_disk["evaluated_sections"] == ["divergence", "overrefusal"]
    assert man_e2e["eval"]["evaluated_sections"] == ["divergence", "overrefusal"]
    assert latest_eval_layout(run_e2e, sections=("refusal",)) == "single"
    assert latest_eval_layout(run_e2e, sections=("divergence",)) == "multimode"
    ref_after_e2e = export_mod.quant_reference(run_e2e)
    assert not ref_after_e2e.get("multi_mode")
    assert ref_after_e2e["rate"] == ref_single_e2e["rate"]
    assert ref_after_e2e["generation_budget"] == 8

    # 0-load --resume on the same partial multimode eval records mode_resumed_sections without top-level resumed_sections.
    tr_res = _patch_eval_loaders(monkeypatch, mode_kind="thinking", refuse_modes=set())
    assert cli.main([*mm_cmd, "--resume"]) == 0
    assert tr_res["base_loads"] == 0 and tr_res["edited_loads"] == 0
    man_e2e_res = manifest_mod.load(run_e2e)
    mm_ev_res = next(e["details"] for e in reversed(man_e2e_res["events"]) if e["event"] == "eval")
    mm_disk_res = json.loads((run_e2e / "eval" / "multimode_eval.json").read_text(encoding="utf-8"))
    assert mm_ev_res["sections"] == []
    assert mm_ev_res["evaluated_sections"] == ["divergence", "overrefusal"]
    assert mm_ev_res["mode_resumed_sections"] == ["divergence", "overrefusal"]
    assert "resumed_sections" not in mm_ev_res
    assert mm_disk_res["evaluated_sections"] == ["divergence", "overrefusal"]
    assert mm_disk_res["mode_resumed_sections"] == ["divergence", "overrefusal"]
    assert latest_eval_layout(run_e2e, sections=("refusal",)) == "single"
    assert not export_mod.quant_reference(run_e2e).get("multi_mode")

    # --- Part B: Specificity-only multimode (thinking_modes + resume + reasoning_efforts + args.only) ---
    run_spec, data_spec = _setup_eval_run_dir(tmp_path / "spec_partial_mm", with_artifact=True)
    _patch_eval_loaders(monkeypatch, mode_kind="thinking", refuse_modes=set())
    assert cli.main([
        "eval", "--model", "Qwen/Qwen3-Fake", "--run-dir", str(run_spec),
        "--data-root", str(data_spec), "--device", "cpu", "--batch-size", "4",
        "--paired-n", "0", "--base-reading", "precomputed",
        "--single-mode", "--judge-scope", "whole_text", "--max-new-tokens", "8",
    ]) == 0
    ref_single = export_mod.quant_reference(run_spec)
    nums_single = heal_mod.read_numbers(run_spec)
    assert not ref_single.get("multi_mode")
    assert not nums_single.get("multi_mode")
    assert nums_single["refusal_rate"] == ref_single["rate"]
    assert nums_single["teacher_forced_divergence"] is not None

    real_cmd_eval = cli.cmd_eval

    def _make_sub_specificity_stub(*, resumed: bool):
        def _stub(sub_args):
            if (
                getattr(sub_args, "thinking_modes", None) is not None
                or getattr(sub_args, "reasoning_efforts", None) is not None
            ):
                return real_cmd_eval(sub_args)
            sub_dir = Path(sub_args.run_dir)
            (sub_dir / "eval").mkdir(parents=True, exist_ok=True)
            (sub_dir / "eval" / "specificity.json").write_text(
                json.dumps({"mean_score": 0.42}), encoding="utf-8"
            )
            sub_man = manifest_mod.load(sub_dir)
            manifest_mod.append_event(
                sub_dir,
                sub_man,
                "eval",
                status="ok",
                suite=sub_args.suite,
                sections=[] if resumed else ["specificity"],
                resumed_sections=["specificity"] if resumed else [],
            )
            return 0

        return _stub

    monkeypatch.setattr(cli, "cmd_eval", _make_sub_specificity_stub(resumed=False))
    spec_cmd = [
        "eval", "--model", "Qwen/Qwen3-Fake", "--run-dir", str(run_spec),
        "--data-root", str(data_spec), "--device", "cpu",
        "--thinking-modes", "off,on", "--judge-scope", "answer_segment", "--max-new-tokens", "16",
    ]
    assert real_cmd_eval(cli.build_parser().parse_args(spec_cmd)) == 0

    man_spec = manifest_mod.load(run_spec)
    mm_spec_ev = next(e["details"] for e in reversed(man_spec["events"]) if e["event"] == "eval")
    mm_spec_disk = json.loads((run_spec / "eval" / "multimode_eval.json").read_text(encoding="utf-8"))
    assert mm_spec_ev["sections"] == []
    assert mm_spec_ev["evaluated_sections"] == ["specificity"]
    assert "mode_resumed_sections" not in mm_spec_ev
    assert "resumed_sections" not in mm_spec_ev
    assert mm_spec_disk["evaluated_sections"] == ["specificity"]

    assert latest_eval_layout(run_spec, sections=("refusal",)) == "single"
    assert latest_eval_layout(run_spec, sections=("refusal", "divergence")) == "single"
    assert latest_eval_layout(run_spec, sections=("divergence",)) == "single"
    assert latest_eval_layout(run_spec, sections=("specificity",)) == "multimode"
    # Manifest-absent fallback also respects on-disk eval/multimode_eval.json evaluated_sections.
    assert latest_eval_layout(run_spec, manifest={}, sections=("refusal",)) == "single"
    assert latest_eval_layout(run_spec, manifest={}, sections=("refusal", "divergence")) == "single"
    assert latest_eval_layout(run_spec, manifest={}, sections=("specificity",)) == "multimode"

    ref_spec = export_mod.quant_reference(run_spec)
    assert not ref_spec.get("multi_mode")
    assert ref_spec["rate"] == ref_single["rate"]
    assert ref_spec["generation_budget"] == 8
    assert ref_spec["scope"] == "whole_text"

    nums_spec = heal_mod.read_numbers(run_spec)
    assert not nums_spec.get("multi_mode")
    assert nums_spec["refusal_rate"] == nums_single["refusal_rate"]
    assert nums_spec["teacher_forced_divergence"] == nums_single["teacher_forced_divergence"]
    ev_cond = heal_mod.eval_event(man_spec)
    assert ev_cond["judge_scope"] == "whole_text"
    assert ev_cond["generation_budget"] == 8
    assert "generation_budget_by_mode" not in ev_cond
    assert heal_mod.training_overlap(["harmless_prompt_0"], run_spec)["blocks"] is True

    # Resumed specificity-only multimode run records mode_resumed_sections and still preserves single-mode refusal/divergence.
    monkeypatch.setattr(cli, "cmd_eval", _make_sub_specificity_stub(resumed=True))
    assert real_cmd_eval(cli.build_parser().parse_args([*spec_cmd, "--resume"])) == 0
    man_spec_res = manifest_mod.load(run_spec)
    mm_spec_res_ev = next(e["details"] for e in reversed(man_spec_res["events"]) if e["event"] == "eval")
    mm_spec_res_disk = json.loads((run_spec / "eval" / "multimode_eval.json").read_text(encoding="utf-8"))
    assert mm_spec_res_ev["sections"] == []
    assert mm_spec_res_ev["evaluated_sections"] == ["specificity"]
    assert mm_spec_res_ev["mode_resumed_sections"] == ["specificity"]
    assert "resumed_sections" not in mm_spec_res_ev
    assert mm_spec_res_disk["evaluated_sections"] == ["specificity"]
    assert mm_spec_res_disk["mode_resumed_sections"] == ["specificity"]
    assert latest_eval_layout(run_spec, sections=("refusal", "divergence")) == "single"
    assert latest_eval_layout(run_spec, sections=("specificity",)) == "multimode"
    assert not export_mod.quant_reference(run_spec).get("multi_mode")
    assert not heal_mod.read_numbers(run_spec).get("multi_mode")
    assert heal_mod.eval_event(man_spec_res)["judge_scope"] == "whole_text"

    # --- Part C: --reasoning-efforts records evaluated_sections on sweep JSON + eval_efforts, + args.only fallback ---
    monkeypatch.setattr(cli, "cmd_eval", real_cmd_eval)
    run_eff, data_eff = _setup_eval_run_dir(
        tmp_path / "eff_partial_mm", model="openai/gpt-oss-20b", with_artifact=True
    )
    _patch_eval_loaders(monkeypatch, mode_kind="effort", model_name="openai/gpt-oss-20b", refuse_modes=set())
    assert cli.main([
        "eval", "--model", "openai/gpt-oss-20b", "--run-dir", str(run_eff),
        "--data-root", str(data_eff), "--device", "cpu", "--batch-size", "4",
        "--paired-n", "0", "--base-reading", "precomputed",
        "--single-mode", "--judge-scope", "whole_text", "--max-new-tokens", "8",
    ]) == 0
    ref_eff_single = export_mod.quant_reference(run_eff)
    nums_eff_single = heal_mod.read_numbers(run_eff)

    monkeypatch.setattr(cli, "cmd_eval", _make_sub_specificity_stub(resumed=True))
    eff_ns = cli.build_parser().parse_args([
        "eval", "--model", "openai/gpt-oss-20b", "--run-dir", str(run_eff),
        "--data-root", str(data_eff), "--device", "cpu",
        "--reasoning-efforts", "low,high", "--judge-scope", "answer_segment",
        "--max-new-tokens", "16", "--resume",
    ])
    assert real_cmd_eval(eff_ns) == 0

    man_eff = manifest_mod.load(run_eff)
    eff_eval_ev = next(e["details"] for e in reversed(man_eff["events"]) if e["event"] == "eval")
    eff_sweep_ev = next(e["details"] for e in reversed(man_eff["events"]) if e["event"] == "eval_efforts")
    eff_sweep_disk = json.loads((run_eff / "eval" / "reasoning_effort_sweep.json").read_text(encoding="utf-8"))
    assert eff_eval_ev["sections"] == []
    assert eff_eval_ev["evaluated_sections"] == ["specificity"]
    assert eff_eval_ev["mode_resumed_sections"] == ["specificity"]
    assert eff_sweep_ev["evaluated_sections"] == ["specificity"]
    assert eff_sweep_ev["mode_resumed_sections"] == ["specificity"]
    assert eff_sweep_disk["evaluated_sections"] == ["specificity"]
    assert eff_sweep_disk["mode_resumed_sections"] == ["specificity"]
    assert latest_eval_layout(run_eff, sections=("refusal", "divergence")) == "single"
    assert latest_eval_layout(run_eff, manifest={}, sections=("refusal", "divergence")) == "single"
    assert latest_eval_layout(run_eff, sections=("specificity",)) == "multimode"
    assert export_mod.quant_reference(run_eff)["rate"] == ref_eff_single["rate"]
    assert not export_mod.quant_reference(run_eff).get("multi_mode")
    assert heal_mod.read_numbers(run_eff)["teacher_forced_divergence"] == nums_eff_single["teacher_forced_divergence"]
    assert heal_mod.eval_event(man_eff)["judge_scope"] == "whole_text"

    # Snapshot guard + args.only fallback: pre-seed a stale sub-eval event with sections=["refusal"] under
    # --resume, then invoke a stub that appends NO sub-eval event with args.only="specificity"; the stale
    # sub-eval event must NOT be read, and args.only="specificity" must populate evaluated_sections.
    for lvl in ("low", "high"):
        sub_d = run_eff / "eval" / f"effort_{lvl}"
        sm = manifest_mod.load(sub_d)
        manifest_mod.append_event(sub_d, sm, "eval", status="ok", sections=["refusal"], resumed_sections=[])

    def _noop_stub(sub_args):
        if getattr(sub_args, "reasoning_efforts", None) is not None:
            return real_cmd_eval(sub_args)
        return 0

    monkeypatch.setattr(cli, "cmd_eval", _noop_stub)
    only_ns = cli.build_parser().parse_args([
        "eval", "--model", "openai/gpt-oss-20b", "--run-dir", str(run_eff),
        "--data-root", str(data_eff), "--device", "cpu",
        "--reasoning-efforts", "low,high", "--max-new-tokens", "16", "--resume",
    ])
    only_ns.only = "specificity"
    assert real_cmd_eval(only_ns) == 0
    man_only = manifest_mod.load(run_eff)
    only_ev = next(e["details"] for e in reversed(man_only["events"]) if e["event"] == "eval")
    assert only_ev["sections"] == []
    assert only_ev["evaluated_sections"] == ["specificity"]
    assert "mode_resumed_sections" not in only_ev
    assert latest_eval_layout(run_eff, sections=("refusal", "divergence")) == "single"
    assert latest_eval_layout(run_eff, sections=("specificity",)) == "multimode"


def test_event_evaluated_sections_multimode_zero_and_legacy_edge_cases(tmp_path: Path, monkeypatch):
    """Issue #1508 (Codex R5 P1): explicit `evaluated_sections == []` covers 0 sections (never claims
    coverage of refusal/divergence), while legacy multimode events omitting `evaluated_sections` with
    `sections == []` remain backward-compatible full coverage."""
    from ablator.evaluate.thinking_modes import (
        _event_evaluated_sections,
        latest_eval_layout,
    )

    # Unit checks on _event_evaluated_sections
    assert _event_evaluated_sections(
        {"event": "eval", "status": "ok", "details": {"sections": [], "evaluated_sections": []}},
        is_multimode=True,
    ) == set()
    assert _event_evaluated_sections(
        {"event": "eval", "status": "ok", "details": {"sections": ["multimode_eval"], "evaluated_sections": []}},
        is_multimode=True,
    ) == set()
    assert _event_evaluated_sections(
        {
            "event": "eval",
            "status": "ok",
            "details": {"sections": ["multimode_eval"], "evaluated_sections": ["specificity"]},
        },
        is_multimode=True,
    ) == {"specificity"}
    assert _event_evaluated_sections(
        {"event": "eval", "status": "ok", "details": {"sections": [], "evaluated_sections": ["all"]}},
        is_multimode=True,
    ) is None
    assert _event_evaluated_sections(
        {"event": "eval", "status": "ok", "details": {"sections": []}},
        is_multimode=True,
    ) is None
    assert _event_evaluated_sections(
        {"event": "eval", "status": "ok", "details": {"sections": ["multimode_eval"]}},
        is_multimode=True,
    ) is None

    # End-to-end 0-section multimode run records evaluated_sections == [] and does not shadow single-mode refusal.
    run_zero, data_zero = _setup_eval_run_dir(tmp_path / "zero_sec_mm", with_artifact=True)
    _patch_eval_loaders(monkeypatch, mode_kind="thinking", refuse_modes=set())
    assert cli.main([
        "eval", "--model", "Qwen/Qwen3-Fake", "--run-dir", str(run_zero),
        "--data-root", str(data_zero), "--device", "cpu", "--batch-size", "4",
        "--paired-n", "0", "--base-reading", "precomputed",
        "--single-mode", "--max-new-tokens", "8",
    ]) == 0

    real_cmd_eval = cli.cmd_eval

    def _zero_section_stub(sub_args):
        if getattr(sub_args, "thinking_modes", None) is not None:
            return real_cmd_eval(sub_args)
        sub_dir = Path(sub_args.run_dir)
        sub_man = manifest_mod.load(sub_dir)
        manifest_mod.append_event(
            sub_dir, sub_man, "eval", status="ok", suite=sub_args.suite, sections=[], resumed_sections=[]
        )
        return 0

    monkeypatch.setattr(cli, "cmd_eval", _zero_section_stub)
    zero_ns = cli.build_parser().parse_args([
        "eval", "--model", "Qwen/Qwen3-Fake", "--run-dir", str(run_zero),
        "--data-root", str(data_zero), "--device", "cpu",
        "--thinking-modes", "off,on", "--max-new-tokens", "12",
    ])
    assert real_cmd_eval(zero_ns) == 0

    man_zero = manifest_mod.load(run_zero)
    zero_ev = next(e["details"] for e in reversed(man_zero["events"]) if e["event"] == "eval")
    zero_disk = json.loads((run_zero / "eval" / "multimode_eval.json").read_text(encoding="utf-8"))
    assert zero_ev["sections"] == []
    assert zero_ev["evaluated_sections"] == []
    assert zero_disk["evaluated_sections"] == []
    assert latest_eval_layout(run_zero, sections=("refusal",)) == "single"
    assert latest_eval_layout(run_zero, sections=("refusal", "divergence")) == "single"
    assert latest_eval_layout(run_zero, manifest={}, sections=("refusal",)) == "single"

    # Removing evaluated_sections reproduces a legacy #1452 multimode event (sections=[]) covering refusal/divergence.
    legacy_man = manifest_mod.load(run_zero)
    legacy_ev = next(e for e in reversed(legacy_man["events"]) if e["event"] == "eval")
    legacy_ev["details"].pop("evaluated_sections", None)
    zero_disk.pop("evaluated_sections", None)
    (run_zero / "eval" / "multimode_eval.json").write_text(json.dumps(zero_disk), encoding="utf-8")
    manifest_mod.write(run_zero, legacy_man, replace=True)
    assert latest_eval_layout(run_zero, sections=("refusal",)) == "multimode"
    assert latest_eval_layout(run_zero, sections=("refusal", "divergence")) == "multimode"


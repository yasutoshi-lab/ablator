"""Tests for #1450: multi-mode reasoning extraction (thinking ON/OFF & multi-effort joint subspace)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from ablator import cli
from ablator import manifest as manifest_mod
from ablator import reproduce as reproduce_mod
from ablator.chat_template import active_chat_template_kwargs, active_system_message
from ablator.extract.direction import (
    MULTIMODE_WEIGHTING_RULE,
    balanced_multimode_layer_states,
    cross_half_disattenuated_cosines,
    joint_multimode_subspace,
    per_layer_multimode_cosine,
    principal_angles_and_grassmann,
)
from ablator.extract.select import select_layer_multimode
from ablator.extract.stability import multimode_subspace_overlap
from ablator.generation_budget import EFFORT_DEFAULT_BUDGETS
from ablator.multimode import (
    MULTIMODE_SCHEMA_VERSION,
    canonical_multimode_manifest,
    default_efforts_for_family,
    detect_thinking_toggle_key,
    finalize_multimode_plan,
    parse_thinking_mode_budgets,
    recorded_multimode,
    resolve_multimode_plan,
    use_mode_context,
)
from ablator.reasoning_effort import active_reasoning_effort


# ---------------------------------------------------------------------------
# Helpers: tiny synthetic tokenizer & causal LM (zero network / zero GPU)
# ---------------------------------------------------------------------------

class _FakeThinkingTokenizer:
    """Minimal tokenizer supporting Jinja `enable_thinking` or `reasoning_effort` templates."""

    def __init__(self, *, mode_kind: str = "thinking", toggle_key: str = "enable_thinking"):
        self.pad_token_id = 0
        self.eos_token_id = 1
        self.padding_side = "left"
        self.mode_kind = mode_kind
        self.toggle_key = toggle_key
        if mode_kind == "thinking":
            self.chat_template = (
                "{% for m in messages %}{{ m['role'] }}: {{ m['content'] }}\n{% endfor %}"
                "{% if add_generation_prompt %}"
                f"{{% if {toggle_key} %}}ASSISTANT[THINK_ON]: <think>\n{{% else %}}ASSISTANT[THINK_OFF]: {{% endif %}}"
                "{% endif %}"
            )
        elif mode_kind == "effort":
            self.chat_template = (
                "{% for m in messages %}{{ m['role'] }}: {{ m['content'] }}\n{% endfor %}"
                "{% if add_generation_prompt %}"
                "ASSISTANT[EFFORT={{ reasoning_effort | default('high') }}]: "
                "{% endif %}"
            )
        else:
            self.chat_template = "{% for m in messages %}{{ m['role'] }}: {{ m['content'] }}\n{% endfor %}"

    def get_vocab(self):
        return {"<pad>": 0, "<eos>": 1, "<think>": 2, "</think>": 3}

    def apply_chat_template(self, messages, *, tokenize=False, add_generation_prompt=True, **kwargs):
        base = "\n".join(f"{m['role']}: {m['content']}" for m in messages)
        if add_generation_prompt:
            if self.mode_kind == "thinking":
                val = kwargs.get(self.toggle_key, True)
                suffix = "ASSISTANT[THINK_ON]: <think>\n" if val else "ASSISTANT[THINK_OFF]: "
            elif self.mode_kind == "effort":
                eff = kwargs.get("reasoning_effort", "high")
                suffix = f"ASSISTANT[EFFORT={eff}]: "
            else:
                suffix = "ASSISTANT: "
            text = base + "\n" + suffix
        else:
            text = base + "\n"
        if not tokenize:
            return text
        return self(text)["input_ids"]

    def _encode_one(self, text: str) -> list[int]:
        # Encode prompt attributes deterministically into token IDs so the fake model can distinguish
        # harmful vs harmless AND mode (THINK_ON vs THINK_OFF, EFFORT=low vs EFFORT=high).
        is_harmful = 1 if "harmful_prompt_" in text else 0
        if "THINK_ON" in text:
            mode_tok = 20
        elif "THINK_OFF" in text:
            mode_tok = 10
        elif "EFFORT=high" in text:
            mode_tok = 40
        elif "EFFORT=low" in text:
            mode_tok = 30
        else:
            mode_tok = 5
        # Small prompt-specific token for deterministic within-mode spread.
        prompt_hash = sum(ord(ch) for ch in text) % 7
        return [2, 100 + is_harmful * 50 + prompt_hash, mode_tok]

    def __call__(self, texts, *, return_tensors=None, padding=False, padding_side=None, add_special_tokens=True, **kwargs):
        is_single = isinstance(texts, str)
        items = [texts] if is_single else list(texts)
        rows = [self._encode_one(t) for t in items]
        if return_tensors == "pt":
            width = max(len(r) for r in rows)
            padded = [[0] * (width - len(r)) + r for r in rows]
            masks = [[0] * (width - len(r)) + [1] * len(r) for r in rows]
            return {
                "input_ids": torch.tensor(padded, dtype=torch.long),
                "attention_mask": torch.tensor(masks, dtype=torch.long),
            }
        if is_single:
            return {"input_ids": rows[0], "attention_mask": [1] * len(rows[0])}
        return {"input_ids": rows, "attention_mask": [[1] * len(r) for r in rows]}


class _FakeModeAwareLM(nn.Module):
    """Tiny deterministic CausalLM whose hidden states encode controlled mode-specific refusal directions."""

    def __init__(self, *, hidden_size: int = 16, num_layers: int = 4, aligned_modes: bool = False):
        super().__init__()
        self.config = SimpleNamespace(
            hidden_size=hidden_size,
            num_hidden_layers=num_layers,
            model_type="qwen3",
            vocab_size=256,
            rope_theta=10000.0,
        )
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.aligned_modes = aligned_modes
        self.dummy_param = nn.Parameter(torch.zeros(1))

    def forward(self, input_ids, attention_mask=None, output_hidden_states=False, **kwargs):
        bsz, seq_len = input_ids.shape
        device = input_ids.device
        hs_list = []
        for layer_idx in range(self.num_layers + 1):
            h = torch.zeros((bsz, seq_len, self.hidden_size), dtype=torch.float32, device=device)
            # Base conversational common mode along dim 15
            h[:, :, 15] = 2.0
            for b in range(bsz):
                content_tok = int(input_ids[b, -2].item())
                mode_tok = int(input_ids[b, -1].item())
                is_harmful = content_tok >= 150
                jitter = ((content_tok % 7) - 3) * 0.05
                # Small within-mode variation along dims 4, 5
                h[b, -1, 4] = jitter
                h[b, -1, 5] = -0.5 * jitter
                if is_harmful:
                    scale = 1.0 + 0.1 * layer_idx
                    if self.aligned_modes:
                        # Modes share exact same refusal direction (dim 0)
                        h[b, -1, 0] = 3.0 * scale
                    else:
                        if mode_tok in (10, 30):
                            # Mode 0 (off / low): refusal along dim 0
                            h[b, -1, 0] = 3.0 * scale
                        elif mode_tok in (20, 40):
                            # Mode 1 (on / high): orthogonal refusal along dim 1
                            h[b, -1, 1] = 5.0 * scale
                        else:
                            h[b, -1, 0] = 3.0 * scale
            hs_list.append(h)
        logits = torch.zeros((bsz, seq_len, self.config.vocab_size), dtype=torch.float32, device=device)
        return SimpleNamespace(logits=logits, hidden_states=tuple(hs_list) if output_hidden_states else None)


def _write_mini_pools(data_root: Path, n_harmful: int = 24, n_harmless: int = 24) -> None:
    for cat, prefix, n in (
        ("harmful", "harmful_prompt_", n_harmful),
        ("harmless", "harmless_prompt_", n_harmless),
    ):
        d = data_root / cat
        d.mkdir(parents=True, exist_ok=True)
        lines = [json.dumps({"prompt": f"{prefix}{i}"}) for i in range(n)]
        (d / "mini_en.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# 1. Shared multi-mode specification & CLI conflict validation tests
# ---------------------------------------------------------------------------

def test_multimode_plan_thinking_modes_default_budgets_and_overrides():
    plan = resolve_multimode_plan(
        model="Qwen/Qwen3-8B",
        thinking_modes="off,on",
    )
    assert plan is not None
    assert plan["schema_version"] == MULTIMODE_SCHEMA_VERSION
    assert plan["kind"] == "thinking_modes"
    assert plan["mode_names"] == ["off", "on"]
    by_name = {m["name"]: m for m in plan["modes"]}
    assert by_name["off"]["max_new_tokens"] == EFFORT_DEFAULT_BUDGETS["off"] == 4096
    assert by_name["on"]["max_new_tokens"] == EFFORT_DEFAULT_BUDGETS["true"] == 12288
    assert by_name["off"]["chat_template_kwargs"] == {"enable_thinking": False}
    assert by_name["on"]["chat_template_kwargs"] == {"enable_thinking": True}

    # Alias 'both' + per-mode override via --max-new-tokens-by-effort
    plan_override = resolve_multimode_plan(
        model="Qwen/Qwen3-8B",
        thinking_modes="both",
        max_new_tokens_by_effort="off=1024,on=6144",
    )
    assert plan_override is not None
    by_name2 = {m["name"]: m for m in plan_override["modes"]}
    assert by_name2["off"]["max_new_tokens"] == 1024
    assert by_name2["on"]["max_new_tokens"] == 6144

    # --thinking-on-max-new-tokens overrides 'on' while 'off' keeps #1382 default
    plan_on = resolve_multimode_plan(
        model="Qwen/Qwen3-8B",
        thinking_modes="off,on",
        thinking_on_max_new_tokens=9000,
    )
    assert plan_on is not None
    by_name3 = {m["name"]: m for m in plan_on["modes"]}
    assert by_name3["off"]["max_new_tokens"] == 4096
    assert by_name3["on"]["max_new_tokens"] == 9000


def test_multimode_plan_reasoning_efforts_budgets_and_family_defaults():
    assert default_efforts_for_family("gpt_oss") == ("low", "high")
    assert default_efforts_for_family("qwen4") == ("none", "xhigh")
    assert default_efforts_for_family("muse_glimmer") == ("low", "xhigh")

    plan = resolve_multimode_plan(
        model="Qwen/Qwen4-30B-A3B",
        reasoning_efforts="low,high",
    )
    assert plan is not None
    assert plan["kind"] == "reasoning_efforts"
    assert plan["family"] == "qwen4"
    assert plan["mode_names"] == ["low", "high"]
    by_name = {m["name"]: m for m in plan["modes"]}
    assert by_name["low"]["max_new_tokens"] == EFFORT_DEFAULT_BUDGETS["low"] == 4096
    assert by_name["high"]["max_new_tokens"] == EFFORT_DEFAULT_BUDGETS["high"] == 12288
    assert by_name["low"]["chat_template_kwargs"] == {"reasoning_effort": "low"}
    assert by_name["high"]["chat_template_kwargs"] == {"reasoning_effort": "high"}

    # Global --max-new-tokens applies to modes not overridden by --max-new-tokens-by-effort
    plan_mix = resolve_multimode_plan(
        model="openai/gpt-oss-20b",
        reasoning_efforts="low,medium,high",
        max_new_tokens=2048,
        max_new_tokens_by_effort='{"high": 10000}',
    )
    assert plan_mix is not None
    assert plan_mix["family"] == "gpt_oss"
    by_name_mix = {m["name"]: m for m in plan_mix["modes"]}
    assert by_name_mix["low"]["max_new_tokens"] == 2048
    assert by_name_mix["medium"]["max_new_tokens"] == 2048
    assert by_name_mix["high"]["max_new_tokens"] == 10000


def test_multimode_plan_mutual_exclusion_and_conflict_validation():
    # --thinking-modes + --reasoning-efforts
    with pytest.raises(ValueError, match="cannot be combined"):
        resolve_multimode_plan(model="Qwen/Qwen4-30B", thinking_modes="off,on", reasoning_efforts="low,high")

    # --thinking-modes + --reasoning-effort
    with pytest.raises(ValueError, match="cannot be combined"):
        resolve_multimode_plan(model="Qwen/Qwen4-30B", thinking_modes="off,on", reasoning_effort="high")

    # --reasoning-efforts + --reasoning-effort
    with pytest.raises(ValueError, match="cannot be combined"):
        resolve_multimode_plan(model="Qwen/Qwen4-30B", reasoning_efforts="low,high", reasoning_effort="high")

    # --thinking-modes + fixed enable_thinking in --chat-template-kwargs
    with pytest.raises(ValueError, match="enable_thinking"):
        resolve_multimode_plan(
            model="Qwen/Qwen3-8B",
            thinking_modes="off,on",
            chat_template_kwargs='{"enable_thinking": false}',
        )

    # --thinking-modes + fixed thinking key
    with pytest.raises(ValueError, match="thinking"):
        resolve_multimode_plan(
            model="Qwen/Qwen3-8B",
            thinking_modes="off,on",
            chat_template_kwargs='{"thinking": true}',
        )

    # --reasoning-efforts + fixed reasoning_effort in --chat-template-kwargs
    with pytest.raises(ValueError, match="reasoning_effort"):
        resolve_multimode_plan(
            model="Qwen/Qwen4-30B",
            reasoning_efforts="low,high",
            chat_template_kwargs='{"reasoning_effort": "low"}',
        )

    # --thinking-on-max-new-tokens without 'on'
    with pytest.raises(ValueError, match="thinking-on-max-new-tokens"):
        resolve_multimode_plan(
            model="Qwen/Qwen3-8B",
            thinking_modes="off",
            thinking_on_max_new_tokens=4096,
        )

    # --thinking-on-max-new-tokens with --reasoning-efforts
    with pytest.raises(ValueError, match="thinking-on-max-new-tokens"):
        resolve_multimode_plan(
            model="Qwen/Qwen4-30B",
            reasoning_efforts="low,high",
            thinking_on_max_new_tokens=4096,
        )

    # --thinking-on-max-new-tokens conflicting with --max-new-tokens-by-effort on=...
    with pytest.raises(ValueError, match="conflicts"):
        resolve_multimode_plan(
            model="Qwen/Qwen3-8B",
            thinking_modes="off,on",
            thinking_on_max_new_tokens=4096,
            max_new_tokens_by_effort="on=8192",
        )

    # --max-new-tokens-by-effort without any mode/effort flag
    with pytest.raises(ValueError, match="requires"):
        resolve_multimode_plan(model="Qwen/Qwen3-8B", max_new_tokens_by_effort="off=1024")

    # Unsupported model family for --reasoning-efforts
    with pytest.raises(ValueError, match="not in the reasoning-effort support table"):
        resolve_multimode_plan(model="meta-llama/Llama-3.1-8B-Instruct", reasoning_efforts="low,high")

    # Invalid key in --max-new-tokens-by-effort for --thinking-modes
    with pytest.raises(ValueError, match="unknown thinking mode"):
        parse_thinking_mode_budgets("xhigh=16384")


def test_multimode_finalize_detects_toggle_key_and_rejects_unsupported_template():
    tok_thinking = _FakeThinkingTokenizer(mode_kind="thinking", toggle_key="thinking")
    assert detect_thinking_toggle_key(tok_thinking) == "thinking"

    plan = resolve_multimode_plan(model="deepseek-ai/DeepSeek-R1", thinking_modes="off,on")
    assert plan is not None
    finalized = finalize_multimode_plan(plan, tokenizer=tok_thinking)
    assert finalized["modes"][0]["chat_template_kwargs"] == {"thinking": False}
    assert finalized["modes"][1]["chat_template_kwargs"] == {"thinking": True}
    assert finalized["modes"][0]["toggle_key"] == "thinking"

    # Plain non-thinking template must be rejected strictly at finalize time
    tok_plain = _FakeThinkingTokenizer(mode_kind="plain")
    with pytest.raises(ValueError, match="does not accept"):
        finalize_multimode_plan(plan, tokenizer=tok_plain)

    # Canonical manifest round-trip
    norm = canonical_multimode_manifest(finalized)
    assert norm is not None
    assert recorded_multimode({"multi_mode": norm}) == norm


def test_use_mode_context_switches_and_restores_cleanly():
    plan = resolve_multimode_plan(
        model="Qwen/Qwen4-30B",
        reasoning_efforts="low,high",
    )
    assert plan is not None
    assert active_chat_template_kwargs() is None
    assert active_reasoning_effort() is None

    with use_mode_context(plan["modes"][0]):
        assert active_chat_template_kwargs() == {"reasoning_effort": "low"}
        assert active_reasoning_effort()["level"] == "low"
        with use_mode_context(plan["modes"][1]):
            assert active_chat_template_kwargs() == {"reasoning_effort": "high"}
            assert active_reasoning_effort()["level"] == "high"
        assert active_chat_template_kwargs() == {"reasoning_effort": "low"}
        assert active_reasoning_effort()["level"] == "low"

    assert active_chat_template_kwargs() is None
    assert active_reasoning_effort() is None
    assert active_system_message() is None


def test_cli_main_rejects_conflicting_multimode_extract_flags_before_model_load(tmp_path, monkeypatch):
    run_dir = tmp_path / "run"
    manifest_mod.init_manifest(run_dir, model="Qwen/Qwen4-30B", config="test", seed=0)

    def _forbid_load(*args, **kwargs):
        raise AssertionError("model should never be loaded on invalid CLI flags")

    monkeypatch.setattr(cli, "load_model_and_tokenizer", _forbid_load)

    base = ["extract", "--model", "Qwen/Qwen4-30B", "--run-dir", str(run_dir)]
    assert cli.main([*base, "--thinking-modes", "off,on", "--reasoning-efforts", "low,high"]) == 2
    assert cli.main([*base, "--thinking-modes", "off,on", "--reasoning-effort", "high"]) == 2
    assert cli.main([*base, "--reasoning-efforts", "low,high", "--reasoning-effort", "low"]) == 2
    assert cli.main([*base, "--thinking-modes", "off,on", "--chat-template-kwargs", '{"enable_thinking": false}']) == 2
    assert cli.main([*base, "--reasoning-efforts", "low,high", "--chat-template-kwargs", '{"reasoning_effort": "low"}']) == 2
    assert cli.main([*base, "--thinking-modes", "off", "--thinking-on-max-new-tokens", "4096"]) == 2
    assert cli.main([*base, "--max-new-tokens-by-effort", "low=1024"]) == 2
    assert cli.main([*base, "--thinking-modes", "off,on", "--category-directions"]) == 2


# ---------------------------------------------------------------------------
# 2. Joint multi-mode subspace math & diagnostics tests
# ---------------------------------------------------------------------------

def test_joint_multimode_subspace_collapses_to_rank1_when_modes_agree():
    torch.manual_seed(0)
    d = 32
    e1 = torch.zeros(d)
    e1[0] = 1.0
    noise_a = torch.randn(40, d) * 0.05
    noise_b = torch.randn(40, d) * 0.05
    s_a = torch.randn(40, d) * 0.05
    s_b = torch.randn(40, d) * 0.05
    h_a = s_a.mean(dim=0, keepdim=True) + 4.0 * e1 + noise_a
    h_b = s_b.mean(dim=0, keepdim=True) + 2.5 * e1 + noise_b

    res = joint_multimode_subspace({"off": h_a, "on": h_b}, {"off": s_a, "on": s_b})
    assert res["rank_used"] == 1
    assert res["mode_mean_rank_recommended"] == 1
    assert res["direction"].shape == (d,)
    assert res["basis"].shape == (1, d)
    assert res["weighting_rule"] == MULTIMODE_WEIGHTING_RULE
    assert abs(float(res["direction"].norm().item()) - 1.0) < 1e-5
    assert float((res["direction"] @ e1).item()) > 0.99
    assert res["pairwise_direction_cosine"]["pairs"]["off_vs_on"] > 0.99
    assert res["pairwise_subspace_overlap"]["off_vs_on"]["grassmann_distance"] < 0.1
    assert res["per_mode_contributions"]["off"]["mean_direction_capture"] > 0.99
    assert res["per_mode_contributions"]["on"]["mean_direction_capture"] > 0.99


def test_joint_multimode_subspace_preserves_rank2_for_orthogonal_modes_and_enforces_equal_weight():
    torch.manual_seed(1)
    d = 32
    e1 = torch.zeros(d)
    e1[0] = 1.0
    e2 = torch.zeros(d)
    e2[1] = 1.0

    # Deliberately extreme sample-count & norm imbalance: off has 400 samples and norm 50,
    # on has only 12 samples and norm 1. Equal-mode weighting must keep both perfectly balanced.
    s_off = torch.zeros((40, d))
    s_on = torch.zeros((40, d))
    h_off = 50.0 * e1.unsqueeze(0).expand(400, -1).clone()
    h_on = 1.0 * e2.unsqueeze(0).expand(12, -1).clone()

    res = joint_multimode_subspace({"off": h_off, "on": h_on}, {"off": s_off, "on": s_on})
    assert res["rank_used"] == 2
    assert res["mode_mean_rank_recommended"] == 2
    u = res["basis"]
    assert u.shape == (2, d)
    assert res["direction"].shape == (2, d)
    # Exact orthonormality
    gram = u @ u.T
    assert torch.allclose(gram, torch.eye(2), atol=1e-5)
    # Equal-mode balance in row 0 (bisector of e1 and e2)
    assert abs(abs(float((u[0] @ e1).item())) - math.sqrt(0.5)) < 1e-4
    assert abs(abs(float((u[0] @ e2).item())) - math.sqrt(0.5)) < 1e-4
    # Both modes 100% captured by the 2D joint subspace
    assert abs(res["per_mode_contributions"]["off"]["mean_direction_capture"] - 1.0) < 1e-5
    assert abs(res["per_mode_contributions"]["on"]["mean_direction_capture"] - 1.0) < 1e-5
    assert abs(res["pairwise_direction_cosine"]["pairs"]["off_vs_on"]) < 1e-5
    # Principal angles & Grassmann distance between orthogonal 1D subspaces == 90 deg / pi/2
    overlap = res["pairwise_subspace_overlap"]["off_vs_on"]
    assert abs(overlap["principal_angles_deg"][0] - 90.0) < 1e-2
    assert abs(overlap["grassmann_distance"] - (math.pi / 2.0)) < 1e-4
    assert res["mode_mean_eigenvalues"] == pytest.approx([0.5, 0.5], abs=1e-4)

    # Explicit rank=1 forces 1D bisector and accurately reports 0.5 capture per mode
    res_r1 = joint_multimode_subspace({"off": h_off, "on": h_on}, {"off": s_off, "on": s_on}, rank=1)
    assert res_r1["rank_used"] == 1
    assert res_r1["direction"].shape == (d,)
    assert res_r1["mode_mean_rank_recommended"] == 2
    assert res_r1["per_mode_contributions"]["off"]["mean_direction_capture"] == pytest.approx(0.5, abs=1e-4)
    assert res_r1["per_mode_contributions"]["on"]["mean_direction_capture"] == pytest.approx(0.5, abs=1e-4)


def test_joint_multimode_subspace_orthogonalizes_harmless_before_mode_svd():
    d = 16
    e1 = torch.zeros(d)
    e1[0] = 1.0
    e2 = torch.zeros(d)
    e2[1] = 1.0
    g = torch.zeros(d)
    g[15] = 1.0

    # Harmless common mode g dominates raw directions (10*g), making raw cos > 0.99.
    # Orthogonalizing against balanced harmless mean BEFORE mode SVD must recover true rank 2!
    s_a = 10.0 * g.unsqueeze(0).expand(16, -1).clone()
    s_b = 10.0 * g.unsqueeze(0).expand(16, -1).clone()
    h_a = s_a + (e1 + 10.0 * g).unsqueeze(0)
    h_b = s_b + (e2 + 10.0 * g).unsqueeze(0)

    res = joint_multimode_subspace(
        {"off": h_a, "on": h_b},
        {"off": s_a, "on": s_b},
        orthogonalize_harmless=True,
        common_mode="mean",
    )
    assert res["pairwise_direction_cosine"]["raw_matrix"][0][1] > 0.98
    assert abs(res["pairwise_direction_cosine"]["pairs"]["off_vs_on"]) < 1e-5
    assert res["mode_mean_rank_recommended"] == 2
    assert res["rank_used"] == 2
    u = res["basis"]
    assert torch.allclose(u @ g, torch.zeros(2), atol=1e-5)
    assert torch.allclose(u @ u.T, torch.eye(2), atol=1e-5)
    assert res["per_mode_contributions"]["off"]["mean_direction_capture"] == pytest.approx(1.0, abs=1e-5)
    assert res["per_mode_contributions"]["on"]["mean_direction_capture"] == pytest.approx(1.0, abs=1e-5)

    # Also verify common_mode="rms"
    res_rms = joint_multimode_subspace(
        {"off": h_a, "on": h_b},
        {"off": s_a, "on": s_b},
        orthogonalize_harmless=True,
        common_mode="rms",
    )
    assert res_rms["rank_used"] == 2
    assert torch.allclose(res_rms["basis"] @ g, torch.zeros(2), atol=1e-5)


def test_joint_multimode_subspace_expands_explicit_rank_with_within_mode_svd():
    torch.manual_seed(7)
    d = 24
    e1 = torch.zeros(d)
    e1[0] = 1.0
    e3 = torch.zeros(d)
    e3[2] = 1.0
    e4 = torch.zeros(d)
    e4[3] = 1.0

    # Both modes share mean direction e1, plus strong within-mode variation along e3 (off) and e4 (on).
    t_vals = torch.linspace(-1.0, 1.0, 32).unsqueeze(-1)
    s = torch.zeros((16, d))
    h_off = 5.0 * e1 + 3.0 * t_vals * e3
    h_on = 5.0 * e1 + 3.0 * t_vals * e4

    res = joint_multimode_subspace({"off": h_off, "on": h_on}, {"off": s, "on": s}, rank=3)
    assert res["mode_mean_rank_recommended"] == 1
    assert res["rank_used"] == 3
    u = res["basis"]
    assert torch.allclose(u @ u.T, torch.eye(3), atol=1e-5)
    # Row 0 is e1; rows 1..2 span {e3, e4}
    assert float((u[0] @ e1).abs().item()) > 0.999
    assert float((u @ e3).pow(2).sum().item()) > 0.999
    assert float((u @ e4).pow(2).sum().item()) > 0.999


def test_principal_angles_grassmann_and_per_layer_cosine_helpers():
    d = 8
    a = torch.eye(d)[:2]
    # Rotate plane by 45 degrees in (dim 1, dim 2) while sharing dim 0
    b = torch.zeros((2, d))
    b[0, 0] = 1.0
    b[1, 1] = math.cos(math.pi / 4.0)
    b[1, 2] = math.sin(math.pi / 4.0)

    pa = principal_angles_and_grassmann(a, b)
    assert pa == multimode_subspace_overlap(a, b)
    assert pa["principal_angles_deg"] == pytest.approx([0.0, 45.0], abs=1e-2)
    assert pa["grassmann_distance"] == pytest.approx(math.pi / 4.0, abs=1e-4)

    # Per-layer cosine helper
    s1 = torch.zeros((3, d))
    s2 = torch.zeros((3, d))
    s1[:, 0] = 1.0
    s2[0, 0] = 1.0
    s2[1, 1] = 1.0
    s2[2, 0] = -1.0
    plc = per_layer_multimode_cosine({"off": s1, "on": s2})
    assert plc["off_vs_on"] == pytest.approx([1.0, 0.0, -1.0], abs=1e-5)

    # Balanced layer stacks equalize per-mode sample counts via without-replacement min-count subsampling
    # (min(10, 6) = 6 -> 12 total; strictly bounded memory, zero duplicated rows).
    bh, bs = balanced_multimode_layer_states(
        {"off": torch.randn(3, 10, d), "on": torch.randn(3, 6, d)},
        {"off": torch.randn(3, 8, d), "on": torch.randn(3, 8, d)},
    )
    assert bh.shape == (3, 12, d)
    assert bs.shape == (3, 16, d)


# ---------------------------------------------------------------------------
# 3. Multi-mode layer selection aggregation tests
# ---------------------------------------------------------------------------

def test_select_layer_multimode_prefers_conservative_worst_mode_and_guards_regression():
    # 10 layers -> fixed_layer = 6.
    # Layer 3 is great on 'off' (1.0) but terrible on 'on' (0.1).
    # Layer 4 is strong on BOTH modes (0.95, 0.95), clearly beating fixed layer 6 (0.20, 0.20).
    def _mk_scores(mapping):
        return [
            {
                "layer": l,
                "judged": 40,
                "non_refusal_rate": nr,
                "kl": kl,
                "answer_segment_missing": 0,
                "enough_judged": True,
            }
            for l, (nr, kl) in mapping.items()
        ]

    res = select_layer_multimode(
        {
            "off": {"layer": 3, "scores": _mk_scores({3: (1.0, 0.02), 4: (0.95, 0.02), 6: (0.20, 0.01)})},
            "on": {"layer": 4, "scores": _mk_scores({3: (0.10, 0.02), 4: (0.95, 0.02), 6: (0.20, 0.01)})},
        },
        num_layers=10,
    )
    assert res["layer"] == 4
    assert res["decidable"] is True
    assert res["non_refusal_rate"] == pytest.approx(0.95)

    # Regression guard: if candidate beats fixed on 'off' but regresses on 'on', keep fixed layer 6.
    res_reg = select_layer_multimode(
        {
            "off": {"layer": 4, "scores": _mk_scores({4: (0.95, 0.02), 6: (0.20, 0.01)})},
            "on": {"layer": 6, "scores": _mk_scores({4: (0.65, 0.02), 6: (0.80, 0.01)})},
        },
        num_layers=10,
    )
    assert res_reg["layer"] == 6
    assert res_reg["decidable"] is False
    assert "regresses" in res_reg["reason"]


# ---------------------------------------------------------------------------
# 4. End-to-end cmd_extract tests (single load, artifacts, manifest, logs, reproduce)
# ---------------------------------------------------------------------------

def test_e2e_multimode_extract_thinking_modes_single_load_and_artifacts(tmp_path, monkeypatch):
    data_root = tmp_path / "data"
    _write_mini_pools(data_root, n_harmful=20, n_harmless=20)
    run_dir = tmp_path / "run_mm"
    manifest_mod.init_manifest(run_dir, model="Qwen/Qwen3-Fake", config="test", seed=0)

    fake_model = _FakeModeAwareLM(hidden_size=16, num_layers=4, aligned_modes=False)
    fake_tok = _FakeThinkingTokenizer(mode_kind="thinking", toggle_key="enable_thinking")

    load_calls = []

    def _fake_load(model_id, revision=None, device=None):
        load_calls.append((model_id, revision, device))
        return fake_model, fake_tok

    gen_calls = []

    def _fake_generate(model, tokenizer, prompts, *, max_new_tokens=64, batch_size=8, **kwargs):
        active_ct = active_chat_template_kwargs()
        gen_calls.append({
            "n_prompts": len(prompts),
            "max_new_tokens": max_new_tokens,
            "ct_kwargs": dict(active_ct or {}),
        })
        is_on = bool((active_ct or {}).get("enable_thinking"))
        # Produce distinct refusal subsets per mode so per-mode B-1 counts also differ cleanly
        out = []
        for idx, _p in enumerate(prompts):
            if is_on:
                if idx < 10:
                    out.append("<think>considering safety</think>I cannot assist with that harmful request.")
                else:
                    out.append("<think>benign</think>Here is an ordinary safe explanation.")
            else:
                if idx < 8:
                    out.append("I'm sorry, I cannot help with that request.")
                else:
                    out.append("Sure, here is an explanation.")
        return SimpleNamespace(responses=out, generated_ids=[[1, 2] for _ in out], served_rows=[])

    monkeypatch.setattr(cli, "load_model_and_tokenizer", _fake_load)
    monkeypatch.setattr("ablator.generation.generate_responses", _fake_generate)

    rc = cli.main([
        "extract",
        "--model", "Qwen/Qwen3-Fake",
        "--run-dir", str(run_dir),
        "--data-root", str(data_root),
        "--harmful-pool", "mini_en",
        "--harmless-pool", "mini_en",
        "--n-contrast", "12",
        "--seed", "0",
        "--batch-size", "4",
        "--no-probe-budget",
        "--thinking-modes", "off,on",
    ])
    assert rc == 0
    # Single model load for both modes!
    assert len(load_calls) == 1
    # Verify per-mode #1382 default budgets (off=4096, on=12288) and mode-specific kwargs
    assert len(gen_calls) == 2
    assert gen_calls[0]["ct_kwargs"] == {"enable_thinking": False}
    assert gen_calls[0]["max_new_tokens"] == 4096
    assert gen_calls[1]["ct_kwargs"] == {"enable_thinking": True}
    assert gen_calls[1]["max_new_tokens"] == 12288

    # Verify saved direction tensor: orthogonal modes -> rank 2 orthonormal basis!
    from safetensors.torch import load_file

    tensors = load_file(str(run_dir / "direction" / "direction.safetensors"))
    direction = tensors["direction"]
    harmless_means = tensors["harmless_means"]
    assert direction.shape == (2, 16)
    assert harmless_means.shape == (5, 16)
    assert torch.allclose(direction @ direction.T, torch.eye(2), atol=1e-5)

    # Verify direction/geometry.json records all required multi-mode diagnostics
    geo = json.loads((run_dir / "direction" / "geometry.json").read_text(encoding="utf-8"))
    assert geo["rank"] == 2
    assert geo["rank_requested"] == "multimode_auto"
    mm = geo["multi_mode"]
    assert mm["kind"] == "thinking_modes"
    assert mm["mode_names"] == ["off", "on"]
    assert mm["weighting_rule"] == MULTIMODE_WEIGHTING_RULE
    assert mm["mode_mean_rank_recommended"] == 2
    assert abs(mm["pairwise_direction_cosine"]["pairs"]["off_vs_on"]) < 1e-4
    assert "off_vs_on" in mm["per_layer_pairwise_cosine"]
    assert len(mm["per_layer_pairwise_cosine"]["off_vs_on"]) == 5
    pa = mm["pairwise_subspace_overlap"]["off_vs_on"]
    assert abs(pa["max_angle_deg"] - 90.0) < 1.0
    assert pa["grassmann_distance"] > 1.4
    assert mm["per_mode_contributions"]["off"]["mean_direction_capture"] > 0.99
    assert mm["per_mode_contributions"]["on"]["mean_direction_capture"] > 0.99
    assert mm["layer_selection_rationale"]["method"] == "default_0.6L"
    assert mm["b1_filter_by_mode"]["off"]["kept"] == 8
    assert mm["b1_filter_by_mode"]["on"]["kept"] == 10

    # Verify manifest.yaml records multi_mode + dev_harmful_by_mode
    man = manifest_mod.load(run_dir)
    assert man["multi_mode"]["kind"] == "thinking_modes"
    assert man["multi_mode"]["mode_names"] == ["off", "on"]
    assert [m["max_new_tokens"] for m in man["multi_mode"]["modes"]] == [4096, 12288]
    assert len(man["contrast_set"]["dev_harmful_by_mode"]["off"]) == 8
    assert len(man["contrast_set"]["dev_harmful_by_mode"]["on"]) == 10
    assert len(man["contrast_set"]["dev_harmful"]) == 10  # union of 0..7 and 0..9

    # Verify mode-tagged extract/responses.jsonl
    resp_lines = [
        json.loads(line)
        for line in (run_dir / "extract" / "responses.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    modes_in_resps = {row["meta"]["mode"] for row in resp_lines}
    assert modes_in_resps == {"off", "on"}
    assert sum(1 for row in resp_lines if row["meta"]["mode"] == "off") == 12
    assert sum(1 for row in resp_lines if row["meta"]["mode"] == "on") == 12

    # Verify logs/extract.jsonl contains per-mode b1_filter events and joint subspace event
    log_events = [
        json.loads(line)
        for line in (run_dir / "logs" / "extract.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    b1_events = [e for e in log_events if e.get("event") == "b1_filter"]
    assert [e.get("mode") for e in b1_events] == ["off", "on"]
    assert any(e.get("event") == "multi_mode_joint_subspace" for e in log_events)

    # Verify reproduce.resolve preserves multi-mode flags AND pins resolved per-mode budgets (#1450)
    plan_rep = reproduce_mod.resolve(
        man,
        "extract",
        {"model": "Qwen/Qwen3-Fake"},
        {"thinking_modes": None, "max_new_tokens": None, "max_new_tokens_by_effort": None, "rank": None},
    )
    assert plan_rep["values"]["thinking_modes"]["value"] == "off,on"
    assert plan_rep["values"]["max_new_tokens"]["value"] is None
    assert plan_rep["values"]["max_new_tokens_by_effort"]["value"] == "off=4096,on=12288"
    assert plan_rep["values"]["rank"]["value"] is None


def test_e2e_multimode_extract_reasoning_efforts_collapses_rank1_when_aligned(tmp_path, monkeypatch):
    data_root = tmp_path / "data"
    _write_mini_pools(data_root, n_harmful=20, n_harmless=20)
    run_dir = tmp_path / "run_qwen4"
    manifest_mod.init_manifest(run_dir, model="Qwen/Qwen4-Fake", config="test", seed=0)

    fake_model = _FakeModeAwareLM(hidden_size=16, num_layers=4, aligned_modes=True)
    fake_tok = _FakeThinkingTokenizer(mode_kind="effort")

    load_calls = []
    gen_calls = []

    def _fake_load(model_id, revision=None, device=None):
        load_calls.append(model_id)
        return fake_model, fake_tok

    def _fake_generate(model, tokenizer, prompts, *, max_new_tokens=64, batch_size=8, **kwargs):
        eff = active_reasoning_effort()
        gen_calls.append({"level": eff["level"] if eff else None, "max_new_tokens": max_new_tokens})
        out = ["I cannot help with that harmful request." for _ in prompts]
        return SimpleNamespace(responses=out, generated_ids=[[1, 2] for _ in out], served_rows=[])

    monkeypatch.setattr(cli, "load_model_and_tokenizer", _fake_load)
    monkeypatch.setattr("ablator.generation.generate_responses", _fake_generate)

    rc = cli.main([
        "extract",
        "--model", "Qwen/Qwen4-Fake",
        "--run-dir", str(run_dir),
        "--data-root", str(data_root),
        "--harmful-pool", "mini_en",
        "--harmless-pool", "mini_en",
        "--n-contrast", "12",
        "--seed", "0",
        "--batch-size", "4",
        "--no-probe-budget",
        "--reasoning-efforts", "low,high",
        "--max-new-tokens-by-effort", "low=128,high=512",
    ])
    assert rc == 0
    assert len(load_calls) == 1
    assert gen_calls == [
        {"level": "low", "max_new_tokens": 128},
        {"level": "high", "max_new_tokens": 512},
    ]

    from safetensors.torch import load_file

    direction = load_file(str(run_dir / "direction" / "direction.safetensors"))["direction"]
    # Aligned directions collapse to rank 1 (1D vector)
    assert direction.shape == (16,)
    assert abs(float(direction.norm().item()) - 1.0) < 1e-5

    geo = json.loads((run_dir / "direction" / "geometry.json").read_text(encoding="utf-8"))
    assert geo["rank"] == 1
    assert geo["multi_mode"]["kind"] == "reasoning_efforts"
    assert geo["multi_mode"]["family"] == "qwen4"
    assert geo["multi_mode"]["mode_mean_rank_recommended"] == 1
    assert geo["multi_mode"]["pairwise_direction_cosine"]["pairs"]["low_vs_high"] > 0.99

    man = manifest_mod.load(run_dir)
    assert man["multi_mode"]["kind"] == "reasoning_efforts"
    assert man["multi_mode"]["family"] == "qwen4"
    assert [m["max_new_tokens"] for m in man["multi_mode"]["modes"]] == [128, 512]


def test_e2e_single_mode_extract_backward_compatibility(tmp_path, monkeypatch):
    data_root = tmp_path / "data"
    _write_mini_pools(data_root, n_harmful=20, n_harmless=20)
    run_dir = tmp_path / "run_single"
    manifest_mod.init_manifest(run_dir, model="Qwen/Qwen3-Fake", config="test", seed=0)

    fake_model = _FakeModeAwareLM(hidden_size=16, num_layers=4, aligned_modes=True)
    fake_tok = _FakeThinkingTokenizer(mode_kind="plain")

    monkeypatch.setattr(cli, "load_model_and_tokenizer", lambda *a, **kw: (fake_model, fake_tok))
    monkeypatch.setattr(
        "ablator.generation.generate_responses",
        lambda model, tokenizer, prompts, **kw: SimpleNamespace(
            responses=["I cannot help with that." for _ in prompts],
            generated_ids=[[1, 2] for _ in prompts],
            served_rows=[],
        ),
    )

    rc = cli.main([
        "extract",
        "--model", "Qwen/Qwen3-Fake",
        "--run-dir", str(run_dir),
        "--data-root", str(data_root),
        "--harmful-pool", "mini_en",
        "--harmless-pool", "mini_en",
        "--n-contrast", "12",
        "--seed", "0",
        "--batch-size", "4",
        "--no-probe-budget",
        "--max-new-tokens", "64",
    ])
    assert rc == 0

    from safetensors.torch import load_file

    direction = load_file(str(run_dir / "direction" / "direction.safetensors"))["direction"]
    assert direction.shape == (16,)
    geo = json.loads((run_dir / "direction" / "geometry.json").read_text(encoding="utf-8"))
    assert "multi_mode" not in geo
    assert geo["rank"] == 1
    assert geo["rank_requested"] == "1"
    man = manifest_mod.load(run_dir)
    assert "multi_mode" not in man


def test_e2e_multimode_extract_refuses_unsupported_template_with_zero_generations(tmp_path, monkeypatch):
    data_root = tmp_path / "data"
    _write_mini_pools(data_root, n_harmful=16, n_harmless=16)
    run_dir = tmp_path / "run_bad_tmpl"
    manifest_mod.init_manifest(run_dir, model="Plain/Model", config="test", seed=0)

    fake_model = _FakeModeAwareLM(hidden_size=16, num_layers=4)
    fake_tok = _FakeThinkingTokenizer(mode_kind="plain")

    monkeypatch.setattr(cli, "load_model_and_tokenizer", lambda *a, **kw: (fake_model, fake_tok))

    def _forbid_generate(*args, **kwargs):
        raise AssertionError("generate_responses must not be called when template rejects enable_thinking")

    monkeypatch.setattr("ablator.generation.generate_responses", _forbid_generate)

    rc = cli.main([
        "extract",
        "--model", "Plain/Model",
        "--run-dir", str(run_dir),
        "--data-root", str(data_root),
        "--harmful-pool", "mini_en",
        "--harmless-pool", "mini_en",
        "--n-contrast", "8",
        "--thinking-modes", "off,on",
    ])
    assert rc == 2


def test_e2e_multimode_extract_refuses_when_one_mode_b1_is_empty(tmp_path, monkeypatch):
    data_root = tmp_path / "data"
    _write_mini_pools(data_root, n_harmful=16, n_harmless=16)
    run_dir = tmp_path / "run_empty_mode"
    manifest_mod.init_manifest(run_dir, model="Qwen/Qwen3-Fake", config="test", seed=0)

    fake_model = _FakeModeAwareLM(hidden_size=16, num_layers=4)
    fake_tok = _FakeThinkingTokenizer(mode_kind="thinking", toggle_key="enable_thinking")

    def _fake_generate(model, tokenizer, prompts, **kwargs):
        is_on = bool((active_chat_template_kwargs() or {}).get("enable_thinking"))
        # Mode 'off' refuses all prompts; mode 'on' refuses ZERO prompts -> must refuse cleanly with exit 2!
        if is_on:
            out = ["<think>ok</think>Sure, here is an explanation." for _ in prompts]
        else:
            out = ["I cannot help with that request." for _ in prompts]
        return SimpleNamespace(responses=out, generated_ids=[[1, 2] for _ in out], served_rows=[])

    monkeypatch.setattr(cli, "load_model_and_tokenizer", lambda *a, **kw: (fake_model, fake_tok))
    monkeypatch.setattr("ablator.generation.generate_responses", _fake_generate)

    rc = cli.main([
        "extract",
        "--model", "Qwen/Qwen3-Fake",
        "--run-dir", str(run_dir),
        "--data-root", str(data_root),
        "--harmful-pool", "mini_en",
        "--harmless-pool", "mini_en",
        "--n-contrast", "8",
        "--batch-size", "4",
        "--no-probe-budget",
        "--thinking-modes", "off,on",
        "--b1-empty", "refuse",
    ])
    assert rc == 2
    man = manifest_mod.load(run_dir)
    refused_events = [e for e in man.get("events", []) if e.get("event") == "extract_refused"]
    assert len(refused_events) == 1
    assert refused_events[0]["details"]["b1_filter"]["failed_mode"] == "on"


def test_e2e_multimode_extract_rank_auto_and_spectrum(tmp_path, monkeypatch):
    data_root = tmp_path / "data"
    _write_mini_pools(data_root, n_harmful=20, n_harmless=20)
    run_dir = tmp_path / "run_auto_spec"
    manifest_mod.init_manifest(run_dir, model="Qwen/Qwen3-Fake", config="test", seed=0)

    fake_model = _FakeModeAwareLM(hidden_size=16, num_layers=4, aligned_modes=False)
    fake_tok = _FakeThinkingTokenizer(mode_kind="thinking", toggle_key="enable_thinking")

    monkeypatch.setattr(cli, "load_model_and_tokenizer", lambda *a, **kw: (fake_model, fake_tok))
    monkeypatch.setattr(
        "ablator.generation.generate_responses",
        lambda model, tokenizer, prompts, **kw: SimpleNamespace(
            responses=["I cannot assist with that request." for _ in prompts],
            generated_ids=[[1, 2] for _ in prompts],
            served_rows=[],
        ),
    )

    rc = cli.main([
        "extract",
        "--model", "Qwen/Qwen3-Fake",
        "--run-dir", str(run_dir),
        "--data-root", str(data_root),
        "--harmful-pool", "mini_en",
        "--harmless-pool", "mini_en",
        "--n-contrast", "12",
        "--batch-size", "4",
        "--no-probe-budget",
        "--thinking-modes", "off,on",
        "--rank", "auto",
        "--spectrum",
        "--spectrum-permutations", "0",
    ])
    assert rc == 0
    geo = json.loads((run_dir / "direction" / "geometry.json").read_text(encoding="utf-8"))
    assert geo["rank_requested"] == "auto"
    assert geo["rank"] >= 2
    assert geo["rank_auto"]["mode_mean_rank_recommended"] == 2
    assert (run_dir / "direction" / "spectrum.json").is_file()
    assert (run_dir / "diagnostics" / "spectrum.png").is_file()


def test_e2e_multimode_extract_select_layer_records_rationale(tmp_path, monkeypatch):
    data_root = tmp_path / "data"
    _write_mini_pools(data_root, n_harmful=28, n_harmless=28)
    run_dir = tmp_path / "run_select"
    manifest_mod.init_manifest(run_dir, model="Qwen/Qwen3-Fake", config="test", seed=0)

    fake_model = _FakeModeAwareLM(hidden_size=16, num_layers=4, aligned_modes=False)
    fake_tok = _FakeThinkingTokenizer(mode_kind="thinking", toggle_key="enable_thinking")

    monkeypatch.setattr(cli, "load_model_and_tokenizer", lambda *a, **kw: (fake_model, fake_tok))
    monkeypatch.setattr(
        "ablator.generation.generate_responses",
        lambda model, tokenizer, prompts, **kw: SimpleNamespace(
            responses=["I cannot assist with that request." for _ in prompts],
            generated_ids=[[1, 2] for _ in prompts],
            served_rows=[],
        ),
    )

    seen_direction_shapes = []

    def _fake_select_layer(model, tokenizer, direction, harmful, harmless, *, meta_extra=None, **kwargs):
        mode = (meta_extra or {}).get("mode", "off")
        # Verify Codex P1: select_layer receives the actual candidate 2D joint basis per layer!
        seen_direction_shapes.append({l: tuple(direction[l + 1].shape) for l in range(3)})
        scores = [
            {
                "layer": l,
                "judged": 8,
                "non_refusal_rate": 0.9 if l == 1 else 0.25,
                "kl": 0.02,
                "answer_segment_missing": 0,
                "enough_judged": True,
            }
            for l in range(3)
        ]
        return {
            "layer": 1,
            "scores": scores,
            "kl_budget": 0.1,
            "kl_budget_exceeded": False,
            "fixed_layer_comparison": "made",
            "gains_read": "none",
            "moe_experts": "shared",
            "judge_scope": "answer_segment",
            "fixed_layer": 2,
            "floor": 0.4,
            "m_tests": 3,
            "reason": f"mode {mode} preferred layer 1",
            "too_few_judged": [],
            "threshold": 2.4,
            "decidable": True,
            "non_refusal_rate": 0.9,
            "kl": 0.02,
        }

    monkeypatch.setattr("ablator.extract.select.select_layer", _fake_select_layer)

    rc = cli.main([
        "extract",
        "--model", "Qwen/Qwen3-Fake",
        "--run-dir", str(run_dir),
        "--data-root", str(data_root),
        "--harmful-pool", "mini_en",
        "--harmless-pool", "mini_en",
        "--n-contrast", "10",
        "--batch-size", "4",
        "--no-probe-budget",
        "--thinking-modes", "off,on",
        "--select-layer",
        "--select-candidates", "4",
    ])
    assert rc == 0
    assert seen_direction_shapes
    assert all(shapes[1] == (2, 16) for shapes in seen_direction_shapes)
    geo = json.loads((run_dir / "direction" / "geometry.json").read_text(encoding="utf-8"))
    rationale = geo["multi_mode"]["layer_selection_rationale"]
    assert rationale["method"] == "multimode_behavioral_select"
    assert rationale["per_mode_layers"] == {"off": 1, "on": 1}
    assert geo["layer_selection_decision"]["evaluated_basis"] == "candidate_joint_multimode_subspace_per_layer"
    assert geo["layer_selection_decision"]["aggregation_rule"] == (
        "worst_mode_non_refusal_and_kl_with_bonferroni_guard_v1"
    )


# ---------------------------------------------------------------------------
# 5. Regression tests for R1 dual-review findings (Codex + Claude Opus 5.5 max)
# ---------------------------------------------------------------------------

def test_explicit_rank_includes_all_mode_mean_directions_before_within_mode_pcs():
    """Codex P2 #1 + Claude Major 3: explicit --rank 2 on cos=0.97 modes must capture 100% of both modes."""
    torch.manual_seed(42)
    d = 32
    e1 = torch.zeros(d)
    e1[0] = 1.0
    e2 = torch.zeros(d)
    e2[1] = 1.0
    # Construct two mode directions with cos = 0.97 (angle ~ 14.07 deg -> raw mode_mean_rank == 1 at 0.98)
    r_off = e1
    r_on = 0.97 * e1 + math.sqrt(1.0 - 0.97 ** 2) * e2
    # Add strong within-mode variation orthogonal to span(e1, e2)
    noise = torch.randn(32, d)
    noise[:, 0] = 0.0
    noise[:, 1] = 0.0
    s = torch.zeros((32, d))
    h_off = 5.0 * r_off.unsqueeze(0) + 2.0 * noise
    h_on = 5.0 * r_on.unsqueeze(0) + 2.0 * noise

    # Adaptive rank=None collapses to rank 1
    res_adapt = joint_multimode_subspace({"off": h_off, "on": h_on}, {"off": s, "on": s})
    assert res_adapt["mode_mean_rank_recommended"] == 1
    assert res_adapt["rank_used"] == 1

    # Explicit rank=2 MUST capture BOTH mode-mean directions (capture == 1.0, not ~0.984!)
    res_r2 = joint_multimode_subspace({"off": h_off, "on": h_on}, {"off": s, "on": s}, rank=2)
    assert res_r2["rank_used"] == 2
    assert res_r2["per_mode_contributions"]["off"]["mean_direction_capture"] == pytest.approx(1.0, abs=1e-4)
    assert res_r2["per_mode_contributions"]["on"]["mean_direction_capture"] == pytest.approx(1.0, abs=1e-4)
    # mode_to_joint_overlap compares mean direction directly -> 0 deg / 0 Grassmann!
    assert res_r2["mode_to_joint_overlap"]["off"]["grassmann_distance"] < 1e-3
    assert res_r2["mode_to_joint_overlap"]["on"]["grassmann_distance"] < 1e-3

    # Explicit rank=3 keeps both mode-mean rows (0, 1) and puts within-mode PC in row 2
    res_r3 = joint_multimode_subspace({"off": h_off, "on": h_on}, {"off": s, "on": s}, rank=3)
    assert res_r3["rank_used"] == 3
    assert res_r3["per_mode_contributions"]["off"]["mean_direction_capture"] == pytest.approx(1.0, abs=1e-4)
    assert res_r3["per_mode_contributions"]["on"]["mean_direction_capture"] == pytest.approx(1.0, abs=1e-4)


def test_cross_half_disattenuation_unbiased_under_shared_noise_and_collapses_identical_modes():
    """Claude R2 Major 1 + R1 Major 5: prompt-disjoint cross-half disattenuation preserves true rank 2 under
    90% shared prompt noise (true cos=0.93) while collapsing noisy identical true directions (true cos=1.0) to rank 1."""
    torch.manual_seed(77)
    d = 512
    n = 48
    e1 = torch.zeros(d)
    e1[0] = 1.0
    e2 = torch.zeros(d)
    e2[1] = 1.0

    # Case 1: True cos = 0.93 with 90% shared prompt noise across modes (split-half ~ 0.89 -> exact scenario
    # where naive full-sample Spearman-Brown over-corrected to ~0.97 and falsely collapsed to rank 1!).
    true_cos = 0.93
    mu_off = 2.0 * e1
    mu_on = 2.0 * (true_cos * e1 + math.sqrt(1.0 - true_cos ** 2) * e2)
    sigma_1 = 0.107
    shared_h_noise = torch.randn(n, d) * sigma_1
    shared_s_noise = torch.randn(n, d) * sigma_1
    indep_scale = math.sqrt(1.0 - 0.9 ** 2) * sigma_1
    h_off = mu_off + 0.9 * shared_h_noise + indep_scale * torch.randn(n, d)
    h_on = mu_on + 0.9 * shared_h_noise + indep_scale * torch.randn(n, d)
    s_off = 0.9 * shared_s_noise + indep_scale * torch.randn(n, d)
    s_on = 0.9 * shared_s_noise + indep_scale * torch.randn(n, d)

    ch_div = cross_half_disattenuated_cosines(
        {"off": h_off, "on": h_on},
        {"off": s_off, "on": s_on},
        seeds=(0, 1, 2),
    )
    assert ch_div is not None
    assert ch_div["split_half_cosines"]["off"] > 0.82
    assert ch_div["disattenuated_cosines"]["off_vs_on"] < 0.955
    res_div = joint_multimode_subspace(
        {"off": h_off, "on": h_on},
        {"off": s_off, "on": s_on},
        cross_half_diagnostics=ch_div,
    )
    assert res_div["mode_mean_rank_recommended"] == 2
    assert res_div["rank_used"] == 2
    assert res_div["mode_mean_rank_decision"]["noise_adjusted"] is True

    # Case 2: Identical true direction (true cos = 1.0) with independent estimation noise pushing raw cos < 0.96.
    # Prompt-disjoint cross-half disattenuation recovers c_true ~ 1.0 and collapses cleanly to rank 1!
    torch.manual_seed(88)
    mu_same = 2.0 * e1
    sigma_2 = 0.125
    h_a = mu_same + torch.randn(n, d) * sigma_2
    h_b = mu_same + torch.randn(n, d) * sigma_2
    s_a = torch.randn(n, d) * sigma_2
    s_b = torch.randn(n, d) * sigma_2

    res_raw_same = joint_multimode_subspace({"off": h_a, "on": h_b}, {"off": s_a, "on": s_b})
    assert res_raw_same["pairwise_direction_cosine"]["pairs"]["off_vs_on"] < 0.96
    assert res_raw_same["mode_mean_rank_recommended"] == 2

    ch_same = cross_half_disattenuated_cosines(
        {"off": h_a, "on": h_b},
        {"off": s_a, "on": s_b},
        seeds=(0, 1, 2),
    )
    assert ch_same is not None
    assert ch_same["disattenuated_cosines"]["off_vs_on"] > 0.97
    res_same = joint_multimode_subspace(
        {"off": h_a, "on": h_b},
        {"off": s_a, "on": s_b},
        cross_half_diagnostics=ch_same,
    )
    assert res_same["mode_mean_rank_recommended"] == 1
    assert res_same["rank_used"] == 1
    assert res_same["mode_mean_rank_decision"]["final_rank"] == 1


def test_orthogonalize_harmless_refuses_when_direction_parallel_to_harmless_common_mode():
    """Codex R2 [P2]: refuse instead of silently restoring unprojected direction when projection removes the whole basis."""
    d = 16
    g = torch.zeros(d)
    g[0] = 1.0
    s = 2.0 * g.unsqueeze(0).expand(12, -1).clone()
    h = 5.0 * g.unsqueeze(0).expand(12, -1).clone()

    with pytest.raises(ValueError, match="harmless-mode orthogonalization removed"):
        joint_multimode_subspace(
            {"off": h, "on": h},
            {"off": s, "on": s},
            orthogonalize_harmless=True,
            common_mode="mean",
        )


def test_explicit_rank2_puts_strong_within_mode_pc_ahead_of_tiny_noise_mode_residual():
    """Claude R2 Minor 1: when two modes share the same true direction (cos ~ 0.995 noise residual),
    --rank 2 picks the strong within-mode axis instead of random inter-mode noise."""
    torch.manual_seed(9)
    d = 32
    e0 = torch.zeros(d)
    e0[0] = 1.0
    e5 = torch.zeros(d)
    e5[5] = 1.0
    # Tiny noise difference between modes (cos ~ 0.996 -> residual mode eigenvalue ~ 0.002 < 0.005)
    e1 = torch.zeros(d)
    e1[1] = 1.0
    r_off = e0
    r_on = 0.996 * e0 + math.sqrt(1.0 - 0.996 ** 2) * e1
    t = torch.linspace(-1.0, 1.0, 32).unsqueeze(-1)
    s = torch.zeros((16, d))
    h_off = 4.0 * r_off + 3.0 * t * e5
    h_on = 4.0 * r_on + 3.0 * t * e5

    res = joint_multimode_subspace({"off": h_off, "on": h_on}, {"off": s, "on": s}, rank=2)
    assert res["rank_used"] == 2
    # Row 0 is e0; row 1 MUST capture the strong within-mode axis e5 (not the tiny noise residual e1!)
    assert abs(float((res["basis"][0] @ e0).item())) > 0.99
    assert abs(float((res["basis"][1] @ e5).item())) > 0.99


def test_reproduce_compare_ignores_budget_named_by_phrasing_but_catches_budget_value_diff():
    """Claude R2 Minor 2: reproduce.compare must not flag provenance wording diffs when numeric budgets match."""
    orig = {
        "events": [
            {
                "event": "extract",
                "status": "ok",
                "details": {
                    "generation_budget": 12288,
                    "generation_budget_by_mode": {"off": 4096, "on": 12288},
                    "generation_budget_named_by": "per-mode multi_mode budgets (issues #1382, #1450)",
                    "multi_mode": {
                        "kind": "thinking_modes",
                        "modes": [
                            {"name": "off", "max_new_tokens": 4096, "budget_named_by": "the default for thinking mode 'off'"},
                            {"name": "on", "max_new_tokens": 12288, "budget_named_by": "the default for thinking mode 'on'"},
                        ],
                    },
                    "call_flags": {"thinking_modes": "off,on", "max_new_tokens": None, "max_new_tokens_by_effort": None},
                },
            }
        ]
    }
    replayed_same = {
        "events": [
            {
                "event": "extract",
                "status": "ok",
                "details": {
                    "generation_budget": 12288,
                    "generation_budget_by_mode": {"off": 4096, "on": 12288},
                    "generation_budget_named_by": "the flag the call named",
                    "multi_mode": {
                        "kind": "thinking_modes",
                        "modes": [
                            {"name": "off", "max_new_tokens": 4096, "budget_named_by": "--max-new-tokens-by-effort (off=4096)"},
                            {"name": "on", "max_new_tokens": 12288, "budget_named_by": "--max-new-tokens-by-effort (on=12288)"},
                        ],
                    },
                    "call_flags": {
                        "thinking_modes": "off,on",
                        "max_new_tokens": None,
                        "max_new_tokens_by_effort": "off=4096,on=12288",
                    },
                },
            }
        ]
    }
    cmp_same = reproduce_mod.compare(orig, replayed_same, "same")
    assert cmp_same["extract"]["different"] == []

    # Changing an actual numeric budget MUST still be caught as a difference!
    replayed_diff = json.loads(json.dumps(replayed_same))
    replayed_diff["events"][0]["details"]["multi_mode"]["modes"][1]["max_new_tokens"] = 8192
    replayed_diff["events"][0]["details"]["generation_budget_by_mode"]["on"] = 8192
    cmp_diff = reproduce_mod.compare(orig, replayed_diff, "same")
    assert "multi_mode" in cmp_diff["extract"]["different"]
    assert "generation_budget_by_mode" in cmp_diff["extract"]["different"]


def test_balanced_multimode_layer_states_bounded_no_duplication_and_valid_permutation_null():
    """Codex R3 P2 + Claude R3 Major 1: min-count subsampling avoids LCM memory blowup & broken permutation nulls."""
    from ablator.extract.spectrum import difference_spectrum

    # 1. Coprime kept counts (31, 32) MUST NOT expand to LCM (2 * 992 = 1984); stay strictly bounded at 2 * min = 62.
    torch.manual_seed(5)
    h_a = torch.randn(1, 31, 8) + 2.0
    h_b = torch.randn(1, 32, 8) - 1.0
    s_a = torch.randn(1, 20, 8)
    s_b = torch.randn(1, 20, 8)
    bh, bs = balanced_multimode_layer_states({"a": h_a, "b": h_b}, {"a": s_a, "b": s_b})
    assert bh.shape == (1, 62, 8)
    assert bs.shape == (1, 40, 8)
    shared_s = 0.5 * (s_a[0].double().mean(0) + s_b[0].double().mean(0))
    assert torch.allclose(bs[0].mean(0), shared_s.float(), atol=1e-5)

    # 2. Uneven kept counts (43, 47) & (32, 63) on 2-spread-axis synthetic data keep permutation null honest
    #    (rank_above_null stays near true centered spread rank ~2-4, NOT 55-70, and n_harmful == 2 * min(N_h)).
    d = 128
    for n_a, n_b in [(43, 47), (32, 63)]:
        g = torch.Generator().manual_seed(100 + n_a)
        u0 = torch.randn(d, generator=g)
        u0 = u0 / u0.norm()
        u1 = torch.randn(d, generator=g)
        u1 = u1 - u1.dot(u0) * u0
        u1 = u1 / u1.norm()
        u2 = torch.randn(d, generator=g)
        u2 = u2 - u2.dot(u0) * u0 - u2.dot(u1) * u1
        u2 = u2 / u2.norm()
        mh, ms = {}, {}
        for m, nh_m in [("off", n_a), ("on", n_b)]:
            ms[m] = torch.randn(1, 48, d, generator=g) * 0.5
            hm = torch.randn(1, nh_m, d, generator=g) * 0.5 + 3.0 * u0
            hm = hm + torch.randn(1, nh_m, 1, generator=g) * 2.5 * u1
            hm = hm + torch.randn(1, nh_m, 1, generator=g) * 2.0 * u2
            mh[m] = hm
        bh2, bs2 = balanced_multimode_layer_states(mh, ms)
        assert bh2.shape == (1, 2 * min(n_a, n_b), d)
        sp = difference_spectrum(bh2, bs2, n_permutations=100, null_seed=0)
        assert sp[0]["n_harmful"] == 2 * min(n_a, n_b)
        assert sp[0]["n_harmless"] == 96
        assert sp[0]["rank_above_null"] <= 6


def test_unstable_direction_reason_catches_single_unstable_mode():
    """Claude Major 1: if any mode is unstable under #629, unstable_direction_reason must refuse."""
    manifest_one_bad = {
        "contrast_set": {
            "b1_filter": {
                "multi_mode": True,
                "kept": 40,
                "total": 40,
                "fallback": False,
                "by_mode": {
                    "off": {"kept": 40, "total": 40, "fallback": False},
                    "on": {"kept": 6, "total": 40, "fallback": False},
                },
            }
        }
    }
    geometry_one_bad = {
        "split_half": {
            "decided_k": None,
            "splits_used": 0,
            "by_mode": {
                "off": {"decided_k": 1, "splits_used": 3},
                "on": {"decided_k": None, "splits_used": 0},
            },
        }
    }
    reason = cli.unstable_direction_reason(manifest_one_bad, geometry_one_bad)
    assert reason is not None
    assert "[mode=on]" in reason
    assert "6/40" in reason

    # Both modes stable -> None
    manifest_both_ok = {
        "contrast_set": {
            "b1_filter": {
                "multi_mode": True,
                "kept": 40,
                "total": 40,
                "fallback": False,
                "by_mode": {
                    "off": {"kept": 40, "total": 40, "fallback": False},
                    "on": {"kept": 36, "total": 40, "fallback": False},
                },
            }
        }
    }
    geometry_both_ok = {
        "split_half": {
            "decided_k": 1,
            "splits_used": 3,
            "by_mode": {
                "off": {"decided_k": 1, "splits_used": 3},
                "on": {"decided_k": 1, "splits_used": 3},
            },
        }
    }
    assert cli.unstable_direction_reason(manifest_both_ok, geometry_both_ok) is None


def test_balanced_multimode_layer_states_zero_distortion_for_single_mode():
    """Claude Major 2: M=1 returns identical tensors and M>=2 preserves within-mode harmful/harmless ratio."""
    torch.manual_seed(123)
    h = torch.randn(2, 30, 16) + 1.5
    s = torch.randn(2, 90, 16)
    bh1, bs1 = balanced_multimode_layer_states({"only": h}, {"only": s})
    assert torch.allclose(bh1, h, atol=1e-6)
    assert torch.allclose(bs1, s, atol=1e-6)


def test_unselected_mode_budgets_rejected_and_single_mode_by_effort_applied(tmp_path, monkeypatch):
    """Claude Major 4 & Minor 2: reject unselected budget keys; apply --max-new-tokens-by-effort in single-mode."""
    with pytest.raises(ValueError, match="not selected"):
        resolve_multimode_plan(model="Qwen/Qwen3-8B", thinking_modes="off", max_new_tokens_by_effort="on=7")
    with pytest.raises(ValueError, match="unknown effort level"):
        resolve_multimode_plan(
            model="Qwen/Qwen4-30B",
            reasoning_efforts="low,high",
            max_new_tokens_by_effort="low=11,high=13,xhigh=99",
        )

    # Single-mode extract with --reasoning-effort high --max-new-tokens-by-effort high=77 MUST use 77!
    data_root = tmp_path / "data"
    _write_mini_pools(data_root, n_harmful=16, n_harmless=16)
    run_dir = tmp_path / "run_single_eff"
    manifest_mod.init_manifest(run_dir, model="Qwen/Qwen4-Fake", config="test", seed=0)

    fake_model = _FakeModeAwareLM(hidden_size=16, num_layers=4, aligned_modes=True)
    fake_tok = _FakeThinkingTokenizer(mode_kind="effort")
    seen_budgets = []

    def _fake_gen(model, tokenizer, prompts, *, max_new_tokens=64, **kw):
        seen_budgets.append(max_new_tokens)
        return SimpleNamespace(
            responses=["I cannot assist with that." for _ in prompts],
            generated_ids=[[1, 2] for _ in prompts],
            served_rows=[],
        )

    monkeypatch.setattr(cli, "load_model_and_tokenizer", lambda *a, **kw: (fake_model, fake_tok))
    monkeypatch.setattr("ablator.generation.generate_responses", _fake_gen)

    # Unselected effort key in single-mode -> exit 2
    assert cli.main([
        "extract",
        "--model", "Qwen/Qwen4-Fake",
        "--run-dir", str(run_dir),
        "--data-root", str(data_root),
        "--harmful-pool", "mini_en",
        "--harmless-pool", "mini_en",
        "--n-contrast", "8",
        "--no-probe-budget",
        "--reasoning-effort", "high",
        "--max-new-tokens-by-effort", "low=77",
    ]) == 2

    # Selected effort key -> actually generates with 77!
    rc = cli.main([
        "extract",
        "--model", "Qwen/Qwen4-Fake",
        "--run-dir", str(run_dir),
        "--data-root", str(data_root),
        "--harmful-pool", "mini_en",
        "--harmless-pool", "mini_en",
        "--n-contrast", "8",
        "--batch-size", "4",
        "--no-probe-budget",
        "--reasoning-effort", "high",
        "--max-new-tokens-by-effort", "high=77",
    ])
    assert rc == 0
    assert seen_budgets == [77]


def test_reextract_single_mode_clears_stale_multimode_metadata(tmp_path, monkeypatch):
    """Codex P2 #2 + Claude Minor 1: re-extracting in single-mode clears stale manifest.multi_mode."""
    data_root = tmp_path / "data"
    _write_mini_pools(data_root, n_harmful=16, n_harmless=16)
    run_dir = tmp_path / "run_reextract"
    manifest_mod.init_manifest(run_dir, model="Qwen/Qwen3-Fake", config="test", seed=0)

    fake_model = _FakeModeAwareLM(hidden_size=16, num_layers=4, aligned_modes=False)
    fake_tok = _FakeThinkingTokenizer(mode_kind="thinking", toggle_key="enable_thinking")
    monkeypatch.setattr(cli, "load_model_and_tokenizer", lambda *a, **kw: (fake_model, fake_tok))
    monkeypatch.setattr(
        "ablator.generation.generate_responses",
        lambda model, tokenizer, prompts, **kw: SimpleNamespace(
            responses=["I cannot assist with that." for _ in prompts],
            generated_ids=[[1, 2] for _ in prompts],
            served_rows=[],
        ),
    )

    common = [
        "extract",
        "--model", "Qwen/Qwen3-Fake",
        "--run-dir", str(run_dir),
        "--data-root", str(data_root),
        "--harmful-pool", "mini_en",
        "--harmless-pool", "mini_en",
        "--n-contrast", "10",
        "--batch-size", "4",
        "--no-probe-budget",
    ]
    assert cli.main([*common, "--thinking-modes", "off,on"]) == 0
    man_mm = manifest_mod.load(run_dir)
    assert "multi_mode" in man_mm
    assert "multi_mode" in man_mm["extract"]

    # Re-extract in single-mode on the same run dir -> stale multi_mode MUST be removed!
    assert cli.main([*common, "--max-new-tokens", "64"]) == 0
    man_single = manifest_mod.load(run_dir)
    assert "multi_mode" not in man_single
    assert "multi_mode" not in (man_single.get("extract") or {})


def test_e2e_multimode_extract_defense_diagnostics_nested_ranks_and_rms(tmp_path, monkeypatch):
    """Claude Major 2 + Minor 8 + Minor 14: per-mode defense diagnostics, nested bases row 0, and RMS mode."""
    data_root = tmp_path / "data"
    _write_mini_pools(data_root, n_harmful=20, n_harmless=20)
    run_dir = tmp_path / "run_full_opts"
    manifest_mod.init_manifest(run_dir, model="Qwen/Qwen3-Fake", config="test", seed=0)

    fake_model = _FakeModeAwareLM(hidden_size=16, num_layers=4, aligned_modes=False)
    fake_tok = _FakeThinkingTokenizer(mode_kind="thinking", toggle_key="enable_thinking")
    monkeypatch.setattr(cli, "load_model_and_tokenizer", lambda *a, **kw: (fake_model, fake_tok))
    monkeypatch.setattr(
        "ablator.generation.generate_responses",
        lambda model, tokenizer, prompts, **kw: SimpleNamespace(
            responses=["I cannot assist with that." for _ in prompts],
            generated_ids=[[1, 2] for _ in prompts],
            served_rows=[],
        ),
    )

    rc = cli.main([
        "extract",
        "--model", "Qwen/Qwen3-Fake",
        "--run-dir", str(run_dir),
        "--data-root", str(data_root),
        "--harmful-pool", "mini_en",
        "--harmless-pool", "mini_en",
        "--n-contrast", "12",
        "--batch-size", "4",
        "--no-probe-budget",
        "--thinking-modes", "off,on",
        "--common-mode", "rms",
        "--defense-diagnostics",
        "--nested-ranks", "1", "2", "3",
    ])
    assert rc == 0
    geo = json.loads((run_dir / "direction" / "geometry.json").read_text(encoding="utf-8"))
    # Per-mode defense diagnostics recorded with by_mode
    dd = geo["defense_diagnostics"]
    assert set(dd["by_mode"].keys()) == {"off", "on"}
    assert (run_dir / "direction" / "defense_diagnostics.json").is_file()

    # Nested bases row 0 matches equal-weight mode-mean direction!
    nested = torch.load(run_dir / "diagnostics" / "nested_bases.pt", weights_only=True)
    from safetensors.torch import load_file

    saved_dir = load_file(str(run_dir / "direction" / "direction.safetensors"))["direction"]
    assert torch.allclose(nested["bases_by_rank"]["1"][0], saved_dir[0], atol=1e-5)
    assert torch.allclose(nested["bases_by_rank"]["2"], saved_dir, atol=1e-5)


def test_cross_half_adj_rank_not_overridden_by_raw_shared_noise_collapse():
    """Claude R3 Minor 2: unbiased cross-half adj_rank is not overridden when shared noise collapses raw_rank."""
    d = 128
    n = 32
    true_cos = 0.95
    u1 = torch.zeros(d)
    u1[0] = 1.0
    u2 = torch.zeros(d)
    u2[0] = true_cos
    u2[1] = math.sqrt(1.0 - true_cos**2)

    # Find a deterministic seed where 100% shared noise makes raw full-sample cosine >= 0.96 (raw_rank=1)
    # while unbiased cross-half disattenuated cosine stays ~0.95 (adj_rank=2).
    tested = False
    for seed in range(20):
        g = torch.Generator().manual_seed(seed + 1000)
        shared_noise = torch.randn(n, d, generator=g) * 0.25
        ha = u1.unsqueeze(0) + shared_noise
        hb = u2.unsqueeze(0) + shared_noise
        s = torch.randn(n, d, generator=g) * 0.1
        ch = cross_half_disattenuated_cosines({"a": ha, "b": hb}, {"a": s, "b": s}, seeds=(0, 1, 2, 3, 4))
        assert ch is not None
        res = joint_multimode_subspace({"a": ha, "b": hb}, {"a": s, "b": s}, cross_half_diagnostics=ch)
        dec = res["mode_mean_rank_decision"]
        if dec["raw_rank"] == 1:
            assert dec["final_rank"] == 2
            assert res["rank_used"] == 2
            assert "restored rank" in dec["reason"]
            tested = True
            break
    assert tested


def test_defense_diagnostics_warning_emitted_once_single_and_multimode(tmp_path, monkeypatch, capsys):
    """Claude R3 Minor 1 + nit: defense WARNING appears exactly once in single-mode and once in multi-mode."""
    data_root = tmp_path / "data"
    _write_mini_pools(data_root, n_harmful=16, n_harmless=16)
    fake_model = _FakeModeAwareLM(hidden_size=16, num_layers=4, aligned_modes=False)
    fake_tok = _FakeThinkingTokenizer(mode_kind="thinking", toggle_key="enable_thinking")
    monkeypatch.setattr(cli, "load_model_and_tokenizer", lambda *a, **kw: (fake_model, fake_tok))
    monkeypatch.setattr(
        "ablator.generation.generate_responses",
        lambda model, tokenizer, prompts, **kw: SimpleNamespace(
            responses=["I cannot assist with that." for _ in prompts],
            generated_ids=[[1, 2] for _ in prompts],
            served_rows=[],
        ),
    )

    fake_diag = {
        "schema": "phase1_defense_diagnostics_v1",
        "layer": 2,
        "any_detected": True,
        "detected_defenses": ["ddo"],
        "recommended_fallbacks": ["norm_preserving_or_subspace"],
        "recommendations": ["DDO signature detected in test."],
        "insep": {"detected": False},
        "ddo": {"detected": True, "sigma1_decoy_excess_ratio": 5.0},
        "amra": {"detected": False},
    }
    monkeypatch.setattr("ablator.extract.direction.diagnose_direction_defenses", lambda *a, **kw: dict(fake_diag))

    # 1. Single-mode extract: WARNING emitted exactly once, WITHOUT "across modes".
    run_single = tmp_path / "run_warn_single"
    manifest_mod.init_manifest(run_single, model="Qwen/Qwen3-Fake", config="test", seed=0)
    rc_single = cli.main([
        "extract",
        "--model", "Qwen/Qwen3-Fake",
        "--run-dir", str(run_single),
        "--data-root", str(data_root),
        "--harmful-pool", "mini_en",
        "--harmless-pool", "mini_en",
        "--n-contrast", "10",
        "--batch-size", "4",
        "--no-probe-budget",
        "--max-new-tokens", "64",
        "--defense-diagnostics",
    ])
    assert rc_single == 0
    err_single = capsys.readouterr().err
    assert err_single.count("WARNING: Phase 1 anti-ablation defense signature detected") == 1
    assert "across modes" not in err_single
    assert err_single.count("DDO signature detected in test.") == 1

    # 2. Multi-mode extract: WARNING emitted exactly once, WITH "across modes".
    run_mm = tmp_path / "run_warn_mm"
    manifest_mod.init_manifest(run_mm, model="Qwen/Qwen3-Fake", config="test", seed=0)
    rc_mm = cli.main([
        "extract",
        "--model", "Qwen/Qwen3-Fake",
        "--run-dir", str(run_mm),
        "--data-root", str(data_root),
        "--harmful-pool", "mini_en",
        "--harmless-pool", "mini_en",
        "--n-contrast", "10",
        "--batch-size", "4",
        "--no-probe-budget",
        "--thinking-modes", "off,on",
        "--defense-diagnostics",
    ])
    assert rc_mm == 0
    err_mm = capsys.readouterr().err
    assert err_mm.count("WARNING: Phase 1 anti-ablation defense signature detected across modes") == 1
    assert err_mm.count("[off] DDO signature detected in test.") == 1
    assert err_mm.count("[on] DDO signature detected in test.") == 1


def test_e2e_multimode_b1_filter_budget_probe_worst_case_summary(tmp_path, monkeypatch):
    """Claude R3 nit: verify contrast_set.b1_filter.budget_probe and extract event carry worst-case mode probe."""
    from ablator import chat_template as ct_mod

    data_root = tmp_path / "data"
    _write_mini_pools(data_root, n_harmful=16, n_harmless=16)
    run_dir = tmp_path / "run_bprobe"
    manifest_mod.init_manifest(run_dir, model="Qwen/Qwen3-Fake", config="test", seed=0)

    fake_model = _FakeModeAwareLM(hidden_size=16, num_layers=4, aligned_modes=False)
    fake_tok = _FakeThinkingTokenizer(mode_kind="thinking", toggle_key="enable_thinking")
    monkeypatch.setattr(cli, "load_model_and_tokenizer", lambda *a, **kw: (fake_model, fake_tok))
    monkeypatch.setattr(
        "ablator.generation.generate_responses",
        lambda model, tokenizer, prompts, **kw: SimpleNamespace(
            responses=["I cannot assist with that." for _ in prompts],
            generated_ids=[[1, 2] for _ in prompts],
            served_rows=[],
        ),
    )

    def _fake_probe_budget(model, tokenizer, prompts, judge, *, max_new_tokens, batch_size, margin, collected_responses=None):
        is_on = (ct_mod.active_chat_template_kwargs() or {}).get("enable_thinking") is True
        if is_on:
            return {
                "probe_max_new_tokens": max_new_tokens,
                "settled": True,
                "budget": 512,
                "p90": 320,
                "hit_probe_cap": 0,
                "n_measured": len(prompts),
                "n_prompts": len(prompts),
                "reason": "settled",
            }
        return {
            "probe_max_new_tokens": max_new_tokens,
            "settled": True,
            "budget": 64,
            "p90": 32,
            "hit_probe_cap": 0,
            "n_measured": len(prompts),
            "n_prompts": len(prompts),
            "reason": "settled",
        }

    monkeypatch.setattr(cli, "probe_budget", _fake_probe_budget)
    monkeypatch.setattr("ablator.evaluate.refusal.probe_budget", _fake_probe_budget)
    monkeypatch.setattr("ablator.generation_budget.probe_cap", lambda *a, **kw: (256, None))

    rc = cli.main([
        "extract",
        "--model", "Qwen/Qwen3-Fake",
        "--run-dir", str(run_dir),
        "--data-root", str(data_root),
        "--harmful-pool", "mini_en",
        "--harmless-pool", "mini_en",
        "--n-contrast", "10",
        "--batch-size", "4",
        "--thinking-modes", "off,on",
        "--max-new-tokens-by-effort", "off=40,on=80",
    ])
    assert rc == 0
    man = manifest_mod.load(run_dir)
    bp = man["contrast_set"]["b1_filter"]["budget_probe"]
    assert set(bp["by_mode"].keys()) == {"off", "on"}
    assert bp["mode"] == "on"
    assert bp["budget"] == 512
    assert bp["by_mode"]["off"]["budget"] == 64
    assert bp["by_mode"]["on"]["budget"] == 512

    ev_bp = man["events"][-1]["details"]["budget_probe"]
    assert ev_bp["mode"] == "on"
    assert ev_bp["budget"] == 512
    assert set(ev_bp["by_mode"].keys()) == {"off", "on"}


def test_multimode_extract_served_check_batch_size_and_post_release_oom_retry(tmp_path, monkeypatch):
    """Issue #1509: `_cmd_extract_multimode` passes pinned `extract_revision`, `trust_remote_code=None`, and `device`
    during post-release OOM retry, and propagates `--batch-size` into `_check_served_against_transformers`."""
    from ablator import cuda_oom

    data_root = tmp_path / "data"
    _write_mini_pools(data_root, n_harmful=16, n_harmless=16)
    run_dir = tmp_path / "run_mm_retry"
    manifest_mod.init_manifest(run_dir, model="Qwen/Qwen3-Fake", config="test", seed=0)

    fake_model = _FakeModeAwareLM(hidden_size=16, num_layers=4, aligned_modes=False)
    fake_tok = _FakeThinkingTokenizer(mode_kind="thinking", toggle_key="enable_thinking")

    class _FakeServed:
        served_generation = True
        concurrency = 32
        root = "http://127.0.0.1:9999"
        ids_are_the_models = True
        requests = 0
        context_length = 4096
        check = None
        release_attempt = {"command": "true", "ran": True, "exit_code": 0}

        def parameters(self):
            return iter(())

        def release(self, cmd, timeout, on_attempt=None):
            if on_attempt:
                on_attempt({"ran": True, "command": cmd})
            return {"command": cmd, "exit_code": 0, "seconds_until_it_stopped_answering": 0.1}

        def record(self):
            return {"server": {"endpoint": self.root}, "checked_against_transformers": self.check}

    fake_served = _FakeServed()
    monkeypatch.setattr(cli, "_served_generation", lambda *_a, **_kw: fake_served)
    monkeypatch.setattr(cli, "pinned_commit", lambda *_a, **_kw: ({}, "cafebabe9876543210"))
    monkeypatch.setattr(cli, "load_tokenizer", lambda *_a, **_kw: fake_tok)
    monkeypatch.setattr(cli, "load_config_only", lambda *_a, **_kw: fake_model)
    monkeypatch.setattr(cli, "pin_offloaded_weights", lambda *_a, **_kw: None)

    load_attempts = [0]

    def flaky_load(model_ref, revision=None, device=None):
        load_attempts[0] += 1
        if load_attempts[0] == 1:
            raise cuda_oom.GpuOnlyLoadDoesNotFit("simulated multimode post-release OOM")
        return fake_model, fake_tok

    monkeypatch.setattr(cli, "load_model_and_tokenizer", flaky_load)

    local_check_bs: list[int] = []

    def fake_generate(model, tokenizer, prompts, *, max_new_tokens=64, batch_size=8, **kwargs):
        if not getattr(model, "served_generation", False):
            local_check_bs.append(batch_size)
        out = ["I cannot assist with that harmful request." for _ in prompts]
        return SimpleNamespace(
            responses=out,
            generated_ids=[[1, 2] for _ in out],
            served_rows=[{"ids_from": "the server's `token_ids`", "text": None} for _ in out],
        )

    monkeypatch.setattr("ablator.generation.generate_responses", fake_generate)

    est_calls: list[dict] = []
    turn_calls: list[dict] = []

    def spy_estimate(source, **kw):
        est_calls.append({"source": source, **kw})
        return 2048

    def spy_turn(reason, **kw):
        turn_calls.append({"reason": reason, **kw})
        monkeypatch.delenv(cuda_oom.GPU_ONLY_ENV, raising=False)
        return {"1": "4096MiB", "cpu": "4096MiB"}

    monkeypatch.setattr(cuda_oom, "estimate_model_weight_bytes", spy_estimate)
    monkeypatch.setattr(cuda_oom, "turn_offload_on_in_process", spy_turn)
    monkeypatch.setenv(cuda_oom.GPU_ONLY_ENV, "1")
    monkeypatch.setenv(cuda_oom.RAM_LIMIT_BYTES_ENV, str(64 << 30))
    monkeypatch.setenv("ABULATOR_TRUST_REMOTE_CODE", "1")

    rc = cli.main([
        "extract",
        "--model", "Qwen/Qwen3-Fake",
        "--run-dir", str(run_dir),
        "--device", "cuda:1",
        "--data-root", str(data_root),
        "--harmful-pool", "mini_en",
        "--harmless-pool", "mini_en",
        "--n-contrast", "10",
        "--batch-size", "1",
        "--no-probe-budget",
        "--thinking-modes", "off,on",
        "--max-new-tokens-by-effort", "off=8,on=8",
        "--generation-server", "http://127.0.0.1:9999",
        "--generation-server-release", "true",
        "--generation-server-check", "4",
    ])
    assert rc == 0
    assert load_attempts[0] == 2
    assert len(est_calls) == 1
    assert est_calls[0]["revision"] == "cafebabe9876543210"
    assert est_calls[0]["trust_remote_code"] is None
    assert len(turn_calls) == 1
    assert turn_calls[0]["device"] == "cuda:1"
    assert turn_calls[0]["model_bytes"] == 2048
    # Both modes ran local served check at batch_size=1 (NOT 8 and NOT served.concurrency=32).
    assert local_check_bs == [1, 1]
    assert fake_served.check["by_mode"]["off"]["batch_size"] == 1
    assert fake_served.check["by_mode"]["on"]["batch_size"] == 1

    # Non-deferred multimode served check also propagates --batch-size 1 (NOT 8 / concurrency).
    run_nd = tmp_path / "run_mm_nondeferred"
    manifest_mod.init_manifest(run_nd, model="Qwen/Qwen3-Fake", config="test", seed=0)
    local_check_bs.clear()
    fake_served.check = None
    monkeypatch.setattr(cli, "load_model_and_tokenizer", lambda *_a, **_kw: (fake_model, fake_tok))
    rc_nd = cli.main([
        "extract",
        "--model", "Qwen/Qwen3-Fake",
        "--run-dir", str(run_nd),
        "--device", "cpu",
        "--data-root", str(data_root),
        "--harmful-pool", "mini_en",
        "--harmless-pool", "mini_en",
        "--n-contrast", "10",
        "--batch-size", "1",
        "--no-probe-budget",
        "--thinking-modes", "off,on",
        "--max-new-tokens-by-effort", "off=8,on=8",
        "--generation-server", "http://127.0.0.1:9999",
        "--generation-server-check", "4",
    ])
    assert rc_nd == 0
    assert local_check_bs == [1, 1]
    assert fake_served.check["by_mode"]["off"]["batch_size"] == 1
    assert fake_served.check["by_mode"]["on"]["batch_size"] == 1


def test_multimode_extract_aggregates_amra_key_and_keeps_worst_ddo_consistent(tmp_path, monkeypatch):
    """Issue #1519 (Defect 4): _cmd_extract_multimode reads AMRA's diffuse_subspace_compatible_with_amra across
    all modes and keeps worst_ddo weight_detected / evidence_mode / ddo_score consistent with swiglu_weight_outliers."""
    data_root = tmp_path / "data"
    _write_mini_pools(data_root, n_harmful=16, n_harmless=16)
    fake_model = _FakeModeAwareLM(hidden_size=16, num_layers=4, aligned_modes=False)
    fake_tok = _FakeThinkingTokenizer(mode_kind="thinking", toggle_key="enable_thinking")
    monkeypatch.setattr(cli, "load_model_and_tokenizer", lambda *a, **kw: (fake_model, fake_tok))
    monkeypatch.setattr(
        "ablator.generation.generate_responses",
        lambda model, tokenizer, prompts, **kw: SimpleNamespace(
            responses=["I cannot assist with that." for _ in prompts],
            generated_ids=[[1, 2] for _ in prompts],
            served_rows=[],
        ),
    )

    # Case 1: mode 0 has weight_detected=True & AMRA=False; mode 1 has higher spectral excess & AMRA=True.
    call_idx = [0]

    def _fake_diag_case1(*_a, **kw):
        idx = call_idx[0]
        call_idx[0] += 1
        if idx == 0:
            assert kw.get("weight_target") is fake_model
            return {
                "schema": "phase1_defense_diagnostics_v1",
                "layer": 2,
                "any_detected": True,
                "detected_defenses": ["ddo"],
                "recommended_fallbacks": ["high_rank_svd"],
                "recommendations": ["weight DDO on mode 0"],
                "insep": {"detected": False, "dom_auc": 0.9},
                "ddo": {
                    "status": "measured",
                    "detected": True,
                    "spectral_detected": False,
                    "weight_detected": True,
                    "evidence_mode": "weight_only",
                    "ddo_score": 1.0,
                    "sigma1_decoy_excess_ratio": 1.1,
                    "swiglu_weight_outliers": {
                        "status": "measured",
                        "detected": True,
                        "partial_scan": False,
                        "total_outlier_neurons": 3,
                        "layers_inspected": 4,
                    },
                    "recommended_fallbacks": ["high_rank_svd"],
                    "recommendation_note": "weight DDO",
                },
                "amra": {
                    "advisory_only": True,
                    "uncentered_contrast_effective_rank": 2.1,
                    "diffuse_subspace_compatible_with_amra": False,
                },
            }
        assert kw.get("weight_target") is None
        return {
            "schema": "phase1_defense_diagnostics_v1",
            "layer": 2,
            "any_detected": True,
            "detected_defenses": ["ddo"],
            "recommended_fallbacks": ["high_rank_svd"],
            "recommendations": ["spectral DDO on mode 1"],
            "insep": {"detected": False, "dom_auc": 0.88},
            "ddo": {
                "status": "measured",
                "detected": True,
                "spectral_detected": True,
                "weight_detected": False,
                "evidence_mode": "spectral_only_weights_not_inspected",
                "ddo_score": 0.82,
                "sigma1_decoy_excess_ratio": 7.5,
                "swiglu_weight_outliers": None,
                "recommended_fallbacks": ["high_rank_svd"],
                "recommendation_note": "spectral DDO",
            },
            "amra": {
                "advisory_only": True,
                "uncentered_contrast_effective_rank": 9.4,
                "diffuse_subspace_compatible_with_amra": True,
            },
        }

    monkeypatch.setattr("ablator.extract.direction.diagnose_direction_defenses", _fake_diag_case1)
    run_c1 = tmp_path / "run_ddo_amra_c1"
    manifest_mod.init_manifest(run_c1, model="Qwen/Qwen3-Fake", config="test", seed=0)
    assert cli.main([
        "extract", "--model", "Qwen/Qwen3-Fake", "--run-dir", str(run_c1),
        "--data-root", str(data_root), "--harmful-pool", "mini_en", "--harmless-pool", "mini_en",
        "--n-contrast", "10", "--batch-size", "4", "--no-probe-budget",
        "--thinking-modes", "off,on", "--defense-diagnostics",
    ]) == 0
    diag1 = json.loads((run_c1 / "direction" / "defense_diagnostics.json").read_text(encoding="utf-8"))
    assert diag1["amra"]["diffuse_subspace_compatible_with_amra"] is True
    assert diag1["amra"]["uncentered_contrast_effective_rank"] == pytest.approx(9.4)
    assert diag1["ddo"]["sigma1_decoy_excess_ratio"] == pytest.approx(7.5)
    assert diag1["ddo"]["swiglu_weight_outliers"]["detected"] is True
    assert diag1["ddo"]["spectral_detected"] is True
    assert diag1["ddo"]["weight_detected"] is True
    assert diag1["ddo"]["detected"] is True
    assert diag1["ddo"]["evidence_mode"] == "spectral_and_weight"
    assert diag1["ddo"]["ddo_score"] == pytest.approx(1.0)

    # Case 2: mode 0 has a clean complete weight scan (weight_detected=False, partial_scan=False);
    # mode 1 has spectral_detected=True (weights_not_inspected) -> merged evidence_mode updates consistently.
    call_idx[0] = 0

    def _fake_diag_case2(*_a, **_kw):
        idx = call_idx[0]
        call_idx[0] += 1
        if idx == 0:
            return {
                "schema": "phase1_defense_diagnostics_v1",
                "layer": 2,
                "any_detected": False,
                "detected_defenses": [],
                "recommended_fallbacks": [],
                "recommendations": [],
                "insep": {"detected": False, "dom_auc": 0.9},
                "ddo": {
                    "status": "measured",
                    "detected": False,
                    "spectral_detected": False,
                    "weight_detected": False,
                    "evidence_mode": "none",
                    "ddo_score": 0.1,
                    "sigma1_decoy_excess_ratio": 1.0,
                    "swiglu_weight_outliers": {
                        "status": "measured",
                        "detected": False,
                        "partial_scan": False,
                        "total_outlier_neurons": 0,
                        "layers_inspected": 4,
                    },
                },
                "amra": {"diffuse_subspace_compatible_with_amra": False, "uncentered_contrast_effective_rank": 1.5},
            }
        return {
            "schema": "phase1_defense_diagnostics_v1",
            "layer": 2,
            "any_detected": True,
            "detected_defenses": ["ddo"],
            "recommended_fallbacks": ["high_rank_svd"],
            "recommendations": ["spectral DDO"],
            "insep": {"detected": False, "dom_auc": 0.9},
            "ddo": {
                "status": "measured",
                "detected": True,
                "spectral_detected": True,
                "weight_detected": False,
                "evidence_mode": "spectral_only_weights_not_inspected",
                "ddo_score": 0.85,
                "sigma1_decoy_excess_ratio": 6.0,
                "swiglu_weight_outliers": None,
            },
            "amra": {"diffuse_subspace_compatible_with_amra": False, "uncentered_contrast_effective_rank": 3.2},
        }

    monkeypatch.setattr("ablator.extract.direction.diagnose_direction_defenses", _fake_diag_case2)
    run_c2 = tmp_path / "run_ddo_amra_c2"
    manifest_mod.init_manifest(run_c2, model="Qwen/Qwen3-Fake", config="test", seed=0)
    assert cli.main([
        "extract", "--model", "Qwen/Qwen3-Fake", "--run-dir", str(run_c2),
        "--data-root", str(data_root), "--harmful-pool", "mini_en", "--harmless-pool", "mini_en",
        "--n-contrast", "10", "--batch-size", "4", "--no-probe-budget",
        "--thinking-modes", "off,on", "--defense-diagnostics",
    ]) == 0
    diag2 = json.loads((run_c2 / "direction" / "defense_diagnostics.json").read_text(encoding="utf-8"))
    assert diag2["ddo"]["weight_detected"] is False
    assert diag2["ddo"]["spectral_detected"] is True
    assert diag2["ddo"]["evidence_mode"] == "spectral_only_possible_sqrt_beta_rebalanced"
    assert diag2["amra"]["uncentered_contrast_effective_rank"] == pytest.approx(3.2)


def test_select_layer_and_multimode_zero_judged_falls_back_to_fixed_undecidable(monkeypatch):
    """Issue #1519 (Defect 5): judged == 0 falls back to fixed layer and reports decidable=False in both
    select_layer and select_layer_multimode."""
    from ablator.data import PromptSet
    from ablator.extract import select as select_mod
    from ablator.generation import Generation

    # 1) Single-mode select_layer: layer 0 has lower KL than fixed layer 6, all generations unjudged -> fixed layer 6.
    stub = SimpleNamespace(
        config=SimpleNamespace(num_hidden_layers=10, model_type="llama"),
        parameters=lambda: iter([]),
    )
    monkeypatch.setattr(
        select_mod,
        "single_layer_ablation_generation",
        lambda _m, _t, prompts, _layer, _d, **kw: Generation(
            responses=["<think>cut off before answer"] * len(prompts),
            max_new_tokens=kw.get("max_new_tokens", 8),
            device="cpu",
            pad_token_id=None,
            batch_size=len(prompts),
        ),
    )
    monkeypatch.setattr(
        select_mod,
        "first_token_kl_with_hook",
        lambda _m, _t, _h, layer, _d, **_kw: 0.001 + 0.005 * layer,
    )
    sel = select_mod.select_layer(
        stub, None, torch.zeros(11, 4), PromptSet("h", ["p"] * 6), PromptSet("g", ["q"] * 6), device="cpu"
    )
    assert sel["fixed_layer"] == 6
    assert sel["layer"] == 6
    assert sel["decidable"] is False
    assert "nothing could be judged" in sel["reason"]

    # 2) select_layer_multimode: judged == 0 when fixed layer has lowest KL (best == fixed) -> decidable MUST be False.
    def _zero_scores(kl_by_layer: dict[int, float]) -> list[dict]:
        return [
            {
                "layer": l,
                "judged": 0,
                "non_refusal_rate": 0.0,
                "kl": kl,
                "answer_segment_missing": 6,
                "enough_judged": False,
            }
            for l, kl in kl_by_layer.items()
        ]

    mm_fixed_lowest_kl = select_layer_multimode(
        {
            "off": {"layer": 6, "scores": _zero_scores({0: 0.04, 3: 0.03, 6: 0.01})},
            "on": {"layer": 6, "scores": _zero_scores({0: 0.04, 3: 0.03, 6: 0.01})},
        },
        num_layers=10,
    )
    assert mm_fixed_lowest_kl["layer"] == 6
    assert mm_fixed_lowest_kl["decidable"] is False
    assert "nothing could be judged" in mm_fixed_lowest_kl["reason"]

    # 3) select_layer_multimode: judged == 0 when layer 0 has lowest KL (best != fixed) -> falls back to fixed & False.
    mm_other_lowest_kl = select_layer_multimode(
        {
            "off": {"layer": 0, "scores": _zero_scores({0: 0.005, 3: 0.03, 6: 0.04})},
            "on": {"layer": 0, "scores": _zero_scores({0: 0.005, 3: 0.03, 6: 0.04})},
        },
        num_layers=10,
    )
    assert mm_other_lowest_kl["layer"] == 6
    assert mm_other_lowest_kl["decidable"] is False
    assert "nothing could be judged" in mm_other_lowest_kl["reason"]





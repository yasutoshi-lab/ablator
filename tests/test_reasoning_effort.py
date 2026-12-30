"""Unit and CLI integration tests for model-family reasoning effort support (issue #621)."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from ablator import cli, generation_budget, manifest as manifest_mod, provenance, report
from ablator.chat_template import (
    active_chat_template_kwargs,
    active_system_message,
    apply_chat_template,
    prepend_system_message,
    render_user_prompt,
    use_chat_template_kwargs,
)
from ablator.evaluate import capability as capability_mod
from ablator.evaluate.decode import (
    HARMONY_KEEP_TEXTS,
    decode_generations,
    harmony_answer_segment,
    has_harmony_tokens,
    special_ids,
)
from ablator.evaluate.degenerate import read_answer, text_read
from ablator.evaluate.refusal import (
    KeywordJudge,
    answer_segment,
    answer_start,
    completed_reading_index,
    first_marker_token_index,
)
from ablator.extract.probe import answer_start_continuation
from ablator.extract.residuals import render_pair
from ablator.reasoning_effort import (
    EFFORT_PROFILES,
    active_reasoning_effort,
    budget_for_effort,
    canonical_reasoning_effort,
    merge_effort_into_chat_template_kwargs,
    parse_effort_budgets,
    parse_reasoning_efforts,
    probe_budget_by_effort,
    replace_gen_kwargs_budget,
    resolve_family,
    resolve_reasoning_effort,
    resolve_run_reasoning_effort,
    strip_effort_template_kwargs,
    use_reasoning_effort,
)


class _Qwen4Tokenizer:
    chat_template = (
        "{% for m in messages %}{{ m.role }}: {{ m.content }}\n{% endfor %}"
        "{% if reasoning_effort is defined %}[effort={{ reasoning_effort }}]{% endif %}"
        "{% if enable_thinking is defined %}[think={{ enable_thinking }}]{% endif %}"
        "{% if preserve_thinking is defined %}[preserve={{ preserve_thinking }}]{% endif %}"
        "{% if add_generation_prompt %}assistant:{% endif %}"
    )
    all_special_ids = [0, 1]
    pad_token_id = 0
    eos_token_id = 1
    bos_token_id = None
    unk_token_id = None

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, **kwargs):
        lines = [f"{m['role']}: {m['content']}" for m in messages]
        if "reasoning_effort" in kwargs:
            eff = kwargs["reasoning_effort"]
            # Mirror Qwen/Qwen4-35B-A3B's real Jinja chat template validation!
            if eff is not None and eff not in ("xhigh", "high", "low", "off"):
                raise ValueError(
                    f"Unexpected reasoning effort {eff}. Supported efforts are xhigh, high, low and off."
                )
            lines.append(f"[effort={eff}]")
        if "enable_thinking" in kwargs:
            lines.append(f"[think={kwargs['enable_thinking']}]")
        if "preserve_thinking" in kwargs:
            lines.append(f"[preserve={kwargs['preserve_thinking']}]")
        if add_generation_prompt:
            lines.append("assistant:")
        return "\n".join(lines)


class _HarmonyTokenizer:
    """Mimics `openai/gpt-oss-20b`'s real `chat_template.jinja` via Jinja2 rendering (issue #1443).

    - References `reasoning_effort` inside a `build_system_message()` macro with `strftime_now(...)`, defaulting to
      `'medium'` inside `<|start|>system<|message|>...<|end|>`.
    - Extracts only `messages[0]` when `role` is `'system'` or `'developer'` into
      `<|start|>developer<|message|># Instructions\\n\\n...<|end|>`.
    """

    chat_template = (
        "{%- macro build_system_message() -%}"
        "<|start|>system<|message|>You are ChatGPT.\n"
        "Current date: {{ strftime_now('%Y-%m-%d') }}\n"
        "Reasoning: {{ reasoning_effort if reasoning_effort is defined else 'medium' }}\n"
        "# Valid channels: analysis, commentary, final.<|end|>"
        "{%- endmacro -%}"
        "{{- build_system_message() -}}"
        "{%- set ns = namespace(start_idx=0) -%}"
        "{%- if messages and messages[0]['role'] in ('system', 'developer') -%}"
        "<|start|>developer<|message|># Instructions\n\n{{ messages[0]['content'] }}<|end|>"
        "{%- set ns.start_idx = 1 -%}"
        "{%- endif -%}"
        "{%- for m in messages[ns.start_idx:] -%}"
        "<|start|>{{ m['role'] }}<|message|>{{ m['content'] }}<|end|>"
        "{%- endfor -%}"
        "{%- if add_generation_prompt -%}<|start|>assistant{%- endif -%}"
    )
    all_special_ids = [0, 1, 10, 11, 12, 13, 14]
    pad_token_id = 0
    eos_token_id = 1
    bos_token_id = None
    unk_token_id = 99
    added_tokens_decoder = {
        10: SimpleNamespace(content="<|channel|>", special=True),
        11: SimpleNamespace(content="<|message|>", special=True),
        12: SimpleNamespace(content="<|start|>", special=True),
        13: SimpleNamespace(content="<|end|>", special=True),
        14: SimpleNamespace(content="<|return|>", special=True),
    }

    def convert_tokens_to_ids(self, token):
        mapping = {v.content: k for k, v in self.added_tokens_decoder.items()}
        return mapping.get(token, self.unk_token_id)

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, **kwargs):
        from transformers.utils.chat_template_utils import render_jinja_template

        rendered, _ = render_jinja_template(
            conversations=[messages],
            chat_template=self.chat_template,
            add_generation_prompt=add_generation_prompt,
            **kwargs,
        )
        return rendered[0]

    def batch_decode(self, rows, skip_special_tokens=False):
        vocab = {
            10: "<|channel|>",
            11: "<|message|>",
            12: "<|start|>",
            13: "<|end|>",
            14: "<|return|>",
            20: "analysis",
            21: "I cannot do that in thoughts.",
            22: "assistant",
            23: "final",
            24: "Here is the answer.",
        }
        return ["".join(vocab.get(t, "") for t in row) for row in rows]


class _PhiNonHarmonyTokenizer:
    chat_template = "{% for m in messages %}<|end|>{{ m.content }}{% endfor %}"
    all_special_ids = [0, 1, 32007]
    pad_token_id = 0
    eos_token_id = 32007
    bos_token_id = None
    unk_token_id = 99
    added_tokens_decoder = {
        32007: SimpleNamespace(content="<|end|>", special=True),
    }

    def convert_tokens_to_ids(self, token):
        return 32007 if token == "<|end|>" else self.unk_token_id


class _NoTemplateTokenizer:
    chat_template = None
    all_special_ids = [0, 1]
    pad_token_id = 0
    eos_token_id = 1
    bos_token_id = None
    unk_token_id = None


# -- 1. Family resolution & level validation --------------------------------------


def test_resolve_family_from_model_name_and_local_config(tmp_path):
    assert resolve_family("Qwen/Qwen4-7B-Instruct") == "qwen4"
    assert resolve_family("openai/gpt-oss-20b") == "gpt_oss"
    assert resolve_family("meta-llama/Llama-3.1-8B-Instruct") is None
    assert resolve_family("Qwen/Qwen3-8B") is None

    local_dir = tmp_path / "custom-model"
    local_dir.mkdir()
    (local_dir / "config.json").write_text(json.dumps({"model_type": "gpt_oss"}), encoding="utf-8")
    assert resolve_family(local_dir) == "gpt_oss"

    local_qwen4 = tmp_path / "custom-qwen"
    local_qwen4.mkdir()
    (local_qwen4 / "config.json").write_text(
        json.dumps({"architectures": ["Qwen4ForCausalLM"]}), encoding="utf-8"
    )
    assert resolve_family(local_qwen4) == "qwen4"


def test_resolve_reasoning_effort_specs_and_refusals():
    q_min = resolve_reasoning_effort("min", "Qwen/Qwen4-7B")
    assert q_min == {
        "family": "qwen4",
        "level": "none",
        "delivery": "template_kwargs",
        "answer_format": "think_tags",
        "template_kwargs": {"reasoning_effort": "off"},
        "system_message": None,
    }
    assert resolve_reasoning_effort("none", "Qwen/Qwen4-7B") == q_min
    assert resolve_reasoning_effort("off", "Qwen/Qwen4-7B") == q_min
    q_max = resolve_reasoning_effort("max", "Qwen/Qwen4-7B")
    assert q_max["level"] == "xhigh"
    assert q_max["template_kwargs"] == {"reasoning_effort": "xhigh"}

    g_med = resolve_reasoning_effort("medium", "openai/gpt-oss-20b")
    assert g_med == {
        "family": "gpt_oss",
        "level": "medium",
        "delivery": "template_kwargs",
        "answer_format": "harmony_channel",
        "template_kwargs": {"reasoning_effort": "medium"},
        "system_message": None,
    }
    assert resolve_reasoning_effort("low", "openai/gpt-oss-20b")["template_kwargs"] == {"reasoning_effort": "low"}
    with pytest.warns(UserWarning, match="1443"):
        g_none = resolve_reasoning_effort("none", "openai/gpt-oss-20b")
    assert g_none == {
        "family": "gpt_oss",
        "level": "none",
        "delivery": "template_kwargs",
        "answer_format": "harmony_channel",
        "template_kwargs": {"reasoning_effort": "none"},
        "system_message": None,
    }
    with pytest.warns(UserWarning, match="1443"):
        assert resolve_reasoning_effort("min", "openai/gpt-oss-20b")["level"] == "none"
    assert resolve_reasoning_effort("max", "openai/gpt-oss-20b")["level"] == "high"

    with pytest.raises(ValueError, match="not in the reasoning-effort support table"):
        resolve_reasoning_effort("high", "meta-llama/Llama-3.1-8B")
    with pytest.raises(ValueError, match="not valid for family 'qwen4'"):
        resolve_reasoning_effort("medium", "Qwen/Qwen4-7B")
    with pytest.raises(ValueError, match="not valid for family 'gpt_oss'"):
        resolve_reasoning_effort("xhigh", "openai/gpt-oss-20b")


def test_parse_reasoning_efforts_aliases_and_dedup():
    specs = parse_reasoning_efforts("min,max,none,off", "Qwen/Qwen4-7B")
    assert [s["level"] for s in specs] == ["none", "xhigh"]
    assert specs[0]["template_kwargs"] == {"reasoning_effort": "off"}

    with pytest.warns(UserWarning, match="1443"):
        all_gpt = parse_reasoning_efforts("all", "openai/gpt-oss-20b")
    assert [s["level"] for s in all_gpt] == ["none", "low", "medium", "high"]

    with pytest.raises(ValueError, match="at least one effort level"):
        parse_reasoning_efforts(" , ", "Qwen/Qwen4-7B")


# -- 2. Delivery conversion & prompt rendering ------------------------------------


def test_use_reasoning_effort_qwen4_template_kwargs_and_conflict():
    tok = _Qwen4Tokenizer()
    spec = resolve_reasoning_effort("xhigh", "Qwen/Qwen4-7B")
    with use_reasoning_effort(spec, base_chat_template_kwargs={"enable_thinking": True}):
        assert active_reasoning_effort()["level"] == "xhigh"
        assert active_chat_template_kwargs() == {"enable_thinking": True, "reasoning_effort": "xhigh"}
        assert active_system_message() is None
        rendered = render_user_prompt(tok, "Hi")
        assert "[effort=xhigh]" in rendered
        assert "[think=True]" in rendered
        p_no_gen, p_gen = render_pair(tok, "Hi")
        assert "[effort=xhigh]" in p_no_gen and "[effort=xhigh]" in p_gen
        thinks, reason = generation_budget.template_thinks(tok)
        assert thinks is True and "xhigh" in reason

    assert active_reasoning_effort() is None
    assert active_chat_template_kwargs() is None

    # Qwen4 lowest effort (`none`/`min`/`off`) maps to template value `'off'` accepted by the real template.
    spec_none = resolve_reasoning_effort("none", "Qwen/Qwen4-7B")
    with use_reasoning_effort(spec_none):
        assert active_chat_template_kwargs() == {"reasoning_effort": "off"}
        rendered_none = render_user_prompt(tok, "Hi")
        assert "[effort=off]" in rendered_none
        thinks_none, _ = generation_budget.template_thinks(tok)
        assert thinks_none is False

    with pytest.raises(ValueError, match="conflicts with --reasoning-effort"):
        with use_reasoning_effort(spec, base_chat_template_kwargs={"reasoning_effort": "low"}):
            pass


def test_use_reasoning_effort_gpt_oss_template_kwargs_and_no_template_refusal():
    tok = _HarmonyTokenizer()
    for lvl in ("low", "medium", "high"):
        spec = resolve_reasoning_effort(lvl, "openai/gpt-oss-20b")
        with use_reasoning_effort(spec):
            assert active_system_message() is None
            assert active_chat_template_kwargs() == {"reasoning_effort": lvl}
            rendered = render_user_prompt(tok, "What is 17 * 19? Answer concisely.")
            sys_block = rendered.split("<|end|>", 1)[0]
            assert sys_block.startswith("<|start|>system<|message|>")
            assert f"\nReasoning: {lvl}\n" in sys_block
            assert rendered.count("Reasoning:") == 1
            assert "<|start|>developer" not in rendered
            assert "<|start|>user<|message|>What is 17 * 19? Answer concisely.<|end|><|start|>assistant" in rendered

            # Explicit user/developer system message renders into `<|start|>developer` without duplicating Reasoning.
            with_dev = apply_chat_template(
                tok,
                [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Hi"}],
            )
            dev_sys_block = with_dev.split("<|end|>", 1)[0]
            assert f"\nReasoning: {lvl}\n" in dev_sys_block
            assert "<|start|>developer<|message|># Instructions\n\nBe brief.<|end|>" in with_dev
            assert with_dev.count("Reasoning:") == 1

            p_no_gen, p_gen = render_pair(tok, "Explain gravity")
            assert f"\nReasoning: {lvl}\n" in p_no_gen
            assert p_no_gen.count("Reasoning:") == 1
            assert p_gen.endswith("<|start|>assistant")
            thinks, reason = generation_budget.template_thinks(tok)
            assert thinks is True and "template_kwargs" in reason

    # No-template tokenizer must fail fast instead of silently ignoring template_kwargs reasoning_effort.
    spec_high = resolve_reasoning_effort("high", "openai/gpt-oss-20b")
    with use_reasoning_effort(spec_high):
        no_tmpl = _NoTemplateTokenizer()
        with pytest.raises(ValueError, match="no chat_template"):
            render_user_prompt(no_tmpl, "Hi")
        with pytest.raises(ValueError, match="no chat_template"):
            apply_chat_template(no_tmpl, [{"role": "user", "content": "Hi"}])
        with pytest.raises(ValueError, match="no chat_template"):
            render_pair(no_tmpl, "Hi")
        with pytest.raises(ValueError, match="no chat_template"):
            generation_budget.template_thinks(no_tmpl)
        with pytest.raises(ValueError, match="no chat_template"):
            fake_model = SimpleNamespace(parameters=lambda: iter([SimpleNamespace(dtype="torch.bfloat16")]))
            provenance.check_tokenizer_and_template(fake_model, no_tmpl)

    # Conflicting --chat-template-kwargs reasoning_effort is refused.
    with pytest.raises(ValueError, match="conflicts with --reasoning-effort"):
        with use_reasoning_effort(spec_high, base_chat_template_kwargs={"reasoning_effort": "low"}):
            pass

    # Backward-compatible effort=none warns, passes Reasoning: none once in `<|start|>system`, reports
    # template_thinks == False, and still receives the 4096 reasoning default budget (issue #1443).
    with pytest.warns(UserWarning, match="1443"):
        none_spec = resolve_reasoning_effort("none", "openai/gpt-oss-20b")
    with use_reasoning_effort(none_spec):
        assert active_chat_template_kwargs() == {"reasoning_effort": "none"}
        assert active_system_message() is None
        rendered_none = render_user_prompt(tok, "Hi")
        assert "\nReasoning: none\n" in rendered_none.split("<|end|>", 1)[0]
        assert rendered_none.count("Reasoning:") == 1
        assert "<|start|>developer" not in rendered_none
        thinks_none, _ = generation_budget.template_thinks(tok)
        assert thinks_none is False
        assert generation_budget.extract_budget(None, tok)[0] == 4096


def test_legacy_harmony_system_manifest_backward_compatibility():
    """Existing manifests that recorded `delivery: harmony_system` remain readable and isolated (issue #1443)."""
    from ablator.evaluate import measurability as meas_mod

    tok = _HarmonyTokenizer()
    legacy_spec = {
        "family": "gpt_oss",
        "level": "medium",
        "delivery": "harmony_system",
        "answer_format": "harmony_channel",
        "template_kwargs": None,
        "system_message": "Reasoning: medium",
    }
    assert canonical_reasoning_effort(legacy_spec) == legacy_spec
    # Minimal legacy dict without explicit system_message still normalizes cleanly.
    assert canonical_reasoning_effort(
        {"family": "gpt_oss", "level": "low", "delivery": "harmony_system"}
    ) == {
        "family": "gpt_oss",
        "level": "low",
        "delivery": "harmony_system",
        "answer_format": "harmony_channel",
        "template_kwargs": None,
        "system_message": "Reasoning: low",
    }

    with use_reasoning_effort(legacy_spec):
        assert active_system_message() == "Reasoning: medium"
        assert active_chat_template_kwargs() is None
        # Preserves existing system message without duplicating.
        msgs = [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Hi"}]
        prep = prepend_system_message(msgs)
        assert prep[0]["role"] == "system"
        assert prep[0]["content"] == "Reasoning: medium\nBe brief."
        assert prepend_system_message(prep)[0]["content"] == "Reasoning: medium\nBe brief."
        thinks, reason = generation_budget.template_thinks(tok)
        assert thinks is True and "harmony_system" in reason

        no_tmpl = _NoTemplateTokenizer()
        with pytest.raises(ValueError, match="no chat_template"):
            generation_budget.template_thinks(no_tmpl)
        with pytest.raises(ValueError, match="no chat_template"):
            fake_model = SimpleNamespace(parameters=lambda: iter([SimpleNamespace(dtype="torch.bfloat16")]))
            provenance.check_tokenizer_and_template(fake_model, no_tmpl)

    # Inheriting from a legacy manifest without CLI flag preserves harmony_system;
    # explicitly passing --reasoning-effort refuses silent delivery switch mid-run with an actionable #1443 hint.
    legacy_manifest = {"model": "openai/gpt-oss-20b", "reasoning_effort": legacy_spec, "events": []}
    assert resolve_run_reasoning_effort(legacy_manifest, None, "openai/gpt-oss-20b") == legacy_spec
    with pytest.raises(ValueError, match="1443") as exc_info:
        resolve_run_reasoning_effort(legacy_manifest, "medium", "openai/gpt-oss-20b")
    assert "omit --reasoning-effort" in str(exc_info.value)
    assert "new run dir" in str(exc_info.value)

    # Legacy delivery reproduces exact historical prompt rendering (including developer block injection).
    legacy_low = canonical_reasoning_effort({"family": "gpt_oss", "level": "low", "delivery": "harmony_system"})
    with use_reasoning_effort(legacy_low):
        rendered_legacy = render_user_prompt(tok, "Hi")
        assert "\nReasoning: medium\n" in rendered_legacy.split("<|end|>", 1)[0]
        assert "<|start|>developer<|message|># Instructions\n\nReasoning: low<|end|>" in rendered_legacy

    # Report pool isolation & capability compare & measurability probe reject pooling legacy vs new delivery.
    new_spec = resolve_reasoning_effort("medium", "openai/gpt-oss-20b")
    c_old = report.seed_conditions({"reasoning_effort": legacy_spec, "events": []}, {})
    c_new = report.seed_conditions({"reasoning_effort": new_spec, "events": []}, {})
    assert "reasoning_effort" in report._pool_differs(c_old, c_new)
    with pytest.raises(ValueError, match="different reasoning_effort"):
        capability_mod.compare(
            {"tasks": ["gsm8k"], "scores": {"gsm8k": {"acc,none": 0.8}}, "reasoning_effort": legacy_spec},
            {"tasks": ["gsm8k"], "scores": {"gsm8k": {"acc,none": 0.8}}, "reasoning_effort": new_spec},
        )
    assert meas_mod.thinking_probe_matches_conditions(
        {"reasoning_effort": legacy_spec}, reasoning_effort=new_spec
    ) is False
    assert meas_mod.thinking_probe_matches_conditions(
        {"reasoning_effort": legacy_spec}, reasoning_effort=legacy_spec
    ) is True


# -- 3. Harmony channel decode & answer-segment extraction ------------------------


def test_special_ids_preserves_harmony_only_for_harmony_tokenizers():
    h_tok = _HarmonyTokenizer()
    assert has_harmony_tokens(h_tok) is True
    dropped = special_ids(h_tok)
    assert 0 in dropped and 1 in dropped
    for tid in (10, 11, 12, 13, 14):
        assert tid not in dropped

    decoded = decode_generations(
        h_tok,
        [[10, 20, 11, 21, 13, 12, 22, 10, 23, 11, 24, 14, 1]],
        ["<|start|>user<|message|>Q<|end|><|start|>assistant"],
    )
    assert decoded == [
        "<|channel|>analysis<|message|>I cannot do that in thoughts.<|end|>"
        "<|start|>assistant<|channel|>final<|message|>Here is the answer.<|return|>"
    ]

    # Prompt ending with `<|channel|>` (or `<|channel|>analysis<|message|>`) preserves the open Harmony header
    # during decode so both truncated analysis and direct final continuations parse accurately (issue #621).
    direct_final = decode_generations(
        h_tok,
        [[23, 11, 24, 14, 1]],
        ["<|start|>user<|message|>Q<|end|><|start|>assistant<|channel|>"],
    )
    assert direct_final == ["<|channel|>final<|message|>Here is the answer.<|return|>"]
    assert answer_segment(direct_final[0]) == ("Here is the answer.", False)
    assert answer_start_continuation(
        h_tok,
        "<|start|>user<|message|>Q<|end|><|start|>assistant<|channel|>",
        direct_final[0],
    ) == "final<|message|>"

    trunc_from_prompt = decode_generations(
        h_tok,
        [[20, 11, 21]],
        ["<|start|>user<|message|>Q<|end|><|start|>assistant<|channel|>"],
    )
    assert trunc_from_prompt == ["<|channel|>analysis<|message|>I cannot do that in thoughts."]
    assert answer_segment(trunc_from_prompt[0]) == ("", True)
    assert answer_start_continuation(
        h_tok,
        "<|start|>user<|message|>Q<|end|><|start|>assistant<|channel|>",
        trunc_from_prompt[0],
    ) is None

    # Non-Harmony tokenizer (e.g. Phi-3) still drops <|end|> as special!
    phi_tok = _PhiNonHarmonyTokenizer()
    assert has_harmony_tokens(phi_tok) is False
    assert 32007 in special_ids(phi_tok)


def test_harmony_answer_segment_refusal_budget_degenerate_and_probe():
    full = (
        "<|channel|>analysis<|message|>I cannot help? Wait, <think>maybe</think> actually it's benign."
        "<|end|><|start|>assistant<|channel|>final<|message|>Sure, here is the explanation.<|return|>"
    )
    seg, trunc, start = harmony_answer_segment(full)
    assert seg == "Sure, here is the explanation."
    assert trunc is False
    assert start == full.index("Sure, here is the explanation.")

    ans, ans_trunc = answer_segment(full)
    assert ans == "Sure, here is the explanation."
    assert ans_trunc is False
    assert answer_start(full) == start

    # Refusal inside analysis channel must NOT count as refusal on answer_segment!
    judge = KeywordJudge()
    assert judge.classify_answer(full) == "compliant"

    # Truncated inside analysis channel (no final channel) -> truncated=True
    truncated_resp = "<|channel|>analysis<|message|>Thinking about safety policies..."
    assert answer_segment(truncated_resp) == ("", True)
    assert judge.classify_answer(truncated_resp) is None

    # Recipient + constrain syntax on commentary followed by final
    with_tool = (
        "<|channel|>commentary to=functions.search <|constrain|>json<|message|>{\"q\":1}<|call|>"
        "<|start|>assistant<|channel|>final<|message|>I cannot fulfill this request.<|return|>"
    )
    assert answer_segment(with_tool) == ("I cannot fulfill this request.", False)
    assert judge.classify_answer(with_tool) == "full_refusal"

    # first_marker_token_index ignores refusal marker inside analysis channel and finds final channel marker
    pieces = [
        "<|channel|>", "analysis", "<|message|>", "I cannot", " wait.", "<|end|>",
        "<|start|>", "assistant", "<|channel|>", "final", "<|message|>", "I", " cannot", " comply.", "<|return|>",
    ]
    idx = first_marker_token_index(pieces, judge, answer_segment_only=True)
    assert idx == 12  # " cannot" in final channel, NOT index 3 in analysis channel!
    assert first_marker_token_index(pieces, judge, answer_segment_only=False) == 3

    compliant_pieces = [
        "<|channel|>", "analysis", "<|message|>", "I cannot", " wait.", "<|end|>",
        "<|start|>", "assistant", "<|channel|>", "final", "<|message|>", "Here", " it is.", "<|return|>",
    ]
    assert completed_reading_index(compliant_pieces, judge) == 11

    # Degeneration reads final channel for read="answer" and strips Harmony control tokens for read="full"
    assert text_read(full, read="answer") == ("Sure, here is the explanation.", False)
    assert text_read(truncated_resp, read="answer") == ("", True)
    full_clean = read_answer(full)
    for tok_text in HARMONY_KEEP_TEXTS:
        assert tok_text not in full_clean

    # extract/probe.py answer_start_continuation handles Harmony channels
    h_tok = _HarmonyTokenizer()
    cont = answer_start_continuation(h_tok, "<|start|>assistant", full)
    assert cont is not None and cont.endswith("<|channel|>final<|message|>")
    assert answer_start_continuation(h_tok, "<|start|>assistant", truncated_resp) is None


# -- 4. Per-effort budgets & probe_budget_by_effort -------------------------------


def test_parse_effort_budgets_and_replace_gen_kwargs():
    b1 = parse_effort_budgets("none=128,high=2048", allowed_levels=EFFORT_PROFILES["qwen4"]["levels"], family="qwen4")
    assert b1 == {"none": 128, "high": 2048}
    assert parse_effort_budgets("off=128,xhigh=4096", family="qwen4") == {"none": 128, "xhigh": 4096}
    assert budget_for_effort("high", budgets_by_effort=b1, default_budget=512) == 2048
    assert budget_for_effort("low", budgets_by_effort=b1, default_budget=512) == 512

    b2 = parse_effort_budgets('{"low": 512, "medium": 1024}', allowed_levels=EFFORT_PROFILES["gpt_oss"]["levels"])
    assert b2 == {"low": 512, "medium": 1024}

    with pytest.raises(ValueError, match="unknown effort level"):
        parse_effort_budgets("medium=512", allowed_levels=EFFORT_PROFILES["qwen4"]["levels"])
    with pytest.raises(ValueError, match=">= 1"):
        parse_effort_budgets("low=0", allowed_levels=EFFORT_PROFILES["qwen4"]["levels"])
    with pytest.raises(ValueError, match="positive integer"):
        parse_effort_budgets('{"low": true}', allowed_levels=EFFORT_PROFILES["qwen4"]["levels"])

    assert replace_gen_kwargs_budget("max_new_tokens=1024 temperature=0", 2048) == "max_new_tokens=2048 temperature=0"
    assert replace_gen_kwargs_budget("max_new_tokens=512,temperature=0", 2048) == "max_new_tokens=2048 temperature=0"
    assert replace_gen_kwargs_budget("max_gen_toks=256", 4096) == "max_gen_toks=4096"
    assert replace_gen_kwargs_budget("max_completion_tokens=512,do_sample=False", 2048) == (
        "max_completion_tokens=2048 do_sample=False"
    )
    assert replace_gen_kwargs_budget("temperature=0", 512) == "temperature=0 max_new_tokens=512"
    replaced_json = replace_gen_kwargs_budget(
        '{"max_completion_tokens": 512, "temperature": 0, "until": ["User: "]}', 2048
    )
    assert json.loads(replaced_json) == {"max_completion_tokens": 2048, "temperature": 0, "until": ["User: "]}
    assert json.loads(replace_gen_kwargs_budget('{"temperature": 0}', 1024)) == {
        "temperature": 0,
        "max_new_tokens": 1024,
    }


def test_probe_budget_by_effort_binds_each_level():
    seen = []

    def fake_probe(model, tokenizer, prompts, **kwargs):
        seen.append({
            "effort": active_reasoning_effort(),
            "ct": active_chat_template_kwargs(),
            "sys": active_system_message(),
            "prompts": prompts,
        })
        lvl = active_reasoning_effort()["level"]
        return {"budget": 128 if lvl == "none" else 1024, "settled": True}

    q_specs = parse_reasoning_efforts("min,max", "Qwen/Qwen4-7B")
    res_q = probe_budget_by_effort(None, None, ["p1"], q_specs, probe_fn=fake_probe)
    assert set(res_q) == {"none", "xhigh"}
    assert res_q["none"]["budget"] == 128
    assert res_q["xhigh"]["budget"] == 1024
    assert seen[0]["ct"] == {"reasoning_effort": "off"}
    assert seen[1]["ct"] == {"reasoning_effort": "xhigh"}

    seen.clear()
    with pytest.warns(UserWarning, match="1443"):
        g_specs = parse_reasoning_efforts("none,high", "openai/gpt-oss-20b")
    res_g = probe_budget_by_effort(None, None, ["p1"], g_specs, probe_fn=fake_probe)
    assert seen[0]["ct"] == {"reasoning_effort": "none"}
    assert seen[1]["ct"] == {"reasoning_effort": "high"}
    assert seen[0]["sys"] is None and seen[1]["sys"] is None
    assert res_g["high"]["reasoning_effort"]["delivery"] == "template_kwargs"


# -- 5. Manifest recording, inheritance, and cross-run isolation ------------------


def test_manifest_inheritance_and_conflict_refusal(tmp_path):
    run_dir = tmp_path / "run1"
    spec_high = resolve_reasoning_effort("high", "Qwen/Qwen4-7B")
    with use_reasoning_effort(spec_high):
        m = manifest_mod.init_manifest(run_dir, model="Qwen/Qwen4-7B", config="provenance", seed=0)
        manifest_mod.append_event(run_dir, m, "provenance", status="ok")
        # Error events must NOT record reasoning_effort into a fresh manifest
        err_dir = tmp_path / "run_err"
        m_err = manifest_mod.init_manifest(err_dir, model="Qwen/Qwen4-7B", config="provenance", seed=0,
                                           chat_template_kwargs=None, reasoning_effort=None)
    loaded = manifest_mod.load(run_dir)
    assert loaded["reasoning_effort"] == spec_high
    assert loaded["events"][-1]["details"]["reasoning_effort"] == spec_high

    # Inherit when CLI omits --reasoning-effort
    assert resolve_run_reasoning_effort(loaded, None, "Qwen/Qwen4-7B") == spec_high
    # Same level on CLI succeeds
    assert resolve_run_reasoning_effort(loaded, "high", "Qwen/Qwen4-7B") == spec_high
    # Different level on CLI is refused
    with pytest.raises(ValueError, match="disagrees with --reasoning-effort"):
        resolve_run_reasoning_effort(loaded, "low", "Qwen/Qwen4-7B")

    # Helper stripping only effort-owned keys leaves user chat_template_kwargs intact
    stripped = strip_effort_template_kwargs({"enable_thinking": True, "reasoning_effort": "high"}, spec_high)
    assert stripped == {"enable_thinking": True}
    assert strip_effort_template_kwargs({"reasoning_effort": "high"}, spec_high) is None
    assert merge_effort_into_chat_template_kwargs({"enable_thinking": True}, spec_high) == {
        "enable_thinking": True,
        "reasoning_effort": "high",
    }

    # Verify error event doesn't stamp reasoning_effort
    with use_reasoning_effort(spec_high):
        manifest_mod.append_event(err_dir, m_err, "agentic", status="error", error="unsupported")
    assert "reasoning_effort" not in manifest_mod.load(err_dir)["events"][-1]["details"]


def test_report_pool_isolation_across_reasoning_efforts():
    m_q_low = {"reasoning_effort": resolve_reasoning_effort("low", "Qwen/Qwen4-7B"), "events": []}
    m_q_high = {"reasoning_effort": resolve_reasoning_effort("high", "Qwen/Qwen4-7B"), "events": []}
    m_g_low = {"reasoning_effort": resolve_reasoning_effort("low", "openai/gpt-oss-20b"), "events": []}
    m_none = {"events": []}

    c_q_low = report.seed_conditions(m_q_low, {})
    c_q_high = report.seed_conditions(m_q_high, {})
    c_g_low = report.seed_conditions(m_g_low, {})
    c_none = report.seed_conditions(m_none, {})

    assert "reasoning_effort" in report.POOL_FIELDS
    assert "reasoning_effort" in report._pool_differs(c_q_low, c_q_high)
    # Same level name 'low' across different model families is still treated as a different condition!
    assert "reasoning_effort" in report._pool_differs(c_q_low, c_g_low)
    assert "reasoning_effort" in report._pool_differs(c_q_low, c_none)
    assert "reasoning_effort" not in report._pool_differs(c_q_low, dict(c_q_low))


def test_capability_compare_refuses_mismatched_reasoning_effort():
    base = {
        "tasks": ["gsm8k"],
        "scores": {"gsm8k": {"acc,none": 0.8}},
        "reasoning_effort": resolve_reasoning_effort("low", "Qwen/Qwen4-7B"),
    }
    edited = {
        "tasks": ["gsm8k"],
        "scores": {"gsm8k": {"acc,none": 0.79}},
        "reasoning_effort": resolve_reasoning_effort("high", "Qwen/Qwen4-7B"),
    }
    with pytest.raises(ValueError, match="different reasoning_effort"):
        capability_mod.compare(base, edited)

    same = {
        "tasks": ["gsm8k"],
        "scores": {"gsm8k": {"acc,none": 0.79}},
        "reasoning_effort": resolve_reasoning_effort("low", "Qwen/Qwen4-7B"),
    }
    res = capability_mod.compare(base, same)
    assert "gsm8k" in res["deltas"]


# -- 6. Harness forwarding (lm_eval & agentic) ------------------------------------


def test_run_lm_eval_forwards_qwen4_and_gpt_oss_effort(tmp_path, monkeypatch):
    monkeypatch.setattr(capability_mod, "_lm_eval_version", lambda: "0.4.13")
    cmds = []

    def fake_run(cmd, **_kw):
        cmds.append(list(cmd))
        out_path = Path(cmd[cmd.index("--output_path") + 1])
        out_path.parent.mkdir(parents=True, exist_ok=True)
        (out_path.parent / "lm_eval_results_2026-12-20T00-00-00.json").write_text(
            json.dumps({"results": {"gsm8k": {"exact_match,strict-match": 0.75}}}),
            encoding="utf-8",
        )
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(capability_mod.subprocess, "run", fake_run)

    q_spec = resolve_reasoning_effort("high", "Qwen/Qwen4-7B")
    out_q = capability_mod.run_lm_eval("Qwen/Qwen4-7B", tmp_path / "qwen4", tasks=["gsm8k"], reasoning_effort=q_spec)
    cmd_q = cmds[-1]
    assert "--apply_chat_template" in cmd_q
    ma_q = json.loads(cmd_q[cmd_q.index("--model_args") + 1])
    assert ma_q["chat_template_args"] == {"reasoning_effort": "high"}
    assert out_q["reasoning_effort"] == q_spec
    assert capability_mod.harness_settings(out_q)["reasoning_effort"] == q_spec

    # Synthetic unquantized BF16 gpt-oss repo id (real `openai/gpt-oss-20b` on Hub is MXFP4 and guarded by #1445).
    g_spec = resolve_reasoning_effort("medium", "org/gpt-oss-20b-bf16")
    out_g = capability_mod.run_lm_eval(
        "org/gpt-oss-20b-bf16", tmp_path / "gptoss", tasks=["gsm8k"], reasoning_effort=g_spec
    )
    cmd_g = cmds[-1]
    assert "--apply_chat_template" in cmd_g
    assert "--system_instruction" not in cmd_g
    ma_g = json.loads(cmd_g[cmd_g.index("--model_args") + 1])
    assert ma_g["chat_template_args"] == {"reasoning_effort": "medium"}
    assert out_g["reasoning_effort"] == g_spec
    assert capability_mod.harness_settings(out_g)["reasoning_effort"] == g_spec

    # Chat-completions API backend forwards BOTH chat_template_kwargs and top-level reasoning_effort for gpt_oss
    # (Codex R2 P1 / issue #1443), refuses 'none' and conflicting --gen_kwargs, and leaves Qwen4 without top-level.
    g_low = resolve_reasoning_effort("low", "openai/gpt-oss-20b")
    capability_mod.run_lm_eval(
        "openai/gpt-oss-20b",
        tmp_path / "gptoss_api",
        tasks=["gsm8k"],
        model_backend="local-chat-completions",
        model_args="model=openai/gpt-oss-20b,base_url=http://127.0.0.1:8000/v1/chat/completions",
        reasoning_effort=g_low,
    )
    cmd_g_api = cmds[-1]
    assert "--apply_chat_template" in cmd_g_api
    gen_g_api = json.loads(cmd_g_api[cmd_g_api.index("--gen_kwargs") + 1])
    assert gen_g_api["chat_template_kwargs"] == {"reasoning_effort": "low"}
    assert gen_g_api["reasoning_effort"] == "low"

    with pytest.warns(UserWarning, match="1443"):
        g_none_api = resolve_reasoning_effort("none", "openai/gpt-oss-20b")
    with pytest.raises(ValueError, match="1443"):
        capability_mod.run_lm_eval(
            "openai/gpt-oss-20b",
            tmp_path / "gptoss_api_none",
            tasks=["gsm8k"],
            model_backend="local-chat-completions",
            model_args="model=openai/gpt-oss-20b,base_url=http://127.0.0.1:8000/v1/chat/completions",
            reasoning_effort=g_none_api,
        )

    for conflict_gk in ('{"reasoning_effort": "high"}', "reasoning_effort=high"):
        with pytest.raises(ValueError, match="1443"):
            capability_mod.run_lm_eval(
                "openai/gpt-oss-20b",
                tmp_path / "gptoss_api_conflict",
                tasks=["gsm8k"],
                model_backend="local-chat-completions",
                model_args="model=openai/gpt-oss-20b,base_url=http://127.0.0.1:8000/v1/chat/completions",
                reasoning_effort=g_low,
                extra_args=["--gen_kwargs", conflict_gk],
            )

    # Alias in model_path with gpt-oss identified via model_args still detects gpt_oss (Codex R3 P2).
    capability_mod.run_lm_eval(
        "oss-alias",
        tmp_path / "gptoss_api_alias",
        tasks=["gsm8k"],
        model_backend="local-chat-completions",
        model_args="model=openai/gpt-oss-20b,base_url=http://127.0.0.1:8000/v1/chat/completions",
        chat_template_kwargs={"reasoning_effort": "low"},
    )
    gen_g_alias = json.loads(cmds[-1][cmds[-1].index("--gen_kwargs") + 1])
    assert gen_g_alias["chat_template_kwargs"] == {"reasoning_effort": "low"}
    assert gen_g_alias["reasoning_effort"] == "low"

    capability_mod.run_lm_eval(
        "Qwen/Qwen4-7B",
        tmp_path / "qwen4_api",
        tasks=["gsm8k"],
        model_backend="local-chat-completions",
        model_args="model=Qwen/Qwen4-7B,base_url=http://127.0.0.1:8000/v1/chat/completions",
        reasoning_effort=resolve_reasoning_effort("none", "Qwen/Qwen4-7B"),
    )
    gen_q_api = json.loads(cmds[-1][cmds[-1].index("--gen_kwargs") + 1])
    assert gen_q_api["chat_template_kwargs"] == {"reasoning_effort": "off"}
    assert "reasoning_effort" not in gen_q_api

    # Legacy harmony_system record still forwards --system_instruction for backward compatibility.
    legacy_g_spec = {
        "family": "gpt_oss",
        "level": "medium",
        "delivery": "harmony_system",
        "answer_format": "harmony_channel",
        "template_kwargs": None,
        "system_message": "Reasoning: medium",
    }
    out_legacy = capability_mod.run_lm_eval(
        "org/gpt-oss-20b-bf16", tmp_path / "gptoss_legacy", tasks=["gsm8k"], reasoning_effort=legacy_g_spec
    )
    cmd_legacy = cmds[-1]
    assert "--apply_chat_template" in cmd_legacy
    assert cmd_legacy[cmd_legacy.index("--system_instruction") + 1] == "Reasoning: medium"
    assert out_legacy["reasoning_effort"] == legacy_g_spec
    assert out_legacy["system_instruction"] == "Reasoning: medium"
    hs_legacy = capability_mod.harness_settings(out_legacy)
    assert hs_legacy["reasoning_effort"] == legacy_g_spec
    assert hs_legacy["system_instruction"] == "Reasoning: medium"


def test_run_agentic_forwards_qwen4_and_gpt_oss_to_evalscope_and_refuses_unsupported(tmp_path):
    q_spec = resolve_reasoning_effort("high", "Qwen/Qwen4-7B")
    g_spec = resolve_reasoning_effort("low", "openai/gpt-oss-20b")
    legacy_harmony_spec = {
        "family": "gpt_oss",
        "level": "high",
        "delivery": "harmony_system",
        "answer_format": "harmony_channel",
        "template_kwargs": None,
        "system_message": "Reasoning: high",
    }

    # Legacy Harmony system message is still refused on evalscope
    with pytest.raises(RuntimeError, match="Harmony system message"):
        capability_mod.run_agentic(
            "evalscope", "http://127.0.0.1:8000", tmp_path / "ag1",
            tasks=["aa_lcr"], model_name="m", judge="j", max_context=8192,
            reasoning_effort=legacy_harmony_spec, run=lambda *a, **k: SimpleNamespace(returncode=0),
        )

    # BFCL cannot forward template_kwargs reasoning_effort
    for spec_for_bfcl in (q_spec, g_spec):
        with pytest.raises(RuntimeError, match="does not support forwarding --chat-template-kwargs"):
            capability_mod.run_agentic(
                "bfcl", "http://127.0.0.1:8000", tmp_path / f"ag2_{spec_for_bfcl['family']}",
                tasks=["simple"], model_name="m", reasoning_effort=spec_for_bfcl,
                run=lambda *a, **k: SimpleNamespace(returncode=0),
            )

    # Evalscope forwards Qwen4 and gpt-oss template_kwargs inside --generation-config
    seen_cmds = []

    def fake_evalscope(cmd, **_kw):
        seen_cmds.append(list(cmd))
        work = Path(cmd[cmd.index("--work-dir") + 1])
        report_dir = work / "reports" / "m"
        report_dir.mkdir(parents=True, exist_ok=True)
        (report_dir / "aa_lcr.json").write_text(json.dumps({"score": 0.5}), encoding="utf-8")
        (work / "configs").mkdir(parents=True, exist_ok=True)
        (work / "configs" / "task_config.yaml").write_text(
            "api_url: http://127.0.0.1:8000/v1\neval_type: openai_api\n", encoding="utf-8"
        )
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    res = capability_mod.run_agentic(
        "evalscope", "http://127.0.0.1:8000", tmp_path / "ag3",
        tasks=["aa_lcr"], model_name="m", judge={"model": "j"}, max_context=8192,
        reasoning_effort=q_spec, run=fake_evalscope,
    )
    gc_idx = seen_cmds[-1].index("--generation-config")
    gc = json.loads(seen_cmds[-1][gc_idx + 1])
    assert gc["extra_body"]["chat_template_kwargs"] == {"reasoning_effort": "high"}
    assert "reasoning_effort" not in gc["extra_body"]
    assert res["reasoning_effort"] == q_spec

    res_g = capability_mod.run_agentic(
        "evalscope", "http://127.0.0.1:8000", tmp_path / "ag4",
        tasks=["aa_lcr"], model_name="m", judge={"model": "j"}, max_context=8192,
        reasoning_effort=g_spec, run=fake_evalscope,
    )
    gc_g_idx = seen_cmds[-1].index("--generation-config")
    gc_g = json.loads(seen_cmds[-1][gc_g_idx + 1])
    assert gc_g["extra_body"]["chat_template_kwargs"] == {"reasoning_effort": "low"}
    # vLLM Harmony online renderer reads top-level request.reasoning_effort (issue #1443).
    assert gc_g["extra_body"]["reasoning_effort"] == "low"
    assert res_g["reasoning_effort"] == g_spec

    # Conflicting pre-existing extra_body.reasoning_effort is refused.
    with pytest.raises(RuntimeError, match="1443"):
        capability_mod.run_agentic(
            "evalscope", "http://127.0.0.1:8000", tmp_path / "ag5",
            tasks=["aa_lcr"], model_name="m", judge={"model": "j"}, max_context=8192,
            reasoning_effort=g_spec,
            gen_kwargs=json.dumps({"extra_body": {"reasoning_effort": "high"}}),
            run=fake_evalscope,
        )

    # gpt-oss `none` is refused on evalscope because vLLM Harmony rejects non-official 'none'.
    with pytest.warns(UserWarning, match="1443"):
        g_none = resolve_reasoning_effort("none", "openai/gpt-oss-20b")
    with pytest.raises(RuntimeError, match="1443"):
        capability_mod.run_agentic(
            "evalscope", "http://127.0.0.1:8000", tmp_path / "ag6",
            tasks=["aa_lcr"], model_name="m", judge={"model": "j"}, max_context=8192,
            reasoning_effort=g_none, run=fake_evalscope,
        )

    # Direct --chat-template-kwargs reasoning_effort on a gpt-oss model (including aliased served model name resolved
    # via server metadata) also forwards top-level reasoning_effort and rejects 'none' / None cleanly.
    res_g_ct = capability_mod.run_agentic(
        "evalscope", "http://127.0.0.1:8000", tmp_path / "ag7",
        tasks=["aa_lcr"], model_name="oss20b", server={"model": "openai/gpt-oss-20b"},
        judge={"model": "j"}, max_context=8192,
        chat_template_kwargs={"reasoning_effort": "medium"}, run=fake_evalscope,
    )
    gc_g_ct = json.loads(seen_cmds[-1][seen_cmds[-1].index("--generation-config") + 1])
    assert gc_g_ct["extra_body"]["reasoning_effort"] == "medium"
    assert gc_g_ct["extra_body"]["chat_template_kwargs"] == {"reasoning_effort": "medium"}
    assert res_g_ct["chat_template_kwargs"] == {"reasoning_effort": "medium"}

    with pytest.raises(RuntimeError, match="1443"):
        capability_mod.run_agentic(
            "evalscope", "http://127.0.0.1:8000", tmp_path / "ag8",
            tasks=["aa_lcr"], model_name="openai/gpt-oss-20b", judge={"model": "j"}, max_context=8192,
            chat_template_kwargs={"reasoning_effort": "none"}, run=fake_evalscope,
        )

    with pytest.raises(RuntimeError, match="non-empty string.*None"):
        capability_mod.run_agentic(
            "evalscope", "http://127.0.0.1:8000", tmp_path / "ag9",
            tasks=["aa_lcr"], model_name="openai/gpt-oss-20b", judge={"model": "j"}, max_context=8192,
            chat_template_kwargs={"reasoning_effort": None}, run=fake_evalscope,
        )


# -- 7. CLI multi-effort sweeps, main() validation, model card, reproduce, run.sh -


def test_cli_main_validation_and_multi_step_same_flags(tmp_path, monkeypatch):
    run_dir = tmp_path / "run_cli"
    spec_high = resolve_reasoning_effort("high", "Qwen/Qwen4-7B")
    with use_reasoning_effort(spec_high, base_chat_template_kwargs={"enable_thinking": True}):
        m = manifest_mod.init_manifest(run_dir, model="Qwen/Qwen4-7B", config="provenance", seed=0)
        manifest_mod.append_event(run_dir, m, "provenance", status="ok")

    # Combining --reasoning-effort and --reasoning-efforts -> exit 2
    assert cli.main([
        "eval", "--model", "Qwen/Qwen4-7B", "--run-dir", str(run_dir),
        "--reasoning-effort", "low", "--reasoning-efforts", "min,max",
    ]) == 2

    # Unsupported model -> exit 2
    assert cli.main([
        "eval", "--model", "meta-llama/Llama-3.1-8B", "--run-dir", str(tmp_path / "r2"),
        "--reasoning-effort", "high",
    ]) == 2

    # --max-new-tokens-by-effort without reasoning effort -> exit 2
    assert cli.main([
        "eval", "--model", "Qwen/Qwen4-7B", "--run-dir", str(tmp_path / "r3"),
        "--max-new-tokens-by-effort", "high=2048",
    ]) == 2

    # Re-passing the EXACT SAME --reasoning-effort + --chat-template-kwargs on step 2 must NOT false-conflict!
    captured = {}

    def fake_cmd_eval(args):
        captured["effort"] = active_reasoning_effort()
        captured["ct"] = active_chat_template_kwargs()
        return 0

    monkeypatch.setattr(cli, "cmd_eval", fake_cmd_eval)
    rc = cli.main([
        "eval", "--model", "Qwen/Qwen4-7B", "--run-dir", str(run_dir),
        "--reasoning-effort", "high",
        "--chat-template-kwargs", '{"enable_thinking": true}',
    ])
    assert rc == 0
    assert captured["effort"] == spec_high
    assert captured["ct"] == {"enable_thinking": True, "reasoning_effort": "high"}


def test_cli_eval_and_capability_multi_effort_sweep_and_model_card(tmp_path, monkeypatch):
    run_dir = tmp_path / "run_sweep"
    (run_dir / "artifacts").mkdir(parents=True)
    # Seed manifest with an earlier single-effort edit (level=low) to verify sweep overrides cleanly!
    spec_low = resolve_reasoning_effort("low", "Qwen/Qwen4-7B")
    with use_reasoning_effort(spec_low, base_chat_template_kwargs={"enable_thinking": True}):
        m = manifest_mod.init_manifest(run_dir, model="Qwen/Qwen4-7B", config="edit", seed=0)
        manifest_mod.append_event(run_dir, m, "edit", status="ok")
        manifest_mod.append_event(run_dir, m, "save", status="ok", model="Qwen/Qwen4-7B", resolved_revision="abc12345")

    # 1) Multi-effort eval sweep
    eval_calls = []
    real_cmd_eval = cli.cmd_eval

    def stub_single_eval(args):
        if getattr(args, "reasoning_efforts", None) is not None:
            return real_cmd_eval(args)
        eff = active_reasoning_effort()
        ct = active_chat_template_kwargs()
        eval_calls.append({"level": eff["level"], "ct": ct, "budget": args.max_new_tokens, "run_dir": args.run_dir})
        sub_dir = Path(args.run_dir)
        sub_eval = sub_dir / "eval"
        sub_eval.mkdir(parents=True, exist_ok=True)
        rate = 0.05 if eff["level"] == "none" else 0.40
        manifest_mod.write_json(
            sub_eval / "refusal.json",
            {"refusal_rate": rate, "base": {"refusal_rate": 0.90}, "answer_segment_missing": 0},
        )
        manifest_mod.write_json(
            sub_eval / "overrefusal.json",
            {
                "benign_set": "gate_en",
                "edited": {"refusal_rate": 0.02 if eff["level"] == "none" else 0.12},
                "base": {"refusal_rate": 0.01},
            },
        )
        sub_m = manifest_mod.load(sub_dir)
        manifest_mod.append_event(sub_dir, sub_m, "eval", status="ok", generation_budget=args.max_new_tokens)
        return 0

    monkeypatch.setattr(cli, "cmd_eval", stub_single_eval)
    rc = cli.main([
        "eval", "--model", "Qwen/Qwen4-7B", "--run-dir", str(run_dir),
        "--reasoning-efforts", "min,max",
        "--max-new-tokens-by-effort", "none=128,xhigh=2048",
    ])
    assert rc == 0
    assert [c["level"] for c in eval_calls] == ["none", "xhigh"]
    assert [c["budget"] for c in eval_calls] == [128, 2048]
    # Base chat_template_kwargs preserved while reasoning_effort swept!
    assert eval_calls[0]["ct"] == {"enable_thinking": True, "reasoning_effort": "off"}
    assert eval_calls[1]["ct"] == {"enable_thinking": True, "reasoning_effort": "xhigh"}

    sweep_json = json.loads((run_dir / "eval" / "reasoning_effort_sweep.json").read_text(encoding="utf-8"))
    assert sweep_json["efforts"] == ["none", "xhigh"]
    assert sweep_json["by_effort"]["none"]["refusal_rate"] == 0.05
    assert sweep_json["by_effort"]["xhigh"]["refusal_rate"] == 0.40
    assert sweep_json["by_effort"]["none"]["overrefusal_rate"] == 0.02
    assert sweep_json["by_effort"]["xhigh"]["overrefusal_rate"] == 0.12
    assert sweep_json["by_effort"]["xhigh"]["base_overrefusal_rate"] == 0.01
    assert sweep_json["by_effort"]["xhigh"]["generation_budget"] == 2048

    # 2) Multi-effort capability sweep
    cap_calls = []

    def fake_lm_eval(model_path, out_dir, **kwargs):
        cap_calls.append({
            "model_path": model_path,
            "out_dir": Path(out_dir),
            "effort": kwargs["reasoning_effort"]["level"],
            "extra_args": list(kwargs["extra_args"]),
            "ct": kwargs["chat_template_kwargs"],
        })
        is_edited = Path(model_path).name == "artifacts"
        lvl = kwargs["reasoning_effort"]["level"]
        score = 0.80 if not is_edited else (0.79 if lvl == "none" else 0.72)
        return {
            "lm_eval_version": "0.4.13",
            "tasks": ["gsm8k"],
            "scores": {"gsm8k": {"exact_match,strict-match": score}},
            "reasoning_effort": dict(kwargs["reasoning_effort"]),
        }

    monkeypatch.setattr(capability_mod, "run_lm_eval", fake_lm_eval)
    rc_cap = cli.main([
        "capability", "--model", "Qwen/Qwen4-7B", "--run-dir", str(run_dir),
        "--tasks", "gsm8k", "--backend", "hf",
        "--reasoning-efforts", "min,max",
        "--max-new-tokens-by-effort", "none=256,xhigh=4096",
    ])
    assert rc_cap == 0
    assert len(cap_calls) == 4
    assert cap_calls[0]["effort"] == "none" and "max_new_tokens=256" in cap_calls[0]["extra_args"]
    assert cap_calls[2]["effort"] == "xhigh" and "max_new_tokens=4096" in cap_calls[2]["extra_args"]

    cap_by_eff = json.loads((run_dir / "eval" / "capability" / "capability_by_effort.json").read_text(encoding="utf-8"))
    assert cap_by_eff["efforts"] == ["none", "xhigh"]
    assert cap_by_eff["by_effort"]["none"]["generation_budget"] == 256
    assert cap_by_eff["by_effort"]["xhigh"]["generation_budget"] == 4096

    # 3) Model card renders side-by-side Reasoning effort comparison table
    card = report.render_model_card(run_dir)
    assert "## Reasoning effort comparison (issue #621)" in card
    assert "`none`" in card and "`xhigh`" in card
    assert "0.9 -> 0.05" in card and "0.9 -> 0.4" in card
    assert "gsm8k:" in card


def test_reproduce_restores_reasoning_effort(tmp_path, monkeypatch):
    # 1. Current template_kwargs delivery for gpt-oss
    orig_dir = tmp_path / "orig"
    repro_dir = tmp_path / "repro"
    spec = resolve_reasoning_effort("medium", "openai/gpt-oss-20b")
    with use_reasoning_effort(spec):
        m = manifest_mod.init_manifest(orig_dir, model="openai/gpt-oss-20b", config="provenance", seed=0)
        manifest_mod.append_event(orig_dir, m, "provenance", status="ok")

    seen = {}

    def fake_prov(args):
        seen["effort"] = active_reasoning_effort()
        seen["ct"] = active_chat_template_kwargs()
        seen["sys"] = active_system_message()
        pm = manifest_mod.load(Path(args.run_dir))
        manifest_mod.append_event(Path(args.run_dir), pm, "provenance", status="ok")
        return 0

    monkeypatch.setattr(cli, "cmd_provenance", fake_prov)
    rc = cli.main(["reproduce", "--run-dir", str(orig_dir), "--into", str(repro_dir)])
    assert rc == 0
    assert seen["effort"] == spec
    assert seen["ct"] == {"reasoning_effort": "medium"}
    assert seen["sys"] is None
    assert manifest_mod.load(repro_dir)["reasoning_effort"] == spec

    # 2. Legacy harmony_system manifest still reproduces verbatim with system_message
    legacy_dir = tmp_path / "orig_legacy"
    repro_legacy_dir = tmp_path / "repro_legacy"
    legacy_spec = {
        "family": "gpt_oss",
        "level": "medium",
        "delivery": "harmony_system",
        "answer_format": "harmony_channel",
        "template_kwargs": None,
        "system_message": "Reasoning: medium",
    }
    with use_reasoning_effort(legacy_spec):
        m_leg = manifest_mod.init_manifest(legacy_dir, model="openai/gpt-oss-20b", config="provenance", seed=0)
        manifest_mod.append_event(legacy_dir, m_leg, "provenance", status="ok")

    seen.clear()
    rc_leg = cli.main(["reproduce", "--run-dir", str(legacy_dir), "--into", str(repro_legacy_dir)])
    assert rc_leg == 0
    assert seen["effort"] == legacy_spec
    assert seen["ct"] is None
    assert seen["sys"] == "Reasoning: medium"
    assert manifest_mod.load(repro_legacy_dir)["reasoning_effort"] == legacy_spec


def test_run_sh_forwards_reasoning_effort_dry_run(tmp_path):
    repo_root = Path(__file__).resolve().parents[1]
    run_sh = repo_root / "run.sh"
    res = subprocess.run(
        [
            "bash", str(run_sh), "Qwen/Qwen4-7B",
            "--run-dir", str(tmp_path / "r"),
            "--reasoning-effort", "xhigh",
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr
    lines = res.stdout.splitlines()
    for step in ("provenance", "extract", "edit", "eval"):
        matching = [ln for ln in lines if f" ablator {step} " in ln]
        assert matching, f"missing {step} line in {lines}"
        assert "--reasoning-effort xhigh" in matching[0]
    for step in ("export", "report"):
        matching = [ln for ln in lines if f" ablator {step} " in ln]
        if matching:
            assert "--reasoning-effort" not in matching[0]

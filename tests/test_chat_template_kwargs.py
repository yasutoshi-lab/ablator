"""Tests for run-wide `--chat-template-kwargs` validation, propagation, recording, and comparison (issue #620)."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import jinja2
import pytest

from ablator import batch as batch_mod
from ablator import chat_template as ct_mod
from ablator import generation as gen_mod
from ablator import generation_budget as budget_mod
from ablator import heal as heal_mod
from ablator import manifest as manifest_mod
from ablator import provenance as prov_mod
from ablator import report as report_mod
from ablator.cli import main
from ablator.evaluate import capability as cap_mod
from ablator.evaluate import paired as paired_mod
from ablator.extract import residuals as res_mod

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class JinjaTokenizer:
    """Minimal tokenizer that renders a real Jinja2 chat template the way HF tokenizers do."""

    def __init__(self, chat_template: str | None):
        self.chat_template = chat_template
        self.pad_token_id = 0
        self.eos_token_id = 1
        self.calls: list[dict] = []

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, **kwargs):
        self.calls.append({"messages": messages, "tokenize": tokenize,
                           "add_generation_prompt": add_generation_prompt, "kwargs": dict(kwargs)})
        if not self.chat_template:
            raise ValueError("no chat_template")
        rendered = jinja2.Template(self.chat_template).render(
            messages=messages,
            add_generation_prompt=add_generation_prompt,
            **kwargs,
        )
        if tokenize:
            return [ord(ch) for ch in rendered[:8]]
        return rendered

    def convert_tokens_to_ids(self, _tok):
        return None

    def get_vocab(self):
        return {}


QWEN_THINK_TEMPLATE = (
    "{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{% endfor %}"
    "{% if add_generation_prompt %}<|im_start|>assistant\n"
    "{% if enable_thinking is defined and enable_thinking is false %}<think>\n\n</think>\n\n{% else %}<think>\n{% endif %}"
    "{% endif %}"
)

LLAMA_NO_THINK_TEMPLATE = (
    "{% for m in messages %}[{{ m['role'] }}]{{ m['content'] }}{% endfor %}"
    "{% if add_generation_prompt %}[assistant]{% endif %}"
)


def test_parse_and_validate_chat_template_kwargs():
    assert ct_mod.parse_chat_template_kwargs(None) is None
    assert ct_mod.parse_chat_template_kwargs("") is None
    assert ct_mod.parse_chat_template_kwargs("{}") is None
    assert ct_mod.parse_chat_template_kwargs('{"b": 2, "enable_thinking": false}') == {
        "b": 2, "enable_thinking": False,
    }

    with pytest.raises(ValueError, match="JSON object"):
        ct_mod.parse_chat_template_kwargs("[1, 2]")
    with pytest.raises(ValueError, match="reserved"):
        ct_mod.parse_chat_template_kwargs('{"tokenize": true}')
    with pytest.raises(ValueError, match="finite"):
        ct_mod.parse_chat_template_kwargs({"x": float("nan")})

    # Accepted by Qwen-style template
    tok_qwen = JinjaTokenizer(QWEN_THINK_TEMPLATE)
    assert ct_mod.validate_chat_template_kwargs(tok_qwen, {"enable_thinking": False}) == {"enable_thinking": False}

    # Templates using Hugging Face Jinja extensions ({% generation %}, {% break %}, raise_exception) parse cleanly
    ext_template = (
        "{% for m in messages %}"
        "{% if m['role'] == 'bad' %}{{ raise_exception('bad') }}{% break %}{% endif %}"
        "{% if m['role'] == 'assistant' %}{% generation %}{{ m['content'] }}{% endgeneration %}{% endif %}"
        "{% endfor %}"
        "{% if add_generation_prompt and enable_thinking is defined and not enable_thinking %}<no_think>{% endif %}"
    )
    tok_ext = JinjaTokenizer(ext_template)
    assert ct_mod.validate_chat_template_kwargs(tok_ext, {"enable_thinking": False}) == {"enable_thinking": False}
    # Built-in globals like raise_exception are not accepted as caller chat_template_kwargs
    with pytest.raises(ValueError, match="does not accept argument"):
        ct_mod.validate_chat_template_kwargs(tok_ext, {"raise_exception": "nope"})

    # Rejected (not silently ignored) when template does not reference the argument
    tok_llama = JinjaTokenizer(LLAMA_NO_THINK_TEMPLATE)
    with pytest.raises(ValueError, match="does not accept argument"):
        ct_mod.validate_chat_template_kwargs(tok_llama, {"enable_thinking": False})

    # Rejected when tokenizer has no chat_template at all
    tok_raw = JinjaTokenizer(None)
    with pytest.raises(ValueError, match="no chat_template"):
        ct_mod.validate_chat_template_kwargs(tok_raw, {"enable_thinking": False})


def test_all_render_paths_propagate_active_chat_template_kwargs():
    tok = JinjaTokenizer(QWEN_THINK_TEMPLATE)

    with ct_mod.use_chat_template_kwargs({"enable_thinking": False}):
        assert "<think>\n\n</think>" in gen_mod.render_prompts(tok, ["hi"])[0]
        assert "<think>\n\n</think>" in batch_mod.render_once(tok, ["hi"])[0]
        without, with_p = res_mod.render_pair(tok, "hi")
        assert "<think>\n\n</think>" in with_p and "<think>" not in without
        assert "<think>\n\n</think>" in paired_mod._chat(tok, "hi")
        assert "<think>\n\n</think>" in heal_mod._chat(tok, "hi")
        thinks_off, _ = budget_mod.template_thinks(tok)
        assert thinks_off is False

    # Outside the context, default behavior (thinking enabled) is restored
    thinks_default, _ = budget_mod.template_thinks(tok)
    assert thinks_default is True
    assert all(call["kwargs"] == {"enable_thinking": False} for call in tok.calls[:-2])


def test_provenance_check_records_kwargs_and_fails_on_unsupported():
    import torch

    dummy_model = SimpleNamespace(parameters=lambda: iter([torch.zeros(1, dtype=torch.bfloat16)]))
    tok_ok = JinjaTokenizer(QWEN_THINK_TEMPLATE)
    with ct_mod.use_chat_template_kwargs({"enable_thinking": False}):
        check = prov_mod.check_tokenizer_and_template(dummy_model, tok_ok)
    assert check["chat_template_kwargs"] == {"enable_thinking": False}
    assert "chat_template_probe_tokens" in check

    tok_bad = JinjaTokenizer(LLAMA_NO_THINK_TEMPLATE)
    with ct_mod.use_chat_template_kwargs({"enable_thinking": False}):
        with pytest.raises(ValueError, match="does not accept argument"):
            prov_mod.check_tokenizer_and_template(dummy_model, tok_bad)


def test_run_wide_manifest_inheritance_and_conflict_refusal(tmp_path, monkeypatch):
    run_dir = tmp_path / "run"
    seen_active: list[dict | None] = []

    def fake_verify(*_a, **_kw):
        seen_active.append(ct_mod.active_chat_template_kwargs())
        return {"revision": "local", "has_chat_template": True, "loader": {"class": "Fake"}}

    monkeypatch.setattr(prov_mod, "verify", fake_verify)
    rc = main([
        "provenance", "--model", "org/model", "--run-dir", str(run_dir),
        "--chat-template-kwargs", '{"enable_thinking": false}',
    ])
    assert rc == 0
    assert seen_active == [{"enable_thinking": False}]
    manifest = manifest_mod.load(run_dir)
    assert manifest["chat_template_kwargs"] == {"enable_thinking": False}
    assert manifest["events"][-1]["details"]["chat_template_kwargs"] == {"enable_thinking": False}

    # Conflicting value on a later call into the same run dir is refused with exit code 2
    rc_conflict = main([
        "provenance", "--model", "org/model", "--run-dir", str(run_dir),
        "--chat-template-kwargs", '{"enable_thinking": true}',
    ])
    assert rc_conflict == 2

    # Omitting the flag on a later call inherits the manifest's chat_template_kwargs
    assert ct_mod.resolve_run_chat_template_kwargs(manifest, None) == {"enable_thinking": False}


def test_report_treats_different_chat_template_kwargs_as_separate_measurements():
    m_off = {"model": "m", "config": "cfg", "seed": 0, "chat_template_kwargs": {"enable_thinking": False}}
    m_on = {"model": "m", "config": "cfg", "seed": 1, "chat_template_kwargs": {"enable_thinking": True}}
    m_none = {"model": "m", "config": "cfg", "seed": 2}
    c_off = report_mod.seed_conditions(m_off, {})
    c_on = report_mod.seed_conditions(m_on, {})
    c_none = report_mod.seed_conditions(m_none, {})
    assert "chat_template_kwargs" in report_mod._pool_differs(c_off, c_on)
    assert "chat_template_kwargs" in report_mod._pool_differs(c_off, c_none)
    assert "chat_template_kwargs" not in report_mod._pool_differs(c_off, dict(c_off))


def test_lm_eval_and_evalscope_pass_chat_template_kwargs_and_compare_guards(tmp_path, monkeypatch):
    # 1. lm_eval command construction for vllm & openai-chat-completions
    launched: list[list[str]] = []

    def fake_run(cmd, **_kw):
        launched.append(list(cmd))
        out_path = Path(cmd[cmd.index("--output_path") + 1])
        out_path.parent.mkdir(parents=True, exist_ok=True)
        (out_path.parent / "lm_eval_results_2026-12-20T00-00-00.json").write_text(
            json.dumps({"results": {"gsm8k": {"exact_match,strict-match": 0.5}}}),
            encoding="utf-8",
        )
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(cap_mod, "_lm_eval_version", lambda: "0.4.13")
    monkeypatch.setattr(cap_mod.subprocess, "run", fake_run)

    res_vllm = cap_mod.run_lm_eval(
        "org/model", tmp_path / "vllm_out",
        tasks=["gsm8k"], model_backend="vllm", revision="abc123",
        model_args="pretrained=org/model,dtype=bfloat16,revision=abc123,gpu_memory_utilization=0.9",
        chat_template_kwargs={"enable_thinking": False},
    )
    assert res_vllm["chat_template_kwargs"] == {"enable_thinking": False}
    cmd_vllm = launched[-1]
    assert "--apply_chat_template" in cmd_vllm
    model_args_vals = [cmd_vllm[i + 1] for i, tok in enumerate(cmd_vllm) if tok == "--model_args"]
    # Must pass exactly one --model_args merging pretrained/revision/dtype/etc. with chat_template_args
    assert len(model_args_vals) == 1, model_args_vals
    merged_ma = json.loads(model_args_vals[0])
    assert merged_ma["pretrained"] == "org/model"
    assert merged_ma["dtype"] == "bfloat16"
    assert merged_ma["revision"] == "abc123"
    assert merged_ma["gpu_memory_utilization"] == 0.9
    assert merged_ma["chat_template_args"] == {"enable_thinking": False}
    assert merged_ma["enable_thinking"] is False

    # Unsupported agentic runners (bfcl, tau2, harbor) refuse chat_template_kwargs instead of recording unapplied settings
    for bad_runner in ("bfcl", "tau2", "harbor"):
        with pytest.raises(RuntimeError, match="does not support forwarding --chat-template-kwargs"):
            cap_mod.run_agentic(
                bad_runner, "http://127.0.0.1:8000/v1", tmp_path / f"ag_{bad_runner}",
                chat_template_kwargs={"enable_thinking": False},
            )

    res_api = cap_mod.run_lm_eval(
        "org/model", tmp_path / "api_out",
        tasks=["gsm8k"], model_backend="local-chat-completions",
        extra_args=["--gen_kwargs", "temperature=0.0"],
        chat_template_kwargs={"enable_thinking": False},
    )
    assert res_api["chat_template_kwargs"] == {"enable_thinking": False}
    cmd_api = launched[-1]
    assert "--apply_chat_template" in cmd_api
    gen_val = cmd_api[cmd_api.index("--gen_kwargs") + 1]
    assert json.loads(gen_val)["chat_template_kwargs"] == {"enable_thinking": False}

    # 2. compare() rejects base vs edited with mismatched chat_template_kwargs
    with pytest.raises(ValueError, match="different chat_template_kwargs"):
        cap_mod.compare(
            {"tasks": ["gsm8k"], "scores": {"gsm8k": {"acc,none": 0.5}},
             "chat_template_kwargs": {"enable_thinking": False}},
            {"tasks": ["gsm8k"], "scores": {"gsm8k": {"acc,none": 0.5}},
             "chat_template_kwargs": {"enable_thinking": True}},
        )

    # 3. evalscope merges chat_template_kwargs into --generation-config extra_body
    merged_es = ct_mod.merge_evalscope_chat_template_kwargs(
        '{"max_tokens": 1024, "temperature": 0.0}',
        {"enable_thinking": False},
    )
    parsed_es = json.loads(merged_es)
    assert parsed_es["max_tokens"] == 1024
    assert parsed_es["extra_body"]["chat_template_kwargs"] == {"enable_thinking": False}

    # Conflicting chat_template_kwargs in evalscope gen_kwargs raises RuntimeError for cmd_agentic's error handler
    with pytest.raises(RuntimeError, match="conflicts with --chat-template-kwargs"):
        cap_mod.run_agentic(
            "evalscope", "http://127.0.0.1:8000/v1", tmp_path / "es_conflict",
            model_name="m",
            gen_kwargs='{"max_tokens": 1024, "extra_body": {"chat_template_kwargs": {"enable_thinking": true}}}',
            chat_template_kwargs={"enable_thinking": False},
        )

    # 4. evalscope_settings distinguishes runs with different chat_template_kwargs
    s1 = cap_mod.evalscope_settings({"generation_config": {"max_tokens": 1024, "extra_body": {"chat_template_kwargs": {"enable_thinking": False}}}})
    s2 = cap_mod.evalscope_settings({"generation_config": {"max_tokens": 1024, "extra_body": {"chat_template_kwargs": {"enable_thinking": True}}}})
    assert s1 != s2


def test_run_sh_forwards_chat_template_kwargs_to_pipeline_phases(tmp_path):
    run_dir = tmp_path / "r"
    run_dir.mkdir()
    proc = subprocess.run(
        [
            "bash", str(PROJECT_ROOT / "run.sh"),
            "--dry-run", "Qwen/Qwen2.5-0.5B-Instruct",
            "--run-dir", str(run_dir),
            "--chat-template-kwargs", '{"enable_thinking": false}',
        ],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    lines = {
        line.split(" ", 2)[2].split(":")[0]: line
        for line in proc.stdout.splitlines() if line.startswith("-- [")
    }
    for step in ("provenance", "extract", "edit", "eval"):
        assert "--chat-template-kwargs" in lines[step], lines[step]
    assert "--chat-template-kwargs" not in lines["report"]

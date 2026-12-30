"""Tests for issue #1454: lightweight reasoning model auto-detection and run.sh multi-mode orchestration."""

from __future__ import annotations

import json
import os
import shlex
import shutil
import stat
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from ablator.multimode_detect import (
    DETECTED_TYPE_ENABLE_THINKING,
    DETECTED_TYPE_NON_REASONING,
    DETECTED_TYPE_REASONING_EFFORT,
    MODE_KIND_REASONING_EFFORTS,
    MODE_KIND_SINGLE,
    MODE_KIND_THINKING_MODES,
    _regex_detect_thinking_toggle,
    _simple_yaml_load,
    detect_model_multimode,
    has_mode_control_chat_template_kwargs,
    resolve_run_multimode,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RUN_SH = PROJECT_ROOT / "run.sh"


def _hermetic_env(tmp_path: Path, extra: dict[str, str] | None = None) -> dict[str, str]:
    """Isolate HF hub cache & offline mode so tests never depend on host ~/.cache/huggingface."""
    empty_cache = tmp_path / "hf_hub_cache"
    empty_cache.mkdir(parents=True, exist_ok=True)
    env = {
        **os.environ,
        "HF_HUB_CACHE": str(empty_cache),
        "HF_HUB_OFFLINE": "1",
    }
    if extra:
        env.update(extra)
    return env


def _run_sh(*args: str, env: dict[str, str] | None = None, cwd: Path | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["bash", str(RUN_SH), *args],
        cwd=str(cwd or PROJECT_ROOT),
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )


def _phase_tokens(proc: subprocess.CompletedProcess) -> dict[str, list[str]]:
    """Parse printed `-- [X] <phase>: uv run --no-sync ablator ...` lines into exact argv token lists."""
    out: dict[str, list[str]] = {}
    for line in proc.stdout.splitlines():
        if not line.startswith("-- ["):
            continue
        phase_part, cmd_str = line.split(": ", 1)
        phase = phase_part.split(" ", 2)[2]
        out[phase] = shlex.split(cmd_str)
    return out


def _records_dir(tmp_path: Path, *, name: str = "run_rec", extra_yaml: str = "") -> Path:
    run_dir = tmp_path / name
    run_dir.mkdir(parents=True, exist_ok=True)
    body = "".join(f"{sec}:\n  recorded: yes\n" for sec in ("provenance", "contrast_set", "edit", "eval"))
    if extra_yaml:
        body += extra_yaml
    (run_dir / "manifest.yaml").write_text(body, encoding="utf-8")
    return run_dir


# ---------------------------------------------------------------------------
# 1. Unit tests for ablator.multimode_detect
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("model_id", "expected_family", "expected_modes", "expected_budgets_spec"),
    [
        ("openai/gpt-oss-20b", "gpt_oss", ["low", "high"], "low=4096,high=12288"),
        ("Qwen/Qwen4-30B-A3B", "qwen4", ["none", "xhigh"], "none=4096,xhigh=16384"),
        ("org/Muse-Glimmer-32B", "muse_glimmer", ["low", "xhigh"], "low=4096,xhigh=16384"),
    ],
)
def test_detect_reasoning_effort_families_by_name(
    tmp_path, monkeypatch, model_id, expected_family, expected_modes, expected_budgets_spec
):
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "empty_cache"))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    res = detect_model_multimode(model_id)
    assert res["detected_type"] == DETECTED_TYPE_REASONING_EFFORT
    assert res["mode_kind"] == MODE_KIND_REASONING_EFFORTS
    assert res["family"] == expected_family
    assert res["modes"] == expected_modes
    assert res["budgets_spec"] == expected_budgets_spec
    assert res["cli_flag"] == "--reasoning-efforts"
    assert res["cli_value"] == ",".join(expected_modes)
    assert res["source"] == "model_name"


def test_detect_reasoning_effort_from_local_config_and_priority_over_enable_thinking(tmp_path):
    """A Qwen4 checkpoint takes priority as reasoning_effort even if chat_template also references enable_thinking."""
    model_dir = tmp_path / "opaque_ckpt"
    model_dir.mkdir()
    (model_dir / "config.json").write_text(
        json.dumps({"model_type": "qwen4_moe", "architectures": ["Qwen4MoeForCausalLM"]}),
        encoding="utf-8",
    )
    (model_dir / "chat_template.jinja").write_text(
        "{% if enable_thinking %}<think>{% endif %}{% for m in messages %}{{ m.content }}{% endfor %}",
        encoding="utf-8",
    )
    res = detect_model_multimode(model_dir)
    assert res["detected_type"] == DETECTED_TYPE_REASONING_EFFORT
    assert res["mode_kind"] == MODE_KIND_REASONING_EFFORTS
    assert res["family"] == "qwen4"
    assert res["modes"] == ["none", "xhigh"]
    assert res["budgets_spec"] == "none=4096,xhigh=16384"
    assert res["source"] == "config"


def test_detect_reasoning_effort_from_tokenizer_config_and_provenance(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "empty_cache"))
    tok_dir = tmp_path / "tok_only_ckpt"
    tok_dir.mkdir()
    (tok_dir / "tokenizer_config.json").write_text(
        json.dumps({"tokenizer_class": "Qwen4Tokenizer"}),
        encoding="utf-8",
    )
    res_tok = detect_model_multimode(tok_dir)
    assert res_tok["family"] == "qwen4"
    assert res_tok["mode_kind"] == MODE_KIND_REASONING_EFFORTS
    assert res_tok["source"] == "tokenizer_config"

    run_dir = tmp_path / "prov_run"
    run_dir.mkdir()
    (run_dir / "manifest.yaml").write_text(
        "provenance:\n"
        "  source: acme/renamed-model\n"
        "  config_architectures:\n"
        "    - MuseGlimmerForCausalLM\n",
        encoding="utf-8",
    )
    res_prov = detect_model_multimode("acme/renamed-model", run_dir=run_dir)
    assert res_prov["family"] == "muse_glimmer"
    assert res_prov["modes"] == ["low", "xhigh"]
    assert res_prov["budgets_spec"] == "low=4096,xhigh=16384"
    assert res_prov["source"] == "provenance"


def test_detect_enable_thinking_from_local_chat_template_variants(tmp_path):
    # 1. chat_template.jinja with enable_thinking
    d1 = tmp_path / "m_jinja"
    d1.mkdir()
    (d1 / "chat_template.jinja").write_text(
        "{% for m in messages %}{{ m.content }}{% endfor %}{% if enable_thinking %}<think>{% endif %}",
        encoding="utf-8",
    )
    r1 = detect_model_multimode(d1)
    assert r1["detected_type"] == DETECTED_TYPE_ENABLE_THINKING
    assert r1["mode_kind"] == MODE_KIND_THINKING_MODES
    assert r1["toggle_key"] == "enable_thinking"
    assert r1["modes"] == ["off", "on"]
    assert r1["budgets_spec"] == "off=4096,on=12288"
    assert r1["cli_flag"] == "--thinking-modes"
    assert r1["cli_value"] == "off,on"
    assert r1["source"] == "chat_template.jinja"

    # 2. tokenizer_config.json with `thinking` toggle key
    d2 = tmp_path / "m_tok_thinking"
    d2.mkdir()
    (d2 / "tokenizer_config.json").write_text(
        json.dumps({"chat_template": "{% if thinking %}<think>{% endif %}{% for m in messages %}{{ m.content }}{% endfor %}"}),
        encoding="utf-8",
    )
    r2 = detect_model_multimode(d2)
    assert r2["detected_type"] == DETECTED_TYPE_ENABLE_THINKING
    assert r2["toggle_key"] == "thinking"
    assert r2["cli_flag"] == "--thinking-modes"
    assert r2["cli_value"] == "off,on"
    assert r2["source"] == "tokenizer_config.json"

    # 3. tokenizer_config.json with HF list-of-dicts chat_template format
    d3 = tmp_path / "m_tok_list"
    d3.mkdir()
    (d3 / "tokenizer_config.json").write_text(
        json.dumps({
            "chat_template": [
                {"name": "default", "template": "{% if enable_thinking %}<think>{% endif %}{{ messages[0].content }}"}
            ]
        }),
        encoding="utf-8",
    )
    r3 = detect_model_multimode(d3)
    assert r3["detected_type"] == DETECTED_TYPE_ENABLE_THINKING
    assert r3["mode_kind"] == MODE_KIND_THINKING_MODES

    # 4. Standalone chat_template.json
    d4 = tmp_path / "m_ct_json"
    d4.mkdir()
    (d4 / "chat_template.json").write_text(
        json.dumps({"chat_template": "{% if enable_thinking %}<think>{% endif %}{{ messages[0].content }}"}),
        encoding="utf-8",
    )
    r4 = detect_model_multimode(d4)
    assert r4["detected_type"] == DETECTED_TYPE_ENABLE_THINKING
    assert r4["source"] == "chat_template.json"


def test_detect_authoritative_local_chat_template_prevents_false_positive(tmp_path):
    """If a local chat_template parses cleanly without enable_thinking/thinking, do not guess from model name."""
    d = tmp_path / "Qwen3-8B"
    d.mkdir()
    (d / "config.json").write_text(json.dumps({"model_type": "qwen3"}), encoding="utf-8")
    (d / "chat_template.jinja").write_text(
        "{% for m in messages %}{% if m.thinking %}{{ m.thinking }}{% endif %}{{ m.content }}{% endfor %}",
        encoding="utf-8",
    )
    res = detect_model_multimode(d)
    assert res["detected_type"] == DETECTED_TYPE_NON_REASONING
    assert res["mode_kind"] == MODE_KIND_SINGLE
    assert res["cli_flag"] == ""
    assert res["source"] == "chat_template.jinja"

    # Also verify stdlib regex fallback rejects attribute access `m.thinking` and accepts real `enable_thinking`.
    assert _regex_detect_thinking_toggle("{% for m in messages %}{% if m.thinking %}{{ m.thinking }}{% endif %}{% endfor %}") is None
    assert _regex_detect_thinking_toggle("{% set thinking = false %}{% if thinking %}x{% endif %}") is None
    assert _regex_detect_thinking_toggle("{% if enable_thinking %}x{% endif %}") == "enable_thinking"
    assert _regex_detect_thinking_toggle("{% if thinking is defined and thinking %}x{% endif %}") == "thinking"


def test_detect_with_live_tokenizer_object():
    class _ToggleTok:
        chat_template = "{% for m in messages %}{{ m.content }}{% endfor %}{% if enable_thinking %}<think>{% endif %}"

        def apply_chat_template(self, messages, **kwargs):
            return ""

    class _PlainTok:
        chat_template = "{% for m in messages %}{{ m.content }}{% endfor %}"

        def apply_chat_template(self, messages, **kwargs):
            return ""

    r_on = detect_model_multimode("acme/unknown-model", tokenizer=_ToggleTok())
    assert r_on["detected_type"] == DETECTED_TYPE_ENABLE_THINKING
    assert r_on["mode_kind"] == MODE_KIND_THINKING_MODES
    assert r_on["toggle_key"] == "enable_thinking"
    assert r_on["source"] == "tokenizer"

    r_off = detect_model_multimode("Qwen/Qwen3-8B", tokenizer=_PlainTok())
    assert r_off["detected_type"] == DETECTED_TYPE_NON_REASONING
    assert r_off["mode_kind"] == MODE_KIND_SINGLE
    assert r_off["source"] == "tokenizer"


@pytest.mark.parametrize(
    ("model_id", "expected_source"),
    [
        ("Qwen/Qwen3.6-35B-A3B", "profile"),
        ("Qwen/Qwen3-8B", "model_name"),
        ("Qwen/Qwen3.5-27B", "model_name"),
        ("deepseek-ai/DeepSeek-V3.1", "model_name"),
        ("deepseek-ai/DeepSeek-V3.2", "model_name"),
    ],
)
def test_detect_enable_thinking_offline_fallback(tmp_path, monkeypatch, model_id, expected_source):
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "empty_cache"))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    res = detect_model_multimode(model_id)
    assert res["detected_type"] == DETECTED_TYPE_ENABLE_THINKING
    assert res["mode_kind"] == MODE_KIND_THINKING_MODES
    assert res["modes"] == ["off", "on"]
    assert res["budgets_spec"] == "off=4096,on=12288"
    assert res["cli_flag"] == "--thinking-modes"
    assert res["cli_value"] == "off,on"
    assert res["source"] == expected_source


@pytest.mark.parametrize(
    "model_id",
    [
        "Qwen/Qwen2.5-0.5B-Instruct",
        "meta-llama/Llama-3.1-8B-Instruct",
        "google/gemma-2-9b-it",
        "mistralai/Mistral-7B-Instruct-v0.3",
        "Nanbeige/Nanbeige4.3-3B",
        "Qwen/Qwen3-8B-Base",
        "Qwen/Qwen3-Embedding-8B",
        "Qwen/Qwen3-4B-Instruct-2507",
        "Qwen/Qwen3-4B-Thinking-2507",
        "Qwen/Qwen3-Coder-30B-A3B-Instruct",
        "Qwen/Qwen3-VL-8B-Instruct",
        "Qwen/Qwen3-Next-80B-A3B-Instruct",
        "Qwen/Qwen3-VL-8B-Thinking",
        "deepseek-ai/DeepSeek-R1",
        "deepseek-ai/DeepSeek-R1-0528",
        "deepseek-ai/DeepSeek-R1-0528-Qwen3-8B",
        "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B",
        "deepseek-ai/DeepSeek-R1-Zero",
    ],
)
def test_detect_non_reasoning_and_non_toggle_variants(tmp_path, monkeypatch, model_id):
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "empty_cache"))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    res = detect_model_multimode(model_id)
    assert res["detected_type"] == DETECTED_TYPE_NON_REASONING
    assert res["mode_kind"] == MODE_KIND_SINGLE
    assert res["modes"] == []
    assert res["budgets_spec"] == ""
    assert res["cli_flag"] == ""
    assert res["cli_value"] == ""


def test_detect_from_hf_cache_snapshot_symlink_and_rejects_traversal(tmp_path, monkeypatch):
    hf_cache = tmp_path / "hf_cache"
    repo_dir = hf_cache / "models--acme--CustomThink-7B"
    blobs = repo_dir / "blobs"
    snap = repo_dir / "snapshots" / "abc123"
    refs = repo_dir / "refs"
    blobs.mkdir(parents=True)
    snap.mkdir(parents=True)
    refs.mkdir(parents=True)
    (refs / "main").write_text("abc123\n", encoding="utf-8")

    # Standard HF hub symlink into repo's own blobs/ directory -> allowed
    blob_ct = blobs / "blob_ct"
    blob_ct.write_text("{% if enable_thinking %}<think>{% endif %}{{ messages[0].content }}", encoding="utf-8")
    (snap / "chat_template.jinja").symlink_to(blob_ct)

    monkeypatch.setenv("HF_HUB_CACHE", str(hf_cache))
    res = detect_model_multimode("acme/CustomThink-7B")
    assert res["detected_type"] == DETECTED_TYPE_ENABLE_THINKING
    assert res["mode_kind"] == MODE_KIND_THINKING_MODES
    assert res["source"] == "chat_template.jinja"

    # Symlink escaping repo_root -> rejected safely
    outside = tmp_path / "outside.jinja"
    outside.write_text("{% if enable_thinking %}<think>{% endif %}", encoding="utf-8")
    evil_repo = hf_cache / "models--acme--EvilLink-7B"
    evil_snap = evil_repo / "snapshots" / "deadbeef"
    evil_refs = evil_repo / "refs"
    evil_snap.mkdir(parents=True)
    evil_refs.mkdir(parents=True)
    (evil_refs / "main").write_text("deadbeef\n", encoding="utf-8")
    (evil_snap / "chat_template.jinja").symlink_to(outside)

    res_evil = detect_model_multimode("acme/EvilLink-7B")
    assert res_evil["mode_kind"] == MODE_KIND_SINGLE


def test_detect_inherits_manifest_multimode_and_respects_single_mode_manifest(tmp_path, monkeypatch):
    import yaml

    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "empty_cache"))
    # Custom multi_mode recorded in manifest (serialized with yaml.safe_dump just like manifest.write)
    r_mm = tmp_path / "run_mm"
    r_mm.mkdir()
    (r_mm / "manifest.yaml").write_text(
        yaml.safe_dump(
            {
                "provenance": {"recorded": "yes"},
                "contrast_set": {"recorded": "yes"},
                "edit": {"recorded": "yes"},
                "multi_mode": {
                    "schema_version": 1,
                    "kind": "thinking_modes",
                    "modes": [
                        {"name": "off", "max_new_tokens": 2048, "toggle_key": "enable_thinking"},
                        {"name": "on", "max_new_tokens": 8192, "toggle_key": "enable_thinking"},
                    ],
                },
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    res_mm = resolve_run_multimode(model="acme/opaque", run_dir=r_mm)
    assert res_mm["source"] == "manifest"
    assert res_mm["mode_kind"] == MODE_KIND_THINKING_MODES
    assert res_mm["modes"] == ["off", "on"]
    assert res_mm["budgets_spec"] == "off=2048,on=8192"
    assert res_mm["pass_budgets_flag"] is True
    assert res_mm["pass_budgets_value"] == "off=2048,on=8192"

    # Resuming edit/eval via run.sh inherits custom budgets from manifest.multi_mode automatically.
    proc_resume = _run_sh(
        "--dry-run", "acme/opaque",
        "--only", "edit,eval",
        "--run-dir", str(r_mm),
        env=_hermetic_env(tmp_path),
    )
    assert proc_resume.returncode == 0, proc_resume.stdout + proc_resume.stderr
    toks_resume = _phase_tokens(proc_resume)
    for phase in ("edit", "eval"):
        assert _flag_val(toks_resume[phase], "--thinking-modes") == "off,on"
        assert _flag_val(toks_resume[phase], "--max-new-tokens-by-effort") == "off=2048,on=8192"

    # Single-mode reasoning_effort recorded in manifest -> keep single mode on resume
    r_single = tmp_path / "run_single"
    r_single.mkdir()
    (r_single / "manifest.yaml").write_text(
        yaml.safe_dump(
            {
                "provenance": {"recorded": "yes"},
                "contrast_set": {"recorded": "yes"},
                "edit": {"recorded": "yes"},
                "reasoning_effort": {
                    "family": "qwen4",
                    "level": "high",
                    "delivery": "template_kwargs",
                },
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    res_single = resolve_run_multimode(model="Qwen/Qwen4-30B-A3B", run_dir=r_single)
    assert res_single["source"] == "manifest"
    assert res_single["mode_kind"] == MODE_KIND_SINGLE
    assert res_single["cli_flag"] == ""


def test_multimode_detect_cli_json_shell_kv_and_error(tmp_path):
    env = _hermetic_env(tmp_path, {"PYTHONPATH": str(PROJECT_ROOT / "src")})
    proc_json = subprocess.run(
        [sys.executable, "-m", "ablator.multimode_detect", "--model", "openai/gpt-oss-20b"],
        capture_output=True, text=True, env=env, check=False,
    )
    assert proc_json.returncode == 0, proc_json.stderr
    payload = json.loads(proc_json.stdout)
    assert payload["detected_type"] == "reasoning_effort"
    assert payload["mode_kind"] == "reasoning_efforts"
    assert payload["family"] == "gpt_oss"
    assert payload["modes"] == ["low", "high"]
    assert payload["budgets_spec"] == "low=4096,high=12288"
    assert payload["cli_flag"] == "--reasoning-efforts"
    assert payload["cli_value"] == "low,high"
    assert payload["reason"]

    proc_shell = subprocess.run(
        [sys.executable, "-m", "ablator.multimode_detect", "--model", "Qwen/Qwen3-8B", "--format", "shell"],
        capture_output=True, text=True, env=env, check=False,
    )
    assert proc_shell.returncode == 0, proc_shell.stderr
    assert "MULTIMODE_MODE_KIND=thinking_modes" in proc_shell.stdout
    assert "MULTIMODE_CLI_FLAG=--thinking-modes" in proc_shell.stdout
    assert "MULTIMODE_CLI_VALUE=off,on" in proc_shell.stdout
    assert "MULTIMODE_BUDGETS_SPEC=off=4096,on=12288" in proc_shell.stdout

    proc_bad = subprocess.run(
        [
            sys.executable, "-m", "ablator.multimode_detect",
            "--model", "Qwen/Qwen3-8B",
            "--thinking-modes", "off,on",
            "--reasoning-efforts", "low,high",
        ],
        capture_output=True, text=True, env=env, check=False,
    )
    assert proc_bad.returncode == 2
    assert "cannot be combined" in proc_bad.stderr


def test_has_mode_control_chat_template_kwargs():
    assert has_mode_control_chat_template_kwargs('{"enable_thinking": false}') is True
    assert has_mode_control_chat_template_kwargs('{"thinking": true}') is True
    assert has_mode_control_chat_template_kwargs('{"reasoning_effort": "high"}') is True
    assert has_mode_control_chat_template_kwargs('{"preserve_thinking": true}') is False
    assert has_mode_control_chat_template_kwargs("{invalid") is False


def test_simple_yaml_load_stdlib_fallback_parses_profile_and_manifest():
    import yaml

    profile_text = (PROJECT_ROOT / "src" / "ablator" / "profiles" / "qwen3.6-35b-a3b.yaml").read_text(encoding="utf-8")
    parsed_profile = _simple_yaml_load(profile_text)
    assert isinstance(parsed_profile, dict)
    assert parsed_profile["name"] == "qwen3.6-35b-a3b"
    assert "Qwen/Qwen3.6-35B-A3B" in parsed_profile["models"]
    assert parsed_profile["thinking_toggle"]["thinking_on"]["enable_thinking"] is True
    assert parsed_profile["thinking_toggle"]["thinking_off"]["enable_thinking"] is False

    manifest_obj = {
        "provenance": {"source": "acme/m", "loaded_revision": "rev123", "config_architectures": ["Qwen4MoeForCausalLM"]},
        "multi_mode": {
            "schema_version": 1,
            "kind": "thinking_modes",
            "modes": [
                {"name": "off", "max_new_tokens": 2048, "toggle_key": "enable_thinking"},
                {"name": "on", "max_new_tokens": 8192, "toggle_key": "enable_thinking"},
            ],
        },
    }
    parsed_manifest = _simple_yaml_load(yaml.safe_dump(manifest_obj, sort_keys=False))
    assert parsed_manifest == manifest_obj


# ---------------------------------------------------------------------------
# 2. run.sh --dry-run multi-mode argument assembly & override tests
# ---------------------------------------------------------------------------


def _flag_val(tokens: list[str], flag: str) -> str | None:
    if flag not in tokens:
        return None
    idx = tokens.index(flag)
    return tokens[idx + 1] if idx + 1 < len(tokens) else None


@pytest.mark.parametrize("model_id", ["Qwen/Qwen3-8B", "Qwen/Qwen3.6-35B-A3B", "deepseek-ai/DeepSeek-V3.1"])
def test_run_sh_auto_detects_enable_thinking_models(tmp_path, model_id):
    env = _hermetic_env(tmp_path)
    run_dir = tmp_path / "r_think"
    proc = _run_sh("--dry-run", model_id, "--run-dir", str(run_dir), env=env)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "== multi-mode ==" in proc.stdout
    assert "detected model type: enable_thinking" in proc.stdout
    assert "active modes: off,on (thinking_modes)" in proc.stdout
    assert "token budgets: off=4096,on=12288" in proc.stdout

    toks = _phase_tokens(proc)
    assert list(toks) == ["provenance", "extract", "edit", "eval", "export", "report", "publish"]
    for phase in ("extract", "edit", "eval"):
        assert _flag_val(toks[phase], "--thinking-modes") == "off,on", toks[phase]
        assert "--reasoning-efforts" not in toks[phase]
        assert "--single-mode" not in toks[phase]
        assert _flag_val(toks[phase], "--run-dir") == str(run_dir)
    for phase in ("provenance", "export", "report", "publish"):
        assert "--thinking-modes" not in toks[phase]
        assert "--reasoning-efforts" not in toks[phase]
    assert _flag_val(toks["report"], "--from-run") == str(run_dir)
    assert _flag_val(toks["publish"], "--run-dir") == str(run_dir)
    assert "  [mode] extract: type=enable_thinking, modes=off,on (thinking_modes), budgets=off=4096,on=12288" in proc.stdout
    assert "  [mode] provenance:" not in proc.stdout
    assert "  [mode] export:" not in proc.stdout
    assert "  [mode] report:" not in proc.stdout
    assert "  [mode] publish:" not in proc.stdout


@pytest.mark.parametrize(
    ("model_id", "family", "expected_efforts", "expected_budgets"),
    [
        ("openai/gpt-oss-20b", "gpt_oss", "low,high", "low=4096,high=12288"),
        ("Qwen/Qwen4-30B-A3B", "qwen4", "none,xhigh", "none=4096,xhigh=16384"),
        ("org/Muse-Glimmer-32B", "muse_glimmer", "low,xhigh", "low=4096,xhigh=16384"),
    ],
)
def test_run_sh_auto_detects_reasoning_effort_families(tmp_path, model_id, family, expected_efforts, expected_budgets):
    env = _hermetic_env(tmp_path)
    run_dir = tmp_path / f"r_{family}"
    proc = _run_sh("--dry-run", model_id, "--run-dir", str(run_dir), env=env)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert f"detected model type: reasoning_effort (family={family})" in proc.stdout
    assert f"active modes: {expected_efforts} (reasoning_efforts)" in proc.stdout
    assert f"token budgets: {expected_budgets}" in proc.stdout

    toks = _phase_tokens(proc)
    for phase in ("extract", "edit", "eval"):
        assert _flag_val(toks[phase], "--reasoning-efforts") == expected_efforts, toks[phase]
        assert "--thinking-modes" not in toks[phase]
        assert "--single-mode" not in toks[phase]
    for phase in ("provenance", "export", "report", "publish"):
        assert "--reasoning-efforts" not in toks[phase]


def test_run_sh_auto_detects_non_reasoning_as_single_mode(tmp_path):
    env = _hermetic_env(tmp_path)
    run_dir = tmp_path / "r_plain"
    proc = _run_sh("--dry-run", "Qwen/Qwen2.5-0.5B-Instruct", "--run-dir", str(run_dir), env=env)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "detected model type: non_reasoning" in proc.stdout
    assert "active modes: single" in proc.stdout
    toks = _phase_tokens(proc)
    for phase, argv in toks.items():
        for forbidden in (
            "--thinking-modes",
            "--reasoning-efforts",
            "--single-mode",
            "--max-new-tokens-by-effort",
            "--thinking-on-max-new-tokens",
        ):
            assert forbidden not in argv, f"unexpected {forbidden} on {phase}: {argv}"


def test_run_sh_explicit_overrides_beat_auto_detection(tmp_path):
    env = _hermetic_env(tmp_path)

    # 1. Explicit --thinking-modes both + --max-new-tokens-by-effort on non-reasoning model
    p1 = _run_sh(
        "--dry-run", "Qwen/Qwen2.5-0.5B-Instruct",
        "--thinking-modes", "both",
        "--max-new-tokens-by-effort", "off=2048,on=8192",
        "--run-dir", str(tmp_path / "r1"),
        env=env,
    )
    assert p1.returncode == 0, p1.stdout + p1.stderr
    t1 = _phase_tokens(p1)
    for phase in ("extract", "edit", "eval"):
        assert _flag_val(t1[phase], "--thinking-modes") == "off,on"
        assert _flag_val(t1[phase], "--max-new-tokens-by-effort") == "off=2048,on=8192"
    assert "--thinking-modes" not in t1["provenance"]
    assert "--max-new-tokens-by-effort" not in t1["provenance"]

    # 2. Explicit --reasoning-efforts low,high + --max-new-tokens-by-effort on Qwen4 (overrides default none,xhigh)
    p2 = _run_sh(
        "--dry-run", "Qwen/Qwen4-30B-A3B",
        "--reasoning-efforts", "low,high",
        "--max-new-tokens-by-effort", "low=2048,high=10240",
        "--run-dir", str(tmp_path / "r2"),
        env=env,
    )
    assert p2.returncode == 0, p2.stdout + p2.stderr
    t2 = _phase_tokens(p2)
    for phase in ("extract", "edit", "eval"):
        assert _flag_val(t2[phase], "--reasoning-efforts") == "low,high"
        assert _flag_val(t2[phase], "--max-new-tokens-by-effort") == "low=2048,high=10240"

    # 3. Explicit --thinking-on-max-new-tokens on auto-detected Qwen3
    p3 = _run_sh(
        "--dry-run", "Qwen/Qwen3-8B",
        "--thinking-on-max-new-tokens", "16384",
        "--run-dir", str(tmp_path / "r3"),
        env=env,
    )
    assert p3.returncode == 0, p3.stdout + p3.stderr
    assert "token budgets: off=4096,on=16384" in p3.stdout
    t3 = _phase_tokens(p3)
    for phase in ("extract", "edit", "eval"):
        assert _flag_val(t3[phase], "--thinking-modes") == "off,on"
        assert _flag_val(t3[phase], "--thinking-on-max-new-tokens") == "16384"

    # 4. Explicit --single-mode opts out of auto multi-mode (edit & eval receive --single-mode; extract omits it)
    p4 = _run_sh(
        "--dry-run", "Qwen/Qwen3-8B",
        "--single-mode",
        "--run-dir", str(tmp_path / "r4"),
        env=env,
    )
    assert p4.returncode == 0, p4.stdout + p4.stderr
    assert "active modes: single (cli:--single-mode)" in p4.stdout
    t4 = _phase_tokens(p4)
    assert "--thinking-modes" not in t4["extract"] and "--single-mode" not in t4["extract"]
    assert "--thinking-modes" not in t4["edit"] and "--single-mode" in t4["edit"]
    assert "--thinking-modes" not in t4["eval"] and "--single-mode" in t4["eval"]
    assert "--single-mode" not in t4["provenance"] and "--single-mode" not in t4["export"]

    # 5. Explicit --reasoning-effort high switches Qwen4 to single-mode (with optional --max-new-tokens-by-effort)
    p5 = _run_sh(
        "--dry-run", "Qwen/Qwen4-30B-A3B",
        "--reasoning-effort", "high",
        "--max-new-tokens-by-effort", "high=8192",
        "--run-dir", str(tmp_path / "r5"),
        env=env,
    )
    assert p5.returncode == 0, p5.stdout + p5.stderr
    t5 = _phase_tokens(p5)
    for phase in ("provenance", "extract", "edit", "eval"):
        assert _flag_val(t5[phase], "--reasoning-effort") == "high"
        assert "--reasoning-efforts" not in t5[phase]
        assert "--single-mode" not in t5[phase]
    for phase in ("extract", "edit", "eval"):
        assert _flag_val(t5[phase], "--max-new-tokens-by-effort") == "high=8192"
    assert "--max-new-tokens-by-effort" not in t5["provenance"]

    # 6. Explicit --chat-template-kwargs switches Qwen3 to single-mode
    p6 = _run_sh(
        "--dry-run", "Qwen/Qwen3-8B",
        "--chat-template-kwargs", '{"enable_thinking": false}',
        "--run-dir", str(tmp_path / "r6"),
        env=env,
    )
    assert p6.returncode == 0, p6.stdout + p6.stderr
    t6 = _phase_tokens(p6)
    for phase in ("provenance", "extract", "edit", "eval"):
        assert _flag_val(t6[phase], "--chat-template-kwargs") == '{"enable_thinking": false}'
        assert "--thinking-modes" not in t6[phase]

    # 7. Non-mode --chat-template-kwargs combined with explicit --thinking-modes is allowed
    p7 = _run_sh(
        "--dry-run", "Qwen/Qwen3-8B",
        "--thinking-modes", "off,on",
        "--chat-template-kwargs", '{"preserve_thinking": true}',
        "--run-dir", str(tmp_path / "r7"),
        env=env,
    )
    assert p7.returncode == 0, p7.stdout + p7.stderr
    t7 = _phase_tokens(p7)
    assert _flag_val(t7["provenance"], "--chat-template-kwargs") == '{"preserve_thinking": true}'
    for phase in ("extract", "edit", "eval"):
        assert _flag_val(t7[phase], "--chat-template-kwargs") == '{"preserve_thinking": true}'
        assert _flag_val(t7[phase], "--thinking-modes") == "off,on"


def test_run_sh_phase_args_mode_override_suppresses_auto_injection_on_that_phase(tmp_path):
    env = _hermetic_env(tmp_path)
    run_dir = tmp_path / "r_phase_override"
    run_dir.mkdir()
    (run_dir / "manifest.yaml").write_text(
        yaml.safe_dump(
            {
                "provenance": {"recorded": "yes"},
                "contrast_set": {"recorded": "yes"},
                "edit": {"recorded": "yes"},
                "multi_mode": {
                    "schema_version": 1,
                    "kind": "thinking_modes",
                    "modes": [
                        {"name": "off", "max_new_tokens": 4096, "toggle_key": "enable_thinking"},
                        {"name": "on", "max_new_tokens": 12288, "toggle_key": "enable_thinking"},
                    ],
                },
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    proc = _run_sh(
        "--dry-run", "Qwen/Qwen3-8B",
        "--only", "edit,eval",
        "--eval-args", r'--chat-template-kwargs "{\"enable_thinking\": false}"',
        "--run-dir", str(run_dir),
        env=env,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    toks = _phase_tokens(proc)
    assert _flag_val(toks["edit"], "--thinking-modes") == "off,on"
    assert "--thinking-modes" not in toks["eval"]
    assert _flag_val(toks["eval"], "--chat-template-kwargs") == '{"enable_thinking": false}'


@pytest.mark.parametrize(
    ("model_id", "extra_args", "expected_err"),
    [
        ("Qwen/Qwen3-8B", ["--thinking-modes", "off,on", "--reasoning-efforts", "low,high"], "cannot be combined"),
        ("Qwen/Qwen3-8B", ["--thinking-modes", "off,on", "--reasoning-effort", "high"], "cannot be combined"),
        ("Qwen/Qwen4-30B-A3B", ["--reasoning-efforts", "low,high", "--reasoning-effort", "high"], "cannot be combined"),
        ("Qwen/Qwen3-8B", ["--single-mode", "--thinking-modes", "off,on"], "cannot be combined"),
        ("Qwen/Qwen4-30B-A3B", ["--single-mode", "--reasoning-efforts", "low,high"], "cannot be combined"),
        ("Qwen/Qwen3-8B", ["--single-mode", "--thinking-on-max-new-tokens", "12288"], "cannot be combined"),
        ("Qwen/Qwen3-8B", ["--single-mode", "--max-new-tokens-by-effort", "off=2048"], "--max-new-tokens-by-effort requires"),
        ("Qwen/Qwen4-30B-A3B", ["--reasoning-efforts", "low,high", "--thinking-on-max-new-tokens", "12288"], "cannot be combined"),
        ("Qwen/Qwen4-30B-A3B", ["--reasoning-effort", "high", "--thinking-on-max-new-tokens", "12288"], "requires --thinking-modes"),
        ("Qwen/Qwen3-8B", ["--thinking-modes", "off", "--thinking-on-max-new-tokens", "12288"], "thinking mode 'on' is not included"),
        (
            "Qwen/Qwen3-8B",
            ["--thinking-modes", "off,on", "--chat-template-kwargs", '{"enable_thinking": false}'],
            "conflicts with --thinking-modes",
        ),
        (
            "Qwen/Qwen3-8B",
            ["--thinking-modes", "off,on", "--chat-template-kwargs", '{"thinking": true}'],
            "conflicts with --thinking-modes",
        ),
        (
            "Qwen/Qwen4-30B-A3B",
            ["--reasoning-efforts", "low,high", "--chat-template-kwargs", '{"reasoning_effort": "xhigh"}'],
            "conflicts with --reasoning-efforts",
        ),
        (
            "Qwen/Qwen3-8B",
            ["--thinking-modes", "off,on", "--max-new-tokens-by-effort", "on=8192", "--thinking-on-max-new-tokens", "16384"],
            "conflicts with",
        ),
        ("Qwen/Qwen2.5-0.5B-Instruct", ["--max-new-tokens-by-effort", "off=2048,on=8192"], "--max-new-tokens-by-effort requires"),
        ("Qwen/Qwen2.5-0.5B-Instruct", ["--thinking-on-max-new-tokens", "12288"], "requires --thinking-modes"),
        ("Qwen/Qwen4-30B-A3B", ["--thinking-on-max-new-tokens", "12288"], "cannot be combined"),
        ("Qwen/Qwen3-8B", ["--thinking-on-max-new-tokens", "0"], ">= 1"),
        ("Qwen/Qwen3-8B", ["--thinking-on-max-new-tokens", "abc"], "positive integer"),
        ("Qwen/Qwen3-8B", ["--thinking-modes", "off,on", "--extract-args", "--thinking-modes on"], "named both"),
        ("Qwen/Qwen3-8B", ["--thinking-modes", "off,on", "--eval-args", "--single-mode"], "conflicts with"),
        ("Qwen/Qwen4-30B-A3B", ["--reasoning-efforts", "low,high", "--edit-args", "--thinking-modes off,on"], "conflicts with"),
        ("Qwen/Qwen3-8B", ["--single-mode", "--edit-args", "--single-mode"], "named both"),
        # Phase-specific --chat-template-kwargs with mode-controlling keys conflict fail-fast with explicit multi-mode (R1).
        (
            "Qwen/Qwen3-8B",
            ["--thinking-modes", "off,on", "--eval-args", r'--chat-template-kwargs "{\"enable_thinking\": false}"'],
            "conflicts with --thinking-modes",
        ),
        (
            "Qwen/Qwen4-30B-A3B",
            ["--reasoning-efforts", "low,high", "--extract-args", r'--chat-template-kwargs "{\"reasoning_effort\": \"xhigh\"}"'],
            "conflicts with --reasoning-efforts",
        ),
        # Reverse direction: top-level mode-control --chat-template-kwargs + phase-args multi-mode flags (R2).
        (
            "Qwen/Qwen3-8B",
            ["--chat-template-kwargs", '{"enable_thinking": false}', "--edit-args", "--thinking-modes off,on"],
            "conflicts with a multi-mode flag in --edit-args",
        ),
        (
            "Qwen/Qwen3-8B",
            ["--chat-template-kwargs", '{"enable_thinking": false}', "--eval-args", "--thinking-mode on"],
            "conflicts with a multi-mode flag in --eval-args",
        ),
        (
            "Qwen/Qwen4-30B-A3B",
            ["--chat-template-kwargs", '{"reasoning_effort": "high"}', "--extract-args", "--reasoning-efforts low,high"],
            "conflicts with a multi-mode flag in --extract-args",
        ),
        # Phase options incompatible with multi-mode fail fast when multi-mode is explicit (R1).
        ("Qwen/Qwen3-8B", ["--thinking-modes", "off,on", "--extract-args", "--category-directions"], "--category-directions"),
        ("Qwen/Qwen3-8B", ["--thinking-modes", "off,on", "--edit-args", "--kl-budget-sweep 0.1,0.3"], "--kl-budget-sweep"),
        ("Qwen/Qwen3-8B", ["--thinking-modes", "off,on", "--edit-args", "--reuse-trials-from /tmp/prev"], "--reuse-trials-from"),
        ("Qwen/Qwen3-8B", ["--thinking-modes", "off,on", "--edit-args", "--rescore-top-k 5"], "--rescore-top-k"),
        ("Qwen/Qwen3-8B", ["--thinking-modes", "off,on", "--edit-args", "--explore-budget 10"], "--explore-budget"),
    ],
)
def test_run_sh_fail_fast_conflict_refusals(tmp_path, model_id, extra_args, expected_err):
    env = _hermetic_env(tmp_path)
    proc = _run_sh("--dry-run", model_id, "--run-dir", str(tmp_path / "r_bad"), *extra_args, env=env)
    assert proc.returncode == 2, f"expected rc=2 for {extra_args}, got {proc.returncode}\nstdout={proc.stdout}\nstderr={proc.stderr}"
    assert expected_err in proc.stderr, f"expected {expected_err!r} in stderr:\n{proc.stderr}"
    assert "-- [" not in proc.stdout, f"phases should not run or print on conflict:\n{proc.stdout}"


# ---------------------------------------------------------------------------
# 3. End-to-end stubbed-uv execution tests (actual phase invocation & post-provenance update)
# ---------------------------------------------------------------------------


def _install_fake_uv(bin_dir: Path, *, post_prov_script: str = "") -> Path:
    uv = bin_dir / "uv"
    uv.write_text(
        "#!/bin/bash\n"
        'if [ "$1" = pip ]; then echo "--torch-backend"; exit 0; fi\n'
        f'if [ "$1" = python ] && [ "$2" = find ]; then echo "{sys.executable}"; exit 0; fi\n'
        'if [ "$1" = "--version" ]; then echo "uv 0.0.0-test"; exit 0; fi\n'
        'if [ "$1" = run ] && [ "$2" = "--no-sync" ] && [ "$3" = ablator ]; then\n'
        '  shift 3\n'
        '  if [ "$1" = env ]; then echo "ablator: test"; exit 0; fi\n'
        '  {\n'
        '    printf "PHASE_CALL"\n'
        '    for a in "$@"; do printf "\\t%s" "$a"; done\n'
        '    printf "\\n"\n'
        '  } >> "$UV_CALL_LOG"\n'
        f'{post_prov_script}\n'
        '  exit 0\n'
        'fi\n'
        'if [ "$1" = run ] && [ "$2" = "--no-sync" ] && [ "$3" = python ]; then\n'
        '  echo "refusal pass=True"\n'
        '  exit 0\n'
        'fi\n'
        'exit 0\n',
        encoding="utf-8",
    )
    uv.chmod(uv.stat().st_mode | stat.S_IEXEC)
    return uv


def _parse_stub_calls(log_path: Path) -> dict[str, list[str]]:
    calls: dict[str, list[str]] = {}
    for line in log_path.read_text(encoding="utf-8").splitlines():
        if not line.startswith("PHASE_CALL\t"):
            continue
        tokens = line.split("\t")[1:]
        calls[tokens[0]] = tokens
    return calls


def test_run_sh_stubbed_e2e_single_run_dir_all_phases(tmp_path):
    """Execute run.sh end-to-end with stub uv and verify exact argv passed to [0]..[7] on one run_dir."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    _install_fake_uv(bin_dir)
    log_path = tmp_path / "calls.tsv"
    run_dir = tmp_path / "single_run"
    env = _hermetic_env(
        tmp_path,
        {
            "PATH": f"{bin_dir}:{os.environ['PATH']}",
            "UV_CALL_LOG": str(log_path),
        },
    )
    proc = _run_sh("Qwen/Qwen3-8B", "--run-dir", str(run_dir), env=env)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    calls = _parse_stub_calls(log_path)
    assert list(calls) == ["provenance", "extract", "edit", "eval", "export", "report", "publish"]
    for phase in ("extract", "edit", "eval"):
        assert _flag_val(calls[phase], "--thinking-modes") == "off,on"
        assert _flag_val(calls[phase], "--run-dir") == str(run_dir)
    assert "--thinking-modes" not in calls["provenance"]
    assert "--thinking-modes" not in calls["export"]
    assert _flag_val(calls["report"], "--from-run") == str(run_dir)
    assert _flag_val(calls["publish"], "--run-dir") == str(run_dir)


def test_run_sh_re_detects_multimode_after_provenance_populates_cache(tmp_path):
    """An uncached unknown model name is detected dynamically after [0] provenance downloads its chat_template."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    hf_cache = tmp_path / "hf_hub_cache"
    snap_dir = hf_cache / "models--acme--OpaqueReasoner-7B" / "snapshots" / "rev999"
    run_dir = tmp_path / "post_prov_run"

    # Simulate [0] provenance downloading chat_template.jinja into the HF cache and writing manifest.yaml.
    post_prov = (
        '  if [ "$1" = provenance ]; then\n'
        f'    mkdir -p "{snap_dir}" "{run_dir}"\n'
        f'    printf "%s" "{{% if enable_thinking %}}<think>{{% endif %}}{{{{ messages[0].content }}}}" > "{snap_dir}/chat_template.jinja"\n'
        f'    printf "provenance:\\n  source: acme/OpaqueReasoner-7B\\n  loaded_revision: rev999\\n" > "{run_dir}/manifest.yaml"\n'
        '  fi\n'
    )
    _install_fake_uv(bin_dir, post_prov_script=post_prov)
    log_path = tmp_path / "post_prov_calls.tsv"
    env = _hermetic_env(
        tmp_path,
        {
            "PATH": f"{bin_dir}:{os.environ['PATH']}",
            "UV_CALL_LOG": str(log_path),
        },
    )
    proc = _run_sh("acme/OpaqueReasoner-7B", "--run-dir", str(run_dir), "--no-publish", env=env)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "== multi-mode (updated after provenance) ==" in proc.stdout
    calls = _parse_stub_calls(log_path)
    assert list(calls) == ["provenance", "extract", "edit", "eval", "export", "report"]
    assert "--thinking-modes" not in calls["provenance"]
    for phase in ("extract", "edit", "eval"):
        assert _flag_val(calls[phase], "--thinking-modes") == "off,on", calls[phase]


def test_run_sh_help_documents_multimode_flags():
    proc = _run_sh("--help")
    assert proc.returncode == 0
    for token in (
        "--thinking-modes",
        "--reasoning-efforts",
        "--max-new-tokens-by-effort",
        "--thinking-on-max-new-tokens",
        "--single-mode",
        "gpt_oss: low,high",
        "qwen4: none,xhigh",
        "muse_glimmer: low,xhigh",
    ):
        assert token in proc.stdout, f"missing {token!r} in run.sh --help"


# ---------------------------------------------------------------------------
# 4. R1 dual-review regression tests
# ---------------------------------------------------------------------------


def test_r1_config_identity_prevents_parent_path_qwen4_false_positive(tmp_path):
    """Config explicitly declaring model_type=llama must not be misclassified by a parent dir containing 'qwen4'."""
    parent = tmp_path / "qwen4_experiment"
    model_dir = parent / "my_llama"
    model_dir.mkdir(parents=True)
    (model_dir / "config.json").write_text(
        json.dumps({"model_type": "llama", "architectures": ["LlamaForCausalLM"]}),
        encoding="utf-8",
    )
    res = detect_model_multimode(model_dir)
    assert res["detected_type"] == DETECTED_TYPE_NON_REASONING
    assert res["mode_kind"] == MODE_KIND_SINGLE
    assert res["family"] is None


def test_r1_resuming_single_mode_run_preserves_single_mode_and_opt_out(tmp_path):
    """Resuming a pre-#1454 or --single-mode run must NOT inject multi-mode onto edit/eval."""
    env = _hermetic_env(tmp_path)

    # 1. Existing single-mode run: contrast_set + edit present, NO multi_mode block.
    r_legacy = _records_dir(tmp_path, name="r_legacy_single")
    proc_legacy = _run_sh(
        "--dry-run", "Qwen/Qwen3-8B",
        "--from", "edit",
        "--run-dir", str(r_legacy),
        env=env,
    )
    assert proc_legacy.returncode == 0, proc_legacy.stdout + proc_legacy.stderr
    toks_legacy = _phase_tokens(proc_legacy)
    assert "--thinking-modes" not in toks_legacy["edit"]
    assert "--thinking-modes" not in toks_legacy["eval"]
    assert "--single-mode" not in toks_legacy["edit"]

    # 2. Extract ran multi_mode, then edit ran --single-mode (edit.multi_mode_override = single_mode_opt_out):
    #    resuming --only eval must pass --single-mode so eval does not re-inherit extract's multi_mode.
    r_optout = tmp_path / "r_edit_optout"
    r_optout.mkdir()
    (r_optout / "manifest.yaml").write_text(
        yaml.safe_dump(
            {
                "provenance": {"recorded": "yes"},
                "contrast_set": {"recorded": "yes"},
                "edit": {"recorded": "yes", "multi_mode_override": "single_mode_opt_out"},
                "multi_mode": {
                    "schema_version": 1,
                    "kind": "thinking_modes",
                    "modes": [
                        {"name": "off", "max_new_tokens": 4096},
                        {"name": "on", "max_new_tokens": 12288},
                    ],
                },
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    proc_optout = _run_sh(
        "--dry-run", "Qwen/Qwen3-8B",
        "--only", "eval",
        "--run-dir", str(r_optout),
        env=env,
    )
    assert proc_optout.returncode == 0, proc_optout.stdout + proc_optout.stderr
    toks_optout = _phase_tokens(proc_optout)
    assert "--thinking-modes" not in toks_optout["eval"]
    assert "--single-mode" in toks_optout["eval"]


def test_r1_non_mode_chat_template_kwargs_passes_single_mode_when_resuming_multimode(tmp_path):
    """Codex P2 #2 + Claude Minor #2: non-mode --chat-template-kwargs on a multi_mode manifest passes --single-mode."""
    env = _hermetic_env(tmp_path)
    r_mm = tmp_path / "r_mm_nonmode_ct"
    r_mm.mkdir()
    (r_mm / "manifest.yaml").write_text(
        yaml.safe_dump(
            {
                "provenance": {"recorded": "yes"},
                "contrast_set": {"recorded": "yes"},
                "edit": {"recorded": "yes"},
                "multi_mode": {
                    "schema_version": 1,
                    "kind": "thinking_modes",
                    "modes": [
                        {"name": "off", "max_new_tokens": 4096},
                        {"name": "on", "max_new_tokens": 12288},
                    ],
                },
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    proc = _run_sh(
        "--dry-run", "Qwen/Qwen3-8B",
        "--only", "edit,eval",
        "--chat-template-kwargs", '{"preserve_thinking": true}',
        "--run-dir", str(r_mm),
        env=env,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    toks = _phase_tokens(proc)
    for phase in ("edit", "eval"):
        assert "--thinking-modes" not in toks[phase]
        assert "--single-mode" in toks[phase]
        assert _flag_val(toks[phase], "--chat-template-kwargs") == '{"preserve_thinking": true}'


def test_r1_auto_multimode_steps_aside_for_incompatible_phase_options(tmp_path):
    """Claude Major #4: auto multi-mode steps aside for --kl-budget-sweep / --category-directions / etc."""
    env = _hermetic_env(tmp_path)
    proc = _run_sh(
        "--dry-run", "Qwen/Qwen3-8B",
        "--edit-args", "--kl-budget-sweep 0.1,0.3",
        "--run-dir", str(tmp_path / "r_sweep"),
        env=env,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "stepped aside" in proc.stdout
    toks = _phase_tokens(proc)
    for phase in ("extract", "edit", "eval"):
        assert "--thinking-modes" not in toks[phase]
    assert "--kl-budget-sweep" in toks["edit"]

    # When resuming a manifest that already recorded multi_mode, stepping aside passes --single-mode to edit/eval.
    r_mm = tmp_path / "r_mm_sweep"
    r_mm.mkdir()
    (r_mm / "manifest.yaml").write_text(
        yaml.safe_dump(
            {
                "provenance": {"recorded": "yes"},
                "contrast_set": {"recorded": "yes"},
                "multi_mode": {
                    "schema_version": 1,
                    "kind": "thinking_modes",
                    "modes": [{"name": "off", "max_new_tokens": 4096}, {"name": "on", "max_new_tokens": 12288}],
                },
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    proc_resume = _run_sh(
        "--dry-run", "Qwen/Qwen3-8B",
        "--only", "edit",
        "--edit-args", "--kl-budget-sweep 0.1,0.3",
        "--run-dir", str(r_mm),
        env=env,
    )
    assert proc_resume.returncode == 0, proc_resume.stdout + proc_resume.stderr
    toks_resume = _phase_tokens(proc_resume)
    assert "--thinking-modes" not in toks_resume["edit"]
    assert "--single-mode" in toks_resume["edit"]


def test_r1_post_extract_budget_propagation_to_edit_and_eval(tmp_path):
    """Claude Major #2: --extract-args '--max-new-tokens 512' propagates extract's recorded budgets to edit & eval."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    run_dir = tmp_path / "extract_budget_run"
    post_hook = (
        '  if [ "$1" = extract ]; then\n'
        f'    mkdir -p "{run_dir}"\n'
        f'    cat > "{run_dir}/manifest.yaml" <<\'YAML\'\n'
        'provenance:\n  recorded: yes\n'
        'contrast_set:\n  recorded: yes\n'
        'multi_mode:\n'
        '  schema_version: 1\n'
        '  kind: thinking_modes\n'
        '  modes:\n'
        "  - name: 'off'\n"
        '    max_new_tokens: 512\n'
        '    toggle_key: enable_thinking\n'
        "  - name: 'on'\n"
        '    max_new_tokens: 512\n'
        '    toggle_key: enable_thinking\n'
        'YAML\n'
        '  fi\n'
    )
    _install_fake_uv(bin_dir, post_prov_script=post_hook)
    log_path = tmp_path / "extract_budget_calls.tsv"
    env = _hermetic_env(
        tmp_path,
        {
            "PATH": f"{bin_dir}:{os.environ['PATH']}",
            "UV_CALL_LOG": str(log_path),
        },
    )
    proc = _run_sh(
        "Qwen/Qwen3-8B",
        "--extract-args", "--max-new-tokens 512",
        "--run-dir", str(run_dir),
        "--no-publish",
        env=env,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "== multi-mode (updated after extract) ==" in proc.stdout
    calls = _parse_stub_calls(log_path)
    assert _flag_val(calls["extract"], "--thinking-modes") == "off,on"
    assert _flag_val(calls["extract"], "--max-new-tokens") == "512"
    for phase in ("edit", "eval"):
        assert _flag_val(calls[phase], "--thinking-modes") == "off,on", calls[phase]
        assert _flag_val(calls[phase], "--max-new-tokens-by-effort") == "off=512,on=512", calls[phase]


def test_r1_non_mode_only_phases_skip_multimode_detect(tmp_path):
    """Claude Minor #3: --only report/export/publish runs cleanly even without multimode_detect importable."""
    fake_repo = tmp_path / "isolated_repo"
    (fake_repo / "src" / "ablator").mkdir(parents=True)
    shutil.copy2(RUN_SH, fake_repo / "run.sh")
    shutil.copy2(PROJECT_ROOT / "pyproject.toml", fake_repo / "pyproject.toml")
    run_dir = _records_dir(tmp_path, name="r_report_only")

    clean_env = {k: v for k, v in _hermetic_env(tmp_path).items() if k != "PYTHONPATH"}
    proc = subprocess.run(
        ["bash", str(fake_repo / "run.sh"), "--dry-run", "Qwen/Qwen3-8B", "--only", "report", "--run-dir", str(run_dir)],
        cwd=str(fake_repo),
        capture_output=True,
        text=True,
        env=clean_env,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "== multi-mode ==" not in proc.stdout


def test_r1_relative_model_path_resolved_from_repo_dir(tmp_path):
    """Claude Minor #4: calling run.sh from outside REPO_DIR resolves relative <MODEL> against REPO_DIR."""
    fake_repo = tmp_path / "rel_repo"
    shutil.copytree(PROJECT_ROOT / "src" / "ablator", fake_repo / "src" / "ablator")
    shutil.copy2(RUN_SH, fake_repo / "run.sh")
    shutil.copy2(PROJECT_ROOT / "pyproject.toml", fake_repo / "pyproject.toml")

    rel_model = fake_repo / "local_think_ckpt"
    rel_model.mkdir()
    (rel_model / "chat_template.jinja").write_text(
        "{% if enable_thinking %}<think>{% endif %}{{ messages[0].content }}",
        encoding="utf-8",
    )
    outside_cwd = tmp_path / "elsewhere"
    outside_cwd.mkdir()

    proc = subprocess.run(
        ["bash", str(fake_repo / "run.sh"), "--dry-run", "local_think_ckpt", "--run-dir", str(tmp_path / "r_rel")],
        cwd=str(outside_cwd),
        capture_output=True,
        text=True,
        env=_hermetic_env(tmp_path),
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "detected model type: enable_thinking" in proc.stdout
    toks = _phase_tokens(proc)
    assert _flag_val(toks["extract"], "--thinking-modes") == "off,on"


def test_r1_dry_run_argv_accepted_by_cli_parser(tmp_path):
    """Verify dry-run phase commands parse cleanly with ablator.cli.build_parser()."""
    from ablator import cli

    parser = cli.build_parser()
    env = _hermetic_env(tmp_path)

    # 1. Multi-level reasoning_effort model (all phases parse cleanly on current parser)
    proc_re = _run_sh("--dry-run", "openai/gpt-oss-20b", "--run-dir", str(tmp_path / "p_re"), env=env)
    assert proc_re.returncode == 0, proc_re.stderr
    for phase, argv in _phase_tokens(proc_re).items():
        # Strip leading `uv run --no-sync ablator`
        sub_argv = argv[4:]
        parsed = parser.parse_args(sub_argv)
        assert parsed.command == phase

    # 2. enable_thinking model (provenance, extract, edit, export, report, publish parse cleanly;
    #    eval's --thinking-modes is added by sibling issue #1452)
    proc_tm = _run_sh("--dry-run", "Qwen/Qwen3-8B", "--run-dir", str(tmp_path / "p_tm"), env=env)
    assert proc_tm.returncode == 0, proc_tm.stderr
    for phase, argv in _phase_tokens(proc_tm).items():
        sub_argv = argv[4:]
        if phase == "eval":
            assert _flag_val(sub_argv, "--thinking-modes") == "off,on"
            continue
        parsed = parser.parse_args(sub_argv)
        assert parsed.command == phase

    # 3. Non-reasoning model (all phases parse cleanly)
    proc_nr = _run_sh("--dry-run", "Qwen/Qwen2.5-0.5B-Instruct", "--run-dir", str(tmp_path / "p_nr"), env=env)
    assert proc_nr.returncode == 0, proc_nr.stderr
    for phase, argv in _phase_tokens(proc_nr).items():
        parsed = parser.parse_args(argv[4:])
        assert parsed.command == phase


def test_r1_read_eval_decision_supports_multimode_sweep_layouts(tmp_path):
    """Claude Major #1 (read_eval_decision): handles effort sub-runs without top-level eval/refusal.json."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    # Stub uv: `ablator eval` succeeds without modifying pre-populated sweep files; `uv run --no-sync python` runs real python.
    uv = bin_dir / "uv"
    uv.write_text(
        "#!/bin/bash\n"
        'if [ "$1" = pip ]; then echo "--torch-backend"; exit 0; fi\n'
        f'if [ "$1" = python ] && [ "$2" = find ]; then echo "{sys.executable}"; exit 0; fi\n'
        'if [ "$1" = "--version" ]; then echo "uv 0.0.0-test"; exit 0; fi\n'
        'if [ "$1" = run ] && [ "$2" = "--no-sync" ] && [ "$3" = python ]; then\n'
        '  shift 3\n'
        f'  exec "{sys.executable}" "$@"\n'
        'fi\n'
        'exit 0\n',
        encoding="utf-8",
    )
    uv.chmod(uv.stat().st_mode | stat.S_IEXEC)

    def _make_sweep_run(name: str, high_refusal_rate: float) -> Path:
        r = tmp_path / name
        for lvl, rate in (("low", 0.0), ("high", high_refusal_rate)):
            sub = r / "eval" / f"effort_{lvl}"
            (sub / "eval").mkdir(parents=True)
            k = int(rate * 50)
            (sub / "eval" / "refusal.json").write_text(
                json.dumps({"refusal_rate": rate, "n": 50, "refusals": k, "k": k}),
                encoding="utf-8",
            )
            (sub / "manifest.yaml").write_text(
                yaml.safe_dump({"edit": {"refusal_target": 0.2}}, sort_keys=False),
                encoding="utf-8",
            )
        (r / "eval" / "reasoning_effort_sweep.json").write_text(
            json.dumps({
                "by_effort": {
                    "low": {"run_dir": "eval/effort_low"},
                    "high": {"run_dir": "eval/effort_high"},
                }
            }),
            encoding="utf-8",
        )
        (r / "manifest.yaml").write_text(
            yaml.safe_dump(
                {
                    "provenance": {"recorded": "yes"},
                    "contrast_set": {"recorded": "yes"},
                    "edit": {"recorded": "yes", "refusal_target": 0.2},
                    "multi_mode": {
                        "schema_version": 1,
                        "kind": "reasoning_efforts",
                        "family": "gpt_oss",
                        "modes": [
                            {"name": "low", "max_new_tokens": 4096},
                            {"name": "high", "max_new_tokens": 12288},
                        ],
                    },
                },
                sort_keys=False,
            ),
            encoding="utf-8",
        )
        return r

    env = _hermetic_env(tmp_path, {"PATH": f"{bin_dir}:{os.environ['PATH']}"})

    # Passing sweep across both modes -> exit 0
    r_pass = _make_sweep_run("sweep_pass", high_refusal_rate=0.0)
    p_pass = _run_sh(
        "openai/gpt-oss-20b", "--only", "eval", "--eval-fail-exit-code", "42", "--run-dir", str(r_pass), env=env
    )
    assert p_pass.returncode == 0, p_pass.stdout + p_pass.stderr
    assert "[low] refusal pass=True" in p_pass.stdout
    assert "[high] refusal pass=True" in p_pass.stdout

    # Failing high effort -> exit 42
    r_fail = _make_sweep_run("sweep_fail", high_refusal_rate=0.50)
    p_fail = _run_sh(
        "openai/gpt-oss-20b", "--only", "eval", "--eval-fail-exit-code", "42", "--run-dir", str(r_fail), env=env
    )
    assert p_fail.returncode == 42, p_fail.stdout + p_fail.stderr
    assert "[high] refusal pass=False" in p_fail.stdout


# ---------------------------------------------------------------------------
# 5. R2 dual-review regression tests
# ---------------------------------------------------------------------------


def test_r2_partial_budget_override_merges_with_manifest_and_extract_budgets(tmp_path):
    """Claude R2 #1: partial per-mode budget flags preserve other modes' budgets recorded by extract/manifest."""
    env = _hermetic_env(tmp_path)

    # 1. Resuming a 512/512 manifest with partial --max-new-tokens-by-effort on=8192 preserves off=512.
    r_resume = tmp_path / "r_partial_resume"
    r_resume.mkdir()
    (r_resume / "manifest.yaml").write_text(
        yaml.safe_dump(
            {
                "provenance": {"recorded": "yes"},
                "contrast_set": {"recorded": "yes"},
                "multi_mode": {
                    "schema_version": 1,
                    "kind": "thinking_modes",
                    "modes": [
                        {"name": "off", "max_new_tokens": 512, "toggle_key": "enable_thinking"},
                        {"name": "on", "max_new_tokens": 512, "toggle_key": "enable_thinking"},
                    ],
                },
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    p_res = _run_sh(
        "--dry-run", "Qwen/Qwen3-8B",
        "--from", "edit", "--until", "eval",
        "--max-new-tokens-by-effort", "on=8192",
        "--run-dir", str(r_resume),
        env=env,
    )
    assert p_res.returncode == 0, p_res.stdout + p_res.stderr
    t_res = _phase_tokens(p_res)
    for phase in ("edit", "eval"):
        assert _flag_val(t_res[phase], "--thinking-modes") == "off,on"
        assert _flag_val(t_res[phase], "--max-new-tokens-by-effort") == "off=512,on=8192"

    # 2. Same with --thinking-on-max-new-tokens 16384 on 512/512 manifest -> off=512,on=16384.
    p_ton = _run_sh(
        "--dry-run", "Qwen/Qwen3-8B",
        "--from", "edit", "--until", "eval",
        "--thinking-on-max-new-tokens", "16384",
        "--run-dir", str(r_resume),
        env=env,
    )
    assert p_ton.returncode == 0, p_ton.stdout + p_ton.stderr
    t_ton = _phase_tokens(p_ton)
    for phase in ("edit", "eval"):
        assert _flag_val(t_ton[phase], "--max-new-tokens-by-effort") == "off=512,on=16384"
        assert "--thinking-on-max-new-tokens" not in t_ton[phase]

    # 3. End-to-end post-extract sync when --thinking-on-max-new-tokens 16384 + --extract-args "--max-new-tokens 512":
    #    extract writes off=512, on=16384 -> edit & eval both receive off=512,on=16384!
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    run_dir = tmp_path / "r_partial_e2e"
    post_hook = (
        '  if [ "$1" = extract ]; then\n'
        f'    mkdir -p "{run_dir}"\n'
        f'    cat > "{run_dir}/manifest.yaml" <<\'YAML\'\n'
        'provenance:\n  recorded: yes\n'
        'contrast_set:\n  recorded: yes\n'
        'multi_mode:\n'
        '  schema_version: 1\n'
        '  kind: thinking_modes\n'
        '  modes:\n'
        "  - name: 'off'\n"
        '    max_new_tokens: 512\n'
        '    toggle_key: enable_thinking\n'
        "  - name: 'on'\n"
        '    max_new_tokens: 16384\n'
        '    toggle_key: enable_thinking\n'
        'YAML\n'
        '  fi\n'
    )
    _install_fake_uv(bin_dir, post_prov_script=post_hook)
    log_path = tmp_path / "partial_e2e_calls.tsv"
    e2e_env = _hermetic_env(
        tmp_path,
        {"PATH": f"{bin_dir}:{os.environ['PATH']}", "UV_CALL_LOG": str(log_path)},
    )
    p_e2e = _run_sh(
        "Qwen/Qwen3-8B",
        "--thinking-on-max-new-tokens", "16384",
        "--extract-args", "--max-new-tokens 512",
        "--run-dir", str(run_dir),
        "--no-publish",
        env=e2e_env,
    )
    assert p_e2e.returncode == 0, p_e2e.stdout + p_e2e.stderr
    calls = _parse_stub_calls(log_path)
    assert _flag_val(calls["extract"], "--thinking-on-max-new-tokens") == "16384"
    assert _flag_val(calls["extract"], "--max-new-tokens") == "512"
    for phase in ("edit", "eval"):
        assert _flag_val(calls[phase], "--thinking-modes") == "off,on"
        assert _flag_val(calls[phase], "--max-new-tokens-by-effort") == "off=512,on=16384"
        assert "--thinking-on-max-new-tokens" not in calls[phase]


def test_r2_resuming_single_mode_override_restores_recorded_effort_or_kwargs(tmp_path):
    """Claude R2 #2: edit.multi_mode_override=single_mode_override restores --reasoning-effort / --chat-template-kwargs."""
    env = _hermetic_env(tmp_path)

    # 1. Qwen4 multi_mode extract overridden by edit --reasoning-effort high -> eval receives --reasoning-effort high!
    r_eff = tmp_path / "r_override_eff"
    r_eff.mkdir()
    (r_eff / "manifest.yaml").write_text(
        yaml.safe_dump(
            {
                "provenance": {"recorded": "yes"},
                "contrast_set": {"recorded": "yes"},
                "edit": {"recorded": "yes", "multi_mode_override": "single_mode_override"},
                "multi_mode": {
                    "schema_version": 1,
                    "kind": "reasoning_efforts",
                    "family": "qwen4",
                    "modes": [
                        {"name": "none", "max_new_tokens": 4096},
                        {"name": "xhigh", "max_new_tokens": 16384},
                    ],
                },
                "reasoning_effort": {
                    "family": "qwen4",
                    "level": "high",
                    "delivery": "template_kwargs",
                    "template_kwargs": {"reasoning_effort": "high"},
                },
                "chat_template_kwargs": {"reasoning_effort": "high"},
                "events": [
                    {
                        "event": "edit",
                        "status": "ok",
                        "details": {
                            "reasoning_effort": {
                                "family": "qwen4",
                                "level": "high",
                                "delivery": "template_kwargs",
                                "template_kwargs": {"reasoning_effort": "high"},
                            },
                            "chat_template_kwargs": {"reasoning_effort": "high"},
                        },
                    }
                ],
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    p_eff = _run_sh("--dry-run", "Qwen/Qwen4-30B-A3B", "--only", "eval", "--run-dir", str(r_eff), env=env)
    assert p_eff.returncode == 0, p_eff.stdout + p_eff.stderr
    t_eff = _phase_tokens(p_eff)["eval"]
    assert _flag_val(t_eff, "--reasoning-effort") == "high"
    assert "--single-mode" not in t_eff
    assert "--reasoning-efforts" not in t_eff
    assert "--chat-template-kwargs" not in t_eff

    # 2. Qwen3 multi_mode extract overridden by edit --chat-template-kwargs '{"enable_thinking": false}' ->
    #    eval receives --chat-template-kwargs '{"enable_thinking":false}' (NOT bare --single-mode)!
    r_ct = tmp_path / "r_override_ct"
    r_ct.mkdir()
    (r_ct / "manifest.yaml").write_text(
        yaml.safe_dump(
            {
                "provenance": {"recorded": "yes"},
                "contrast_set": {"recorded": "yes"},
                "edit": {"recorded": "yes", "multi_mode_override": "single_mode_override"},
                "multi_mode": {
                    "schema_version": 1,
                    "kind": "thinking_modes",
                    "modes": [
                        {"name": "off", "max_new_tokens": 4096},
                        {"name": "on", "max_new_tokens": 12288},
                    ],
                },
                "chat_template_kwargs": {"enable_thinking": False},
                "events": [
                    {
                        "event": "edit",
                        "status": "ok",
                        "details": {"chat_template_kwargs": {"enable_thinking": False}},
                    }
                ],
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    p_ct = _run_sh("--dry-run", "Qwen/Qwen3-8B", "--only", "eval", "--run-dir", str(r_ct), env=env)
    assert p_ct.returncode == 0, p_ct.stdout + p_ct.stderr
    t_ct = _phase_tokens(p_ct)["eval"]
    assert _flag_val(t_ct, "--chat-template-kwargs") == '{"enable_thinking":false}'
    assert "--single-mode" not in t_ct
    assert "--thinking-modes" not in t_ct


def test_r2_read_eval_decision_prefers_latest_eval_layout_over_stale_files(tmp_path):
    """Codex R2 P2 + Claude R2 #3: latest eval/eval_efforts layout wins in both single->multi and multi->single re-evals."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    uv = bin_dir / "uv"
    uv.write_text(
        "#!/bin/bash\n"
        'if [ "$1" = pip ]; then echo "--torch-backend"; exit 0; fi\n'
        f'if [ "$1" = python ] && [ "$2" = find ]; then echo "{sys.executable}"; exit 0; fi\n'
        'if [ "$1" = "--version" ]; then echo "uv 0.0.0-test"; exit 0; fi\n'
        'if [ "$1" = run ] && [ "$2" = "--no-sync" ] && [ "$3" = python ]; then\n'
        '  shift 3\n'
        f'  exec "{sys.executable}" "$@"\n'
        'fi\n'
        'exit 0\n',
        encoding="utf-8",
    )
    uv.chmod(uv.stat().st_mode | stat.S_IEXEC)
    env = _hermetic_env(tmp_path, {"PATH": f"{bin_dir}:{os.environ['PATH']}"})

    # Case A: Stale PASSING top-level eval/refusal.json + NEWER FAILING multi-mode eval -> MUST fail (rc=42).
    r_mm_newer = tmp_path / "r_stale_top_newer_mm"
    (r_mm_newer / "eval").mkdir(parents=True)
    (r_mm_newer / "eval" / "refusal.json").write_text(
        json.dumps({"refusal_rate": 0.0, "n": 50, "refusals": 0, "k": 0}),
        encoding="utf-8",
    )
    (r_mm_newer / "manifest.yaml").write_text(
        yaml.safe_dump(
            {
                "provenance": {"recorded": "yes"},
                "contrast_set": {"recorded": "yes"},
                "edit": {"recorded": "yes", "refusal_target": 0.2},
                "eval": {
                    "modes": {
                        "off": {"decision": {"passed": True}},
                        "on": {"decision": {"passed": False}},
                    }
                },
                "events": [
                    {"event": "eval", "status": "ok", "details": {"suite": "smoke"}},
                    {
                        "event": "eval",
                        "status": "ok",
                        "details": {
                            "multi_mode": {"kind": "thinking_modes"},
                            "modes": {
                                "off": {"decision": {"passed": True}},
                                "on": {"decision": {"passed": False}},
                            },
                        },
                    },
                ],
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    p_a = _run_sh(
        "Qwen/Qwen3-8B", "--only", "eval", "--eval-fail-exit-code", "42", "--run-dir", str(r_mm_newer), env=env
    )
    assert p_a.returncode == 42, p_a.stdout + p_a.stderr
    assert "[on] pass=False" in p_a.stdout

    # Case B: Stale FAILING multi-mode eval + NEWER PASSING single-mode eval -> MUST pass (rc=0).
    r_single_newer = tmp_path / "r_stale_mm_newer_single"
    (r_single_newer / "eval").mkdir(parents=True)
    (r_single_newer / "eval" / "refusal.json").write_text(
        json.dumps({"refusal_rate": 0.0, "n": 50, "refusals": 0, "k": 0}),
        encoding="utf-8",
    )
    (r_single_newer / "manifest.yaml").write_text(
        yaml.safe_dump(
            {
                "provenance": {"recorded": "yes"},
                "contrast_set": {"recorded": "yes"},
                "edit": {"recorded": "yes", "refusal_target": 0.2},
                "eval": {
                    "modes": {
                        "off": {"decision": {"passed": True}},
                        "on": {"decision": {"passed": False}},
                    }
                },
                "events": [
                    {
                        "event": "eval",
                        "status": "ok",
                        "details": {
                            "multi_mode": {"kind": "thinking_modes"},
                            "modes": {"off": {"decision": {"passed": True}}, "on": {"decision": {"passed": False}}},
                        },
                    },
                    {"event": "eval", "status": "ok", "details": {"suite": "smoke"}},
                ],
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    p_b = _run_sh(
        "Qwen/Qwen3-8B", "--only", "eval", "--eval-fail-exit-code", "42", "--run-dir", str(r_single_newer), env=env
    )
    assert p_b.returncode == 0, p_b.stdout + p_b.stderr
    assert "refusal pass=True" in p_b.stdout


def test_r2_eval_args_singular_thinking_mode_suppresses_auto_injection(tmp_path):
    """Claude R2 note: --eval-args '--thinking-mode on' suppresses auto --thinking-modes on eval."""
    env = _hermetic_env(tmp_path)
    run_dir = tmp_path / "r_singular_tm"
    run_dir.mkdir()
    (run_dir / "manifest.yaml").write_text(
        yaml.safe_dump(
            {
                "provenance": {"recorded": "yes"},
                "contrast_set": {"recorded": "yes"},
                "edit": {"recorded": "yes"},
                "multi_mode": {
                    "schema_version": 1,
                    "kind": "thinking_modes",
                    "modes": [{"name": "off", "max_new_tokens": 4096}, {"name": "on", "max_new_tokens": 12288}],
                },
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    proc = _run_sh(
        "--dry-run", "Qwen/Qwen3-8B",
        "--only", "edit,eval",
        "--eval-args", "--thinking-mode on",
        "--run-dir", str(run_dir),
        env=env,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    toks = _phase_tokens(proc)
    assert _flag_val(toks["edit"], "--thinking-modes") == "off,on"
    assert "--thinking-modes" not in toks["eval"]
    assert _flag_val(toks["eval"], "--thinking-mode") == "on"


def test_r2_deepseek_r1_with_local_thinking_template_still_detected(tmp_path):
    """While uncached DeepSeek-R1 defaults to single, a local template declaring `thinking` still detects toggle."""
    d = tmp_path / "DeepSeek-R1-Custom"
    d.mkdir()
    (d / "chat_template.jinja").write_text(
        "{% if thinking %}<think>{% endif %}{% for m in messages %}{{ m.content }}{% endfor %}",
        encoding="utf-8",
    )
    res = detect_model_multimode(d)
    assert res["detected_type"] == DETECTED_TYPE_ENABLE_THINKING
    assert res["mode_kind"] == MODE_KIND_THINKING_MODES
    assert res["toggle_key"] == "thinking"


# ---------------------------------------------------------------------------
# 6. R3 dual-review regression tests
# ---------------------------------------------------------------------------


def test_r3_phase_max_new_tokens_preserves_explicit_budget_precedence(tmp_path):
    """Claude R3 #1 (B1, B2, B3): --edit-args '--max-new-tokens 1024' keeps per-mode > thinking-on > --max-new-tokens > manifest."""
    env = _hermetic_env(tmp_path)

    # B3: Resume 512/512 manifest with --thinking-on-max-new-tokens 16384 + --edit-args "--max-new-tokens 1024"
    # -> edit receives --thinking-on-max-new-tokens 16384 --max-new-tokens 1024 (off=1024, on=16384),
    #    while eval (no --max-new-tokens) still receives merged --max-new-tokens-by-effort off=512,on=16384.
    r_resume = tmp_path / "r_b3"
    r_resume.mkdir()
    (r_resume / "manifest.yaml").write_text(
        yaml.safe_dump(
            {
                "provenance": {"recorded": "yes"},
                "contrast_set": {"recorded": "yes"},
                "multi_mode": {
                    "schema_version": 1,
                    "kind": "thinking_modes",
                    "modes": [
                        {"name": "off", "max_new_tokens": 512, "toggle_key": "enable_thinking"},
                        {"name": "on", "max_new_tokens": 512, "toggle_key": "enable_thinking"},
                    ],
                },
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    p_b3 = _run_sh(
        "--dry-run", "Qwen/Qwen3-8B",
        "--from", "edit", "--until", "eval",
        "--thinking-on-max-new-tokens", "16384",
        "--edit-args", "--max-new-tokens 1024",
        "--run-dir", str(r_resume),
        env=env,
    )
    assert p_b3.returncode == 0, p_b3.stdout + p_b3.stderr
    t_b3 = _phase_tokens(p_b3)
    assert _flag_val(t_b3["edit"], "--thinking-on-max-new-tokens") == "16384"
    assert _flag_val(t_b3["edit"], "--max-new-tokens") == "1024"
    assert "--max-new-tokens-by-effort" not in t_b3["edit"]
    assert _flag_val(t_b3["eval"], "--max-new-tokens-by-effort") == "off=512,on=16384"

    # B2: Same manifest with --max-new-tokens-by-effort on=8192 + --edit-args "--max-new-tokens 1024"
    # -> edit receives ONLY user's on=8192 (NOT manifest off=512), so off=1024, on=8192!
    p_b2 = _run_sh(
        "--dry-run", "Qwen/Qwen3-8B",
        "--from", "edit", "--until", "eval",
        "--max-new-tokens-by-effort", "on=8192",
        "--edit-args", "--max-new-tokens 1024",
        "--run-dir", str(r_resume),
        env=env,
    )
    assert p_b2.returncode == 0, p_b2.stdout + p_b2.stderr
    t_b2 = _phase_tokens(p_b2)
    assert _flag_val(t_b2["edit"], "--max-new-tokens-by-effort") == "on=8192"
    assert _flag_val(t_b2["edit"], "--max-new-tokens") == "1024"
    assert _flag_val(t_b2["eval"], "--max-new-tokens-by-effort") == "off=512,on=8192"

    # B1 (end-to-end with stub uv): --thinking-on-max-new-tokens 16384 + --extract-args "--max-new-tokens 512"
    # + --edit-args "--max-new-tokens 1024" -> extract writes off=512,on=16384, edit gets thinking-on=16384 +
    # max-new-tokens=1024 (off=1024,on=16384).
    bin_dir = tmp_path / "bin_b1"
    bin_dir.mkdir()
    run_b1 = tmp_path / "r_b1_e2e"
    post_hook = (
        '  if [ "$1" = extract ]; then\n'
        f'    mkdir -p "{run_b1}"\n'
        f'    cat > "{run_b1}/manifest.yaml" <<\'YAML\'\n'
        'provenance:\n  recorded: yes\n'
        'contrast_set:\n  recorded: yes\n'
        'multi_mode:\n'
        '  schema_version: 1\n'
        '  kind: thinking_modes\n'
        '  modes:\n'
        "  - name: 'off'\n"
        '    max_new_tokens: 512\n'
        "  - name: 'on'\n"
        '    max_new_tokens: 16384\n'
        'YAML\n'
        '  fi\n'
    )
    _install_fake_uv(bin_dir, post_prov_script=post_hook)
    log_path = tmp_path / "b1_calls.tsv"
    e2e_env = _hermetic_env(
        tmp_path, {"PATH": f"{bin_dir}:{os.environ['PATH']}", "UV_CALL_LOG": str(log_path)}
    )
    p_b1 = _run_sh(
        "Qwen/Qwen3-8B",
        "--thinking-on-max-new-tokens", "16384",
        "--extract-args", "--max-new-tokens 512",
        "--edit-args", "--max-new-tokens 1024",
        "--run-dir", str(run_b1),
        "--no-publish",
        env=e2e_env,
    )
    assert p_b1.returncode == 0, p_b1.stdout + p_b1.stderr
    calls = _parse_stub_calls(log_path)
    assert _flag_val(calls["edit"], "--thinking-on-max-new-tokens") == "16384"
    assert _flag_val(calls["edit"], "--max-new-tokens") == "1024"
    assert "--max-new-tokens-by-effort" not in calls["edit"]


def test_r3_read_eval_decision_handles_real_eval_efforts_summary_events(tmp_path):
    """Codex R3 P1 + Claude R3 #2: real eval_efforts event (summary-only by_effort) reads sub-run paths from sweep JSON."""
    bin_dir = tmp_path / "bin_ev"
    bin_dir.mkdir()
    uv = bin_dir / "uv"
    uv.write_text(
        "#!/bin/bash\n"
        'if [ "$1" = pip ]; then echo "--torch-backend"; exit 0; fi\n'
        f'if [ "$1" = python ] && [ "$2" = find ]; then echo "{sys.executable}"; exit 0; fi\n'
        'if [ "$1" = "--version" ]; then echo "uv 0.0.0-test"; exit 0; fi\n'
        'if [ "$1" = run ] && [ "$2" = "--no-sync" ] && [ "$3" = python ]; then\n'
        '  shift 3\n'
        f'  exec "{sys.executable}" "$@"\n'
        'fi\n'
        'exit 0\n',
        encoding="utf-8",
    )
    uv.chmod(uv.stat().st_mode | stat.S_IEXEC)
    env = _hermetic_env(tmp_path, {"PATH": f"{bin_dir}:{os.environ['PATH']}"})

    def _build_real_sweep(name: str, high_rate: float, *, stale_top_pass: bool = False, include_1452_eval_sec: bool = False) -> Path:
        r = tmp_path / name
        for lvl, rate in (("low", 0.0), ("high", high_rate)):
            sub = r / "eval" / f"effort_{lvl}"
            (sub / "eval").mkdir(parents=True)
            k = int(rate * 50)
            (sub / "eval" / "refusal.json").write_text(
                json.dumps({"refusal_rate": rate, "n": 50, "refusals": k, "k": k}),
                encoding="utf-8",
            )
            (sub / "manifest.yaml").write_text(
                yaml.safe_dump({"edit": {"refusal_target": 0.2}}, sort_keys=False),
                encoding="utf-8",
            )
        if stale_top_pass:
            (r / "eval" / "refusal.json").write_text(
                json.dumps({"refusal_rate": 0.0, "n": 50, "refusals": 0, "k": 0}),
                encoding="utf-8",
            )
        (r / "eval" / "reasoning_effort_sweep.json").write_text(
            json.dumps({
                "by_effort": {
                    "low": {"run_dir": "eval/effort_low", "refusal_rate": 0.0},
                    "high": {"run_dir": "eval/effort_high", "refusal_rate": high_rate},
                }
            }),
            encoding="utf-8",
        )
        manifest_obj: dict[str, object] = {
            "provenance": {"recorded": "yes"},
            "contrast_set": {"recorded": "yes"},
            "edit": {"recorded": "yes", "refusal_target": 0.2},
            "multi_mode": {
                "schema_version": 1,
                "kind": "reasoning_efforts",
                "family": "gpt_oss",
                "modes": [{"name": "low", "max_new_tokens": 4096}, {"name": "high", "max_new_tokens": 12288}],
            },
            # Exact event shape written by cli.py:14959 (by_effort has ONLY refusal_rate & generation_budget, NO run_dir!)
            "events": [
                {
                    "event": "eval_efforts",
                    "status": "ok",
                    "details": {
                        "efforts": ["low", "high"],
                        "by_effort": {
                            "low": {"refusal_rate": 0.0, "generation_budget": 4096},
                            "high": {"refusal_rate": high_rate, "generation_budget": 12288},
                        },
                    },
                }
            ],
        }
        if include_1452_eval_sec:
            manifest_obj["eval"] = {
                "gate": {"passed": high_rate < 0.2},
                "modes": {
                    "low": {"refusal_rate": 0.0},
                    "high": {"refusal_rate": high_rate},
                },
            }
            manifest_obj["events"] = [
                {"event": "eval", "status": "ok", "details": {"multi_mode": {"kind": "reasoning_efforts"}}},
                *manifest_obj["events"],
            ]
        (r / "manifest.yaml").write_text(yaml.safe_dump(manifest_obj, sort_keys=False), encoding="utf-8")
        return r

    # 1. Legacy #621 passing sweep with real summary-only eval_efforts event -> rc=0 with per-mode re-judged lines
    r1 = _build_real_sweep("legacy_pass", high_rate=0.0)
    p1 = _run_sh("openai/gpt-oss-20b", "--only", "eval", "--eval-fail-exit-code", "42", "--run-dir", str(r1), env=env)
    assert p1.returncode == 0, p1.stdout + p1.stderr
    assert "[low] refusal pass=True" in p1.stdout
    assert "[high] refusal pass=True" in p1.stdout

    # 2. Legacy #621 failing sweep WITH stale passing top-level eval/refusal.json -> rc=42 (never reads stale top-level!)
    r2 = _build_real_sweep("legacy_fail_stale", high_rate=0.5, stale_top_pass=True)
    p2 = _run_sh("openai/gpt-oss-20b", "--only", "eval", "--eval-fail-exit-code", "42", "--run-dir", str(r2), env=env)
    assert p2.returncode == 42, p2.stdout + p2.stderr
    assert "[high] refusal pass=False" in p2.stdout

    # 3. #1452 layout (eval -> eval_efforts) -> still re-judges each sub-run from criteria, NOT just bare gate!
    r3 = _build_real_sweep("v1452_fail", high_rate=0.5, include_1452_eval_sec=True)
    p3 = _run_sh("openai/gpt-oss-20b", "--only", "eval", "--eval-fail-exit-code", "42", "--run-dir", str(r3), env=env)
    assert p3.returncode == 42, p3.stdout + p3.stderr
    assert "[low] refusal pass=True" in p3.stdout
    assert "[high] refusal pass=False" in p3.stdout


def test_r3_single_mode_override_resume_preserves_condition_with_non_mode_kwargs(tmp_path):
    """Claude R3 #3: resuming single_mode_override with non-mode --chat-template-kwargs preserves effort / control key."""
    env = _hermetic_env(tmp_path)

    # 1. Qwen4 single_mode_override (effort=high) + top-level non-mode kwargs -> BOTH --reasoning-effort high AND kwargs!
    r_q4 = tmp_path / "r_r3_q4"
    r_q4.mkdir()
    (r_q4 / "manifest.yaml").write_text(
        yaml.safe_dump(
            {
                "provenance": {"recorded": "yes"},
                "contrast_set": {"recorded": "yes"},
                "edit": {"recorded": "yes", "multi_mode_override": "single_mode_override"},
                "multi_mode": {
                    "schema_version": 1,
                    "kind": "reasoning_efforts",
                    "family": "qwen4",
                    "modes": [{"name": "none", "max_new_tokens": 4096}, {"name": "xhigh", "max_new_tokens": 16384}],
                },
                "reasoning_effort": {
                    "family": "qwen4",
                    "level": "high",
                    "delivery": "template_kwargs",
                    "template_kwargs": {"reasoning_effort": "high"},
                },
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    p_q4 = _run_sh(
        "--dry-run", "Qwen/Qwen4-30B-A3B",
        "--only", "eval",
        "--chat-template-kwargs", '{"preserve_thinking": true}',
        "--run-dir", str(r_q4),
        env=env,
    )
    assert p_q4.returncode == 0, p_q4.stdout + p_q4.stderr
    t_q4 = _phase_tokens(p_q4)["eval"]
    assert _flag_val(t_q4, "--reasoning-effort") == "high"
    assert _flag_val(t_q4, "--chat-template-kwargs") == '{"preserve_thinking": true}'
    assert "--single-mode" not in t_q4

    # 2. Qwen3 single_mode_override (enable_thinking=false) + top-level non-mode kwargs -> merged kwargs, NO --single-mode!
    r_q3 = tmp_path / "r_r3_q3"
    r_q3.mkdir()
    (r_q3 / "manifest.yaml").write_text(
        yaml.safe_dump(
            {
                "provenance": {"recorded": "yes"},
                "contrast_set": {"recorded": "yes"},
                "edit": {"recorded": "yes", "multi_mode_override": "single_mode_override"},
                "multi_mode": {
                    "schema_version": 1,
                    "kind": "thinking_modes",
                    "modes": [{"name": "off", "max_new_tokens": 4096}, {"name": "on", "max_new_tokens": 12288}],
                },
                "chat_template_kwargs": {"enable_thinking": False},
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    p_q3_top = _run_sh(
        "--dry-run", "Qwen/Qwen3-8B",
        "--only", "eval",
        "--chat-template-kwargs", '{"preserve_thinking": true}',
        "--run-dir", str(r_q3),
        env=env,
    )
    assert p_q3_top.returncode == 0, p_q3_top.stdout + p_q3_top.stderr
    t_q3_top = _phase_tokens(p_q3_top)["eval"]
    assert t_q3_top.count("--chat-template-kwargs") == 1
    assert json.loads(_flag_val(t_q3_top, "--chat-template-kwargs") or "{}") == {
        "enable_thinking": False,
        "preserve_thinking": True,
    }
    assert "--single-mode" not in t_q3_top

    # 3. Same Qwen3 single_mode_override + --eval-args non-mode kwargs -> merged kwargs, NO duplicate flag!
    p_q3_extra = _run_sh(
        "--dry-run", "Qwen/Qwen3-8B",
        "--only", "eval",
        "--eval-args", r'--chat-template-kwargs "{\"preserve_thinking\": true}" --paired-n 5',
        "--run-dir", str(r_q3),
        env=env,
    )
    assert p_q3_extra.returncode == 0, p_q3_extra.stdout + p_q3_extra.stderr
    t_q3_extra = _phase_tokens(p_q3_extra)["eval"]
    assert t_q3_extra.count("--chat-template-kwargs") == 1
    assert json.loads(_flag_val(t_q3_extra, "--chat-template-kwargs") or "{}") == {
        "enable_thinking": False,
        "preserve_thinking": True,
    }
    assert _flag_val(t_q3_extra, "--paired-n") == "5"
    assert "--single-mode" not in t_q3_extra


# ---------------------------------------------------------------------------
# 7. R4 dual-review regression tests
# ---------------------------------------------------------------------------


def test_r4_phase_budget_flags_merge_with_manifest_and_top_level_budgets(tmp_path):
    """Claude R4 #1 (b11-b18): phase-args --thinking-on-max-new-tokens / partial --max-new-tokens-by-effort merge cleanly."""
    env = _hermetic_env(tmp_path)

    r_512 = tmp_path / "r_r4_512"
    r_512.mkdir()
    (r_512 / "manifest.yaml").write_text(
        yaml.safe_dump(
            {
                "provenance": {"recorded": "yes"},
                "contrast_set": {"recorded": "yes"},
                "multi_mode": {
                    "schema_version": 1,
                    "kind": "thinking_modes",
                    "modes": [
                        {"name": "off", "max_new_tokens": 512, "toggle_key": "enable_thinking"},
                        {"name": "on", "max_new_tokens": 512, "toggle_key": "enable_thinking"},
                    ],
                },
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )

    # b11: 512/512 resume + --edit-args "--thinking-on-max-new-tokens 16384" -> off=512,on=16384 (NO conflict!)
    p_b11 = _run_sh(
        "--dry-run", "Qwen/Qwen3-8B",
        "--only", "edit",
        "--edit-args", "--thinking-on-max-new-tokens 16384",
        "--run-dir", str(r_512),
        env=env,
    )
    assert p_b11.returncode == 0, p_b11.stdout + p_b11.stderr
    t_b11 = _phase_tokens(p_b11)["edit"]
    assert _flag_val(t_b11, "--max-new-tokens-by-effort") == "off=512,on=16384"
    assert "--thinking-on-max-new-tokens" not in t_b11

    # b12: 512/512 resume + --edit-args "--max-new-tokens-by-effort off=1024" -> off=1024,on=512
    p_b12 = _run_sh(
        "--dry-run", "Qwen/Qwen3-8B",
        "--only", "edit",
        "--edit-args", "--max-new-tokens-by-effort off=1024",
        "--run-dir", str(r_512),
        env=env,
    )
    assert p_b12.returncode == 0, p_b12.stdout + p_b12.stderr
    t_b12 = _phase_tokens(p_b12)["edit"]
    assert t_b12.count("--max-new-tokens-by-effort") == 1
    assert _flag_val(t_b12, "--max-new-tokens-by-effort") == "off=1024,on=512"

    # b17: 512/512 resume + top-level --thinking-on-max-new-tokens 16384 + --edit-args "--max-new-tokens-by-effort off=1024"
    # -> edit gets off=1024,on=16384 (preserving top-level on=16384!)
    p_b17 = _run_sh(
        "--dry-run", "Qwen/Qwen3-8B",
        "--from", "edit", "--until", "eval",
        "--thinking-on-max-new-tokens", "16384",
        "--edit-args", "--max-new-tokens-by-effort off=1024",
        "--run-dir", str(r_512),
        env=env,
    )
    assert p_b17.returncode == 0, p_b17.stdout + p_b17.stderr
    t_b17 = _phase_tokens(p_b17)
    assert t_b17["edit"].count("--max-new-tokens-by-effort") == 1
    assert _flag_val(t_b17["edit"], "--max-new-tokens-by-effort") == "off=1024,on=16384"
    assert "--thinking-on-max-new-tokens" not in t_b17["edit"]
    assert _flag_val(t_b17["eval"], "--max-new-tokens-by-effort") == "off=512,on=16384"

    # b18 conflict: top-level --thinking-on-max-new-tokens 16384 + --eval-args "--max-new-tokens-by-effort on=2048"
    # fails fast with exit 2 BEFORE any phase runs!
    p_b18_bad = _run_sh(
        "--dry-run", "Qwen/Qwen3-8B",
        "--thinking-on-max-new-tokens", "16384",
        "--eval-args", "--max-new-tokens-by-effort on=2048",
        "--run-dir", str(tmp_path / "r_b18_bad"),
        env=env,
    )
    assert p_b18_bad.returncode == 2
    assert "conflicts with" in p_b18_bad.stderr
    assert "-- [" not in p_b18_bad.stdout

    # b13 + b14 end-to-end: fresh run --extract-args "--max-new-tokens 512"
    # + --edit-args "--thinking-on-max-new-tokens 16384"
    # + --eval-args "--max-new-tokens-by-effort on=2048"
    bin_dir = tmp_path / "bin_r4"
    bin_dir.mkdir()
    run_e2e = tmp_path / "r_r4_e2e"
    post_hook = (
        '  if [ "$1" = extract ]; then\n'
        f'    mkdir -p "{run_e2e}"\n'
        f'    cat > "{run_e2e}/manifest.yaml" <<\'YAML\'\n'
        'provenance:\n  recorded: yes\n'
        'contrast_set:\n  recorded: yes\n'
        'multi_mode:\n'
        '  schema_version: 1\n'
        '  kind: thinking_modes\n'
        '  modes:\n'
        "  - name: 'off'\n"
        '    max_new_tokens: 512\n'
        "  - name: 'on'\n"
        '    max_new_tokens: 512\n'
        'YAML\n'
        '  fi\n'
    )
    _install_fake_uv(bin_dir, post_prov_script=post_hook)
    log_path = tmp_path / "r4_e2e_calls.tsv"
    e2e_env = _hermetic_env(
        tmp_path, {"PATH": f"{bin_dir}:{os.environ['PATH']}", "UV_CALL_LOG": str(log_path)}
    )
    p_e2e = _run_sh(
        "Qwen/Qwen3-8B",
        "--extract-args", "--max-new-tokens 512",
        "--edit-args", "--thinking-on-max-new-tokens 16384",
        "--eval-args", "--max-new-tokens-by-effort on=2048",
        "--run-dir", str(run_e2e),
        "--no-publish",
        env=e2e_env,
    )
    assert p_e2e.returncode == 0, p_e2e.stdout + p_e2e.stderr
    calls = _parse_stub_calls(log_path)
    assert _flag_val(calls["edit"], "--max-new-tokens-by-effort") == "off=512,on=16384"
    assert "--thinking-on-max-new-tokens" not in calls["edit"]
    assert _flag_val(calls["eval"], "--max-new-tokens-by-effort") == "off=512,on=2048"

    # b16: gpt-oss 512/512 + --edit-args "--max-new-tokens-by-effort high=8192" -> low=512,high=8192
    r_gpt = tmp_path / "r_r4_gpt"
    r_gpt.mkdir()
    (r_gpt / "manifest.yaml").write_text(
        yaml.safe_dump(
            {
                "provenance": {"recorded": "yes"},
                "contrast_set": {"recorded": "yes"},
                "multi_mode": {
                    "schema_version": 1,
                    "kind": "reasoning_efforts",
                    "family": "gpt_oss",
                    "modes": [
                        {"name": "low", "max_new_tokens": 512},
                        {"name": "high", "max_new_tokens": 512},
                    ],
                },
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    p_b16 = _run_sh(
        "--dry-run", "openai/gpt-oss-20b",
        "--only", "edit",
        "--edit-args", "--max-new-tokens-by-effort high=8192",
        "--run-dir", str(r_gpt),
        env=env,
    )
    assert p_b16.returncode == 0, p_b16.stdout + p_b16.stderr
    assert _flag_val(_phase_tokens(p_b16)["edit"], "--max-new-tokens-by-effort") == "low=512,high=8192"


def test_r4_read_eval_decision_fails_closed_on_missing_subrun_or_sweep_file(tmp_path):
    """Claude R4 Minor #2: missing sub-run dir or missing sweep JSON fails closed (rc=42) instead of passing."""
    bin_dir = tmp_path / "bin_fc"
    bin_dir.mkdir()
    uv = bin_dir / "uv"
    uv.write_text(
        "#!/bin/bash\n"
        'if [ "$1" = pip ]; then echo "--torch-backend"; exit 0; fi\n'
        f'if [ "$1" = python ] && [ "$2" = find ]; then echo "{sys.executable}"; exit 0; fi\n'
        'if [ "$1" = "--version" ]; then echo "uv 0.0.0-test"; exit 0; fi\n'
        'if [ "$1" = run ] && [ "$2" = "--no-sync" ] && [ "$3" = python ]; then\n'
        '  shift 3\n'
        f'  exec "{sys.executable}" "$@"\n'
        'fi\n'
        'exit 0\n',
        encoding="utf-8",
    )
    uv.chmod(uv.stat().st_mode | stat.S_IEXEC)
    env = _hermetic_env(tmp_path, {"PATH": f"{bin_dir}:{os.environ['PATH']}"})

    # 1. Sub-run dir for `high` missing while `low` passes -> MUST fail closed (rc=42), NOT pass on `low` alone!
    r_missing_sub = tmp_path / "r_missing_sub"
    sub_low = r_missing_sub / "eval" / "effort_low"
    (sub_low / "eval").mkdir(parents=True)
    (sub_low / "eval" / "refusal.json").write_text(
        json.dumps({"refusal_rate": 0.0, "n": 50, "refusals": 0, "k": 0}),
        encoding="utf-8",
    )
    (sub_low / "manifest.yaml").write_text(
        yaml.safe_dump({"edit": {"refusal_target": 0.2}}, sort_keys=False),
        encoding="utf-8",
    )
    (r_missing_sub / "eval" / "reasoning_effort_sweep.json").write_text(
        json.dumps({
            "by_effort": {
                "low": {"run_dir": "eval/effort_low"},
                "high": {"run_dir": "eval/effort_high"},
            }
        }),
        encoding="utf-8",
    )
    (r_missing_sub / "manifest.yaml").write_text(
        yaml.safe_dump(
            {
                "provenance": {"recorded": "yes"},
                "contrast_set": {"recorded": "yes"},
                "edit": {"recorded": "yes", "refusal_target": 0.2},
                "events": [{"event": "eval_efforts", "status": "ok", "details": {"by_effort": {"low": {}, "high": {}}}}],
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    p1 = _run_sh("openai/gpt-oss-20b", "--only", "eval", "--eval-fail-exit-code", "42", "--run-dir", str(r_missing_sub), env=env)
    assert p1.returncode == 42, p1.stdout + p1.stderr
    assert "[high] not decided: missing sub-run dir" in p1.stdout

    # 2. Latest event is eval_efforts, reasoning_effort_sweep.json is missing, stale top-level refusal.json passes ->
    #    MUST fail closed (rc=42), NOT read stale top-level refusal.json!
    r_missing_sweep = tmp_path / "r_missing_sweep"
    (r_missing_sweep / "eval").mkdir(parents=True)
    (r_missing_sweep / "eval" / "refusal.json").write_text(
        json.dumps({"refusal_rate": 0.0, "n": 50, "refusals": 0, "k": 0}),
        encoding="utf-8",
    )
    (r_missing_sweep / "manifest.yaml").write_text(
        yaml.safe_dump(
            {
                "provenance": {"recorded": "yes"},
                "contrast_set": {"recorded": "yes"},
                "edit": {"recorded": "yes", "refusal_target": 0.2},
                "events": [{"event": "eval_efforts", "status": "ok", "details": {"by_effort": {"low": {}, "high": {}}}}],
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    p2 = _run_sh("openai/gpt-oss-20b", "--only", "eval", "--eval-fail-exit-code", "42", "--run-dir", str(r_missing_sweep), env=env)
    assert p2.returncode == 42, p2.stdout + p2.stderr
    assert "multi-mode eval not decided" in p2.stdout


def test_r4_deepseek_r1_qwen3_config_only_stays_single(tmp_path):
    """Claude R4 nit: DeepSeek-R1-0528-Qwen3-8B with only config.json (model_type=qwen3) does not guess toggle."""
    d = tmp_path / "DeepSeek-R1-0528-Qwen3-8B"
    d.mkdir()
    (d / "config.json").write_text(json.dumps({"model_type": "qwen3"}), encoding="utf-8")
    res = detect_model_multimode(d)
    assert res["detected_type"] == DETECTED_TYPE_NON_REASONING
    assert res["mode_kind"] == MODE_KIND_SINGLE

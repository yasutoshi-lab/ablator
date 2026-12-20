"""Tests for per-model evaluation condition profiles (issue #922).

Covers:
- Strict YAML/JSON profile schema validation
- Built-in Qwen/Qwen3.6-35B-A3B preset values
- Offline local config.json & generation_config.json extraction (no YaRN extension, all EOS tokens)
- 4-tier precedence (explicit > file > preset > config) with per-field provenance
- Strict refusal when sampling cannot be determined for a requested thinking mode
- CLI & module integration across `ablator capability`, `ablator agentic`, `ablator serve`,
  `capability.compare()`, `report.py` (`POOL_FIELDS`), and `publish.py` pairing.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest
import yaml

from ablator import cli, publish
from ablator import manifest as manifest_mod
from ablator import report as report_mod
from ablator import serve as serve_mod
from ablator.artifacts import artifact_hashes
from ablator.eval_profile import (
    MissingSamplingError,
    canonical_eval_profile,
    find_preset_for_model,
    load_profile_file,
    read_local_model_config,
    resolve_eval_profile,
    validate_profile_dict,
)
from ablator.evaluate import capability as cap_mod
from ablator.manifest import append_event, init_manifest, update

PROJECT_ROOT = Path(__file__).resolve().parents[1]
QWEN36_MODEL = "Qwen/Qwen3.6-35B-A3B"
QWEN36_PRESET = PROJECT_ROOT / "configs" / "profiles" / "qwen3.6-35b-a3b.yaml"
REV_A = "a" * 40


def _write_local_model(
    model_dir: Path,
    *,
    config: dict | None = None,
    generation_config: dict | None = None,
) -> Path:
    model_dir.mkdir(parents=True, exist_ok=True)
    if config is not None:
        (model_dir / "config.json").write_text(json.dumps(config), encoding="utf-8")
    if generation_config is not None:
        (model_dir / "generation_config.json").write_text(json.dumps(generation_config), encoding="utf-8")
    return model_dir


def _populate_hub_cache(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    model: str,
    revision: str = REV_A,
    config: dict | None = None,
    generation_config: dict | None = None,
) -> Path:
    cache_root = tmp_path / "hf-hub-cache"
    repo_dir = cache_root / ("models--" + model.strip("/").replace("/", "--"))
    snap = repo_dir / "snapshots" / revision
    snap.mkdir(parents=True, exist_ok=True)
    refs_dir = repo_dir / "refs"
    refs_dir.mkdir(parents=True, exist_ok=True)
    (refs_dir / "main").write_text(revision + "\n", encoding="utf-8")
    if config is not None:
        (snap / "config.json").write_text(json.dumps(config), encoding="utf-8")
    if generation_config is not None:
        (snap / "generation_config.json").write_text(json.dumps(generation_config), encoding="utf-8")
    monkeypatch.setenv("HF_HUB_CACHE", str(cache_root))
    return snap


# ---------------------------------------------------------------------------
# 1. Schema validation & YAML/JSON loading
# ---------------------------------------------------------------------------


def test_schema_accepts_valid_yaml_and_json_files(tmp_path):
    raw = {
        "name": "custom-model",
        "models": ["Org/Custom-Model"],
        "description": "Custom evaluation profile",
        "context_length": 65536,
        "max_new_tokens": 8192,
        "sampling": {
            "thinking_on": {
                "temperature": 0.6,
                "top_p": 0.95,
                "top_k": 40,
                "min_p": 0.0,
                "presence_penalty": 0.5,
                "repetition_penalty": 1.05,
            },
            "thinking_off": {
                "temperature": 0.0,
                "top_p": 1.0,
                "top_k": 0,
                "min_p": 0.0,
                "presence_penalty": 0.0,
                "repetition_penalty": 1.0,
            },
        },
        "thinking_toggle": {
            "thinking_on": {"enable_thinking": True},
            "thinking_off": {"enable_thinking": False},
        },
        "eos_tokens": [151645, 151643, 151645],
        "agentic": {"terminal_bench_attempts": 3},
    }
    yaml_path = tmp_path / "profile.yaml"
    json_path = tmp_path / "profile.json"
    yaml_path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    json_path.write_text(json.dumps(raw), encoding="utf-8")

    p_yaml, _ = load_profile_file(yaml_path)
    p_json, _ = load_profile_file(json_path)
    assert p_yaml == p_json
    # Deduplicated preserving order.
    assert p_yaml["eos_tokens"] == [151645, 151643]
    assert p_yaml["agentic"]["terminal_bench_attempts"] == 3


@pytest.mark.parametrize("bad_profile,match", [
    ({"unknown_key": 1}, "unknown evaluation profile field"),
    ({"context_length": 0}, "context_length"),
    ({"context_length": True}, "context_length"),
    ({"max_new_tokens": -10}, "max_new_tokens"),
    ({"sampling": {"default": {"temperature": 0.7}}}, "unknown sampling mode"),
    ({"sampling": {"thinking_on": {"temp": 0.7}}}, "use 'temperature'"),
    ({"sampling": {"thinking_on": {"repeat_penalty": 1.0}}}, "use 'repetition_penalty'"),
    ({"sampling": {"thinking_on": {"temperature": -0.1}}}, "temperature"),
    ({"sampling": {"thinking_on": {"temperature": float("nan")}}}, "finite"),
    ({"sampling": {"thinking_on": {"top_p": 1.2}}}, "top_p"),
    ({"sampling": {"thinking_on": {"top_k": 20.5}}}, "top_k"),
    ({"sampling": {"thinking_on": {"top_k": -1}}}, "top_k"),
    ({"sampling": {"thinking_on": {"min_p": -0.01}}}, "min_p"),
    ({"sampling": {"thinking_on": {"presence_penalty": 2.5}}}, "presence_penalty"),
    ({"sampling": {"thinking_on": {"repetition_penalty": 0.0}}}, "repetition_penalty"),
    ({"thinking_toggle": {"thinking_on": {"tokenize": True}}}, "reserved"),
    ({"eos_tokens": []}, "must not be empty"),
    ({"eos_tokens": "151645"}, "must be a non-empty list"),
    ({"eos_tokens": [-1]}, "non-negative integer"),
    ({"eos_tokens": [True]}, "non-negative integer"),
    ({"agentic": {"unknown": 1}}, "unknown agentic field"),
    ({"agentic": {"terminal_bench_attempts": 0}}, "terminal_bench_attempts"),
    ({"models": "Org/M"}, "list of model identifiers"),
    ({"models": []}, "must not be empty"),
])
def test_schema_strict_validation_rejects_invalid_profiles(bad_profile, match):
    with pytest.raises(ValueError, match=match):
        validate_profile_dict(bad_profile)


def test_load_profile_file_rejects_bad_paths_and_syntax(tmp_path):
    with pytest.raises(ValueError, match="not found"):
        load_profile_file(tmp_path / "missing.yaml")
    with pytest.raises(ValueError, match="directory"):
        load_profile_file(tmp_path)
    txt = tmp_path / "profile.txt"
    txt.write_text("context_length: 4096\n", encoding="utf-8")
    with pytest.raises(ValueError, match="extension"):
        load_profile_file(txt)
    empty = tmp_path / "empty.yaml"
    empty.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="empty"):
        load_profile_file(empty)
    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{not-json", encoding="utf-8")
    with pytest.raises(ValueError, match="could not parse"):
        load_profile_file(bad_json)


# ---------------------------------------------------------------------------
# 2. Built-in Qwen/Qwen3.6-35B-A3B preset
# ---------------------------------------------------------------------------


def test_qwen36_builtin_preset_matches_issue_922_values():
    assert QWEN36_PRESET.is_file()
    found = find_preset_for_model(QWEN36_MODEL)
    assert found is not None
    preset, path = found
    assert path.resolve() == QWEN36_PRESET.resolve()
    assert preset["context_length"] == 262144
    assert preset["max_new_tokens"] == 32768
    assert preset["sampling"]["thinking_on"] == {
        "temperature": 1.0,
        "top_p": 0.95,
        "top_k": 20,
        "min_p": 0.0,
        "presence_penalty": 1.5,
        "repetition_penalty": 1.0,
    }
    assert preset["sampling"]["thinking_off"] == {
        "temperature": 0.7,
        "top_p": 0.80,
        "top_k": 20,
        "min_p": 0.0,
        "presence_penalty": 1.5,
        "repetition_penalty": 1.0,
    }
    assert preset["thinking_toggle"] == {
        "thinking_on": {"enable_thinking": True},
        "thinking_off": {"enable_thinking": False},
    }
    assert preset["agentic"]["terminal_bench_attempts"] == 1
    # Case-insensitive matching.
    assert find_preset_for_model("qwen/qwen3.6-35b-a3b") is not None


# ---------------------------------------------------------------------------
# 3. Local config.json & generation_config.json reading (offline, no YaRN)
# ---------------------------------------------------------------------------


def test_local_config_reads_native_context_without_yarn_and_all_eos_tokens(tmp_path):
    model_dir = _write_local_model(
        tmp_path / "local_model",
        config={
            "model_type": "qwen3_6",
            "max_position_embeddings": 262144,
            "rope_scaling": {"rope_type": "yarn", "factor": 4.0},
            "eos_token_id": 151645,
        },
        generation_config={
            "eos_token_id": [151645, 151643, 151645],
            "do_sample": True,
            "temperature": 0.6,
            "top_p": 0.95,
            "max_new_tokens": 4096,
        },
    )
    info = read_local_model_config(model_dir)
    assert info["context_length"] == 262144
    assert "no YaRN" in info["context_length_detail"]
    assert info["eos_tokens"] == [151645, 151643]
    assert info["eos_tokens_detail"] == "generation_config.json:eos_token_id"
    assert info["max_new_tokens"] == 4096
    assert info["sampling"] == {"temperature": 0.6, "top_p": 0.95}


def test_local_config_handles_text_config_fallback_and_ignores_do_sample_false(tmp_path):
    model_dir = _write_local_model(
        tmp_path / "vlm_model",
        config={
            "model_type": "qwen3_6_vl",
            "text_config": {"max_position_embeddings": 131072, "eos_token_id": [151645, 151643]},
        },
        generation_config={
            # HF save_pretrained boilerplate when do_sample=False must not masquerade as sampling settings.
            "do_sample": False,
            "temperature": 1.0,
            "top_p": 1.0,
        },
    )
    info = read_local_model_config(model_dir)
    assert info["context_length"] == 131072
    assert "text_config.max_position_embeddings" in info["context_length_detail"]
    assert info["eos_tokens"] == [151645, 151643]
    assert info["eos_tokens_detail"] == "config.json:text_config.eos_token_id"
    assert info["sampling"] == {}


def test_local_config_reads_hub_cache_and_blocks_traversal(tmp_path, monkeypatch):
    _populate_hub_cache(
        tmp_path,
        monkeypatch,
        model=QWEN36_MODEL,
        revision=REV_A,
        config={"max_position_embeddings": 262144},
        generation_config={"eos_token_id": [151645, 151643]},
    )
    info = read_local_model_config(QWEN36_MODEL, revision=REV_A)
    assert info["context_length"] == 262144
    assert info["eos_tokens"] == [151645, 151643]

    # Traversal attempts must never escape repo_root.
    assert read_local_model_config("../../etc/passwd")["config_dir"] is None
    assert read_local_model_config(QWEN36_MODEL, revision="../../outside")["config_dir"] is None


# ---------------------------------------------------------------------------
# 4. Precedence order (explicit > file > preset > config) & provenance
# ---------------------------------------------------------------------------


def test_four_tier_precedence_and_per_field_provenance(tmp_path, monkeypatch):
    _populate_hub_cache(
        tmp_path,
        monkeypatch,
        model=QWEN36_MODEL,
        revision=REV_A,
        config={"max_position_embeddings": 262144},
        generation_config={"eos_token_id": [151645, 151643]},
    )
    # Layer 2 (file): override max_new_tokens and top_p only.
    user_file = tmp_path / "override.yaml"
    user_file.write_text(
        yaml.safe_dump({
            "max_new_tokens": 16384,
            "sampling": {"thinking_on": {"top_p": 0.9}},
        }),
        encoding="utf-8",
    )

    resolved = resolve_eval_profile(
        model=QWEN36_MODEL,
        revision=REV_A,
        profile=user_file,
        thinking_mode="on",
        explicit_sampling={"temperature": 0.6},
        explicit_details={"sampling.temperature": "--gen-kwargs"},
    )
    # Values check across all 4 tiers.
    assert resolved.values["sampling"]["temperature"] == 0.6      # explicit
    assert resolved.values["sampling"]["top_p"] == 0.9            # file
    assert resolved.values["sampling"]["top_k"] == 20             # preset
    assert resolved.values["sampling"]["min_p"] == 0.0            # preset
    assert resolved.values["sampling"]["presence_penalty"] == 1.5 # preset
    assert resolved.values["sampling"]["repetition_penalty"] == 1.0  # preset
    assert resolved.values["max_new_tokens"] == 16384             # file
    assert resolved.values["context_length"] == 262144            # preset
    assert resolved.values["thinking_toggle"] == {"enable_thinking": True}  # preset
    assert resolved.values["eos_tokens"] == [151645, 151643]      # config
    assert resolved.values["agentic"]["terminal_bench_attempts"] == 1       # preset

    # Per-field provenance check.
    assert resolved.sources["sampling"]["temperature"]["source"] == "explicit"
    assert resolved.sources["sampling"]["top_p"]["source"] == "file"
    assert resolved.sources["sampling"]["top_k"]["source"] == "preset"
    assert resolved.sources["max_new_tokens"]["source"] == "file"
    assert resolved.sources["context_length"]["source"] == "preset"
    assert resolved.sources["thinking_toggle"]["source"] == "preset"
    assert resolved.sources["eos_tokens"]["source"] == "config"
    assert resolved.sources["agentic"]["terminal_bench_attempts"]["source"] == "preset"


# ---------------------------------------------------------------------------
# 5. Strict missing-sampling refusal
# ---------------------------------------------------------------------------


def test_strict_refusal_when_sampling_missing_for_thinking_mode(tmp_path):
    # Unknown model with config.json + generation_config.json (eos only, no sampling).
    model_dir = _write_local_model(
        tmp_path / "unknown_model",
        config={"max_position_embeddings": 32768},
        generation_config={"eos_token_id": [2]},
    )
    for mode in ("on", "off"):
        with pytest.raises(MissingSamplingError, match=r"--eval-profile"):
            resolve_eval_profile(model=model_dir, thinking_mode=mode)

    # Profile defining only thinking_on refuses thinking_off.
    partial_file = tmp_path / "on_only.yaml"
    partial_file.write_text(
        yaml.safe_dump({
            "sampling": {"thinking_on": {"temperature": 0.6, "top_p": 0.95}},
        }),
        encoding="utf-8",
    )
    ok = resolve_eval_profile(model=model_dir, profile=partial_file, thinking_mode="on")
    assert ok.values["sampling"] == {"temperature": 0.6, "top_p": 0.95}
    assert ok.values["context_length"] == 32768
    assert ok.sources["context_length"]["source"] == "config"
    assert ok.values["agentic"]["terminal_bench_attempts"] == 1
    assert ok.sources["agentic"]["terminal_bench_attempts"]["source"] == "default"

    with pytest.raises(MissingSamplingError, match="thinking_off"):
        resolve_eval_profile(model=model_dir, profile=partial_file, thinking_mode="off")

    # Non-temperature sampling field alone (without temperature) is still refused.
    with pytest.raises(MissingSamplingError, match="temperature"):
        resolve_eval_profile(model=model_dir, thinking_mode="on", explicit_sampling={"top_k": 20})

    # Explicit greedy temperature=0.0 succeeds.
    greedy = resolve_eval_profile(model=model_dir, thinking_mode="off", explicit_sampling={"temperature": 0.0})
    assert greedy.values["sampling"] == {"temperature": 0.0}
    assert greedy.sources["sampling"]["temperature"]["source"] == "explicit"


# ---------------------------------------------------------------------------
# 6. `ablator capability` integration + `compare()` + `report.py` POOL_FIELDS
# ---------------------------------------------------------------------------


def _make_capability_run(tmp_path: Path, *, model: str = QWEN36_MODEL, revision: str = REV_A) -> tuple[Path, Path]:
    run_dir = tmp_path / "run"
    m = init_manifest(run_dir, model=model, config="edit", seed=0)
    update(m, provenance={"source": model, "revision": revision})
    manifest_mod.write(run_dir, m)
    artifacts = run_dir / "artifacts"
    artifacts.mkdir(parents=True, exist_ok=True)
    (artifacts / "config.json").write_text(
        json.dumps({"model_type": "qwen3_6", "max_position_embeddings": 262144, "torch_dtype": "bfloat16"}),
        encoding="utf-8",
    )
    (artifacts / "model.safetensors").write_bytes(b"weights")
    sizes = {p.name: p.stat().st_size for p in sorted(artifacts.iterdir()) if p.is_file()}
    hashes = artifact_hashes(artifacts)
    # Record a prior edit + save event to verify --thinking-mode works on an edited run dir without #620 conflict.
    append_event(run_dir, m, "edit", status="ok", alpha=1.0)
    append_event(
        run_dir, m, "save", status="ok",
        path=str(artifacts), sizes=sizes, hashes=hashes,
        model=model, resolved_revision=revision,
    )
    return run_dir, artifacts


def test_capability_cli_uses_eval_profile_and_records_provenance(tmp_path, monkeypatch):
    _populate_hub_cache(
        tmp_path,
        monkeypatch,
        model=QWEN36_MODEL,
        revision=REV_A,
        config={"max_position_embeddings": 262144},
        generation_config={"eos_token_id": [151645, 151643]},
    )
    run_dir, _ = _make_capability_run(tmp_path, model=QWEN36_MODEL, revision=REV_A)
    calls: list[dict] = []

    def fake_run_lm_eval(model_path, out_dir, **kw):
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        calls.append({"model_path": model_path, "out_dir": str(out_dir), **kw})
        res = {
            "lm_eval_version": "0.4.13",
            "tasks": kw.get("tasks"),
            "model": model_path,
            "scores": {"gsm8k": {"exact_match,strict-match": 0.8}},
            "chat_template_kwargs": kw.get("chat_template_kwargs"),
            "eval_profile": kw.get("eval_profile"),
        }
        return res

    monkeypatch.setattr(cap_mod, "run_lm_eval", fake_run_lm_eval)

    rc = cli.main([
        "capability",
        "--model", QWEN36_MODEL,
        "--run-dir", str(run_dir),
        "--tasks", "gsm8k",
        "--eval-profile", str(QWEN36_PRESET),
        "--thinking-mode", "off",
        "--gen-kwargs", "temperature=0.5 presence_penalty=0",
    ])
    assert rc == 0
    assert len(calls) == 2
    for call in calls:
        assert call["chat_template_kwargs"] == {"enable_thinking": False}
        assert "max_length=262144" in str(call["model_args"])
        assert call["extra_args"][0] == "--gen_kwargs"
        parsed_gen = json.loads(call["extra_args"][1])
        assert parsed_gen["max_new_tokens"] == 32768
        assert parsed_gen["temperature"] == 0.5
        assert parsed_gen["top_p"] == 0.8
        assert parsed_gen["top_k"] == 20
        assert parsed_gen["do_sample"] is True
        # No-op presence_penalty=0.0 is omitted for HF so transformers.generate() does not reject it.
        assert "presence_penalty" not in parsed_gen
        assert parsed_gen["eos_token_id"] == [151645, 151643]
        assert call["eval_profile"]["thinking_mode"] == "off"

    cap_json = json.loads((run_dir / "eval" / "capability" / "capability.json").read_text(encoding="utf-8"))
    prof = cap_json["eval_profile"]
    assert prof["thinking_mode"] == "off"
    assert prof["values"]["max_new_tokens"] == 32768
    assert prof["values"]["sampling"]["temperature"] == 0.5
    assert prof["values"]["sampling"]["presence_penalty"] == 0.0
    assert prof["values"]["sampling"]["top_p"] == 0.8
    assert prof["values"]["thinking_toggle"] == {"enable_thinking": False}
    assert prof["values"]["eos_tokens"] == [151645, 151643]
    assert prof["sources"]["sampling"]["temperature"]["source"] == "explicit"
    assert prof["sources"]["sampling"]["presence_penalty"]["source"] == "explicit"
    assert prof["sources"]["sampling"]["top_p"]["source"] == "file"
    assert prof["sources"]["eos_tokens"]["source"] == "config"

    event = manifest_mod.load(run_dir)["events"][-1]
    assert event["event"] == "capability"
    assert event["details"]["eval_profile"] == prof


def test_capability_cli_refuses_missing_sampling_before_launching_lm_eval(tmp_path, monkeypatch, capsys):
    run_dir, _ = _make_capability_run(tmp_path, model="Org/Unknown-Small", revision=REV_A)
    monkeypatch.setattr(cap_mod, "run_lm_eval", lambda *a, **k: pytest.fail("run_lm_eval must not run"))

    rc = cli.main([
        "capability",
        "--model", "Org/Unknown-Small",
        "--run-dir", str(run_dir),
        "--tasks", "gsm8k",
        "--thinking-mode", "on",
    ])
    assert rc == 2
    assert "--eval-profile" in capsys.readouterr().err


def test_capability_compare_refuses_mismatched_eval_profile_and_allows_matching_canonical():
    p_on = resolve_eval_profile(model=QWEN36_MODEL, thinking_mode="on").to_record()
    p_off = resolve_eval_profile(model=QWEN36_MODEL, thinking_mode="off").to_record()
    # Edited arm points at a different local path/config_dir but identical canonical evaluation values.
    p_on_edited = dict(p_on, model="/tmp/run/artifacts", config_dir="/tmp/run/artifacts")

    base = {"tasks": ["gsm8k"], "scores": {"gsm8k": {"acc,none": 0.5}}, "eval_profile": p_on}
    edited_same = {"tasks": ["gsm8k"], "scores": {"gsm8k": {"acc,none": 0.6}}, "eval_profile": p_on_edited}
    edited_diff_mode = {"tasks": ["gsm8k"], "scores": {"gsm8k": {"acc,none": 0.6}}, "eval_profile": p_off}
    edited_none = {"tasks": ["gsm8k"], "scores": {"gsm8k": {"acc,none": 0.6}}}

    comp = cap_mod.compare(base, edited_same)
    assert comp["deltas"]["gsm8k"]["delta_pp"] == pytest.approx(10.0)

    with pytest.raises(ValueError, match="different eval_profile"):
        cap_mod.compare(base, edited_diff_mode)
    with pytest.raises(ValueError, match="different eval_profile"):
        cap_mod.compare(base, edited_none)

    # harness_settings carries canonical eval_profile.
    settings = cap_mod.harness_settings({"model_source": "hf", "config": {}, "eval_profile": p_on})
    assert settings["eval_profile"] == canonical_eval_profile(p_on)


def test_report_pool_fields_separates_mismatched_eval_profile():
    assert "eval_profile" in report_mod.POOL_FIELDS
    p_on = resolve_eval_profile(model=QWEN36_MODEL, thinking_mode="on").to_record()
    p_off = resolve_eval_profile(model=QWEN36_MODEL, thinking_mode="off").to_record()
    c_on = report_mod.seed_conditions({"model": QWEN36_MODEL, "config": "cfg", "seed": 0, "eval_profile": p_on}, {})
    c_off = report_mod.seed_conditions({"model": QWEN36_MODEL, "config": "cfg", "seed": 1, "eval_profile": p_off}, {})
    c_none = report_mod.seed_conditions({"model": QWEN36_MODEL, "config": "cfg", "seed": 2}, {})
    assert "eval_profile" in report_mod._pool_differs(c_on, c_off)
    assert "eval_profile" in report_mod._pool_differs(c_on, c_none)
    assert "eval_profile" not in report_mod._pool_differs(c_on, dict(c_on))


# ---------------------------------------------------------------------------
# 7. `ablator agentic` integration (evalscope & harbor) + `publish.py` pairing
# ---------------------------------------------------------------------------


def _make_agentic_config_root(tmp_path: Path) -> Path:
    root = tmp_path / "configs"
    (root / "eval").mkdir(parents=True, exist_ok=True)
    (root / "eval" / "default.yaml").write_text(
        yaml.safe_dump({
            "capability": {
                "gen_kwargs": "max_new_tokens=1024",
                "expert_reasoning": {"enabled": True, "harness": "evalscope", "benchmark": "gpqa_diamond"},
                "agent_environment": {
                    "enabled": True,
                    "harness": "harbor",
                    "benchmark": "terminal_bench",
                    "agent": "terminus-2",
                    "environment": "docker",
                    "trials_per_task": 5,
                    "n_concurrent_trials": 4,
                },
            }
        }),
        encoding="utf-8",
    )
    return root


def test_agentic_evalscope_uses_eval_profile_and_records_provenance(tmp_path, monkeypatch):
    _populate_hub_cache(
        tmp_path,
        monkeypatch,
        model=QWEN36_MODEL,
        revision=REV_A,
        config={"max_position_embeddings": 262144},
        generation_config={"eos_token_id": [151645, 151643]},
    )
    cfg_root = _make_agentic_config_root(tmp_path)
    run_dir = tmp_path / "run"
    init_manifest(run_dir, model=QWEN36_MODEL, config="agentic")

    seen_cmds: list[list[str]] = []

    def fake_run(cmd, **kw):
        seen_cmds.append(list(cmd))
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.setattr(
        cli,
        "live_server_model_entries",
        lambda _ep: [{"id": QWEN36_MODEL, "max_model_len": 262144}],
    )
    monkeypatch.setattr(cli, "live_server_props", lambda _ep: None)

    rc = cli.main([
        "agentic",
        "--model", QWEN36_MODEL,
        "--revision", REV_A,
        "--run-dir", str(run_dir),
        "--config-root", str(cfg_root),
        "--runner", "evalscope",
        "--tasks", "gpqa_diamond",
        "--eval-profile", "qwen3.6-35b-a3b",
        "--thinking-mode", "off",
    ])
    assert rc == 0
    cmd = seen_cmds[0]
    gen_cfg = json.loads(cmd[cmd.index("--generation-config") + 1])
    assert gen_cfg["max_tokens"] == 32768
    assert gen_cfg["temperature"] == 0.7
    assert gen_cfg["top_p"] == 0.8
    assert gen_cfg["top_k"] == 20
    assert gen_cfg["min_p"] == 0.0
    assert gen_cfg["presence_penalty"] == 1.5
    assert gen_cfg["repetition_penalty"] == 1.0
    assert gen_cfg["extra_body"]["chat_template_kwargs"] == {"enable_thinking": False}
    assert gen_cfg["extra_body"]["stop_token_ids"] == [151645, 151643]

    event = manifest_mod.load(run_dir)["events"][-1]
    assert event["status"] == "ok"
    assert event["details"]["max_context"] == 262144
    assert event["details"]["chat_template_kwargs"] == {"enable_thinking": False}
    prof = event["details"]["eval_profile"]
    assert prof["thinking_mode"] == "off"
    assert prof["sources"]["context_length"]["source"] == "preset"
    assert prof["sources"]["eos_tokens"]["source"] == "config"

    rec = json.loads((run_dir / "agentic" / "agentic_evalscope.json").read_text(encoding="utf-8"))
    assert rec["eval_profile"] == prof


def test_agentic_harbor_uses_terminal_bench_attempts_and_edited_matches_preset(tmp_path, monkeypatch):
    cfg_root = _make_agentic_config_root(tmp_path)
    run_dir, artifacts = _make_capability_run(tmp_path, model=QWEN36_MODEL, revision=REV_A)
    seen_cmds: list[list[str]] = []

    def fake_run(cmd, **kw):
        seen_cmds.append(list(cmd))
        out = Path(cmd[cmd.index("--jobs-dir") + 1])
        k = int(cmd[cmd.index("-k") + 1])
        job = out / "2026-12-01__12-00-00"
        job.mkdir(parents=True, exist_ok=True)
        (job / "config.json").write_text(
            json.dumps({
                "job_name": "2026-12-01__12-00-00",
                "n_samples": k,
                "n_concurrent_trials": 4,
                "agents": [{
                    "name": "terminus-2",
                    "model_name": str(artifacts),
                    "model_api_format": "openai_chat_completions",
                    "base_url": "http://127.0.0.1:8000/v1",
                    "kwargs": {},
                }],
                "environment": {"type": "docker"},
                "datasets": [{"name": "terminal-bench/terminal-bench-2-1", "version": "2.1"}],
            }),
            encoding="utf-8",
        )
        (job / "result.json").write_text(json.dumps({"schema_version": 1, "n_total_trials": k, "stats": {}}), encoding="utf-8")
        for i in range(k):
            tname = f"task-a__{i:07d}"
            tdir = job / tname
            (tdir / "agent").mkdir(parents=True, exist_ok=True)
            (tdir / "result.json").write_text(
                json.dumps({
                    "task_name": "task-a",
                    "trial_name": tname,
                    "agent_info": {"name": "terminus-2", "version": "2.1.0"},
                    "verifier_result": {"rewards": {"reward": 1}},
                    "reward_valid": True,
                }),
                encoding="utf-8",
            )
            (tdir / "agent" / "trajectory.json").write_text(json.dumps({"session_id": tname, "steps": []}), encoding="utf-8")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)

    # Create a verified vLLM server record produced by `ablator serve --eval-profile auto --thinking-mode on`
    # so Harbor's request-level sampling / thinking_toggle / max_new_tokens are genuinely enforced server-side.
    srv_plan = serve_mod.build_plan(
        run_dir,
        "edited",
        require_vllm=False,
        eval_profile="auto",
        thinking_mode="on",
    )
    srv_rec = srv_plan.record()
    srv_rec["process"] = {"pid": 4242, "start_ticks": 777}
    srv_rec_file = tmp_path / "vllm_edited_on.json"
    srv_rec_file.write_text(json.dumps(srv_rec), encoding="utf-8")
    monkeypatch.setattr(cli, "process_started_at", lambda pid: 777 if pid == 4242 else None)
    monkeypatch.setattr(cli, "process_owns_endpoint", lambda pid, ep: pid == 4242)
    monkeypatch.setattr(
        cli,
        "live_server_model_entries",
        lambda _ep: [{"id": str(artifacts), "root": str(artifacts), "max_model_len": 262144}],
    )

    # Edited side points at local artifacts dir; preset still auto-matches via manifest["model"]!
    rc = cli.main([
        "agentic",
        "--model", str(artifacts),
        "--side", "edited",
        "--run-dir", str(run_dir),
        "--config-root", str(cfg_root),
        "--runner", "harbor",
        "--server-record", str(srv_rec_file),
        "--thinking-mode", "on",
    ])
    assert rc == 0
    cmd = seen_cmds[0]
    assert cmd[cmd.index("-k") + 1] == "1"
    event = manifest_mod.load(run_dir)["events"][-1]
    assert event["details"]["trials_per_task"] == 1
    assert event["details"]["max_context"] == 262144
    assert event["details"]["gen_kwargs_read_as"] == "enforced by recorded server defaults from eval_profile"
    assert event["details"]["eval_profile"]["sources"]["agentic"]["terminal_bench_attempts"]["source"] == "preset"

    # Explicit --trials-per-task overrides preset's 1.
    rc2 = cli.main([
        "agentic",
        "--model", str(artifacts),
        "--side", "edited",
        "--run-dir", str(run_dir),
        "--config-root", str(cfg_root),
        "--runner", "harbor",
        "--server-record", str(srv_rec_file),
        "--thinking-mode", "on",
        "--trials-per-task", "3",
    ])
    assert rc2 == 0
    assert seen_cmds[1][seen_cmds[1].index("-k") + 1] == "3"
    event2 = manifest_mod.load(run_dir)["events"][-1]
    assert event2["details"]["eval_profile"]["sources"]["agentic"]["terminal_bench_attempts"]["source"] == "explicit"


def test_agentic_refuses_missing_sampling_and_records_error_event(tmp_path, monkeypatch):
    cfg_root = _make_agentic_config_root(tmp_path)
    run_dir = tmp_path / "run"
    init_manifest(run_dir, model="Org/Unknown-Model", config="agentic")
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: pytest.fail("harness must not launch"))

    rc = cli.main([
        "agentic",
        "--model", "Org/Unknown-Model",
        "--run-dir", str(run_dir),
        "--config-root", str(cfg_root),
        "--runner", "evalscope",
        "--tasks", "gpqa_diamond",
        "--thinking-mode", "on",
    ])
    assert rc == 1
    event = manifest_mod.load(run_dir)["events"][-1]
    assert event["event"] == "agentic" and event["status"] == "error"
    assert "--eval-profile" in event["details"]["error"]


def test_publish_agentic_evidence_refuses_mismatched_eval_profile(tmp_path):
    run_dir, artifacts = _make_capability_run(tmp_path, model=QWEN36_MODEL, revision=REV_A)
    manifest = manifest_mod.load(run_dir)
    p_on = resolve_eval_profile(model=QWEN36_MODEL, thinking_mode="on").to_record()
    p_off = resolve_eval_profile(model=QWEN36_MODEL, thinking_mode="off").to_record()

    def _add_side(side: str, rec_id: str, prof: dict):
        model_arg = QWEN36_MODEL if side == "base" else str(artifacts)
        rec_rel = f"agentic/{side}/records/agentic_evalscope.{rec_id}.json"
        rec_path = run_dir / rec_rel
        rec_path.parent.mkdir(parents=True, exist_ok=True)
        rec_path.write_text(
            json.dumps({
                "record_id": rec_id,
                "side": side,
                "eval_profile": prof,
                "scores": {"gpqa_diamond": {"metrics": [{"name": "acc", "score": 0.7, "num": 10}]}},
            }),
            encoding="utf-8",
        )
        append_event(
            run_dir,
            manifest,
            "agentic",
            status="ok",
            record_id=rec_id,
            record_file=rec_rel,
            runner="evalscope",
            harness="evalscope",
            harness_version="1.0.0",
            side=side,
            model=model_arg,
            model_path=str(artifacts) if side == "edited" else None,
            tasks=["gpqa_diamond"],
            server={"model_id": model_arg, "args": ["--revision", REV_A] if side == "base" else []},
            eval_profile=prof,
        )

    # Mismatched thinking_on vs thinking_off -> refused.
    _add_side("base", "base1", p_on)
    _add_side("edited", "edit1", p_off)
    ev_mismatch = publish.agentic_evidence(run_dir, manifest, QWEN36_MODEL, REV_A)
    assert ev_mismatch["rows"] == []
    assert "eval_profile" in ev_mismatch["read_as"]["evalscope"]

    # Matching canonical eval_profile (despite different model/config_dir paths) -> shown!
    p_on_edited = dict(p_on, model=str(artifacts), config_dir=str(artifacts))
    _add_side("edited", "edit2", p_on_edited)
    ev_match = publish.agentic_evidence(run_dir, manifest, QWEN36_MODEL, REV_A)
    assert len(ev_match["rows"]) == 1
    assert ev_match["read_as"]["evalscope"] == "shown"


# ---------------------------------------------------------------------------
# 8. `ablator serve` (vLLM) integration & `read_server_record`
# ---------------------------------------------------------------------------


def test_serve_vllm_uses_eval_profile_for_max_model_len_and_metadata(tmp_path, monkeypatch, capsys):
    _populate_hub_cache(
        tmp_path,
        monkeypatch,
        model=QWEN36_MODEL,
        revision=REV_A,
        config={"model_type": "qwen3_6", "torch_dtype": "bfloat16", "max_position_embeddings": 262144},
        generation_config={"eos_token_id": [151645, 151643]},
    )
    run_dir, _ = _make_capability_run(tmp_path, model=QWEN36_MODEL, revision=REV_A)

    # Default --max-model-len from profile preset, sampling_modes metadata recorded.
    plan = serve_mod.build_plan(
        run_dir,
        "base",
        require_vllm=False,
        eval_profile="qwen3.6-35b-a3b",
    )
    assert "--max-model-len" in plan.server_args
    assert plan.server_args[plan.server_args.index("--max-model-len") + 1] == "262144"
    rec = plan.record()
    assert rec["eval_profile"]["values"]["context_length"] == 262144
    assert rec["eval_profile"]["sources"]["context_length"]["source"] == "preset"
    assert rec["eval_profile"]["values"]["eos_tokens"] == [151645, 151643]
    assert rec["eval_profile"]["sources"]["eos_tokens"]["source"] == "config"
    assert rec["eval_profile"]["values"]["sampling_modes"]["thinking_on"]["temperature"] == 1.0
    assert rec["eval_profile"]["values"]["sampling_modes"]["thinking_off"]["temperature"] == 0.7

    # Explicit --max-model-len overrides preset without duplication.
    plan_override = serve_mod.build_plan(
        run_dir,
        "edited",
        extra_args=["--max-model-len", "32768"],
        require_vllm=False,
        eval_profile="auto",
        thinking_mode="on",
    )
    assert plan_override.server_args.count("--max-model-len") == 1
    assert plan_override.server_args[plan_override.server_args.index("--max-model-len") + 1] == "32768"
    rec_ov = plan_override.record()
    assert rec_ov["eval_profile"]["values"]["context_length"] == 32768
    assert rec_ov["eval_profile"]["sources"]["context_length"]["source"] == "explicit"
    assert rec_ov["eval_profile"]["values"]["sampling"]["temperature"] == 1.0
    assert rec_ov["eval_profile"]["sources"]["sampling"]["temperature"]["source"] == "preset"

    # CLI dry-run prints record with eval_profile.
    rc = cli.main([
        "serve",
        "--run-dir", str(run_dir),
        "--side", "base",
        "--eval-profile", str(QWEN36_PRESET),
        "--thinking-mode", "off",
        "--dry-run",
    ])
    assert rc == 0
    out = capsys.readouterr().out
    assert "--max-model-len 262144" in out
    rec_line = next(line for line in out.splitlines() if line.startswith("record: "))
    parsed_rec = json.loads(rec_line[len("record: "):])
    assert parsed_rec["eval_profile"]["thinking_mode"] == "off"
    assert parsed_rec["eval_profile"]["values"]["sampling"]["temperature"] == 0.7

    # read_server_record preserves eval_profile.
    rec_file = tmp_path / "vllm_server.json"
    rec_file.write_text(json.dumps(parsed_rec), encoding="utf-8")
    loaded_rec = cli.read_server_record(str(rec_file))
    assert loaded_rec["eval_profile"] == parsed_rec["eval_profile"]


def test_serve_vllm_refuses_missing_sampling_for_unknown_model(tmp_path, capsys):
    run_dir, _ = _make_capability_run(tmp_path, model="Org/Unknown-Model", revision=REV_A)
    rc = cli.main([
        "serve",
        "--run-dir", str(run_dir),
        "--side", "base",
        "--thinking-mode", "on",
        "--dry-run",
    ])
    assert rc == 1
    assert "--eval-profile" in capsys.readouterr().err


def test_run_lm_eval_command_and_normalized_json_carry_eval_profile(tmp_path, monkeypatch):
    launched: list[list[str]] = []

    def fake_run(cmd, **_kw):
        launched.append(list(cmd))
        out_path = Path(cmd[cmd.index("--output_path") + 1])
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps({
                "results": {"gsm8k": {"exact_match,strict-match": 0.75}},
                "configs": {"gsm8k": {"generation_kwargs": {"max_gen_toks": 32768, "temperature": 0.7}}},
            }),
            encoding="utf-8",
        )
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(cap_mod, "_lm_eval_version", lambda: "0.4.13")
    monkeypatch.setattr(subprocess, "run", fake_run)

    resolved = resolve_eval_profile(model=QWEN36_MODEL, thinking_mode="off")
    gen_str = resolved.lm_eval_gen_kwargs(backend="vllm")
    out_dir = tmp_path / "lm_eval_out"
    res = cap_mod.run_lm_eval(
        QWEN36_MODEL,
        out_dir,
        tasks=["gsm8k"],
        model_backend="vllm",
        extra_args=["--gen_kwargs", *gen_str.split()],
        chat_template_kwargs=resolved.values["thinking_toggle"],
        eval_profile=resolved.to_record(),
    )
    assert len(launched) == 1
    cmd = launched[0]
    assert "--apply_chat_template" in cmd
    model_args = json.loads(cmd[cmd.index("--model_args") + 1])
    assert model_args["chat_template_args"] == {"enable_thinking": False}
    assert model_args["enable_thinking"] is False
    assert model_args["max_model_len"] == 262144
    assert "max_length" not in model_args
    g_start = cmd.index("--gen_kwargs") + 1
    g_tokens = cmd[g_start:g_start + 8]
    assert "max_gen_toks=32768" in g_tokens
    assert "temperature=0.7" in g_tokens
    assert "top_p=0.8" in g_tokens
    assert "presence_penalty=1.5" in g_tokens
    assert "do_sample=True" in g_tokens
    assert res["eval_profile"]["thinking_mode"] == "off"
    disk_norm = json.loads((out_dir / "normalized.json").read_text(encoding="utf-8"))
    assert disk_norm["eval_profile"] == resolved.to_record()


def test_capability_without_thinking_mode_does_not_guess_sampling(tmp_path, monkeypatch):
    run_dir, _ = _make_capability_run(tmp_path, model=QWEN36_MODEL, revision=REV_A)
    seen: list[dict] = []

    def fake_run_lm_eval(model_path, out_dir, **kw):
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        seen.append(kw)
        return {
            "lm_eval_version": "0.4.13",
            "tasks": kw.get("tasks"),
            "model": model_path,
            "scores": {"gsm8k": {"exact_match,strict-match": 0.5}},
            "eval_profile": kw.get("eval_profile"),
        }

    monkeypatch.setattr(cap_mod, "run_lm_eval", fake_run_lm_eval)
    rc = cli.main([
        "capability",
        "--model", QWEN36_MODEL,
        "--run-dir", str(run_dir),
        "--tasks", "gsm8k",
        "--eval-profile", "qwen3.6-35b-a3b",
    ])
    assert rc == 0
    assert seen[0]["extra_args"] == ["--gen_kwargs", "max_new_tokens=32768"]
    assert seen[0]["chat_template_kwargs"] is None
    assert seen[0]["eval_profile"]["thinking_mode"] is None
    assert seen[0]["eval_profile"]["values"]["sampling"] is None


def test_publish_agentic_refuses_mismatched_server_record_eval_profile(tmp_path):
    run_dir, artifacts = _make_capability_run(tmp_path, model=QWEN36_MODEL, revision=REV_A)
    manifest = manifest_mod.load(run_dir)
    p_on = resolve_eval_profile(model=QWEN36_MODEL, thinking_mode="on").to_record()
    p_off = resolve_eval_profile(model=QWEN36_MODEL, thinking_mode="off").to_record()

    for side, rec_id, srv_prof in (("base", "b1", p_on), ("edited", "e1", p_off)):
        model_arg = QWEN36_MODEL if side == "base" else str(artifacts)
        rec_rel = f"agentic/{side}/records/agentic_evalscope.{rec_id}.json"
        rec_path = run_dir / rec_rel
        rec_path.parent.mkdir(parents=True, exist_ok=True)
        rec_path.write_text(
            json.dumps({
                "record_id": rec_id,
                "side": side,
                "scores": {"gpqa_diamond": {"metrics": [{"name": "acc", "score": 0.7, "num": 10}]}},
            }),
            encoding="utf-8",
        )
        source = (
            {"repo": QWEN36_MODEL, "revision": REV_A}
            if side == "base"
            else {"repo": str(artifacts), "revision": publish.saved_digest(manifest)}
        )
        append_event(
            run_dir,
            manifest,
            "agentic",
            status="ok",
            record_id=rec_id,
            record_file=rec_rel,
            runner="evalscope",
            harness="evalscope",
            harness_version="1.0.0",
            side=side,
            model=model_arg,
            model_path=str(artifacts) if side == "edited" else None,
            tasks=["gpqa_diamond"],
            server={
                "model_id": model_arg,
                "args": ["--dtype", "bfloat16", "--max-model-len", "262144"],
                "engine": {
                    "engine": "vllm",
                    "version": "0.10.0",
                    "commit": None,
                    "gpu_archs": None,
                    "source": source,
                    "eval_profile": srv_prof,
                },
            },
        )
    ev = publish.agentic_evidence(run_dir, manifest, QWEN36_MODEL, REV_A)
    assert ev["rows"] == []
    assert "eval_profile" in ev["read_as"]["evalscope"]


def test_harbor_resume_refuses_mismatched_eval_profile(tmp_path, monkeypatch):
    cfg_root = _make_agentic_config_root(tmp_path)
    run_dir, _ = _make_capability_run(tmp_path, model=QWEN36_MODEL, revision=REV_A)
    job_stamp = "2026-12-01__12-00-00"
    harbor_dir = run_dir / "agentic" / "harbor"
    job = harbor_dir / job_stamp
    job.mkdir(parents=True, exist_ok=True)
    (job / "config.json").write_text(
        json.dumps({
            "job_name": job_stamp,
            "n_samples": 1,
            "n_concurrent_trials": 4,
            "agents": [{
                "name": "terminus-2",
                "model_name": QWEN36_MODEL,
                "model_api_format": "openai_chat_completions",
                "base_url": "http://127.0.0.1:8000/v1",
                "kwargs": {},
            }],
            "environment": {"type": "docker"},
            "datasets": [{"name": "terminal-bench/terminal-bench-2-1", "version": "2.1"}],
        }),
        encoding="utf-8",
    )
    srv_plan_off = serve_mod.build_plan(
        run_dir,
        "base",
        require_vllm=False,
        eval_profile="qwen3.6-35b-a3b",
        thinking_mode="off",
    )
    srv_rec_off = srv_plan_off.record()
    srv_rec_off["process"] = {"pid": 4242, "start_ticks": 777}
    srv_file_off = tmp_path / "srv_off.json"
    srv_file_off.write_text(json.dumps(srv_rec_off), encoding="utf-8")
    monkeypatch.setattr(cli, "process_started_at", lambda pid: 777 if pid == 4242 else None)
    monkeypatch.setattr(cli, "process_owns_endpoint", lambda pid, ep: pid == 4242)
    monkeypatch.setattr(
        cli,
        "live_server_model_entries",
        lambda _ep: [{"id": QWEN36_MODEL, "root": QWEN36_MODEL, "max_model_len": 262144}],
    )

    p_on = resolve_eval_profile(model=QWEN36_MODEL, thinking_mode="on").to_record()
    server_rec = {
        "model_id": QWEN36_MODEL,
        "args": srv_plan_off.server_args,
        "engine": cli.read_server_record(str(srv_file_off)),
        "model": QWEN36_MODEL,
        "revision": None,
        "model_path": None,
    }
    cap_mod.harbor_session_start(
        harbor_dir,
        kind="run",
        job_name=job_stamp,
        server=server_rec,
        harness_args=[],
        harness_version={"version": "0.28.0"},
        conditions=cap_mod.harbor_call_conditions(
            "http://127.0.0.1:8000/v1",
            QWEN36_MODEL,
            {"name": "terminus-2"},
            {"type": "docker"},
            1,
            4,
            None,
            eval_profile=p_on,
        ),
    )
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: pytest.fail("harbor resume must not run on profile mismatch"))
    rc = cli.main([
        "agentic",
        "--model", QWEN36_MODEL,
        "--run-dir", str(run_dir),
        "--config-root", str(cfg_root),
        "--runner", "harbor",
        "--server-record", str(srv_file_off),
        "--resume",
        "--thinking-mode", "off",
    ])
    assert rc == 1
    event = manifest_mod.load(run_dir)["events"][-1]
    assert event["status"] == "error"
    assert "eval_profile" in event["details"]["error"] and "other conditions" in event["details"]["error"]


# ---------------------------------------------------------------------------
# 9. Regression tests for Codex review findings (EOS enforcement, fallback
#    field-by-field merge, and multi-task agentic gen_conflict preservation)
# ---------------------------------------------------------------------------


def test_custom_eos_tokens_enforced_by_backend_or_refused(tmp_path, monkeypatch):
    # Profile with custom int + string EOS tokens that do not match local config.
    custom_eos_file = tmp_path / "custom_eos.yaml"
    custom_eos_file.write_text(
        yaml.safe_dump({
            "context_length": 32768,
            "max_new_tokens": 4096,
            "sampling": {"thinking_on": {"temperature": 0.6, "top_p": 0.95}},
            "eos_tokens": [151645, 999999, "<|im_end|>"],
        }),
        encoding="utf-8",
    )
    model_dir = _write_local_model(
        tmp_path / "model",
        config={"max_position_embeddings": 32768, "torch_dtype": "bfloat16"},
        generation_config={"eos_token_id": [151645]},
    )
    resolved = resolve_eval_profile(model=model_dir, profile=custom_eos_file, thinking_mode="on")
    assert resolved.has_custom_eos_tokens() is True

    # HF lm-eval backend receives eos_token_id + until.
    hf_gen = json.loads(resolved.lm_eval_gen_kwargs(backend="hf"))
    assert hf_gen["eos_token_id"] == [151645, 999999]
    assert hf_gen["until"] == ["<|im_end|>"]

    # vLLM lm-eval backend receives stop_token_ids + until.
    vllm_gen = json.loads(resolved.lm_eval_gen_kwargs(backend="vllm"))
    assert vllm_gen["stop_token_ids"] == [151645, 999999]
    assert vllm_gen["until"] == ["<|im_end|>"]
    assert "eos_token_id" not in vllm_gen

    # API lm-eval backend refuses unenforced custom integer EOS tokens.
    with pytest.raises(ValueError, match="cannot enforce custom integer"):
        resolved.lm_eval_gen_kwargs(backend="openai-chat-completions")

    # evalscope receives stop + extra_body.stop_token_ids for vLLM / generic servers,
    # and refuses custom integer EOS tokens when targeting a llama.cpp server.
    es_gen = json.loads(resolved.evalscope_gen_kwargs(server_engine="vllm"))
    assert es_gen["stop"] == ["<|im_end|>"]
    assert es_gen["extra_body"]["stop_token_ids"] == [151645, 999999]
    with pytest.raises(ValueError, match="llama.cpp"):
        resolved.evalscope_gen_kwargs(server_engine="llama.cpp")

    # ablator serve (vLLM) refuses custom EOS tokens that differ from the checkpoint config.
    run_dir, _ = _make_capability_run(tmp_path, model=str(model_dir), revision="local")
    with pytest.raises(ValueError, match="cannot enforce custom eval_profile eos_tokens"):
        serve_mod.build_plan(run_dir, "base", require_vllm=False, eval_profile=custom_eos_file)

    # Harbor refuses custom EOS tokens that differ from the checkpoint config.
    cfg_root = _make_agentic_config_root(tmp_path)
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: pytest.fail("harbor must not launch"))
    rc = cli.main([
        "agentic",
        "--model", str(model_dir),
        "--run-dir", str(run_dir),
        "--config-root", str(cfg_root),
        "--runner", "harbor",
        "--eval-profile", str(custom_eos_file),
        "--thinking-mode", "on",
    ])
    assert rc == 1
    event = manifest_mod.load(run_dir)["events"][-1]
    assert event["status"] == "error"
    assert "cannot enforce custom eval_profile eos_tokens" in event["details"]["error"]

    # When profile eos_tokens matches local generation_config.json, serve & harbor accept it!
    matching_eos_file = tmp_path / "matching_eos.yaml"
    matching_eos_file.write_text(
        yaml.safe_dump({
            "context_length": 32768,
            "max_new_tokens": 4096,
            "sampling": {"thinking_on": {"temperature": 0.6}},
            "eos_tokens": [151645],
        }),
        encoding="utf-8",
    )
    resolved_match = resolve_eval_profile(model=model_dir, profile=matching_eos_file, thinking_mode="on")
    assert resolved_match.has_custom_eos_tokens() is False
    plan = serve_mod.build_plan(run_dir, "base", require_vllm=False, eval_profile=matching_eos_file)
    assert plan.record()["eval_profile"]["values"]["eos_tokens"] == [151645]


def test_fallback_gen_kwargs_preserved_field_by_field_under_eval_profile(tmp_path):
    profile_file = tmp_path / "cap_only.yaml"
    profile_file.write_text(yaml.safe_dump({"max_new_tokens": 32768}), encoding="utf-8")

    # Profile sets max_new_tokens only (no thinking_mode): fallback non-cap settings & sampling must survive!
    resolved_no_mode = resolve_eval_profile(model="Org/Custom", profile=profile_file)
    lm_fb = json.dumps({"max_new_tokens": 1024, "temperature": 0.3, "seed": 42, "until": ["END"]})
    merged_lm = json.loads(resolved_no_mode.lm_eval_gen_kwargs(fallback_gen_kwargs=lm_fb))
    assert merged_lm == {"max_new_tokens": 32768, "temperature": 0.3, "do_sample": True, "seed": 42, "until": ["END"]}

    es_fb = json.dumps({"max_tokens": 1024, "temperature": 0.3, "stop": ["END"]})
    merged_es = json.loads(resolved_no_mode.evalscope_gen_kwargs(fallback_gen_kwargs=es_fb))
    assert merged_es == {"max_tokens": 32768, "temperature": 0.3, "stop": ["END"]}

    # With thinking_mode="off" on Qwen3.6, vLLM backend overrides cap & sampling (including presence_penalty)
    # while preserving fallback stop/seed!
    resolved_off = resolve_eval_profile(model=QWEN36_MODEL, thinking_mode="off")
    merged_lm_off = json.loads(resolved_off.lm_eval_gen_kwargs(fallback_gen_kwargs=lm_fb, backend="vllm"))
    assert merged_lm_off["max_new_tokens"] == 32768
    assert merged_lm_off["temperature"] == 0.7
    assert merged_lm_off["presence_penalty"] == 1.5
    assert merged_lm_off["do_sample"] is True
    assert merged_lm_off["seed"] == 42
    assert merged_lm_off["until"] == ["END"]

    merged_es_off = json.loads(resolved_off.evalscope_gen_kwargs(fallback_gen_kwargs=es_fb))
    assert merged_es_off["max_tokens"] == 32768
    assert merged_es_off["temperature"] == 0.7
    assert merged_es_off["stop"] == ["END"]


def test_agentic_keeps_gen_conflict_when_profile_does_not_unify_task_configs(tmp_path, monkeypatch):
    root = tmp_path / "configs"
    (root / "eval").mkdir(parents=True, exist_ok=True)
    (root / "eval" / "default.yaml").write_text(
        yaml.safe_dump({
            "capability": {
                "gen_kwargs": "max_new_tokens=1024",
                "long_context": {
                    "enabled": True,
                    "harness": "evalscope",
                    "benchmark": "aa_lcr",
                    "judge_model": "judge-m",
                    "gen_kwargs": "max_tokens=1024 temperature=0.2",
                },
                "code_generation": {
                    "enabled": True,
                    "harness": "evalscope",
                    "benchmark": "scicode",
                    "sandbox": "docker",
                    "gen_kwargs": "max_tokens=2048 temperature=0.9",
                },
            }
        }),
        encoding="utf-8",
    )
    run_dir = tmp_path / "run"
    init_manifest(run_dir, model=QWEN36_MODEL, config="agentic")

    # Profile setting only max_new_tokens does NOT resolve the temperature=0.2 vs 0.9 conflict!
    cap_only = tmp_path / "cap_only.yaml"
    cap_only.write_text(yaml.safe_dump({"max_new_tokens": 32768}), encoding="utf-8")
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: pytest.fail("evalscope must not launch on conflict"))
    rc_conflict = cli.main([
        "agentic",
        "--model", QWEN36_MODEL,
        "--run-dir", str(run_dir),
        "--config-root", str(root),
        "--runner", "evalscope",
        "--tasks", "aa_lcr,scicode",
        "--eval-profile", str(cap_only),
    ])
    assert rc_conflict == 1
    ev = manifest_mod.load(run_dir)["events"][-1]
    assert ev["status"] == "error"
    assert "different generation configs" in ev["details"]["error"]

    # Once --thinking-mode off overrides BOTH max_tokens and temperature (unifying the effective configs),
    # the call succeeds cleanly!
    seen_cmds: list[list[str]] = []
    monkeypatch.setattr(
        subprocess, "run",
        lambda cmd, **kw: (seen_cmds.append(list(cmd)), subprocess.CompletedProcess(cmd, 0, "", ""))[1],
    )
    monkeypatch.setattr(
        cli,
        "live_server_model_entries",
        lambda _ep: [{"id": QWEN36_MODEL, "max_model_len": 262144}],
    )
    monkeypatch.setattr(cli, "live_server_props", lambda _ep: None)
    rc_ok = cli.main([
        "agentic",
        "--model", QWEN36_MODEL,
        "--run-dir", str(run_dir),
        "--config-root", str(root),
        "--runner", "evalscope",
        "--tasks", "aa_lcr,scicode",
        "--eval-profile", "qwen3.6-35b-a3b",
        "--thinking-mode", "off",
    ])
    assert rc_ok == 0
    gen_cfg = json.loads(seen_cmds[0][seen_cmds[0].index("--generation-config") + 1])
    assert gen_cfg["max_tokens"] == 32768
    assert gen_cfg["temperature"] == 0.7


# ---------------------------------------------------------------------------
# 10. Regression tests for Codex review round 2 P1 findings:
#     - HF backend rejects non-zero presence_penalty (including --backend auto fallback)
#     - ablator serve enforces --override-generation-config & --default-chat-template-kwargs
#     - Harbor/BFCL/tau2 refuse unenforced profile settings unless verified via --server-record
# ---------------------------------------------------------------------------


def test_hf_capability_rejects_nonzero_presence_penalty_and_auto_fallback(tmp_path, monkeypatch, capsys):
    run_dir, _ = _make_capability_run(tmp_path, model=QWEN36_MODEL, revision=REV_A)
    monkeypatch.setattr(cap_mod, "run_lm_eval", lambda *a, **k: pytest.fail("run_lm_eval must not launch"))

    # Direct --backend hf refuses Qwen3.6 preset's presence_penalty=1.5.
    rc_hf = cli.main([
        "capability",
        "--model", QWEN36_MODEL,
        "--run-dir", str(run_dir),
        "--tasks", "gsm8k",
        "--backend", "hf",
        "--thinking-mode", "on",
    ])
    assert rc_hf == 2
    assert "presence_penalty" in capsys.readouterr().err

    # --backend auto falling back to hf also fails fast before launching lm-eval.
    from ablator import backend as backend_mod

    monkeypatch.setattr(
        backend_mod,
        "derive_settings",
        lambda *_a, **_k: {"chosen": {"backend": "hf"}, "fallback_reason": "no vllm"},
    )
    monkeypatch.setattr(backend_mod, "harness_args", lambda _d, m, _r=None: (f"pretrained={m}", "hf"))
    rc_auto = cli.main([
        "capability",
        "--model", QWEN36_MODEL,
        "--run-dir", str(run_dir),
        "--tasks", "gsm8k",
        "--backend", "auto",
        "--thinking-mode", "on",
    ])
    assert rc_auto == 2
    assert "presence_penalty" in capsys.readouterr().err


def test_serve_vllm_enforces_override_generation_config_and_default_chat_template_kwargs(tmp_path):
    run_dir, _ = _make_capability_run(tmp_path, model=QWEN36_MODEL, revision=REV_A)
    plan = serve_mod.build_plan(
        run_dir,
        "base",
        require_vllm=False,
        eval_profile="qwen3.6-35b-a3b",
        thinking_mode="off",
    )
    assert "--override-generation-config" in plan.server_args
    ov = json.loads(plan.server_args[plan.server_args.index("--override-generation-config") + 1])
    assert ov == {
        "max_new_tokens": 32768,
        "min_p": 0.0,
        "presence_penalty": 1.5,
        "repetition_penalty": 1.0,
        "temperature": 0.7,
        "top_k": 20,
        "top_p": 0.8,
    }
    assert "--default-chat-template-kwargs" in plan.server_args
    ct = json.loads(plan.server_args[plan.server_args.index("--default-chat-template-kwargs") + 1])
    assert ct == {"enable_thinking": False}

    # Explicit --override-generation-config and --default-chat-template-kwargs override profile cleanly without dupes.
    plan_ov = serve_mod.build_plan(
        run_dir,
        "base",
        extra_args=[
            "--override-generation-config", '{"temperature": 0.5}',
            "--default-chat-template-kwargs", '{"enable_thinking": true}',
        ],
        require_vllm=False,
        eval_profile="qwen3.6-35b-a3b",
        thinking_mode="off",
    )
    assert plan_ov.server_args.count("--override-generation-config") == 1
    assert plan_ov.server_args.count("--default-chat-template-kwargs") == 1
    ov2 = json.loads(plan_ov.server_args[plan_ov.server_args.index("--override-generation-config") + 1])
    assert ov2["temperature"] == 0.5 and ov2["top_p"] == 0.8
    ct2 = json.loads(plan_ov.server_args[plan_ov.server_args.index("--default-chat-template-kwargs") + 1])
    assert ct2 == {"enable_thinking": True}
    rec_ov = plan_ov.record()
    assert rec_ov["eval_profile"]["sources"]["sampling"]["temperature"]["source"] == "explicit"
    assert rec_ov["eval_profile"]["sources"]["thinking_toggle"]["source"] == "explicit"


def test_non_evalscope_agentic_runners_refuse_unenforced_profile_without_matching_server_record(tmp_path, monkeypatch):
    cfg_root = _make_agentic_config_root(tmp_path)
    run_dir, artifacts = _make_capability_run(tmp_path, model=QWEN36_MODEL, revision=REV_A)
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: pytest.fail("harness must not run"))

    # 1. Harbor with --thinking-mode off and NO --server-record is refused.
    rc_harbor_no_srv = cli.main([
        "agentic",
        "--model", str(artifacts),
        "--run-dir", str(run_dir),
        "--config-root", str(cfg_root),
        "--runner", "harbor",
        "--thinking-mode", "off",
    ])
    assert rc_harbor_no_srv == 1
    ev1 = manifest_mod.load(run_dir)["events"][-1]
    assert ev1["status"] == "error"
    assert "--server-record" in ev1["details"]["error"]

    # 2. BFCL with --thinking-mode off and NO --server-record is refused.
    rc_bfcl_no_srv = cli.main([
        "agentic",
        "--model", QWEN36_MODEL,
        "--run-dir", str(run_dir),
        "--config-root", str(cfg_root),
        "--runner", "bfcl",
        "--thinking-mode", "off",
    ])
    assert rc_bfcl_no_srv == 1
    ev2 = manifest_mod.load(run_dir)["events"][-1]
    assert ev2["status"] == "error"
    assert "--server-record" in ev2["details"]["error"]

    # 3. Harbor with --thinking-mode off against a server started with --thinking-mode on is refused.
    srv_plan_on = serve_mod.build_plan(
        run_dir,
        "edited",
        require_vllm=False,
        eval_profile="auto",
        thinking_mode="on",
    )
    srv_rec_on = srv_plan_on.record()
    srv_rec_on["process"] = {"pid": 4242, "start_ticks": 777}
    srv_file_on = tmp_path / "srv_on.json"
    srv_file_on.write_text(json.dumps(srv_rec_on), encoding="utf-8")
    monkeypatch.setattr(cli, "process_started_at", lambda pid: 777 if pid == 4242 else None)
    monkeypatch.setattr(cli, "process_owns_endpoint", lambda pid, ep: pid == 4242)
    monkeypatch.setattr(
        cli,
        "live_server_model_entries",
        lambda _ep: [{"id": str(artifacts), "root": str(artifacts), "max_model_len": 262144}],
    )
    rc_mismatch = cli.main([
        "agentic",
        "--model", str(artifacts),
        "--side", "edited",
        "--run-dir", str(run_dir),
        "--config-root", str(cfg_root),
        "--runner", "harbor",
        "--server-record", str(srv_file_on),
        "--thinking-mode", "off",
    ])
    assert rc_mismatch == 1
    ev3 = manifest_mod.load(run_dir)["events"][-1]
    assert ev3["status"] == "error"
    assert "thinking_mode" in ev3["details"]["error"]

    # 4. Harbor with a profile naming ONLY context_length & terminal_bench_attempts (no sampling/toggle/cap)
    # does not require server-side sampling enforcement, only verified server context length!
    tb_only = tmp_path / "tb_only.yaml"
    tb_only.write_text(
        yaml.safe_dump({"context_length": 65536, "agentic": {"terminal_bench_attempts": 2}}),
        encoding="utf-8",
    )
    seen: list[list[str]] = []

    def fake_harbor(cmd, **_kw):
        seen.append(list(cmd))
        out = Path(cmd[cmd.index("--jobs-dir") + 1])
        k = int(cmd[cmd.index("-k") + 1])
        job = out / "2026-12-01__12-00-00"
        job.mkdir(parents=True, exist_ok=True)
        (job / "config.json").write_text(
            json.dumps({
                "job_name": "2026-12-01__12-00-00",
                "n_samples": k,
                "n_concurrent_trials": 4,
                "agents": [{
                    "name": "terminus-2",
                    "model_name": "Org/Other",
                    "model_api_format": "openai_chat_completions",
                    "base_url": "http://127.0.0.1:8000/v1",
                    "kwargs": {},
                }],
                "environment": {"type": "docker"},
                "datasets": [{"name": "terminal-bench/terminal-bench-2-1", "version": "2.1"}],
            }),
            encoding="utf-8",
        )
        (job / "result.json").write_text(json.dumps({"schema_version": 1, "n_total_trials": k, "stats": {}}), encoding="utf-8")
        for i in range(k):
            tname = f"task-a__{i:07d}"
            tdir = job / tname
            (tdir / "agent").mkdir(parents=True, exist_ok=True)
            (tdir / "result.json").write_text(
                json.dumps({
                    "task_name": "task-a",
                    "trial_name": tname,
                    "agent_info": {"name": "terminus-2", "version": "2.1.0"},
                    "verifier_result": {"rewards": {"reward": 1}},
                    "reward_valid": True,
                }),
                encoding="utf-8",
            )
            (tdir / "agent" / "trajectory.json").write_text(json.dumps({"session_id": tname, "steps": []}), encoding="utf-8")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    run_dir_other = tmp_path / "run_other"
    init_manifest(run_dir_other, model="Org/Other", config="agentic")
    monkeypatch.setattr(subprocess, "run", fake_harbor)
    monkeypatch.setattr(
        cli,
        "live_server_model_entries",
        lambda _ep: [{"id": "Org/Other", "max_model_len": 65536}],
    )
    monkeypatch.setattr(cli, "live_server_props", lambda _ep: None)
    rc_tb_only = cli.main([
        "agentic",
        "--model", "Org/Other",
        "--run-dir", str(run_dir_other),
        "--config-root", str(cfg_root),
        "--runner", "harbor",
        "--eval-profile", str(tb_only),
    ])
    assert rc_tb_only == 0
    assert seen[0][seen[0].index("-k") + 1] == "2"


# ---------------------------------------------------------------------------
# 11. Regression tests for Codex review round 3 P1 finding:
#     Enforce profile context_length on capability runs (HF, vLLM, auto fallback)
# ---------------------------------------------------------------------------


def test_capability_enforces_profile_context_length_on_hf_and_vllm_and_refuses_mismatch(
    tmp_path, monkeypatch, capsys
):
    from ablator import backend as backend_mod

    _populate_hub_cache(
        tmp_path,
        monkeypatch,
        model=QWEN36_MODEL,
        revision=REV_A,
        config={"max_position_embeddings": 262144},
        generation_config={"eos_token_id": [151645, 151643]},
    )
    run_dir, _ = _make_capability_run(tmp_path, model=QWEN36_MODEL, revision=REV_A)

    # 1. vLLM backend sizes max_model_len to the exact profile context_length (262144, not budget + 4096)
    #    end-to-end through `ablator capability --backend vllm`.
    snap = {
        "gpus": [{"index": 0, "total_bytes": 48 * backend_mod.GIB, "free_bytes": 46 * backend_mod.GIB,
                  "headroom_bytes": 2 * backend_mod.GIB}],
        "ram_available_bytes": 256 * backend_mod.GIB,
    }
    seen_vllm: list[dict] = []

    def fake_vllm_lm_eval(model_path, out_dir, **kw):
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        seen_vllm.append({"model_path": model_path, **kw})
        return {
            "lm_eval_version": "0.4.13",
            "tasks": kw.get("tasks"),
            "model": model_path,
            "scores": {"gsm8k": {"exact_match,strict-match": 0.5}},
            "eval_profile": kw.get("eval_profile"),
        }

    with monkeypatch.context() as mp:
        mp.setattr(backend_mod, "vllm_available", lambda: True)
        mp.setattr(backend_mod, "hardware_snapshot", lambda: snap)
        mp.setattr(backend_mod, "weights_bytes", lambda *_a, **_k: (10 * backend_mod.GIB, "stub"))
        mp.setattr(backend_mod, "head_counts", lambda *_a, **_k: None)
        mp.setattr(backend_mod, "supported_context", lambda *_a, **_k: (262144, "config.json"))
        mp.setattr(backend_mod, "child_mapping", lambda *_a, **_k: (None, {}))
        mp.setattr(cap_mod, "run_lm_eval", fake_vllm_lm_eval)
        rc_vllm = cli.main([
            "capability",
            "--model", QWEN36_MODEL,
            "--run-dir", str(run_dir),
            "--tasks", "gsm8k",
            "--backend", "vllm",
            "--eval-profile", str(QWEN36_PRESET),
            "--thinking-mode", "on",
        ])
    assert rc_vllm == 0
    assert len(seen_vllm) == 2
    assert all(c["model_backend"] == "vllm" for c in seen_vllm)
    assert all("max_model_len=262144" in str(c["model_args"]) for c in seen_vllm)
    assert all("max_length=" not in str(c["model_args"]) for c in seen_vllm)

    # 2. If vLLM planner returns a different max_model_len than eval_profile.context_length, capability refuses!
    monkeypatch.setattr(cap_mod, "run_lm_eval", lambda *a, **k: pytest.fail("run_lm_eval must not launch"))
    monkeypatch.setattr(
        backend_mod,
        "derive_settings",
        lambda *_a, **_k: {"backend": "vllm", "chosen": {"max_model_len": 36864}},
    )
    monkeypatch.setattr(
        backend_mod,
        "harness_args",
        lambda _d, m, _r=None: (f"pretrained={m},dtype=bfloat16,max_model_len=36864", "vllm"),
    )
    monkeypatch.setattr(backend_mod, "child_mapping", lambda *_a, **_k: (None, {}))
    rc_bad_vllm = cli.main([
        "capability",
        "--model", QWEN36_MODEL,
        "--run-dir", str(run_dir),
        "--tasks", "gsm8k",
        "--backend", "vllm",
        "--eval-profile", str(QWEN36_PRESET),
        "--thinking-mode", "on",
    ])
    assert rc_bad_vllm == 2
    assert "differs from eval_profile context_length=262144" in capsys.readouterr().err

    # 3. Profile context_length exceeding model native context (e.g. YaRN extension) is refused on both vLLM and HF.
    yarn_profile = tmp_path / "yarn_profile.yaml"
    yarn_profile.write_text(
        yaml.safe_dump({"context_length": 1048576, "max_new_tokens": 32768}),
        encoding="utf-8",
    )
    monkeypatch.setattr(backend_mod, "supported_context", lambda *_a, **_k: (262144, "config.json"))
    rc_yarn_vllm = cli.main([
        "capability",
        "--model", QWEN36_MODEL,
        "--run-dir", str(run_dir),
        "--tasks", "gsm8k",
        "--backend", "vllm",
        "--eval-profile", str(yarn_profile),
    ])
    assert rc_yarn_vllm == 2
    assert "exceeds model native context" in capsys.readouterr().err

    rc_yarn_hf = cli.main([
        "capability",
        "--model", QWEN36_MODEL,
        "--run-dir", str(run_dir),
        "--tasks", "gsm8k",
        "--backend", "hf",
        "--eval-profile", str(yarn_profile),
    ])
    assert rc_yarn_hf == 2
    assert "exceeds model native context" in capsys.readouterr().err

    # 4. --backend auto falling back to HF still enforces max_length=<profile context_length> on both arms.
    seen_calls: list[dict] = []

    def fake_lm_eval(model_path, out_dir, **kw):
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        seen_calls.append({"model_path": model_path, **kw})
        return {
            "lm_eval_version": "0.4.13",
            "tasks": kw.get("tasks"),
            "model": model_path,
            "scores": {"gsm8k": {"exact_match,strict-match": 0.5}},
            "eval_profile": kw.get("eval_profile"),
        }

    monkeypatch.setattr(cap_mod, "run_lm_eval", fake_lm_eval)
    monkeypatch.setattr(backend_mod, "derive_settings", lambda *_a, **_k: {"backend": "hf", "chosen": None})
    monkeypatch.setattr(backend_mod, "harness_args", lambda *_a, **_k: (None, None))
    rc_auto_hf = cli.main([
        "capability",
        "--model", QWEN36_MODEL,
        "--run-dir", str(run_dir),
        "--tasks", "gsm8k",
        "--backend", "auto",
        "--eval-profile", str(QWEN36_PRESET),
        "--thinking-mode", "off",
        "--gen-kwargs", "presence_penalty=0",
    ])
    assert rc_auto_hf == 0
    assert len(seen_calls) == 2
    assert all("max_length=262144" in str(c["model_args"]) for c in seen_calls)


# ---------------------------------------------------------------------------
# 12. Regression tests for Codex review round 4 P1 finding:
#     Packaged built-in presets remain available outside a checkout
# ---------------------------------------------------------------------------


def test_builtin_presets_are_packaged_and_available_outside_checkout(tmp_path, monkeypatch):
    try:
        import tomllib
    except ImportError:  # pragma: no cover - Python 3.10 fallback
        import tomli as tomllib

    from ablator import eval_profile as ep_mod

    repo_root = Path(__file__).resolve().parent.parent
    repo_profiles = repo_root / "configs" / "profiles"
    pkg_profiles = ep_mod.packaged_profiles_dir()
    assert pkg_profiles.is_dir()

    # Every built-in preset under configs/profiles/ must have an identical packaged copy under src/ablator/profiles/.
    repo_files = sorted(
        p for p in repo_profiles.iterdir()
        if p.is_file() and p.suffix.lower() in (".yaml", ".yml", ".json")
    )
    assert repo_files
    for src_file in repo_files:
        pkg_file = pkg_profiles / src_file.name
        assert pkg_file.is_file(), f"missing packaged preset copy: {pkg_file}"
        assert pkg_file.read_bytes() == src_file.read_bytes()

    # pyproject.toml must package profiles/*.{yaml,yml,json} into wheels/sdists.
    pyproject = tomllib.loads((repo_root / "pyproject.toml").read_text(encoding="utf-8"))
    pkg_data = pyproject["tool"]["setuptools"]["package-data"]["ablator"]
    assert "profiles/*.yaml" in pkg_data
    assert "profiles/*.yml" in pkg_data
    assert "profiles/*.json" in pkg_data

    # Simulate an installed wheel running from an empty working directory outside a checkout where
    # default_config_root() falls back to ./configs (which does not exist).
    outside_cwd = tmp_path / "outside_checkout"
    outside_cwd.mkdir()
    monkeypatch.chdir(outside_cwd)
    monkeypatch.setattr(ep_mod, "default_config_root", lambda: Path("configs"))
    monkeypatch.setattr(ep_mod, "config_dir", lambda root: Path(root) if root is not None else Path("configs"))

    by_name = ep_mod.find_preset_by_name("qwen3.6-35b-a3b")
    assert by_name is not None
    assert by_name[1].resolve() == (pkg_profiles / "qwen3.6-35b-a3b.yaml").resolve()

    by_model = ep_mod.find_preset_for_model(QWEN36_MODEL)
    assert by_model is not None
    assert by_model[1].resolve() == (pkg_profiles / "qwen3.6-35b-a3b.yaml").resolve()

    resolved = ep_mod.resolve_eval_profile(
        model=QWEN36_MODEL,
        profile="qwen3.6-35b-a3b",
        thinking_mode="on",
    )
    assert resolved.values["context_length"] == 262144
    assert resolved.values["max_new_tokens"] == 32768
    assert resolved.sources["context_length"]["source"] == "preset"

    # A custom --config-root overrides the packaged preset for the same model even under a different preset name.
    custom_root = tmp_path / "custom_configs"
    custom_profiles = custom_root / "profiles"
    custom_profiles.mkdir(parents=True)
    (custom_profiles / "custom-qwen.yaml").write_text(
        yaml.safe_dump({
            "name": "custom-qwen",
            "models": [QWEN36_MODEL],
            "context_length": 65536,
            "max_new_tokens": 8192,
        }),
        encoding="utf-8",
    )
    overridden = ep_mod.find_preset_for_model(QWEN36_MODEL, config_root=custom_root)
    assert overridden is not None
    assert overridden[0]["name"] == "custom-qwen"
    assert overridden[0]["context_length"] == 65536

    # Duplicate matches within the same directory must still be refused.
    (custom_profiles / "duplicate-qwen.yaml").write_text(
        yaml.safe_dump({
            "name": "duplicate-qwen",
            "models": [QWEN36_MODEL],
            "context_length": 32768,
        }),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="multiple built-in eval presets match"):
        ep_mod.find_preset_for_model(QWEN36_MODEL, config_root=custom_root)


# ---------------------------------------------------------------------------
# 13. Regression tests for Codex review round 5 P2 finding:
#     Override fallback do_sample when applying profile sampling
# ---------------------------------------------------------------------------


def test_profile_sampling_overrides_fallback_do_sample_unless_explicit(tmp_path):
    from ablator.config import parse_gen_kwargs

    # 1. Fallback `do_sample=False` must be overridden to True when profile sampling sets nonzero temperature.
    resolved_on = resolve_eval_profile(
        model=QWEN36_MODEL,
        profile=QWEN36_PRESET,
        thinking_mode="on",
    )
    vllm_kw = resolved_on.lm_eval_gen_kwargs(
        None,
        fallback_gen_kwargs="max_new_tokens=1024 do_sample=False",
        backend="vllm",
    )
    parsed_vllm = parse_gen_kwargs(vllm_kw)
    assert parsed_vllm["temperature"] == pytest.approx(1.0)
    assert parsed_vllm["do_sample"] is True

    # Also applies on evalscope when fallback explicitly sets do_sample=False.
    es_kw = resolved_on.evalscope_gen_kwargs(
        None,
        fallback_gen_kwargs='{"max_tokens": 1024, "do_sample": false}',
    )
    parsed_es = json.loads(es_kw)
    assert parsed_es["temperature"] == pytest.approx(1.0)
    assert parsed_es["do_sample"] is True

    # 2. Fallback `do_sample=True` must be overridden to False when profile sampling sets temperature=0.0.
    greedy_profile = tmp_path / "greedy.yaml"
    greedy_profile.write_text(
        yaml.safe_dump({
            "context_length": 32768,
            "max_new_tokens": 2048,
            "sampling": {"thinking_off": {"temperature": 0.0}},
        }),
        encoding="utf-8",
    )
    resolved_greedy = resolve_eval_profile(
        model="custom/greedy",
        profile=greedy_profile,
        thinking_mode="off",
    )
    greedy_kw = resolved_greedy.lm_eval_gen_kwargs(
        None,
        fallback_gen_kwargs="max_new_tokens=1024 do_sample=True",
        backend="hf",
    )
    parsed_greedy = parse_gen_kwargs(greedy_kw)
    assert parsed_greedy["temperature"] == pytest.approx(0.0)
    assert parsed_greedy["do_sample"] is False

    # 3. Explicit CLI `do_sample=False` in --gen-kwargs is still respected over profile temperature.
    explicit_kw = resolved_on.lm_eval_gen_kwargs(
        "do_sample=False",
        fallback_gen_kwargs="max_new_tokens=1024 do_sample=True",
        backend="vllm",
    )
    parsed_explicit = parse_gen_kwargs(explicit_kw)
    assert parsed_explicit["do_sample"] is False

    # 4. Profile without sampling leaves fallback `do_sample=False` intact.
    ctx_only = tmp_path / "ctx_only.yaml"
    ctx_only.write_text(yaml.safe_dump({"context_length": 32768}), encoding="utf-8")
    resolved_ctx = resolve_eval_profile(model="custom/ctx", profile=ctx_only)
    ctx_kw = resolved_ctx.lm_eval_gen_kwargs(
        None,
        fallback_gen_kwargs="max_new_tokens=1024 do_sample=False",
        backend="hf",
    )
    assert parse_gen_kwargs(ctx_kw)["do_sample"] is False


# ---------------------------------------------------------------------------
# 14. Regression tests for Codex review round 6 P1 finding:
#     Verify server context length before recording profile context_length/max_context
# ---------------------------------------------------------------------------


def test_agentic_verifies_server_context_length_before_recording_profile_context(tmp_path, monkeypatch):
    from ablator.eval_profile import (
        parse_server_args_context_length,
        verify_server_context_length,
    )

    # Unit checks on server_args context parser (vLLM --max-model-len and llama.cpp -c/-np).
    assert parse_server_args_context_length(["--max-model-len", "262144"]) == 262144
    assert parse_server_args_context_length(["--max-model-len=65536"]) == 65536
    assert parse_server_args_context_length(["-c", "524288", "-np", "2"]) == 262144
    assert parse_server_args_context_length(["--ctx-size=131072", "--parallel=2"]) == 65536
    assert parse_server_args_context_length(["-c", "65536"]) == 65536
    assert parse_server_args_context_length(["--dtype", "bfloat16"]) is None
    with pytest.raises(ValueError, match="not evenly divisible"):
        parse_server_args_context_length(["-c", "65537", "-np", "2"])
    with pytest.raises(ValueError, match="conflicting"):
        parse_server_args_context_length(["--max-model-len", "65536", "--max-model-len", "262144"])

    _populate_hub_cache(
        tmp_path,
        monkeypatch,
        model=QWEN36_MODEL,
        revision=REV_A,
        config={"max_position_embeddings": 262144},
        generation_config={"eos_token_id": [151645, 151643]},
    )
    cfg_root = _make_agentic_config_root(tmp_path)
    run_dir, artifacts = _make_capability_run(tmp_path, model=QWEN36_MODEL, revision=REV_A)

    # 1. Unverified server (no --server-record, no context flag in --server-args, no live context reported)
    #    must be refused rather than claiming max_context=262144.
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: pytest.fail("evalscope must not launch unverified"))
    monkeypatch.setattr(cli, "live_server_model_entries", lambda _ep: None)
    monkeypatch.setattr(cli, "live_server_props", lambda _ep: None)
    rc_unverified = cli.main([
        "agentic",
        "--model", QWEN36_MODEL,
        "--revision", REV_A,
        "--run-dir", str(run_dir),
        "--config-root", str(cfg_root),
        "--runner", "evalscope",
        "--tasks", "gpqa_diamond",
        "--eval-profile", "qwen3.6-35b-a3b",
        "--thinking-mode", "off",
    ])
    assert rc_unverified == 1
    ev_unv = manifest_mod.load(run_dir)["events"][-1]
    assert ev_unv["status"] == "error"
    assert "cannot verify server context length" in ev_unv["details"]["error"]

    # 2. Mismatched --server-args (--max-model-len 65536 vs profile 262144) is refused.
    rc_bad_args = cli.main([
        "agentic",
        "--model", QWEN36_MODEL,
        "--revision", REV_A,
        "--run-dir", str(run_dir),
        "--config-root", str(cfg_root),
        "--runner", "evalscope",
        "--tasks", "gpqa_diamond",
        "--server-args", "--max-model-len 65536",
        "--eval-profile", "qwen3.6-35b-a3b",
        "--thinking-mode", "off",
    ])
    assert rc_bad_args == 1
    ev_bad_args = manifest_mod.load(run_dir)["events"][-1]
    assert ev_bad_args["status"] == "error"
    assert "differs from eval_profile context_length=262144" in ev_bad_args["details"]["error"]

    # 3. Live /v1/models mismatch overrides stale --server-args claiming 262144.
    monkeypatch.setattr(
        cli,
        "live_server_model_entries",
        lambda _ep: [{"id": QWEN36_MODEL, "max_model_len": 32768}],
    )
    rc_live_mismatch = cli.main([
        "agentic",
        "--model", QWEN36_MODEL,
        "--revision", REV_A,
        "--run-dir", str(run_dir),
        "--config-root", str(cfg_root),
        "--runner", "evalscope",
        "--tasks", "gpqa_diamond",
        "--server-args", "--max-model-len 262144",
        "--eval-profile", "qwen3.6-35b-a3b",
        "--thinking-mode", "off",
    ])
    assert rc_live_mismatch == 1
    ev_live = manifest_mod.load(run_dir)["events"][-1]
    assert ev_live["status"] == "error"
    assert "max_model_len=32768" in ev_live["details"]["error"]

    # 4. vLLM --server-record started with --max-model-len 65536 is refused against profile 262144.
    srv_plan_65k = serve_mod.build_plan(
        run_dir,
        "edited",
        require_vllm=False,
        extra_args=["--max-model-len", "65536"],
        eval_profile="auto",
        thinking_mode="off",
    )
    srv_rec_65k = srv_plan_65k.record()
    srv_rec_65k["process"] = {"pid": 4242, "start_ticks": 777}
    srv_file_65k = tmp_path / "vllm_65k.json"
    srv_file_65k.write_text(json.dumps(srv_rec_65k), encoding="utf-8")
    monkeypatch.setattr(cli, "process_started_at", lambda pid: 777 if pid == 4242 else None)
    monkeypatch.setattr(cli, "process_owns_endpoint", lambda pid, ep: pid == 4242)
    monkeypatch.setattr(
        cli,
        "live_server_model_entries",
        lambda _ep: [{"id": str(artifacts), "root": str(artifacts), "max_model_len": 65536}],
    )
    rc_rec_mismatch = cli.main([
        "agentic",
        "--model", str(artifacts),
        "--side", "edited",
        "--run-dir", str(run_dir),
        "--config-root", str(cfg_root),
        "--runner", "evalscope",
        "--tasks", "gpqa_diamond",
        "--server-record", str(srv_file_65k),
        "--eval-profile", "qwen3.6-35b-a3b",
        "--thinking-mode", "off",
    ])
    assert rc_rec_mismatch == 1
    ev_rec = manifest_mod.load(run_dir)["events"][-1]
    assert ev_rec["status"] == "error"
    assert "65536" in ev_rec["details"]["error"] and "262144" in ev_rec["details"]["error"]

    # 5. Live /props n_ctx and llama.cpp -c/-np verification (matching vs mismatched).
    resolved = resolve_eval_profile(model=QWEN36_MODEL, profile=QWEN36_PRESET, thinking_mode="off")
    assert verify_server_context_length(
        resolved,
        {"args": []},
        endpoint="http://127.0.0.1:8000/v1",
        served_model_id=QWEN36_MODEL,
        fetch_models=lambda _ep: None,
        fetch_props=lambda _ep: {"default_generation_settings": {"n_ctx": 262144}},
    ) == (262144, "live /props default_generation_settings.n_ctx")
    with pytest.raises(ValueError, match="n_ctx=32768"):
        verify_server_context_length(
            resolved,
            {"args": []},
            endpoint="http://127.0.0.1:8000/v1",
            served_model_id=QWEN36_MODEL,
            fetch_models=lambda _ep: None,
            fetch_props=lambda _ep: {"default_generation_settings": {"n_ctx": 32768}},
        )
    # Multi-slot llama.cpp server record: -c 524288 -np 2 => 262144/slot passes; -c 262144 -np 2 => 131072/slot fails.
    assert verify_server_context_length(
        resolved,
        {"args": ["-c", "524288", "-np", "2"], "engine": {"engine": "llama.cpp"}},
        endpoint="http://127.0.0.1:8000/v1",
        fetch_props=lambda _ep: {"model_path": "/m.gguf"},
    ) == (262144, "--server-record (llama.cpp -c/-np)")
    with pytest.raises(ValueError, match="131072"):
        verify_server_context_length(
            resolved,
            {"args": ["-c", "262144", "-np", "2"], "engine": {"engine": "llama.cpp"}},
            endpoint="http://127.0.0.1:8000/v1",
            fetch_props=lambda _ep: {"model_path": "/m.gguf"},
        )

    # 6. Matching --server-args when live server reports no context succeeds and records max_context=262144.
    seen_ok: list[list[str]] = []
    monkeypatch.setattr(
        subprocess, "run",
        lambda cmd, **kw: (seen_ok.append(list(cmd)), subprocess.CompletedProcess(cmd, 0, "", ""))[1],
    )
    monkeypatch.setattr(cli, "live_server_model_entries", lambda _ep: None)
    monkeypatch.setattr(cli, "live_server_props", lambda _ep: None)
    rc_ok_args = cli.main([
        "agentic",
        "--model", QWEN36_MODEL,
        "--revision", REV_A,
        "--run-dir", str(run_dir),
        "--config-root", str(cfg_root),
        "--runner", "evalscope",
        "--tasks", "gpqa_diamond",
        "--server-args", "--max-model-len 262144",
        "--eval-profile", "qwen3.6-35b-a3b",
        "--thinking-mode", "off",
    ])
    assert rc_ok_args == 0
    assert len(seen_ok) == 1
    assert manifest_mod.load(run_dir)["events"][-1]["details"]["max_context"] == 262144


# ---------------------------------------------------------------------------
# 15. Regression tests for Codex review round 7 P2 finding:
#     Do not infer default revision from a lone cached snapshot without refs/main
# ---------------------------------------------------------------------------


def test_local_config_does_not_infer_default_revision_without_refs_main(tmp_path, monkeypatch):
    cache_root = tmp_path / "hf-hub-cache"
    repo_dir = cache_root / "models--Org--BranchOnly"
    snap = repo_dir / "snapshots" / REV_A
    snap.mkdir(parents=True)
    (snap / "config.json").write_text(json.dumps({"max_position_embeddings": 16384}), encoding="utf-8")
    (snap / "generation_config.json").write_text(json.dumps({"eos_token_id": [42]}), encoding="utf-8")
    # Deliberately create refs/other-branch only (NO refs/main).
    refs_dir = repo_dir / "refs"
    refs_dir.mkdir(parents=True)
    (refs_dir / "other-branch").write_text(REV_A + "\n", encoding="utf-8")
    monkeypatch.setenv("HF_HUB_CACHE", str(cache_root))

    # Without explicit revision and without refs/main, must NOT guess that the lone snapshot is main.
    unresolved = read_local_model_config("Org/BranchOnly")
    assert unresolved["config_dir"] is None
    assert unresolved["context_length"] is None
    assert unresolved["eos_tokens"] is None

    # Naming the explicit commit or branch ref resolves cleanly.
    by_commit = read_local_model_config("Org/BranchOnly", revision=REV_A)
    assert by_commit["context_length"] == 16384
    assert by_commit["eos_tokens"] == [42]

    by_branch = read_local_model_config("Org/BranchOnly", revision="other-branch")
    assert by_branch["context_length"] == 16384
    assert by_branch["eos_tokens"] == [42]

    # Once refs/main exists, default revision=None resolves it.
    (refs_dir / "main").write_text(REV_A + "\n", encoding="utf-8")
    resolved_main = read_local_model_config("Org/BranchOnly")
    assert resolved_main["context_length"] == 16384
    assert resolved_main["eos_tokens"] == [42]


# ---------------------------------------------------------------------------
# 16. Regression tests for Codex review round 8 P2 finding:
#     Reject unforwarded explicit --gen-kwargs keys on non-evalscope runners
# ---------------------------------------------------------------------------


def test_non_evalscope_agentic_rejects_unforwarded_explicit_gen_kwargs(tmp_path, monkeypatch):
    cfg_root = _make_agentic_config_root(tmp_path)
    run_dir, artifacts = _make_capability_run(tmp_path, model=QWEN36_MODEL, revision=REV_A)

    srv_plan = serve_mod.build_plan(
        run_dir,
        "edited",
        require_vllm=False,
        eval_profile="auto",
        thinking_mode="on",
    )
    srv_rec = srv_plan.record()
    srv_rec["process"] = {"pid": 4242, "start_ticks": 777}
    srv_file = tmp_path / "vllm_on.json"
    srv_file.write_text(json.dumps(srv_rec), encoding="utf-8")
    monkeypatch.setattr(cli, "process_started_at", lambda pid: 777 if pid == 4242 else None)
    monkeypatch.setattr(cli, "process_owns_endpoint", lambda pid, ep: pid == 4242)
    monkeypatch.setattr(
        cli,
        "live_server_model_entries",
        lambda _ep: [{"id": str(artifacts), "root": str(artifacts), "max_model_len": 262144}],
    )
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: pytest.fail("harbor must not launch"))

    for bad_gen, expected_key in (
        ("seed=123", "seed"),
        ("do_sample=False", "do_sample"),
        ('{"extra_body": {"top_a": 0.5}}', "extra_body.top_a"),
    ):
        rc = cli.main([
            "agentic",
            "--model", str(artifacts),
            "--side", "edited",
            "--run-dir", str(run_dir),
            "--config-root", str(cfg_root),
            "--runner", "harbor",
            "--server-record", str(srv_file),
            "--thinking-mode", "on",
            "--gen-kwargs", bad_gen,
        ])
        assert rc == 1
        ev = manifest_mod.load(run_dir)["events"][-1]
        assert ev["status"] == "error"
        assert "does not forward explicit --gen-kwargs" in ev["details"]["error"]
        assert expected_key in ev["details"]["error"]

    # Also rejected when profile names only context_length & terminal_bench_attempts.
    tb_only = tmp_path / "tb_only.yaml"
    tb_only.write_text(
        yaml.safe_dump({"context_length": 65536, "agentic": {"terminal_bench_attempts": 2}}),
        encoding="utf-8",
    )
    run_dir_other = tmp_path / "run_other"
    init_manifest(run_dir_other, model="Org/Other", config="agentic")
    monkeypatch.setattr(
        cli,
        "live_server_model_entries",
        lambda _ep: [{"id": "Org/Other", "max_model_len": 65536}],
    )
    rc_tb = cli.main([
        "agentic",
        "--model", "Org/Other",
        "--run-dir", str(run_dir_other),
        "--config-root", str(cfg_root),
        "--runner", "harbor",
        "--eval-profile", str(tb_only),
        "--gen-kwargs", "seed=42",
    ])
    assert rc_tb == 1
    assert "seed" in manifest_mod.load(run_dir_other)["events"][-1]["details"]["error"]

    # Verified profile-recognized explicit overrides (matching the server record) still succeed.
    monkeypatch.setattr(
        cli,
        "live_server_model_entries",
        lambda _ep: [{"id": str(artifacts), "root": str(artifacts), "max_model_len": 262144}],
    )
    seen: list[list[str]] = []

    def fake_harbor(cmd, **_kw):
        seen.append(list(cmd))
        out = Path(cmd[cmd.index("--jobs-dir") + 1])
        k = int(cmd[cmd.index("-k") + 1])
        job = out / "2026-12-01__12-00-00"
        job.mkdir(parents=True, exist_ok=True)
        (job / "config.json").write_text(
            json.dumps({
                "job_name": "2026-12-01__12-00-00",
                "n_samples": k,
                "n_concurrent_trials": 4,
                "agents": [{
                    "name": "terminus-2",
                    "model_name": str(artifacts),
                    "model_api_format": "openai_chat_completions",
                    "base_url": "http://127.0.0.1:8000/v1",
                    "kwargs": {},
                }],
                "environment": {"type": "docker"},
                "datasets": [{"name": "terminal-bench/terminal-bench-2-1", "version": "2.1"}],
            }),
            encoding="utf-8",
        )
        (job / "result.json").write_text(json.dumps({"schema_version": 1, "n_total_trials": k, "stats": {}}), encoding="utf-8")
        for i in range(k):
            tname = f"task-a__{i:07d}"
            tdir = job / tname
            (tdir / "agent").mkdir(parents=True, exist_ok=True)
            (tdir / "result.json").write_text(
                json.dumps({
                    "task_name": "task-a",
                    "trial_name": tname,
                    "agent_info": {"name": "terminus-2", "version": "2.1.0"},
                    "verifier_result": {"rewards": {"reward": 1}},
                    "reward_valid": True,
                }),
                encoding="utf-8",
            )
            (tdir / "agent" / "trajectory.json").write_text(json.dumps({"session_id": tname, "steps": []}), encoding="utf-8")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(subprocess, "run", fake_harbor)
    rc_ok = cli.main([
        "agentic",
        "--model", str(artifacts),
        "--side", "edited",
        "--run-dir", str(run_dir),
        "--config-root", str(cfg_root),
        "--runner", "harbor",
        "--server-record", str(srv_file),
        "--thinking-mode", "on",
        "--gen-kwargs", "max_new_tokens=32768 temperature=1.0",
    ])
    assert rc_ok == 0
    assert len(seen) == 1
    ev_ok = manifest_mod.load(run_dir)["events"][-1]
    assert json.loads(ev_ok["details"]["gen_kwargs"])["max_tokens"] == 32768


def test_eval_profile_flags_refused_on_commercial_api_provider_reference_runs(tmp_path):
    run_dir = tmp_path / "run_api"
    manifest_mod.init_manifest(run_dir, model="Qwen/Qwen3.6-35B-A3B", config="eval", seed=0)
    cfg_root = tmp_path / "configs"
    (cfg_root / "eval").mkdir(parents=True)
    (cfg_root / "eval" / "default.yaml").write_text(
        "generation:\n  gen_kwargs: max_new_tokens=1024\n"
        "capability:\n  instruction_following:\n    enabled: true\n",
        encoding="utf-8",
    )

    rc_cap = cli.main([
        "capability", "--model", "gpt-4o-2024-11-20", "--provider", "openai",
        "--run-dir", str(run_dir), "--config-root", str(cfg_root),
        "--tasks", "gsm8k_cot", "--thinking-mode", "on",
    ])
    assert rc_cap == 2

    rc_ag = cli.main([
        "agentic", "--runner", "evalscope", "--provider", "openai",
        "--model", "gpt-4o-2024-11-20", "--run-dir", str(run_dir),
        "--config-root", str(cfg_root), "--tasks", "ifbench", "--thinking-mode", "on",
    ])
    assert rc_ag == 1
    assert "--eval-profile" in manifest_mod.load(run_dir)["events"][-1]["details"]["error"]

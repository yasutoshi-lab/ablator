"""Tests for linear-attention kernel setup, environment check warning, and record tracking (issue #616)."""

from __future__ import annotations

import json
import os
import subprocess
from importlib import metadata
from pathlib import Path

import pytest

from ablator import environment
from ablator.cli import main

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RUN_SH = PROJECT_ROOT / "run.sh"


def _run_sh(*args, env=None) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["bash", str(RUN_SH), *args],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )


def test_environment_collect_records_linear_attention_kernels_and_diff_classifies_them(monkeypatch):
    def fake_version(name: str) -> str:
        versions = {
            "flash-linear-attention": "0.3.2",
            "causal-conv1d": "1.5.0",
        }
        if name in versions:
            return versions[name]
        raise metadata.PackageNotFoundError(name)

    monkeypatch.setattr(metadata, "version", fake_version)
    info = environment.collect()
    assert info["flash_linear_attention"] == "0.3.2"
    assert info["causal_conv1d"] == "1.5.0"
    assert info["linear_attention_kernels"] in ("available", "not-used-on-cpu")

    # State matrix across CUDA availability and installed subsets.
    assert environment.linear_attention_kernels_state("0.3.2", "1.5.0", True) == "available"
    assert environment.linear_attention_kernels_state("0.3.2", "not-installed", True) == "partial"
    assert environment.linear_attention_kernels_state("not-installed", "1.5.0", True) == "partial"
    assert environment.linear_attention_kernels_state("not-installed", "not-installed", True) == "not-installed"
    assert environment.linear_attention_kernels_state("0.3.2", "1.5.0", False) == "not-used-on-cpu"

    # A difference in linear-attention kernels changes the numerical reading.
    base = {
        "torch": "2.6.0",
        "flash_linear_attention": "not-installed",
        "causal_conv1d": "not-installed",
        "linear_attention_kernels": "not-installed",
    }
    fast = {
        "torch": "2.6.0",
        "flash_linear_attention": "0.3.2",
        "causal_conv1d": "1.5.0",
        "linear_attention_kernels": "available",
    }
    diff = environment.diff(base, fast)
    assert diff["severity"] == "changes_the_reading"
    assert set(diff["changes_the_reading"]) == {
        "flash_linear_attention",
        "causal_conv1d",
        "linear_attention_kernels",
    }


def test_has_linear_attention_config_detects_nested_and_flat_markers():
    qwen36_like = {
        "model_type": "qwen3_5_moe",
        "architectures": ["Qwen3_5MoeForConditionalGeneration"],
        "text_config": {
            "model_type": "qwen3_5_moe_text",
            "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
            "linear_num_key_heads": 16,
            "linear_conv_kernel_dim": 4,
        },
    }
    uses, why = environment.has_linear_attention_config(qwen36_like)
    assert uses is True and why

    nested_only_keys = {
        "model_type": "custom_vlm",
        "text_config": {
            "model_type": "custom_text",
            "layer_types": ["full_attention", "gated_delta_net"],
        },
    }
    uses2, _ = environment.has_linear_attention_config(nested_only_keys)
    assert uses2 is True

    plain_llama = {
        "model_type": "llama",
        "architectures": ["LlamaForCausalLM"],
        "layer_types": ["full_attention", "sliding_attention"],
    }
    uses3, _ = environment.has_linear_attention_config(plain_llama)
    assert uses3 is False


def test_load_model_config_local_reads_local_and_hf_cache_safely(tmp_path, monkeypatch):
    # Local directory
    local_dir = tmp_path / "local-model"
    local_dir.mkdir()
    (local_dir / "config.json").write_text(json.dumps({"model_type": "qwen3_next"}), encoding="utf-8")
    cfg, _ = environment.load_model_config_local(local_dir)
    assert cfg == {"model_type": "qwen3_next"}

    # HF hub cache with standard blobs/ symlink layout, refs/main, and explicit revision
    hub = tmp_path / "hf_hub"
    repo_cache = hub / "models--org--qwen-la"
    (repo_cache / "refs").mkdir(parents=True)
    (repo_cache / "blobs").mkdir(parents=True)
    blob_main = repo_cache / "blobs" / "blob_main_sha"
    blob_main.write_text(json.dumps({"model_type": "qwen3_5"}), encoding="utf-8")
    blob_alt = repo_cache / "blobs" / "blob_alt_sha"
    blob_alt.write_text(json.dumps({"model_type": "llama"}), encoding="utf-8")

    (repo_cache / "refs" / "main").write_text("rev_main\n", encoding="utf-8")
    (repo_cache / "snapshots" / "rev_main").mkdir(parents=True)
    (repo_cache / "snapshots" / "rev_main" / "config.json").symlink_to("../../blobs/blob_main_sha")
    (repo_cache / "snapshots" / "rev_alt").mkdir(parents=True)
    (repo_cache / "snapshots" / "rev_alt" / "config.json").symlink_to("../../blobs/blob_alt_sha")
    monkeypatch.setenv("HF_HUB_CACHE", str(hub))

    # Default resolves refs/main even when config.json is a symlink into blobs/.
    cfg_cached, _ = environment.load_model_config_local("org/qwen-la")
    assert cfg_cached == {"model_type": "qwen3_5"}

    # Explicit revision selects its own symlinked snapshot.
    cfg_alt, _ = environment.load_model_config_local("org/qwen-la", revision="rev_alt")
    assert cfg_alt == {"model_type": "llama"}

    # Explicit revision not present in cache does not silently fall back to another snapshot.
    cfg_missing, _ = environment.load_model_config_local("org/qwen-la", revision="rev_other")
    assert cfg_missing is None

    # Path traversal revision is refused safely.
    cfg_trav, _ = environment.load_model_config_local("org/qwen-la", revision="../../local-model")
    assert cfg_trav is None

    # When refs/main points to a snapshot lacking config.json, do not fall back to another cached snapshot.
    (repo_cache / "refs" / "main").write_text("rev_missing\n", encoding="utf-8")
    cfg_main_missing, _ = environment.load_model_config_local("org/qwen-la")
    assert cfg_main_missing is None

    # When no refs/main exists (even with other cached snapshots or dangling symlinks), do not guess a revision.
    (repo_cache / "refs" / "main").unlink()
    (repo_cache / "snapshots" / "rev_dangling").mkdir(parents=True)
    (repo_cache / "snapshots" / "rev_dangling" / "config.json").symlink_to("../../blobs/does_not_exist")
    cfg_no_ref, _ = environment.load_model_config_local("org/qwen-la")
    assert cfg_no_ref is None

    # Invalid UTF-8 in config.json or refs/main is handled non-fatally.
    bad_utf8_dir = tmp_path / "bad-utf8-model"
    bad_utf8_dir.mkdir()
    (bad_utf8_dir / "config.json").write_bytes(b"\xff\xfe\xfd")
    cfg_bad, reason_bad = environment.load_model_config_local(bad_utf8_dir)
    assert cfg_bad is None and "could not parse" in reason_bad
    (repo_cache / "refs" / "main").write_bytes(b"\xff\xfe")
    cfg_bad_ref, _ = environment.load_model_config_local("org/qwen-la")
    assert cfg_bad_ref is None


def test_linear_attention_check_and_cli_env_warn_without_stopping(tmp_path, monkeypatch, capsys):
    model_dir = tmp_path / "qwen36-mock"
    model_dir.mkdir()
    (model_dir / "config.json").write_text(
        json.dumps({
            "model_type": "qwen3_5",
            "text_config": {"layer_types": ["linear_attention", "full_attention"]},
        }),
        encoding="utf-8",
    )

    missing_env = {
        "flash_linear_attention": "not-installed",
        "causal_conv1d": "not-installed",
        "cuda_available": True,
    }
    res = environment.linear_attention_check(model_dir, env_info=missing_env)
    assert res["uses_linear_attention"] is True
    assert res["missing_kernels"] == ["flash-linear-attention", "causal-conv1d"]
    assert res["warning"] is not None
    assert "flash-linear-attention" in res["warning"] and "causal-conv1d" in res["warning"]

    installed_env = {
        "flash_linear_attention": "0.3.2",
        "causal_conv1d": "1.5.0",
        "cuda_available": True,
    }
    res_ok = environment.linear_attention_check(model_dir, env_info=installed_env)
    assert res_ok["uses_linear_attention"] is True
    assert res_ok["missing_kernels"] == []
    assert res_ok["warning"] is None

    installed_cpu_env = {
        "flash_linear_attention": "0.3.2",
        "causal_conv1d": "1.5.0",
        "cuda_available": False,
    }
    res_cpu = environment.linear_attention_check(model_dir, env_info=installed_cpu_env)
    assert res_cpu["uses_linear_attention"] is True
    assert res_cpu["kernels_state"] == "not-used-on-cpu"
    assert res_cpu["warning"] is not None
    assert "CUDA is unavailable" in res_cpu["warning"]

    # Explicit --device cpu on a CUDA-capable host also reports not-used-on-cpu with warning.
    res_dev_cpu = environment.linear_attention_check(model_dir, env_info=installed_env, device="cpu")
    assert res_dev_cpu["kernels_state"] == "not-used-on-cpu"
    assert res_dev_cpu["warning"] is not None
    assert "device='cpu'" in res_dev_cpu["warning"]

    # `ablator env --model <dir>` prints environment keys and warning, and exits 0.
    monkeypatch.setattr(
        environment,
        "collect",
        lambda: {
            "ablator": "0.1.0",
            "flash_linear_attention": "not-installed",
            "causal_conv1d": "not-installed",
            "linear_attention_kernels": "not-used-on-cpu",
            "cuda_available": False,
        },
    )
    rc = main(["env", "--model", str(model_dir)])
    out = capsys.readouterr().out
    assert rc == 0
    assert "flash_linear_attention: not-installed" in out
    assert "causal_conv1d: not-installed" in out
    assert "linear_attention_kernels: not-used-on-cpu" in out
    assert "warning: model config uses linear attention" in out


def test_run_sh_setup_supports_linear_attention_modes_and_rejects_invalid(tmp_path):
    # --setup linear-attention implies core + build prereqs + linear-attention kernels
    p1 = _run_sh("--dry-run", "--setup-only", "--setup", "linear-attention")
    assert p1.returncode == 0, p1.stdout + p1.stderr
    assert "mode core,linear-attention" in p1.stdout
    assert "would run: uv pip install --python .venv -e ." in p1.stdout
    assert "would run: uv pip install --python .venv setuptools wheel packaging ninja" in p1.stdout
    assert "would run: uv pip install --python .venv --no-build-isolation flash-linear-attention causal-conv1d" in p1.stdout
    assert p1.stdout.index("setuptools wheel packaging ninja") < p1.stdout.index("--no-build-isolation")

    # --setup dev,linear-attention installs dev extras + plugin + linear-attention kernels
    p2 = _run_sh("--dry-run", "--setup-only", "--setup", "dev,linear-attention")
    assert p2.returncode == 0, p2.stdout + p2.stderr
    assert "mode dev,linear-attention" in p2.stdout
    assert '.[dev,report]' in p2.stdout
    assert "would run: uv pip install --python .venv --no-build-isolation flash-linear-attention causal-conv1d" in p2.stdout

    # --with-linear-attention works alongside --setup dev
    p3 = _run_sh("--dry-run", "--setup-only", "--setup", "dev", "--with-linear-attention")
    assert p3.returncode == 0, p3.stdout + p3.stderr
    assert "mode dev,linear-attention" in p3.stdout
    assert "flash-linear-attention causal-conv1d" in p3.stdout

    # Invalid setup specs exit with code 2
    for bad in ("bogus", "core,dev", "dev,", ",dev", ""):
        pb = _run_sh("--dry-run", "--setup-only", "--setup", bad)
        assert pb.returncode == 2, f"expected rc=2 for --setup {bad!r}, got {pb.returncode}"


def test_run_sh_check_only_warns_for_linear_attention_model_without_stopping(tmp_path):
    la_model = tmp_path / "la-model"
    la_model.mkdir()
    (la_model / "config.json").write_text(
        json.dumps({"model_type": "qwen3_5", "layer_types": ["linear_attention", "full_attention"]}),
        encoding="utf-8",
    )
    plain_model = tmp_path / "plain-model"
    plain_model.mkdir()
    (plain_model / "config.json").write_text(
        json.dumps({"model_type": "llama", "architectures": ["LlamaForCausalLM"]}),
        encoding="utf-8",
    )

    p_la = _run_sh("--check-only", str(la_model))
    assert p_la.returncode == 0, p_la.stdout + p_la.stderr
    assert "warning: model config uses linear attention" in p_la.stdout
    assert "check-only: the setup and the phases were not run." in p_la.stdout

    p_plain = _run_sh("--check-only", str(plain_model))
    assert p_plain.returncode == 0, p_plain.stdout + p_plain.stderr
    assert "model config uses linear attention" not in p_plain.stdout

    # On a CUDA-capable host with both kernels installed, --device cpu still warns while --device cuda:0 does not.
    fake_site = tmp_path / "fake_site"
    (fake_site / "flash_linear_attention-0.3.2.dist-info").mkdir(parents=True)
    (fake_site / "flash_linear_attention-0.3.2.dist-info" / "METADATA").write_text(
        "Metadata-Version: 2.1\nName: flash-linear-attention\nVersion: 0.3.2\n", encoding="utf-8",
    )
    (fake_site / "causal_conv1d-1.5.0.dist-info").mkdir(parents=True)
    (fake_site / "causal_conv1d-1.5.0.dist-info" / "METADATA").write_text(
        "Metadata-Version: 2.1\nName: causal-conv1d\nVersion: 1.5.0\n", encoding="utf-8",
    )
    (fake_site / "torch").mkdir()
    (fake_site / "torch" / "__init__.py").write_text(
        "class cuda:\n    @staticmethod\n    def is_available():\n        return True\n", encoding="utf-8",
    )
    env_cuda = {**os.environ, "PYTHONPATH": str(fake_site)}
    p_cpu = _run_sh("--check-only", "--device", "cpu", str(la_model), env=env_cuda)
    assert p_cpu.returncode == 0, p_cpu.stdout + p_cpu.stderr
    assert "device='cpu'" in p_cpu.stdout

    p_cuda = _run_sh("--check-only", "--device", "cuda:0", str(la_model), env=env_cuda)
    assert p_cuda.returncode == 0, p_cuda.stdout + p_cuda.stderr
    assert "model config uses linear attention" not in p_cuda.stdout


def test_run_sh_setup_only_invokes_linear_attention_install_with_fake_uv(tmp_path):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    log = tmp_path / "uv.log"
    fake_uv = bin_dir / "uv"
    fake_uv.write_text(
        "#!/bin/sh\n"
        'echo "$*" >> "$UV_LOG"\n'
        'case "$*" in\n'
        '  *"--version"*) echo "uv 0.0.0" ;;\n'
        '  *"pip install --help"*) echo "--torch-backend" ;;\n'
        '  *"python find"*) command -v python3 ;;\n'
        "esac\n"
        "exit 0\n",
        encoding="utf-8",
    )
    fake_uv.chmod(0o755)
    env = {**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}", "UV_LOG": str(log)}
    proc = _run_sh("--setup-only", "--setup", "dev,linear-attention", env=env)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    lines = log.read_text(encoding="utf-8").splitlines()
    prereq_idx = next(i for i, l in enumerate(lines)
                      if "pip install --python .venv setuptools wheel packaging ninja" in l)
    kernel_idx = next(i for i, l in enumerate(lines)
                      if "pip install --python .venv --no-build-isolation flash-linear-attention causal-conv1d" in l)
    assert prereq_idx < kernel_idx, lines


def test_cmd_provenance_records_and_warns_linear_attention(tmp_path, monkeypatch, capsys):
    from ablator import manifest as manifest_mod
    from ablator import provenance as prov_mod

    run_dir = tmp_path / "run"
    monkeypatch.setattr(
        prov_mod,
        "verify",
        lambda *_a, **_kw: {
            "revision": "local",
            "has_chat_template": False,
            "loader": {"class": "Qwen3_5ForCausalLM"},
            "linear_attention": environment.linear_attention_check(
                config={"model_type": "qwen3_5", "layer_types": ["linear_attention"]},
                env_info={
                    "flash_linear_attention": "not-installed",
                    "causal_conv1d": "not-installed",
                    "cuda_available": True,
                },
            ),
        },
    )
    rc = main(["provenance", "--model", "org/qwen-la", "--run-dir", str(run_dir)])
    out = capsys.readouterr().out
    assert rc == 0
    assert "warning: model config uses linear attention" in out
    manifest = manifest_mod.load(run_dir)
    assert manifest["provenance"]["linear_attention"]["uses_linear_attention"] is True
    assert "flash_linear_attention" in manifest["environment"]
    assert "causal_conv1d" in manifest["environment"]
    assert "linear_attention_kernels" in manifest["environment"]

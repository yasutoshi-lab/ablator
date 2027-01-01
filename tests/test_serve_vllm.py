"""Tests for `ablator serve` (issue #619): vLLM launcher, live `/v1/models` verification,
`ablator agentic --server-record` integration, and `ablator publish` pairing."""

from __future__ import annotations

import json
import os
import shlex
import socket
import stat
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from ablator import backend, cli, hub_card, publish, serve
from ablator import manifest as manifest_mod
from ablator.artifacts import artifact_hashes, content_digest
from ablator.manifest import append_event, init_manifest, update

REV_A = "a" * 40
REV_B = "b" * 40


def _write_fake_weights(weights_dir: Path, content: bytes = b"fake-bf16-weights") -> tuple[dict[str, int], dict[str, str]]:
    weights_dir.mkdir(parents=True, exist_ok=True)
    cfg = weights_dir / "config.json"
    shard = weights_dir / "model.safetensors"
    cfg.write_text(json.dumps({"model_type": "qwen2", "torch_dtype": "bfloat16"}), encoding="utf-8")
    shard.write_bytes(content)
    sizes = {p.name: p.stat().st_size for p in sorted(weights_dir.iterdir()) if p.is_file()}
    hashes = artifact_hashes(weights_dir)
    return sizes, hashes


def _make_run_dir(
    tmp_path: Path,
    *,
    model: str = "org/base-model",
    revision: str | None = REV_A,
    with_save: bool = True,
    save_event: str = "save",
    save_model_on_event: bool = True,
) -> tuple[Path, Path, dict[str, str]]:
    run_dir = tmp_path / "run"
    m = init_manifest(run_dir, model=model, config="edit", seed=0)
    if revision is not None:
        update(m, provenance={"source": model, "revision": revision})
        manifest_mod.write(run_dir, m)
    artifacts = run_dir / "artifacts"
    hashes: dict[str, str] = {}
    if with_save:
        sizes, hashes = _write_fake_weights(artifacts)
        extra = {"model": model, "resolved_revision": revision} if save_model_on_event else {}
        append_event(
            run_dir,
            m,
            save_event,
            status="ok",
            path=str(artifacts),
            sizes=sizes,
            hashes=hashes,
            **extra,
        )
    return run_dir, artifacts, hashes


def _populate_hub_cache(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    model: str = "org/base-model",
    revision: str = REV_A,
    config: dict | None = None,
) -> Path:
    cache_root = tmp_path / "hf-hub-cache"
    snap = cache_root / ("models--" + model.strip("/").replace("/", "--")) / "snapshots" / revision
    snap.mkdir(parents=True, exist_ok=True)
    (snap / "config.json").write_text(
        json.dumps(config if config is not None else {"model_type": "qwen2", "torch_dtype": "bfloat16"}),
        encoding="utf-8",
    )
    monkeypatch.setenv("HF_HUB_CACHE", str(cache_root))
    return snap


def _free_port(host: str = "127.0.0.1") -> int:
    family = socket.AF_INET6 if ":" in host else socket.AF_INET
    with socket.socket(family, socket.SOCK_STREAM) as s:
        s.bind((host, 0))
        return int(s.getsockname()[1])


class _FakeProc:
    def __init__(self, *, pid: int = 55555, exit_after: int | None = None, returncode: int = 1):
        self.pid = pid
        self._exit_after = exit_after
        self._polls = 0
        self._terminated = False
        self._killed = False
        self._exit_code = returncode
        self.returncode: int | None = None

    def poll(self):
        self._polls += 1
        if self._terminated:
            return self.returncode
        if self._exit_after is not None and self._polls >= self._exit_after:
            self.returncode = self._exit_code
            return self.returncode
        return None

    def terminate(self):
        self._terminated = True
        self.returncode = -15

    def kill(self):
        self._terminated = True
        self._killed = True
        self.returncode = -9

    def wait(self, timeout=None):
        if self.returncode is None:
            self.returncode = 0
        return self.returncode


# ---------------------------------------------------------------------------
# 1. resolve_side tests
# ---------------------------------------------------------------------------


def test_resolve_base_from_provenance_before_save(tmp_path):
    run_dir, _, _ = _make_run_dir(tmp_path, with_save=False)
    target = serve.resolve_side(run_dir, "base")
    assert target.side == "base"
    assert target.model == "org/base-model"
    assert target.revision == REV_A
    assert target.is_local is False
    assert target.source_repo == "org/base-model"
    assert target.source_revision == REV_A
    assert target.weights_dir is None


def test_resolve_base_from_save_event_takes_precedence(tmp_path):
    run_dir, _, _ = _make_run_dir(tmp_path, model="org/base-model", revision=REV_A, with_save=False)
    m = manifest_mod.load(run_dir)
    sizes, hashes = _write_fake_weights(run_dir / "artifacts")
    append_event(
        run_dir,
        m,
        "export",
        status="ok",
        path=str(run_dir / "artifacts"),
        sizes=sizes,
        hashes=hashes,
        model="org/base-model",
        resolved_revision=REV_B,
    )
    target = serve.resolve_side(run_dir, "base")
    assert target.revision == REV_B
    assert target.resolved_from == "export event"


def test_resolve_base_local_directory_omits_revision(tmp_path):
    local_base = tmp_path / "local-base"
    _write_fake_weights(local_base)
    run_dir, _, _ = _make_run_dir(tmp_path, model=str(local_base), revision="local", with_save=False)
    target = serve.resolve_side(run_dir, "base")
    assert target.is_local is True
    assert target.revision is None
    assert target.model == str(local_base.resolve())
    assert target.source_revision == "local"
    assert target.weights_dir == local_base.resolve()


def test_resolve_base_errors(tmp_path):
    # Missing manifest.yaml
    with pytest.raises(ValueError, match="ablator provenance"):
        serve.resolve_side(tmp_path / "missing-run", "base")

    # Missing revision
    run_no_rev = tmp_path / "no-rev"
    init_manifest(run_no_rev, model="org/base-model", config="edit")
    with pytest.raises(ValueError, match="pinned base revision"):
        serve.resolve_side(run_no_rev, "base")

    # Unknown revision
    run_unknown = tmp_path / "unknown-rev"
    m = init_manifest(run_unknown, model="org/base-model", config="edit")
    update(m, provenance={"source": "org/base-model", "revision": "unknown"})
    manifest_mod.write(run_unknown, m)
    with pytest.raises(ValueError, match="pinned base revision"):
        serve.resolve_side(run_unknown, "base")

    # Mutable branch, tag, or short hash must be refused (only immutable 40-char commit SHAs allowed)
    for mutable in ("main", "v1.0.0", "refs/pr/1", "abcdef1234", "A" * 40):
        run_mut = tmp_path / f"mut-{mutable.replace('/', '_')}"
        m = init_manifest(run_mut, model="org/base-model", config="edit")
        update(m, provenance={"source": "org/base-model", "revision": mutable})
        manifest_mod.write(run_mut, m)
        with pytest.raises(ValueError, match="40-character commit SHA"):
            serve.resolve_side(run_mut, "base")

    # Explicit resolved_revision=None must not fall back to a requested revision field
    run_unres = tmp_path / "unresolved-explicit"
    m = init_manifest(run_unres, model="org/base-model", config="edit")
    update(m, provenance={"source": "org/base-model", "resolved_revision": None, "revision": REV_A})
    manifest_mod.write(run_unres, m)
    with pytest.raises(ValueError, match="pinned base revision"):
        serve.resolve_side(run_unres, "base")

    # Missing local base dir
    run_missing_local = tmp_path / "missing-local"
    m = init_manifest(run_missing_local, model=str(tmp_path / "nonexistent"), config="edit")
    update(m, provenance={"source": str(tmp_path / "nonexistent"), "revision": "local"})
    manifest_mod.write(run_missing_local, m)
    with pytest.raises(ValueError, match="does not exist"):
        serve.resolve_side(run_missing_local, "base")

    # read_from-only export without verified base model
    run_read_from = tmp_path / "read-from-only"
    m = init_manifest(run_read_from, model="org/base-model", config="edit")
    update(m, provenance={"source": "org/base-model", "revision": REV_A})
    manifest_mod.write(run_read_from, m)
    append_event(run_read_from, m, "export", status="ok", read_from="/some/dir")
    with pytest.raises(ValueError, match="read_from"):
        serve.resolve_side(run_read_from, "base")

    # Invalid side
    with pytest.raises(ValueError, match="--side"):
        serve.resolve_side(run_unknown, "other")


def test_resolve_edited_from_save_and_ignores_adapter_export(tmp_path):
    run_dir, artifacts, hashes = _make_run_dir(tmp_path, with_save=True)
    m = manifest_mod.load(run_dir)
    # A subsequent adapter export must NOT shadow the merged weights save.
    append_event(run_dir, m, "export", status="ok", format="adapter", path=str(run_dir / "adapter"))
    target = serve.resolve_side(run_dir, "edited")
    assert target.side == "edited"
    assert target.model == str(artifacts.resolve())
    assert target.revision is None
    assert target.is_local is True
    assert target.source_repo == str(artifacts.resolve())
    assert target.source_revision == content_digest(hashes)


def test_resolve_edited_handles_moved_run_dir_artifacts(tmp_path):
    run_dir, artifacts, _ = _make_run_dir(tmp_path, with_save=False)
    sizes, hashes = _write_fake_weights(artifacts)
    m = manifest_mod.load(run_dir)
    append_event(
        run_dir,
        m,
        "save",
        status="ok",
        path="/old/machine/path/run/artifacts",
        sizes=sizes,
        hashes=hashes,
        model="org/base-model",
        resolved_revision=REV_A,
    )
    target = serve.resolve_side(run_dir, "edited")
    assert target.weights_dir == artifacts.resolve()
    assert target.source_revision == content_digest(hashes)


def test_resolve_edited_refuses_missing_failed_stale_corrupt_or_unnamed(tmp_path):
    # No save/export event
    run_nosave, _, _ = _make_run_dir(tmp_path / "nosave", with_save=False)
    with pytest.raises(ValueError, match="no successful merged save or export"):
        serve.resolve_side(run_nosave, "edited")

    # Failed write after save
    run_failed, _, _ = _make_run_dir(tmp_path / "failed", with_save=True)
    m = manifest_mod.load(run_failed)
    append_event(run_failed, m, "export", status="error", sizes={"model.safetensors": 0})
    with pytest.raises(ValueError, match="failed"):
        serve.resolve_side(run_failed, "edited")

    # Stale edit after save without saving
    run_stale, _, _ = _make_run_dir(tmp_path / "stale", with_save=True)
    m = manifest_mod.load(run_stale)
    append_event(run_stale, m, "edit", status="ok", arm="arm2")
    with pytest.raises(ValueError, match="stale"):
        serve.resolve_side(run_stale, "edited")

    # Hash mismatch (tampered weights after save)
    run_tampered, artifacts, _ = _make_run_dir(tmp_path / "tampered", with_save=True)
    (artifacts / "model.safetensors").write_bytes(b"TAMPERED-WEIGHTS!")
    with pytest.raises(ValueError, match="hash"):
        serve.resolve_side(run_tampered, "edited")

    # Untracked extra file in artifacts
    run_extra, artifacts_extra, _ = _make_run_dir(tmp_path / "extra", with_save=True)
    (artifacts_extra / "leftover.bin").write_bytes(b"abc")
    with pytest.raises(ValueError, match="not recorded"):
        serve.resolve_side(run_extra, "edited")

    # Save event with sizes only and no recorded content hashes must be refused
    run_nohash = tmp_path / "nohash"
    m = init_manifest(run_nohash, model="org/base-model", config="edit", seed=0)
    update(m, provenance={"source": "org/base-model", "revision": REV_A})
    manifest_mod.write(run_nohash, m)
    sizes, _ = _write_fake_weights(run_nohash / "artifacts")
    append_event(run_nohash, m, "save", status="ok", path=str(run_nohash / "artifacts"), sizes=sizes)
    with pytest.raises(ValueError, match="no content hashes"):
        serve.resolve_side(run_nohash, "edited")


# ---------------------------------------------------------------------------
# 2. Argument building & conflict guards
# ---------------------------------------------------------------------------


def test_build_plan_base_and_edited_argv_and_server_args(tmp_path):
    run_dir, artifacts, _ = _make_run_dir(tmp_path, with_save=True)
    base_plan = serve.build_plan(
        run_dir,
        "base",
        host="127.0.0.1",
        port=8100,
        extra_args=["--max-model-len", "32768", "--gpu-memory-utilization", "0.9"],
        require_vllm=False,
    )
    assert base_plan.argv[0:3] == ["vllm", "serve", "org/base-model"]
    assert base_plan.server_args == [
        "--revision", REV_A,
        "--tokenizer-revision", REV_A,
        "--dtype", "bfloat16",
        "--host", "127.0.0.1",
        "--port", "8100",
        "--served-model-name", "org/base-model",
        "--max-model-len", "32768",
        "--gpu-memory-utilization", "0.9",
    ]
    assert base_plan.argv[3:] == base_plan.server_args

    edited_plan = serve.build_plan(
        run_dir,
        "edited",
        host="127.0.0.1",
        port=8101,
        served_model_name="edited-alias",
        extra_args=["--max-model-len", "32768", "--gpu-memory-utilization", "0.9"],
        require_vllm=False,
    )
    assert edited_plan.argv[2] == str(artifacts.resolve())
    assert "--revision" not in edited_plan.server_args
    assert "--tokenizer-revision" not in edited_plan.server_args
    assert edited_plan.server_args == [
        "--dtype", "bfloat16",
        "--host", "127.0.0.1",
        "--port", "8101",
        "--served-model-name", "edited-alias",
        "--max-model-len", "32768",
        "--gpu-memory-utilization", "0.9",
    ]


@pytest.mark.parametrize(
    "side,extra,match",
    [
        ("base", ["--model", "other/model"], "conflicting --model"),
        ("base", ["--model=other/model"], "conflicting --model"),
        ("base", ["-m", "other/model"], "conflicting -m"),
        ("base", ["-mother/model"], "conflicting -m"),
        ("base", ["other/model", "--max-model-len", "4096"], "positional argument"),
        ("base", ["--host", "0.0.0.0"], "conflicting --host"),
        ("base", ["--host=0.0.0.0"], "conflicting --host"),
        ("base", ["--port", "9000"], "conflicting --port"),
        ("base", ["--port=9000"], "conflicting --port"),
        ("base", ["--served-model-name", "x"], "conflicting --served-model-name"),
        ("base", ["--served_model_name", "x"], "conflicting --served_model_name"),
        ("base", ["--revision", REV_B], "conflicting --revision"),
        ("base", [f"--revision={REV_B}"], "conflicting --revision"),
        ("base", ["--tokenizer-revision", REV_B], "conflicting --tokenizer-revision"),
        ("base", ["--tokenizer_revision", REV_B], "conflicting --tokenizer_revision"),
        ("base", ["--revision", REV_A, "--revision", REV_B], "conflicting --revision"),
        ("base", ["--revision"], "requires a value"),
        ("edited", ["--revision", REV_A], "cannot be passed"),
        ("edited", ["--tokenizer-revision", REV_A], "cannot be passed"),
        ("edited", ["--tokenizer_revision", REV_A], "cannot be passed"),
        ("base", ["--dtype", "float16"], "non-BF16"),
        ("base", ["--dtype=half"], "non-BF16"),
        ("base", ["--dtype", "auto"], "non-BF16"),
        ("base", ["--dtype", "float32"], "non-BF16"),
        ("base", ["--dtype"], "requires a value"),
        ("base", ["--quantization", "fp8"], "quantization"),
        ("base", ["--quantization=awq"], "quantization"),
        ("base", ["-q", "bitsandbytes"], "quantization"),
        ("base", ["-qfp8"], "quantization"),
        ("base", ["--load-format", "dummy"], "--load-format"),
        ("base", ["--load-format=dummy"], "--load-format"),
        ("base", ["--load_format", "dummy"], "--load-format"),
        ("base", ["--load_format=dummy"], "--load-format"),
        ("base", ["--load-format", "bitsandbytes"], "--load-format"),
        ("base", ["--load-format", "gguf"], "--load-format"),
        ("base", ["--load-format", "safetensors", "--load-format", "dummy"], "--load-format"),
        ("base", ["--load-format"], "requires a value"),
        ("base", ["--hf-config-path", "/tmp/other-cfg"], "conflicting --hf-config-path"),
        ("base", ["--hf_config_path", "/tmp/other-cfg"], "conflicting --hf_config_path"),
        ("base", ["--hf-overrides", '{"quantization_config":{"quant_method":"fp8"}}'], "quantization_config"),
        ("base", ["--hf_overrides", '{"quantization_config":{"quant_method":"fp8"}}'], "quantization_config"),
        ("base", ["--hf_overrides={\"torch_dtype\":\"float16\"}"], "non-BF16"),
        ("base", ["--hf-overrides", '{"torch_dtype":"float16"}'], "non-BF16"),
        ("base", ["--hf-overrides", "not-json"], "invalid JSON"),
        ("base", ["--max-model-len", "4096", "--max-model-len", "8192"], "conflicting duplicate"),
        ("base", ["--max-model-len", "4096", "--max_model_len", "8192"], "conflicting duplicate"),
        ("base", ["--max-model-len", "0"], "positive integer"),
        ("base", ["--max_model_len", "0"], "positive integer"),
        ("base", ["--max-model-len", "notanint"], "positive integer"),
        ("base", ["--max-num-seqs", "0"], "positive integer"),
        ("base", ["--max_num_seqs=notanint"], "positive integer"),
        ("base", ["--max_num_seqs"], "requires a positive integer"),
        ("base", ["--api-key", "super-secret-key"], "VLLM_API_KEY"),
        ("base", ["--api-key=super-secret-key"], "VLLM_API_KEY"),
        ("base", ["--api_key", "super-secret-key"], "VLLM_API_KEY"),
        ("base", ["--api_key=super-secret-key"], "VLLM_API_KEY"),
        ("base", ["--hf-token", "hf_super_secret"], "HF_TOKEN"),
        ("base", ["--hf-token=hf_super_secret"], "HF_TOKEN"),
        ("base", ["--hf_token", "hf_super_secret"], "HF_TOKEN"),
        ("base", ["--hf_token=hf_super_secret"], "HF_TOKEN"),
        ("base", ["--ssl-keyfile", "/tmp/key.pem"], "not supported"),
        ("base", ["--ssl_keyfile", "/tmp/key.pem"], "not supported"),
        ("base", ["--ssl-certfile", "/tmp/cert.pem"], "not supported"),
        ("base", ["--ssl_certfile=/tmp/cert.pem"], "not supported"),
        ("base", ["--ssl-ca-certs", "/tmp/ca.pem"], "not supported"),
        ("base", ["--ssl_ca_certs", "/tmp/ca.pem"], "not supported"),
        ("base", ["--uds", "/tmp/vllm.sock"], "not supported"),
    ],
)
def test_validate_extra_args_conflicting_and_guarded_flags_refused(tmp_path, side, extra, match):
    run_dir, _, _ = _make_run_dir(tmp_path, with_save=True)
    with pytest.raises(ValueError, match=match) as exc_info:
        serve.build_plan(run_dir, side, extra_args=extra, require_vllm=False)
    assert "super-secret-key" not in str(exc_info.value)
    assert "hf_super_secret" not in str(exc_info.value)


def test_validate_extra_args_deduplicates_matching_bf16_and_revision(tmp_path):
    run_dir, _, _ = _make_run_dir(tmp_path, with_save=True)
    plan = serve.build_plan(
        run_dir,
        "base",
        extra_args=["--dtype", "bfloat16", "--dtype=bf16", "--revision", REV_A, f"--tokenizer-revision={REV_A}",
                    "--load-format", "safetensors", "--tensor-parallel-size", "2"],
        require_vllm=False,
    )
    assert plan.server_args.count("--dtype") == 1
    assert plan.server_args.count("--revision") == 1
    assert plan.server_args.count("--tokenizer-revision") == 1
    assert plan.server_args[-4:] == ["--load-format", "safetensors", "--tensor-parallel-size", "2"]


def test_serve_underscore_aliases_and_duplicate_max_num_seqs_enforcement(tmp_path, capsys):
    """Issue #1502: underscore aliases cannot bypass secret guards, profile flag merging, or concurrency caps."""
    run_dir, _, _ = _make_run_dir(tmp_path, with_save=True)

    # 1. CLI dry-run rejects underscore secret flags with zero plaintext leakage in stdout/stderr
    for secret_arg, secret_val in (
        ("--api_key sk-SECRET-1502", "sk-SECRET-1502"),
        ("--api_key=sk-SECRET-1502", "sk-SECRET-1502"),
        ("--hf_token hf_SECRET_1502", "hf_SECRET_1502"),
        ("--hf_token=hf_SECRET_1502", "hf_SECRET_1502"),
    ):
        for cli_argv in (
            ["serve", "--run-dir", str(run_dir), "--side", "base", "--dry-run", f"--vllm-args={secret_arg}"],
            ["serve", "--run-dir", str(run_dir), "--side", "base", "--dry-run", "--", *shlex.split(secret_arg)],
        ):
            rc = cli.main(cli_argv)
            assert rc == 1
            captured = capsys.readouterr()
            assert secret_val not in captured.out
            assert secret_val not in captured.err

    # 2. Duplicate / underscore --max-num-seqs cannot bypass prefix-cache concurrency cap
    for seq_args in (
        ["--max_num_seqs", "256"],
        ["--max_num_seqs=256"],
        ["--max-num-seqs", "4", "--max-num-seqs", "256"],
        ["--max-num-seqs", "4", "--max_num_seqs", "256"],
        ["--max-num-seqs", "4", "--max-num-seqs=256"],
        ["--max_num_seqs=4", "--max_num_seqs=256"],
    ):
        with pytest.raises(ValueError, match="exceeds prefix-cache thrashing cap"):
            serve.build_plan(
                run_dir,
                "edited",
                extra_args=["--max-model-len", "1024", *seq_args],
                prefix_cache_kv_tokens=10240,
                prefix_cache_cap_mode="refuse",
                require_vllm=False,
            )
        clamped_plan = serve.build_plan(
            run_dir,
            "edited",
            extra_args=["--max-model-len", "1024", *seq_args],
            prefix_cache_kv_tokens=10240,
            prefix_cache_cap_mode="clamp",
            require_vllm=False,
        )
        cap = int(clamped_plan.prefix_cache_guard["n_cap_per_replica"])
        assert clamped_plan.prefix_cache_guard["requested_per_replica"] == 256
        assert clamped_plan.prefix_cache_guard["effective_per_replica"] == cap
        assert clamped_plan.prefix_cache_guard["clamped"] is True
        # Exactly one canonical --max-num-seqs flag remains (no stale underscore/duplicate tail)
        seq_tokens = [
            t for t in clamped_plan.server_args
            if serve._normalize_flag_name(serve._split_flag(t)[0]) == "--max-num-seqs"
        ]
        assert seq_tokens == ["--max-num-seqs"]
        assert serve._flag_int(clamped_plan.server_args, "--max-num-seqs") == cap
        assert clamped_plan.record()["launch_parameters"]["max_num_seqs"] == cap

    # 3. Underscore --override_generation_config and --default_chat_template_kwargs strip & merge cleanly
    profile_path = tmp_path / "profile.yaml"
    profile_path.write_text(
        yaml.safe_dump({
            "name": "test-1502",
            "sampling": {"thinking_on": {"temperature": 0.6, "top_p": 0.95}},
            "thinking_toggle": {"thinking_on": {"enable_thinking": True}},
        }),
        encoding="utf-8",
    )
    prof_plan = serve.build_plan(
        run_dir,
        "edited",
        eval_profile=profile_path,
        thinking_mode="on",
        extra_args=[
            "--override_generation_config", '{"temperature": 0.2}',
            '--default_chat_template_kwargs={"enable_thinking": false}',
            "--language_model_only",
        ],
        require_vllm=False,
    )
    assert not any(t.startswith("--override_generation_config") for t in prof_plan.server_args)
    assert not any(t.startswith("--default_chat_template_kwargs") for t in prof_plan.server_args)
    assert prof_plan.server_args.count("--override-generation-config") == 1
    gen_val = json.loads(prof_plan.server_args[prof_plan.server_args.index("--override-generation-config") + 1])
    assert gen_val["temperature"] == pytest.approx(0.2)
    assert gen_val["top_p"] == pytest.approx(0.95)
    assert prof_plan.server_args.count("--default-chat-template-kwargs") == 1
    ct_val = json.loads(prof_plan.server_args[prof_plan.server_args.index("--default-chat-template-kwargs") + 1])
    assert ct_val == {"enable_thinking": False}
    assert prof_plan.language_model_only is True
    assert prof_plan.record()["launch_parameters"]["language_model_only"] is True


def test_quantized_checkpoint_configs_are_refused(tmp_path, monkeypatch):
    """Quantization declared in checkpoint config.json or manifest provenance violates the BF16 policy."""
    # 1. Edited checkpoint with top-level quantization_config
    run_ed, art_ed, _ = _make_run_dir(tmp_path / "ed-q", with_save=False)
    art_ed.mkdir(parents=True)
    (art_ed / "config.json").write_text(
        json.dumps({"model_type": "qwen2", "quantization_config": {"quant_method": "fp8"}}),
        encoding="utf-8",
    )
    (art_ed / "model.safetensors").write_bytes(b"weights")
    m = manifest_mod.load(run_ed)
    sizes = {p.name: p.stat().st_size for p in art_ed.iterdir()}
    append_event(run_ed, m, "save", status="ok", path=str(art_ed), sizes=sizes, hashes=artifact_hashes(art_ed))
    with pytest.raises(ValueError, match="quantization_config"):
        serve.resolve_side(run_ed, "edited")

    # 2. Edited VLM checkpoint with nested text_config.quantization_config
    run_vlm, art_vlm, _ = _make_run_dir(tmp_path / "vlm-q", with_save=False)
    art_vlm.mkdir(parents=True)
    (art_vlm / "config.json").write_text(
        json.dumps({"model_type": "qwen2_vl", "text_config": {"quantization_config": {"quant_method": "awq"}}}),
        encoding="utf-8",
    )
    (art_vlm / "model.safetensors").write_bytes(b"weights")
    m = manifest_mod.load(run_vlm)
    sizes = {p.name: p.stat().st_size for p in art_vlm.iterdir()}
    append_event(run_vlm, m, "save", status="ok", path=str(art_vlm), sizes=sizes, hashes=artifact_hashes(art_vlm))
    with pytest.raises(ValueError, match="text_config.quantization_config"):
        serve.resolve_side(run_vlm, "edited")

    # 3. Local base model with quantization_config
    local_q = tmp_path / "local-q-base"
    local_q.mkdir(parents=True)
    (local_q / "config.json").write_text(
        json.dumps({"model_type": "qwen2", "quantization_config": {"bits": 4}}),
        encoding="utf-8",
    )
    run_lb, _, _ = _make_run_dir(tmp_path / "lb-q", model=str(local_q), revision="local", with_save=False)
    with pytest.raises(ValueError, match="quantization_config"):
        serve.resolve_side(run_lb, "base")

    # 4. Hub base model with quantized config.json in local HF cache
    _populate_hub_cache(
        tmp_path / "hub-q-cache",
        monkeypatch,
        model="org/quant-model",
        revision=REV_A,
        config={"model_type": "qwen2", "quantization_config": {"quant_method": "fp8"}},
    )
    run_hb, _, _ = _make_run_dir(tmp_path / "hb-q", model="org/quant-model", revision=REV_A, with_save=False)
    with pytest.raises(ValueError, match="quantization_config"):
        serve.resolve_side(run_hb, "base")

    # 5. Manifest provenance recording non-BF16 dtype
    run_dt = tmp_path / "prov-fp16"
    m = init_manifest(run_dt, model="org/fp16-model", config="edit")
    update(m, provenance={"source": "org/fp16-model", "revision": REV_A, "dtype": "torch.float16"})
    manifest_mod.write(run_dt, m)
    with pytest.raises(ValueError, match="non-BF16 dtype"):
        serve.resolve_side(run_dt, "base")


def test_ipv6_and_wildcard_host_normalization_and_probe_urls(tmp_path):
    assert serve.normalize_host("[::1]") == "::1"
    assert serve.probe_base_url("0.0.0.0", 8000) == "http://127.0.0.1:8000"
    assert serve.probe_base_url("::", 8000) == "http://[::1]:8000"
    assert serve.probe_base_url("[::1]", 8000) == "http://[::1]:8000"
    assert serve.probe_base_url("192.0.2.5", 8080) == "http://192.0.2.5:8080"

    run_dir, _, _ = _make_run_dir(tmp_path, with_save=False)
    plan = serve.build_plan(run_dir, "base", host="[::1]", port=8050, require_vllm=False)
    assert plan.host == "::1"
    assert plan.endpoint == "http://[::1]:8050/v1"
    assert "--host" in plan.server_args and plan.server_args[plan.server_args.index("--host") + 1] == "::1"

    with pytest.raises(ValueError, match="--port"):
        serve.validate_port(0)
    with pytest.raises(ValueError, match="--port"):
        serve.validate_port(65536)
    with pytest.raises(ValueError, match="--host"):
        serve.normalize_host("   ")


def test_dry_run_works_without_vllm_and_never_writes_record_file(tmp_path, monkeypatch, capsys):
    run_dir, _, _ = _make_run_dir(tmp_path, with_save=False)
    rec = tmp_path / "record.json"
    monkeypatch.setattr(serve.shutil, "which", lambda _name: None)
    monkeypatch.setattr(serve.importlib.util, "find_spec", lambda _name: None)

    code = cli.main([
        "serve", "--run-dir", str(run_dir), "--side", "base",
        "--port", "8123", "--record-file", str(rec),
        "--vllm-args", "--max-model-len 16384",
        "--dry-run", "--", "--tensor-parallel-size", "2",
    ])
    assert code == 0
    assert not rec.exists()
    out = capsys.readouterr().out
    assert "command: vllm serve org/base-model --revision " in out
    assert "--max-model-len 16384 --tensor-parallel-size 2" in out
    record_line = next(line for line in out.splitlines() if line.startswith("record: "))
    parsed = json.loads(record_line[len("record: "):])
    assert parsed["engine"] == "vllm"
    assert parsed["process"] is None
    assert parsed["source"] == {"repo": "org/base-model", "revision": REV_A}


def test_cli_serve_rejects_bad_shell_quoting_and_stray_positionals(tmp_path, capsys):
    run_dir, _, _ = _make_run_dir(tmp_path, with_save=False)
    assert cli.main(["serve", "--run-dir", str(run_dir), "--side", "base", "--vllm-args", "--max-model-len '8"]) == 1
    assert "could not be split" in capsys.readouterr().err

    assert cli.main(["serve", "--run-dir", str(run_dir), "--side", "base", "stray-model"]) == 1
    assert "unexpected positional argument" in capsys.readouterr().err


# ---------------------------------------------------------------------------
# 3. launch_and_verify tests (mocked subprocess & /v1/models)
# ---------------------------------------------------------------------------


def test_launch_and_verify_success_and_atomic_record_write(tmp_path, monkeypatch):
    _populate_hub_cache(tmp_path, monkeypatch)
    run_dir, _, _ = _make_run_dir(tmp_path, with_save=True)
    plan = serve.build_plan(
        run_dir,
        "base",
        port=8200,
        extra_args=["--max-model-len", "32768"],
        require_vllm=False,
    )
    proc = _FakeProc(pid=42420)
    calls = {"n": 0}

    def fake_models(_endpoint):
        calls["n"] += 1
        if calls["n"] == 1:
            return None  # still loading
        if calls["n"] == 2:
            return []  # empty before ready
        return [{"id": "org/base-model", "root": "org/base-model", "owned_by": "vllm", "max_model_len": 32768}]

    launched_proc, record = serve.launch_and_verify(
        plan,
        log=tmp_path / "vllm.log",
        ready_timeout=30.0,
        popen=lambda argv, **kw: proc,
        fetch_models=fake_models,
        fetch_version=lambda _ep: "0.35.0",
        sleep=lambda _s: None,
        is_free=lambda _h, _p: True,
        lock_dir=tmp_path / "locks",
        started_at=lambda pid: 999111 if pid == 42420 else None,
        owns_socket=lambda pid, _h, _p: pid == 42420,
        echo=lambda _msg: None,
    )
    assert launched_proc is proc
    assert record["engine"] == "vllm"
    assert record["version"] == "0.35.0"
    assert record["process"] == {"pid": 42420, "start_ticks": 999111}
    assert record["source"] == {"repo": "org/base-model", "revision": REV_A}
    assert record["verified_models"]["max_model_len"] == 32768
    assert shlex.split(record["server_args"]) == plan.server_args

    rec_path = tmp_path / "records" / "base.json"
    serve.write_record_atomic(rec_path, record)
    assert json.loads(rec_path.read_text(encoding="utf-8")) == record


def test_launch_and_verify_accepts_hub_snapshot_root_and_minimal_models_response(tmp_path, monkeypatch):
    snap = _populate_hub_cache(tmp_path, monkeypatch)
    run_dir, _, _ = _make_run_dir(tmp_path, with_save=False)
    plan = serve.build_plan(run_dir, "base", port=8201, require_vllm=False)

    # Hub cache snapshot matching pinned revision
    snap_root = str(snap)
    _, rec_snap = serve.launch_and_verify(
        plan,
        log=tmp_path / "a.log",
        popen=lambda argv, **kw: _FakeProc(pid=101),
        fetch_models=lambda _ep: [{"id": "org/base-model", "root": snap_root}],
        fetch_version=lambda _ep: None,
        sleep=lambda _s: None,
        is_free=lambda _h, _p: True,
        lock_dir=tmp_path / "locks",
        started_at=lambda _pid: 123,
        owns_socket=lambda _pid, _h, _p: True,
        echo=lambda _msg: None,
    )
    assert rec_snap["verified_models"]["root"] == snap_root

    # Minimal OpenAI /v1/models without `root`
    _, rec_min = serve.launch_and_verify(
        plan,
        log=tmp_path / "b.log",
        popen=lambda argv, **kw: _FakeProc(pid=102),
        fetch_models=lambda _ep: [{"id": "org/base-model"}],
        fetch_version=lambda _ep: None,
        sleep=lambda _s: None,
        is_free=lambda _h, _p: True,
        lock_dir=tmp_path / "locks",
        started_at=lambda _pid: 124,
        owns_socket=lambda _pid, _h, _p: True,
        echo=lambda _msg: None,
    )
    assert rec_min["verified_models"] == {"id": "org/base-model"}


@pytest.mark.parametrize(
    "models_payload,match",
    [
        ([{"id": "wrong/model", "root": "org/base-model"}], "not the 'org/base-model'"),
        ([{"id": "org/base-model", "root": "other/model"}], "does not match expected model"),
        (
            [{"id": "org/base-model", "root": f"/cache/models--org--base-model/snapshots/{REV_B}"}],
            "not the pinned revision",
        ),
        ([{"id": "org/base-model", "root": "org/base-model", "revision": REV_B}], "reports revision"),
        ([{"id": "org/base-model", "root": "org/base-model", "model_revision": REV_B}], "reports revision"),
        ([{"id": "org/base-model", "root": "org/base-model", "max_model_len": 8192}], "max_model_len=8192"),
        ([{"id": "org/base-model", "root": "org/base-model", "quantization": "fp8"}], "quantization"),
        ([{"id": "org/base-model", "root": ""}], "invalid root"),
    ],
)
def test_launch_and_verify_stops_process_on_mismatch(tmp_path, monkeypatch, models_payload, match):
    _populate_hub_cache(tmp_path, monkeypatch)
    run_dir, _, _ = _make_run_dir(tmp_path, with_save=False)
    plan = serve.build_plan(
        run_dir,
        "base",
        port=8202,
        extra_args=["--max-model-len", "32768"],
        require_vllm=False,
    )
    proc = _FakeProc(pid=777)
    with pytest.raises(RuntimeError, match=match):
        serve.launch_and_verify(
            plan,
            log=tmp_path / "vllm.log",
            popen=lambda argv, **kw: proc,
            fetch_models=lambda _ep: models_payload,
            fetch_version=lambda _ep: None,
            sleep=lambda _s: None,
            is_free=lambda _h, _p: True,
            lock_dir=tmp_path / "locks",
            started_at=lambda _pid: 123,
            owns_socket=lambda _pid, _h, _p: True,
            echo=lambda _msg: None,
        )
    assert proc._terminated is True


def test_launch_and_verify_stops_process_when_socket_not_owned(tmp_path):
    run_dir, _, _ = _make_run_dir(tmp_path, with_save=False)
    plan = serve.build_plan(run_dir, "base", port=8202, require_vllm=False)
    proc = _FakeProc(pid=778)
    with pytest.raises(RuntimeError, match="not owned by the launched vLLM process"):
        serve.launch_and_verify(
            plan,
            log=tmp_path / "not-owned.log",
            popen=lambda argv, **kw: proc,
            fetch_models=lambda _ep: [{"id": "org/base-model", "root": "org/base-model"}],
            fetch_version=lambda _ep: None,
            sleep=lambda _s: None,
            is_free=lambda _h, _p: True,
            lock_dir=tmp_path / "locks",
            started_at=lambda _pid: 123,
            owns_socket=lambda _pid, _h, _p: False,
            echo=lambda _msg: None,
        )
    assert proc._terminated is True


def test_launch_and_verify_stops_process_when_hub_config_missing_or_quantized(tmp_path, monkeypatch):
    # Empty HF cache: config.json not present -> stops spawned server and fails cleanly
    empty_cache = tmp_path / "empty-cache"
    empty_cache.mkdir()
    monkeypatch.setenv("HF_HUB_CACHE", str(empty_cache))
    run_dir, _, _ = _make_run_dir(tmp_path, with_save=False)
    plan = serve.build_plan(run_dir, "base", port=8209, require_vllm=False)
    proc_missing = _FakeProc(pid=779)
    with pytest.raises(RuntimeError, match="could not locate config.json"):
        serve.launch_and_verify(
            plan,
            log=tmp_path / "missing-cfg.log",
            popen=lambda argv, **kw: proc_missing,
            fetch_models=lambda _ep: [{"id": "org/base-model", "root": "org/base-model"}],
            fetch_version=lambda _ep: None,
            sleep=lambda _s: None,
            is_free=lambda _h, _p: True,
            lock_dir=tmp_path / "locks",
            started_at=lambda _pid: 123,
            owns_socket=lambda _pid, _h, _p: True,
            echo=lambda _msg: None,
        )
    assert proc_missing._terminated is True

    # Quantized config.json downloaded by vLLM into HF cache during launch -> stops server and fails cleanly
    proc_quant = _FakeProc(pid=780)

    def fetch_and_download_quant_cfg(_ep):
        snap = empty_cache / "models--org--base-model" / "snapshots" / REV_A
        snap.mkdir(parents=True, exist_ok=True)
        (snap / "config.json").write_text(
            json.dumps({"model_type": "qwen2", "quantization_config": {"quant_method": "fp8"}}),
            encoding="utf-8",
        )
        return [{"id": "org/base-model", "root": "org/base-model"}]

    with pytest.raises(RuntimeError, match="quantization_config"):
        serve.launch_and_verify(
            plan,
            log=tmp_path / "quant-cfg.log",
            popen=lambda argv, **kw: proc_quant,
            fetch_models=fetch_and_download_quant_cfg,
            fetch_version=lambda _ep: None,
            sleep=lambda _s: None,
            is_free=lambda _h, _p: True,
            lock_dir=tmp_path / "locks",
            started_at=lambda _pid: 124,
            owns_socket=lambda _pid, _h, _p: True,
            echo=lambda _msg: None,
        )
    assert proc_quant._terminated is True


def test_launch_and_verify_stops_process_on_timeout_early_exit_and_toctou(tmp_path):
    run_dir, artifacts, _ = _make_run_dir(tmp_path, with_save=True)
    base_plan = serve.build_plan(run_dir, "base", port=8203, require_vllm=False)

    # Timeout stops process
    proc_timeout = _FakeProc(pid=801)
    with pytest.raises(RuntimeError, match="did not become ready"):
        serve.launch_and_verify(
            base_plan,
            log=tmp_path / "timeout.log",
            ready_timeout=2.0,
            popen=lambda argv, **kw: proc_timeout,
            fetch_models=lambda _ep: None,
            sleep=lambda _s: None,
            is_free=lambda _h, _p: True,
            lock_dir=tmp_path / "locks",
            echo=lambda _msg: None,
        )
    assert proc_timeout._terminated is True

    # Early exit
    proc_early = _FakeProc(pid=802, exit_after=1, returncode=2)
    with pytest.raises(RuntimeError, match="exited early with code 2"):
        serve.launch_and_verify(
            base_plan,
            log=tmp_path / "early.log",
            ready_timeout=10.0,
            popen=lambda argv, **kw: proc_early,
            fetch_models=lambda _ep: None,
            sleep=lambda _s: None,
            is_free=lambda _h, _p: True,
            lock_dir=tmp_path / "locks",
            echo=lambda _msg: None,
        )

    # TOCTOU before launch: edited weights modified after build_plan() and before launch_and_verify()
    prelaunch_plan = serve.build_plan(run_dir, "edited", port=8204, require_vllm=False)
    (artifacts / "model.safetensors").write_bytes(b"changed-before-launch!!")
    spawned_before: list[list[str]] = []
    with pytest.raises(RuntimeError, match="changed after verification and before vLLM launched"):
        serve.launch_and_verify(
            prelaunch_plan,
            log=tmp_path / "toctou-pre.log",
            ready_timeout=10.0,
            popen=lambda argv, **kw: spawned_before.append(argv),
            fetch_models=lambda _ep: [{"id": str(artifacts.resolve()), "root": str(artifacts.resolve())}],
            fetch_version=lambda _ep: None,
            sleep=lambda _s: None,
            is_free=lambda _h, _p: True,
            lock_dir=tmp_path / "locks",
            echo=lambda _msg: None,
        )
    assert spawned_before == []

    # Restore original verified weights before testing TOCTOU during load
    run_dir2, artifacts2, _ = _make_run_dir(tmp_path / "toctou-during", with_save=True)
    edited_plan = serve.build_plan(run_dir2, "edited", port=8204, require_vllm=False)
    proc_toctou = _FakeProc(pid=803)

    def mutating_models(_ep):
        (artifacts2 / "model.safetensors").write_bytes(b"changed-during-load!")
        return [{"id": str(artifacts2.resolve()), "root": str(artifacts2.resolve())}]

    with pytest.raises(RuntimeError, match="changed while vLLM was loading"):
        serve.launch_and_verify(
            edited_plan,
            log=tmp_path / "toctou.log",
            ready_timeout=10.0,
            popen=lambda argv, **kw: proc_toctou,
            fetch_models=mutating_models,
            fetch_version=lambda _ep: None,
            sleep=lambda _s: None,
            is_free=lambda _h, _p: True,
            lock_dir=tmp_path / "locks",
            owns_socket=lambda _pid, _h, _p: True,
            echo=lambda _msg: None,
        )
    assert proc_toctou._terminated is True


def test_launch_and_verify_refuses_busy_port_and_lock_contention(tmp_path):
    run_dir, _, _ = _make_run_dir(tmp_path, with_save=False)
    plan = serve.build_plan(run_dir, "base", port=8205, require_vllm=False)
    spawned = []

    with pytest.raises(RuntimeError, match="already taken"):
        serve.launch_and_verify(
            plan,
            log=tmp_path / "busy.log",
            popen=lambda argv, **kw: spawned.append(argv),
            is_free=lambda _h, _p: False,
            lock_dir=tmp_path / "locks",
            echo=lambda _msg: None,
        )
    assert spawned == []

    # Active port lock blocks concurrent launcher
    import fcntl

    lock_dir = tmp_path / "locks"
    lock_dir.mkdir(exist_ok=True)
    lock_path = lock_dir / f"ablator-vllm-server-{plan.port}.lock"
    lock_path.touch()
    with open(lock_path, "rb") as held:
        fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(RuntimeError, match="another `ablator serve`"):
            serve.launch_and_verify(
                plan,
                log=tmp_path / "locked.log",
                popen=lambda argv, **kw: spawned.append(argv),
                is_free=lambda _h, _p: True,
                lock_dir=lock_dir,
                echo=lambda _msg: None,
            )
    assert spawned == []


def test_cli_serve_stops_process_if_record_write_fails(tmp_path, monkeypatch, capsys):
    run_dir, _, _ = _make_run_dir(tmp_path, with_save=False)
    proc = _FakeProc(pid=9999)
    plan = serve.build_plan(run_dir, "base", port=8206, require_vllm=False)
    monkeypatch.setattr(serve, "build_plan", lambda *a, **kw: plan)
    monkeypatch.setattr(serve, "launch_and_verify", lambda *a, **kw: (proc, plan.record(proc, start_ticks=55)))

    def fail_write(_path, _rec):
        raise OSError("disk full")

    monkeypatch.setattr(serve, "write_record_atomic", fail_write)
    code = cli.main(["serve", "--run-dir", str(run_dir), "--side", "base", "--record-file", str(tmp_path / "rec.json")])
    assert code == 1
    assert proc._terminated is True
    assert "disk full" in capsys.readouterr().err


# ---------------------------------------------------------------------------
# 4. read_server_record & `ablator agentic --server-record` with engine=vllm
# ---------------------------------------------------------------------------


def test_agentic_reads_vllm_server_record_and_verifies_live_models_and_process(monkeypatch, tmp_path):
    run_dir = tmp_path / "run"
    init_manifest(run_dir, model="org/base-model", config="agentic")
    monkeypatch.setattr(subprocess, "run", lambda cmd, **kw: subprocess.CompletedProcess(cmd, 0, "", ""))

    rec_data = {
        "engine": "vllm",
        "version": "0.35.0",
        "commit": "c" * 40,
        "gpu_archs": "86",
        "gguf": None,
        "model": "org/base-model",
        "served_model_name": "org/base-model",
        "side": "base",
        "source": {"repo": "org/base-model", "revision": REV_A},
        "process": {"pid": 4321, "start_ticks": 888},
        "server_args": (
            f"--revision {REV_A} --tokenizer-revision {REV_A} --dtype bfloat16 "
            "--host 0.0.0.0 --port 8000 --served-model-name org/base-model --max-model-len 32768"
        ),
    }
    rec = tmp_path / "vllm.json"
    rec.write_text(json.dumps(rec_data), encoding="utf-8")

    live_entries = [{"id": "org/base-model", "root": "org/base-model", "owned_by": "vllm", "max_model_len": 32768}]
    started = {4321: 888}
    owns = [True]
    monkeypatch.setattr(cli, "live_server_model_entries", lambda endpoint: live_entries)
    monkeypatch.setattr(cli, "process_started_at", lambda pid: started.get(pid))
    monkeypatch.setattr(cli, "process_owns_endpoint", lambda pid, _ep: owns[0] and pid == 4321)
    # vLLM must never probe llama.cpp's /props or Strata's /v1/telemetry
    monkeypatch.setattr(cli, "live_server_props", lambda _ep: pytest.fail("/props read for vLLM"))
    monkeypatch.setattr(cli, "live_server_instance", lambda _ep: pytest.fail("/v1/telemetry read for vLLM"))

    base_cmd = ["agentic", "--model", "org/base-model", "--run-dir", str(run_dir), "--runner", "bfcl", "--tasks", "logic"]
    assert cli.main([*base_cmd, "--server-record", str(rec)]) == 0
    server = yaml.safe_load((run_dir / "manifest.yaml").read_text(encoding="utf-8"))["events"][-1]["details"]["server"]
    assert server["engine"]["engine"] == "vllm"
    assert server["engine"]["version"] == "0.35.0"
    assert server["engine"]["source"] == {"repo": "org/base-model", "revision": REV_A}
    assert server["args"] == shlex.split(rec_data["server_args"])

    # Wildcard 0.0.0.0 checks: local IPv4 allowed, IPv6 / remote / localhost refused
    monkeypatch.setattr(cli, "is_local_address", lambda name: name in {"127.0.0.1", "192.0.2.5"})
    assert cli.main([*base_cmd, "--server-record", str(rec), "--endpoint", "http://192.0.2.5:8000/v1"]) == 0
    assert cli.main([*base_cmd, "--server-record", str(rec), "--endpoint", "http://192.0.2.7:8000/v1"]) == 1
    assert cli.main([*base_cmd, "--server-record", str(rec), "--endpoint", "http://[::1]:8000/v1"]) == 1
    assert cli.main([*base_cmd, "--server-record", str(rec), "--endpoint", "http://localhost:8000/v1"]) == 1

    # Wildcard :: allows local IPv6 too
    rec.write_text(json.dumps({**rec_data, "server_args": rec_data["server_args"].replace("0.0.0.0", "::")}))
    monkeypatch.setattr(cli, "is_local_address", lambda name: name in {"127.0.0.1", "::1"})
    assert cli.main([*base_cmd, "--server-record", str(rec), "--endpoint", "http://[::1]:8000/v1"]) == 0
    rec.write_text(json.dumps(rec_data))

    # Conflicting --server-args refused
    assert cli.main([*base_cmd, "--server-record", str(rec), "--server-args", "--max-model-len 16384"]) == 1

    # Dead / recycled PID refused
    started[4321] = 999
    assert cli.main([*base_cmd, "--server-record", str(rec)]) == 1
    started[4321] = 888

    # Alive PID that does NOT own the listening socket on the endpoint port is refused
    owns[0] = False
    assert cli.main([*base_cmd, "--server-record", str(rec)]) == 1
    owns[0] = True

    # Live model mismatch refused (wrong id, wrong root, wrong revision, wrong max_model_len, unreachable)
    for bad in (
        [{"id": "other/model", "root": "org/base-model"}],
        [{"id": "org/base-model", "root": "other/model"}],
        [{"id": "org/base-model", "root": "org/base-model", "revision": REV_B}],
        [{"id": "org/base-model", "root": "org/base-model", "max_model_len": 16384}],
        None,
    ):
        monkeypatch.setattr(cli, "live_server_model_entries", lambda _ep, b=bad: b)
        assert cli.main([*base_cmd, "--server-record", str(rec)]) == 1
    monkeypatch.setattr(cli, "live_server_model_entries", lambda _ep: live_entries)

    # Tampered record inconsistencies refused (non-BF16 dtype, mismatched tokenizer-revision, mismatched revision)
    for bad_record in (
        {**rec_data, "server_args": rec_data["server_args"].replace("bfloat16", "float16")},
        {**rec_data, "server_args": rec_data["server_args"].replace(f"--tokenizer-revision {REV_A}", f"--tokenizer-revision {REV_B}")},
        {**rec_data, "source": {"repo": "org/base-model", "revision": REV_B}},
        {**rec_data, "server_args": rec_data["server_args"] + " --port 9999"},
        {**rec_data, "server_args": rec_data["server_args"] + " --api-key leaked-token"},
        {**rec_data, "server_args": rec_data["server_args"] + " --api-key=leaked-token"},
        {**rec_data, "server_args": rec_data["server_args"] + " --api_key leaked-token"},
        {**rec_data, "server_args": rec_data["server_args"] + " --api_key=leaked-token"},
        {**rec_data, "server_args": rec_data["server_args"] + " --hf-token hf_leaked_token"},
        {**rec_data, "server_args": rec_data["server_args"] + " --hf-token=hf_leaked_token"},
        {**rec_data, "server_args": rec_data["server_args"] + " --hf_token hf_leaked_token"},
        {**rec_data, "server_args": rec_data["server_args"] + " --hf_token=hf_leaked_token"},
        {**rec_data, "server_args": rec_data["server_args"] + " --hf-token"},
        {**rec_data, "server_args": rec_data["server_args"] + " --hf_token"},
        {**rec_data, "server_args": rec_data["server_args"] + " --load-format dummy"},
        {**rec_data, "server_args": rec_data["server_args"] + " --load_format dummy"},
        {**rec_data, "server_args": rec_data["server_args"] + " --hf-config-path /tmp/cfg"},
        {**rec_data, "server_args": rec_data["server_args"] + " --hf_config_path /tmp/cfg"},
        {**rec_data, "server_args": rec_data["server_args"] + ' --hf-overrides \'{"quantization_config":{"bits":4}}\''},
        {**rec_data, "server_args": rec_data["server_args"] + ' --hf_overrides \'{"quantization_config":{"bits":4}}\''},
        {**rec_data, "launch_parameters": {"max_model_len": 1024}},
        {**rec_data, "launch_parameters": ["not-a-dict"]},
        {**rec_data, "launch_parameters": {"max_model_len": True}},
        {
            **rec_data,
            "source": {"repo": "org/base-model", "revision": "main"},
            "server_args": rec_data["server_args"].replace(REV_A, "main"),
        },
    ):
        rec.write_text(json.dumps(bad_record), encoding="utf-8")
        assert cli.main([*base_cmd, "--server-record", str(rec)]) == 1
        last_err = yaml.safe_load((run_dir / "manifest.yaml").read_text(encoding="utf-8"))["events"][-1]["details"]["error"]
        assert "leaked-token" not in last_err
        assert "hf_leaked_token" not in last_err


def test_verify_vllm_record_verifies_launch_parameters_only_max_model_len_against_live_server():
    """Issue #1502: launch_parameters.max_model_len without --max-model-len is checked against live /v1/models."""
    recorded = [
        "--revision", REV_A,
        "--tokenizer-revision", REV_A,
        "--dtype", "bfloat16",
        "--host", "127.0.0.1",
        "--port", "8000",
        "--served-model-name", "Qwen/Qwen4-27B",
    ]
    base_data = {
        "engine": "vllm",
        "model": "Qwen/Qwen4-27B",
        "served_model_name": "Qwen/Qwen4-27B",
        "side": "base",
        "source": {"repo": "Qwen/Qwen4-27B", "revision": REV_A},
        "server_args": shlex.join(recorded),
        "launch_parameters": {"max_model_len": 1024},
    }

    parsed = serve.verify_vllm_record_fields(base_data, recorded, path="vllm.json")
    assert parsed["expected_max_model_len"] == 1024
    assert parsed["require_max_model_len"] is True

    # Live server omitting max_model_len (or reporting None) must fail closed when only launch_parameters supplies it.
    for unconfirmed_entry in (
        {"id": "Qwen/Qwen4-27B", "root": "Qwen/Qwen4-27B"},
        {"id": "Qwen/Qwen4-27B", "root": "Qwen/Qwen4-27B", "max_model_len": None},
    ):
        with pytest.raises(ValueError, match="did not report max_model_len"):
            serve.verify_vllm_record(
                base_data,
                recorded,
                path="vllm.json",
                endpoint="http://127.0.0.1:8000/v1",
                fetch_models=lambda _ep, entry=unconfirmed_entry: [entry],
            )

    # Corroborated --max-model-len in server_args does not require live max_model_len when omitted.
    recorded_with_flag = [*recorded, "--max-model-len", "1024"]
    parsed_with_flag = serve.verify_vllm_record_fields(
        {**base_data, "server_args": shlex.join(recorded_with_flag)},
        recorded_with_flag,
        path="vllm.json",
    )
    assert parsed_with_flag["require_max_model_len"] is False
    verified_flag = serve.verify_vllm_record(
        {**base_data, "server_args": shlex.join(recorded_with_flag)},
        recorded_with_flag,
        path="vllm.json",
        endpoint="http://127.0.0.1:8000/v1",
        fetch_models=lambda _ep: [{"id": "Qwen/Qwen4-27B", "root": "Qwen/Qwen4-27B"}],
    )
    assert verified_flag is not None
    assert verified_flag["id"] == "Qwen/Qwen4-27B"

    # Live server reporting higher max_model_len=4096 must fail verification (cannot silently suppress QSA warning).
    with pytest.raises(ValueError, match="max_model_len=4096"):
        serve.verify_vllm_record(
            base_data,
            recorded,
            path="vllm.json",
            endpoint="http://127.0.0.1:8000/v1",
            fetch_models=lambda _ep: [{"id": "Qwen/Qwen4-27B", "root": "Qwen/Qwen4-27B", "max_model_len": 4096}],
        )

    # Matching live max_model_len=1024 succeeds.
    verified = serve.verify_vllm_record(
        base_data,
        recorded,
        path="vllm.json",
        endpoint="http://127.0.0.1:8000/v1",
        fetch_models=lambda _ep: [{"id": "Qwen/Qwen4-27B", "root": "Qwen/Qwen4-27B", "max_model_len": 1024}],
    )
    assert verified is not None
    assert verified["max_model_len"] == 1024

    # Non-dict launch_parameters and non-positive / boolean max_model_len fail closed.
    for bad_lp in ("bad", 1024, ["bad"], True, {"max_model_len": True}, {"max_model_len": 0}, {"max_model_len": -1}, {"max_model_len": "1024"}):
        with pytest.raises(ValueError, match="launch_parameters"):
            serve.verify_vllm_record_fields({**base_data, "launch_parameters": bad_lp}, recorded, path="vllm.json")


def test_agentic_refuses_side_mismatch_with_vllm_server_record(monkeypatch, tmp_path):
    run_dir = tmp_path / "run"
    init_manifest(run_dir, model="org/base-model", config="agentic")
    configs = tmp_path / "configs"
    (configs / "eval").mkdir(parents=True)
    (configs / "eval" / "default.yaml").write_text(
        yaml.safe_dump({"capability": {"agent_environment": {"enabled": True, "agent": "terminus-2", "environment": "docker"}}}),
        encoding="utf-8",
    )
    monkeypatch.setattr(subprocess, "run", lambda cmd, **kw: pytest.fail("harness should not run on side mismatch"))
    rec = tmp_path / "base.json"
    rec.write_text(json.dumps({
        "engine": "vllm",
        "model": "org/base-model",
        "served_model_name": "org/base-model",
        "side": "base",
        "source": {"repo": "org/base-model", "revision": REV_A},
        "process": {"pid": 4321, "start_ticks": 888},
        "server_args": f"--revision {REV_A} --tokenizer-revision {REV_A} --dtype bfloat16 --host 127.0.0.1 --port 8000 --served-model-name org/base-model",
    }), encoding="utf-8")
    monkeypatch.setattr(cli, "process_started_at", lambda pid: 888 if pid == 4321 else None)
    monkeypatch.setattr(cli, "process_owns_endpoint", lambda pid, _ep: pid == 4321)
    monkeypatch.setattr(cli, "live_server_model_entries", lambda _ep: [{"id": "org/base-model", "root": "org/base-model"}])

    code = cli.main([
        "agentic", "--model", str(run_dir / "artifacts"), "--run-dir", str(run_dir),
        "--runner", "harbor", "--side", "edited", "--config-root", str(configs),
        "--server-record", str(rec),
    ])
    assert code == 1
    last = yaml.safe_load((run_dir / "manifest.yaml").read_text(encoding="utf-8"))["events"][-1]
    assert last["status"] == "error"
    assert "--side base" in last["details"]["error"] and "--side edited" in last["details"]["error"]


# ---------------------------------------------------------------------------
# 5. publish.py integration tests for vLLM server records
# ---------------------------------------------------------------------------


def test_publish_server_settings_and_served_as_for_vllm():
    base_engine = {
        "engine": "vllm",
        "version": "0.35.0",
        "commit": "c" * 40,
        "gpu_archs": "86",
        "gguf": None,
        "source": {"repo": "org/base", "revision": REV_A},
    }
    edited_engine = {
        **base_engine,
        "source": {"repo": "/run/artifacts", "revision": "sha256:deadbeef"},
    }
    base_side = {
        "server": {
            "model_id": "org/base",
            "engine": base_engine,
            "args": [
                "--revision", REV_A,
                "--tokenizer-revision", REV_A,
                "--dtype", "bfloat16",
                "--host", "127.0.0.1",
                "--port", "8000",
                "--served-model-name", "org/base",
                "--max-model-len", "32768",
            ],
        }
    }
    edited_side = {
        "server": {
            "model_id": "/run/artifacts",
            "engine": edited_engine,
            "args": [
                "--dtype", "bfloat16",
                "--host", "127.0.0.1",
                "--port", "8001",
                "--served-model-name", "/run/artifacts",
                "--max-model-len", "32768",
            ],
        }
    }
    assert publish.server_settings(base_side) == publish.server_settings(edited_side)
    # Direct weights (no GGUF conversion): served_as returns None so card does not claim converted files.
    assert publish.served_as(edited_side) is None
    # Different vLLM wheel version fails comparison even when commit is None.
    wheel_v1 = {**base_side, "server": {**base_side["server"], "engine": {**base_engine, "commit": None, "version": "0.35.0"}}}
    wheel_v2 = {**edited_side, "server": {**edited_side["server"], "engine": {**edited_engine, "commit": None, "version": "0.36.0"}}}
    assert publish.server_settings(wheel_v1) != publish.server_settings(wheel_v2)
    # Different max-model-len fails comparison.
    shorter = {**edited_side, "server": {**edited_side["server"], "args": [*edited_side["server"]["args"][:-1], "16384"]}}
    assert publish.server_settings(base_side) != publish.server_settings(shorter)
    # Mismatched tokenizer-revision is NOT dropped and fails comparison.
    bad_tok = {
        **base_side,
        "server": {
            **base_side["server"],
            "args": [
                "--revision", REV_A,
                "--tokenizer-revision", REV_B,
                "--dtype", "bfloat16",
                "--host", "127.0.0.1",
                "--port", "8000",
                "--served-model-name", "org/base",
                "--max-model-len", "32768",
            ],
        },
    }
    assert publish.server_settings(bad_tok) != publish.server_settings(edited_side)


def test_publish_accepts_relative_local_base_served_with_resolved_path(tmp_path, monkeypatch):
    """A local base named by a relative path in manifest.yaml still pairs cleanly in publish.agentic_evidence."""
    local_base = tmp_path / "models" / "my-base"
    _write_fake_weights(local_base)
    other_base = tmp_path / "models" / "other-base"
    _write_fake_weights(other_base)

    monkeypatch.chdir(tmp_path)
    rel_base = "models/my-base"
    run_dir, artifacts, _ = _make_run_dir(
        tmp_path, model=rel_base, revision="local", with_save=True, save_model_on_event=False,
    )
    base_plan = serve.build_plan(
        run_dir, "base", port=8300, extra_args=["--max-model-len", "8192"], require_vllm=False,
    )
    edited_plan = serve.build_plan(
        run_dir, "edited", port=8301, extra_args=["--max-model-len", "8192"], require_vllm=False,
    )
    assert base_plan.target.source_repo == str(local_base.resolve())
    assert base_plan.target.source_revision == "local"

    for side_name, score in (("base", 0.50), ("edited", 0.55)):
        folder = run_dir / "agentic" / side_name
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "agentic_evalscope.json").write_text(
            json.dumps({
                "record_id": f"rec-{side_name}",
                "scores": {"aa_lcr": {"name": "aa_lcr", "metrics": [{"name": "acc", "score": score, "num": 50}]}},
            }),
            encoding="utf-8",
        )

    m = manifest_mod.load(run_dir)
    base_engine = base_plan.record()
    edited_engine = edited_plan.record()
    events = list(m["events"]) + [
        {
            "event": "agentic",
            "status": "ok",
            "details": {
                "runner": "evalscope",
                "side": "base",
                "model": rel_base,
                "model_path": str(local_base.resolve()),
                "record_id": "rec-base",
                "tasks": ["aa_lcr"],
                "server": {"model_id": base_plan.served_model_name, "args": base_plan.server_args, "engine": base_engine},
            },
        },
        {
            "event": "agentic",
            "status": "ok",
            "details": {
                "runner": "evalscope",
                "side": "edited",
                "model": str(artifacts),
                "model_path": str(artifacts.resolve()),
                "record_id": "rec-edited",
                "tasks": ["aa_lcr"],
                "server": {"model_id": edited_plan.served_model_name, "args": edited_plan.server_args, "engine": edited_engine},
            },
        },
    ]

    # Even when publish runs from another cwd, model_path + resolved source.repo match cleanly.
    other_cwd = tmp_path / "elsewhere"
    other_cwd.mkdir()
    monkeypatch.chdir(other_cwd)
    base_name, base_rev = publish.artifact_base(m)
    assert (base_name, base_rev) == (rel_base, "local")
    evidence = publish.agentic_evidence(run_dir, {**m, "events": events}, base_name, base_rev)
    assert evidence["read_as"] == {"evalscope": "shown"}
    assert evidence["rows"] == [("aa_lcr", 0.50, 0.55, None, None, None)]

    # A server that loaded a different local directory is still rejected.
    wrong_events = [
        *events[:-2],
        {
            **events[-2],
            "details": {
                **events[-2]["details"],
                "server": {
                    **events[-2]["details"]["server"],
                    "engine": {**base_engine, "source": {"repo": str(other_base.resolve()), "revision": "local"}},
                },
            },
        },
        events[-1],
    ]
    bad_evidence = publish.agentic_evidence(run_dir, {**m, "events": wrong_events}, base_name, base_rev)
    assert bad_evidence["rows"] == []
    assert "another checkpoint" in bad_evidence["read_as"]["evalscope"]


# ---------------------------------------------------------------------------
# 6. End-to-end live mock HTTP vLLM server -> ablator serve -> agentic -> publish
# ---------------------------------------------------------------------------


MOCK_VLLM_SCRIPT = """#!{python}
import http.server
import json
import os
import signal
import sys


def main():
    args = sys.argv[1:]
    if not args or args[0] != "serve":
        sys.exit(2)
    model = args[1]
    flags = args[2:]

    def get_flag(name, default=None):
        for i, tok in enumerate(flags):
            if tok == name and i + 1 < len(flags):
                return flags[i + 1]
            if tok.startswith(name + "="):
                return tok.split("=", 1)[1]
        return default

    host = get_flag("--host", "127.0.0.1")
    port = int(get_flag("--port", "8000"))
    served_name = get_flag("--served-model-name", model)
    revision = get_flag("--revision")
    max_len = get_flag("--max-model-len")
    allowed_keys = [k.strip() for k in os.environ.get("VLLM_API_KEY", "").split(",") if k.strip()]

    entry = {{"id": served_name, "object": "model", "owned_by": "vllm", "root": model}}
    if revision is not None:
        entry["revision"] = revision
    if max_len is not None:
        entry["max_model_len"] = int(max_len)

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            if allowed_keys:
                auth = self.headers.get("Authorization", "")
                if not any(auth == f"Bearer {{k}}" for k in allowed_keys):
                    self.send_response(401)
                    self.end_headers()
                    return
            if self.path == "/v1/models":
                body = json.dumps({{"object": "list", "data": [entry]}}).encode("utf-8")
            elif self.path == "/version":
                body = json.dumps({{"version": "0.35.0-mock"}}).encode("utf-8")
            elif self.path == "/health":
                body = b""
            else:
                self.send_response(404)
                self.end_headers()
                return
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format, *args):
            pass

    server = http.server.ThreadingHTTPServer((host, port), Handler)

    def handle_term(_sig, _frame):
        raise SystemExit(0)

    signal.signal(signal.SIGTERM, handle_term)
    try:
        server.serve_forever()
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
"""


def test_end_to_end_live_mock_vllm_server_through_agentic_and_publish(tmp_path, monkeypatch):
    """Real subprocess + real HTTP `/v1/models` + real `/proc/<pid>/stat` end-to-end across base & edited."""
    _populate_hub_cache(tmp_path, monkeypatch, model="org/base-model", revision=REV_A)
    run_dir, artifacts, _ = _make_run_dir(tmp_path, model="org/base-model", revision=REV_A, with_save=True)
    mock_bin = tmp_path / "mock-vllm"
    mock_bin.write_text(MOCK_VLLM_SCRIPT.format(python=sys.executable), encoding="utf-8")
    mock_bin.chmod(mock_bin.stat().st_mode | stat.S_IXUSR)

    port_base = _free_port()
    port_edited = _free_port()
    if port_edited == port_base:
        port_edited = _free_port()
    base_rec = tmp_path / "base-record.json"
    edited_rec = tmp_path / "edited-record.json"

    pids: list[int] = []
    try:
        assert cli.main([
            "serve", "--run-dir", str(run_dir), "--side", "base",
            "--host", "127.0.0.1", "--port", str(port_base),
            "--vllm-bin", str(mock_bin),
            "--vllm-args", "--max-model-len 32768",
            "--record-file", str(base_rec),
            "--ready-timeout", "30",
            "--background",
        ]) == 0
        base_data = json.loads(base_rec.read_text(encoding="utf-8"))
        pids.append(base_data["process"]["pid"])

        assert cli.main([
            "serve", "--run-dir", str(run_dir), "--side", "edited",
            "--host", "127.0.0.1", "--port", str(port_edited),
            "--served-model-name", "edited-live",
            "--vllm-bin", str(mock_bin),
            "--vllm-args", "--max-model-len 32768",
            "--record-file", str(edited_rec),
            "--ready-timeout", "30",
            "--background",
        ]) == 0
        edited_data = json.loads(edited_rec.read_text(encoding="utf-8"))
        pids.append(edited_data["process"]["pid"])

        assert base_data["engine"] == "vllm" and base_data["version"] == "0.35.0-mock"
        assert base_data["process"]["start_ticks"] == serve.process_started_at(base_data["process"]["pid"])
        assert edited_data["engine"] == "vllm" and edited_data["version"] == "0.35.0-mock"
        assert edited_data["process"]["start_ticks"] == serve.process_started_at(edited_data["process"]["pid"])

        # Now run `ablator agentic` against both live servers with real `/v1/models` and `/proc/<pid>/stat` checks.
        configs = tmp_path / "configs"
        (configs / "eval").mkdir(parents=True)
        (configs / "eval" / "default.yaml").write_text(
            yaml.safe_dump({
                "capability": {
                    "gen_kwargs": "max_new_tokens=1024",
                    "long_context": {
                        "enabled": True,
                        "harness": "evalscope",
                        "benchmark": "aa_lcr",
                        "judge_model": "judge/m",
                        "gen_kwargs": "max_tokens=1024",
                    },
                },
            }),
            encoding="utf-8",
        )

        # Fake evalscope execution writing a valid report json into the work-dir.
        scores_by_model = {"org/base-model": 0.42, "edited-live": 0.45}

        def fake_evalscope(cmd, **kw):
            work_dir = Path(cmd[cmd.index("--work-dir") + 1])
            model_arg = cmd[cmd.index("--model") + 1]
            report_dir = work_dir / "reports" / "m"
            report_dir.mkdir(parents=True, exist_ok=True)
            (report_dir / "aa_lcr.json").write_text(
                json.dumps({
                    "name": "aa_lcr",
                    "metrics": [{"name": "acc", "score": scores_by_model[model_arg], "num": 100}],
                }),
                encoding="utf-8",
            )
            return subprocess.CompletedProcess(cmd, 0, "", "")

        monkeypatch.setattr(subprocess, "run", fake_evalscope)

        assert cli.main([
            "agentic", "--run-dir", str(run_dir), "--side", "base", "--runner", "evalscope",
            "--model", "org/base-model", "--tasks", "aa_lcr", "--no-timestamp",
            "--config-root", str(configs),
            "--judge-api-url", "http://127.0.0.1:9999/v1",
            "--endpoint", f"http://127.0.0.1:{port_base}/v1",
            "--server-record", str(base_rec),
        ]) == 0
        assert cli.main([
            "agentic", "--run-dir", str(run_dir), "--side", "edited", "--runner", "evalscope",
            "--model", str(artifacts), "--server-model", "edited-live", "--tasks", "aa_lcr", "--no-timestamp",
            "--config-root", str(configs),
            "--judge-api-url", "http://127.0.0.1:9999/v1",
            "--endpoint", f"http://127.0.0.1:{port_edited}/v1",
            "--server-record", str(edited_rec),
        ]) == 0

        # Verify publish.agentic_evidence pairs both sides cleanly and omits any GGUF "converted file" mark.
        m = manifest_mod.load(run_dir)
        evidence = publish.agentic_evidence(run_dir, m, "org/base-model", REV_A)
        assert evidence["read_as"] == {"evalscope": "shown"}
        assert len(evidence["rows"]) == 1
        task, before, after, sample, served_as, scaled = evidence["rows"][0]
        assert (task, before, after, sample, served_as, scaled) == ("aa_lcr", 0.42, 0.45, None, None, None)

        en_card = hub_card.render_parts(
            "en", title="t", metadata="", manifest=m, arm=None, refusal=None, capability=None,
            weights={}, records=[], license={}, base_card=None, agentic=evidence["rows"],
        )[0]
        assert "| AA-LCR | 42.0% | 45.0% | +3.0 |" in en_card
        assert "converted to" not in en_card

        # Stopping the base mock server makes `ablator agentic --server-record` refuse immediately.
        os.killpg(pids[0], 15)
        for _ in range(50):
            if serve.process_started_at(pids[0]) != base_data["process"]["start_ticks"]:
                break
            import time
            time.sleep(0.05)
        assert cli.main([
            "agentic", "--run-dir", str(run_dir), "--side", "base", "--runner", "evalscope",
            "--model", "org/base-model", "--tasks", "aa_lcr", "--no-timestamp",
            "--config-root", str(configs),
            "--endpoint", f"http://127.0.0.1:{port_base}/v1",
            "--server-record", str(base_rec),
        ]) == 1
    finally:
        for pid in pids:
            try:
                os.killpg(pid, 15)
            except OSError:
                pass
            try:
                os.waitpid(pid, 0)
            except ChildProcessError:
                pass


def test_describe_vllm_engine_reads_vendor_stamp(tmp_path, monkeypatch):
    checkout = tmp_path / "vendor" / "vllm"
    checkout.mkdir(parents=True)
    (checkout / ".ablator-vendor.json").write_text(
        json.dumps({"pin": {"commit": "d" * 40}, "gpu_archs": "86;89"}),
        encoding="utf-8",
    )
    monkeypatch.setattr(backend, "vllm_checkout", lambda: checkout)
    monkeypatch.setattr(serve.importlib.metadata, "version", lambda _name: "0.35.0")
    info = serve.describe_vllm_engine(is_local_env=True)
    assert info == {"engine": "vllm", "version": "0.35.0", "commit": "d" * 40, "gpu_archs": "86;89"}
    # External `--vllm-bin` outside local venv does not claim local checkout's commit/archs.
    ext = serve.describe_vllm_engine(is_local_env=False, live_version="0.36.0")
    assert ext == {"engine": "vllm", "version": "0.36.0", "commit": None, "gpu_archs": None}


def test_env_vllm_api_key_authenticates_probes_without_leaking_credentials(tmp_path, monkeypatch, capsys):
    """VLLM_API_KEY authenticates readiness and server-record probes without appearing in stdout or record JSON."""
    _populate_hub_cache(tmp_path, monkeypatch, model="org/base-model", revision=REV_A)
    run_dir, _, _ = _make_run_dir(tmp_path, model="org/base-model", revision=REV_A, with_save=False)
    mock_bin = tmp_path / "mock-vllm"
    mock_bin.write_text(MOCK_VLLM_SCRIPT.format(python=sys.executable), encoding="utf-8")
    mock_bin.chmod(mock_bin.stat().st_mode | stat.S_IXUSR)

    port = _free_port()
    rec = tmp_path / "auth-record.json"
    monkeypatch.setenv("VLLM_API_KEY", "secret-vllm-1,secret-vllm-2")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    pid: int | None = None
    try:
        assert cli.main([
            "serve", "--run-dir", str(run_dir), "--side", "base",
            "--host", "127.0.0.1", "--port", str(port),
            "--vllm-bin", str(mock_bin),
            "--record-file", str(rec),
            "--ready-timeout", "30",
            "--background",
        ]) == 0
        captured = capsys.readouterr()
        rec_text = rec.read_text(encoding="utf-8")
        assert "secret-vllm-1" not in captured.out and "secret-vllm-1" not in captured.err
        assert "secret-vllm-2" not in captured.out and "secret-vllm-2" not in captured.err
        assert "secret-vllm-1" not in rec_text and "secret-vllm-2" not in rec_text

        data = json.loads(rec_text)
        pid = data["process"]["pid"]
        assert data["version"] == "0.35.0-mock"

        endpoint = f"http://127.0.0.1:{port}/v1"
        # Authenticated server-record verification works with VLLM_API_KEY
        read = cli.read_server_record(str(rec), endpoint=endpoint)
        assert read["engine"] == "vllm"

        # Without VLLM_API_KEY, unauthenticated probe fails with 401
        monkeypatch.delenv("VLLM_API_KEY")
        with pytest.raises(ValueError, match="no vLLM server answers /v1/models"):
            cli.read_server_record(str(rec), endpoint=endpoint)

        # With OPENAI_API_KEY matching the server key, 401 triggers fallback auth
        monkeypatch.setenv("OPENAI_API_KEY", "secret-vllm-2")
        read_fallback = cli.read_server_record(str(rec), endpoint=endpoint)
        assert read_fallback["engine"] == "vllm"
    finally:
        if pid is not None:
            try:
                os.killpg(pid, 15)
            except OSError:
                pass
            try:
                os.waitpid(pid, 0)
            except ChildProcessError:
                pass


def test_unauthenticated_probe_does_not_send_openai_api_key(monkeypatch):
    """When VLLM_API_KEY is unset and the server does not return 401/403, OPENAI_API_KEY is never sent."""
    seen_headers: list[dict[str, str]] = []

    class _FakeResponse:
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return json.dumps({"data": [{"id": "m", "root": "m"}]}).encode("utf-8")

    class _FakeOpener:
        def open(self, req, timeout=5):
            seen_headers.append(dict(req.header_items()))
            return _FakeResponse()

    monkeypatch.delenv("VLLM_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-do-not-leak")
    monkeypatch.setattr(serve, "_DIRECT_OPENER", _FakeOpener())

    entries = serve.fetch_vllm_models("http://127.0.0.1:8000/v1", allow_openai_fallback=True)
    assert entries == [{"id": "m", "root": "m"}]
    assert seen_headers == [{}]


def test_sigterm_during_startup_cleans_up_detached_vllm_process(tmp_path):
    """Receiving SIGTERM while vLLM is still loading must terminate the detached child process and write no record."""
    import signal
    import time

    run_dir, _, _ = _make_run_dir(tmp_path, model="org/base-model", revision=REV_A, with_save=False)
    pid_file = tmp_path / "child.pid"
    slow_bin = tmp_path / "slow-vllm"
    slow_bin.write_text(
        f"#!{sys.executable}\n"
        "import os, pathlib, time\n"
        f"tmp_pid = pathlib.Path({str(pid_file) + '.tmp'!r})\n"
        f"tmp_pid.write_text(str(os.getpid()), encoding='utf-8')\n"
        f"os.replace(tmp_pid, {str(pid_file)!r})\n"
        "time.sleep(60)\n",
        encoding="utf-8",
    )
    slow_bin.chmod(slow_bin.stat().st_mode | stat.S_IXUSR)

    port = _free_port()
    rec = tmp_path / "never-written.json"
    env = {**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src")}
    launcher = subprocess.Popen(
        [
            sys.executable, "-m", "ablator.cli", "serve",
            "--run-dir", str(run_dir), "--side", "base",
            "--host", "127.0.0.1", "--port", str(port),
            "--vllm-bin", str(slow_bin),
            "--record-file", str(rec),
            "--ready-timeout", "60",
        ],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    child_pid: int | None = None
    try:
        # The launcher imports the CLI before it starts the child, which took past thirty seconds on a loaded
        # four-core CI runner; the loop ends as soon as the child writes its pid (issue #1426).
        deadline = time.monotonic() + 120.0
        while time.monotonic() < deadline:
            if pid_file.is_file():
                text = pid_file.read_text(encoding="utf-8").strip()
                if text:
                    child_pid = int(text)
                    break
            assert launcher.poll() is None, launcher.stderr.read().decode("utf-8", errors="replace")
            time.sleep(0.05)
        assert child_pid is not None
        child_ticks = serve.process_started_at(child_pid)
        assert child_ticks is not None

        launcher.send_signal(signal.SIGTERM)
        code = launcher.wait(timeout=60)
        assert code == 143
        assert not rec.exists()

        # Detached child vLLM process must also have exited cleanly.
        exit_deadline = time.monotonic() + 30.0
        while time.monotonic() < exit_deadline:
            if serve.process_started_at(child_pid) != child_ticks:
                break
            time.sleep(0.05)
        assert serve.process_started_at(child_pid) != child_ticks
    finally:
        if launcher.poll() is None:
            launcher.kill()
            launcher.wait()
        if child_pid is not None:
            try:
                os.killpg(child_pid, signal.SIGKILL)
            except OSError:
                pass


def _make_fake_proc_root(
    tmp_path: Path,
    *,
    procs: dict[int, tuple[int, int, list[str]]],
    tcp_rows: list[tuple[str, int, str]],
    tcp6_rows: list[tuple[str, int, str]] = (),
) -> Path:
    """Create a synthetic `/proc` tree with stat files, fd symlinks, and `/proc/net/tcp{,6}`."""
    import ipaddress
    import struct

    def encode_ip(addr_str: str) -> str:
        ip = ipaddress.ip_address(addr_str)
        if ip.version == 4:
            return f"{struct.unpack('=I', ip.packed)[0]:08X}"
        words = struct.unpack("=4I", ip.packed)
        return "".join(f"{w:08X}" for w in words)

    root = tmp_path / "proc"
    (root / "net").mkdir(parents=True)
    header = "  sl  local_address rem_address   st tx_queue rx_queue tr tm->when retrnsmt   uid  timeout inode\n"
    tcp_lines = [header] + [
        f"   {i}: {encode_ip(ip)}:{port:04X} 00000000:0000 0A 00000000:00000000 00:00000000 00000000  1000        0 {inode}\n"
        for i, (ip, port, inode) in enumerate(tcp_rows)
    ]
    tcp6_lines = [header] + [
        f"   {i}: {encode_ip(ip)}:{port:04X} {'0'*32}:0000 0A 00000000:00000000 00:00000000 00000000  1000        0 {inode}\n"
        for i, (ip, port, inode) in enumerate(tcp6_rows)
    ]
    (root / "net" / "tcp").write_text("".join(tcp_lines), encoding="utf-8")
    (root / "net" / "tcp6").write_text("".join(tcp6_lines), encoding="utf-8")

    for pid, (ppid, sid, inodes) in procs.items():
        pdir = root / str(pid)
        fd_dir = pdir / "fd"
        fd_dir.mkdir(parents=True)
        # Fields after '(comm) ': state ppid pgrp session ... (20 fields total so starttime is idx 19)
        fields = ["S", str(ppid), str(sid), str(sid)] + ["0"] * 15 + ["12345"]
        (pdir / "stat").write_text(f"{pid} (python) {' '.join(fields)}\n", encoding="utf-8")
        for idx, inode in enumerate(inodes):
            os.symlink(f"socket:[{inode}]", fd_dir / str(idx + 3))
    return root


def test_process_owns_listening_socket_proc_cases(tmp_path):
    # Direct ownership by root PID and child worker inheritance
    proc_child = _make_fake_proc_root(
        tmp_path / "child",
        procs={100: (1, 100, []), 101: (100, 100, ["9001"]), 200: (1, 200, [])},
        tcp_rows=[("127.0.0.1", 8000, "9001")],
    )
    assert serve.process_owns_listening_socket(100, "127.0.0.1", 8000, proc_root=proc_child) is True
    assert serve.process_owns_listening_socket(200, "127.0.0.1", 8000, proc_root=proc_child) is False

    # Foreign process shadowing a wildcard :: listener with an exact 127.0.0.1 bind is rejected
    proc_shadow = _make_fake_proc_root(
        tmp_path / "shadow",
        procs={100: (1, 100, ["9001"]), 200: (1, 200, ["9002"])},
        tcp_rows=[("127.0.0.1", 8000, "9002")],
        tcp6_rows=[("::", 8000, "9001")],
    )
    assert serve.process_owns_listening_socket(100, "127.0.0.1", 8000, proc_root=proc_shadow) is False

    # IPv4 wildcard 0.0.0.0 takes priority over an IPv6-only :: listener for IPv4 connections
    proc_v4v6 = _make_fake_proc_root(
        tmp_path / "v4v6",
        procs={100: (1, 100, ["9001"]), 200: (1, 200, ["9002"])},
        tcp_rows=[("0.0.0.0", 8000, "9001")],
        tcp6_rows=[("::", 8000, "9002")],
    )
    assert serve.process_owns_listening_socket(100, "127.0.0.1", 8000, proc_root=proc_v4v6) is True
    assert serve.process_owns_listening_socket(100, "::1", 8000, proc_root=proc_v4v6) is False

    # SO_REUSEPORT shared between recorded PID and a foreign process is rejected
    proc_reuse = _make_fake_proc_root(
        tmp_path / "reuse",
        procs={100: (1, 100, ["9001"]), 200: (1, 200, ["9002"])},
        tcp_rows=[("127.0.0.1", 8000, "9001"), ("127.0.0.1", 8000, "9002")],
    )
    assert serve.process_owns_listening_socket(100, "127.0.0.1", 8000, proc_root=proc_reuse) is False


def test_live_port_hijack_by_foreign_process_is_refused(tmp_path):
    """Real Linux /proc check: an alive recorded PID that does not own the listening socket on the port is refused."""
    import signal
    import time

    mock_bin = tmp_path / "mock-vllm"
    mock_bin.write_text(MOCK_VLLM_SCRIPT.format(python=sys.executable), encoding="utf-8")
    mock_bin.chmod(mock_bin.stat().st_mode | stat.S_IXUSR)

    port = _free_port()
    endpoint = f"http://127.0.0.1:{port}/v1"

    # Process A stays alive without holding the listening socket; Process B listens on `port` serving the same model.
    sleeper = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"], start_new_session=True)
    rogue = subprocess.Popen(
        [
            str(mock_bin), "serve", "org/base-model",
            "--revision", REV_A, "--tokenizer-revision", REV_A,
            "--dtype", "bfloat16", "--host", "127.0.0.1", "--port", str(port),
            "--served-model-name", "org/base-model",
        ],
        start_new_session=True,
    )
    try:
        deadline = time.monotonic() + 30.0
        while time.monotonic() < deadline:
            if serve.fetch_vllm_models(endpoint):
                break
            time.sleep(0.05)
        assert serve.fetch_vllm_models(endpoint)

        base_rec = {
            "engine": "vllm",
            "model": "org/base-model",
            "served_model_name": "org/base-model",
            "side": "base",
            "source": {"repo": "org/base-model", "revision": REV_A},
            "process": {"pid": sleeper.pid, "start_ticks": serve.process_started_at(sleeper.pid)},
            "server_args": (
                f"--revision {REV_A} --tokenizer-revision {REV_A} --dtype bfloat16 "
                f"--host 127.0.0.1 --port {port} --served-model-name org/base-model"
            ),
        }
        rec_path = tmp_path / "hijacked.json"
        rec_path.write_text(json.dumps(base_rec), encoding="utf-8")

        # Sleeper is alive with valid start_ticks, AND /v1/models answers with exact model/revision,
        # yet read_server_record MUST refuse because sleeper does not own the listening socket.
        with pytest.raises(ValueError, match="not owned by the process"):
            cli.read_server_record(str(rec_path), endpoint=endpoint)

        # Updating record to the actual owning server process succeeds.
        rec_path.write_text(
            json.dumps({**base_rec, "process": {"pid": rogue.pid, "start_ticks": serve.process_started_at(rogue.pid)}}),
            encoding="utf-8",
        )
        verified = cli.read_server_record(str(rec_path), endpoint=endpoint)
        assert verified["engine"] == "vllm"
    finally:
        for p in (sleeper, rogue):
            try:
                os.killpg(p.pid, signal.SIGTERM)
            except OSError:
                pass
            try:
                p.wait(timeout=5)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()

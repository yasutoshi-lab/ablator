"""Unit tests for Strata inference-time control vector (`cvec`) GGUF writer, launch args, family guard, and
per-request `cvec=0|1` toggle (issue #1116).
"""
from __future__ import annotations

import json
import math
import shutil
import struct
import subprocess
from pathlib import Path

import pytest

from ablator_plugin.strata import build as build_mod
from ablator_plugin.strata import cli as cli_mod
from ablator_plugin.strata import cvec as cvec_mod
from ablator_plugin.strata import serve as serve_mod

COMMIT = "7db50583baa0cb355bcb156cd51651260c771546"


@pytest.fixture
def made(tmp_path, monkeypatch):
    root = tmp_path / "plugin"
    term = root / "src" / "terminal"
    (term / "tools").mkdir(parents=True)
    (term / "serve").mkdir()
    (term / "requirements.txt").write_text("numpy==2.5.3\n")
    m = build_mod.StrataBuild(root=root, commit=COMMIT, patches="sha256:p", gpu_archs="86")
    monkeypatch.setattr(shutil, "which", lambda name: f"/usr/bin/{name}")
    return m


@pytest.fixture
def hf(tmp_path):
    d = tmp_path / "hf"
    d.mkdir()
    (d / "tokenizer.json").write_text('{"model": {}}')
    (d / "chat_template.jinja").write_text("{{ messages }}")
    return d


def _fake_run(cmd, **kw):
    if cmd[:2] == ["/usr/bin/uv", "venv"]:
        py = Path(cmd[-1]) / "bin" / "python"
        py.parent.mkdir(parents=True)
        py.write_text("")
    if len(cmd) > 2 and cmd[1] == "-c":
        out = Path(cmd[5]) / "tokenizer"
        out.mkdir(parents=True)
        (out / "vocab.json").write_text("{}")
    return subprocess.CompletedProcess(cmd, 0)


class _FakeServer:
    def __init__(self, argv, **kw):
        self.argv, self.kw, self.pid, self.code = argv, kw, 4321, None
        self.ready = Path(argv[argv.index("--ready-file") + 1])

    def poll(self):
        if self.code is None:
            self.ready.write_text(json.dumps({"pid": self.pid, "model_state": "ready", "instance_id": "inst-cvec"}))
        return self.code

    def terminate(self):
        self.code = -15

    def kill(self):
        self.code = -9

    def wait(self, timeout=None):
        self.code = 0 if self.code is None else self.code
        return self.code


# --- Control vector GGUF writer & round-trip parser ---


def test_write_and_read_control_vector_gguf_roundtrip_and_alignment(tmp_path):
    # Use dim=5 (20 bytes per F32 tensor, NOT a multiple of 32) so 32-byte tensor offset alignment is exercised.
    out = tmp_path / "nested" / "cvec.gguf"
    directions = {
        12: [3.0, 4.0, 0.0, 0.0, 0.0],
        3: [0.0, 0.0, 1.0, 2.0, 2.0],
    }
    written = cvec_mod.write_control_vector_gguf(out, directions, model_hint="qwen35moe", normalize=True)
    assert written == out
    assert out.is_file()

    # Inspect raw GGUF v3 header directly
    raw = out.read_bytes()
    assert raw[:4] == b"GGUF"
    version, tensor_count, kv_count = struct.unpack("<IQQ", raw[4:24])
    assert version == 3
    assert tensor_count == 2
    assert kv_count == 3

    # Round-trip parse and verify metadata + normalized F32 unit directions
    meta, parsed = cvec_mod.read_control_vector_gguf(out)
    assert meta["general.architecture"] == "controlvector"
    assert meta["controlvector.model_hint"] == "qwen35moe"
    assert meta["general.alignment"] == 32
    assert list(parsed.keys()) == [3, 12]

    # Layer 3: [0, 0, 1, 2, 2] -> norm = 3 -> [0, 0, 1/3, 2/3, 2/3]
    assert parsed[3] == pytest.approx([0.0, 0.0, 1.0 / 3.0, 2.0 / 3.0, 2.0 / 3.0], rel=1e-6, abs=1e-6)
    assert math.sqrt(sum(x * x for x in parsed[3])) == pytest.approx(1.0, rel=1e-6)
    # Layer 12: [3, 4, 0, 0, 0] -> norm = 5 -> [0.6, 0.8, 0, 0, 0]
    assert parsed[12] == pytest.approx([0.6, 0.8, 0.0, 0.0, 0.0], rel=1e-6, abs=1e-6)
    assert math.sqrt(sum(x * x for x in parsed[12])) == pytest.approx(1.0, rel=1e-6)

    # Verify tensor data start and second tensor offset are 32-byte aligned:
    # Total file length = data_start (multiple of 32) + 32 (padded first tensor) + 20 (second tensor)
    assert (len(raw) - 52) % 32 == 0


def test_write_control_vector_gguf_without_normalization(tmp_path):
    out = tmp_path / "raw.gguf"
    cvec_mod.write_control_vector_gguf(out, {1: [2.0, -4.0]}, model_hint="qwen3", normalize=False)
    meta, parsed = cvec_mod.read_control_vector_gguf(out)
    assert meta["controlvector.model_hint"] == "qwen3"
    assert parsed[1] == pytest.approx([2.0, -4.0], rel=1e-6)


@pytest.mark.parametrize("directions,kwargs,match", [
    ({}, {}, "non-empty mapping"),
    ({0: [1.0, 0.0]}, {}, "positive int"),
    ({-1: [1.0, 0.0]}, {}, "positive int"),
    ({True: [1.0, 0.0]}, {}, "positive int"),
    ({1: []}, {}, "non-empty 1D"),
    ({1: [0.0, 0.0]}, {"normalize": True}, "zero norm"),
    ({1: [1.0, float("nan")]}, {}, "non-finite"),
    ({1: [1.0, float("inf")]}, {}, "non-finite"),
    ({1: [1.0, 2.0], 2: [1.0, 2.0, 3.0]}, {}, "expected 2"),
    ({1: [1.0, 2.0]}, {"model_hint": ""}, "model_hint"),
    ({1: [1.0, 2.0]}, {"alignment": 30}, "power of two"),
])
def test_write_control_vector_gguf_validation(tmp_path, directions, kwargs, match):
    with pytest.raises(ValueError, match=match):
        cvec_mod.write_control_vector_gguf(tmp_path / "bad.gguf", directions, **kwargs)


def test_read_control_vector_gguf_rejects_corrupt_files(tmp_path):
    bad_magic = tmp_path / "bad_magic.gguf"
    bad_magic.write_bytes(b"NOPE" + b"\x00" * 32)
    with pytest.raises(ValueError, match="not a GGUF"):
        cvec_mod.read_control_vector_gguf(bad_magic)

    bad_ver = tmp_path / "bad_ver.gguf"
    bad_ver.write_bytes(b"GGUF" + struct.pack("<IQQ", 2, 0, 0))
    with pytest.raises(ValueError, match="unsupported GGUF version"):
        cvec_mod.read_control_vector_gguf(bad_ver)


# --- Family compatibility guard ---


@pytest.mark.parametrize("arch", ["qwen35moe", "qwen3", "qwen2", "Qwen3_Next", "coder", "qwen-coder", "flash-next", "flash_next"])
def test_cvec_family_guard_allows_supported_architectures(arch):
    assert cvec_mod.is_supported_cvec_family(arch) is True
    cvec_mod.check_cvec_family(arch)


@pytest.mark.parametrize("arch", ["llama", "mistral", "gemma2", "deepseek"])
def test_cvec_family_guard_rejects_unsupported_unless_overridden(arch):
    assert cvec_mod.is_supported_cvec_family(arch) is False
    with pytest.raises(ValueError, match="Flash-Next / qwen / coder"):
        cvec_mod.check_cvec_family(arch)
    with pytest.warns(RuntimeWarning, match="Flash-Next / qwen / coder"):
        cvec_mod.check_cvec_family(arch, allow_unsupported=True)


# --- Strata server launch args & per-request cvec=0|1 toggle ---


def test_strata_plan_and_serve_wire_cvec_args_and_record(made, hf, tmp_path, monkeypatch):
    gguf = tmp_path / "model.gguf"
    gguf.write_bytes(b"GGUF")
    cv = tmp_path / "dir.gguf"
    cvec_mod.write_control_vector_gguf(cv, {5: [1.0, 0.0, 0.0, 0.0]}, model_hint="qwen35moe")

    monkeypatch.setattr(serve_mod.llama_serve, "process_start", lambda pid: 77)
    started = []

    def popen(argv, **kw):
        started.append(_FakeServer(argv, **kw))
        return started[-1]

    proc, p = serve_mod.serve(
        made, gguf, hf, alias="qwen", ctx=8192, slots=2, ram_budget=None, log=tmp_path / "log",
        port=8041, unit=None, run=_fake_run, popen=popen, sleep=lambda s: None,
        is_free=lambda h, p: True, lock_dir=tmp_path, echo=lambda s: None,
        control_vector=cv, control_vector_scale=-1.25, cvec_mode="project",
    )
    expected_spec = f"{cv.resolve()}:-1.25"
    assert "--control-vector-scaled" in p.config["args"]
    assert p.config["args"][p.config["args"].index("--control-vector-scaled") + 1] == expected_spec
    assert p.config["args"][p.config["args"].index("--cvec-mode") + 1] == "project"
    assert "--control-vector-scaled" in p.server_args
    assert "--cvec-mode" in p.server_args

    rec = p.record(made, gguf, proc.pid)
    assert rec["cvec"] == {
        "path": str(cv.resolve()),
        "scale": -1.25,
        "mode": "project",
        "arch": "qwen35moe",
        "sha256": cvec_mod.sha256_file(cv),
    }

    # Per-request cvec=0 (base) vs cvec=1 (projected) on the same resident server
    base_body = {"model": "qwen", "messages": [{"role": "user", "content": "hi"}]}
    req_default = p.request_payload(base_body)
    req_base = p.request_payload(base_body, cvec=0)
    req_proj = p.request_payload(base_body, cvec=1)
    assert "cvec" not in base_body  # input not mutated
    assert req_default["cvec"] == 1
    assert req_default["experimental_speed_projection"] is True
    assert req_base["cvec"] == 0
    assert req_base["experimental_speed_projection"] is False
    assert req_proj["cvec"] == 1
    assert req_proj["experimental_speed_projection"] is True
    # Explicit cvec=0 or experimental_speed_projection=False in the body is preserved when cvec kwarg is omitted
    assert p.request_payload({**base_body, "cvec": 0})["experimental_speed_projection"] is False
    assert p.request_payload({**base_body, "experimental_speed_projection": False})["cvec"] == 0
    assert p.request_payload({**base_body, "cvec": 0}, cvec=1)["cvec"] == 1
    assert p.request_payload({**base_body, "cvec": 0}, cvec=1)["experimental_speed_projection"] is True
    with pytest.raises(ValueError, match="conflicting"):
        p.request_payload({**base_body, "cvec": 0, "experimental_speed_projection": True})


def test_strata_plan_without_cvec_omits_flags_and_guards_cvec_1(made, tmp_path):
    gguf = tmp_path / "model.gguf"
    gguf.write_bytes(b"GGUF")
    p = serve_mod.plan(
        made, Path("/usr/bin/python3"), gguf, Path("/tmp/tok"), alias="base", ctx=4096, slots=1,
        host="127.0.0.1", port=8042, ram_budget=None, unit=None, workdir=tmp_path / "w", tok_digest="d",
    )
    assert "--control-vector-scaled" not in p.config["args"]
    assert "--cvec-mode" not in p.config["args"]
    assert p.cvec is None
    assert "cvec" not in p.request_payload({"model": "base"})
    assert p.request_payload({"model": "base"}, cvec=0)["cvec"] == 0
    assert p.request_payload({"model": "base", "cvec": 0})["cvec"] == 0
    with pytest.raises(ValueError, match="without --control-vector-scaled"):
        p.request_payload({"model": "base"}, cvec=1)
    with pytest.raises(ValueError, match="without --control-vector-scaled"):
        p.request_payload({"model": "base", "cvec": 1})
    with pytest.raises(ValueError, match="cvec must be"):
        p.request_payload({"model": "base", "cvec": 2})


def test_strata_serve_rejects_unsupported_family_and_warns_once_on_override(made, hf, tmp_path, monkeypatch):
    gguf = tmp_path / "model.gguf"
    gguf.write_bytes(b"GGUF")
    cv = tmp_path / "dir.gguf"
    cvec_mod.write_control_vector_gguf(cv, {1: [1.0, 0.0]}, model_hint="llama")
    monkeypatch.setattr(serve_mod.llama_serve, "process_start", lambda pid: 77)

    with pytest.raises(ValueError, match="Flash-Next / qwen / coder"):
        serve_mod.serve(
            made, gguf, hf, alias="llama", ctx=4096, slots=1, ram_budget=None, log=tmp_path / "log",
            port=8043, unit=None, run=_fake_run, popen=_FakeServer, sleep=lambda s: None,
            is_free=lambda h, p: True, lock_dir=tmp_path, echo=lambda s: None,
            arch="llama", control_vector=cv,
        )

    with pytest.warns(RuntimeWarning, match="Flash-Next / qwen / coder") as caught:
        _, p = serve_mod.serve(
            made, gguf, hf, alias="llama", ctx=4096, slots=1, ram_budget=None, log=tmp_path / "log",
            port=8044, unit=None, run=_fake_run, popen=_FakeServer, sleep=lambda s: None,
            is_free=lambda h, p: True, lock_dir=tmp_path, echo=lambda s: None,
            arch="llama", control_vector=cv, allow_unsupported_cvec_family=True,
        )
    assert len(caught) == 1
    assert p.config["arch"] == "llama"


def test_strata_request_payload_validation():
    body = {"model": "m", "messages": []}
    assert serve_mod.request_payload(body, cvec=0) == {
        "model": "m", "messages": [], "cvec": 0, "experimental_speed_projection": False,
    }
    assert serve_mod.request_payload(body, cvec=1) == {
        "model": "m", "messages": [], "cvec": 1, "experimental_speed_projection": True,
    }
    assert serve_mod.request_payload(body, cvec=False)["cvec"] == 0
    assert serve_mod.request_payload(body, cvec=False)["experimental_speed_projection"] is False
    assert serve_mod.request_payload(body, cvec=True)["cvec"] == 1
    assert serve_mod.request_payload(body, cvec=True)["experimental_speed_projection"] is True
    assert "cvec" not in serve_mod.request_payload(body, cvec=None)
    for bad in (-1, 2, "0", "1", 1.0):
        with pytest.raises(ValueError, match="cvec must be"):
            serve_mod.request_payload(body, cvec=bad)  # type: ignore[arg-type]


def _write_minimal_model_gguf(path: Path, arch: str) -> None:
    import struct

    buf = bytearray()
    buf += cvec_mod.GGUF_MAGIC
    buf += struct.pack("<IQQ", cvec_mod.GGUF_VERSION, 0, 1)
    buf += cvec_mod._pack_gguf_str("general.architecture")
    buf += struct.pack("<I", cvec_mod.GGUF_TYPE_STRING)
    buf += cvec_mod._pack_gguf_str(arch)
    path.write_bytes(bytes(buf))


def test_strata_cvec_checks_gguf_header_arch_and_records_sha256_and_detects_swap(made, hf, tmp_path: Path, monkeypatch):
    """Issue #1280: check_cvec_family reads GGUF general.architecture, rejects unsupported GGUF even under
    default --arch, records cvec sha256 in Plan.record, and detects cvec file replacement during startup."""
    cv = tmp_path / "dir.gguf"
    cvec_mod.write_control_vector_gguf(cv, {1: [1.0, 0.0]}, model_hint="qwen35moe")
    expected_sha = cvec_mod.sha256_file(cv)

    # 1. Unsupported GGUF architecture (`llama`) must be refused even when default arch="qwen35moe" is passed.
    gguf_llama = tmp_path / "llama.gguf"
    _write_minimal_model_gguf(gguf_llama, "llama")
    assert cvec_mod.read_gguf_architecture(gguf_llama) == "llama"
    with pytest.raises(ValueError, match="Flash-Next / qwen / coder"):
        cvec_mod.cvec_engine_args(cv, arch="qwen35moe", gguf=gguf_llama)

    # 2. Supported GGUF (`qwen35moe`) succeeds and records sha256 in Plan.record["cvec"].
    gguf_qwen = tmp_path / "qwen.gguf"
    _write_minimal_model_gguf(gguf_qwen, "qwen35moe")
    monkeypatch.setattr(serve_mod.llama_serve, "process_start", lambda pid: 88)
    _, p = serve_mod.serve(
        made, gguf_qwen, hf, alias="qwen", ctx=4096, slots=1, ram_budget=None, log=tmp_path / "log",
        port=8045, unit=None, run=_fake_run, popen=_FakeServer, sleep=lambda s: None,
        is_free=lambda h, p: True, lock_dir=tmp_path, echo=lambda s: None,
        arch="qwen35moe", control_vector=cv,
    )
    rec = p.record(made, gguf_qwen, 1234)
    assert rec["cvec"]["sha256"] == expected_sha

    # 3. Replacing cvec file while the server loads is detected and rejected.
    class _SwapCvecServer(_FakeServer):
        def __init__(self, argv, **kw):
            super().__init__(argv, **kw)
            cvec_mod.write_control_vector_gguf(cv, {1: [0.0, 1.0]}, model_hint="qwen35moe")

    with pytest.raises(RuntimeError, match="changed while Strata's server loaded it"):
        serve_mod.serve(
            made, gguf_qwen, hf, alias="qwen", ctx=4096, slots=1, ram_budget=None, log=tmp_path / "log2",
            port=8046, unit=None, run=_fake_run, popen=_SwapCvecServer, sleep=lambda s: None,
            is_free=lambda h, p: True, lock_dir=tmp_path, echo=lambda s: None,
            arch="qwen35moe", control_vector=cv,
        )


def test_strata_cvec_engine_args_validation():
    with pytest.raises(ValueError, match="without control_vector"):
        cvec_mod.cvec_engine_args(None, mode="project")
    with pytest.raises(ValueError, match="cvec_mode"):
        cvec_mod.cvec_engine_args(Path("/tmp/cv.gguf"), mode="invalid")
    for bad_scale in (True, float("nan"), float("inf"), "1.0"):
        with pytest.raises(ValueError, match="control_vector_scale"):
            cvec_mod.cvec_engine_args(Path("/tmp/cv.gguf"), scale=bad_scale)  # type: ignore[arg-type]


def test_strata_cli_parses_cvec_flags():
    parser = cli_mod.build_parser()
    ns = parser.parse_args([
        "serve", "--gguf", "m.gguf",
        "--control-vector", "cv.gguf",
        "--control-vector-scale", "-0.75",
        "--cvec-mode", "project",
        "--arch", "qwen35moe",
        "--allow-unsupported-cvec-family",
    ])
    assert ns.control_vector == "cv.gguf"
    assert ns.control_vector_scale == -0.75
    assert ns.cvec_mode == "project"
    assert ns.arch == "qwen35moe"
    assert ns.allow_unsupported_cvec_family is True


def test_check_cvec_ballast_safety_fails_closed_without_downstream_gate_write():
    """Issue #1511 (Defect 5d): check_cvec_ballast_safety must NOT silently fall back from empty/missing
    downstream_gate_write_by_layer to same-layer gate_write_matrices_by_layer, and must require downstream
    protection on a final layer that carries a final hyper_connection_mixer."""
    # Construct unit vector orthogonal to both m1 and same-layer gate w_same.
    m1 = [[1.0, 0.0, 0.0, 0.0]]
    w_same = [[0.0, 1.0, 0.0, 0.0]]
    vec = [0.0, 0.0, 1.0, 0.0]

    for diag in (
        {
            "output_constants_by_layer": {1: m1},
            "downstream_gate_write_by_layer": {},
            "gate_write_matrices_by_layer": {1: [w_same]},
        },
        {
            "output_constants_by_layer": {1: m1},
            "gate_write_matrices_by_layer": {1: [w_same]},
        },
        {
            "output_constants_by_layer": {3: m1},
            "downstream_gate_write_by_layer": {3: []},
            "manifest_summary": {
                "by_layer": {"3": {"is_final_layer": True, "has_final_mixer": True}},
            },
        },
    ):
        layer_id = next(iter(diag["output_constants_by_layer"]))
        with pytest.warns(RuntimeWarning, match="missing downstream gate/write diagnostics"):
            rep = cvec_mod.check_cvec_ballast_safety(
                {layer_id: vec},
                arch="qwen4_moe",
                ballast_diagnostics=diag,
            )
        assert rep["verified"] is False
        assert rep["safe"] is False


def test_check_cvec_ballast_safety_final_mixer_coverage_and_fail_closed():
    """Issue #1511 (Codex Round 1 P2): final layer with a final mixer has no next decoder block
    (`has_next_block_gate_write=False`), so coverage must check `has_final_mixer_gate_write is True`
    separately: valid final-mixer matrices verify cleanly with zero warnings, while unreadable final-mixer
    matrices fail closed even when intra-block gate matrices are present."""
    import warnings

    m3 = [[1.0, 0.0, 0.0, 0.0]]
    w_fm = [[0.0, 1.0, 0.0, 0.0]]
    w_intra = [[0.0, 0.0, 0.0, 1.0]]
    vec = [0.0, 0.0, 1.0, 0.0]

    # 1) Final layer with readable final-mixer matrices (and has_next_block_gate_write=False) -> covered & zero warnings!
    diag_valid_fm = {
        "output_constants_by_layer": {3: m3},
        "downstream_gate_write_by_layer": {3: [w_fm]},
        "final_mixer_gate_write_matrices": [w_fm],
        "manifest_summary": {
            "has_final_mixer": True,
            "has_final_mixer_gate_write": True,
            "by_layer": {
                "3": {
                    "is_final_layer": True,
                    "has_final_mixer": True,
                    "has_final_mixer_gate_write": True,
                    "has_next_block_gate_write": False,
                }
            },
        },
    }
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        rep_ok = cvec_mod.check_cvec_ballast_safety(
            {3: vec},
            arch="qwen4_moe",
            ballast_diagnostics=diag_valid_fm,
        )
    assert caught == []
    assert rep_ok["by_layer"][3]["covered"] is True
    assert rep_ok["verified"] is True
    assert rep_ok["safe"] is True
    assert rep_ok["warnings"] == []

    # 2) Final layer with unreadable final-mixer matrices even when non-empty intra-block gates exist -> fail closed!
    diag_unreadable_fm = {
        "output_constants_by_layer": {3: m3},
        "downstream_gate_write_by_layer": {3: [w_intra]},
        "final_mixer_gate_write_matrices": [],
        "manifest_summary": {
            "has_final_mixer": True,
            "has_final_mixer_gate_write": False,
            "by_layer": {
                "3": {
                    "is_final_layer": True,
                    "has_final_mixer": True,
                    "has_final_mixer_gate_write": False,
                    "has_intra_block_mlp_gate_write": True,
                    "has_next_block_gate_write": False,
                }
            },
        },
    }
    with pytest.warns(RuntimeWarning, match=r"missing downstream gate/write diagnostics \(final mixer\)"):
        rep_bad = cvec_mod.check_cvec_ballast_safety(
            {3: vec},
            arch="qwen4_moe",
            ballast_diagnostics=diag_unreadable_fm,
        )
    assert rep_bad["by_layer"][3]["covered"] is False
    assert rep_bad["verified"] is False
    assert rep_bad["safe"] is False


@pytest.mark.parametrize("version", [2, 3])
def test_read_gguf_architecture_skips_scalars_arrays_and_rejects_truncation(tmp_path: Path, version: int):
    """Issue #1512 (Defect 1): _skip_gguf_value uses _SCALAR_FORMATS (not undefined _GGUF_SCALAR_FMTS),
    handles all GGUF v2/v3 scalar/string/flat-array/nested-array types before general.architecture,
    and returns None cleanly on truncated or over-nested files."""
    pack_str = cvec_mod._pack_gguf_str

    def _kv_scalar(key: str, vtype: int, value: object) -> bytes:
        fmt, _ = cvec_mod._SCALAR_FORMATS[vtype]
        return pack_str(key) + struct.pack("<I", vtype) + struct.pack(fmt, value)

    kvs = [
        _kv_scalar("meta.u8", cvec_mod.GGUF_TYPE_UINT8, 7),
        _kv_scalar("meta.i8", cvec_mod.GGUF_TYPE_INT8, -3),
        _kv_scalar("meta.u16", cvec_mod.GGUF_TYPE_UINT16, 1024),
        _kv_scalar("meta.i16", cvec_mod.GGUF_TYPE_INT16, -512),
        _kv_scalar("meta.u32", cvec_mod.GGUF_TYPE_UINT32, 32),
        _kv_scalar("meta.i32", cvec_mod.GGUF_TYPE_INT32, -99),
        _kv_scalar("meta.f32", cvec_mod.GGUF_TYPE_FLOAT32, 1.5),
        _kv_scalar("meta.bool", cvec_mod.GGUF_TYPE_BOOL, True),
        _kv_scalar("meta.u64", cvec_mod.GGUF_TYPE_UINT64, 1 << 40),
        _kv_scalar("meta.i64", cvec_mod.GGUF_TYPE_INT64, -(1 << 40)),
        _kv_scalar("meta.f64", cvec_mod.GGUF_TYPE_FLOAT64, 2.25),
        # Flat scalar array (4 x float32)
        (
            pack_str("meta.arr_f32")
            + struct.pack("<IIQ", cvec_mod.GGUF_TYPE_ARRAY, cvec_mod.GGUF_TYPE_FLOAT32, 4)
            + struct.pack("<4f", 0.1, 0.2, 0.3, 0.4)
        ),
        # String array
        (
            pack_str("meta.arr_str")
            + struct.pack("<IIQ", cvec_mod.GGUF_TYPE_ARRAY, cvec_mod.GGUF_TYPE_STRING, 2)
            + pack_str("tok0")
            + pack_str("tok1")
        ),
        # Nested array (array of 2 arrays of uint32)
        (
            pack_str("meta.arr_nested")
            + struct.pack("<IIQ", cvec_mod.GGUF_TYPE_ARRAY, cvec_mod.GGUF_TYPE_ARRAY, 2)
            + struct.pack("<IQ", cvec_mod.GGUF_TYPE_UINT32, 2)
            + struct.pack("<2I", 10, 20)
            + struct.pack("<IQ", cvec_mod.GGUF_TYPE_UINT32, 1)
            + struct.pack("<1I", 30)
        ),
        # Target key AFTER all scalars and arrays
        pack_str("general.architecture") + struct.pack("<I", cvec_mod.GGUF_TYPE_STRING) + pack_str("qwen35moe"),
    ]
    gguf_path = tmp_path / f"model_v{version}.gguf"
    gguf_path.write_bytes(cvec_mod.GGUF_MAGIC + struct.pack("<IQQ", version, 0, len(kvs)) + b"".join(kvs))
    assert cvec_mod.read_gguf_architecture(gguf_path) == "qwen35moe"

    # Truncated scalar payload -> None (no crash)
    trunc_scalar = tmp_path / f"trunc_scalar_v{version}.gguf"
    trunc_scalar.write_bytes(
        cvec_mod.GGUF_MAGIC
        + struct.pack("<IQQ", version, 0, 1)
        + pack_str("meta.u64")
        + struct.pack("<I", cvec_mod.GGUF_TYPE_UINT64)
        + b"\x01\x02"
    )
    assert cvec_mod.read_gguf_architecture(trunc_scalar) is None

    # Huge bogus array count -> bounded check returns None immediately without hanging/OOM
    bogus_arr = tmp_path / f"bogus_arr_v{version}.gguf"
    bogus_arr.write_bytes(
        cvec_mod.GGUF_MAGIC
        + struct.pack("<IQQ", version, 0, 1)
        + pack_str("meta.huge")
        + struct.pack("<IIQ", cvec_mod.GGUF_TYPE_ARRAY, cvec_mod.GGUF_TYPE_UINT32, 1 << 50)
    )
    assert cvec_mod.read_gguf_architecture(bogus_arr) is None

    # Excessive nested array depth -> None cleanly (no RecursionError)
    nested_hdr = b"".join(
        struct.pack("<IQ", cvec_mod.GGUF_TYPE_ARRAY, 1) for _ in range(cvec_mod._GGUF_MAX_ARRAY_DEPTH + 2)
    )
    deep_arr = tmp_path / f"deep_arr_v{version}.gguf"
    deep_arr.write_bytes(
        cvec_mod.GGUF_MAGIC
        + struct.pack("<IQQ", version, 0, 1)
        + pack_str("meta.deep")
        + struct.pack("<I", cvec_mod.GGUF_TYPE_ARRAY)
        + nested_hdr
    )
    assert cvec_mod.read_gguf_architecture(deep_arr) is None

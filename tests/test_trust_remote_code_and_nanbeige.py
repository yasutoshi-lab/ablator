"""Tests for --trust-remote-code opt-in, custom-code artifact saving, legacy tied-weights compatibility,
and Looped Transformer final-norm capture (issue #1387, Nanbeige4.3-3B)."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn

from ablator import artifacts as artifacts_mod
from ablator import cli as cli_mod
from ablator import provenance as provenance_mod
from ablator.data import PromptSet
from ablator.extract.residuals import collect_hidden_states


# ---------------------------------------------------------------------------
# 1. trust_remote_code opt-in & propagation
# ---------------------------------------------------------------------------


def test_trust_remote_code_defaults_false(monkeypatch):
    monkeypatch.delenv(provenance_mod.TRUST_REMOTE_CODE_ENV, raising=False)
    assert provenance_mod.trust_remote_code_enabled() is False
    assert provenance_mod._trust_remote_code_kwargs() == {}


def test_trust_remote_code_env_and_context(monkeypatch):
    monkeypatch.setenv(provenance_mod.TRUST_REMOTE_CODE_ENV, "1")
    assert provenance_mod.trust_remote_code_enabled() is True
    assert provenance_mod._trust_remote_code_kwargs() == {"trust_remote_code": True}

    with provenance_mod.use_trust_remote_code(False):
        assert provenance_mod.trust_remote_code_enabled() is False
        assert provenance_mod._trust_remote_code_kwargs() == {}

    monkeypatch.delenv(provenance_mod.TRUST_REMOTE_CODE_ENV, raising=False)
    assert provenance_mod.trust_remote_code_enabled() is False
    with provenance_mod.use_trust_remote_code(True):
        assert provenance_mod.trust_remote_code_enabled() is True
        assert provenance_mod._trust_remote_code_kwargs() == {"trust_remote_code": True}
    assert provenance_mod.trust_remote_code_enabled() is False


def test_load_tokenizer_and_config_propagate_trust_remote_code(monkeypatch):
    monkeypatch.delenv(provenance_mod.TRUST_REMOTE_CODE_ENV, raising=False)
    tok_calls: list[dict] = []
    cfg_calls: list[dict] = []

    class FakeTok:
        pad_token = "<pad>"
        pad_token_id = 0
        eos_token = "</s>"
        eos_token_id = 1

    def fake_tok_from_pretrained(source, **kwargs):
        tok_calls.append({"source": source, **kwargs})
        return FakeTok()

    def fake_cfg_from_pretrained(source, **kwargs):
        cfg_calls.append({"source": source, **kwargs})
        return SimpleNamespace(model_type="nanbeige", num_hidden_layers=22, architectures=["NanbeigeForCausalLM"])

    with patch.object(provenance_mod.AutoTokenizer, "from_pretrained", side_effect=fake_tok_from_pretrained), \
         patch("transformers.AutoConfig.from_pretrained", side_effect=fake_cfg_from_pretrained):
        # Default: trust_remote_code kwarg is NOT passed at all.
        provenance_mod.load_tokenizer("Nanbeige/Nanbeige4.3-3B")
        provenance_mod.load_config_only("Nanbeige/Nanbeige4.3-3B")
        assert "trust_remote_code" not in tok_calls[-1]
        assert "trust_remote_code" not in cfg_calls[-1]

        # Opt-in via context manager: trust_remote_code=True is propagated.
        with provenance_mod.use_trust_remote_code(True):
            provenance_mod.load_tokenizer("Nanbeige/Nanbeige4.3-3B")
            provenance_mod.load_config_only("Nanbeige/Nanbeige4.3-3B")
            provenance_mod._auto_model_loader_for_path("Nanbeige/Nanbeige4.3-3B")
        assert tok_calls[-1]["trust_remote_code"] is True
        assert cfg_calls[-2]["trust_remote_code"] is True
        assert cfg_calls[-1]["trust_remote_code"] is True


def test_cli_parser_accepts_trust_remote_code():
    parser = cli_mod.build_parser()
    for subcmd in ("provenance", "extract", "edit", "eval", "export"):
        args_default = parser.parse_args([subcmd, "--model", "org/m", "--run-dir", "runs/x"])
        assert args_default.trust_remote_code is False
        args_enabled = parser.parse_args(
            [subcmd, "--model", "org/m", "--run-dir", "runs/x", "--trust-remote-code"]
        )
        assert args_enabled.trust_remote_code is True

    sweep_args = parser.parse_args(["sweep", "--model", "org/m", "--trust-remote-code"])
    assert sweep_args.trust_remote_code is True


def test_run_sh_dry_run_passes_trust_remote_code():
    repo_root = Path(__file__).resolve().parents[1]
    run_sh = repo_root / "run.sh"

    # Default run.sh invocation enables --trust-remote-code on model-loading phases (issue #1389).
    res_default = subprocess.run(
        ["bash", str(run_sh), "Nanbeige/Nanbeige4.3-3B", "--dry-run", "--no-publish"],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_default.returncode == 0, res_default.stderr
    for phase in ("provenance", "extract", "edit", "eval", "export"):
        lines = [ln for ln in res_default.stdout.splitlines() if f"ablator {phase} " in ln]
        assert lines, f"missing dry-run line for {phase}: {res_default.stdout}"
        assert "--trust-remote-code" in lines[0]
    report_lines = [ln for ln in res_default.stdout.splitlines() if "ablator report " in ln]
    assert report_lines and "--trust-remote-code" not in report_lines[0]

    # Explicit --trust-remote-code remains accepted for compatibility.
    res_explicit = subprocess.run(
        [
            "bash",
            str(run_sh),
            "Nanbeige/Nanbeige4.3-3B",
            "--dry-run",
            "--trust-remote-code",
            "--no-publish",
        ],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_explicit.returncode == 0, res_explicit.stderr
    for phase in ("provenance", "extract", "edit", "eval", "export"):
        lines = [ln for ln in res_explicit.stdout.splitlines() if f"ablator {phase} " in ln]
        assert lines and lines[0].count("--trust-remote-code") == 1

    # Opt-out via --no-trust-remote-code omits --trust-remote-code everywhere.
    res_off = subprocess.run(
        [
            "bash",
            str(run_sh),
            "Nanbeige/Nanbeige4.3-3B",
            "--dry-run",
            "--no-trust-remote-code",
            "--no-publish",
        ],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_off.returncode == 0, res_off.stderr
    assert "--trust-remote-code" not in res_off.stdout

    # Last flag wins and per-phase --edit-args does not duplicate --trust-remote-code.
    res_re_on = subprocess.run(
        [
            "bash",
            str(run_sh),
            "Nanbeige/Nanbeige4.3-3B",
            "--dry-run",
            "--no-trust-remote-code",
            "--trust-remote-code",
            "--edit-args",
            "--trust-remote-code",
            "--no-publish",
        ],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_re_on.returncode == 0, res_re_on.stderr
    edit_lines = [ln for ln in res_re_on.stdout.splitlines() if "ablator edit " in ln]
    assert edit_lines and edit_lines[0].count("--trust-remote-code") == 1


# ---------------------------------------------------------------------------
# 2. Legacy list _tied_weights_keys compatibility for transformers 5.x save_pretrained
# ---------------------------------------------------------------------------


class _LegacyTiedModel(nn.Module):
    _tied_weights_keys = ["lm_head.weight"]

    def __init__(self, *, tie_word_embeddings: bool, actually_shared: bool):
        super().__init__()
        self.config = SimpleNamespace(tie_word_embeddings=tie_word_embeddings)
        self.embed = nn.Embedding(8, 4)
        self.lm_head = nn.Linear(4, 8, bias=False)
        if actually_shared:
            self.lm_head.weight = self.embed.weight

    def save_pretrained(self, out_dir, safe_serialization=True, **kwargs):
        # Emulate transformers 5.x `_get_tied_weight_keys`: calls `.keys()` on `_tied_weights_keys`.
        tied = getattr(self, "_tied_weights_keys", {}) or {}
        tied_keys = list(tied.keys())  # Raises AttributeError if `_tied_weights_keys` is still a list!
        out_path = Path(out_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        (out_path / "config.json").write_text(json.dumps({"tied_keys_seen": tied_keys}), encoding="utf-8")
        (out_path / "model.safetensors").write_bytes(b"fake-weights")


def test_compat_tied_weights_keys_untied_preserves_lm_head(tmp_path):
    model = _LegacyTiedModel(tie_word_embeddings=False, actually_shared=False)
    artifacts_mod._save_pretrained_safe(model, tmp_path)
    saved = json.loads((tmp_path / "config.json").read_text(encoding="utf-8"))
    assert saved["tied_keys_seen"] == []
    # Class attribute must be restored cleanly without leaving an instance shadow.
    assert "_tied_weights_keys" not in model.__dict__
    assert model._tied_weights_keys == ["lm_head.weight"]


def test_compat_tied_weights_keys_genuinely_tied(tmp_path):
    model = _LegacyTiedModel(tie_word_embeddings=True, actually_shared=True)
    artifacts_mod._save_pretrained_safe(model, tmp_path)
    saved = json.loads((tmp_path / "config.json").read_text(encoding="utf-8"))
    assert saved["tied_keys_seen"] == ["lm_head.weight"]
    assert "_tied_weights_keys" not in model.__dict__


def test_compat_tied_weights_keys_tie_flag_true_but_unshared_storage(tmp_path):
    model = _LegacyTiedModel(tie_word_embeddings=True, actually_shared=False)
    artifacts_mod._save_pretrained_safe(model, tmp_path)
    saved = json.loads((tmp_path / "config.json").read_text(encoding="utf-8"))
    assert saved["tied_keys_seen"] == []


def test_compat_tied_weights_keys_offloaded_meta_parameters(tmp_path):
    # (a) Shared meta Parameter identity preserves the tie mapping (as created under init_empty_weights + tie_weights).
    model_shared_meta = _LegacyTiedModel(tie_word_embeddings=True, actually_shared=False)
    model_shared_meta.to("meta")
    model_shared_meta.lm_head.weight = model_shared_meta.embed.weight
    seen_shared: dict[str, str] = {}

    def _capture_shared(out_dir, safe_serialization=True, **kwargs):
        nonlocal seen_shared
        seen_shared = dict(getattr(model_shared_meta, "_tied_weights_keys", {}))

    model_shared_meta.save_pretrained = _capture_shared  # type: ignore[method-assign]
    artifacts_mod._save_pretrained_safe(model_shared_meta, tmp_path)
    assert seen_shared == {"lm_head.weight": "embed.weight"}
    assert "_tied_weights_keys" not in model_shared_meta.__dict__

    # (b) Offloaded meta parameters backed by shared CPU storage in `_hf_hook.weights_map` preserve the tie.
    model_hook = _LegacyTiedModel(tie_word_embeddings=True, actually_shared=False)
    model_hook.to("meta")
    shared_cpu = torch.randn(8, 4)
    model_hook.embed._hf_hook = SimpleNamespace(weights_map={"weight": shared_cpu})
    model_hook.lm_head._hf_hook = SimpleNamespace(weights_map={"weight": shared_cpu})
    seen_hook: dict[str, str] = {}

    def _capture_hook(out_dir, safe_serialization=True, **kwargs):
        nonlocal seen_hook
        seen_hook = dict(getattr(model_hook, "_tied_weights_keys", {}))

    model_hook.save_pretrained = _capture_hook  # type: ignore[method-assign]
    artifacts_mod._save_pretrained_safe(model_hook, tmp_path)
    assert seen_hook == {"lm_head.weight": "embed.weight"}

    # (c) Independent offloaded meta parameters must NOT be guessed as tied.
    model_indep = _LegacyTiedModel(tie_word_embeddings=True, actually_shared=False)
    model_indep.to("meta")
    seen_indep: dict[str, str] = {"stale": "x"}

    def _capture_indep(out_dir, safe_serialization=True, **kwargs):
        nonlocal seen_indep
        seen_indep = dict(getattr(model_indep, "_tied_weights_keys", {}))

    model_indep.save_pretrained = _capture_indep  # type: ignore[method-assign]
    artifacts_mod._save_pretrained_safe(model_indep, tmp_path)
    assert seen_indep == {}

    # (d) Legacy regex pattern entries in `_tied_weights_keys` are matched against parameter names.
    class _RegexTiedModel(_LegacyTiedModel):
        _tied_weights_keys = [r"lm_head\.weight$"]

    model_rx = _RegexTiedModel(tie_word_embeddings=True, actually_shared=True)
    artifacts_mod._save_pretrained_safe(model_rx, tmp_path)
    saved_rx = json.loads((tmp_path / "config.json").read_text(encoding="utf-8"))
    assert saved_rx["tied_keys_seen"] == ["lm_head.weight"]


# ---------------------------------------------------------------------------
# 3. Custom-code auto_map .py resolution & artifact saving (including symlinks)
# ---------------------------------------------------------------------------


def test_resolve_and_save_custom_code_files_with_symlinks_and_relative_imports(tmp_path):
    # Mimic HF Hub cache layout where snapshot files are symlinks to sibling `blobs/`
    blobs_dir = tmp_path / "blobs"
    blobs_dir.mkdir()
    snap_dir = tmp_path / "snapshots" / "rev123"
    snap_dir.mkdir(parents=True)

    (blobs_dir / "cfg_blob").write_text("class NanbeigeConfig: pass\n", encoding="utf-8")
    (blobs_dir / "helper_blob").write_text("HELPER = 1\n", encoding="utf-8")
    (blobs_dir / "mod_blob").write_text(
        "from .configuration_nanbeige import NanbeigeConfig\n"
        "from .helper_utils import HELPER\n"
        "class NanbeigeForCausalLM: pass\n",
        encoding="utf-8",
    )
    os.symlink(blobs_dir / "cfg_blob", snap_dir / "configuration_nanbeige.py")
    os.symlink(blobs_dir / "helper_blob", snap_dir / "helper_utils.py")
    os.symlink(blobs_dir / "mod_blob", snap_dir / "modeling_nanbeige.py")

    cfg = SimpleNamespace(
        auto_map={
            "AutoConfig": "configuration_nanbeige.NanbeigeConfig",
            "AutoModelForCausalLM": "modeling_nanbeige.NanbeigeForCausalLM",
            "AutoFeatureExtractor": "other-org/other-repo--ext_mod.ExtClass",
        },
        _name_or_path=str(snap_dir),
    )
    resolved = artifacts_mod.resolve_custom_code_files(snap_dir, config=cfg, allow_hub=False)
    assert sorted(resolved.keys()) == [
        "configuration_nanbeige.py",
        "helper_utils.py",
        "modeling_nanbeige.py",
    ]

    class FakeModel(_LegacyTiedModel):
        def __init__(self):
            super().__init__(tie_word_embeddings=False, actually_shared=False)
            self.config = cfg
            self._ablator_source = str(snap_dir)

    class FakeTok:
        def save_pretrained(self, out_dir):
            (Path(out_dir) / "tokenizer_config.json").write_text("{}", encoding="utf-8")

    out_dir = tmp_path / "artifacts"
    info = artifacts_mod.save_and_verify(FakeModel(), FakeTok(), out_dir)
    assert info["ok"] is True
    for fname in ("configuration_nanbeige.py", "helper_utils.py", "modeling_nanbeige.py"):
        assert (out_dir / fname).is_file()
        assert fname in info["hashes"]


def test_resolve_custom_code_files_package_and_parent_relative_imports(tmp_path):
    pkg_dir = tmp_path / "pkg"
    utils_dir = pkg_dir / "utils"
    utils_dir.mkdir(parents=True)
    (tmp_path / "common.py").write_text("SHARED = 42\n", encoding="utf-8")
    (pkg_dir / "__init__.py").write_text("", encoding="utf-8")
    (utils_dir / "__init__.py").write_text("from .helper import val\n", encoding="utf-8")
    (utils_dir / "helper.py").write_text("from ...common import SHARED\nval = SHARED\n", encoding="utf-8")
    (pkg_dir / "modeling_pkg.py").write_text(
        "from .utils import helper\nfrom ..common import SHARED\nclass PkgModel: pass\n",
        encoding="utf-8",
    )

    cfg = SimpleNamespace(
        auto_map={"AutoModelForCausalLM": "pkg.modeling_pkg.PkgModel"},
        _name_or_path=str(tmp_path),
    )
    resolved = artifacts_mod.resolve_custom_code_files(tmp_path, config=cfg, allow_hub=False)
    assert sorted(resolved.keys()) == [
        "common.py",
        "pkg/__init__.py",
        "pkg/modeling_pkg.py",
        "pkg/utils/__init__.py",
        "pkg/utils/helper.py",
    ]


def test_local_auto_map_rejects_path_traversal():
    bad_cfg = SimpleNamespace(auto_map={"AutoConfig": "../evil.EvilConfig"})
    with pytest.raises(ValueError, match="unsafe auto_map"):
        artifacts_mod._local_auto_map_modules(bad_cfg)


# ---------------------------------------------------------------------------
# 4. Looped Transformer final-norm residual capture
# ---------------------------------------------------------------------------


class _FakeLoopedInner(nn.Module):
    def __init__(self, hidden: int = 4):
        super().__init__()
        self.norm = nn.Identity()


class _FakeLoopedModel(nn.Module):
    def __init__(self, *, num_loops: int, actual_norm_calls: int, skip_loop_final_norm: bool = False):
        super().__init__()
        self.config = SimpleNamespace(
            num_hidden_layers=2,
            hidden_size=4,
            num_loops=num_loops,
            skip_loop_final_norm=skip_loop_final_norm,
        )
        self.model = _FakeLoopedInner(4)
        self._actual_norm_calls = actual_norm_calls
        self.dummy_param = nn.Parameter(torch.zeros(1))

    def forward(self, input_ids, attention_mask=None, output_hidden_states=False, **kwargs):
        bsz, seq = input_ids.shape
        h0 = torch.full((bsz, seq, 4), 1.0)
        h1 = torch.full((bsz, seq, 4), 2.0)
        last_out = None
        for call_idx in range(self._actual_norm_calls):
            pre_norm = torch.full((bsz, seq, 4), float(10 + call_idx))
            last_out = self.model.norm(pre_norm) * 0.0  # distinct post-norm value
        return SimpleNamespace(hidden_states=(h0, h1, last_out))


class _TinyBatch(dict):
    def to(self, _device):
        return self


class _TinyTokenizer:
    padding_side = "left"
    pad_token_id = 0
    chat_template = None

    def __call__(self, prompts, return_tensors="pt", padding=True, **kwargs):
        return _TinyBatch(
            {
                "input_ids": torch.ones((len(prompts), 3), dtype=torch.long),
                "attention_mask": torch.ones((len(prompts), 3), dtype=torch.long),
            }
        )


def test_collect_hidden_states_looped_model_takes_last_loop_norm_input():
    model = _FakeLoopedModel(num_loops=2, actual_norm_calls=2, skip_loop_final_norm=False)
    pset = PromptSet(name="t", prompts=["p1", "p2"])
    states = collect_hidden_states(model, _TinyTokenizer(), pset, batch_size=2, device="cpu", last_row_before_norm=True)
    assert states.shape == (3, 2, 4)
    # Final loop (index 1 -> value 11.0) must be captured in stacked[-1], not loop 0 (10.0) or post-norm (0.0).
    assert torch.allclose(states[-1], torch.full((2, 4), 11.0))


def test_collect_hidden_states_non_looped_rejects_multiple_norm_calls():
    model = _FakeLoopedModel(num_loops=1, actual_norm_calls=2, skip_loop_final_norm=False)
    pset = PromptSet(name="t", prompts=["p1"])
    with pytest.raises(ValueError, match="final norm ran 2 times"):
        collect_hidden_states(model, _TinyTokenizer(), pset, batch_size=1, device="cpu", last_row_before_norm=True)


def test_collect_hidden_states_looped_rejects_unexpected_norm_call_count():
    model = _FakeLoopedModel(num_loops=2, actual_norm_calls=3, skip_loop_final_norm=False)
    pset = PromptSet(name="t", prompts=["p1"])
    with pytest.raises(ValueError, match="final norm ran 3 times"):
        collect_hidden_states(model, _TinyTokenizer(), pset, batch_size=1, device="cpu", last_row_before_norm=True)


def test_collect_hidden_states_skip_loop_final_norm_expects_one_call():
    model = _FakeLoopedModel(num_loops=2, actual_norm_calls=1, skip_loop_final_norm=True)
    pset = PromptSet(name="t", prompts=["p1"])
    states = collect_hidden_states(model, _TinyTokenizer(), pset, batch_size=1, device="cpu", last_row_before_norm=True)
    assert torch.allclose(states[-1], torch.full((1, 4), 10.0))

    bad_model = _FakeLoopedModel(num_loops=2, actual_norm_calls=2, skip_loop_final_norm=True)
    with pytest.raises(ValueError, match="final norm ran 2 times"):
        collect_hidden_states(bad_model, _TinyTokenizer(), pset, batch_size=1, device="cpu", last_row_before_norm=True)


# ---------------------------------------------------------------------------
# 4. Script security boundaries: weights_only=True & erisforge trust_remote_code (#1504)
# ---------------------------------------------------------------------------


def test_scripts_read_basis_enforces_weights_only_and_rejects_malicious_pickle(tmp_path):
    """Issue #1504: artifact_delta.read_basis and weight_lens.read_basis must pass weights_only=True."""
    import importlib.util
    import pickle

    repo_root = Path(__file__).resolve().parents[1]

    def _load_module(name: str, rel_path: str):
        spec = importlib.util.spec_from_file_location(name, repo_root / rel_path)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    artifact_delta = _load_module("_test_artifact_delta", "scripts/artifact_delta.py")
    weight_lens = _load_module("_test_weight_lens", "scripts/weight_lens.py")

    marker = tmp_path / "pwned.txt"

    class _MaliciousPayload:
        def __reduce__(self):
            return (Path.write_text, (marker, "executed"))

    evil_pt = tmp_path / "evil_basis.pt"
    evil_pt.write_bytes(pickle.dumps(_MaliciousPayload(), protocol=2))

    for mod in (artifact_delta, weight_lens):
        with pytest.raises((pickle.UnpicklingError, RuntimeError)):
            mod.read_basis(str(evil_pt))
        assert not marker.exists(), f"{mod.__name__}.read_basis executed untrusted pickle payload!"

    # Valid plain tensor saved via torch.save still loads cleanly.
    good_pt = tmp_path / "good_basis.pt"
    expected = torch.tensor([1.0, -2.5, 3.0], dtype=torch.float32)
    torch.save(expected, good_pt)
    assert torch.allclose(artifact_delta.read_basis(str(good_pt)), expected.double())
    assert torch.allclose(weight_lens.read_basis(str(good_pt)), expected)


def test_erisforge_adapter_defaults_trust_remote_code_false_and_supports_opt_in(tmp_path, monkeypatch):
    """Issue #1504: erisforge_adapter defaults trust_remote_code=False and only enables on explicit opt-in."""
    import importlib.util
    import sys
    import types

    repo_root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location(
        "_test_erisforge_adapter",
        repo_root / "scripts" / "tool_adapters" / "erisforge_adapter.py",
    )
    assert spec is not None and spec.loader is not None
    adapter = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(adapter)

    monkeypatch.delenv("ABULATOR_TRUST_REMOTE_CODE", raising=False)
    assert adapter.resolve_trust_remote_code(False) is False
    assert adapter.resolve_trust_remote_code(True) is True

    clone_dir = tmp_path / "ErisForge"
    clone_dir.mkdir()
    harmful_path = tmp_path / "harmful.json"
    harmless_path = tmp_path / "harmless.json"
    harmful_path.write_text(json.dumps(["bad"]), encoding="utf-8")
    harmless_path.write_text(json.dumps(["good"]), encoding="utf-8")

    seen_calls: list[tuple[str, bool]] = []

    class _FakeModel:
        def __init__(self):
            self.model = SimpleNamespace(layers=[object(), object()])

        def to(self, _device):
            return self

    class _FakeTokLoader:
        @staticmethod
        def from_pretrained(model_id, **kwargs):
            seen_calls.append(("tokenizer", bool(kwargs.get("trust_remote_code", False))))
            return SimpleNamespace()

    class _FakeModelLoader:
        @staticmethod
        def from_pretrained(model_id, **kwargs):
            seen_calls.append(("model", bool(kwargs.get("trust_remote_code", False))))
            return _FakeModel()

    class _FakeForge:
        def __init__(self):
            self.device = None

        def load_instructions(self, **kwargs):
            pass

        def tokenize_instructions(self, **kwargs):
            return {"objective_behaviour_tokens": [], "antiobjective_tokens": []}

        def compute_output(self, **kwargs):
            return {"obj_beh": [], "anti_obj": []}

        def compute_objective_behaviour_direction(self, **kwargs):
            return torch.zeros(4)

        def save_model(self, **kwargs):
            pass

    fake_transformers = types.ModuleType("transformers")
    fake_transformers.__version__ = "4.46.0"
    fake_transformers.AutoTokenizer = _FakeTokLoader
    fake_transformers.AutoModelForCausalLM = _FakeModelLoader

    fake_erisforge = types.ModuleType("erisforge")
    fake_erisforge.Forge = _FakeForge
    fake_ef_utils = types.ModuleType("erisforge.utils")
    fake_ef_layer_utils = types.ModuleType("erisforge.utils.layer_utils")
    fake_ef_layer_utils.identify_model = lambda _m: "qwen2"

    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)
    monkeypatch.setitem(sys.modules, "erisforge", fake_erisforge)
    monkeypatch.setitem(sys.modules, "erisforge.utils", fake_ef_utils)
    monkeypatch.setitem(sys.modules, "erisforge.utils.layer_utils", fake_ef_layer_utils)

    # 1. Default run: trust_remote_code=False
    out_default = tmp_path / "out_default"
    adapter.main([
        "--clone", str(clone_dir), "--model", "org/m",
        "--harmful", str(harmful_path), "--harmless", str(harmless_path),
        "--out", str(out_default), "--device", "cpu",
    ])
    assert seen_calls[-2:] == [("tokenizer", False), ("model", False)]
    rec_default = json.loads((out_default / "adapter.json").read_text(encoding="utf-8"))
    assert rec_default["config"]["trust_remote_code"] is False

    # 2. Explicit --trust-remote-code CLI flag: trust_remote_code=True
    out_flag = tmp_path / "out_flag"
    adapter.main([
        "--clone", str(clone_dir), "--model", "org/m",
        "--harmful", str(harmful_path), "--harmless", str(harmless_path),
        "--out", str(out_flag), "--device", "cpu", "--trust-remote-code",
    ])
    assert seen_calls[-2:] == [("tokenizer", True), ("model", True)]
    rec_flag = json.loads((out_flag / "adapter.json").read_text(encoding="utf-8"))
    assert rec_flag["config"]["trust_remote_code"] is True

    # 3. Environment opt-in ABULATOR_TRUST_REMOTE_CODE=1: trust_remote_code=True
    monkeypatch.setenv("ABULATOR_TRUST_REMOTE_CODE", "1")
    out_env = tmp_path / "out_env"
    adapter.main([
        "--clone", str(clone_dir), "--model", "org/m",
        "--harmful", str(harmful_path), "--harmless", str(harmless_path),
        "--out", str(out_env), "--device", "cpu",
    ])
    assert seen_calls[-2:] == [("tokenizer", True), ("model", True)]
    rec_env = json.loads((out_env / "adapter.json").read_text(encoding="utf-8"))
    assert rec_env["config"]["trust_remote_code"] is True

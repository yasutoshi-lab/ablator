"""Unit and CLI integration tests for vLLM determinism inspection, guards, and defaults (issue #921)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from ablator import backend, cli, manifest as manifest_mod, publish, report, serve, vllm_determinism as vdet
from ablator.artifacts import artifact_hashes
from ablator.evaluate import capability as cap_mod

GIB = 2 ** 30
REV_A = "a" * 40


def _snap(free_gib: int = 40, total_gib: int = 48):
    return {
        "gpus": [{
            "index": 0,
            "free_bytes": free_gib * GIB,
            "total_bytes": total_gib * GIB,
            "headroom_bytes": backend.headroom_bytes(total_gib * GIB),
        }],
        "ram_available_bytes": 64 * GIB,
        "read_at": 1000.0,
        "clock": "monotonic",
        "device_count": 1,
    }


def _make_run_dir(tmp_path: Path, *, with_save: bool = True) -> tuple[Path, Path]:
    run_dir = tmp_path / "run"
    m = manifest_mod.init_manifest(run_dir, model="org/base-model", config="edit", seed=0)
    manifest_mod.update(m, provenance={"source": "org/base-model", "revision": REV_A})
    manifest_mod.write(run_dir, m)
    artifacts = run_dir / "artifacts"
    if with_save:
        artifacts.mkdir(parents=True, exist_ok=True)
        (artifacts / "config.json").write_text(
            json.dumps({"model_type": "qwen3", "torch_dtype": "bfloat16"}), encoding="utf-8",
        )
        (artifacts / "model.safetensors").write_bytes(b"fake-bf16-weights")
        sizes = {p.name: p.stat().st_size for p in sorted(artifacts.iterdir()) if p.is_file()}
        hashes = artifact_hashes(artifacts)
        manifest_mod.append_event(
            run_dir, m, "save", status="ok", path=str(artifacts), sizes=sizes, hashes=hashes,
            model="org/base-model", resolved_revision=REV_A,
        )
    return run_dir, artifacts


# -- 1. CLI flag & model_args inspection --------------------------------------


def test_inspect_vllm_cli_args_defaults_overrides_kernel_config_and_opt_level():
    # Unspecified flags -> vLLM defaults (both enabled) with warnings
    default_det = vdet.inspect_vllm_cli_args(["--dtype", "bfloat16"], environ={})
    assert default_det["flashinfer_autotune"]["enabled"] is None
    assert default_det["flashinfer_autotune"]["effective"] is True
    assert default_det["flashinfer_autotune"]["explicit"] is False
    assert default_det["prefix_caching"]["enabled"] is None
    assert default_det["prefix_caching"]["effective"] is True
    assert default_det["autotune_and_prefix_caching_disabled"] is False
    assert len(default_det["warnings"]) == 2

    # Explicitly disabling both -> autotune_and_prefix_caching_disabled=True, zero warnings
    det_off = vdet.inspect_vllm_cli_args(
        ["--no-enable-flashinfer-autotune", "--no-enable-prefix-caching", "--attention-backend", "FLASHINFER"],
        environ={},
    )
    assert det_off["flashinfer_autotune"]["enabled"] is False
    assert det_off["flashinfer_autotune"]["effective"] is False
    assert det_off["prefix_caching"]["enabled"] is False
    assert det_off["prefix_caching"]["effective"] is False
    assert det_off["attention_backend"] == "FLASHINFER"
    assert det_off["autotune_and_prefix_caching_disabled"] is True
    assert det_off["warnings"] == []

    # Last-flag-wins semantics & underscore/equals forms
    last_wins = vdet.inspect_vllm_cli_args(
        "--no-enable-prefix-caching --enable_prefix_caching=true --enable-flashinfer-autotune --no_enable_flashinfer_autotune",
        environ={"VLLM_ATTENTION_BACKEND": "FLASH_ATTN"},
    )
    assert last_wins["prefix_caching"]["effective"] is True
    assert last_wins["flashinfer_autotune"]["effective"] is False
    assert "FLASH_ATTN" in (last_wins["attention_backend"] or "")

    # --disable-* aliases supported by vLLM EnableDisableAction
    det_disable = vdet.inspect_vllm_cli_args(["--disable-flashinfer-autotune", "--disable-prefix-caching"], environ={})
    assert det_disable["autotune_and_prefix_caching_disabled"] is True

    # -O0 disables default FlashInfer autotune (matching vLLM v0.35.0 OPTIMIZATION_LEVEL_00)
    opt0 = vdet.inspect_vllm_cli_args(["-O0", "--no-enable-prefix-caching"], environ={})
    assert opt0["optimization_level"] == 0
    assert opt0["flashinfer_autotune"]["effective"] is False
    assert opt0["autotune_and_prefix_caching_disabled"] is True

    # --kernel-config JSON & mutual exclusivity conflict detection
    kc_off = vdet.inspect_vllm_cli_args(
        ["--kernel-config", '{"enable_flashinfer_autotune": false}', "--no-enable-prefix-caching"],
        environ={},
    )
    assert kc_off["flashinfer_autotune"]["effective"] is False
    assert kc_off["flashinfer_autotune"]["conflict"] is None

    kc_conflict = vdet.inspect_vllm_cli_args(
        ["--no-enable-flashinfer-autotune", "--kernel-config", '{"enable_flashinfer_autotune": true}'],
        environ={},
    )
    assert kc_conflict["flashinfer_autotune"]["conflict"] is not None
    assert "mutually exclusive" in kc_conflict["flashinfer_autotune"]["conflict"]


def test_inspect_vllm_model_args_string_and_dict():
    s = (
        'pretrained=org/model,dtype=bfloat16,enable_prefix_caching=False,'
        'enable_flashinfer_autotune=False,attention_backend=FLASHINFER'
    )
    det_s = vdet.inspect_vllm_model_args(s, environ={})
    assert det_s["prefix_caching"]["effective"] is False
    assert det_s["flashinfer_autotune"]["effective"] is False
    assert det_s["attention_backend"] == "FLASHINFER"
    assert det_s["autotune_and_prefix_caching_disabled"] is True

    det_kc = vdet.inspect_vllm_model_args(
        'pretrained=org/model,kernel_config={"enable_flashinfer_autotune": false},enable_prefix_caching=True',
        environ={},
    )
    assert det_kc["flashinfer_autotune"]["effective"] is False
    assert det_kc["prefix_caching"]["effective"] is True

    det_dict = vdet.inspect_vllm_model_args(
        {"enable_prefix_caching": False, "enable_flashinfer_autotune": False}, environ={},
    )
    assert det_dict["autotune_and_prefix_caching_disabled"] is True


# -- 2. Task classification & loglikelihood guard -----------------------------


def test_task_classification_distinguishes_generation_from_loglikelihood():
    for gen_task in (
        "gsm8k", "gsm8k_cot", "ifeval", "mmlu_pro", "humaneval", "mbpp",
        "leaderboard_ifeval", "leaderboard_math_hard", "gpqa_diamond_cot_zeroshot",
        "gpqa_diamond_generative_n_shot", "bbh_cot_fewshot", "ruler_4k",
    ):
        assert vdet.classify_lm_eval_task(gen_task) == "generation", gen_task

    for ll_task in (
        "mmlu", "mmlu_abstract_algebra", "leaderboard_mmlu_pro", "leaderboard_bbh",
        "leaderboard_gpqa_diamond", "leaderboard_musr", "gpqa_diamond_zeroshot",
        "arc_challenge", "hellaswag", "winogrande", "truthfulqa_mc2",
        "lambada_openai", "wikitext", "mathqa",
        "gsm8k_cot_ll", "gsm8k_loglikelihood", "mmlu_pro_mc", "custom_cot_ppl",
    ):
        assert vdet.classify_lm_eval_task(ll_task) == "loglikelihood", ll_task

    assert vdet.classify_lm_eval_task("my_custom_eval_task") == "unknown"
    # Unrecognized custom tasks (including custom variants of generation prefixes) MUST stay `"unknown"` (guarded)!
    for custom in ("custom_cot", "my_generative_bench", "custom_instruct", "gsm8k_custom", "ifeval_custom_ll_variant"):
        assert vdet.classify_lm_eval_task(custom) in ("unknown", "loglikelihood"), custom
    assert vdet.classify_lm_eval_task("gsm8k_custom") == "unknown"
    assert vdet.loglikelihood_tasks(["gsm8k", "mmlu", "custom_cot", "gsm8k_custom", "my_custom_eval_task"], include_unknown=True) == [
        "mmlu", "custom_cot", "gsm8k_custom", "my_custom_eval_task",
    ]


def test_run_lm_eval_vllm_blocks_loglikelihood_when_prefix_caching_on_or_unspecified(tmp_path, monkeypatch):
    monkeypatch.setattr(cap_mod, "_lm_eval_version", lambda: "0.4.13")
    spawned = []

    def fake_run(cmd, **kwargs):
        spawned.append(cmd)
        out = Path(cmd[cmd.index("--output_path") + 1])
        out.mkdir(parents=True, exist_ok=True)
        (out / "lm_eval_results.json").write_text(json.dumps({"results": {"mmlu": {"acc,none": 0.7}}}), encoding="utf-8")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(cap_mod.subprocess, "run", fake_run)

    # 1. Unspecified prefix caching (vLLM default ON) on loglikelihood task -> REFUSED!
    with pytest.raises(RuntimeError, match="prefix caching.*unspecified"):
        cap_mod.run_lm_eval(
            "org/model", tmp_path / "ll_default",
            tasks=["mmlu"], model_backend="vllm", model_args="pretrained=org/model,dtype=bfloat16",
        )
    assert spawned == []

    # 2. Explicitly enabled prefix caching on loglikelihood task without reason -> REFUSED!
    with pytest.raises(RuntimeError, match="prefix caching.*explicitly enabled"):
        cap_mod.run_lm_eval(
            "org/model", tmp_path / "ll_on",
            tasks=["leaderboard_mmlu_pro"], model_backend="vllm",
            model_args="pretrained=org/model,dtype=bfloat16,enable_prefix_caching=True",
        )
    assert spawned == []

    # 3. Explicitly disabled prefix caching -> ALLOWED and records vllm_determinism!
    res_off = cap_mod.run_lm_eval(
        "org/model", tmp_path / "ll_off",
        tasks=["mmlu"], model_backend="vllm",
        model_args="pretrained=org/model,dtype=bfloat16,enable_prefix_caching=False,enable_flashinfer_autotune=False",
    )
    assert len(spawned) == 1
    assert res_off["vllm_determinism"]["prefix_caching"]["effective"] is False
    assert res_off["vllm_determinism"]["flashinfer_autotune"]["effective"] is False
    assert res_off["vllm_determinism"]["loglikelihood_guard"]["allowed"] is True
    assert res_off["vllm_determinism"]["loglikelihood_guard"]["overridden"] is False

    # 4. Explicitly enabled prefix caching WITH explicit reason -> ALLOWED and reason recorded!
    res_reason = cap_mod.run_lm_eval(
        "org/model", tmp_path / "ll_reason",
        tasks=["mmlu"], model_backend="vllm",
        model_args="pretrained=org/model,dtype=bfloat16,enable_prefix_caching=True,enable_flashinfer_autotune=False",
        prefix_caching_reason="comparing cache hit sensitivity",
    )
    assert len(spawned) == 2
    assert res_reason["vllm_determinism"]["loglikelihood_guard"]["overridden"] is True
    assert res_reason["vllm_determinism"]["loglikelihood_guard"]["reason"] == "comparing cache hit sensitivity"

    # 5. Pure generation tasks with prefix caching ON -> ALLOWED without reason and still recorded!
    res_gen = cap_mod.run_lm_eval(
        "org/model", tmp_path / "gen_on",
        tasks=["gsm8k", "ifeval"], model_backend="vllm",
        model_args="pretrained=org/model,dtype=bfloat16,enable_prefix_caching=True,enable_flashinfer_autotune=False",
    )
    assert len(spawned) == 3
    assert res_gen["vllm_determinism"]["prefix_caching"]["effective"] is True
    assert res_gen["vllm_determinism"]["loglikelihood_guard"]["applies"] is False


# -- 3. CLI `ablator capability --backend vllm` integration -------------------


def test_cli_capability_vllm_auto_disables_prefix_caching_for_loglikelihood_and_records(tmp_path, monkeypatch):
    run_dir, _ = _make_run_dir(tmp_path)
    monkeypatch.setattr(backend, "vllm_available", lambda: True)
    monkeypatch.setattr(backend, "vllm_takes_flashinfer_autotune", lambda: True)
    monkeypatch.setattr(backend, "hardware_snapshot", lambda: _snap())
    monkeypatch.setattr(backend, "weights_bytes", lambda model, revision=None: (8 * GIB, "test"))
    monkeypatch.setattr(backend, "supported_context", lambda model, revision=None: (8192, "config.json"))
    monkeypatch.setattr(backend, "physical_card", lambda logical: logical)
    monkeypatch.setattr("ablator.provenance.resolved_commit", lambda model, revision: REV_A)

    seen_calls: list[dict] = []

    def fake_lm_eval(model, out_dir, **kwargs):
        out_dir.mkdir(parents=True, exist_ok=True)
        seen_calls.append({"model": model, **kwargs})
        det = vdet.inspect_vllm_model_args(kwargs.get("model_args"))
        guard = vdet.check_loglikelihood_prefix_caching(
            det, kwargs.get("tasks") or (), reason=kwargs.get("prefix_caching_reason"),
        )
        assert guard["allowed"] is True
        det["loglikelihood_guard"] = guard
        return {"lm_eval_version": "0.4.13", "scores": {"mmlu": {"acc,none": 0.75}}, "model": model, "vllm_determinism": det}

    monkeypatch.setattr(cap_mod, "run_lm_eval", fake_lm_eval)
    monkeypatch.setattr(cap_mod, "compare", lambda *a, **k: {
        "deltas": {"mmlu": {"before": 0.75, "after": 0.74, "delta_pp": -1.0, "n_pairs": 10}},
        "decided_tasks": ["mmlu"],
        "not_decided_tasks": [],
        "m_tests": 1,
    })

    # 1. Explicit --enable-prefix-caching on mmlu WITHOUT --prefix-caching-reason -> refused (exit 2)
    rc_refused = cli.main([
        "capability", "--model", "org/base-model", "--run-dir", str(run_dir),
        "--backend", "vllm", "--tasks", "mmlu", "--gen-kwargs", "max_new_tokens=256",
        "--enable-prefix-caching",
    ])
    assert rc_refused == 2
    assert seen_calls == []

    # 2. vLLM-only determinism flags on --backend hf or commercial --provider -> refused (exit 2)
    rc_hf = cli.main([
        "capability", "--model", "org/base-model", "--run-dir", str(run_dir),
        "--backend", "hf", "--tasks", "mmlu", "--no-enable-prefix-caching",
    ])
    assert rc_hf == 2
    rc_api = cli.main([
        "capability", "--model", "gpt-4o-2024-11-20", "--run-dir", str(run_dir),
        "--provider", "openai", "--tasks", "gsm8k_cot", "--no-enable-prefix-caching",
    ])
    assert rc_api == 2

    # 3. --no-enable-prefix-caching combined with --prefix-caching-reason -> refused (exit 2)
    rc_conflict = cli.main([
        "capability", "--model", "org/base-model", "--run-dir", str(run_dir),
        "--backend", "vllm", "--tasks", "mmlu", "--no-enable-prefix-caching",
        "--prefix-caching-reason", "not needed",
    ])
    assert rc_conflict == 2

    # 4. Default call on loglikelihood task mmlu -> auto-disables prefix caching AND FlashInfer autotune!
    rc_ok = cli.main([
        "capability", "--model", "org/base-model", "--run-dir", str(run_dir),
        "--backend", "vllm", "--tasks", "mmlu", "--gen-kwargs", "max_new_tokens=256",
    ])
    assert rc_ok == 0
    assert len(seen_calls) == 2
    for call in seen_calls:
        assert "enable_prefix_caching=False" in call["model_args"]
        assert "enable_flashinfer_autotune=False" in call["model_args"]

    cap_payload = json.loads((run_dir / "eval" / "capability" / "capability.json").read_text(encoding="utf-8"))
    assert cap_payload["vllm_determinism"]["prefix_caching"]["effective"] is False
    assert cap_payload["vllm_determinism"]["flashinfer_autotune"]["effective"] is False
    assert cap_payload["backend"]["model_loading"]["enable_flashinfer_autotune"] is False
    assert cap_payload["backend"]["vllm_determinism"]["autotune_and_prefix_caching_disabled"] is True

    ev = manifest_mod.load(run_dir)["events"][-1]
    assert ev["event"] == "capability"
    assert ev["details"]["vllm_determinism"]["autotune_and_prefix_caching_disabled"] is True

    # 5. Explicit --enable-prefix-caching WITH --prefix-caching-reason -> allowed & surfaced in report!
    seen_calls.clear()
    rc_override = cli.main([
        "capability", "--model", "org/base-model", "--run-dir", str(run_dir),
        "--backend", "vllm", "--tasks", "mmlu", "--gen-kwargs", "max_new_tokens=256",
        "--enable-prefix-caching", "--prefix-caching-reason", "measuring cache sensitivity",
        "--enable-flashinfer-autotune",
    ])
    assert rc_override == 0
    assert "enable_prefix_caching=True" in seen_calls[0]["model_args"]
    assert "enable_flashinfer_autotune=True" in seen_calls[0]["model_args"]
    cap_over = json.loads((run_dir / "eval" / "capability" / "capability.json").read_text(encoding="utf-8"))
    assert cap_over["vllm_determinism"]["loglikelihood_guard"]["overridden"] is True
    assert cap_over["vllm_determinism"]["flashinfer_autotune"]["effective"] is True
    card = report.render_model_card(run_dir)
    assert "vLLM determinism" in card
    assert "measuring cache sensitivity" in card


# -- 4. Launcher defaults (`ablator serve` and `backend.vllm_serve_args`) -----


def test_serve_and_vllm_serve_args_default_to_no_flashinfer_autotune(tmp_path, monkeypatch):
    run_dir, _ = _make_run_dir(tmp_path)
    monkeypatch.setattr(backend, "vllm_takes_flashinfer_autotune", lambda: True)
    monkeypatch.setattr(serve, "resolve_vllm_command", lambda *_a, **_kw: (["vllm", "serve"], True))

    # ablator serve defaults to --no-enable-flashinfer-autotune when target vLLM supports it, and records determinism
    plan = serve.build_plan(run_dir, "base", require_vllm=False)
    assert "--no-enable-flashinfer-autotune" in plan.server_args
    rec = plan.record()
    assert rec["determinism"]["flashinfer_autotune"]["effective"] is False
    assert rec["determinism"]["flashinfer_autotune"]["explicit"] is True

    # Explicit opt-in via --enable-flashinfer-autotune is respected
    plan_on = serve.build_plan(run_dir, "base", extra_args=["--enable-flashinfer-autotune"], require_vllm=False)
    assert "--no-enable-flashinfer-autotune" not in plan_on.server_args
    assert "--enable-flashinfer-autotune" in plan_on.server_args
    assert plan_on.record()["determinism"]["flashinfer_autotune"]["effective"] is True

    # Explicit --kernel-config setting is respected without creating a mutual-exclusivity error
    plan_kc = serve.build_plan(
        run_dir, "base", extra_args=["--kernel-config", '{"enable_flashinfer_autotune": true}'], require_vllm=False,
    )
    assert "--no-enable-flashinfer-autotune" not in plan_kc.server_args
    assert plan_kc.record()["determinism"]["flashinfer_autotune"]["effective"] is True

    # Conflicting top-level + kernel-config autotune flags are refused
    with pytest.raises(ValueError, match="mutually exclusive"):
        serve.build_plan(
            run_dir, "base",
            extra_args=["--no-enable-flashinfer-autotune", "--kernel-config", '{"enable_flashinfer_autotune": false}'],
            require_vllm=False,
        )

    # Attached '=value' on vLLM BooleanOptionalAction flags is refused before server launch
    for bad_bool in ("--enable-prefix-caching=false", "--enable-flashinfer-autotune=false",
                     "--no-enable-prefix-caching=true", "--disable-flashinfer-autotune=1"):
        with pytest.raises(ValueError, match="does not accept an attached value"):
            serve.build_plan(run_dir, "base", extra_args=[bad_bool], require_vllm=False)

    # backend.vllm_serve_args defaults to --no-enable-flashinfer-autotune and supports explicit override
    model_dir = tmp_path / "dense_model"
    model_dir.mkdir()
    (model_dir / "config.json").write_text(json.dumps({"model_type": "qwen3"}), encoding="utf-8")
    args_default = backend.vllm_serve_args({"max_model_len": 4096}, str(model_dir))
    assert "--no-enable-flashinfer-autotune" in args_default
    args_opt_in = backend.vllm_serve_args({"max_model_len": 4096}, str(model_dir), enable_flashinfer_autotune=True)
    assert "--enable-flashinfer-autotune" in args_opt_in
    assert "--no-enable-flashinfer-autotune" not in args_opt_in

    # External --vllm-bin whose support cannot be verified (e.g. wrapper script) omits unverified default flag
    wrapper = tmp_path / "custom-vllm.sh"
    wrapper.write_text("#!/bin/sh\nexec echo ok\n", encoding="utf-8")
    wrapper.chmod(0o755)
    monkeypatch.setattr(serve, "resolve_vllm_command", lambda *_a, **_kw: ([str(wrapper), "serve"], False))
    plan_ext_unknown = serve.build_plan(run_dir, "base", vllm_bin=wrapper, require_vllm=False)
    assert "--no-enable-flashinfer-autotune" not in plan_ext_unknown.server_args
    assert plan_ext_unknown.record()["determinism"]["flashinfer_autotune"]["explicit"] is False

    # External --vllm-bin backed by a fake external Python env WITHOUT enable_flashinfer_autotune -> detected as False!
    ext_old_py = tmp_path / "python3_old"
    ext_old_py.write_text("#!/bin/sh\necho 0\n", encoding="utf-8")
    ext_old_py.chmod(0o755)
    ext_old_bin = tmp_path / "vllm_old"
    ext_old_bin.write_text(f"#!{ext_old_py}\n", encoding="utf-8")
    ext_old_bin.chmod(0o755)
    monkeypatch.setattr(serve, "resolve_vllm_command", lambda *_a, **_kw: ([str(ext_old_bin), "serve"], False))
    plan_ext_old = serve.build_plan(run_dir, "base", vllm_bin=ext_old_bin, require_vllm=False)
    assert "--no-enable-flashinfer-autotune" not in plan_ext_old.server_args
    with pytest.raises(ValueError, match="does not expose enable_flashinfer_autotune"):
        serve.build_plan(
            run_dir, "base", vllm_bin=ext_old_bin, extra_args=["--no-enable-flashinfer-autotune"], require_vllm=False,
        )

    # External --vllm-bin backed by a fake external Python env WITH enable_flashinfer_autotune -> detected as True!
    ext_new_py = tmp_path / "python3_new"
    ext_new_py.write_text("#!/bin/sh\necho 1\n", encoding="utf-8")
    ext_new_py.chmod(0o755)
    ext_new_bin = tmp_path / "vllm_new"
    ext_new_bin.write_text(f"#!{ext_new_py}\n", encoding="utf-8")
    ext_new_bin.chmod(0o755)
    monkeypatch.setattr(serve, "resolve_vllm_command", lambda *_a, **_kw: ([str(ext_new_bin), "serve"], False))
    plan_ext_new = serve.build_plan(run_dir, "base", vllm_bin=ext_new_bin, require_vllm=False)
    assert "--no-enable-flashinfer-autotune" in plan_ext_new.server_args


def test_older_vllm_without_flashinfer_autotune_omits_flag_by_default_and_refuses_explicit(tmp_path, monkeypatch):
    run_dir, _ = _make_run_dir(tmp_path)
    model_dir = tmp_path / "dense_old"
    model_dir.mkdir()
    (model_dir / "config.json").write_text(json.dumps({"model_type": "qwen3"}), encoding="utf-8")

    monkeypatch.setattr(backend, "vllm_available", lambda: True)
    monkeypatch.setattr(backend, "vllm_takes_flashinfer_autotune", lambda: False)
    monkeypatch.setattr(serve, "resolve_vllm_command", lambda *_a, **_kw: (["vllm", "serve"], True))

    # 1. derive_settings omits enable_flashinfer_autotune when default (None), refuses explicit bool
    dec = backend.derive_settings("vllm", str(model_dir), 256, snapshot=_snap(), size=8 * GIB)
    assert "enable_flashinfer_autotune" not in dec["chosen"]
    assert "does not expose enable_flashinfer_autotune" in dec["chosen"]["enable_flashinfer_autotune_named_by"]
    ma, be = backend.harness_args(dec, str(model_dir))
    assert be == "vllm" and "enable_flashinfer_autotune" not in ma
    with pytest.raises(ValueError, match="does not expose enable_flashinfer_autotune"):
        backend.derive_settings("vllm", str(model_dir), 256, snapshot=_snap(), size=8 * GIB, enable_flashinfer_autotune=False)

    # 2. vllm_serve_args omits flag by default, refuses explicit override
    s_args = backend.vllm_serve_args({"max_model_len": 4096}, str(model_dir))
    assert "--no-enable-flashinfer-autotune" not in s_args
    assert "--enable-flashinfer-autotune" not in s_args
    with pytest.raises(ValueError, match="does not expose enable_flashinfer_autotune"):
        backend.vllm_serve_args({"max_model_len": 4096}, str(model_dir), enable_flashinfer_autotune=False)

    # 3. serve.build_plan omits default flag for older local vLLM and refuses explicit flag
    plan_old = serve.build_plan(run_dir, "base", require_vllm=False)
    assert "--no-enable-flashinfer-autotune" not in plan_old.server_args
    with pytest.raises(ValueError, match="does not expose enable_flashinfer_autotune"):
        serve.build_plan(run_dir, "base", extra_args=["--no-enable-flashinfer-autotune"], require_vllm=False)

    # 4. CLI capability refuses explicit --no-enable-flashinfer-autotune on older vLLM
    monkeypatch.setattr("ablator.provenance.resolved_commit", lambda model, revision: REV_A)
    rc = cli.main([
        "capability", "--model", "org/base-model", "--run-dir", str(run_dir),
        "--backend", "vllm", "--tasks", "gsm8k", "--gen-kwargs", "max_new_tokens=256",
        "--no-enable-flashinfer-autotune",
    ])
    assert rc == 2


# -- 5. Agentic generation recording & publish pairing ------------------------


def test_agentic_records_vllm_determinism_without_blocking_prefix_caching_and_publish_checks_match(
    tmp_path, monkeypatch,
):
    run_dir, _ = _make_run_dir(tmp_path)
    cfg_root = tmp_path / "configs"
    (cfg_root / "eval").mkdir(parents=True)
    (cfg_root / "eval" / "default.yaml").write_text(
        "generation:\n  gen_kwargs: max_new_tokens=512\n"
        "capability:\n"
        "  instruction_following:\n    enabled: true\n",
        encoding="utf-8",
    )

    def fake_subproc(cmd, capture_output=True, text=True, check=False, env=None):
        work = Path(cmd[cmd.index("--work-dir") + 1])
        model_id = cmd[cmd.index("--model") + 1]
        rep_dir = work / "reports" / model_id
        rep_dir.mkdir(parents=True, exist_ok=True)
        (rep_dir / "ifbench.json").write_text(
            json.dumps({"score": 0.80, "metrics": [{"name": "prompt_level_strict", "score": 0.80}]}),
            encoding="utf-8",
        )
        (work / "configs").mkdir(parents=True, exist_ok=True)
        (work / "configs" / "task_config.yaml").write_text(
            "api_url: http://127.0.0.1:8000/v1\neval_type: openai_api\n", encoding="utf-8",
        )
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(cap_mod.subprocess, "run", fake_subproc)
    monkeypatch.setattr(cap_mod, "command_version", lambda name: {"version": "1.0.0", "command": name, "read_from": "test"})

    # Agentic eval with vLLM prefix caching ON succeeds without blocking and records vllm_determinism!
    rc = cli.main([
        "agentic", "--runner", "evalscope", "--side", "base",
        "--model", "org/base-model", "--run-dir", str(run_dir),
        "--config-root", str(cfg_root), "--tasks", "ifbench",
        "--server-args", "--no-enable-flashinfer-autotune --enable-prefix-caching --max-model-len 16384",
    ])
    assert rc == 0
    ag_ev = manifest_mod.load(run_dir)["events"][-1]
    assert ag_ev["event"] == "agentic" and ag_ev["status"] == "ok"
    det = ag_ev["details"]["vllm_determinism"]
    assert det["flashinfer_autotune"]["effective"] is False
    assert det["prefix_caching"]["effective"] is True
    ag_json = json.loads((run_dir / "agentic" / "base" / "agentic_evalscope.json").read_text(encoding="utf-8"))
    assert ag_json["vllm_determinism"]["flashinfer_autotune"]["effective"] is False
    assert ag_json["vllm_determinism"]["prefix_caching"]["effective"] is True

    # Non-vLLM server flags (llama.cpp) do NOT get vllm_determinism attached
    rc_llama = cli.main([
        "agentic", "--runner", "evalscope", "--side", "edited",
        "--model", str(run_dir / "artifacts"), "--run-dir", str(run_dir),
        "--config-root", str(cfg_root), "--tasks", "ifbench",
        "--server-args", "--ctx-size 16384 --no-cache-prompt",
    ])
    assert rc_llama == 0
    llama_ev = manifest_mod.load(run_dir)["events"][-1]
    assert "vllm_determinism" not in llama_ev["details"]

    # publish.server_settings separates mismatched determinism flags between base and edited
    base_det = {"server": {"args": ["--dtype", "bfloat16", "--no-enable-flashinfer-autotune", "--enable-prefix-caching"]}}
    edit_same = {"server": {"args": ["--dtype", "bfloat16", "--no-enable-flashinfer-autotune", "--enable-prefix-caching"]}}
    edit_diff = {"server": {"args": ["--dtype", "bfloat16", "--enable-flashinfer-autotune", "--enable-prefix-caching"]}}
    assert publish.server_settings(base_det) == publish.server_settings(edit_same)
    assert publish.server_settings(base_det) != publish.server_settings(edit_diff)

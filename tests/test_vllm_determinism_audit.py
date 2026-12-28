"""Unit tests for issue #1403: comprehensive vLLM determinism audit across extract/edit/eval/serve,
4-point startup self-test (warmup discard, live NaN/Inf detection, APC hit=0 & 50:50 bimodal parity,
repeatability & chunked-prefill alignment), QSA visible length >= 2,052 guard, and hybrid APC page
granularity diagnostics."""

from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace

import pytest

from ablator import backend, manifest as manifest_mod, serve, served as served_mod, vllm_determinism as vdet
from ablator.artifacts import artifact_hashes

REV_A = "a" * 40


def _make_run_dir(tmp_path: Path, config_dict: dict) -> Path:
    run_dir = tmp_path / "run"
    m = manifest_mod.init_manifest(run_dir, model="org/test-model", config="edit", seed=0)
    manifest_mod.update(m, provenance={"source": "org/test-model", "revision": REV_A})
    manifest_mod.write(run_dir, m)
    artifacts = run_dir / "artifacts"
    artifacts.mkdir(parents=True, exist_ok=True)
    (artifacts / "config.json").write_text(json.dumps(config_dict), encoding="utf-8")
    (artifacts / "model.safetensors").write_bytes(b"fake-bf16-weights")
    sizes = {p.name: p.stat().st_size for p in sorted(artifacts.iterdir()) if p.is_file()}
    hashes = artifact_hashes(artifacts)
    manifest_mod.append_event(
        run_dir,
        m,
        "save",
        status="ok",
        path=str(artifacts),
        sizes=sizes,
        hashes=hashes,
        model="org/test-model",
        resolved_revision=REV_A,
    )
    return run_dir


def _ok_completion(
    text: str = "4",
    top_lp: dict[str, float] | None = None,
    *,
    cached_tokens: int | None = 0,
    prompt_tokens: int = 18,
    include_ptd: bool = True,
) -> dict:
    lp = {"4": -0.05, "5": -3.1, "3": -4.2} if top_lp is None else top_lp
    usage: dict = {"prompt_tokens": prompt_tokens, "completion_tokens": 1}
    if include_ptd:
        usage["prompt_tokens_details"] = {"cached_tokens": cached_tokens}
    return {
        "id": "cmpl-test",
        "choices": [
            {
                "text": text,
                "finish_reason": "stop",
                "logprobs": {
                    "tokens": [text],
                    "token_logprobs": [next(iter(lp.values())) if lp else -0.1],
                    "top_logprobs": [lp] if lp is not None else [],
                },
            }
        ],
        "usage": usage,
    }


class _FakeHTTPResp:
    def __init__(self, body: dict, status: int = 200):
        self.status = status
        self._raw = json.dumps(body, allow_nan=True).encode("utf-8")

    def read(self) -> bytes:
        return self._raw

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class _ScriptedOpener:
    def __init__(self, handler):
        self._handler = handler
        self.calls: list[dict] = []

    def open(self, req, timeout=30.0):
        body = json.loads(req.data.decode("utf-8"))
        self.calls.append(body)
        resp_dict = self._handler(len(self.calls) - 1, body)
        return _FakeHTTPResp(resp_dict)


# -- 1. Full audit preset parsing & enforcement across extract/edit/eval/serve -


def test_audit_preset_enforcement_across_extract_edit_eval_and_serve(tmp_path, monkeypatch):
    # Full compliant CLI preset
    good_args = vdet.vllm_deterministic_audit_flags()
    det_good = vdet.inspect_vllm_cli_args(good_args, environ={})
    assert det_good["flashinfer_autotune"]["effective"] is False
    assert det_good["prefix_caching"]["effective"] is False
    assert det_good["kv_cache_dtype"]["is_bf16"] is True
    assert det_good["prompt_tokens_details"]["effective"] is True
    assert det_good["max_logprobs"] == 200
    assert det_good["audit_preset_compliant"] is True
    assert det_good["warnings"] == []

    for stage in ("extract", "edit", "eval", "serve"):
        res = vdet.check_vllm_audit_preset(
            det_good, stage=stage, require_audit=True, min_max_logprobs=200
        )
        assert res["compliant"] is True
        assert res["allowed"] is True
        assert res["violations"] == []

    # Deficient configurations caught for extract/edit/eval:
    # (a) autotune unspecified, (b) APC enabled, (c) fp8_per_token_head KV, (d) no prompt_tokens_details, (e) max_logprobs=20
    bad_args = [
        "--dtype", "bfloat16",
        "--enable-prefix-caching",
        "--kv-cache-dtype", "fp8_per_token_head",
        "--max-logprobs", "20",
    ]
    det_bad = vdet.inspect_vllm_cli_args(bad_args, environ={})
    assert det_bad["audit_preset_compliant"] is False
    assert any("fp8_per_token_head" in w for w in det_bad["warnings"])

    for stage in ("extract", "edit", "eval"):
        res_bad = vdet.check_vllm_audit_preset(
            det_bad, stage=stage, require_audit=True, min_max_logprobs=200
        )
        assert res_bad["compliant"] is False
        assert res_bad["allowed"] is False
        assert res_bad["checks"]["flashinfer_autotune_disabled"] is False
        assert res_bad["checks"]["prefix_caching_disabled"] is False
        assert res_bad["checks"]["kv_cache_dtype_bf16"] is False
        assert res_bad["checks"]["prompt_tokens_details_enabled"] is False
        assert res_bad["checks"]["max_logprobs_sufficient"] is False
        assert len(res_bad["violations"]) == 5
        assert "error" in res_bad

    # FP16 KV cache is explicitly rejected under strict audit (68K argmax flip hazard)
    det_fp16 = vdet.inspect_vllm_cli_args(
        [
            "--no-enable-flashinfer-autotune",
            "--no-enable-prefix-caching",
            "--kv-cache-dtype", "fp16",
            "--enable-prompt-tokens-details",
            "--max-logprobs", "200",
        ],
        environ={},
    )
    res_fp16 = vdet.check_vllm_audit_preset(det_fp16, stage="eval", require_audit=True)
    assert res_fp16["allowed"] is False
    assert res_fp16["checks"]["kv_cache_dtype_bf16"] is False

    # model_args parsing also recognizes kv_cache_dtype, enable_prompt_tokens_details, max_logprobs
    det_ma = vdet.inspect_vllm_model_args(
        "pretrained=org/m,enable_flashinfer_autotune=False,enable_prefix_caching=False,"
        "kv_cache_dtype=bfloat16,enable_prompt_tokens_details=True,max_logprobs=200",
        environ={},
    )
    assert det_ma["audit_preset_compliant"] is True
    assert det_ma["max_logprobs"] == 200

    # backend.vllm_serve_args deterministic_audit=True enforces all audit flags & refuses conflicts
    b_args = backend.vllm_serve_args({}, "org/model", deterministic_audit=True)
    assert "--no-enable-flashinfer-autotune" in b_args
    assert "--no-enable-prefix-caching" in b_args
    assert "--kv-cache-dtype" in b_args and b_args[b_args.index("--kv-cache-dtype") + 1] == "bfloat16"
    assert "--enable-prompt-tokens-details" in b_args
    assert "--max-logprobs" in b_args and b_args[b_args.index("--max-logprobs") + 1] == "200"
    with pytest.raises(ValueError, match="enable_prompt_tokens_details=False"):
        backend.vllm_serve_args({}, "org/model", deterministic_audit=True, enable_prompt_tokens_details=False)
    with pytest.raises(ValueError, match="max_logprobs >= 200"):
        backend.vllm_serve_args({}, "org/model", deterministic_audit=True, max_logprobs=50)

    # serve.build_plan(..., deterministic_audit=True) injects full audit preset & refuses conflicting flags
    run_dir = _make_run_dir(tmp_path, {"model_type": "qwen3", "torch_dtype": "bfloat16"})
    monkeypatch.setattr(backend, "vllm_takes_flashinfer_autotune", lambda: True)
    monkeypatch.setattr(backend, "vllm_takes_prompt_tokens_details", lambda: True)
    monkeypatch.setattr(serve, "resolve_vllm_command", lambda *_a, **_kw: (["vllm", "serve"], True))

    plan = serve.build_plan(run_dir, "edited", require_vllm=False, deterministic_audit=True)
    assert "--no-enable-flashinfer-autotune" in plan.server_args
    assert "--no-enable-prefix-caching" in plan.server_args
    assert "--enable-prompt-tokens-details" in plan.server_args
    assert "--max-logprobs" in plan.server_args
    assert plan.audit_preset_check is not None and plan.audit_preset_check["compliant"] is True

    with pytest.raises(ValueError, match="refuses --no-enable-prompt-tokens-details"):
        serve.build_plan(
            run_dir, "edited", require_vllm=False, deterministic_audit=True,
            extra_args=["--no-enable-prompt-tokens-details"],
        )
    with pytest.raises(ValueError, match="--max-logprobs >= 200"):
        serve.build_plan(
            run_dir, "edited", require_vllm=False, deterministic_audit=True,
            extra_args=["--max-logprobs", "32"],
        )


# -- 2. 4-point startup self-test (warmup, NaN/Inf, APC hit=0 & parity, repeat)


def test_startup_self_test_warmup_discard_nan_detection_apc_hits_and_repeatability():
    # (a) Happy path: 2 warmup requests discarded + 2 identical measured probes with cached_tokens=0, top_logprobs=200
    def healthy_handler(call_idx: int, body: dict) -> dict:
        if call_idx < 2:
            # Warmup requests can return noisy/short output and must be discarded without failing
            return {"choices": [{"text": "warmup"}], "usage": {"prompt_tokens": 3}}
        assert body["logprobs"] == 200
        assert "logprob_token_ids" not in body
        return _ok_completion("4", {"4": -0.02, "5": -4.0}, cached_tokens=0, prompt_tokens=20)

    opener = _ScriptedOpener(healthy_handler)
    rep = serve.startup_self_test_vllm(
        "http://127.0.0.1:8000/v1",
        "org/model",
        opener=opener,
        warmup_requests=2,
        deterministic_audit=True,
        chunk_size=16,
        chunked_prefill_enabled=True,
    )
    assert rep["ok"] is True
    assert len(opener.calls) == 4  # 2 warmup + 2 measured repeatability probes
    assert rep["warmup_discarded"] == 2
    assert rep["live_inference_finite"] is True
    assert rep["top_logprobs_requested"] == 200
    assert rep["apc_audit"]["zero_apc_hits_verified"] is True
    assert rep["repeatability"]["all_digests_equal"] is True
    assert rep["repeatability"]["argmax_all_equal"] is True
    assert rep["chunked_prefill_alignment"]["chunk_size"] == 16
    assert rep["chunked_prefill_alignment"]["unique_tail_remainders"] == [4]  # 20 % 16 == 4
    assert rep["chunked_prefill_alignment"]["tail_remainders_uniform"] is True

    # Cross-restart comparison across 10 independent restarts x 2 requests = 20 measured runs
    restarts = [dict(rep) for _ in range(10)]
    cmp_ok = serve.compare_restart_self_tests(restarts)
    assert cmp_ok["ok"] is True
    assert cmp_ok["restarts_compared"] == 10
    assert cmp_ok["total_measured_requests"] == 20

    # (b) NaN/Inf logprobs after /health MUST fail (e.g. fp8_per_token_head returning 60/60 NaN)
    def nan_lp_handler(call_idx: int, _body: dict) -> dict:
        if call_idx < 2:
            return {"choices": [{"text": "w"}]}
        return _ok_completion("4", {"4": float("nan"), "5": -2.0}, cached_tokens=0)

    with pytest.raises(ValueError, match="non-finite"):
        serve.startup_self_test_vllm(
            "http://127.0.0.1:8000/v1", "org/model", opener=_ScriptedOpener(nan_lp_handler)
        )

    # String "NaN" / "-Infinity" in logprobs JSON also caught
    def str_inf_handler(call_idx: int, _body: dict) -> dict:
        if call_idx < 2:
            return {"choices": [{"text": "w"}]}
        return {
            "choices": [{"text": "4", "logprobs": {"top_logprobs": [{"4": "-Infinity"}]}}],
            "usage": {"prompt_tokens": 10, "prompt_tokens_details": {"cached_tokens": 0}},
        }

    with pytest.raises(ValueError, match="non-finite"):
        serve.startup_self_test_vllm(
            "http://127.0.0.1:8000/v1", "org/model", opener=_ScriptedOpener(str_inf_handler)
        )

    # Empty top_logprobs (empty logprob_token_ids bug) caught
    def empty_lp_handler(call_idx: int, _body: dict) -> dict:
        if call_idx < 2:
            return {"choices": [{"text": "w"}]}
        return _ok_completion("4", {}, cached_tokens=0)

    with pytest.raises(ValueError, match="empty step-0 top_logprobs"):
        serve.startup_self_test_vllm(
            "http://127.0.0.1:8000/v1", "org/model", opener=_ScriptedOpener(empty_lp_handler)
        )

    # (c) Unexpected APC cache hit contamination MUST fail during deterministic audit
    def apc_hit_handler(call_idx: int, _body: dict) -> dict:
        if call_idx < 2:
            return {"choices": [{"text": "w"}]}
        return _ok_completion("4", {"4": -0.02, "5": -4.0}, cached_tokens=64)

    with pytest.raises(ValueError, match="APC prefix-cache hit"):
        serve.startup_self_test_vllm(
            "http://127.0.0.1:8000/v1", "org/model", opener=_ScriptedOpener(apc_hit_handler)
        )

    # Missing prompt_tokens_details when required MUST fail
    def missing_ptd_handler(call_idx: int, _body: dict) -> dict:
        if call_idx < 2:
            return {"choices": [{"text": "w"}]}
        return _ok_completion("4", {"4": -0.02, "5": -4.0}, include_ptd=False)

    with pytest.raises(ValueError, match="usage.prompt_tokens_details"):
        serve.startup_self_test_vllm(
            "http://127.0.0.1:8000/v1", "org/model", opener=_ScriptedOpener(missing_ptd_handler)
        )

    # (d) Repeatability failure (FlashInfer autotune / step-0 drift flipping argmax) MUST fail
    def drift_handler(call_idx: int, _body: dict) -> dict:
        if call_idx < 2:
            return {"choices": [{"text": "w"}]}
        if call_idx == 2:
            return _ok_completion("4", {"4": -0.1, "5": -1.5}, cached_tokens=0)
        return _ok_completion("5", {"4": -2.4, "5": -0.2}, cached_tokens=0)

    with pytest.raises(ValueError, match="repeatability failed"):
        serve.startup_self_test_vllm(
            "http://127.0.0.1:8000/v1", "org/model", opener=_ScriptedOpener(drift_handler)
        )


def test_startup_self_test_fresh_vs_apc_bimodal_50_50_logit_parity():
    # Simulate the empirical 50:50 bimodal APC hit bug:
    # fresh prefill (cached=0) gives {"4": -0.05, "5": -3.1};
    # repeats 1 & 3 (cached=128) match fresh, repeats 2 & 4 (cached=128) flip argmax to "5"!
    def bimodal_handler(call_idx: int, _body: dict) -> dict:
        # call 0: measured probe (warmup=0, repeatability=False), call 1: fresh parity, calls 2..5: APC hits
        if call_idx in (0, 1):
            return _ok_completion("4", {"4": -0.05, "5": -3.1}, cached_tokens=0, prompt_tokens=160)
        if call_idx in (2, 4):
            return _ok_completion("4", {"4": -0.05, "5": -3.1}, cached_tokens=128, prompt_tokens=160)
        return _ok_completion("5", {"4": -2.8, "5": -0.12}, cached_tokens=128, prompt_tokens=160)

    with pytest.raises(ValueError, match="bimodal_detected=True"):
        serve.startup_self_test_vllm(
            "http://127.0.0.1:8000/v1",
            "org/model",
            opener=_ScriptedOpener(bimodal_handler),
            warmup_requests=0,
            deterministic_audit=False,
            expect_zero_apc_hits=False,
            check_repeatability=False,
            check_apc_logit_parity=True,
            apc_parity_repeats=4,
            fail_on_apc_parity_mismatch=True,
        )

    # Non-failing inspection returns structured bimodal diagnostics
    rep_diag = serve.startup_self_test_vllm(
        "http://127.0.0.1:8000/v1",
        "org/model",
        opener=_ScriptedOpener(bimodal_handler),
        warmup_requests=0,
        deterministic_audit=False,
        expect_zero_apc_hits=False,
        check_repeatability=False,
        check_apc_logit_parity=True,
        apc_parity_repeats=4,
        fail_on_apc_parity_mismatch=False,
    )
    parity = rep_diag["apc_logit_parity"]
    assert parity["apc_hits_observed"] == 4
    assert parity["matched_hits"] == 2
    assert parity["mismatched_hits"] == 2
    assert parity["argmax_flips"] == 2
    assert parity["bimodal_detected"] is True
    assert parity["parity_ok"] is False


def test_served_generation_top_200_logprobs_apc_audit_and_self_test():
    # Mock ServedGeneration with a scripted POST handler
    calls: list[dict] = []

    def fake_get(url, _timeout, _headers):
        if url.endswith("/v1/models"):
            return {"data": [{"id": "Qwen/Qwen4-27B", "max_model_len": 4096}]}
        return {"version": "0.35.0"}

    def fake_post(_url, body, _timeout, _headers):
        calls.append(dict(body))
        return _ok_completion("A", {"A": -0.01, "B": -4.5}, cached_tokens=0, prompt_tokens=len(body["prompt"]) if isinstance(body["prompt"], list) else 24)

    sg = served_mod.ServedGeneration(
        "http://127.0.0.1:8000",
        concurrency=1,
        post=fake_post,
        get=fake_get,
        extra_request_fields={"logprob_token_ids": []},  # must be stripped automatically!
        expect_zero_apc_hits=True,
        require_prompt_tokens_details=True,
    )
    sg.describe()

    # 1. Default top_logprobs=200 avoids empty logprob_token_ids bug and audits APC hit=0
    lps = sg.first_token_top_logprobs([[1, 2, 3, 4], [5, 6, 7, 8, 9]])
    assert len(lps) == 2
    assert calls[0]["logprobs"] == 200
    assert "logprob_token_ids" not in calls[0]
    assert sg.prompt_tokens_details_seen == 2
    assert sg.apc_hit_requests == 0

    # 2. Startup 4-point self-test via ServedGeneration attaches startup_self_test onto server record
    st = sg.startup_self_test(warmup_requests=2, deterministic_audit=True, chunk_size=16)
    assert st["ok"] is True
    assert sg.server["startup_self_test"]["apc_audit"]["zero_apc_hits_verified"] is True

    # 3. NaN in first_token_top_logprobs is rejected
    def nan_post(_url, _body, _timeout, _headers):
        return _ok_completion("A", {"A": float("nan")}, cached_tokens=0)

    sg_nan = served_mod.ServedGeneration("http://127.0.0.1:8000", concurrency=1, post=nan_post, get=fake_get)
    sg_nan.describe()
    with pytest.raises(ValueError, match="non-finite"):
        sg_nan.first_token_top_logprobs([[1, 2, 3]])

    # 4. APC hit > 0 in first_token_top_logprobs is rejected when expect_zero_apc_hits=True
    def hit_post(_url, _body, _timeout, _headers):
        return _ok_completion("A", {"A": -0.01}, cached_tokens=32)

    sg_hit = served_mod.ServedGeneration(
        "http://127.0.0.1:8000", concurrency=1, post=hit_post, get=fake_get, expect_zero_apc_hits=True
    )
    sg_hit.describe()
    with pytest.raises(ValueError, match="APC cache hit"):
        sg_hit.first_token_top_logprobs([[1, 2, 3]])


# -- 3. QSA >= 2,052 length guard & hybrid APC granularity recorded in manifest


def test_qsa_2052_length_guard_and_hybrid_apc_granularity_recorded_in_manifest(tmp_path, monkeypatch):
    # QSA model detection: matches Qwen4 / QSA markers, never false-positives on dense Qwen3
    assert backend.is_qsa_config({"model_type": "qwen3"})[0] is False
    assert backend.is_qsa_config({"model_type": "qwen4_moe"})[0] is True
    assert backend.is_qsa_config({"layer_types": ["full_attention", "qsa"]})[0] is True
    assert backend.is_qsa_config({"qsa_top_k": 512})[0] is True

    # Exact QSA boundary: 2051 -> safe (6/6 identical); 2052 -> non-deterministic risk (6/6 distinct digests)
    qsa_cfg = {"model_type": "qwen4_moe", "torch_dtype": "bfloat16"}
    g_2051 = vdet.check_qsa_visible_length_guard([1024, 2051], config=qsa_cfg, strict=True)
    assert g_2051["applies"] is True
    assert g_2051["nondeterministic_risk"] is False
    assert g_2051["blocked"] is False
    assert g_2051["warning"] is None

    g_2052 = vdet.check_qsa_visible_length_guard([1024, 2052, 4096], config=qsa_cfg, strict=False)
    assert g_2052["applies"] is True
    assert g_2052["nondeterministic_risk"] is True
    assert g_2052["violating_count"] == 2
    assert g_2052["blocked"] is False
    assert "2,052" in (g_2052["warning"] or "")

    g_2052_strict = vdet.check_qsa_visible_length_guard(2052, config=qsa_cfg, strict=True)
    assert g_2052_strict["blocked"] is True
    assert "error" in g_2052_strict

    # Hybrid APC granularity diagnostics (2,112 page size vs short prompts -> 0% hit rate & TTFT risk)
    hybrid_cfg = {"model_type": "qwen3_5", "layer_types": ["linear_attention", "full_attention"], "torch_dtype": "bfloat16"}
    h_bad = vdet.diagnose_hybrid_apc_granularity(
        config=hybrid_cfg, apc_enabled=True, prompt_lengths=[256, 512, 1024, 2000]
    )
    assert h_bad["applies"] is True
    assert h_bad["default_page_size"] == 2112
    assert h_bad["expected_zero_hit_rate"] is True
    assert h_bad["counterproductive_short_prompt_risk"] is True
    assert h_bad["hash_physical_split"] is False
    assert any("prefix_match_unit=64" in r for r in h_bad["recommendations"])

    # With Kimi K3 hash/physical granularity split (prefix_match_unit=64) -> hits become possible
    h_split = vdet.diagnose_hybrid_apc_granularity(
        config=hybrid_cfg, apc_enabled=True, prompt_lengths=[256, 512, 1024], prefix_match_unit=64
    )
    assert h_split["hash_physical_split"] is True
    assert h_split["expected_zero_hit_rate"] is False
    assert h_split["counterproductive_short_prompt_risk"] is False

    # End-to-end: serve.LaunchPlan.record() + ServedGeneration.audit_determinism() -> manifest.yaml round-trip
    qsa_hybrid_cfg = {
        "model_type": "qwen4_moe",
        "layer_types": ["linear_attention", "qsa"],
        "torch_dtype": "bfloat16",
    }
    run_dir = _make_run_dir(tmp_path, qsa_hybrid_cfg)
    monkeypatch.setattr(backend, "vllm_takes_flashinfer_autotune", lambda: True)
    monkeypatch.setattr(backend, "vllm_takes_prompt_tokens_details", lambda: True)
    monkeypatch.setattr(serve, "resolve_vllm_command", lambda *_a, **_kw: (["vllm", "serve"], True))

    plan = serve.build_plan(
        run_dir,
        "edited",
        require_vllm=False,
        deterministic_audit=False,
        extra_args=["--max-model-len", "4096", "--enable-prefix-caching"],
    )
    rec = plan.record()
    assert rec["qsa_length_guard"]["nondeterministic_risk"] is True
    assert rec["hybrid_apc_diagnostics"]["applies"] is True
    assert rec["hybrid_apc_diagnostics"]["page_size"] == 2112

    # ServedGeneration.audit_determinism() records QSA + hybrid APC + preset check into manifest event
    sg = served_mod.ServedGeneration(
        "http://127.0.0.1:8000",
        model="Qwen/Qwen4-27B",
        post=lambda *_a: _ok_completion(),
        get=lambda url, *_a: {"data": [{"id": "Qwen/Qwen4-27B", "max_model_len": 4096}]} if url.endswith("/v1/models") else {},
    )
    sg.describe()
    audit = sg.audit_determinism(
        vdet.vllm_deterministic_audit_flags() + ["--max-num-batched-tokens", "512"],
        stage="eval",
        model_config=qsa_hybrid_cfg,
        prompt_lengths=[512, 2052],
        require_audit=True,
        min_max_logprobs=200,
        strict_qsa_length=False,
    )
    assert audit["preset_check"]["compliant"] is True
    assert audit["qsa_length_guard"]["nondeterministic_risk"] is True
    assert audit["hybrid_apc_diagnostics"]["applies"] is True
    assert audit["chunked_prefill_alignment"]["chunk_size"] == 512

    # Strict QSA blocks visible length >= 2,052
    with pytest.raises(ValueError, match="2,052"):
        sg.audit_determinism(
            vdet.vllm_deterministic_audit_flags(),
            stage="extract",
            model_config=qsa_hybrid_cfg,
            prompt_lengths=[2052],
            require_audit=True,
            strict_qsa_length=True,
        )

    # Persist into manifest.yaml and verify lossless round-trip
    m = manifest_mod.load(run_dir)
    manifest_mod.append_event(run_dir, m, "eval", status="ok", generation_server=sg.record(), serve_record=rec)
    reloaded = manifest_mod.load(run_dir)
    ev = reloaded["events"][-1]["details"]
    assert ev["generation_server"]["server"]["vllm_determinism_audit"]["qsa_length_guard"]["nondeterministic_risk"] is True
    assert ev["generation_server"]["server"]["vllm_determinism_audit"]["hybrid_apc_diagnostics"]["default_page_size"] == 2112
    assert ev["serve_record"]["qsa_length_guard"]["threshold"] == 2052
    assert ev["serve_record"]["hybrid_apc_diagnostics"]["applies"] is True


def test_launch_and_verify_runs_4point_self_test_and_stops_process_on_nan_or_apc_hit(tmp_path, monkeypatch):
    run_dir = _make_run_dir(tmp_path, {"model_type": "qwen4_moe", "max_position_embeddings": 8192, "torch_dtype": "bfloat16"})
    monkeypatch.setattr(backend, "vllm_takes_flashinfer_autotune", lambda: True)
    monkeypatch.setattr(backend, "vllm_takes_prompt_tokens_details", lambda: True)
    monkeypatch.setattr(serve, "resolve_vllm_command", lambda *_a, **_kw: (["vllm", "serve"], True))

    plan = serve.build_plan(run_dir, "edited", require_vllm=False, deterministic_audit=True)
    # Falls back to config.json max_position_embeddings (8192 >= 2052) when --max-model-len is omitted!
    assert plan.qsa_length_guard is not None
    assert plan.qsa_length_guard["nondeterministic_risk"] is True

    stopped_pids: list[int] = []

    class _FakeProc:
        def __init__(self, pid: int = 4242):
            self.pid = pid
            self.returncode = None

        def poll(self):
            return self.returncode

    monkeypatch.setattr(serve, "stop_process", lambda proc: stopped_pids.append(proc.pid))

    def _run_launch(handler):
        monkeypatch.setattr(serve, "_DIRECT_OPENER", _ScriptedOpener(handler))
        return serve.launch_and_verify(
            plan,
            log=tmp_path / "vllm.log",
            popen=lambda *_a, **_kw: _FakeProc(),
            fetch_models=lambda _ep: [{"id": plan.served_model_name, "root": str(plan.target.weights_dir)}],
            fetch_version=lambda _ep: "0.35.0",
            is_free=lambda _h, _p: True,
            lock_dir=tmp_path / "locks",
            started_at=lambda _pid: 12345,
            owns_socket=lambda *_a: True,
            echo=lambda _msg: None,
        )

    # 1. Healthy deterministic server passes 4-point self-test and writes startup_self_test into record
    _proc, rec = _run_launch(
        lambda idx, _b: {"choices": [{"text": "w"}]} if idx < 2 else _ok_completion("4", {"4": -0.05, "5": -3.0}, cached_tokens=0)
    )
    assert rec["startup_self_test"]["ok"] is True
    assert rec["startup_self_test"]["warmup_discarded"] == 2
    assert rec["startup_self_test"]["apc_audit"]["zero_apc_hits_verified"] is True
    assert rec["qsa_length_guard"]["nondeterministic_risk"] is True

    # 2. Server returning NaN logprobs after /v1/models health passes -> killed & RuntimeError raised
    stopped_pids.clear()
    with pytest.raises(RuntimeError, match="non-finite"):
        _run_launch(
            lambda idx, _b: {"choices": [{"text": "w"}]} if idx < 2 else _ok_completion("4", {"4": float("nan")}, cached_tokens=0)
        )
    assert set(stopped_pids) == {4242}

    # 3. Server returning cached_tokens=null or cached_tokens>0 -> killed & RuntimeError raised
    stopped_pids.clear()
    with pytest.raises(RuntimeError, match="cached_tokens"):
        _run_launch(
            lambda idx, _b: {"choices": [{"text": "w"}]} if idx < 2 else _ok_completion("4", {"4": -0.05}, cached_tokens=None)
        )
    assert set(stopped_pids) == {4242}

    stopped_pids.clear()
    with pytest.raises(RuntimeError, match="APC prefix-cache hit"):
        _run_launch(
            lambda idx, _b: {"choices": [{"text": "w"}]} if idx < 2 else _ok_completion("4", {"4": -0.05}, cached_tokens=16)
        )
    assert set(stopped_pids) == {4242}


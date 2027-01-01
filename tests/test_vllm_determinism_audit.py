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

    # model_args parsing (offline lm-eval LLM) does NOT require server-only enable_prompt_tokens_details,
    # but DOES require explicit seed=0 because lm-eval's VLLM wrapper defaults seed=1234.
    det_ma = vdet.inspect_vllm_model_args(
        "pretrained=org/m,enable_flashinfer_autotune=False,enable_prefix_caching=False,"
        "kv_cache_dtype=bfloat16,max_logprobs=200,seed=0",
        environ={},
    )
    assert det_ma["audit_preset_compliant"] is True
    assert det_ma["max_logprobs"] == 200
    assert vdet.check_vllm_audit_preset(det_ma, stage="eval", require_audit=True)["compliant"] is True

    det_ma_no_seed = vdet.inspect_vllm_model_args(
        "pretrained=org/m,enable_flashinfer_autotune=False,enable_prefix_caching=False,"
        "kv_cache_dtype=bfloat16,max_logprobs=200",
        environ={},
    )
    assert det_ma_no_seed["audit_preset_compliant"] is False
    res_ma_no_seed = vdet.check_vllm_audit_preset(det_ma_no_seed, stage="eval", require_audit=True)
    assert res_ma_no_seed["allowed"] is False
    assert res_ma_no_seed["checks"]["seed_zero_or_default"] is False

    # vLLM CacheDType requires "bfloat16" (not "bf16"); --max-logprobs -1 means unlimited
    det_bf16_short = vdet.inspect_vllm_cli_args(
        ["--no-enable-flashinfer-autotune", "--no-enable-prefix-caching", "--kv-cache-dtype", "bf16", "--enable-prompt-tokens-details"],
        environ={},
    )
    assert det_bf16_short["kv_cache_dtype"]["is_bf16"] is False
    assert vdet.check_vllm_audit_preset(det_bf16_short, stage="serve", require_audit=True)["allowed"] is False

    det_unlim = vdet.inspect_vllm_cli_args(
        ["--no-enable-flashinfer-autotune", "--no-enable-prefix-caching", "--kv-cache-dtype", "bfloat16", "--enable-prompt-tokens-details", "--max-logprobs", "-1"],
        environ={},
    )
    assert vdet.check_vllm_audit_preset(det_unlim, stage="serve", require_audit=True, min_max_logprobs=200)["compliant"] is True

    # backend.vllm_serve_args deterministic_audit=True enforces all audit flags & refuses conflicts
    b_args = backend.vllm_serve_args({}, "org/model", deterministic_audit=True)
    assert "--no-enable-flashinfer-autotune" in b_args
    assert "--no-enable-prefix-caching" in b_args
    assert "--kv-cache-dtype" in b_args and b_args[b_args.index("--kv-cache-dtype") + 1] == "bfloat16"
    assert "--enable-prompt-tokens-details" in b_args
    assert "--max-logprobs" in b_args and b_args[b_args.index("--max-logprobs") + 1] == "200"
    with pytest.raises(ValueError, match="enable_prompt_tokens_details=False"):
        backend.vllm_serve_args({}, "org/model", deterministic_audit=True, enable_prompt_tokens_details=False)
    with pytest.raises(ValueError, match="max_logprobs == -1 or >= 200"):
        backend.vllm_serve_args({}, "org/model", deterministic_audit=True, max_logprobs=50)

    # Calling real (unmocked) vllm_takes_prompt_tokens_details() must never raise UnboundLocalError (PR #1434 Critical)
    ptd_probe = backend.vllm_takes_prompt_tokens_details()
    assert ptd_probe in (True, False, None)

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
    with pytest.raises(ValueError, match="--max-logprobs"):
        serve.build_plan(
            run_dir, "edited", require_vllm=False, deterministic_audit=True,
            extra_args=["--max-logprobs", "32"],
        )
    # Underscore-form flags MUST NOT bypass deterministic audit enforcement (PR #1434 Claude Major 1)
    with pytest.raises(ValueError, match="kv-cache-dtype"):
        serve.build_plan(
            run_dir, "edited", require_vllm=False, deterministic_audit=True,
            extra_args=["--kv_cache_dtype", "fp8"],
        )
    with pytest.raises(ValueError, match="--max-logprobs"):
        serve.build_plan(
            run_dir, "edited", require_vllm=False, deterministic_audit=True,
            extra_args=["--max_logprobs", "20"],
        )
    # --max-logprobs -1 (vLLM unlimited) is allowed in both normal and deterministic-audit launches
    plan_unlim = serve.build_plan(
        run_dir, "edited", require_vllm=False, deterministic_audit=True,
        extra_args=["--max-logprobs", "-1"],
    )
    assert plan_unlim.record()["launch_parameters"]["max_logprobs"] == -1
    plan_norm_unlim = serve.build_plan(
        run_dir, "edited", require_vllm=False, deterministic_audit=False,
        extra_args=["--max-logprobs", "-1"],
    )
    assert plan_norm_unlim.record()["launch_parameters"]["max_logprobs"] == -1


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

    # Missing prompt_tokens_details in parity mode MUST raise (never silently pass; Claude Major 5)
    with pytest.raises(ValueError, match="cached_tokens"):
        serve.startup_self_test_vllm(
            "http://127.0.0.1:8000/v1",
            "org/model",
            opener=_ScriptedOpener(lambda _i, _b: _ok_completion("4", {"4": -0.05}, include_ptd=False)),
            warmup_requests=0,
            deterministic_audit=False,
            expect_zero_apc_hits=False,
            check_repeatability=False,
            check_apc_logit_parity=True,
        )

    # 0 APC hits observed with identical repeats -> parity_ok is None (unverified), NEVER True!
    rep_zero_hit = serve.startup_self_test_vllm(
        "http://127.0.0.1:8000/v1",
        "org/model",
        opener=_ScriptedOpener(lambda _i, _b: _ok_completion("4", {"4": -0.05, "5": -3.0}, cached_tokens=0)),
        warmup_requests=0,
        deterministic_audit=False,
        expect_zero_apc_hits=False,
        check_repeatability=False,
        check_apc_logit_parity=True,
        fail_on_apc_parity_mismatch=False,
    )
    assert rep_zero_hit["apc_logit_parity"]["apc_hits_observed"] == 0
    assert rep_zero_hit["apc_logit_parity"]["parity_ok"] is None

    # 0 APC hits but drifting repeats -> parity_ok is False and raises!
    def zero_hit_drift(call_idx: int, _b: dict) -> dict:
        if call_idx <= 1:
            return _ok_completion("4", {"4": -0.05, "5": -3.0}, cached_tokens=0)
        return _ok_completion("5", {"4": -2.5, "5": -0.1}, cached_tokens=0)

    with pytest.raises(ValueError, match="parity failed"):
        serve.startup_self_test_vllm(
            "http://127.0.0.1:8000/v1",
            "org/model",
            opener=_ScriptedOpener(zero_hit_drift),
            warmup_requests=0,
            deterministic_audit=False,
            expect_zero_apc_hits=False,
            check_repeatability=False,
            check_apc_logit_parity=True,
        )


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

    # 1. Audit mode (expect_zero_apc_hits=True) uses top_logprobs=200 and strips empty logprob_token_ids
    lps = sg.first_token_top_logprobs([[1, 2, 3, 4], [5, 6, 7, 8, 9]])
    assert len(lps) == 2
    assert calls[0]["logprobs"] == 200
    assert "logprob_token_ids" not in calls[0]
    assert sg.prompt_tokens_details_seen == 2
    assert sg.apc_hit_requests == 0

    # Normal (non-audit) mode keeps default top_logprobs=64 for servers capped below 200 (Codex P2b)
    norm_calls: list[dict] = []
    sg_norm = served_mod.ServedGeneration(
        "http://127.0.0.1:8000",
        concurrency=1,
        post=lambda _u, b, _t, _h: (norm_calls.append(dict(b)), _ok_completion("nan", {"nan": -0.2, "inf": -1.5}, cached_tokens=0))[1],
        get=fake_get,
    )
    sg_norm.describe()
    # Legitimate BPE tokens "nan"/"inf" with finite numeric logprobs MUST NOT be falsely rejected (Codex P2a / Claude Major 2)
    lps_norm = sg_norm.first_token_top_logprobs([[1, 2, 3]])
    assert norm_calls[0]["logprobs"] == 64
    assert lps_norm == [{"nan": -0.2, "inf": -1.5}]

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
    # QSA model detection: matches Qwen4 / QSA markers, never false-positives on dense Qwen3, "qsar", or use_qsa=0
    assert backend.is_qsa_config({"model_type": "qwen3"})[0] is False
    assert backend.is_qsa_config({"model_type": "qsar_chem"})[0] is False
    assert backend.is_qsa_config({"use_qsa": 0})[0] is False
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
    # Serve time keeps max_model_len separate from observed prompt lengths (Claude Major 3)
    assert rec["qsa_length_guard"]["max_visible_length"] is None
    assert rec["qsa_length_guard"]["max_model_len"] == 4096
    assert rec["qsa_length_guard"]["nondeterministic_risk"] is True
    assert rec["hybrid_apc_diagnostics"]["applies"] is True
    assert rec["hybrid_apc_diagnostics"]["prompt_count"] == 0
    assert rec["hybrid_apc_diagnostics"]["max_model_len"] == 4096
    assert rec["hybrid_apc_diagnostics"]["counterproductive_short_prompt_risk"] is True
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


def test_served_cli_workflows_wire_determinism_audit_and_qsa_generation_length(tmp_path, monkeypatch):
    """PR #1434 Codex P1 + Claude Major 4 & 6: CLI _served_generation (extract) and _trial_server (edit) wire
    vLLM determinism auditing, 4-point startup self-test, and generation visible-length (prompt + completion) QSA tracking."""
    from ablator import cli

    qsa_cfg = {"model_type": "qwen4_moe", "layer_types": ["linear_attention", "qsa"], "torch_dtype": "bfloat16"}
    model_dir = tmp_path / "qwen4_local"
    model_dir.mkdir()
    (model_dir / "config.json").write_text(json.dumps(qsa_cfg), encoding="utf-8")

    # Write full ablator-serve style records (matching read_server_record identity checks: endpoint/host/port/pid/model)
    def _make_record(path: Path, flags: list[str], *, port: int = 8000, served_name: str | None = None) -> None:
        sname = served_name or str(model_dir)
        full_args = [
            "--dtype", "bfloat16", "--host", "127.0.0.1", "--port", str(port),
            "--served-model-name", sname, *flags,
        ]
        path.write_text(
            json.dumps({
                "engine": "vllm",
                "model": str(model_dir),
                "served_model_name": sname,
                "endpoint": f"http://127.0.0.1:{port}/v1",
                "process": {"pid": 4242, "start_ticks": 99999},
                "server_args": " ".join(full_args),
            }),
            encoding="utf-8",
        )

    good_rec_path = tmp_path / "good_server.json"
    _make_record(good_rec_path, vdet.vllm_deterministic_audit_flags())
    bad_rec_path = tmp_path / "bad_server.json"
    _make_record(bad_rec_path, ["--enable-prefix-caching", "--kv-cache-dtype", "fp8"])
    wrong_port_rec_path = tmp_path / "wrong_port_server.json"
    _make_record(wrong_port_rec_path, vdet.vllm_deterministic_audit_flags(), port=9999)

    monkeypatch.setattr(cli, "process_started_at", lambda pid: 99999 if pid == 4242 else None)
    monkeypatch.setattr(cli, "process_owns_endpoint", lambda pid, _ep: pid == 4242)
    monkeypatch.setattr(serve, "verify_vllm_live", lambda *_a, **_kw: {"ok": True})

    def fake_get(url, _timeout, _headers):
        if url.endswith("/v1/models"):
            return {"data": [{"id": str(model_dir), "root": str(model_dir), "max_model_len": 4096}]}
        if url.endswith("/version"):
            return {"version": "0.35.0"}
        raise OSError("not found")

    def fake_post(_url, body, _timeout, _headers):
        prompt = body.get("prompt")
        if isinstance(prompt, list):
            # Generation call: 1,500-token prompt + 600 generated tokens = 2,100 visible tokens >= 2,052!
            return {
                "choices": [{"text": "ok", "token_ids": [7] * 600, "finish_reason": "stop"}],
                "usage": {
                    "prompt_tokens": len(prompt),
                    "completion_tokens": 600,
                    "prompt_tokens_details": {"cached_tokens": 0},
                },
            }
        return _ok_completion("4", {"4": -0.05, "5": -3.0}, cached_tokens=0, prompt_tokens=16)

    _orig_sg = served_mod.ServedGeneration

    def _mock_sg(*a, **kw):
        kw.setdefault("post", fake_post)
        kw.setdefault("get", fake_get)
        return _orig_sg(*a, **kw)

    monkeypatch.setattr(served_mod, "ServedGeneration", _mock_sg)

    # 1. Strict --generation-server-audit rejects non-compliant server record before loading weights
    bad_args = SimpleNamespace(
        generation_server="http://127.0.0.1:8000",
        generation_server_model=None,
        generation_server_concurrency=1,
        generation_server_timeout=30.0,
        generation_server_cache_prompt=None,
        generation_server_release=None,
        generation_server_trust_model=False,
        generation_server_record=str(bad_rec_path),
        generation_server_audit=True,
        model=str(model_dir),
    )
    with pytest.raises(SystemExit, match="deterministic audit preset violation"):
        cli._served_generation(bad_args)

    # 1b. Compliant record belonging to a DIFFERENT server (port 9999 != 8000) MUST be refused (Codex P1 / Claude Major 2)
    wrong_port_args = SimpleNamespace(**{**vars(bad_args), "generation_server_record": str(wrong_port_rec_path)})
    with pytest.raises(SystemExit, match="9999"):
        cli._served_generation(wrong_port_args)

    # 2. Strict --generation-server-audit with compliant record passes 4-point self-test & tracks prompt+gen visible length
    good_args = SimpleNamespace(**{**vars(bad_args), "generation_server_record": str(good_rec_path)})
    sg = cli._served_generation(good_args)
    assert sg.server["vllm_determinism_audit"]["preset_check"]["compliant"] is True
    assert sg.server["vllm_determinism_audit"]["preset_check"]["require_audit"] is True
    assert sg.server["startup_self_test"]["ok"] is True
    assert sg.server["startup_self_test"]["prompt"] == serve.DEFAULT_STARTUP_SELF_TEST_PROMPT
    assert len(sg.server["startup_self_test"]["prompt"].split()) > 16

    # Missing server record file raises clean SystemExit (catches OSError as well as ValueError)
    missing_args = SimpleNamespace(**{**vars(bad_args), "generation_server_record": str(tmp_path / "does_not_exist.json")})
    with pytest.raises(SystemExit, match="--generation-server-record"):
        cli._served_generation(missing_args)

    # Simulate generating 600 tokens from a 1,500-token prompt -> visible length 2,100 triggers QSA >= 2,052 guard!
    class _DummyTok:
        chat_template = None

        def decode(self, ids, **_kw):
            return "x" * len(ids)

    sg.complete([[1] * 1500], max_new_tokens=600, tokenizer=_DummyTok())
    rec_after = sg.record()
    # Refreshing runtime lengths in record() MUST preserve strict require_audit=True (Codex P2 / Claude Minor 1)!
    assert rec_after["server"]["vllm_determinism_audit"]["preset_check"]["require_audit"] is True
    qsa_after = rec_after["server"]["vllm_determinism_audit"]["qsa_length_guard"]
    assert qsa_after["max_visible_length"] == 2100
    assert qsa_after["nondeterministic_risk"] is True
    assert qsa_after["violating_count"] == 1
    # Meanwhile hybrid APC diagnostics still sees the 1,500-token prompt length (< 2,112 page size)!
    hybrid_after = rec_after["server"]["vllm_determinism_audit"]["hybrid_apc_diagnostics"]
    assert hybrid_after["max_prompt_len"] == 1500
    assert hybrid_after["prompts_below_match_unit"] == 1

    # 2b. Non-strict vLLM connection without server record reports server_args_known=False & compliant=None (Claude Minor 2)
    nonstrict_args = SimpleNamespace(
        **{**vars(bad_args), "generation_server_record": None, "generation_server_audit": False}
    )
    sg_ns = cli._served_generation(nonstrict_args)
    assert sg_ns.server["vllm_determinism_audit"]["server_args_known"] is False
    assert sg_ns.server["vllm_determinism_audit"]["preset_check"]["compliant"] is None

    # 3. _trial_server (edit stage) wires audit & bumps cvec kl_top_logprobs to 200 under --trial-generation-server-audit
    dummy_model = SimpleNamespace(config=SimpleNamespace(to_dict=lambda: qsa_cfg, model_type="qwen4_moe", hidden_size=64))
    trial_args = SimpleNamespace(
        trial_generation_server="http://127.0.0.1:8000",
        trial_generation_server_model=None,
        trial_generation_server_concurrency=1,
        generation_server_timeout=30.0,
        trial_generation_server_trust_model=False,
        trial_generation_server_record=str(good_rec_path),
        trial_generation_server_audit=True,
        trial_server_mode="cvec",
        trial_server_cvec_rpc="http",
        no_trial_server_kl=False,
        trial_server_kl_top_logprobs=64,
        norm_mode="none",
        edit_targets="out",
        moe_experts="shared",
        input_gain="none",
        projection_mode="origin",
        model=str(model_dir),
    )
    monkeypatch.setattr(cli, "find_edit_modules", lambda *_a, **_kw: {"attn": [], "mlp": []})
    from ablator.edit import weights as weights_mod
    monkeypatch.setattr(weights_mod, "resolve_gammas", lambda *_a, **_kw: {})
    ts = cli._trial_server(trial_args, dummy_model)
    assert ts.kl_top_logprobs == 200
    assert ts.served.server["vllm_determinism_audit"]["stage"] == "edit"
    assert ts.served.server["startup_self_test"]["ok"] is True


def test_audit_preset_rejects_nonzero_seed_and_speculative_decoding():
    """Strict vLLM determinism audit rejects nonzero --seed and active speculative decoding flags (PR #1434 Codex P2)."""
    base = vdet.vllm_deterministic_audit_flags(max_logprobs=200)
    assert vdet.check_vllm_audit_preset(base, stage="eval", require_audit=True, min_max_logprobs=200)["compliant"] is True

    # Nonzero --seed rejected
    bad_seed = [f for f in base if f not in ("--seed", "0")] + ["--seed", "42"]
    det_seed = vdet.inspect_vllm_cli_args(bad_seed, environ={})
    assert det_seed["seed"] == 42
    assert det_seed["audit_preset_compliant"] is False
    res_seed = vdet.check_vllm_audit_preset(det_seed, stage="eval", require_audit=True, min_max_logprobs=200)
    assert res_seed["allowed"] is False
    assert res_seed["checks"]["seed_zero_or_default"] is False

    # Speculative decoding flags rejected: legacy + vLLM 0.35+ short/alias/underscore flags (#1403, #1502)
    for extra in (
        ["--speculative-config", '{"method": "ngram"}'],
        ["--speculative_config", '{"method": "ngram"}'],
        ["--speculative-config.method", "ngram"],
        ["--speculative-config.method=ngram"],
        ["--speculative_config.method=ngram"],
        ["--speculative-model", "org/draft-model"],
        ["--speculative_model=org/draft-model"],
        ["--num-speculative-tokens", "4"],
        ["--num_speculative_tokens=4"],
        ["-sc", '{"method": "ngram"}'],
        ['-sc={"method": "ngram"}'],
        ["-sc.method", "ngram"],
        ["-sc.method=ngram"],
        ["-sc.model=org/draft-model"],
        ["-sc.num_speculative_tokens=4"],
        ["--spec-method", "ngram"],
        ["--spec-method=ngram"],
        ["--spec_method", "ngram"],
        ["--spec_method=ngram"],
        ["--spec-model", "org/draft-model"],
        ["--spec-model=org/draft-model"],
        ["--spec_model", "org/draft-model"],
        ["--spec_model=org/draft-model"],
        ["--spec-tokens", "4"],
        ["--spec-tokens=4"],
        ["--spec_tokens", "4"],
        ["--spec_tokens=4"],
    ):
        det_spec = vdet.inspect_vllm_cli_args(base + extra, environ={})
        assert det_spec["speculative_decoding"]["enabled"] is True, extra
        assert det_spec["audit_preset_compliant"] is False, extra
        res_spec = vdet.check_vllm_audit_preset(det_spec, stage="serve", require_audit=True, min_max_logprobs=200)
        assert res_spec["allowed"] is False, extra
        assert res_spec["checks"]["speculative_decoding_disabled"] is False, extra
        assert vdet.is_likely_vllm_server_args(extra) is True, extra

    # Empty speculative config, null/none, or 0 speculative tokens stays compliant
    for noop_extra in (
        ["--speculative-config", "{}", "--num-speculative-tokens", "0"],
        ["-sc", "{}", "--spec-tokens", "0"],
        ["-sc=null", "--spec-method=none", "--spec-model=null", "-sc.num_speculative_tokens=0"],
    ):
        det_noop = vdet.inspect_vllm_cli_args(base + noop_extra, environ={})
        assert det_noop["speculative_decoding"]["enabled"] is False, noop_extra
        assert det_noop["audit_preset_compliant"] is True, noop_extra

    # Same enforcement via lm-eval model_args (including spec_method / spec_model / spec_tokens)
    for ma_extra in (
        "seed=7,num_speculative_tokens=3",
        "seed=0,spec_method=ngram",
        "seed=0,spec_model=org/draft-model",
        "seed=0,spec_tokens=4",
    ):
        det_ma_bad = vdet.inspect_vllm_model_args(
            f"enable_flashinfer_autotune=False,enable_prefix_caching=False,kv_cache_dtype=bfloat16,{ma_extra}",
            environ={},
        )
        res_ma_bad = vdet.check_vllm_audit_preset(det_ma_bad, stage="eval", require_audit=True)
        assert res_ma_bad["allowed"] is False, ma_extra
        assert res_ma_bad["checks"]["speculative_decoding_disabled"] is False, ma_extra


def test_served_record_populates_qsa_warning_past_512_sample_cap():
    """If the first 512 prompts stay below 2,052 and a later prompt exceeds 2,052, record() still sets warning."""
    from ablator.served import ServedGeneration

    sg = ServedGeneration(
        url="http://127.0.0.1:8000",
        get=lambda *_a, **_k: {},
        post=lambda *_a, **_k: {},
    )
    sg.model = "qwen4-27b"
    sg.model_config = {"model_type": "qwen4_moe", "use_qsa": True}
    sg.server = {"root": "http://127.0.0.1:8000", "model": "qwen4-27b", "context_length": 32768}
    sg.audit_determinism(
        vdet.vllm_deterministic_audit_flags(max_logprobs=200),
        stage="eval",
        model_config=sg.model_config,
        model_name="qwen4-27b",
        require_audit=True,
    )
    # 512 short prompts fill the bounded sample, then prompt #513 crosses 2,052
    sg.visible_lengths_seen = [128] * 512
    sg.visible_length_count = 513
    sg.max_visible_length_seen = 2200
    sg.visible_lengths_over_qsa_count = 1
    sg.visible_lengths_over_qsa_sample = [2200]
    sg.prompt_lengths_seen = [100] * 512
    sg.prompt_length_count = 513

    rec = sg.record()
    qsa = rec["server"]["vllm_determinism_audit"]["qsa_length_guard"]
    assert qsa["lengths_checked"] == 513
    assert qsa["max_visible_length"] == 2200
    assert qsa["violating_count"] == 1
    assert qsa["nondeterministic_risk"] is True
    assert qsa["warning"] is not None
    assert "max=2200" in qsa["warning"]
    assert "count=1/513" in qsa["warning"]
    # Runtime APC & chunked-prefill diagnostics explicitly disclose bounded sampling past 512 prompts (Codex P2)
    assert rec["server"]["vllm_determinism_audit"]["hybrid_apc_diagnostics"]["sampled"] is True
    assert rec["server"]["vllm_determinism_audit"]["hybrid_apc_diagnostics"]["total_prompts_seen"] == 513
    assert rec["server"]["vllm_determinism_audit"]["chunked_prefill_alignment"]["sampled"] is True
    assert rec["server"]["vllm_determinism_audit"]["chunked_prefill_alignment"]["total_prompts_seen"] == 513


def test_read_server_record_preserves_launch_parameters_for_agentic_qsa_audit(tmp_path, monkeypatch):
    """Issue #1502: read_server_record retains launch_parameters so cmd_agentic QSA audit detects max_model_len >= 2052."""
    import subprocess

    import yaml

    from ablator import cli

    run_dir = tmp_path / "run"
    manifest_mod.init_manifest(run_dir, model="Qwen/Qwen4-27B", config="agentic")
    monkeypatch.setattr(subprocess, "run", lambda cmd, **kw: subprocess.CompletedProcess(cmd, 0, "", ""))

    monkeypatch.setattr(cli, "process_started_at", lambda pid: 777 if pid == 4242 else None)
    monkeypatch.setattr(cli, "process_owns_endpoint", lambda pid, _ep: pid == 4242)
    monkeypatch.setattr(
        cli,
        "live_server_model_entries",
        lambda _ep: [{"id": "Qwen/Qwen4-27B", "root": "Qwen/Qwen4-27B", "max_model_len": 4096}],
    )

    rec_high = tmp_path / "vllm_qsa_high.json"
    rec_high.write_text(
        json.dumps({
            "engine": "vllm",
            "version": "0.35.0",
            "model": "Qwen/Qwen4-27B",
            "served_model_name": "Qwen/Qwen4-27B",
            "side": "base",
            "source": {"repo": "Qwen/Qwen4-27B", "revision": REV_A},
            "process": {"pid": 4242, "start_ticks": 777},
            "server_args": (
                f"--revision {REV_A} --tokenizer-revision {REV_A} --dtype bfloat16 "
                "--host 127.0.0.1 --port 8000 --served-model-name Qwen/Qwen4-27B --max-model-len 4096"
            ),
            "launch_parameters": {"max_model_len": 4096, "max_num_seqs": 16},
        }),
        encoding="utf-8",
    )

    parsed = cli.read_server_record(str(rec_high), endpoint="http://127.0.0.1:8000/v1")
    assert parsed["launch_parameters"] == {"max_model_len": 4096, "max_num_seqs": 16}

    rc = cli.main([
        "agentic", "--model", "Qwen/Qwen4-27B", "--run-dir", str(run_dir),
        "--runner", "bfcl", "--tasks", "logic", "--server-record", str(rec_high),
    ])
    assert rc == 0
    ev = yaml.safe_load((run_dir / "manifest.yaml").read_text(encoding="utf-8"))["events"][-1]["details"]
    assert ev["server"]["engine"]["launch_parameters"]["max_model_len"] == 4096
    qsa = ev["vllm_determinism_audit"]["qsa_length_guard"]
    assert qsa["applies"] is True
    assert qsa["max_model_len"] == 4096
    assert qsa["context_ceiling_exceeds_threshold"] is True
    assert qsa["nondeterministic_risk"] is True
    assert qsa["warning"] is not None

    # Also verify launch_parameters-only max_model_len (when server_args omits --max-model-len) is verified against live server
    rec_lp_only = tmp_path / "vllm_qsa_lp_only.json"
    rec_lp_only.write_text(
        json.dumps({
            "engine": "vllm",
            "version": "0.35.0",
            "model": "Qwen/Qwen4-27B",
            "served_model_name": "Qwen/Qwen4-27B",
            "side": "base",
            "source": {"repo": "Qwen/Qwen4-27B", "revision": REV_A},
            "process": {"pid": 4242, "start_ticks": 777},
            "server_args": (
                f"--revision {REV_A} --tokenizer-revision {REV_A} --dtype bfloat16 "
                "--host 127.0.0.1 --port 8000 --served-model-name Qwen/Qwen4-27B"
            ),
            "launch_parameters": {"max_model_len": 2052},
        }),
        encoding="utf-8",
    )
    # Live server still reports 4096 != launch_parameters.max_model_len=2052 -> refused fail-closed
    assert cli.main([
        "agentic", "--model", "Qwen/Qwen4-27B", "--run-dir", str(run_dir),
        "--runner", "bfcl", "--tasks", "logic", "--server-record", str(rec_lp_only),
    ]) == 1

    # Stale low launch_parameters.max_model_len=1024 against live 4096 must also be refused (cannot suppress QSA warning)
    rec_lp_stale_low = tmp_path / "vllm_qsa_lp_stale_low.json"
    rec_lp_stale_low.write_text(
        json.dumps({
            "engine": "vllm",
            "version": "0.35.0",
            "model": "Qwen/Qwen4-27B",
            "served_model_name": "Qwen/Qwen4-27B",
            "side": "base",
            "source": {"repo": "Qwen/Qwen4-27B", "revision": REV_A},
            "process": {"pid": 4242, "start_ticks": 777},
            "server_args": (
                f"--revision {REV_A} --tokenizer-revision {REV_A} --dtype bfloat16 "
                "--host 127.0.0.1 --port 8000 --served-model-name Qwen/Qwen4-27B"
            ),
            "launch_parameters": {"max_model_len": 1024},
        }),
        encoding="utf-8",
    )
    assert cli.main([
        "agentic", "--model", "Qwen/Qwen4-27B", "--run-dir", str(run_dir),
        "--runner", "bfcl", "--tasks", "logic", "--server-record", str(rec_lp_stale_low),
    ]) == 1

    # Omitting max_model_len from live /v1/models must also fail closed for launch_parameters-only records.
    monkeypatch.setattr(
        cli,
        "live_server_model_entries",
        lambda _ep: [{"id": "Qwen/Qwen4-27B", "root": "Qwen/Qwen4-27B"}],
    )
    assert cli.main([
        "agentic", "--model", "Qwen/Qwen4-27B", "--run-dir", str(run_dir),
        "--runner", "bfcl", "--tasks", "logic", "--server-record", str(rec_lp_stale_low),
    ]) == 1

    # Once live server matches launch_parameters.max_model_len=2052, it succeeds and records QSA risk
    monkeypatch.setattr(
        cli,
        "live_server_model_entries",
        lambda _ep: [{"id": "Qwen/Qwen4-27B", "root": "Qwen/Qwen4-27B", "max_model_len": 2052}],
    )
    assert cli.main([
        "agentic", "--model", "Qwen/Qwen4-27B", "--run-dir", str(run_dir),
        "--runner", "bfcl", "--tasks", "logic", "--server-record", str(rec_lp_only),
    ]) == 0
    ev_lp = yaml.safe_load((run_dir / "manifest.yaml").read_text(encoding="utf-8"))["events"][-1]["details"]
    qsa_lp = ev_lp["vllm_determinism_audit"]["qsa_length_guard"]
    assert qsa_lp["max_model_len"] == 2052
    assert qsa_lp["nondeterministic_risk"] is True

    # Below 2,052 stays safe (nondeterministic_risk=False)
    monkeypatch.setattr(
        cli,
        "live_server_model_entries",
        lambda _ep: [{"id": "Qwen/Qwen4-27B", "root": "Qwen/Qwen4-27B", "max_model_len": 1024}],
    )
    rec_safe = tmp_path / "vllm_qsa_safe.json"
    rec_safe.write_text(
        json.dumps({
            "engine": "vllm",
            "version": "0.35.0",
            "model": "Qwen/Qwen4-27B",
            "served_model_name": "Qwen/Qwen4-27B",
            "side": "base",
            "source": {"repo": "Qwen/Qwen4-27B", "revision": REV_A},
            "process": {"pid": 4242, "start_ticks": 777},
            "server_args": (
                f"--revision {REV_A} --tokenizer-revision {REV_A} --dtype bfloat16 "
                "--host 127.0.0.1 --port 8000 --served-model-name Qwen/Qwen4-27B --max-model-len 1024"
            ),
            "launch_parameters": {"max_model_len": 1024},
        }),
        encoding="utf-8",
    )
    assert cli.main([
        "agentic", "--model", "Qwen/Qwen4-27B", "--run-dir", str(run_dir),
        "--runner", "bfcl", "--tasks", "logic", "--server-record", str(rec_safe),
    ]) == 0
    ev_safe = yaml.safe_load((run_dir / "manifest.yaml").read_text(encoding="utf-8"))["events"][-1]["details"]
    qsa_safe = ev_safe["vllm_determinism_audit"]["qsa_length_guard"]
    assert qsa_safe["max_model_len"] == 1024
    assert qsa_safe["nondeterministic_risk"] is False


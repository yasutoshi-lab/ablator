"""Unit tests for speculative decoding architecture, VRAM, and CUDA graph guards (#1162)."""

from __future__ import annotations

import pytest
from ablator_plugin.llama_cpp.serve import speculative_args as llama_speculative_args

from ablator.backend import (
    allow_speculative_auto_adoption,
    check_gdn_ssm_rollback_vram,
    classify_speculative_architecture,
    estimate_gdn_ssm_rollback_vram_bytes,
    resolve_speculative_config,
    speculative_benchmark_provenance,
)


def test_moe_ngram_rejected_by_default_and_allowed_with_explicit_override():
    """#1162: MoE and hybrid_moe refuse ngram by default; mtp works; allow_moe_ngram=True overrides."""
    moe_cfg = {"model_type": "qwen3_moe", "num_experts": 128}
    assert classify_speculative_architecture(config=moe_cfg)[0] == "moe"

    with pytest.raises(ValueError, match="disabled by default on moe"):
        resolve_speculative_config("ngram", config=moe_cfg)

    # MTP is allowed on MoE
    mtp_cfg, mtp_why = resolve_speculative_config("mtp", num_speculative_tokens=4, config=moe_cfg)
    assert mtp_cfg == {"method": "mtp", "num_speculative_tokens": 4}
    assert "arch=moe" in mtp_why

    # Explicit override allowed with warning recorded
    ngram_cfg, ngram_why = resolve_speculative_config("ngram", config=moe_cfg, allow_moe_ngram=True)
    assert ngram_cfg["method"] == "ngram"
    assert "WARNING: allow_moe_ngram=True" in ngram_why

    # Hybrid MoE also blocked by default
    hybrid_moe_cfg = {"model_type": "qwen3_5_moe", "num_experts": 64, "mamba_d_state": 16}
    assert classify_speculative_architecture(config=hybrid_moe_cfg)[0] == "hybrid_moe"
    with pytest.raises(ValueError, match="disabled by default on hybrid_moe"):
        resolve_speculative_config("ngram", config=hybrid_moe_cfg)

    # llama.cpp helper mirrors MoE refusal
    with pytest.raises(ValueError, match="disabled by default on moe"):
        llama_speculative_args("ngram", model_kind="moe")
    assert llama_speculative_args("ngram", model_kind="moe", allow_moe_ngram=True) == ["--spec-type", "ngram-mod"]


def test_hybrid_gdn_ssm_batch_cap_and_parity_smoke_check():
    """#1162: hybrid GDN/SSM caps ngram batch_size <= 8 and enforces output parity check."""
    gdn_cfg = {"model_type": "qwen3_5", "mamba_d_state": 16}
    assert classify_speculative_architecture(config=gdn_cfg)[0] == "hybrid_gdn_ssm"

    # B <= 4 succeeds cleanly
    cfg, why = resolve_speculative_config("ngram", config=gdn_cfg, batch_size=4, gdn_output_parity_verified=True)
    assert cfg["method"] == "ngram"
    assert "arch=hybrid_gdn_ssm" in why

    # B > 8 rejected
    with pytest.raises(ValueError, match="capped at batch_size <= 8"):
        resolve_speculative_config("ngram", config=gdn_cfg, batch_size=16, gdn_output_parity_verified=True)

    # Failed output parity smoke check rejected
    with pytest.raises(ValueError, match="output parity smoke check"):
        resolve_speculative_config("ngram", config=gdn_cfg, batch_size=2, gdn_output_parity_verified=False)

    # llama.cpp mirrors batch cap
    with pytest.raises(ValueError, match="capped at batch_size <= 8"):
        llama_speculative_args("ngram", model_kind="hybrid_gdn_ssm", batch_size=12)


def test_gdn_ssm_rollback_vram_guard_reject_and_clamp():
    """#1162: GDN/SSM rollback VRAM guard rejects or clamps draft_tokens when budget exceeded."""
    est = estimate_gdn_ssm_rollback_vram_bytes(
        num_linear_layers=24, state_bytes_per_seq=1_000_000, draft_tokens=8, batch_size=4, safety_margin=1.25
    )
    assert est == 24 * 1_000_000 * 8 * 4 * 5 // 4

    # Reject mode raises ValueError
    with pytest.raises(ValueError, match="exceeding available VRAM"):
        resolve_speculative_config(
            "ngram",
            model_kind="hybrid_gdn_ssm",
            num_speculative_tokens=8,
            batch_size=4,
            num_linear_layers=24,
            state_bytes_per_seq=1_000_000,
            available_vram_bytes=200_000_000,
            vram_guard_mode="reject",
        )

    # Clamp mode reduces draft_tokens to fit budget
    cfg, why = resolve_speculative_config(
        "ngram",
        model_kind="hybrid_gdn_ssm",
        num_speculative_tokens=8,
        batch_size=4,
        num_linear_layers=24,
        state_bytes_per_seq=1_000_000,
        available_vram_bytes=250_000_000,
        vram_guard_mode="clamp",
    )
    assert cfg["num_speculative_tokens"] == 2
    assert "clamped num_speculative_tokens=2" in why

    # Even (1, 1) infeasible raises ValueError
    with pytest.raises(ValueError, match="cannot fit even draft_tokens=1"):
        check_gdn_ssm_rollback_vram(
            num_linear_layers=24,
            state_bytes_per_seq=10_000_000,
            draft_tokens=4,
            batch_size=2,
            available_vram_bytes=1_000_000,
            mode="clamp",
        )


def test_speculative_benchmark_provenance_and_cuda_graph_auto_adoption_guard():
    """#1162: CUDA graph OFF or missing chat_template_applied blocks speculative auto-adoption."""
    ok_rec = speculative_benchmark_provenance(
        cuda_graph_enabled=True, gpu_name="NVIDIA H200", chat_template_applied=True, mode="mtp", batch_size=4
    )
    ok, _ = allow_speculative_auto_adoption(ok_rec)
    assert ok is True

    no_cg = speculative_benchmark_provenance(
        cuda_graph_enabled=False, gpu_name="NVIDIA H100", chat_template_applied=True
    )
    ok_cg, reason_cg = allow_speculative_auto_adoption(no_cg)
    assert ok_cg is False
    assert "CUDA graph" in reason_cg

    no_ct = speculative_benchmark_provenance(
        cuda_graph_enabled=True, gpu_name="NVIDIA H100", chat_template_applied=False
    )
    ok_ct, reason_ct = allow_speculative_auto_adoption(no_ct)
    assert ok_ct is False
    assert "chat_template_applied" in reason_ct

    with pytest.raises(ValueError, match="gpu_name"):
        speculative_benchmark_provenance(cuda_graph_enabled=True, gpu_name="  ", chat_template_applied=True)
    with pytest.raises(ValueError, match="model_kind"):
        resolve_speculative_config("ngram", model_kind="unknown_arch")


def test_eval_rejects_speculative_decoding_on_hf_path(tmp_path, capsys):
    """#1116: `ablator eval --speculative-decoding` refuses HF path or missing --asr-judge-model with exit 2."""
    from ablator import cli

    run_dir = tmp_path / "eval_spec_refuse"
    run_dir.mkdir(parents=True)
    rc_no_judge = cli.main(
        ["eval", "--model", "org/m", "--run-dir", str(run_dir), "--speculative-decoding", "ngram"]
    )
    assert rc_no_judge == 2
    assert "--speculative-decoding" in capsys.readouterr().err

    rc_hf = cli.main(
        [
            "eval",
            "--model",
            "org/m",
            "--run-dir",
            str(run_dir),
            "--asr-judge-model",
            "org/judge",
            "--backend",
            "hf",
            "--speculative-decoding",
            "ngram",
        ]
    )
    assert rc_hf == 2
    assert "--speculative-decoding" in capsys.readouterr().err

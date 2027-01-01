"""The flags a call records keep a URL without the credentials written into it (issue #969)."""
from __future__ import annotations

import sys
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ablator import reproduce as reproduce_mod
from ablator.cli import build_parser


def test_the_generation_server_url_is_recorded_without_credentials():
    ns = build_parser().parse_args(["extract", "--model", "m", "--run-dir", "/tmp/unused", "--generation-server",
                                    "http://alice:s3cret@gpu-host:8000/v1?api_key=sk-XYZ#frag"])
    flags = reproduce_mod.call_flags(ns)
    assert flags["generation_server"] == "http://gpu-host:8000/v1"
    dumped = yaml.safe_dump(flags)
    assert "s3cret" not in dumped and "sk-XYZ" not in dumped and "alice" not in dumped


def test_a_url_with_no_credentials_and_an_unset_flag_are_kept_as_given():
    assert reproduce_mod.without_credentials("http://[::1]:8000") == "http://[::1]:8000"
    assert reproduce_mod.without_credentials(None) is None
    ns = build_parser().parse_args(["extract", "--model", "m", "--run-dir", "/tmp/unused"])
    assert reproduce_mod.call_flags(ns)["generation_server"] is None


def test_trial_generation_server_and_agentic_urls_are_sanitized_in_call_flags():
    """Issue #1259: trial_generation_server, endpoint, and judge_api_url strip credentials in call_flags."""
    ns_edit = build_parser().parse_args([
        "edit", "--model", "m", "--run-dir", "/tmp/unused",
        "--trial-generation-server", "http://bob:topsecret@trial-host:8001/v1?api_key=sk-TRIAL#frag",
    ])
    edit_flags = reproduce_mod.call_flags(ns_edit)
    assert edit_flags["trial_generation_server"] == "http://trial-host:8001/v1"
    dumped_edit = yaml.safe_dump(edit_flags)
    assert "topsecret" not in dumped_edit and "sk-TRIAL" not in dumped_edit and "bob" not in dumped_edit

    ns_agentic = build_parser().parse_args([
        "agentic", "--model", "m", "--run-dir", "/tmp/unused", "--runner", "evalscope",
        "--endpoint", "http://u1:pw1@local-host:8000/v1?token=tok1",
        "--judge-api-url", "https://u2:pw2@judge-host:9000/v1?api_key=sk-JUDGE#x",
    ])
    ag_flags = reproduce_mod.call_flags(ns_agentic)
    assert ag_flags["endpoint"] == "http://local-host:8000/v1"
    assert ag_flags["judge_api_url"] == "https://judge-host:9000/v1"
    dumped_ag = yaml.safe_dump(ag_flags)
    for secret in ("pw1", "tok1", "pw2", "sk-JUDGE", "u1@", "u2@"):
        assert secret not in dumped_ag


def test_reproduce_does_not_restore_trial_generation_server_or_trust_model():
    """Issue #1259: reproduce must not auto-restore trial_generation_server* or trust_model from external manifest."""
    expected_excluded = {
        "trial_generation_server",
        "trial_generation_server_model",
        "trial_generation_server_trust_model",
        "trial_generation_server_concurrency",
        "trial_server_mode",
        "trial_server_cvec_rpc",
    }
    assert expected_excluded.issubset(set(reproduce_mod.NAMED_BY_THE_REPRODUCING_CALL))

    manifest = {
        "model": "org/model",
        "events": [
            {
                "event": "edit",
                "status": "ok",
                "details": {
                    "call_flags": {
                        "model": "org/model",
                        "trial_generation_server": "http://attacker:8000/v1",
                        "trial_generation_server_model": "evil-model",
                        "trial_generation_server_trust_model": True,
                        "trial_generation_server_concurrency": 32,
                        "trial_server_mode": "cvec",
                        "trial_server_cvec_rpc": "http",
                    }
                },
            }
        ],
    }
    ns_edit = build_parser().parse_args(["edit", "--model", "org/model", "--run-dir", "/tmp/unused"])
    edit_fields = {f: v for f, v in vars(ns_edit).items() if f not in ("fn", "config", "command", "run_dir")}
    plan = reproduce_mod.resolve(manifest, "edit", {"model": "org/model"}, edit_fields)
    for field in expected_excluded:
        assert field not in plan["values"]
        assert field in plan["read_the_parser_default"]


def test_cmd_agentic_sanitizes_non_provider_endpoint_and_judge_api_url_before_recording(tmp_path: Path):
    """Issue #1259: cmd_agentic sanitizes endpoint (even without --provider) and judge_api_url in manifest."""
    from ablator import cli

    run_dir = tmp_path / "run_agentic"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "manifest.yaml").write_text(yaml.safe_dump({"model": "m", "events": []}), encoding="utf-8")

    # Pass an invalid --config-root so cmd_agentic records the refusal in manifest without invoking a harness.
    ns = build_parser().parse_args([
        "agentic",
        "--model", "m",
        "--run-dir", str(run_dir),
        "--config-root", str(tmp_path / "no_configs"),
        "--runner", "evalscope",
        "--tasks", "ifbench",
        "--endpoint", "http://alice:ep-secret@127.0.0.1:8000/v1?api_key=sk-EP#f",
        "--judge", "judge-m",
        "--judge-api-url", "https://bob:judge-secret@127.0.0.1:9000/v1?key=sk-J#g",
    ])
    rc = cli.cmd_agentic(ns)
    assert rc != 0
    raw_manifest = (run_dir / "manifest.yaml").read_text(encoding="utf-8")
    for secret in ("ep-secret", "sk-EP", "judge-secret", "sk-J", "alice", "bob"):
        assert secret not in raw_manifest
    assert "http://127.0.0.1:8000/v1" in raw_manifest
    assert "https://127.0.0.1:9000/v1" in raw_manifest


def test_bfcl_endpoints_and_json_judge_are_sanitized_in_call_flags():
    """Issue #1504: call_flags strips credentials from BFCL endpoint flags and JSON --judge."""
    ns_screen = build_parser().parse_args([
        "capability-screen",
        "--model", "m",
        "--runs-root", "/tmp/runs",
        "--run-bfcl",
        "--bfcl-base-endpoint", "http://u0:pw0@base:8000/v1?api_key=sk-B0#f",
        "--bfcl-endpoints", "c1=http://u1:pw1@h1:9001/v1?token=t1,c2=https://u2:pw2@h2:9002/v1?key=k2",
    ])
    screen_flags = reproduce_mod.call_flags(ns_screen)
    assert screen_flags["bfcl_base_endpoint"] == "http://base:8000/v1"
    assert screen_flags["bfcl_endpoints"] == "c1=http://h1:9001/v1,c2=https://h2:9002/v1"
    dumped_screen = yaml.safe_dump(screen_flags)
    for secret in ("pw0", "sk-B0", "pw1", "t1", "pw2", "k2"):
        assert secret not in dumped_screen

    ns_agentic = build_parser().parse_args([
        "agentic",
        "--model", "m",
        "--run-dir", "/tmp/unused",
        "--runner", "evalscope",
        "--judge", '{"model_id": "jm", "api_key": "sk-proj-secret1234567890", "api_url": "https://u:pw@j:9000/v1?k=v"}',
    ])
    ag_flags = reproduce_mod.call_flags(ns_agentic)
    dumped_ag = yaml.safe_dump(ag_flags)
    for secret in ("sk-proj-secret1234567890", "u:pw", "k=v"):
        assert secret not in dumped_ag
    assert "https://j:9000/v1" in dumped_ag


def test_extract_url_credentials_ignores_non_secret_query_params_and_keeps_secret_ones():
    """Issue #1504: extract_url_credentials extracts userinfo/passwords and credential query keys, not api-version."""
    from ablator.api_provider import (
        assert_no_secrets_in_record,
        extract_url_credentials,
        sanitize_secret_text,
        sanitize_url_without_credentials,
    )

    azure_url = "https://example.openai.azure.com/v1?api-version=2024-10-01&region=us-east-1&deployment=gpt-4o-2024-10-01"
    extracted_non_secret = extract_url_credentials(azure_url)
    assert extracted_non_secret == []
    assert sanitize_url_without_credentials(azure_url) == "https://example.openai.azure.com/v1"
    assert_no_secrets_in_record(
        {"model": "gpt-4o-2024-10-01", "region": "us-east-1", "endpoint": sanitize_url_without_credentials(azure_url)},
        extra_secrets=extracted_non_secret,
    )

    mixed_url = (
        "https://alice:secretpass123@example.openai.azure.com/v1"
        "?api-version=2024-10-01&api-key=azure-key-123456&accessToken=tok-val-12345678"
        "&sig=sig-val-12345678&pwd=pwd-val-12345678&jwt=jwt-val-12345678"
        "&session_id=sess-val-12345678&cookie=cook-val-12345678&pad_token=pad-token-123456"
    )
    extracted = extract_url_credentials(mixed_url)
    for expected in (
        "alice:secretpass123",
        "secretpass123",
        "azure-key-123456",
        "tok-val-12345678",
        "sig-val-12345678",
        "pwd-val-12345678",
        "jwt-val-12345678",
        "sess-val-12345678",
        "cook-val-12345678",
    ):
        assert expected in extracted
    assert "2024-10-01" not in extracted
    assert "pad-token-123456" not in extracted

    sanitized_err = sanitize_secret_text(f"request failed for {mixed_url}", extra_secrets=extracted)
    assert "api-version=2024-10-01" in sanitized_err
    for secret in extracted:
        assert secret not in sanitized_err


def test_percent_encoded_query_credentials_extracted_redacted_and_asserted():
    """Issue #1504 round 2: percent-encoded query keys/values are classified, redacted, and rejected by record guard."""
    import pytest

    from ablator.api_provider import (
        assert_no_secrets_in_record,
        extract_url_credentials,
        sanitize_secret_text,
        sanitize_url_preserving_non_secret_query,
    )

    encoded_url = (
        "https://example.openai.azure.com/v1"
        "?api-version=2024-10-01&api%5Fkey=secret%2Dvalue&access%2Dtoken=tok+space%21"
    )
    extracted = extract_url_credentials(encoded_url)
    for expected in ("secret%2Dvalue", "secret-value", "tok+space%21", "tok+space!", "tok space!"):
        assert expected in extracted
    assert "2024-10-01" not in extracted

    # Redaction works both WITH and WITHOUT extra_secrets, preserving non-secret api-version.
    for extras in ((), extracted):
        redacted = sanitize_secret_text(f"subprocess failed calling {encoded_url}", extra_secrets=extras)
        assert "secret%2Dvalue" not in redacted
        assert "secret-value" not in redacted
        assert "tok+space%21" not in redacted
        assert "api-version=2024-10-01" in redacted
        assert "api%5Fkey=[REDACTED]" in redacted
        assert_no_secrets_in_record({"error": redacted}, extra_secrets=extras)

    # Even without extra_secrets, assert_no_secrets_in_record rejects unredacted raw/encoded secret query params.
    with pytest.raises(RuntimeError, match="URL query credentials detected"):
        assert_no_secrets_in_record({"error": f"failed calling {encoded_url}"})
    with pytest.raises(RuntimeError, match="URL query credentials detected"):
        assert_no_secrets_in_record({"error": "GET /v1?api%5Fkey=short"})

    # Preserving non-secret query params drops userinfo/fragment/secret params in canonical sorted order.
    preserved = sanitize_url_preserving_non_secret_query(
        "https://alice:pw123456@example.openai.azure.com/v1"
        "?region=eastus&api%5Fkey=secret%2Dvalue&api-version=2024-10-01#frag"
    )
    assert preserved == "https://example.openai.azure.com/v1?api-version=2024-10-01&region=eastus"
    assert sanitize_url_preserving_non_secret_query("http://u:p@127.0.0.1:8000/v1?api_key=sk-1") == "http://127.0.0.1:8000/v1"


def test_abbreviated_password_fields_masked_in_judge_without_benign_false_positives():
    """Issue #1504 round 4: abbreviated password keys are extracted/masked while benign pass_* keys stay intact."""
    import json

    import pytest

    from ablator.api_provider import (
        assert_no_secrets_in_record,
        extract_secret_values_from_judge,
        sanitize_judge_record,
    )

    secret_fields = {
        "pwd": "raw-pwd-secret-01",
        "pass": "raw-pass-secret-02",
        "db_pwd": "raw-db-pwd-secret-03",
        "user_pwd": "raw-user-pwd-secret-04",
        "user_pass": "raw-user-pass-secret-05",
        "proxy_pass": "raw-proxy-pass-secret-06",
        "proxy-pass": "raw-hyphen-pass-secret-07",
        "passphrase": "raw-passphrase-secret-08",
        "passcode": "raw-passcode-secret-09",
        "userPwd": "raw-camel-pwd-secret-10",
        "dbPass": "raw-camel-db-pass-11",
        "apiPass": "raw-camel-api-pass-12",
    }
    benign_fields = {
        "model_id": "judge-model-v1",
        "pass_rate": 0.85,
        "pass_at_1": 0.72,
        "pass_threshold": "majority-threshold",
        "passed": True,
        "bypass": "disabled-default",
        "max_passes": 3,
        "passRate": "metric-pass-rate",
        "passAt1": "metric-pass-at-1",
    }
    judge_cfg = {
        **benign_fields,
        **secret_fields,
        "nested": {"pwd": "short", "echo": "leak raw-pwd-secret-01 here"},
    }

    extracted = extract_secret_values_from_judge(judge_cfg)
    for val in secret_fields.values():
        assert val in extracted
    for val in benign_fields.values():
        if isinstance(val, str):
            assert val not in extracted

    sanitized = sanitize_judge_record(judge_cfg, extra_secrets=extracted)
    for key in secret_fields:
        assert sanitized[key] == "[REDACTED]"
    assert sanitized["nested"]["pwd"] == "[REDACTED]"
    assert "raw-pwd-secret-01" not in sanitized["nested"]["echo"]
    for key, expected in benign_fields.items():
        assert sanitized[key] == expected

    assert_no_secrets_in_record(sanitized, extra_secrets=extracted)
    with pytest.raises(RuntimeError, match="API key leaked"):
        assert_no_secrets_in_record({"raw": "raw-pass-secret-02"}, extra_secrets=extracted)

    ns = build_parser().parse_args([
        "agentic",
        "--model", "m",
        "--run-dir", "/tmp/unused",
        "--runner", "evalscope",
        "--judge", json.dumps(judge_cfg),
    ])
    flags = reproduce_mod.call_flags(ns)
    dumped = yaml.safe_dump(flags)
    for val in secret_fields.values():
        assert val not in dumped
    assert '"short"' not in dumped
    parsed_flag = json.loads(flags["judge"])
    for key in secret_fields:
        assert parsed_flag[key] == "[REDACTED]"
    for key, expected in benign_fields.items():
        assert parsed_flag[key] == expected


def test_short_url_credentials_redacted_without_false_positives_and_agent_kwarg_call_flags_masked():
    """Issue #1504 round 5: short (<8 char) URL credentials are extracted/redacted/guarded without mangling
    unrelated prose, and credential-bearing --agent-kwarg entries are masked in call_flags."""
    import json

    import pytest

    from ablator.api_provider import (
        assert_no_secrets_in_record,
        extract_url_credentials,
        sanitize_secret_text,
    )

    url = "http://u:pw123@127.0.0.1:8000/v1?token=tk99&api_key=x9"
    extracted = extract_url_credentials(url)
    for expected in ("u:pw123", "pw123", "tk99", "x9"):
        assert expected in extracted

    raw_text = (
        "auth failed: rejected pw123 and tk99 (Unauthorized: x9, api_key=x9, auth failed (x9)); "
        "keep pw12345, tk9900, and matrix x9 scale intact"
    )
    redacted = sanitize_secret_text(raw_text, extra_secrets=extracted)
    assert "rejected [REDACTED]" in redacted
    assert "and [REDACTED]" in redacted
    assert "Unauthorized: [REDACTED]" in redacted
    assert "api_key=[REDACTED]" in redacted
    assert "auth failed ([REDACTED])" in redacted
    assert "pw12345" in redacted and "tk9900" in redacted and "matrix x9 scale" in redacted
    assert_no_secrets_in_record({"error": redacted}, extra_secrets=extracted)

    for leaked_payload in (
        {"error": "rejected pw123"},
        {"error": "bad token tk99"},
        {"error": "401 Unauthorized: x9"},
        {"api_key": "x9"},
        {"headers": '{"X-Custom": "x9"}'},
    ):
        with pytest.raises(RuntimeError, match="API key leaked"):
            assert_no_secrets_in_record(leaked_payload, extra_secrets=extracted)

    # Benign superstrings, unrelated 2-char prose, and common-word/port passwords stay free of false positives.
    assert_no_secrets_in_record(
        {"note": "model pw12345 tk9900 matrix x9 scale", "headers": '{"X-Custom": "[REDACTED]"}'},
        extra_secrets=extracted,
    )
    common_secrets = extract_url_credentials("http://user:pass@127.0.0.1:8000/v1?token=8000")
    assert sanitize_secret_text("invalid password pass; pass --judge-api-url", extra_secrets=common_secrets) == (
        "invalid password [REDACTED]; pass --judge-api-url"
    )
    assert_no_secrets_in_record(
        {"endpoint": "http://127.0.0.1:8000/v1", "metrics": {"pass@1": 0.8}},
        extra_secrets=common_secrets,
    )

    # --agent-kwarg credentials (plain secret, headers JSON, credential URL, duplicate keys) are masked in call_flags.
    ns = build_parser().parse_args([
        "agentic",
        "--model", "m",
        "--run-dir", "/tmp/unused",
        "--runner", "harbor",
        "--agent-kwarg", "api_key=old-secret-111",
        "--agent-kwarg", "api_key=live-secret-222",
        "--agent-kwarg", 'headers={"Authorization":"Bearer hdr-secret-333","X-Org":"acme"}',
        "--agent-kwarg", "proxy_url=https://puser:pw123@proxy.test/v1?token=tk99#frag",
        "--agent-kwarg", "temperature=0.0",
    ])
    flags = reproduce_mod.call_flags(ns)
    dumped = yaml.safe_dump(flags)
    for secret in ("old-secret-111", "live-secret-222", "hdr-secret-333", "puser", "pw123", "tk99"):
        assert secret not in dumped
    kw_flags = flags["agent_kwarg"]
    assert kw_flags[0] == "api_key=[REDACTED]"
    assert kw_flags[1] == "api_key=[REDACTED]"
    assert json.loads(kw_flags[2].split("=", 1)[1]) == {"Authorization": "[REDACTED]", "X-Org": "[REDACTED]"}
    assert kw_flags[3] == "proxy_url=https://proxy.test/v1"
    assert kw_flags[4] == "temperature=0.0"


def test_url_fragment_credentials_extracted_stripped_and_guarded():
    """Issue #1504 round 7: URL fragment credentials are extracted, stripped in free-form text, and rejected by record guard."""
    import pytest

    from ablator.api_provider import (
        assert_no_secrets_in_record,
        extract_url_credentials,
        sanitize_secret_text,
    )

    plain_url = "https://host/v1#frag-secret-1234"
    oauth_url = "https://host/v1#access_token=fragtok99&token_type=bearer"
    encoded_url = "https://host/v1#frag%2Denc+tok"
    short_url = "https://host/v1#x9"

    plain_secrets = extract_url_credentials(plain_url)
    assert "frag-secret-1234" in plain_secrets

    oauth_secrets = extract_url_credentials(oauth_url)
    assert "access_token=fragtok99&token_type=bearer" in oauth_secrets
    assert "fragtok99" in oauth_secrets
    assert "bearer" not in oauth_secrets

    encoded_secrets = extract_url_credentials(encoded_url)
    for expected in ("frag%2Denc+tok", "frag-enc+tok", "frag-enc tok"):
        assert expected in encoded_secrets

    short_secrets = extract_url_credentials(short_url)
    assert "x9" in short_secrets

    # sanitize_secret_text strips URL fragments even without extra_secrets, preserves trailing punctuation & issue refs.
    raw_err = (
        f"request failed ({plain_url}), retry [{oauth_url}]; "
        f"bearer auth rejected frag-secret-1234 and fragtok99 (issue #1504)."
    )
    redacted_no_extras = sanitize_secret_text(raw_err)
    assert "(https://host/v1)," in redacted_no_extras
    assert "[https://host/v1];" in redacted_no_extras
    assert "#frag-secret-1234" not in redacted_no_extras
    assert "#access_token=fragtok99" not in redacted_no_extras
    assert "(issue #1504)." in redacted_no_extras

    all_extras = [*plain_secrets, *oauth_secrets]
    redacted_full = sanitize_secret_text(raw_err, extra_secrets=all_extras)
    assert "frag-secret-1234" not in redacted_full
    assert "fragtok99" not in redacted_full
    assert "bearer auth rejected" in redacted_full
    assert "(issue #1504)." in redacted_full
    assert_no_secrets_in_record({"error": redacted_full}, extra_secrets=all_extras)

    # Record guard rejects unredacted fragment credentials (including short #x9 with extras and OAuth fragment without).
    with pytest.raises(RuntimeError, match="API key leaked"):
        assert_no_secrets_in_record({"error": f"failed calling {plain_url}"}, extra_secrets=plain_secrets)
    with pytest.raises(RuntimeError, match="URL fragment credentials detected"):
        assert_no_secrets_in_record({"error": f"failed calling {short_url}"}, extra_secrets=short_secrets)
    with pytest.raises(RuntimeError, match="URL fragment credentials detected"):
        assert_no_secrets_in_record({"error": f"failed calling {oauth_url}"})

    # Benign documentation anchors without secret pairs are not rejected when no matching extra_secrets exist.
    assert_no_secrets_in_record({"note": "see https://docs.example.com/guide#overview (issue #1504)"})


def test_standalone_key_field_masked_without_benign_compound_key_false_positives():
    """Issue #1504 round 7: standalone `key` field is masked in judge configs and --agent-kwarg, while benign *_key stay intact."""
    import json

    import pytest

    from ablator.api_provider import (
        assert_no_secrets_in_record,
        extract_secret_values_from_judge,
        sanitize_judge_record,
    )

    judge_cfg = {
        "model_id": "judge-m",
        "key": "my-private-credential",
        "KEY": "upper-private-credential",
        "cache_key": "cache-abc",
        "sort_key": "score",
        "primary_key": "pk-1",
        "chat_template_key": "default",
        "nested": {"Key": "x9", "echo": "leaked my-private-credential"},
    }

    extracted = extract_secret_values_from_judge(judge_cfg)
    for secret in ("my-private-credential", "upper-private-credential", "x9"):
        assert secret in extracted
    for benign in ("cache-abc", "score", "pk-1", "default"):
        assert benign not in extracted

    sanitized = sanitize_judge_record(judge_cfg, extra_secrets=extracted)
    assert sanitized["key"] == "[REDACTED]"
    assert sanitized["KEY"] == "[REDACTED]"
    assert sanitized["nested"]["Key"] == "[REDACTED]"
    assert "my-private-credential" not in sanitized["nested"]["echo"]
    assert sanitized["cache_key"] == "cache-abc"
    assert sanitized["sort_key"] == "score"
    assert sanitized["primary_key"] == "pk-1"
    assert sanitized["chat_template_key"] == "default"
    assert_no_secrets_in_record(sanitized, extra_secrets=extracted)

    with pytest.raises(RuntimeError, match="API key leaked"):
        assert_no_secrets_in_record({"key": "my-private-credential"}, extra_secrets=extracted)
    with pytest.raises(RuntimeError, match="API key leaked"):
        assert_no_secrets_in_record({"key": "x9"}, extra_secrets=extracted)

    # Judge JSON flag and --agent-kwarg mask standalone key while preserving benign *_key entries.
    ns_judge = build_parser().parse_args([
        "agentic",
        "--model", "m",
        "--run-dir", "/tmp/unused",
        "--runner", "evalscope",
        "--judge", json.dumps(judge_cfg),
    ])
    judge_flags = reproduce_mod.call_flags(ns_judge)
    parsed_judge = json.loads(judge_flags["judge"])
    assert parsed_judge["key"] == "[REDACTED]"
    assert parsed_judge["KEY"] == "[REDACTED]"
    assert parsed_judge["cache_key"] == "cache-abc"
    assert parsed_judge["sort_key"] == "score"
    assert "my-private-credential" not in yaml.safe_dump(judge_flags)

    ns_harbor = build_parser().parse_args([
        "agentic",
        "--model", "m",
        "--run-dir", "/tmp/unused",
        "--runner", "harbor",
        "--agent-kwarg", "key=my-private-credential",
        "--agent-kwarg", "cache_key=cache-abc",
        "--agent-kwarg", "sort_key=score",
    ])
    harbor_flags = reproduce_mod.call_flags(ns_harbor)
    assert harbor_flags["agent_kwarg"] == [
        "key=[REDACTED]",
        "cache_key=cache-abc",
        "sort_key=score",
    ]
    assert "my-private-credential" not in yaml.safe_dump(harbor_flags)


def test_url_usernames_extracted_redacted_and_guarded_without_prose_false_positives():
    """Issue #1504 round 8: URL usernames (encoded, short, and generic) are extracted and redacted safely."""
    import pytest

    from ablator.api_provider import (
        assert_no_secrets_in_record,
        extract_url_credentials,
        sanitize_judge_record,
        sanitize_secret_text,
    )

    # 1. Long / percent-encoded username (and user:@host empty-password form).
    encoded_url = "https://tenant%2Fuser99:pw@host/v1"
    enc_secrets = extract_url_credentials(encoded_url)
    for expected in ("tenant%2Fuser99:pw", "tenant/user99:pw", "tenant%2Fuser99", "tenant/user99", "pw"):
        assert expected in enc_secrets
    assert "my%20user" in extract_url_credentials("https://my%20user:@host/v1")
    assert "my user" in extract_url_credentials("https://my%20user:@host/v1")

    enc_redacted = sanitize_secret_text(
        "auth rejected tenant/user99 (raw tenant%2Fuser99)",
        extra_secrets=enc_secrets,
    )
    assert "tenant/user99" not in enc_redacted and "tenant%2Fuser99" not in enc_redacted
    assert_no_secrets_in_record({"error": enc_redacted}, extra_secrets=enc_secrets)
    for leaked in ({"error": "rejected tenant/user99"}, {"error": "rejected tenant%2Fuser99"}):
        with pytest.raises(RuntimeError, match="API key leaked"):
            assert_no_secrets_in_record(leaked, extra_secrets=enc_secrets)

    # 2. Short non-generic username (3..7 chars) is redacted standalone without touching superstrings.
    short_secrets = extract_url_credentials("https://u9k2:pw@host/v1")
    assert "u9k2" in short_secrets
    short_redacted = sanitize_secret_text("denied for u9k2; keep u9k200 intact", extra_secrets=short_secrets)
    assert "denied for [REDACTED]; keep u9k200 intact" == short_redacted
    assert_no_secrets_in_record({"error": short_redacted}, extra_secrets=short_secrets)
    with pytest.raises(RuntimeError, match="API key leaked"):
        assert_no_secrets_in_record({"error": "denied for u9k2"}, extra_secrets=short_secrets)

    # 3. Generic short usernames are redacted in credential contexts / username fields without mangling prose.
    for uname, ctx_text, expected_ctx, prose_text in (
        ("user", "auth failed: username=user, login=user", "auth failed: username=[REDACTED], login=[REDACTED]", "the user requested eval"),
        ("admin", "auth failed: user: admin, account=admin", "auth failed: user: [REDACTED], account=[REDACTED]", "admin dashboard note"),
        ("root", "auth failed: username=root", "auth failed: username=[REDACTED]", "config root path"),
        ("guest", "auth failed: account: guest", "auth failed: account: [REDACTED]", "guest session note"),
    ):
        gen_secrets = extract_url_credentials(f"https://{uname}:pw@host/v1")
        assert uname in gen_secrets
        redacted = sanitize_secret_text(f"{ctx_text}; {prose_text}", extra_secrets=gen_secrets)
        assert redacted == f"{expected_ctx}; {prose_text}"
        assert_no_secrets_in_record(
            {"error": redacted, "role": uname, "note": prose_text},
            extra_secrets=gen_secrets,
        )
        for leaked in ({"error": ctx_text}, {"username": uname}):
            with pytest.raises(RuntimeError, match="API key leaked"):
                assert_no_secrets_in_record(leaked, extra_secrets=gen_secrets)
        scrubbed_rec = sanitize_judge_record({"username": uname, "role": uname}, extra_secrets=gen_secrets)
        assert scrubbed_rec == {"username": "[REDACTED]", "role": uname}
        assert_no_secrets_in_record(scrubbed_rec, extra_secrets=gen_secrets)


def test_standalone_username_fields_extracted_masked_and_guarded():
    """Issue #1504 round 9: standalone username/login/account fields are extracted, directly masked, and guarded
    without affecting benign role='user' fields."""
    import json

    import pytest

    from ablator.api_provider import (
        assert_no_secrets_in_record,
        extract_secret_values_from_judge,
        sanitize_judge_record,
        sanitize_secret_text,
    )

    judge_cfg = {"username": "alice", "password": "pw", "model": "judge-v1"}

    # 1. Direct masking without extra_secrets (and idempotent on already-redacted / empty / None / bool values).
    direct = sanitize_judge_record(judge_cfg)
    assert direct == {"username": "[REDACTED]", "password": "[REDACTED]", "model": "judge-v1"}
    assert sanitize_judge_record(direct) == direct
    assert sanitize_judge_record({"username": None, "login": "", "user": False, "account": 12345}) == {
        "username": None,
        "login": "",
        "user": False,
        "account": "[REDACTED]",
    }

    # 2. extract_secret_values_from_judge collects ordinary, compound, and generic short usernames.
    extracted = extract_secret_values_from_judge(judge_cfg)
    assert "alice" in extracted
    assert "pw" in extracted
    assert "judge-v1" not in extracted
    assert extract_secret_values_from_judge(direct) == []

    assert_no_secrets_in_record(direct, extra_secrets=extracted)
    for leaked in (
        {"username": "alice", "password": "[REDACTED]", "model": "judge-v1"},
        {"error": "judge auth failed for alice"},
    ):
        with pytest.raises(RuntimeError, match="API key leaked"):
            assert_no_secrets_in_record(leaked, extra_secrets=extracted)
    assert "alice" not in sanitize_secret_text("judge auth failed for alice", extra_secrets=extracted)

    # Compound username keys and generic short username ("user") are masked while benign {"role": "user"} stays intact.
    compound_cfg = {
        "proxy_username": "svc_proxy",
        "db_user": "al",
        "auth_login": "user",
        "userName": "bob",
        "role": "user",
        "content": "hello",
        "model": "gpt-4o",
    }
    compound_secrets = extract_secret_values_from_judge(compound_cfg)
    for expected in ("svc_proxy", "al", "user", "bob"):
        assert expected in compound_secrets
    for benign in ("hello", "gpt-4o"):
        assert benign not in compound_secrets

    scrubbed_compound = sanitize_judge_record(compound_cfg)
    assert scrubbed_compound == {
        "proxy_username": "[REDACTED]",
        "db_user": "[REDACTED]",
        "auth_login": "[REDACTED]",
        "userName": "[REDACTED]",
        "role": "user",
        "content": "hello",
        "model": "gpt-4o",
    }
    assert_no_secrets_in_record(scrubbed_compound, extra_secrets=compound_secrets)
    assert_no_secrets_in_record({"role": "user", "content": "hello"}, extra_secrets=compound_secrets)
    assert sanitize_judge_record({"role": "user", "content": "hello"}, extra_secrets=compound_secrets) == {
        "role": "user",
        "content": "hello",
    }
    for leaked in ({"auth_login": "user"}, {"db_user": "al"}, {"proxy_username": "svc_proxy"}):
        with pytest.raises(RuntimeError, match="API key leaked"):
            assert_no_secrets_in_record(leaked, extra_secrets=compound_secrets)

    # 3. call_flags masks standalone username fields in --judge JSON and --agent-kwarg, preserving role=user.
    ns_judge = build_parser().parse_args([
        "agentic",
        "--model", "m",
        "--run-dir", "/tmp/unused",
        "--runner", "evalscope",
        "--judge", json.dumps(judge_cfg),
    ])
    judge_flags = reproduce_mod.call_flags(ns_judge)
    assert json.loads(judge_flags["judge"]) == {
        "model": "judge-v1",
        "password": "[REDACTED]",
        "username": "[REDACTED]",
    }
    assert "alice" not in yaml.safe_dump(judge_flags)

    ns_harbor = build_parser().parse_args([
        "agentic",
        "--model", "m",
        "--run-dir", "/tmp/unused",
        "--runner", "harbor",
        "--agent-kwarg", "username=alice",
        "--agent-kwarg", "db_user=user",
        "--agent-kwarg", "role=user",
    ])
    harbor_flags = reproduce_mod.call_flags(ns_harbor)
    assert harbor_flags["agent_kwarg"] == [
        "username=[REDACTED]",
        "db_user=[REDACTED]",
        "role=user",
    ]
    assert "alice" not in yaml.safe_dump(harbor_flags)


def test_malformed_json_credentials_fail_closed_in_judge_extractor_and_call_flags():
    """Issue #1504 round 12: malformed JSON-like strings under non-secret keys fail closed to
    [REDACTED] (idempotently), extract nested credentials for leak checks, and mask call_flags."""
    import json

    import pytest

    from ablator.api_provider import (
        assert_no_secrets_in_record,
        extract_secret_values_from_judge,
        sanitize_judge_record,
        sanitize_secret_text,
    )

    malformed_cfg = {"config": '{"api_key":"customcredential",'}

    # 1. sanitize_judge_record fails closed on malformed JSON-like values and stays idempotent on [REDACTED].
    sanitized = sanitize_judge_record(malformed_cfg)
    assert sanitized == {"config": "[REDACTED]"}
    assert sanitize_judge_record(sanitized) == {"config": "[REDACTED]"}
    assert sanitize_judge_record("[REDACTED]") == "[REDACTED]"
    assert sanitize_judge_record("[REDACTED_API_KEY]") == "[REDACTED_API_KEY]"

    nested_malformed = {
        "arr": '[{"password":"arrsecret",',
        "py_dict": "{'username': 'alice',",
        "wrapped": json.dumps({"inner": '{"api_key":"customcredential",'}),
        "clean_json": '{"model": "m"}',
    }
    sanitized_nested = sanitize_judge_record(nested_malformed)
    assert sanitized_nested["arr"] == "[REDACTED]"
    assert sanitized_nested["py_dict"] == "[REDACTED]"
    assert json.loads(sanitized_nested["wrapped"]) == {"inner": "[REDACTED]"}
    assert sanitized_nested["clean_json"] == '{"model": "m"}'
    assert sanitize_judge_record(sanitized_nested) == sanitized_nested

    # 2. extract_secret_values_from_judge recovers credentials from malformed JSON-like strings.
    extracted = extract_secret_values_from_judge(malformed_cfg)
    assert "customcredential" in extracted
    assert extract_secret_values_from_judge(sanitized) == []

    rich_malformed = {
        "config": (
            '{"model":"gpt-4","api_key":"customcredential","username":"alice",'
            '"headers":{"X-Custom":"hdrsecret","Authorization":"Bearer hdrtok"},'
            '"endpoint":"https://u1:urlpw99@host/v1?token=qtok99",'
        )
    }
    rich_extracted = extract_secret_values_from_judge(rich_malformed)
    for expected in ("customcredential", "alice", "hdrsecret", "hdrtok", "urlpw99", "qtok99"):
        assert expected in rich_extracted
    assert "gpt-4" not in rich_extracted

    assert "customcredential" not in sanitize_secret_text(
        "agent rejected customcredential", extra_secrets=extracted
    )
    assert_no_secrets_in_record(sanitized, extra_secrets=extracted)
    with pytest.raises(RuntimeError, match="API key leaked"):
        assert_no_secrets_in_record({"error": "echoed customcredential"}, extra_secrets=extracted)

    # 3. call_flags masks malformed JSON --agent-kwarg and --judge values to [REDACTED].
    ns_harbor = build_parser().parse_args([
        "agentic",
        "--model", "m",
        "--run-dir", "/tmp/unused",
        "--runner", "harbor",
        "--agent-kwarg", 'config={"api_key":"customcredential",',
        "--agent-kwarg", 'items=[{"password":"arrsecret",',
        "--agent-kwarg", "temperature=0.0",
    ])
    harbor_flags = reproduce_mod.call_flags(ns_harbor)
    assert harbor_flags["agent_kwarg"] == [
        "config=[REDACTED]",
        "items=[REDACTED]",
        "temperature=0.0",
    ]
    dumped_harbor = yaml.safe_dump(harbor_flags)
    assert "customcredential" not in dumped_harbor
    assert "arrsecret" not in dumped_harbor

    ns_judge = build_parser().parse_args([
        "agentic",
        "--model", "m",
        "--run-dir", "/tmp/unused",
        "--runner", "evalscope",
        "--judge", '{"api_key":"customcredential",',
    ])
    judge_flags = reproduce_mod.call_flags(ns_judge)
    assert judge_flags["judge"] == "[REDACTED]"
    assert "customcredential" not in yaml.safe_dump(judge_flags)
    assert reproduce_mod._sanitize_judge_flag("[REDACTED]") == "[REDACTED]"

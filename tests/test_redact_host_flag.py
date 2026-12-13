"""The address a server flag names after `--host` is masked in the published records, in an argument list and in a
flag string, by the rule an endpoint's host is masked by (issue #856). CPU only."""

import pytest

from ablator.hub_card import HOST_MARK, SECRET_MARK, redact_data


def test_the_flag_string_masks_the_address():
    out, count = redact_data({"server_args": "--alias m --host 10.1.2.3 --port 8080"})
    assert "10.1.2.3" not in out["server_args"] and count == 1
    assert out["server_args"] == f"--alias m --host {HOST_MARK} --port 8080"


def test_the_argument_list_masks_the_address_as_the_endpoint_is():
    out, count = redact_data({"server": {"args": ["--host", "10.1.2.3", "--api-key", "abc123456", "--host=box.lan"],
                                         "endpoint": "http://10.1.2.3:8080/v1"}})
    assert out["server"]["args"] == ["--host", HOST_MARK, "--api-key", SECRET_MARK, f"--host={HOST_MARK}"]
    assert "10.1.2.3" not in str(out) and count == 4


@pytest.mark.parametrize("value", [["--host", "example.com"], "--host=example.com", ["--host", "--port", "8080"]])
def test_a_public_name_or_a_following_flag_is_kept(value):
    out, count = redact_data({"args": value})
    assert out["args"] == value and count == 0


def test_the_flag_string_keeps_a_following_flag_and_reads_past_a_delimiter():
    """Review round 1."""
    assert redact_data({"a": "--host --port 8080"})[0]["a"] == "--host --port 8080"
    out, count = redact_data({"a": "serve --host 10.1.2.3; echo done", "b": "--host=10.1.2.3&&run"})
    assert "10.1.2.3" not in str(out) and count == 2
    assert out["a"] == f"serve --host {HOST_MARK}; echo done"


def test_a_value_after_the_equals_sign_is_read_whatever_it_starts_with():
    """Review round 2."""
    out, count = redact_data({"a": "--host=-worker --port 1"})
    assert out["a"] == f"--host={HOST_MARK} --port 1" and count == 1

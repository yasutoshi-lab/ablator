"""The record names where a package came from, not only its version (issue #817)."""
from __future__ import annotations

import json
import subprocess
from importlib import metadata

import pytest

from ablator import environment


def _installed(monkeypatch, direct_url):
    class Dist:
        def read_text(self, name):
            assert name == "direct_url.json"
            return None if direct_url is None else json.dumps(direct_url)

    monkeypatch.setattr(metadata, "distribution", lambda name: Dist())


def _checkout(tmp_path):
    src = tmp_path / "pkg-src"
    src.mkdir()
    (src / "a.py").write_text("x = 1\n")
    for argv in (["init", "-q"], ["add", "a.py"],
                 ["-c", "user.name=t", "-c", "user.email=t@example.invalid", "commit", "-q", "-m", "a"]):
        subprocess.run(["git", "-C", str(src), *argv], check=True)
    head = subprocess.run(["git", "-C", str(src), "rev-parse", "HEAD"], capture_output=True, text=True,
                          check=True).stdout.strip()
    return src, head


def test_an_editable_install_of_a_checkout_is_named_by_its_commit(monkeypatch, tmp_path):
    src, head = _checkout(tmp_path)
    _installed(monkeypatch, {"url": src.as_uri(), "dir_info": {"editable": True}})
    assert environment.package_source("pkg") == f"git {head}"
    (src / "a.py").write_text("x = 2\n")
    one = environment.package_source("pkg")
    (src / "a.py").write_text("x = 3\n")
    other = environment.package_source("pkg")
    # two changes on one commit are two codes
    assert one.startswith(f"git {head}+dirty ") and other.startswith(f"git {head}+dirty ") and one != other


def test_an_untracked_module_an_editable_install_imports_is_named(monkeypatch, tmp_path):
    src, head = _checkout(tmp_path)
    _installed(monkeypatch, {"url": src.as_uri(), "dir_info": {"editable": True}})
    (src / "b.py").write_text("y = 1\n")
    with_b = environment.package_source("pkg")
    assert with_b.startswith(f"git {head}+dirty ")
    (src / ".gitignore").write_text("b.py\n.gitignore\n")
    assert environment.package_source("pkg") == f"git {head}"


def test_a_directory_copied_at_install_is_not_named_by_the_checkout_now(monkeypatch, tmp_path):
    src, _ = _checkout(tmp_path)
    _installed(monkeypatch, {"url": src.as_uri(), "dir_info": {}})
    assert environment.package_source("pkg") == "a local directory, copied when installed"


def test_a_directory_inside_another_repository_names_no_commit(monkeypatch, tmp_path):
    src, _ = _checkout(tmp_path)
    inner = src / "inner"
    inner.mkdir()
    _installed(monkeypatch, {"url": inner.as_uri(), "dir_info": {"editable": True}})
    assert environment.package_source("pkg") == "a local directory, not a git checkout"


@pytest.mark.parametrize(("direct_url", "named"), [
    (None, "index"),
    ({"url": "https://github.com/o/r", "vcs_info": {"vcs": "git", "commit_id": "c" * 40}}, "git " + "c" * 40),
    ({"url": "https://example.invalid/p.whl", "archive_info": {}}, "unknown"),
])
def test_an_install_not_from_a_local_checkout_is_named_by_what_it_records(monkeypatch, direct_url, named):
    _installed(monkeypatch, direct_url)
    assert environment.package_source("pkg") == named


def test_a_local_directory_that_is_not_a_checkout_names_no_commit(monkeypatch, tmp_path):
    _installed(monkeypatch, {"url": tmp_path.as_uri(), "dir_info": {"editable": True}})
    monkeypatch.setattr(environment, "_run", lambda argv: None)  # git answers nothing here
    assert environment.package_source("pkg") == "a local directory, not a git checkout"


def test_a_package_not_installed_is_named_so(monkeypatch):
    def missing(name):
        raise metadata.PackageNotFoundError(name)
    monkeypatch.setattr(metadata, "distribution", missing)
    assert environment.package_source("pkg") == "not-installed"


def test_two_checkouts_of_one_version_are_two_readings():
    original = {"transformers": "5.24.1", "transformers_source": "git " + "a" * 40}
    reproduced = {"transformers": "5.24.1", "transformers_source": "git " + "b" * 40}
    assert environment.diff(original, reproduced)["changes_the_reading"] == ["transformers_source"]
    assert environment.diff({**original, "lm_eval_source": "index"},
                            {**original, "lm_eval_source": "git " + "c" * 40})["severity"] == "names_only"


def test_the_stamp_ablator_vendor_writes_is_not_a_change(monkeypatch, tmp_path):
    from ablator import vendor
    assert environment.VENDOR_STAMP == vendor.STAMP_NAME
    src, head = _checkout(tmp_path)
    _installed(monkeypatch, {"url": src.as_uri(), "dir_info": {"editable": True}})
    (src / vendor.STAMP_NAME).write_text(json.dumps({"python": str(tmp_path / "venv" / "bin" / "python")}))
    assert environment.package_source("pkg") == f"git {head}"


def _git(where, *argv):
    subprocess.run(["git", "-C", str(where), "-c", "user.name=t", "-c", "user.email=t@example.invalid",
                    "-c", "protocol.file.allow=always", *argv], check=True, capture_output=True)


def test_a_change_inside_a_submodule_is_named(monkeypatch, tmp_path):
    inner, _ = _checkout(tmp_path)
    outer = tmp_path / "outer"
    outer.mkdir()
    _git(outer, "init", "-q")
    _git(outer, "submodule", "add", "-q", str(inner), "sub")
    _git(outer, "commit", "-q", "-m", "s")
    head = subprocess.run(["git", "-C", str(outer), "rev-parse", "HEAD"], capture_output=True, text=True,
                          check=True).stdout.strip()
    _installed(monkeypatch, {"url": outer.as_uri(), "dir_info": {"editable": True}})
    assert environment.package_source("pkg") == f"git {head}"
    (outer / "sub" / "a.py").write_text("x = 2\n")
    one = environment.package_source("pkg")
    (outer / "sub" / "a.py").write_text("x = 3\n")
    other = environment.package_source("pkg")
    assert one.startswith(f"git {head}+dirty ") and other.startswith(f"git {head}+dirty ") and one != other

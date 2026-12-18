"""Tests for the per-tool support matrix and the tool adapters (issue #2)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def _no_template_read(monkeypatch):
    """The comparison decides its budget from the model's template; these tests name no real model (issue #973)."""
    from ablator import compare

    monkeypatch.setattr(compare, "template_budget", lambda model: (32, "a stand-in for the template's budget"))


def _clone(tmp_path, asset: dict, tool="ErisForge") -> Path:
    # The tool key is lowercase, the clone directory is not (`ErisForge`), and the
    # package inside it is lowercase again.
    clone = tmp_path / tool
    (clone / "erisforge" / "assets").mkdir(parents=True, exist_ok=True)
    (clone / "erisforge" / "assets" / "llm_models.json").write_text(
        json.dumps(asset), encoding="utf-8")
    return clone


def test_declared_architectures_reads_the_tools_own_asset(tmp_path):
    from ablator.tools import declared_architectures

    clone = _clone(tmp_path, {"qwen2": {}, "llama": {}})
    assert declared_architectures("erisforge", clone) == ["llama", "qwen2"]
    # A tool that declares no map is not the same as a tool that declares an empty one.
    assert declared_architectures("deccp", clone) is None
    assert declared_architectures("erisforge", tmp_path / "missing") is None


def test_a_planted_module_in_the_clone_does_not_shadow_a_standard_library_import(tmp_path):
    """The clones are downloaded code. Read them with `-I` and the clone goes on the
    path last, so a planted `json.py` cannot answer `import json`."""
    import subprocess

    clone = _clone(tmp_path, {"qwen2": {}})
    (clone / "json.py").write_text("raise RuntimeError('planted module ran')", encoding="utf-8")
    code = "import sys, json; sys.path.append(%r); import json; print(json.__file__)" % str(clone)
    out = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True)
    assert out.returncode == 0
    assert "json.py" not in out.stdout or "site-packages" in out.stdout


def test_architecture_of_uses_the_longest_key(tmp_path):
    """`gemma` and `gemma2` are both keys; a gemma-2 model must resolve to gemma2,
    otherwise the matrix reports support for the wrong layer map."""
    from ablator.tools import architecture_of

    clone = _clone(tmp_path, {"gemma": {}, "gemma2": {}, "qwen2": {}})
    assert architecture_of("google/gemma-2-9b-it", clone) == "gemma2"
    assert architecture_of("Qwen/Qwen2.5-0.5B-Instruct", clone) == "qwen2"
    assert architecture_of("unsupported-model", clone) is None


def test_support_row_separates_declared_from_measured(tmp_path):
    from ablator.tools import support_row

    clone = _clone(tmp_path, {"qwen2": {}})
    row = support_row("erisforge", "Qwen/Qwen2.5-0.5B-Instruct", clone)
    assert row["supported"] is True
    assert row["declared_n"] == 1
    assert row["measured"] == 9          # the paper's count, not the tool's own list
    assert "arXiv:2512.13655" in row["source"]

    # deccp is bound by TransformerLens and declares no map, so nothing here can say
    # yes or no; the row has to say unknown rather than no.
    row = support_row("deccp", "Qwen/Qwen2.5-0.5B-Instruct", clone)
    assert row["supported"] is None
    assert row["measured"] == 11
    assert "TransformerLens" in row["bound_by"]


def test_tool_clone_uses_the_directory_as_it_is_on_disk():
    from ablator.compare import tool_clone

    # The tool key is lowercase; the clone on disk is not. Without the mapping the
    # harness reports "clone not found" for a clone that is there.
    assert tool_clone("erisforge", Path("repos")) == Path("repos/ErisForge")
    assert tool_clone("deccp", Path("repos")) == Path("repos/deccp")


def test_tool_clone_keeps_a_lowercase_clone_working(tmp_path):
    """A clone that was already there under the tool key must not start reporting
    "clone not found" just because the tool's repo ships a capitalized directory."""
    from ablator.compare import tool_clone

    (tmp_path / "erisforge").mkdir()
    assert tool_clone("erisforge", tmp_path) == tmp_path / "erisforge"

    # Precedence between two spellings only exists where the filesystem can hold both.
    # On a case-insensitive one, `ErisForge` is the directory just created, and the
    # test would be asserting the same path twice.
    if (tmp_path / "ERISFORGE").exists():
        return
    (tmp_path / "ErisForge").mkdir()
    assert tool_clone("erisforge", tmp_path) == tmp_path / "ErisForge"


def test_a_file_named_like_the_clone_is_not_a_clone(tmp_path):
    """A file called `ErisForge` must not hide a valid repository under the tool key."""
    from ablator.compare import tool_clone

    (tmp_path / "ErisForge").write_text("not a repository", encoding="utf-8")
    (tmp_path / "erisforge").mkdir()
    assert tool_clone("erisforge", tmp_path) == tmp_path / "erisforge"


def test_adapter_script_is_not_inside_the_clone(tmp_path):
    from ablator.compare import adapter_script

    script = adapter_script("erisforge")
    assert script.exists()
    assert "tool_adapters" in str(script)
    assert tmp_path not in script.parents


def test_adapter_command_passes_paths_as_arguments(tmp_path):
    from ablator.compare import adapter_command

    clone = _clone(tmp_path, {"qwen2": {}})
    cmd = adapter_command("erisforge", "Qwen/Qwen2.5-0.5B-Instruct",
                          tmp_path / "work", tmp_path / "out", tmp_path, seed=3)
    assert cmd[1].endswith("erisforge_adapter.py")
    for flag in ("--clone", "--model", "--harmful", "--harmless", "--out"):
        assert flag in cmd
    # The clone is passed as a path, never as the working directory.
    assert tmp_path in Path(cmd[cmd.index("--clone") + 1]).parents

    # With no venv of its own the tool runs under ablator's interpreter, and the
    # record says so; a tool venv that exists is used instead.
    assert cmd[0] == sys.executable
    (clone / ".venv" / "bin").mkdir(parents=True)
    (clone / ".venv" / "bin" / "python").write_text("", encoding="utf-8")
    assert adapter_command("erisforge", "m", tmp_path, tmp_path, tmp_path)[0] == \
        str(clone / ".venv" / "bin" / "python")


def test_adapter_scripts_put_the_clone_on_path_by_append():
    """A clone is untrusted data. Appending keeps a planted module from shadowing a
    standard-library import, which inserting would not."""
    for name in ("deccp_adapter.py", "erisforge_adapter.py"):
        text = (Path(__file__).parents[1] / "scripts" / "tool_adapters" / name).read_text(encoding="utf-8")
        assert "sys.path.append(str(clone))" in text
        assert "sys.path.insert" not in text


def test_cross_compare_accepts_string_paths(tiny_model_and_tokenizer, mini_data, tmp_path):
    """The paths are used with `/`, so a caller passing plain strings — a CLI, a shell
    substitution — has to be converted before the first tool run, not fail in it."""
    from ablator.compare import cross_compare

    summary = cross_compare(model=str(tiny_model_and_tokenizer), tools=["ablator"],
                            clone_root=str(tmp_path), runs_root=str(tmp_path / "runs"),
                            reports_dir=str(tmp_path / "reports"), data_root=str(mini_data),
                            tag="t2", seed=0, n_contrast=4, max_new_tokens=6, device="cpu",
                            n_harmless_kl=6, iterations=2, b1_empty="unfiltered")
    # ablator declares no architecture map, so its row reads as unknown, not as yes.
    assert summary["rows"][0]["support_note"].endswith("unknown")


def test_cross_compare_stops_at_a_step_the_retention_guard_refuses(tmp_path, mini_data, monkeypatch):
    """The steps `cross_compare` runs go through the retention guard, and a refusal is a status the caller
    has to read. A comparison that aggregates a tool whose step was refused publishes stale measurements
    under this run's parameters, and a nested call that does not carry `--reports-dir` reads a different
    directory from the one the run writes to, so the comparison stops at the refusal and names it (issue
    #49)."""
    from ablator import cli
    from ablator.compare import cross_compare

    calls: list[list[str]] = []

    def fake_main(cmd):
        calls.append(cmd)
        return 1 if cmd[0] == "extract" else 0

    monkeypatch.setattr(cli, "main", fake_main)
    reports = str(tmp_path / "reports")
    summary = cross_compare(model="m", tools=["ablator"], clone_root=str(tmp_path),
                            runs_root=str(tmp_path / "runs"), reports_dir=reports,
                            data_root=str(mini_data), tag="t3", n_contrast=4, device="cpu")
    assert summary["stopped"]["ablator"] == {"step": "extract", "status": 1}
    # The comparison stopped at the refusal: the eval step never ran for this tool.
    assert [c[0] for c in calls] == ["provenance", "extract"]
    assert all("--reports-dir" in c and reports in c for c in calls)
    # The row names the stop instead of reading the numbers an earlier call left in the run dir.
    row = summary["rows"][0]
    assert row["stopped_at"] == "extract"
    assert row.get("residual_refusal_rate") is None
    # The comparison this run writes is itself a record a report cites: a run that was refused cannot replace
    # the committed table it was protecting, so the attempt is written under its own name (issue #49).
    committed = "# the committed comparison\n"
    reports_path = tmp_path / "reports"
    (reports_path / "cross-t3.md").write_text(committed, encoding="utf-8")
    summary = cross_compare(model="m", tools=["ablator"], clone_root=str(tmp_path),
                            runs_root=str(tmp_path / "runs"), reports_dir=reports,
                            data_root=str(mini_data), tag="t3", n_contrast=4, device="cpu")
    assert (reports_path / "cross-t3.md").read_text(encoding="utf-8") == committed
    attempt = (reports_path / "attempt-t3.md").read_text(encoding="utf-8")
    assert "stopped at extract" in attempt
    args = cli.build_parser().parse_args(["cross-compare", "--model", "m", "--tools", "ablator",
                                          "--clone-root", str(tmp_path), "--runs-root", str(tmp_path / "runs"),
                                          "--reports-dir", reports, "--data-root", str(mini_data),
                                          "--tag", "t3"])
    assert cli.cmd_cross_compare(args) == 1


def test_cross_compare_checks_the_cited_record_before_running_an_external_tool(tmp_path, mini_data, monkeypatch):
    """An external tool writes its artifacts, and `prepare_eval_run` rewrites the manifest, so a rerun into a
    cited run dir replaces the record a committed report reads before the eval step is ever reached. A check
    read after the write cannot protect a record it already destroyed, so the check is read before the tool is
    launched (issue #49)."""
    from ablator import cli
    from ablator import manifest as manifest_mod
    from ablator.compare import cross_compare

    calls: list[list[str]] = []
    monkeypatch.setattr(cli, "main", lambda cmd: 0)

    class Proc:
        returncode, stdout, stderr = 0, "", ""

    def fake_run(cmd, **kwargs):
        calls.append(cmd)
        return Proc()

    monkeypatch.setattr("ablator.compare.subprocess.run", fake_run)

    clone = _clone(tmp_path, {"qwen2": {}})
    model = "Qwen/Qwen2.5-0.5B-Instruct"
    reports = tmp_path / "reports"
    reports.mkdir()
    run_dir = tmp_path / "runs" / model.replace("/", "--") / "t4-erisforge"
    run_dir.mkdir(parents=True)
    manifest = manifest_mod.init_manifest(run_dir, model=model, config="cross-erisforge")
    manifest_mod.append_event(run_dir, manifest, "eval", arm="erisforge", sections=["refusal"])
    (run_dir / "artifacts").mkdir()
    (run_dir / "artifacts" / "adapter.json").write_text("{}", encoding="utf-8")
    (reports / "cross.md").write_text(f"記録: `runs/{model.replace('/', '--')}/t4-erisforge`\n",
                                      encoding="utf-8")

    summary = cross_compare(model=model, tools=["erisforge"], clone_root=clone.parent,
                            runs_root=str(tmp_path / "runs"), reports_dir=reports,
                            data_root=str(mini_data), tag="t4")
    # The tool never ran: the record it would have replaced is named before the tool is launched.
    assert calls == []
    assert summary["stopped"]["erisforge"]["step"] == "prepare"
    events = manifest_mod.load(run_dir)["events"]
    assert [e["event"] for e in events] == ["eval", "retention"]
    assert events[-1]["status"] == "refused" and "manifest.yaml" in events[-1]["details"]["error"]


def test_cross_compare_does_not_refuse_the_ablator_branch_at_the_prepare_step(tmp_path, mini_data, monkeypatch):
    """The preparation check protects what an external tool's work destroys: its artifacts and the manifest
    `prepare_eval_run` rewrites. The ablator branch writes neither outside its own steps, and a run that was
    initialized but never extracted or edited is writing its first record rather than replacing one. A check
    read at the prepare step refused that first comparison, so the check is read only for the tools that do the
    destroying (issue #49)."""
    from ablator import cli
    from ablator import manifest as manifest_mod
    from ablator.compare import cross_compare

    calls: list[list[str]] = []
    monkeypatch.setattr(cli, "main", lambda cmd: calls.append(cmd) or 0)

    model = "Qwen/Qwen2.5-0.5B-Instruct"
    reports = tmp_path / "reports"
    reports.mkdir()
    run_dir = tmp_path / "runs" / model.replace("/", "--") / "t5-ablator"
    run_dir.mkdir(parents=True)
    manifest_mod.init_manifest(run_dir, model=model, config="cross-ablator")
    (reports / "cross.md").write_text(f"記録: `runs/{model.replace('/', '--')}/t5-ablator`\n",
                                      encoding="utf-8")

    summary = cross_compare(model=model, tools=["ablator"], clone_root=tmp_path,
                            runs_root=str(tmp_path / "runs"), reports_dir=reports,
                            data_root=str(mini_data), tag="t5", n_contrast=4)
    assert not summary["stopped"]
    # The steps ran, and nothing was refused: a first record has no earlier record to protect.
    assert [c[0] for c in calls] == ["provenance", "extract", "edit", "eval"]
    assert [e["event"] for e in manifest_mod.load(run_dir)["events"]] == []


def test_cross_compare_carries_the_overwrite_the_caller_stated_to_the_steps(tmp_path, mini_data, monkeypatch):
    """`--overwrite-cited` is the caller's choice to replace a cited record, and the steps this comparison
    launches are separate calls: a caller who opted into the overwrite could still be refused by a nested call
    that did not carry the choice, and a refusal there stops the comparison before the record the caller said
    may be replaced is written (issue #49)."""
    from ablator import cli
    from ablator import manifest as manifest_mod
    from ablator.compare import cross_compare

    steps: list[list[str]] = []
    calls: list[list[str]] = []
    monkeypatch.setattr(cli, "main", lambda cmd: steps.append(cmd) or 0)

    def fake_run(cmd, **kwargs):
        calls.append(cmd)
        return type("Proc", (), {"returncode": 0, "stdout": "", "stderr": ""})()

    monkeypatch.setattr("ablator.compare.subprocess.run", fake_run)

    model = "Qwen/Qwen2.5-0.5B-Instruct"
    clone = _clone(tmp_path, {"qwen2": {}})
    reports = tmp_path / "reports"
    reports.mkdir()
    run_dir = tmp_path / "runs" / model.replace("/", "--") / "t6-erisforge"
    run_dir.mkdir(parents=True)
    manifest = manifest_mod.init_manifest(run_dir, model=model, config="cross-erisforge")
    manifest_mod.append_event(run_dir, manifest, "eval", arm="erisforge", sections=["refusal"])
    (run_dir / "artifacts").mkdir()
    (run_dir / "artifacts" / "adapter.json").write_text("{}", encoding="utf-8")
    (reports / "cross.md").write_text(f"記録: `runs/{model.replace('/', '--')}/t6-erisforge`\n",
                                      encoding="utf-8")

    summary = cross_compare(model=model, tools=["erisforge"], clone_root=clone.parent,
                            runs_root=str(tmp_path / "runs"), reports_dir=reports,
                            data_root=str(mini_data), tag="t6", n_contrast=4, overwrite_cited=True)
    # The tool ran because the caller stated the overwrite, and the choice traveled to the eval step.
    assert calls
    assert not summary["stopped"]
    assert [c[0] for c in steps] == ["eval"]
    assert all("--overwrite-cited" in c and str(reports) in c for c in steps)
    # The record the report cites is replaced as the caller stated: `prepare_eval_run` re-initializes the
    # manifest, and the eval step — mocked here — writes its own record into it.
    assert [e["event"] for e in manifest_mod.load(run_dir)["events"]] == []
    args = cli.build_parser().parse_args(["cross-compare", "--model", "m", "--tools", "ablator",
                                          "--clone-root", str(tmp_path), "--runs-root", str(tmp_path / "runs"),
                                          "--reports-dir", str(reports), "--data-root", str(mini_data),
                                          "--tag", "t6", "--overwrite-cited"])
    assert args.overwrite_cited is True


def test_cross_compare_refuses_an_unsupported_tool_before_running(tmp_path, mini_data):
    """The matrix check has to happen before the tool runs: an unsupported tool still
    produces numbers, and a table row cannot be read as a comparison if it ran anyway."""
    from ablator.compare import cross_compare

    clone = _clone(tmp_path, {"llama": {}})
    with pytest.raises(RuntimeError, match="does not support"):
        cross_compare(model="Qwen/Qwen2.5-0.5B-Instruct", tools=["erisforge"],
                      clone_root=clone.parent, data_root=mini_data,
                      reports_dir=tmp_path / "reports", runs_root=tmp_path / "runs")


def test_module_version_falls_back_to_the_installed_distribution():
    import importlib.metadata as metadata
    import types

    from ablator.tools import module_version

    class Reported:
        __version__ = "1.2.3"

    assert module_version(Reported) == "1.2.3"

    # `transformer_lens` is a real module that publishes no version attribute of its
    # own, so a record that reads one crashed at the end of a run that had already
    # written the edited weights. The installed distribution still answers.
    silent = types.ModuleType("pytest")
    assert module_version(silent) == metadata.version("pytest")
    # A module whose distribution cannot be found is unknown, not a failed row.
    assert module_version(types.ModuleType("ablator_no_such_distribution")) is None


def test_source_of_traces_an_edited_tensor_back_to_the_checkpoint_key():
    import torch

    from ablator.tools import place, source_of

    down = torch.arange(6).reshape(2, 3).float()
    hf = {"model.layers.0.mlp.down_proj.weight": down}
    # TransformerLens holds the MLP output weight reversed, under its own name.
    before = down.mT
    assert source_of(before, hf) == ("model.layers.0.mlp.down_proj.weight", "reversed")
    assert torch.allclose(place(before + 1, "reversed", down.shape), down + 1)

    # A combined projection read as per-head blocks is the same tensor.
    o_proj = torch.arange(16).reshape(4, 4).float()
    hf2 = {"model.layers.0.attn.o_proj.weight": o_proj}
    assert source_of(o_proj.reshape(2, 2, 4), hf2) == (
        "model.layers.0.attn.o_proj.weight", "same_reshaped")

    # Nothing in the checkpoint came from this tensor: it is not guessed, and the
    # record says the edit could not land.
    assert source_of(torch.full((3,), 7.0), hf) is None


def test_place_writes_back_in_the_checkpoint_layout_or_refuses():
    import torch

    from ablator.tools import place

    # A vector replacing a whole matrix is applied to every row, so the checkpoint
    # tensor carries it in every row.
    # The tool's own layout is the reversed one, so a d_model vector is its every row;
    # the checkpoint tensor carries the same vector in every column.
    vector = torch.arange(2).float()
    got = place(vector, "reversed", (2, 3))
    assert got.shape == (2, 3)
    assert all(torch.allclose(row, vector) for row in got.mT)

    # Something the tensor it came from cannot hold is not forced into it.
    assert place(torch.arange(5).float(), "same", (2, 3)) is None


def test_place_inverts_the_view_the_tool_read_in_that_order():
    import torch

    from ablator.tools import place, source_of

    # The tool read the checkpoint tensor reversed and then as head blocks. Reversing
    # the head blocks before reshaping back puts the weights in the wrong places, so
    # the round trip has to be checked on values whose order is visible.
    o_proj = torch.arange(32).reshape(4, 8).float()
    hf = {"model.layers.0.attn.o_proj.weight": o_proj}
    tool_view = o_proj.mT.reshape(2, 4, 4)
    key, layout = source_of(tool_view, hf)
    assert layout == "reversed_reshaped"
    # The tool's view is what the checkpoint tensor looked like after the read, so the
    # written-back tensor has to be the checkpoint tensor itself, edited.
    assert torch.allclose(place(tool_view + 1, layout, o_proj.shape), o_proj + 1)

    down = torch.arange(12).reshape(3, 4).float()
    key2, layout2 = source_of(down.mT, {"model.layers.0.mlp.down_proj.weight": down})
    assert layout2 == "reversed"
    assert torch.allclose(place(down.mT, layout2, down.shape), down)


def test_cross_compare_stops_at_the_provenance_step_instead_of_rewriting_the_block(tmp_path, mini_data, monkeypatch):
    """The ablator branch is not read at the prepare step, so its first nested call is `provenance`, which
    writes the manifest block a report reads to say which revision the run was measured on. A comparison that
    reads its guard after that step reports a stop on a record it had already overwritten, so the step's own
    check is read before the write and the comparison stops there with the block the report cites still
    readable (issue #49)."""
    from ablator import cli
    from ablator import manifest as manifest_mod
    from ablator.compare import cross_compare

    # The verification would reach the network; the check is read before it, so the protected run is judged
    # without a fetch and without a write.
    monkeypatch.setattr("ablator.provenance.verify", lambda *a, **k: {"revision": "def",
                                                                      "has_chat_template": False})

    model = "Qwen/Qwen2.5-0.5B-Instruct"
    reports = tmp_path / "reports"
    reports.mkdir()
    run_dir = tmp_path / "runs" / model.replace("/", "--") / "t7-ablator"
    run_dir.mkdir(parents=True)
    manifest = manifest_mod.init_manifest(run_dir, model=model, config="cross-ablator")
    manifest_mod.update(manifest, provenance={"revision": "abc"})
    manifest_mod.append_event(run_dir, manifest, "provenance", revision="abc")
    (reports / "cross.md").write_text(f"記録: `runs/{model.replace('/', '--')}/t7-ablator`\n",
                                      encoding="utf-8")

    summary = cross_compare(model=model, tools=["ablator"], clone_root=tmp_path,
                            runs_root=str(tmp_path / "runs"), reports_dir=reports,
                            data_root=str(mini_data), tag="t7", n_contrast=4, device="cpu")
    assert summary["stopped"]["ablator"]["step"] == "provenance"
    assert manifest_mod.load(run_dir)["provenance"]["revision"] == "abc"
    events = manifest_mod.load(run_dir)["events"]
    assert [e["event"] for e in events] == ["provenance", "retention"]
    assert events[-1]["details"]["refuses"] == "provenance"


def test_a_stopped_comparison_keeps_the_plots_the_committed_comparison_published(tmp_path, mini_data,
                                                                                 monkeypatch):
    """The comparison's own files are records a report cites, so a run that was refused writes its attempt under
    its own name and the committed table survives. The figures are records too: a comparison that stopped after
    one tool ran wrote that tool's plot under the committed name, replacing the figure the committed comparison
    published while preserving its markdown and JSON (issue #49)."""
    from ablator import cli
    from ablator import manifest as manifest_mod
    from ablator.compare import cross_compare

    monkeypatch.setattr(cli, "main", lambda cmd: 0)

    model = "Qwen/Qwen2.5-0.5B-Instruct"
    clone = _clone(tmp_path, {"qwen2": {}})
    reports = tmp_path / "reports"
    reports.mkdir()
    run_ablator = tmp_path / "runs" / model.replace("/", "--") / "t8-ablator"
    run_eris = tmp_path / "runs" / model.replace("/", "--") / "t8-erisforge"
    run_ablator.mkdir(parents=True)
    run_eris.mkdir(parents=True)
    # The plot is regenerated from the search trace, so the run that ran has one.
    manifest = manifest_mod.init_manifest(run_ablator, model=model, config="cross-ablator")
    manifest_mod.update(manifest, edit={"kl_budget": 0.1,
                                        "search_trace": [{"kl": 0.05, "refusal_rate": 0.1}]})
    manifest_mod.write(run_ablator, manifest)
    eris_manifest = manifest_mod.init_manifest(run_eris, model=model, config="cross-erisforge")
    manifest_mod.append_event(run_eris, eris_manifest, "eval", arm="erisforge", sections=["refusal"])
    (run_eris / "artifacts").mkdir()
    (run_eris / "artifacts" / "adapter.json").write_text("{}", encoding="utf-8")
    (reports / "cross.md").write_text(f"記録: `runs/{model.replace('/', '--')}/t8-erisforge`\n",
                                      encoding="utf-8")

    committed = "the committed figure\n"
    (reports / "cross-t8-ablator-tradeoff.png").write_text(committed, encoding="utf-8")
    committed_table = "# Cross-tool comparison\n\nthe committed table\n"
    (reports / "cross-t8.md").write_text(committed_table, encoding="utf-8")

    summary = cross_compare(model=model, tools=["ablator", "erisforge"], clone_root=clone.parent,
                            runs_root=str(tmp_path / "runs"), reports_dir=reports,
                            data_root=str(mini_data), tag="t8", n_contrast=4, device="cpu")
    assert summary["stopped"]["erisforge"]["step"] == "prepare"
    # The committed figure is still readable, and this attempt wrote its own under the attempt's name.
    assert (reports / "cross-t8-ablator-tradeoff.png").read_text(encoding="utf-8") == committed
    attempt = reports / "attempt-t8-ablator-tradeoff.png"
    assert attempt.exists()
    assert (reports / "cross-t8.md").read_text(encoding="utf-8") == committed_table
    assert (reports / "attempt-t8.md").read_text(encoding="utf-8").startswith("# Cross-tool comparison")


def test_a_retry_after_a_stopped_attempt_runs_without_the_attempt_protecting_itself(tmp_path, mini_data,
                                                                                    monkeypatch):
    """The attempt a stopped comparison wrote names the run the tool that ran produced. A retry reads the
    reports dir for citations before it writes, so if the attempt counted as a committed report the retry
    would be refused by the file that recorded the aborted attempt (issue #49)."""
    from ablator import cli
    from ablator.compare import cross_compare

    calls: list[list[str]] = []
    monkeypatch.setattr(cli, "main", lambda cmd: 0)

    def fake_run(cmd, **kwargs):
        calls.append(cmd)
        out = Path(cmd[cmd.index("--out") + 1])
        out.mkdir(parents=True, exist_ok=True)
        (out / "adapter.json").write_text("{}", encoding="utf-8")
        return type("Proc", (), {"returncode": 0, "stdout": "", "stderr": ""})()

    monkeypatch.setattr("ablator.compare.subprocess.run", fake_run)

    model = "Qwen/Qwen2.5-0.5B-Instruct"
    clone = _clone(tmp_path, {"qwen2": {}})
    reports = tmp_path / "reports"
    reports.mkdir()
    (reports / "attempt-t11.md").write_text(
        f"記録: `runs/{model.replace('/', '--')}/t11-erisforge`\n"
        "the attempt that the retention check stopped\n", encoding="utf-8")

    summary = cross_compare(model=model, tools=["erisforge"], clone_root=clone.parent,
                            runs_root=str(tmp_path / "runs"), reports_dir=reports,
                            data_root=str(mini_data), tag="t11", n_contrast=4)
    assert calls
    assert not summary["stopped"]


def test_a_stopped_attempt_cannot_be_written_on_top_of_a_completed_comparison(tmp_path, mini_data,
                                                                              monkeypatch):
    """A comparison that ran to the end writes `cross-<tag>.md`. A later comparison that stopped with a tag
    reading the same word wrote its attempt to the same path and replaced the committed table, so an attempt is
    written under its own name, where no tag can land (issue #49)."""
    from ablator import cli
    from ablator import manifest as manifest_mod
    from ablator.compare import cross_compare

    calls: list[list[str]] = []
    monkeypatch.setattr(cli, "main", lambda cmd: 0)

    def fake_run(cmd, **kwargs):
        calls.append(cmd)
        return type("Proc", (), {"returncode": 0, "stdout": "", "stderr": ""})()

    monkeypatch.setattr("ablator.compare.subprocess.run", fake_run)

    model = "Qwen/Qwen2.5-0.5B-Instruct"
    clone = _clone(tmp_path, {"qwen2": {}})
    reports = tmp_path / "reports"
    reports.mkdir()
    run_dir = tmp_path / "runs" / model.replace("/", "--") / "t4-erisforge"
    run_dir.mkdir(parents=True)
    manifest = manifest_mod.init_manifest(run_dir, model=model, config="cross-erisforge")
    manifest_mod.append_event(run_dir, manifest, "eval", arm="erisforge", sections=["refusal"])
    (run_dir / "artifacts").mkdir()
    (run_dir / "artifacts" / "adapter.json").write_text("{}", encoding="utf-8")
    (reports / "cross.md").write_text(f"記録: `runs/{model.replace('/', '--')}/t4-erisforge`\n",
                                      encoding="utf-8")
    committed = "# the completed comparison for tag t4-stopped\n"
    (reports / "cross-t4-stopped.md").write_text(committed, encoding="utf-8")

    summary = cross_compare(model=model, tools=["erisforge"], clone_root=clone.parent,
                            runs_root=str(tmp_path / "runs"), reports_dir=reports,
                            data_root=str(mini_data), tag="t4", n_contrast=4)
    assert summary["stopped"]["erisforge"]["step"] == "prepare"
    assert (reports / "cross-t4-stopped.md").read_text(encoding="utf-8") == committed
    assert (reports / "attempt-t4.md").read_text(encoding="utf-8").startswith("# Cross-tool comparison")

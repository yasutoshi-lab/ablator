"""The full report names the seed the saved weights were edited with, as the README does (issue #725). CPU only,
on a record the test writes."""

from ablator import manifest as manifest_mod
from ablator.hub_card import settings_rows
from ablator.report import edit_seed, render_model_card


def _run(tmp_path, edit_seed_value):
    run_dir = tmp_path / "run"
    manifest = manifest_mod.init_manifest(run_dir, model="test-model", config="test", seed=0)
    edit = {"op": "removal", "rank": 1, "alpha_attn": 1.0, "alpha_mlp": 0.5, "arm": "A"}
    if edit_seed_value is not None:
        edit["seed"] = edit_seed_value
    manifest["events"] = [{"event": "edit", "status": "ok", "time": "t0", "details": {"arm": "A"}}]
    manifest_mod.update(manifest, edit=edit)
    manifest_mod.write(run_dir, manifest)
    return run_dir, manifest_mod.load(run_dir)


def test_the_report_and_the_readme_name_the_edit_s_seed(tmp_path):
    run_dir, manifest = _run(tmp_path, 3)
    report = render_model_card(run_dir)
    assert "- seed: `3`" in report and "- seed: `0`" not in report
    assert dict(settings_rows(manifest, None))["seed"] == "3"


def test_an_older_record_reads_the_run_s_seed():
    assert edit_seed({"op": "removal"}, {"seed": 0}) == 0
    assert edit_seed({"seed": 0}, {"seed": 5}) == 0

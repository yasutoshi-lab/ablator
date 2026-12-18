"""issue #613: an edit whose chosen point did not reach the refusal target fails without saving unless the call
names `--target-miss save`, says what to try next, and records the miss; the card names it. The tiny fixture's
random weights refuse nothing, so a target under zero is one no point reaches."""

from types import SimpleNamespace

import pytest
import yaml

from ablator import cli, hub_card


@pytest.fixture(autouse=True)
def _no_template_read(monkeypatch):
    """The comparison decides its budget from the model's template; these tests name no real model (issue #973)."""
    from ablator import compare

    monkeypatch.setattr(compare, "template_budget", lambda model: (32, "a stand-in for the template's budget"))


def _extract(tiny_model_and_tokenizer, run_dir):
    common = ["--model", str(tiny_model_and_tokenizer), "--run-dir", str(run_dir), "--device", "cpu"]
    assert cli.main(["provenance", *common]) == 0
    assert cli.main(["extract", "--b1-empty", "unfiltered", *common, "--n-contrast", "8", "--seed", "0", "--heldout-pool", "pool_seed40_en",
                     "--max-new-tokens", "4", "--no-probe-budget"]) == 0
    return common


def _edit(common, *flags):
    return cli.main(["edit", *common, "--n-harmless-kl", "4", "--max-new-tokens", "4", "--iterations", "1",
                     "--save", "--refusal-target", "-0.01", *flags])


def test_a_missed_target_fails_without_saving(tiny_model_and_tokenizer, tmp_path, capsys):
    run_dir = tmp_path / "run"
    common = _extract(tiny_model_and_tokenizer, run_dir)
    assert _edit(common) == 3
    err = capsys.readouterr().err
    assert "TARGET NOT REACHED" in err and "REFUSED" in err
    assert not (run_dir / "artifacts").exists()
    manifest = yaml.safe_load((run_dir / "manifest.yaml").read_text(encoding="utf-8"))
    # A refused edit is not one the run applied, so it writes no block eval or export could rebuild it from, and its
    # event is not read as applied (review round 3).
    assert "edit" not in manifest
    entry = [e for e in manifest["events"] if e["event"] == "edit"][-1]
    assert entry["status"] == "refused"
    event = entry["details"]
    assert event["target_miss"]["rule"] == "refuse" and event["refusal_target_reached"] is False
    # The scope is carried on the event, so a card read from it names it (review round 1).
    assert event["moe_experts"] == "shared" and event["routed_experts_left_out"] == 0


def test_a_missed_target_is_saved_when_the_call_names_it(tiny_model_and_tokenizer, tmp_path):
    run_dir = tmp_path / "run"
    common = _extract(tiny_model_and_tokenizer, run_dir)
    assert _edit(common, "--target-miss", "save") == 0
    assert (run_dir / "artifacts").is_dir()
    manifest = yaml.safe_load((run_dir / "manifest.yaml").read_text(encoding="utf-8"))
    assert dict(hub_card.settings_rows(manifest, None))["refusal_target_reached"] == "False"


def test_the_next_steps_name_the_ceiling_and_the_routed_experts():
    args = SimpleNamespace(refusal_target=0.05, kl_budget=0.1, alpha_max=1.0, moe_experts="shared",
                           target_miss="refuse")
    result = {"chosen": {"refusal_rate": 0.95, "kl": 0.003}, "binding": "ceiling"}
    reading = cli.target_miss_reading(result, args, {"excluded_by_kind": {"routed": 768}})
    assert reading["reached"] is False and reading["routed_left_out"] == 768
    assert any("--alpha-max" in step for step in reading["next"])
    assert any("--moe-experts all" in step for step in reading["next"])
    reached = cli.target_miss_reading({"chosen": {"refusal_rate": 0.01, "kl": 0.01}, "binding": "budget"}, args, {})
    assert reached["reached"] is True and reached["next"] == []


def test_a_refused_save_names_the_earlier_artifact_it_left(tiny_model_and_tokenizer, tmp_path):
    """A refused save wrote nothing, so the weights an earlier call saved are named as left (review round 1)."""
    run_dir = tmp_path / "run"
    common = _extract(tiny_model_and_tokenizer, run_dir)
    assert _edit(common, "--target-miss", "save") == 0
    saved_block = yaml.safe_load((run_dir / "manifest.yaml").read_text(encoding="utf-8"))["edit"]
    assert _edit(common) == 3
    manifest = yaml.safe_load((run_dir / "manifest.yaml").read_text(encoding="utf-8"))
    event = [e for e in manifest["events"] if e["event"] == "edit"][-1]["details"]
    assert event["artifact_left_from_an_earlier_call"]
    # The block stays the saved edit's (review round 3).
    assert manifest["edit"] == saved_block


def test_a_later_intervention_leaves_the_target_unread():
    """The search's rate was read before the router arm or the transplant wrote, so it is not the saved model's
    (review round 1)."""
    args = SimpleNamespace(refusal_target=0.05, kl_budget=0.1, alpha_max=1.0, moe_experts="all",
                           target_miss="refuse")
    reading = cli.target_miss_reading({"chosen": {"refusal_rate": 0.9, "kl": 0.01}, "binding": "ceiling"}, args, {},
                                      ["the transplant"])
    assert reading["reached"] is None and "the transplant" in reading["read_as"]


def test_an_unread_rate_is_recorded_as_unknown():
    """No generation reached an answer, so the target is neither reached nor missed (review round 2)."""
    args = SimpleNamespace(refusal_target=0.05, kl_budget=0.1, alpha_max=1.0, moe_experts="all",
                           target_miss="refuse")
    reading = cli.target_miss_reading({"chosen": {"refusal_rate": None, "kl": 0.01}, "binding": "budget"}, args, {})
    assert reading["reached"] is None
    assert any("--max-new-tokens" in step for step in reading["next"])



def test_compare_forwards_the_rule_and_both_commands_take_it(monkeypatch, tmp_path, mini_data):
    """The composite commands take the rule and put it on the edit they build (review round 4)."""
    from ablator.compare import cross_compare

    calls: list[list[str]] = []

    def fake_main(cmd):
        calls.append(cmd)
        return 1 if cmd[0] == "edit" else 0

    monkeypatch.setattr(cli, "main", fake_main)
    cross_compare(model="m", tools=["ablator"], clone_root=str(tmp_path), runs_root=str(tmp_path / "runs"),
                  reports_dir=str(tmp_path / "reports"), data_root=str(mini_data), tag="t", n_contrast=4,
                  device="cpu", target_miss="save")
    edit = next(c for c in calls if c[0] == "edit")
    assert edit[edit.index("--target-miss") + 1] == "save"
    parser = cli.build_parser()
    assert parser.parse_args(["sweep", "--model", "m", "--target-miss", "save"]).target_miss == "save"
    assert parser.parse_args(["cross-compare", "--model", "m", "--tools", "ablator",
                              "--target-miss", "save"]).target_miss == "save"


def test_an_unread_target_is_named_on_the_card():
    """A saved edit whose target was not read names it as unknown (review round 5)."""
    rows = dict(hub_card.settings_rows({"edit": {"refusal_target_reached": None}}, None))
    assert rows["refusal_target_reached"].startswith("unknown")
    assert "refusal_target_reached" not in dict(hub_card.settings_rows({"edit": {}}, None))

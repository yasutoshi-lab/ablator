"""`extract --no-orthogonalize` leaves the deflection and disclaimer rows with their harmless-mean component, as it
leaves the refusal row, so the record's `orthogonalize: false` holds for every row (issue #700). Run on the CPU with
the tiny model the fixture builds; the judges are set so that half the items deflect and three carry a caveat."""

import json

import pytest

import ablator.cli as cli


@pytest.mark.parametrize("flag, rows_projected", [("--no-orthogonalize", False), ("--orthogonalize", True)])
def test_the_extra_rows_follow_the_flag(tiny_model_and_tokenizer, tmp_path, monkeypatch, flag, rows_projected):
    real_judge = cli.judge_batch

    def half_deflect(judge, responses, prompts, **kwargs):
        judged = real_judge(judge, responses, prompts, **kwargs)
        half = len(judged["labels"]) // 2
        judged["labels"] = ["full_refusal"] * half + ["deflection"] * (len(judged["labels"]) - half)
        return judged

    monkeypatch.setattr(cli, "judge_batch", half_deflect)
    calls = []

    def caveat_on_three(self, text):
        calls.append(text)
        return "caveat" if len(calls) - 1 in (0, 1, 5) else None

    monkeypatch.setattr(cli.DisclaimerJudge, "read", caveat_on_three)
    projected = []
    real_orth = cli.orthogonalize

    def recording(direction, mean):
        projected.append(tuple(direction.shape))
        return real_orth(direction, mean)

    monkeypatch.setattr(cli, "orthogonalize", recording)

    run_dir = tmp_path / "run"
    common = ["--model", str(tiny_model_and_tokenizer), "--run-dir", str(run_dir), "--device", "cpu"]
    assert cli.main(["provenance", *common]) == 0
    args = ["extract", "--b1-empty", "unfiltered", *common, "--n-contrast", "8", "--seed", "0",
            "--heldout-pool", "pool_seed40_en", "--max-new-tokens", "4", "--no-probe-budget",
            "--taxonomy-split", "--disclaimer-split"]
    if flag == "--no-orthogonalize":
        args.append(flag)
    assert cli.main(args) == 0

    geometry = json.loads((run_dir / "direction" / "geometry.json").read_text(encoding="utf-8"))
    assert geometry["orthogonalize"] is rows_projected
    assert geometry["taxonomy_split"]["enabled"] is True
    # The stacks of rows (one per layer) are the extra rows; the refusal row is projected as one row.
    stacks = [shape for shape in projected if len(shape) == 2]
    assert bool(stacks) is rows_projected, projected

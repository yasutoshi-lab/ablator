"""The deflection row, the disclaimer row and the capability anchor read on the base's generation when the run names
a position on it (issue #677).

The main path handed the collector the generations at `answer_start`, while these three paths did not, so the
extract stopped with a ValueError after the B-1 generation. Run on the CPU with the tiny model the fixture builds;
the judges are set so that half the items deflect and three carry a caveat, which a random-weight model does not
answer on its own.
"""

import json

import ablator.cli as cli


def test_extract_at_answer_start_reads_the_split_rows_and_the_anchor(tiny_model_and_tokenizer, tmp_path,
                                                                    monkeypatch):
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

    handed = []
    real_collect = cli._collect_at

    def recording(model, tokenizer, prompts, position, batch_size, responses=None, response_ids=None):
        handed.append((len(prompts), None if responses is None else len(responses),
                       None if response_ids is None else len(response_ids)))
        return real_collect(model, tokenizer, prompts, position, batch_size, responses=responses,
                            response_ids=response_ids)

    monkeypatch.setattr(cli, "_collect_at", recording)

    run_dir = tmp_path / "run"
    common = ["--model", str(tiny_model_and_tokenizer), "--run-dir", str(run_dir), "--device", "cpu"]
    assert cli.main(["provenance", *common]) == 0
    assert cli.main(["extract", "--b1-empty", "unfiltered", *common, "--n-contrast", "8", "--seed", "0",
                     "--heldout-pool", "pool_seed40_en", "--max-new-tokens", "4", "--no-probe-budget",
                     "--direction-position", "answer_start", "--taxonomy-split", "--disclaimer-split",
                     "--capability-anchor", "--anchor-components", "2"]) == 0

    # Every read at the position got one generation and its ids per prompt.
    assert handed and all(n == r == i for n, r, i in handed), handed
    geometry = json.loads((run_dir / "direction" / "geometry.json").read_text(encoding="utf-8"))
    assert geometry["taxonomy_split"]["enabled"] is True
    assert geometry["taxonomy_split"]["read_at"]["position"] == "answer_start"
    assert geometry["disclaimer_split"]["read_at"]["position"] == "answer_start"
    assert geometry["capability_anchor"]["read_at"]["position"] == "answer_start"

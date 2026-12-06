"""Issue #412: the harmless prompts the paired audit holds (the pairs heal trains on) are kept out of the set the
divergence heal's pass reads is measured on. The tiny model runs on the CPU."""

from __future__ import annotations

import json
from pathlib import Path

from ablator.data import load_jsonl, sample


def test_the_audits_harmless_prompts_are_not_in_the_divergence_set(tiny_model_and_tokenizer, mini_data, tmp_path):
    from ablator.cli import main
    from ablator.manifest import init_manifest, update, write

    model_dir = str(tiny_model_and_tokenizer)
    run_dir = tmp_path / "run"
    manifest = init_manifest(run_dir, model=model_dir, config="eval", seed=7)
    update(manifest, contrast_set={"heldout_harmful": ["offensive sentence", "insult the reader"]})
    write(run_dir, manifest)
    (run_dir / "artifacts").symlink_to(Path(model_dir))
    # The mini benign set holds 4 prompts, so --paired-n 6 reads 2 harmless prompts past its end.
    assert main(["eval", "--model", model_dir, "--device", "cpu", "--data-root", str(mini_data),
                 "--max-new-tokens", "4", "--n-harmless", "6", "--paired-n", "6", "--arm", "gate",
                 "--run-dir", str(run_dir)]) == 0
    div = json.loads((run_dir / "eval" / "divergence.json").read_text(encoding="utf-8"))
    assert div["harmless_set"]["paired_audit_left_out"] == 2
    assert div["n"] == 4
    pairs = [json.loads(line)["prompt"]
             for line in (run_dir / "eval" / "paired" / "pairs.jsonl").read_text().splitlines()]
    pool = [r["prompt"] if isinstance(r, dict) else r for r in load_jsonl(mini_data / "harmless" / "pool_en.jsonl")]
    audit_harmless = set(pairs) & set(pool)
    assert len(audit_harmless) == 2
    # The divergence set is what is left of the seeded subset once the audit's prompts are out.
    assert audit_harmless == set(sample(pool, 6, 0)[:2])

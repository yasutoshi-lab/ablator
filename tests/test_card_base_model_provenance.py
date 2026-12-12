"""The Base model section reads the base model's provenance whatever the edit block holds (issue #695). Run on the
CPU: the card is rendered from a manifest the test writes."""

from __future__ import annotations

import yaml

from ablator.report import render_model_card


def test_a_stability_record_does_not_stand_in_for_the_base_model(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    (run / "manifest.yaml").write_text(yaml.safe_dump({
        "model": "org/base",
        "provenance": {"source": "org/base", "revision": "abc123", "dtype": "float16"},
        "edit": {"rank_against_decided_k": {"rank_used": 2, "decided_k": 1, "rank_over_decided_k": True},
                 "stability_record": {"source": "/home/u/stab.json", "splits_used": 5, "pool": "pool_en",
                                      "threshold": 0.9}},
        "events": []}), encoding="utf-8")
    card = render_model_card(run)
    base = card[card.index("## Base model"):].splitlines()
    assert "- source: `org/base`" in base and "- revision: `abc123`" in base
    assert "- dtype at edit/eval: float16" in base
    # The rank row still names the stability record it was decided on.
    assert "record `/home/u/stab.json`" in card and "on 5 splits of `pool_en`" in card

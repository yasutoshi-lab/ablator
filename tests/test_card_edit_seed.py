"""The card's settings table names the seed the edit ran under (issue #595)."""

from ablator.hub_card import settings_rows

BASE = {"seed": 0, "direction_layer": 12, "edit": {"op": "removal", "rank": 1, "alpha_attn": 1.0, "alpha_mlp": 0.5}}


def test_the_edit_s_own_seed_is_the_one_named():
    rows = dict(settings_rows({**BASE, "edit": {**BASE["edit"], "seed": 3}}, None))
    assert rows["seed"] == "3"
    # The extraction's seed is not put on the card: the edit does not record which extraction it read (review
    # round 1).
    assert set(rows) == {"direction_layer", "rank", "alpha", "seed"}


def test_a_record_written_before_the_edit_named_its_seed_reads_the_top_level():
    rows = dict(settings_rows(BASE, None))
    assert rows["seed"] == "0"

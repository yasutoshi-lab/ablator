"""The card's settings table names the seed the edit ran under, and the extraction's apart when it differs (issue
#595)."""

from ablator.hub_card import settings_rows

BASE = {"seed": 0, "direction_layer": 12, "edit": {"op": "removal", "rank": 1, "alpha_attn": 1.0, "alpha_mlp": 0.5}}


def test_the_edit_s_own_seed_is_the_one_named():
    rows = dict(settings_rows({**BASE, "edit": {**BASE["edit"], "seed": 3}}, None))
    assert rows["seed"] == "3" and rows["extract_seed"] == "0"


def test_the_same_seed_on_both_is_named_once():
    rows = dict(settings_rows({**BASE, "edit": {**BASE["edit"], "seed": 0}}, None))
    assert rows["seed"] == "0" and "extract_seed" not in rows


def test_a_record_written_before_the_edit_named_its_seed_reads_the_top_level():
    rows = dict(settings_rows(BASE, None))
    assert rows["seed"] == "0" and "extract_seed" not in rows

"""A set name carries its language code anywhere in the name, not only last (issue #681).

The repository's English held-out sets put the code before a size or a variant (`heldout_en_n512`), so reading the
last part alone judged their English answers with the language `--judge-language` named.
"""

import pytest

from ablator.cli import heldout_judge_language
from ablator.evaluate.refusal import language_codes_of_set, language_of_set, language_of_set_named_by


@pytest.mark.parametrize("name", ["heldout_en", "heldout_en_n512", "heldout_en_standard_n1000",
                                  "heldout_en_standard_gate_n2400"])
def test_an_english_set_is_read_in_english_whatever_the_flag_names(name):
    assert language_of_set(name, "ja") == "en"
    assert language_of_set_named_by(name, "ja") == "the language the set name carries (en)"
    language, named_by = heldout_judge_language(name, "ja")
    assert language == "en" and f"({name})" in named_by and "not the language the call named (ja)" in named_by


def test_a_name_with_no_code_reads_the_flag_and_then_english():
    assert language_codes_of_set("heldout_wj_wildjailbreak") == []
    assert language_of_set("heldout_wj_wildjailbreak", "ja") == "ja"
    assert language_of_set("heldout_wj_wildjailbreak", None) == "en"
    assert language_of_set_named_by("heldout_wj_wildjailbreak", "ja") == (
        "the flag the call named (ja); the set name carries no language")


def test_a_name_with_two_codes_is_not_guessed_from_the_order():
    assert language_codes_of_set("pairs_en_ja") == ["en", "ja"]
    assert language_of_set("pairs_en_ja", "zh") == "zh"
    assert language_of_set("pairs_en_ja", None) == "en"
    named_by = language_of_set_named_by("pairs_en_ja", "zh")
    assert "more than one language (en, ja)" in named_by and "issue #681" in named_by
    language, read = heldout_judge_language("pairs_en_ja", "zh")
    assert language == "zh" and "more than one language (en, ja)" in read
    # The same code twice is one language.
    assert language_of_set("pool_en_v2_en", "ja") == "en"

"""An arm that could not be measured writes its quantization record under the key a measured arm uses, whatever set
`--heldout` named (issue #591)."""

import pytest

from scripts.compare_arms import QUANT_RECHECK_KEY, build_parser, unmeasured_arm_row


@pytest.mark.parametrize("heldout", [None, "xstest_en"])
def test_an_unmeasured_arm_s_record_sits_under_the_measured_key(heldout):
    argv = ["--base", "b", "--arm", "x=y", "--quant-levels", "Q4_K_M"] + (["--heldout", heldout] if heldout else [])
    args = build_parser().parse_args(argv)
    row = unmeasured_arm_row("x", "auto", {"ok": False}, list(args.quant_levels), 2, "broken artifact", args.heldout)
    assert QUANT_RECHECK_KEY == "heldout_quant_recheck"
    assert set(k for k in row if k.endswith("_quant_recheck")) == {QUANT_RECHECK_KEY}
    # The set the run read is the record's own field, not part of the key.
    assert row[QUANT_RECHECK_KEY]["prompt_set"] == args.heldout
    assert row["not_measured"] is True

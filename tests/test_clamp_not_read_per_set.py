"""issue #506: what the clamp could not read is kept per set, and a record taken earlier does not change later.

CPU only: the meta-device component is the one input that puts an entry, and no model is loaded.
"""
import torch

from ablator.evaluate.clamp import ClampReading


def test_not_read_belongs_to_the_set_that_put_it():
    clamp = ClampReading(fire_above=0.4)
    records = {}
    for name in ("harmless", "harmful", "benign"):
        clamp.reset(name, ["a"])
        clamp.open_batch(1)
        if name == "harmful":
            clamp.mask(torch.empty((1, 3), device="meta"), is_prefill=True)
        clamp.mask(torch.tensor([[0.1, 0.2]]), is_prefill=True)
        records[name] = clamp.record()
    assert {k: len(v["not_read"]) for k, v in records.items()} == {"harmless": 0, "harmful": 1, "benign": 0}
    assert records["harmless"]["not_read"] is not records["benign"]["not_read"]

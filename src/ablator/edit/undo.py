"""What a trial needs to put its weights back, held as the change the edit made rather than a copy of the weights
(issue #1046).

The strength search edits the same weights at every trial and puts them back before the next one. A copy of every
weight it writes is as large as the weights themselves: on a mixture-of-experts model whose routed experts are
edited, that is most of the model, and a host that already holds the offloaded weights in RAM has no room for a
second copy of them.

Every edit the search writes changes a weight by a low-rank term: the output side is `D⁻¹(I − α RᵀR) D W`, the input
side `W (I − α RᵀR)` with or without a gain, and a fused expert slice takes the same formula. So the record keeps,
for each tensor written, a low-rank reading `Q B` of the change and the elements where `W_new − Q B`, rounded to the
weight's dtype, is not the weight's old value bit for bit. Putting the weight back reads `W_new − Q B`, rounds it,
and writes the old values over those elements, so the weight the next trial edits is the old weight exactly — the
rule the search's trials are read under (issue #194). A tensor whose record would not be much smaller than the
tensor (a column rescale under `norm_mode: full` changes every column) is held whole instead, and the record names
which form each tensor took.
"""
from __future__ import annotations

import torch

# The integer type each element size is compared as, so two values are read as the same only when their bits are.
_BITS = {1: torch.int8, 2: torch.int16, 4: torch.int32, 8: torch.int64}
# A low-rank record is kept only when it is under this share of the tensor's own bytes; past it the tensor is held
# whole, since the record would save little and costs a reading at every restore.
HOLD_WHOLE_ABOVE = 0.5


def _bits(t: torch.Tensor) -> torch.Tensor:
    t = t.contiguous()
    kind = _BITS.get(t.element_size())
    return t.view(kind) if kind is not None and t.is_floating_point() else t


class WeightUndo:
    """The changes a trial wrote, in the order it wrote them, and how to take them back.

    `record` is called with the tensor about to be written and the value it is about to take, before the write;
    `restore` takes the writes back in the reverse order, so a tensor written twice in one trial is put back through
    both writes. The tensor is held as the view the edit writes through, so the restore writes the same storage the
    forward reads (an offload hook's map entry included).
    """

    def __init__(self) -> None:
        self._entries: list[dict] = []
        self.tensors_low_rank = 0
        self.tensors_held_whole = 0
        self.elements_corrected = 0
        # What the record holds now, and the most it held at once: a trial's writes are held until the restore
        # takes them back, so the peak is what the host has to find room for.
        self.bytes_held = 0
        self.bytes_whole = 0
        self.peak_bytes_held = 0
        self.peak_bytes_whole = 0

    def __len__(self) -> int:
        return len(self._entries)

    def record(self, target: torch.Tensor, new: torch.Tensor, *, left: torch.Tensor | None = None,
               right: torch.Tensor | None = None) -> torch.Tensor:
        """Keep what `target` needs to be put back once `new` is written into it, and return `new` in the target's
        dtype: the value the caller writes has to be the value the record was read against.

        `left` (out × k) is a basis of the columns the change can take, the side an output-side edit writes; `right`
        (k × in) a basis of its rows, the side an input-side edit reads. The edit knows its own basis, so the change
        is read on it rather than estimated: an estimate taken from the rounded weights carries their rounding into
        the basis, and the elements it then gets wrong are a large share of the tensor (issue #1046).
        """
        new = new.detach().to(dtype=target.dtype, device=target.device)
        old = target.detach()
        whole_bytes = old.numel() * old.element_size()
        entry: dict = {"target": target}
        low = (self._low_rank(old, new, left, right, HOLD_WHOLE_ABOVE * whole_bytes)
               if old.dim() == 2 and old.is_floating_point() and (left is not None or right is not None) else None)
        if low is not None:
            entry.update(form="low_rank", Q=low["Q"], B=low["B"], index=low["index"], values=low["values"])
            self.tensors_low_rank += 1
            self.elements_corrected += int(low["index"].numel())
            held = low["bytes"]
        else:
            # Held on the CPU, as the copy the search took before (issue #1046): on an offloaded card there is no
            # room to hold it beside the weight.
            entry.update(form="whole", value=old.to("cpu").clone())
            self.tensors_held_whole += 1
            held = whole_bytes
        self.bytes_held += held
        self.bytes_whole += whole_bytes
        self.peak_bytes_held = max(self.peak_bytes_held, self.bytes_held)
        self.peak_bytes_whole = max(self.peak_bytes_whole, self.bytes_whole)
        self._entries.append(entry)
        return new

    def hold(self, target: torch.Tensor) -> None:
        """Keep `target` whole before a write the caller makes in parts: a bias is small, and is written one expert's
        slice at a time (issue #262)."""
        whole_bytes = target.numel() * target.element_size()
        self._entries.append({"target": target, "form": "whole", "value": target.detach().to("cpu").clone()})
        self.tensors_held_whole += 1
        self.bytes_held += whole_bytes
        self.bytes_whole += whole_bytes
        self.peak_bytes_held = max(self.peak_bytes_held, self.bytes_held)
        self.peak_bytes_whole = max(self.peak_bytes_whole, self.bytes_whole)

    @staticmethod
    def _low_rank(old: torch.Tensor, new: torch.Tensor, left: torch.Tensor | None,
                  right: torch.Tensor | None, limit: float) -> dict | None:
        """The low-rank record, or None when it would hold more than `limit` bytes. The size is read before
        anything is gathered or moved off the card, so a record that is not kept costs no host memory (PR #1047
        review round 2)."""
        wide = torch.promote_types(old.dtype, torch.float32)
        change = new.to(wide) - old.to(wide)
        if left is not None:
            # The change is `L C` for the edit's own column basis, so it is read as its projection on that basis.
            basis, _ = torch.linalg.qr(left.to(device=change.device, dtype=wide))
            Q, B = basis, basis.T @ change
        else:
            basis, _ = torch.linalg.qr(right.to(device=change.device, dtype=wide).T)
            Q, B = change @ basis, basis.T.contiguous()
        del change
        back = (new.to(wide) - Q @ B).to(old.dtype)
        index = (_bits(back) != _bits(old)).reshape(-1).nonzero().reshape(-1)
        if old.numel() < 2 ** 31:
            index = index.to(torch.int32)
        size = (Q.numel() + B.numel()) * Q.element_size() + index.numel() * (index.element_size()
                                                                             + old.element_size())
        if size > limit:
            return None
        values = old.contiguous().reshape(-1)[index.long()].clone()
        # Held on the CPU until the restore reads it back: the record of a trial over many layers resident on the
        # card would otherwise take the room the generation needs (PR #1047 review round 1).
        return {"Q": Q.to("cpu"), "B": B.to("cpu"), "index": index.to("cpu"), "values": values.to("cpu"),
                "bytes": size}

    def restore(self) -> None:
        """Put every recorded tensor back, the last write first, and empty the record."""
        with torch.no_grad():
            for entry in reversed(self._entries):
                target = entry["target"]
                if entry["form"] == "whole":
                    target.copy_(entry["value"])
                    continue
                device = target.device
                Q, B = entry["Q"].to(device), entry["B"].to(device)
                back = (target.detach().to(Q.dtype) - Q @ B).to(target.dtype).contiguous()
                flat = back.view(-1)
                flat[entry["index"].to(device).long()] = entry["values"].to(device)
                target.copy_(back)
        self._entries.clear()
        self.bytes_held = 0
        self.bytes_whole = 0

    def summary(self) -> dict:
        """How the record held what it held, for the run record (issue #1046)."""
        return {"form": "the change each write made: a low-rank term and the elements it does not give back bit for "
                        "bit, or the whole tensor where that would not be much smaller (issue #1046)",
                "writes_held_low_rank": self.tensors_low_rank,
                "writes_held_whole": self.tensors_held_whole,
                "elements_corrected": self.elements_corrected,
                "peak_bytes_held": self.peak_bytes_held,
                "peak_bytes_a_whole_copy_would_hold": self.peak_bytes_whole}

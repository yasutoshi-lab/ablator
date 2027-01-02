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
rule the search's trials are read under (issue #194).

Almost every such element's old value is a neighbour of the rounded one, one step of the dtype above or below. So
the record can hold one bit per element, set where the old value is a neighbour, and one bit per element so set for
the side, and hold the position and value only of the few elements one step does not give back. The side is held
rather than read from the residual the rounding dropped: on Qwen/Qwen3.6-35B-A3B at rank 4 that residual named the
wrong side for about one corrected element in four. The bits cost an eighth of a byte per element whatever the rank,
where a position and a value cost six bytes per element corrected; at rank 4 about one element in thirteen needs
correcting, and the sparse record of every attention and routed-expert weight was 4.4 GB at a strength of 1 and
about 4.9 GB at 1.5 (issue #1048). Each tensor takes the smaller form. A tensor whose record would not be much smaller than the
tensor (a column rescale under `norm_mode: full` changes every column) is held whole instead, and the record names
which form each tensor took.
"""
from __future__ import annotations

import weakref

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


def _neighbour(x: torch.Tensor, toward: torch.Tensor) -> torch.Tensor:
    """The value next to each element of `x` in its own dtype, on the side `toward` is signed (issue #1048).

    The step is taken on the bits: read as a signed integer, a positive float grows with its value and a negative
    one shrinks, so one step up is `+1` on a positive value and `−1` on a negative one. The two zeros step to the
    smallest value of the sign they step towards. An element whose `toward` is zero is left as it is.
    """
    kind = _BITS[x.element_size()]
    wide = torch.int64 if x.element_size() >= 4 else torch.int32
    b = x.contiguous().view(kind).to(wide)
    up = toward > 0
    down = toward < 0
    sign = torch.where(b >= 0, 1, -1)
    stepped = b + torch.where(up, sign, torch.where(down, -sign, 0))
    # The bits of +0 are 0 and of −0 the type's minimum; a step away from either lands on the smallest subnormal of
    # the side stepped towards, which the integer step above does not reach from −0 going up or +0 going down.
    lowest = torch.iinfo(kind).min
    stepped = torch.where((b == 0) & down, lowest + 1, stepped)
    stepped = torch.where((b == lowest) & up, 1, stepped)
    return stepped.to(kind).view(x.dtype).reshape(x.shape)


_SHIFTS = torch.arange(8, dtype=torch.uint8)


def _pack(mask: torch.Tensor) -> torch.Tensor:
    """A flat boolean mask as one bit per element, eight to a byte."""
    flat = mask.reshape(-1).to(torch.uint8)
    pad = (-flat.numel()) % 8
    if pad:
        flat = torch.cat([flat, flat.new_zeros(pad)])
    return (flat.view(-1, 8) << _SHIFTS.to(flat.device)).sum(dim=1, dtype=torch.uint8)


# The elements of a weight read at once while the record is made or read back (PR #1053 review round 1).
BLOCK_ELEMENTS = 1 << 22


def _row_blocks(t: torch.Tensor) -> list[tuple[int, int]]:
    """The blocks of rows a 2-D weight is read in: a multiple of eight rows each, so every block but the last
    holds a whole number of bytes of bits, and the same blocks for the same shape at the record and the restore."""
    rows, cols = t.shape
    step = max(8, (BLOCK_ELEMENTS // max(cols, 1)) // 8 * 8)
    return [(a, min(a + step, rows)) for a in range(0, rows, step)]


def _unpack(packed: torch.Tensor, count: int) -> torch.Tensor:
    return ((packed.unsqueeze(1) >> _SHIFTS.to(packed.device)) & 1).reshape(-1)[:count].bool()


_ACTIVE_UNDOS: weakref.WeakSet[WeightUndo] = weakref.WeakSet()


def rebind_undo_storage(old_tensor: torch.Tensor, new_tensor: torch.Tensor) -> int:
    """Rebind live `WeightUndo` targets whose storage lies within `old_tensor` onto `new_tensor` (issue #1506).

    Called when an offloaded weight's backing buffer is replaced with a newly allocated copy (e.g., when
    `pin_offloaded_experts` aligns or re-pins a previously edited overlay/RAM tensor), so any active `WeightUndo`
    continues restoring into the live storage used by subsequent forwards.
    """
    if not _ACTIVE_UNDOS:
        return 0
    if (
        old_tensor.device != new_tensor.device
        or old_tensor.device.type == "meta"
        or old_tensor.dtype != new_tensor.dtype
        or old_tensor.shape != new_tensor.shape
        or old_tensor.stride() != new_tensor.stride()
        or not old_tensor.is_contiguous()
        or not new_tensor.is_contiguous()
    ):
        return 0
    old_numel = int(old_tensor.numel())
    if old_numel == 0:
        return 0
    old_storage_ptr = int(old_tensor.untyped_storage().data_ptr())
    new_storage_ptr = int(new_tensor.untyped_storage().data_ptr())
    old_start = int(old_tensor.storage_offset())
    new_start = int(new_tensor.storage_offset())
    if old_storage_ptr == 0 or new_storage_ptr == 0:
        return 0
    if old_storage_ptr == new_storage_ptr and old_start == new_start:
        return 0
    old_end = old_start + old_numel
    old_device = old_tensor.device
    old_dtype = old_tensor.dtype
    new_base = new_tensor.detach()
    rebound = 0
    for undo in list(_ACTIVE_UNDOS):
        for entry in undo._entries:
            target = entry.get("target")
            if not isinstance(target, torch.Tensor):
                continue
            if target.device != old_device or target.dtype != old_dtype:
                continue
            if int(target.untyped_storage().data_ptr()) != old_storage_ptr:
                continue
            t_start = int(target.storage_offset())
            if t_start < old_start:
                continue
            t_numel = int(target.numel())
            if t_numel == 0:
                if t_start > old_end:
                    continue
            else:
                t_stride = target.stride()
                if any(st < 0 for st in t_stride):
                    continue
                t_last = t_start + sum((sz - 1) * st for sz, st in zip(target.size(), t_stride))
                if t_last >= old_end:
                    continue
            rel_offset = t_start - old_start
            entry["target"] = new_base.as_strided(target.size(), target.stride(), new_start + rel_offset)
            rebound += 1
    return rebound


class WeightUndo:
    """The changes a trial wrote, in the order it wrote them, and how to take them back.

    `record` is called with the tensor about to be written and the value it is about to take, before the write;
    `restore` takes the writes back in the reverse order, so a tensor written twice in one trial is put back through
    both writes. The tensor is held as the view the edit writes through, so the restore writes the same storage the
    forward reads (an offload hook's map entry included).
    """

    def __init__(self, *, keep_factors: bool = False, model=None) -> None:
        self._entries: list[dict] = []
        # A write held whole for the restore keeps its low-rank factors too only when a reader hands the change on
        # as an adapter (issue #1058, PR #1061 review round 1): the factors cost memory a search without one does
        # not spend.
        self.keep_factors = bool(keep_factors)
        self._model = model
        self._post_restore: list[tuple[Any, Any]] = []
        self.tensors_low_rank = 0
        self.tensors_held_whole = 0
        self.elements_corrected = 0
        # Of the elements corrected, those the bits give back and those held by position and value (issue #1048).
        self.tensors_held_as_bits = 0
        self.elements_corrected_by_bit = 0
        self.elements_held_by_position = 0
        # What the record holds now, and the most it held at once: a trial's writes are held until the restore
        # takes them back, so the peak is what the host has to find room for.
        self.bytes_held = 0
        self.bytes_whole = 0
        self.peak_bytes_held = 0
        self.peak_bytes_whole = 0
        self._last_qr: tuple[tuple, torch.Tensor, torch.Tensor] | None = None
        _ACTIVE_UNDOS.add(self)

    def add_post_restore(self, callback, *, key: Any = None) -> None:
        """Register a callback to run after `restore()` writes weights back (e.g. syncing hot-expert GPU pools,
        issue #1112). Duplicate `key` values are ignored."""
        if key is not None and any(existing_key == key for existing_key, _ in self._post_restore):
            return
        self._post_restore.append((key, callback))

    def __len__(self) -> int:
        return len(self._entries)

    def record(self, target: torch.Tensor, new: torch.Tensor, *, left: torch.Tensor | None = None,
               right: torch.Tensor | None = None, name: str | None = None,
               layout: str = "out_in") -> torch.Tensor:
        """Keep what `target` needs to be put back once `new` is written into it, and return `new` in the target's
        dtype: the value the caller writes has to be the value the record was read against.

        `left` (out × k) is a basis of the columns the change can take, the side an output-side edit writes; `right`
        (k × in) a basis of its rows, the side an input-side edit reads. The edit knows its own basis, so the change
        is read on it rather than estimated: an estimate taken from the rounded weights carries their rounding into
        the basis, and the elements it then gets wrong are a large share of the tensor (issue #1046).

        `name` and `layout` say which weight the change is and how it is stored: `out_in` (rows are the output, as
        `nn.Linear` holds it) or `in_out` (a fused expert stored output-last). They let the change be read back as an
        adapter a generation server applies (issue #1058); the restore does not read them.
        """
        if layout not in ("out_in", "in_out"):
            raise ValueError(f"layout {layout!r}: give `out_in` or `in_out` (issue #1058)")
        new = new.detach().to(dtype=target.dtype, device=target.device)
        old = target.detach()
        whole_bytes = old.numel() * old.element_size()
        entry: dict = {"target": target, "name": name, "layout": layout}
        low = (self._low_rank(old, new, left, right, HOLD_WHOLE_ABOVE * whole_bytes)
               if old.dim() == 2 and old.is_floating_point() and (left is not None or right is not None) else None)
        if low is not None:
            entry.update(form="low_rank", Q=low["Q"], B=low["B"], bits=low["bits"], index=low["index"],
                         values=low["values"])
            self.tensors_low_rank += 1
            self.tensors_held_as_bits += low["bits"] is not None
            self.elements_corrected += low["corrected"]
            self.elements_corrected_by_bit += low["corrected"] - int(low["index"].numel())
            self.elements_held_by_position += int(low["index"].numel())
            held = low["bytes"]
        else:
            # Held on the CPU, as the copy the search took before (issue #1046): on an offloaded card there is no
            # room to hold it beside the weight.
            entry.update(form="whole", value=old.to("cpu").clone())
            self.tensors_held_whole += 1
            held = whole_bytes
            if (self.keep_factors and old.dim() == 2 and old.is_floating_point()
                    and (left is not None or right is not None)):
                # The restore reads the whole copy, but the change is still the edit's low-rank one: its factors are
                # kept for a reader that hands the change on as an adapter (issue #1058), and counted as held.
                factors = self._factors(old, new, left, right)
                entry.update(factors=factors)
                held += sum(t.numel() * t.element_size() for t in factors)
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
        self._entries.append({"target": target, "form": "whole", "value": target.detach().to("cpu").clone(),
                              "name": None, "layout": None})
        self.tensors_held_whole += 1
        self.bytes_held += whole_bytes
        self.bytes_whole += whole_bytes
        self.peak_bytes_held = max(self.peak_bytes_held, self.bytes_held)
        self.peak_bytes_whole = max(self.peak_bytes_whole, self.bytes_whole)

    def _qr_basis(self, tensor: torch.Tensor, *, transpose: bool, device: torch.device,
                  dtype: torch.dtype) -> torch.Tensor:
        """Orthonormal column basis of `tensor` (or `tensor.T`), caching the single most recent CPU basis across
        consecutive slices that share the same storage (e.g., offloaded experts in one MoE layer, issue #1067).

        Only CPU bases are cached (and at most one entry) so accelerator memory is never retained across layers
        (PR #1090 review round 2).
        """
        if device.type != "cpu" or tensor.is_inference():
            src = tensor.to(device=device, dtype=dtype)
            if transpose:
                src = src.T
            basis, _ = torch.linalg.qr(src)
            return basis
        try:
            version = int(tensor._version)
        except RuntimeError:
            src = tensor.to(device=device, dtype=dtype)
            if transpose:
                src = src.T
            basis, _ = torch.linalg.qr(src)
            return basis
        key = (tensor.untyped_storage().data_ptr(), int(tensor.storage_offset()), tuple(tensor.shape),
               tuple(tensor.stride()), tensor.dtype, version, bool(transpose), str(device), dtype)
        if self._last_qr is not None and self._last_qr[0] == key:
            return self._last_qr[2]
        src = tensor.to(device=device, dtype=dtype)
        if transpose:
            src = src.T
        basis, _ = torch.linalg.qr(src)
        # Hold `tensor` alongside `basis` so its storage address cannot be reused while it is the active entry.
        self._last_qr = (key, tensor, basis)
        return basis

    def _factors(self, old: torch.Tensor, new: torch.Tensor, left: torch.Tensor | None,
                 right: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor]:
        """`(Q, B)` with `new − old ≈ Q @ B` on the edit's own basis, on the CPU, read one block of rows at a time as
        `_low_rank` reads them (issue #1058)."""
        wide = torch.promote_types(old.dtype, torch.float32)
        device = old.device
        blocks = _row_blocks(old)
        if left is not None:
            Q = self._qr_basis(left, transpose=False, device=device, dtype=wide)
            B = torch.zeros(Q.shape[1], old.shape[1], device=device, dtype=wide)
            for a, b in blocks:
                B += Q[a:b].T @ (new[a:b].to(wide) - old[a:b].to(wide))
        else:
            basis = self._qr_basis(right, transpose=True, device=device, dtype=wide)
            Q = torch.cat([(new[a:b].to(wide) - old[a:b].to(wide)) @ basis for a, b in blocks])
            B = basis.T.contiguous()
        return Q.to("cpu"), B.to("cpu")

    def _low_rank(self, old: torch.Tensor, new: torch.Tensor, left: torch.Tensor | None,
                  right: torch.Tensor | None, limit: float) -> dict | None:
        """The low-rank record, or None when it would hold more than `limit` bytes. The size is read before
        anything is moved off the card, so a record that is not kept costs no host memory (PR #1047 review round 2).

        Everything as large as the weight is read one block of rows at a time, so the memory this takes beyond the
        record is a block's, not a multiple of the weight's (PR #1053 review round 1). The restore reads the same
        blocks, so `W_new − Q B` is the same product there as here.
        """
        wide = torch.promote_types(old.dtype, torch.float32)
        device = old.device
        blocks = _row_blocks(old)
        if left is not None:
            # The change is `L C` for the edit's own column basis, so it is read as its projection on that basis.
            basis = self._qr_basis(left, transpose=False, device=device, dtype=wide)
            Q = basis
            B = torch.zeros(basis.shape[1], old.shape[1], device=device, dtype=wide)
            for a, b in blocks:
                B += basis[a:b].T @ (new[a:b].to(wide) - old[a:b].to(wide))
        else:
            basis = self._qr_basis(right, transpose=True, device=device, dtype=wide)
            Q = torch.cat([(new[a:b].to(wide) - old[a:b].to(wide)) @ basis for a, b in blocks])
            B = basis.T.contiguous()
        up_one = torch.ones((), device=device)

        def read(a: int, b: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            # The elements of the block `W_new − Q B` does not give back, those one step does, and the side of each.
            # Only the mismatched elements need `_neighbour` (issue #1067).
            rounded = (new[a:b].to(wide) - Q[a:b] @ B).to(old.dtype).reshape(-1)
            was = _bits(old[a:b]).reshape(-1)
            wrong = _bits(rounded) != was
            step = torch.zeros_like(wrong)
            up = torch.zeros_like(wrong)
            if wrong.any():
                bad_idx = wrong.nonzero().reshape(-1)
                bad_rounded = rounded[bad_idx]
                bad_was = was[bad_idx]
                bad_up = _bits(_neighbour(bad_rounded, up_one)) == bad_was
                bad_step = bad_up | (_bits(_neighbour(bad_rounded, -up_one)) == bad_was)
                up[bad_idx] = bad_up
                step[bad_idx] = bad_step
            return wrong, step, up

        # Counted first, so nothing as large as the corrections is held before the form is chosen (PR #1053 review
        # round 2); when the whole tensor fits in a single block (e.g. a MoE expert slice), reuse the first pass
        # instead of recomputing `Q @ B` and `_neighbour` a second time (issue #1067).
        corrected = stepped = 0
        sides_bytes = 0
        single_block_read = None
        for a, b in blocks:
            wrong, step, up = read(a, b)
            if len(blocks) == 1:
                single_block_read = (wrong, step, up)
            corrected += int(wrong.sum())
            count = int(step.sum())
            stepped += count
            sides_bytes += (count + 7) // 8
        position = 4 if old.numel() < 2 ** 31 else 8
        each = position + old.element_size()
        base = (Q.numel() + B.numel()) * Q.element_size()
        sparse_size = base + corrected * each
        bits_size = base + (old.numel() + 7) // 8 + sides_bytes + (corrected - stepped) * each
        use_bits = bits_size < sparse_size
        size = min(sparse_size, bits_size)
        if size > limit:
            return None
        packed, sides, side_counts, index, values = [], [], [], [], []
        for a, b in blocks:
            wrong, step, up = single_block_read if single_block_read is not None else read(a, b)
            rest = wrong & ~step if use_bits else wrong
            at = rest.nonzero().reshape(-1)
            values.append(old[a:b].reshape(-1)[at].to("cpu"))
            at = at + a * old.shape[1]
            index.append((at.to(torch.int32) if position == 4 else at).to("cpu"))
            if use_bits:
                # The side of each stepped element, in the order the elements sit in the block, packed per block.
                packed.append(_pack(step).to("cpu"))
                sides.append(_pack(up[step]).to("cpu"))
                side_counts.append(int(step.sum()))
        index = torch.cat(index)
        values = torch.cat(values)
        # Every block but the last holds a multiple of eight elements, so the blocks' bytes put end to end are the
        # tensor's bits; the sides are packed per block, and the count of each block says where the next begins.
        bits = (torch.cat(packed), torch.cat(sides), side_counts) if use_bits else None
        # Held on the CPU until the restore reads it back: the record of a trial over many layers resident on the
        # card would otherwise take the room the generation needs (PR #1047 review round 1).
        return {"Q": Q.to("cpu"), "B": B.to("cpu"), "bits": bits, "index": index, "values": values,
                "corrected": corrected, "bytes": size}

    def changes(self) -> list[dict]:
        """The writes the record holds now, in the order they were made, as the adapter reads them (issue #1058).

        A low-rank write is handed as its factors, `change = Q @ B` in the stored layout; so is a write held whole for
        the restore whose edit named its basis. A write with no basis (a bias held whole) has no factors: it is handed
        with `Q` and `B` as None, and the caller has to refuse to read it as an adapter.
        """
        out = []
        for entry in self._entries:
            if entry["form"] == "low_rank":
                out.append({"name": entry.get("name"), "layout": entry.get("layout"), "Q": entry["Q"],
                            "B": entry["B"], "form": "low_rank"})
            elif entry.get("factors") is not None:
                # Held whole for the restore, but written by a low-rank edit whose factors were kept (issue #1058).
                Q, B = entry["factors"]
                out.append({"name": entry.get("name"), "layout": entry.get("layout"), "Q": Q, "B": B,
                            "form": "low_rank"})
            else:
                out.append({"name": entry.get("name"), "layout": entry.get("layout"), "Q": None, "B": None,
                            "form": "whole"})
        return out

    def restore(self) -> None:
        """Put every recorded tensor back, the last write first, and empty the record."""
        try:
            with torch.no_grad():
                for entry in reversed(self._entries):
                    target = entry["target"]
                    if entry["form"] == "whole":
                        target.copy_(entry["value"])
                        continue
                    device = target.device
                    Q, B = entry["Q"].to(device), entry["B"].to(device)
                    index = entry["index"].to(device).long()
                    values = entry["values"].to(device)
                    if entry["bits"] is not None:
                        stepped, sides, side_counts = entry["bits"]
                        stepped, sides = stepped.to(device), sides.to(device)
                    side_at = 0
                    cols = target.shape[1]
                    for block, (a, b) in enumerate(_row_blocks(target)):
                        back = (target[a:b].detach().to(Q.dtype) - Q[a:b] @ B).to(target.dtype).reshape(-1)
                        if entry["bits"] is not None:
                            # The blocks hold a multiple of eight elements up to the last, so each starts on a byte.
                            where = _unpack(stepped[a * cols // 8:(b * cols + 7) // 8], back.numel()).nonzero()
                            where = where.reshape(-1)
                            count = side_counts[block]
                            toward = _unpack(sides[side_at:side_at + (count + 7) // 8], count).to(torch.int8) * 2 - 1
                            side_at += (count + 7) // 8
                            back[where] = _neighbour(back[where], toward)
                        # The positions are held in order, so the block's run of them is found by bisection.
                        lo, hi = (int(i) for i in torch.searchsorted(
                            index, torch.tensor([a * cols, b * cols], device=device)))
                        back[index[lo:hi] - a * cols] = values[lo:hi]
                        target[a:b].copy_(back.view(b - a, cols))
            self._entries.clear()
            self._last_qr = None
            self.bytes_held = 0
            self.bytes_whole = 0
        finally:
            callbacks = list(self._post_restore)
            self._post_restore.clear()
            seen_keys = set()
            for key, cb in callbacks:
                if key is not None:
                    seen_keys.add(key)
                cb()
            if self._model is not None and ("hot_experts", id(self._model)) not in seen_keys:
                from ..expert_offload import sync_hot_experts

                sync_hot_experts(self._model)

    def summary(self) -> dict:
        """How the record held what it held, for the run record (issue #1046)."""
        return {"form": "the change each write made: a low-rank term and the elements it does not give back bit for "
                        "bit, or the whole tensor where that would not be much smaller (issue #1046); the elements "
                        "are held as one bit each where that is smaller, set where the old value is one step of the "
                        "dtype away, with one bit more for the side of each, and the rest by position and value "
                        "(issue #1048)",
                "writes_held_low_rank": self.tensors_low_rank,
                "writes_held_as_bits": self.tensors_held_as_bits,
                "writes_held_whole": self.tensors_held_whole,
                "elements_corrected": self.elements_corrected,
                "elements_corrected_by_bit": self.elements_corrected_by_bit,
                "elements_held_by_position": self.elements_held_by_position,
                "peak_bytes_held": self.peak_bytes_held,
                "peak_bytes_a_whole_copy_would_hold": self.peak_bytes_whole}

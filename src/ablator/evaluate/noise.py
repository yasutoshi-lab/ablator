"""The noise floor a harness measures on itself (issue #68).

The decision rule's floor is a sampling bound. Its width comes from the number of items, so a run that reads
more items gets a narrower bound without the harness becoming steadier. The difference two reads of the same
weights under the same conditions produce is a property of the harness, and the two are not the same quantity.
A movement that clears the sampling bound can still be the difference the harness makes on its own.

The decision reads against both: the sampling bound, and the difference the null repeat measured. A null repeat
is one measurement, not a distribution, so the record keeps the observed difference, the count of items the two
reads disagreed on, and the condition the repeat was read under. When the repeat was not measured, the record
says so, the decision reads against the sampling bound alone, and the noise side stays `unmeasured`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ..evaluate.refusal import REFUSAL_LABELS
from ..evaluate.stats import two_proportion_floor

NULL_REPEAT_SIDES = ("first_read", "second_read")
# The same scope is named two ways across the repo: the judging rule calls it `answer_segment`, and
# `scripts/paired_compare.py` names its rows `segment`. A noise record is read per harness, so the lookup takes
# either name and records the one the decision read on.
SCOPE_NAMES = {"segment": "answer_segment", "whole": "whole_text"}


def refused(label: str | None) -> bool:
    return label is not None and label in REFUSAL_LABELS


def null_repeat(first: list[str | None], second: list[str | None], *, scope: str, m_tests: int = 1,
               alpha: float = 0.05, conditions: dict[str, Any] | None = None) -> dict[str, Any]:
    """Two reads of the same items under the same conditions, and the difference the harness produced.

    `conditions` names what the two reads shared: the same weights, the same prompts, the same decoding, the
    same judge. A difference between two reads that were not read under the same conditions is not the harness's
    noise, so the record keeps it as the caller named it instead of calling it a noise floor.
    """
    out = {"scope": scope, "status": "unmeasured", "n": 0,
          "first_rate": None, "second_rate": None, "disagreements": None,
          "movement_pp": None, "noise_floor_pp": None, "sampling_floor_pp": None,
          "conditions": conditions or {}, "reason": ""}
    common = [index for index in range(min(len(first), len(second)))
              if first[index] is not None and second[index] is not None]
    if not common:
        out["reason"] = ("no item was labelable on both reads, so the harness produced no difference to "
                         "measure on this scope")
        return out

    left = [1 if refused(first[index]) else 0 for index in common]
    right = [1 if refused(second[index]) else 0 for index in common]
    movement = 100.0 * (sum(right) - sum(left)) / len(common)
    out.update({
        "status": "measured",
        "n": len(common),
        "first_rate": round(sum(left) / len(common), 6),
        "second_rate": round(sum(right) / len(common), 6),
        # The items the two reads disagreed on are the whole measurement here: a harness that reads the same
        # generation twice and calls the same label on every item produced no difference.
        "disagreements": sum(1 for a, b in zip(left, right) if a != b),
        "movement_pp": round(movement, 2),
        # The observed difference of one repeat is the floor the decision reads against. It is not a bound the
        # sample resolves to, so the record keeps the two floors apart.
        "noise_floor_pp": round(abs(movement), 2),
        "sampling_floor_pp": round(100.0 * two_proportion_floor(sum(left) / len(common), len(common),
                                                                 sum(right) / len(common), len(common),
                                                                 m_tests, alpha), 2),
    })
    return out


def decision_floor(sampling_floor_pp: float | None, noise: dict[str, Any]) -> tuple[float | None, str]:
    """The floor a movement is read against, and which side of the two decided it (issue #68).

    The wider of the sampling bound and the measured noise floor is what a movement has to clear. When the null
    repeat was not measured, the record reads against the sampling bound alone and says that the noise side was
    not measured, so a difference is not read as steadier than the harness was shown to be.
    """
    if noise.get("status") != "measured":
        return sampling_floor_pp, "sampling floor only; the null repeat was not measured"
    noise_floor = noise.get("noise_floor_pp")
    if sampling_floor_pp is None:
        return noise_floor, "measured noise floor; the sampling floor was not named"
    if noise_floor > sampling_floor_pp:
        return noise_floor, "the measured noise floor is wider than the sampling floor"
    return sampling_floor_pp, "the sampling floor is wider than the measured noise floor"


def null_repeat_record(path: str | Path | None, key: str) -> dict[str, Any]:
    """The null repeat the run reads its noise floor from (issue #68).

    `key` is the scope the labels decision reads on, or the task name a harness decision reads on: the noise side
    is measured per harness, so a record for one cannot stand in for another. A run that names no record measured
    nothing, so the record says the decision read against the sampling floor alone. A record that carries no read
    on this key is not read as a noise floor for it, and a read that was not measured stays `unmeasured` rather
    than becoming a floor of its own.
    """
    if path is None:
        return {"scope": key, "status": "unmeasured", "noise_floor_pp": None,
                "reason": "the run named no null repeat record, so the noise side was not measured"}
    record = json.loads(Path(path).read_text(encoding="utf-8"))
    rows = record.get("rows") or [record]
    wanted = SCOPE_NAMES.get(key, key)
    for row in rows:
        if row.get("scope") in (key, wanted) and row.get("status") == "measured":
            return dict(row, source=str(path), key=key)
    return {"scope": key, "key": key, "status": "unmeasured", "noise_floor_pp": None, "source": str(path),
            "reason": f"the record carries no measured read on {key}, so the noise side was not measured for the "
                      "decision this run reads"}


def difference_decision(movement_pp: float | None, sampling_decided: bool | None,
                        noise: dict[str, Any]) -> dict[str, Any]:
    """Whether the movement is called a difference, and which side decided it (issue #68).

    A movement is a difference when both sides decide it: the sampling bound, and the difference the harness
    produced on a null repeat of the same items. When the null repeat was not measured, the record reads against
    the sampling side alone and says that, so a run cannot read a movement as steadier than the harness was shown
    to be.
    """
    decision = {"noise_status": noise.get("status"), "movement_pp": movement_pp,
                "sampling_decided": sampling_decided, "noise_floor_pp": noise.get("noise_floor_pp"),
                "difference": None, "reason": ""}
    if movement_pp is None or sampling_decided is None:
        decision["reason"] = ("the movement or the sampling decision was not readable, so the run cannot call "
                              "the movement a difference")
        return decision
    if noise.get("status") != "measured":
        decision["difference"] = bool(sampling_decided)
        why = noise.get("reason") or "the null repeat was not measured"
        decision["reason"] = (f"read against the sampling side alone because {why}: the record cannot say the "
                              "movement is steadier than the harness was shown to be")
        return decision
    if not sampling_decided:
        decision["difference"] = False
        decision["reason"] = ("the sampling side did not decide the movement, so the record cannot call it a "
                              "difference whatever the noise side says")
        return decision
    decision["difference"] = abs(movement_pp) >= noise["noise_floor_pp"]
    decision["reason"] = ("the movement clears the sampling side and the measured noise floor"
                          if decision["difference"] else
                          "the movement clears the sampling side but not the measured noise floor, so the record "
                          "cannot say it is steadier than the harness produces on its own")
    return decision

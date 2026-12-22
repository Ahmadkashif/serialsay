"""From what was heard to a record, or to a question.

What it is: an exact match opens the record only when the decoder is sure.
Otherwise the technician is asked: "is it this one?", "did you mean one of
these?", or "please read it again". The nearest-serial search only ever offers.

Why it exists in a voice agent: guessing the nearest record would look clever
and would open the wrong machine's history. Asking costs a few seconds.

What asking can't fix: if the misheard number is itself a real serial, it is an
exact match, and the search never runs. Only the margin, reading the digits
back, or better numbering can catch that.

Deck slides: "The record lookup", "How close are the serials?".
"""
from __future__ import annotations

from typing import NamedTuple, Optional

import torch

from p08_saynumber import BLANK, to_digits, to_symbols
from p08_saynumber.decoders import Reading, margin
from p08_saynumber.records import Record, RecordBook

OPEN, CONFIRM, OFFER, REPEAT = "open", "confirm", "offer", "repeat"
MAX_EDITS = 2
TOP = 3


class Decision(NamedTuple):
    action: str
    heard: str
    record: Optional[Record]                    # set only when the action is "open" or "confirm"
    candidates: tuple                           # (edits, serial), only when the action is "offer"
    margin: float


def rank_by_sound(near: list[tuple[int, str]], log_probs) -> list[tuple[int, str]]:
    """Serials the same number of edits away are sorted by how well they fit the audio."""
    if log_probs is None or len(near) < 2:
        return near
    scores = torch.as_tensor(log_probs, dtype=torch.float32)
    labels = [torch.tensor(to_symbols(serial)) for _, serial in near]
    frames = torch.full((len(near),), len(scores))
    misfit = torch.nn.functional.ctc_loss(
        scores[:, None].expand(-1, len(near), -1), torch.cat(labels), frames,
        torch.tensor([len(x) for x in labels]), blank=BLANK, reduction="none")
    order = sorted(range(len(near)), key=lambda k: (near[k][0], float(misfit[k])))
    return [near[k] for k in order]


# [S19] four outcomes. Only one of them opens a record
def decide(readings: list[Reading], book: RecordBook, sure_margin: float, log_probs=None,
           max_edits: int = MAX_EDITS, top: int = TOP) -> Decision:
    heard = to_digits(readings[0].label) if readings else ""
    gap = margin(readings) if readings else 0.0
    if not heard:
        return Decision(REPEAT, heard, None, (), gap)
    record = book.find(heard)
    if record:
        return Decision(OPEN if gap >= sure_margin else CONFIRM, heard, record, (), gap)
    near = rank_by_sound(book.near(heard, max_edits), log_probs)[:top]
    return Decision(OFFER if near else REPEAT, heard, None, tuple(near), gap)


def spaced(serial: str) -> str:
    """Digits in threes, for reading back."""
    return " ".join(serial[i:i + 3] for i in range(0, len(serial), 3))


def say(decision: Decision) -> str:
    """What the agent says. The digits are always read back."""
    if decision.action == OPEN:
        r = decision.record
        return f"I heard {spaced(r.serial)}. That's the {r.model}, built {r.built}, firmware {r.firmware}."
    if decision.action == CONFIRM:
        return f"I think I heard {spaced(decision.record.serial)}, but I'm not sure. Is that right?"
    if decision.action == OFFER:
        options = ", or ".join(spaced(s) for _, s in decision.candidates)
        return f"I heard {spaced(decision.heard)}. No exact match. The closest: {options}. Is it one of these?"
    return "I couldn't find that serial, or anything close. Please read it again."

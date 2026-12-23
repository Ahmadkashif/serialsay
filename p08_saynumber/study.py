"""What happens on 600 support calls: right record, wrong record, or a question.

What it is: takes what the recognizer heard and runs it through the lookup,
against different tables and different margins. The audio never changes, so any
difference comes from the numbering or from the rule.

Why it exists in a voice agent: it answers the maker's question, "how often
would this open the wrong machine?", which no digit error rate can.

Deck slides: "Results", "Sure enough to open", "How close are the serials?".
"""
from __future__ import annotations

from typing import NamedTuple

import numpy as np

from p08_saynumber import SEED
from p08_saynumber.edit import distance
from p08_saynumber.evaluate import CALLS, SETS, SNRS_DB, Heard, _seed, best_of, interval, listen, readings_of
from p08_saynumber.lookup import CONFIRM, OFFER, OPEN, REPEAT, Decision, decide
from p08_saynumber.records import CallList, RecordBook, add_neighbours, plan_calls

HEADLINE_NEIGHBOURS = 1
DENSITIES = (0, 1, 3, 10, 30)
MARGINS = (0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0)
WRONG_OPEN_LIMIT = 0.005        # the margin is the smallest one that keeps wrong records at or under 0.5% of calls


class Desk(NamedTuple):
    """One set of calls, the table behind it, and what was heard."""
    calls: CallList
    book: RecordBook
    heard: list[Heard]
    scores: list


def open_desk(name: str, snr_db: float, phone: bool = True, neighbours: int | None = None,
              model: str = "ctc", workers: int = 1) -> Desk:
    scheme = SETS[name][1]
    calls, filed = plan_calls(scheme, CALLS, _seed(name))
    if scheme == "random":
        filed = add_neighbours(calls, filed, HEADLINE_NEIGHBOURS if neighbours is None else neighbours, SEED)
    heard, scores = listen(model, name, snr_db, phone, workers)
    return Desk(calls, RecordBook(filed), heard, scores)


def answers(desk: Desk, sure_margin: float, by_sound: bool = True) -> list[Decision]:
    return [decide(readings_of(h), desk.book, sure_margin, s if by_sound else None)
            for h, s in zip(desk.heard, desk.scores)]


# [S18] every call ends in exactly one of these
def outcome(said: str, on_file: bool, d: Decision) -> str:
    if d.action == OPEN:
        return "right opened" if d.record.serial == said else "wrong opened"
    if d.action == CONFIRM:
        return "right confirmed" if d.record.serial == said else "wrong put to caller"
    if d.action == OFFER:
        return "right offered" if said in [s for _, s in d.candidates] else "only wrong offered"
    return REPEAT


def count_outcomes(desk: Desk, decisions: list[Decision]) -> dict:
    kinds = [outcome(s, f, d) for s, f, d in zip(*desk.calls, decisions)]
    return {k: kinds.count(k) for k in ("right opened", "right confirmed", "right offered", "only wrong offered",
                                        "wrong put to caller", REPEAT, "wrong opened")}


# [S19] one digit off: does the search bring the right record back?
def recovery(desk: Desk, decisions: list[Decision]) -> dict:
    """Over calls whose serial is on file and was heard with exactly one edit."""
    first = top = hidden = total = 0
    for h, on_file, d in zip(desk.heard, desk.calls.on_file, decisions):
        if not on_file or distance(h.said, best_of(h)) != 1:
            continue
        total += 1
        offered = [s for _, s in d.candidates]
        hidden += d.action in (OPEN, CONFIRM)           # it matched another real serial
        first += offered[:1] == [h.said]
        top += h.said in offered
    return {"one_off": total, "first": first, "top3": top, "hidden": hidden}


def summary(desk: Desk, sure_margin: float) -> dict:
    """Everything the headline table needs, for one noise level."""
    decisions, n = answers(desk, sure_margin), len(desk.heard)
    people = [h.speaker for h in desk.heard]
    share = lambda flags: {"rate": float(np.mean(flags)), "count": int(np.sum(flags)),
                           "range": interval(np.array(flags, float), np.ones(n), people)}
    exact = [h.said == best_of(h) for h in desk.heard]
    wrong = [d.action == OPEN and d.record.serial != h.said for d, h in zip(decisions, desk.heard)]
    hidden = [d.action in (OPEN, CONFIRM) and d.record.serial != h.said for d, h in zip(decisions, desk.heard)]
    asked = [d.action != OPEN for d in decisions]
    strangers = [w for w, there in zip(wrong, desk.calls.on_file) if not there]
    return {"calls": n, "table": len(desk.book), "exact": share(exact), "wrong_opened": share(wrong),
            "hidden": share(hidden), "asked": share(asked), "recovery": recovery(desk, decisions),
            "outcomes": count_outcomes(desk, decisions),
            "not_on_file": {"calls": len(strangers), "wrong_opened": int(sum(strangers))}}


# [S22] the trap: open whatever is nearest, without asking
def open_nearest(desk: Desk) -> dict:
    right = wrong = strangers = 0
    for h, on_file in zip(desk.heard, desk.calls.on_file):
        heard = best_of(h)
        near = desk.book.near(heard, 99)
        opened = near[0][1] if near else None
        right += opened == h.said
        wrong += opened is not None and opened != h.said
        strangers += opened is not None and not on_file
    return {"calls": len(desk.heard), "right": right, "wrong": wrong, "strangers": strangers,
            "not_on_file": desk.calls.on_file.count(False)}


# [S20] a bigger margin asks more often and opens fewer wrong records
def margin_curve(desks: list[Desk], margins=MARGINS) -> list[dict]:
    """Wrong records against questions asked, as the margin grows. Pooled over the desks given."""
    rows = []
    settled = [answers(d, 0.0, by_sound=False) for d in desks]
    calls = sum(len(d.heard) for d in desks)
    exact = [(a.margin, a.record.serial == h.said) for d, group in zip(desks, settled)
             for a, h in zip(group, d.heard) if a.action == OPEN]
    for m in margins:
        opened = [right for gap, right in exact if gap >= m]
        rows.append({"margin": m, "right_opened": sum(opened) / calls, "wrong_opened": opened.count(False) / calls,
                     "confirm": (len(exact) - len(opened)) / calls})
    return rows


def choose_margin(curve: list[dict], limit: float = WRONG_OPEN_LIMIT) -> float:
    """Chosen on validation speakers with serials numbered in runs, the riskiest table."""
    good = [r["margin"] for r in curve if r["wrong_opened"] <= limit]
    return min(good) if good else max(r["margin"] for r in curve)


def phone_desks(name: str, workers: int = 1, neighbours: int | None = None) -> list[Desk]:
    return [open_desk(name, snr, True, neighbours, workers=workers) for snr in SNRS_DB]

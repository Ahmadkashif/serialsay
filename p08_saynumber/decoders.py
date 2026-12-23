"""Turn CTC frame scores into labels: greedy, and prefix beam search.

What it is: greedy takes the best symbol in each frame and collapses the path.
Prefix beam search keeps the best few *labels* and adds up all the paths that
collapse to each one, so many weak paths can beat a single strong path.

Why it exists in a voice agent: greedy is almost free. The beam costs more, but
returns runner-up readings with scores, and the gap between the first two says
how sure the agent should be.

P11 reuses this file, so nothing here knows about digits. `scorer` is the hook
for its language model.

Deck slide: "Greedy and prefix beam".
"""
from __future__ import annotations

import math
from typing import Callable, NamedTuple, Optional

import numpy as np

NEG_INF = float("-inf")
Scorer = Callable[[tuple, int], float]


class Reading(NamedTuple):
    label: tuple
    score: float


def _numpy(log_probs) -> np.ndarray:
    return log_probs.detach().cpu().numpy() if hasattr(log_probs, "detach") else np.asarray(log_probs)


def add_logs(a: float, b: float) -> float:
    """log(exp(a) + exp(b)) without leaving log space."""
    if a < b:
        a, b = b, a
    return a if b == NEG_INF else a + math.log1p(math.exp(b - a))


# [S15] best symbol per frame, merge repeats, drop blanks
def greedy(log_probs, blank: int = 0) -> Reading:
    """log_probs is frames x symbols. The score is that of one path, not of the whole label."""
    scores = _numpy(log_probs)
    path = scores.argmax(1)
    kept = [int(s) for i, s in enumerate(path) if s != blank and (i == 0 or s != path[i - 1])]
    return Reading(tuple(kept), float(scores.max(1).sum()))


# [S15] each prefix keeps two scores: paths ending in a blank, and paths ending in its last symbol
def prefix_beam(log_probs, beam: int = 8, blank: int = 0, scorer: Optional[Scorer] = None,
                prune: float = -12.0) -> list[Reading]:
    """Best labels first. Symbols with a log probability below `prune` are skipped in that frame.

    `scorer(prefix, symbol)` returns a log score added each time a symbol extends a prefix.
    """
    beams = {(): (0.0, NEG_INF)}
    bonus = {(): 0.0}
    for frame in _numpy(log_probs).tolist():
        grown: dict[tuple, tuple[float, float]] = {}

        def add(prefix: tuple, blank_score: float, symbol_score: float) -> None:
            old = grown.get(prefix, (NEG_INF, NEG_INF))
            grown[prefix] = (add_logs(old[0], blank_score), add_logs(old[1], symbol_score))

        alive = [s for s, p in enumerate(frame) if s != blank and p >= prune]
        for prefix, (ends_blank, ends_symbol) in beams.items():
            either = add_logs(ends_blank, ends_symbol)
            add(prefix, either + frame[blank], NEG_INF)
            if prefix:                                     # the last symbol just goes on
                add(prefix, NEG_INF, ends_symbol + frame[prefix[-1]])
            for symbol in alive:
                longer = prefix + (symbol,)
                if longer not in bonus:
                    bonus[longer] = bonus[prefix] + (scorer(prefix, symbol) if scorer else 0.0)
                # a real double needs a blank in between
                source = ends_blank if prefix and prefix[-1] == symbol else either
                add(longer, NEG_INF, source + frame[symbol])
        ranked = sorted(grown, key=lambda p: add_logs(*grown[p]) + bonus[p], reverse=True)
        beams = {p: grown[p] for p in ranked[:beam]}
    readings = [Reading(p, add_logs(*s) + bonus[p]) for p, s in beams.items()]
    return [r for r in readings if r.score > NEG_INF]


def margin(readings: list[Reading]) -> float:
    """How far the best reading is ahead of the next one, in nats. Infinite if there is no other."""
    return readings[0].score - readings[1].score if len(readings) > 1 else float("inf")

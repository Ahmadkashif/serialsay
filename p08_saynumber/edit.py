"""Edit distance and character error rate, with the mistakes lined up.

What it is: the Levenshtein table, a walk back through it to name each mistake,
and CER = (swaps + misses + extras) / digits in the reference.

Credit: the table and the walk back are copied from P5 Numerito
(`p05_seqprob/seq/wer.py`, same owner, MIT), so that this repo runs on its own.

Why it exists in a voice agent: it scores the recognizer, and it finds the
known serials closest to what was heard.

Deck slides: "Results", "The record lookup".
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

HIT, SUB, DEL, INS = "=", "S", "D", "I"


def distance_table(ref: Sequence, hyp: Sequence) -> np.ndarray:
    d = np.zeros((len(ref) + 1, len(hyp) + 1), dtype=int)
    d[:, 0], d[0, :] = np.arange(len(ref) + 1), np.arange(len(hyp) + 1)
    for i, r in enumerate(ref, 1):
        for j, h in enumerate(hyp, 1):
            d[i, j] = min(d[i - 1, j - 1] + (r != h), d[i - 1, j] + 1, d[i, j - 1] + 1)
    return d


def align(ref: Sequence, hyp: Sequence) -> list[tuple[str, object, object]]:
    """Walk back from the corner and name each step."""
    d, i, j, steps = distance_table(ref, hyp), len(ref), len(hyp), []
    while i or j:
        if i and j and d[i, j] == d[i - 1, j - 1] + (ref[i - 1] != hyp[j - 1]):
            steps.append((HIT if ref[i - 1] == hyp[j - 1] else SUB, ref[i - 1], hyp[j - 1]))
            i, j = i - 1, j - 1
        elif i and d[i, j] == d[i - 1, j] + 1:
            steps.append((DEL, ref[i - 1], None))
            i -= 1
        else:
            steps.append((INS, None, hyp[j - 1]))
            j -= 1
    return steps[::-1]


# [S19] the same distance, one row at a time, giving up once it passes `limit`
def distance(a: Sequence, b: Sequence, limit: int | None = None) -> int:
    """Edits from a to b. With a limit, any answer above it just means "too far"."""
    if limit is not None and abs(len(a) - len(b)) > limit:
        return limit + 1
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        previous, row = row, [i]
        for j, y in enumerate(b, 1):
            row.append(min(previous[j - 1] + (x != y), previous[j] + 1, row[-1] + 1))
        if limit is not None and min(row) > limit:
            return limit + 1
    return row[-1]


def cer(refs: Sequence[Sequence], hyps: Sequence[Sequence]) -> float:
    """All edits over all reference symbols. For digits, one symbol is one word, so WER is the same number."""
    return sum(distance(r, h) for r, h in zip(refs, hyps)) / max(1, sum(len(r) for r in refs))


def pretty(ref: Sequence, hyp: Sequence) -> str:
    """Three lines: what was said, what was heard, and the mistakes."""
    steps = align(ref, hyp)
    said = " ".join("-" if r is None else str(r) for _, r, _ in steps)
    heard = " ".join("-" if h is None else str(h) for _, _, h in steps)
    marks = " ".join(" " if kind == HIT else kind for kind, _, _ in steps)
    return f"said   {said}\nheard  {heard}\n       {marks}".rstrip()

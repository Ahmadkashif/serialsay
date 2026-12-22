"""Test calls, scores and intervals.

What it is: builds each test set once from fixed seeds, runs a model over it,
and saves what was heard. CTC frame scores are kept in the cache, so the lookup
can be studied many times without running the network again.

Why it exists in a voice agent: digit errors, whole serials and wrong records
are three different numbers, and only the last two matter to the caller.

Deck slides: "Results", "Longer than it was trained on".
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from typing import NamedTuple

import numpy as np
import torch

from p08_saynumber import BLANK, CACHE_DIR, SEED, cap_threads, to_digits
from p08_saynumber.batches import collate, features
from p08_saynumber.decoders import Reading, greedy, prefix_beam
from p08_saynumber.edit import distance
from p08_saynumber.make_digit_strings import speak
from p08_saynumber.records import plan_calls

SNRS_DB = (20.0, 10.0, 5.0)
CALLS = 600
STRINGS = 300
BEAM = 8
RESAMPLES = 1000
KEEP_READINGS = 5
# set -> (speakers, what is said, how many)
SETS = {
    "serial": ("test", "random", CALLS), "runs": ("test", "runs", CALLS), "runs+check": ("test", "runs+check", CALLS),
    "short": ("test", (3, 6), STRINGS), "long": ("test", (8, 10), STRINGS),
    "fsdd": ("fsdd", (8, 12), STRINGS),
    "val-serial": ("val", "random", CALLS), "val-runs": ("val", "runs", CALLS),
}
BATCH = 20


class Heard(NamedTuple):
    """One test string and what the model made of it."""
    said: str
    speaker: str
    greedy: str
    readings: list              # [digits, score], best first. Empty for the attention model
    stopped: bool = True


def words_for(name: str) -> list[str]:
    _, what, count = SETS[name]
    if isinstance(what, str):
        return plan_calls(what, count, _seed(name))[0].spoken
    rng = np.random.default_rng(_seed(name))
    return ["".join(map(str, rng.integers(0, 10, rng.integers(what[0], what[1] + 1)))) for _ in range(count)]


def _seed(name: str) -> int:
    return SEED + 100 * list(SETS).index(name)


def spoken(name: str, k: int, said: str, snr_db: float, phone: bool):
    """Call k is the same clips and the same noise at every level. Only the loudness of the noise changes."""
    return speak(SETS[name][0], np.random.default_rng([_seed(name), k]), digits=said, snr_db=snr_db, phone=phone)


def key(model: str, name: str, snr_db: float, phone: bool) -> str:
    return f"{model}_{name}_{snr_db:g}dB_{'phone' if phone else 'clean'}"


def _listen(job) -> tuple[list, list]:
    model_name, name, snr_db, phone, chunk = job
    cap_threads(1)
    from p08_saynumber.train import load_model
    model, heard, scores = load_model(model_name), [], []
    for a in range(0, len(chunk), BATCH):
        calls = [(said, spoken(name, k, said, snr_db, phone)) for k, said in chunk[a:a + BATCH]]
        batch = collate([(features(s.audio), [0]) for _, s in calls])
        if model.kind == "attention":
            for (said, s), w in zip(calls, model.write(batch.x, batch.frames)):
                heard.append(Heard(said, str(s.speaker), to_digits(w.symbols), [], w.stopped))
            continue
        with torch.no_grad():
            log_probs, frames = model(batch.x, batch.frames)
        for (said, s), lp, n in zip(calls, log_probs, frames):
            best = prefix_beam(lp[:n], BEAM, BLANK)[:KEEP_READINGS]
            heard.append(Heard(said, str(s.speaker), to_digits(greedy(lp[:n], BLANK).label),
                               [[to_digits(r.label), round(r.score, 4)] for r in best]))
            scores.append(lp[:n].numpy().astype(np.float32))
    return heard, scores


def listen(model: str, name: str, snr_db: float, phone: bool, workers: int = 1) -> tuple[list[Heard], list]:
    """Run a model over one test set at one noise level, or load the saved answers."""
    path = CACHE_DIR / "heard" / f"{key(model, name, snr_db, phone)}.npy"
    if not path.exists():
        calls = list(enumerate(words_for(name)))
        parts = [calls[a:a + 100] for a in range(0, len(calls), 100)]
        jobs = [(model, name, snr_db, phone, part) for part in parts]
        if workers > 1:
            with ProcessPoolExecutor(workers) as pool:
                done = list(pool.map(_listen, jobs))
        else:
            done = [_listen(j) for j in jobs]
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, np.array([[h for d in done for h in d[0]], [s for d in done for s in d[1]]], dtype=object),
                allow_pickle=True)
    # this file is our own, written a line above on this machine
    heard, scores = np.load(path, allow_pickle=True)
    return heard, scores


def readings_of(heard: Heard) -> list[Reading]:
    return [Reading(tuple(int(c) + 1 for c in digits), score) for digits, score in heard.readings]


def best_of(heard: Heard, beam: bool = True) -> str:
    return heard.readings[0][0] if beam and heard.readings else heard.greedy


# [S18] redraw speakers, then calls: calls from one person are alike, so they don't count as separate evidence
def interval(values: np.ndarray, weights: np.ndarray, speakers: list, seed: int = SEED) -> tuple[float, float]:
    """95% range of sum(values) / sum(weights)."""
    rng = np.random.default_rng(seed)
    groups = [np.flatnonzero(np.array(speakers) == s) for s in sorted(set(speakers))]
    results = []
    for _ in range(RESAMPLES):
        drawn = [groups[g] for g in rng.integers(len(groups), size=len(groups))]
        rows = np.concatenate([g[rng.integers(len(g), size=len(g))] for g in drawn])
        results.append(values[rows].sum() / max(1, weights[rows].sum()))
    return float(np.percentile(results, 2.5)), float(np.percentile(results, 97.5))


def score(heard: list[Heard], beam: bool = True) -> dict:
    """CER and exact match with ranges, and how many edits each string was off."""
    edits = np.array([distance(h.said, best_of(h, beam)) for h in heard])
    lengths, people = np.array([len(h.said) for h in heard]), [h.speaker for h in heard]
    right = (edits == 0).astype(float)
    return {"strings": len(heard), "speakers": len(set(people)),
            "cer": float(edits.sum() / lengths.sum()), "cer_range": interval(edits, lengths, people),
            "exact": float(right.mean()), "exact_range": interval(right, np.ones(len(right)), people),
            "one_off": int((edits == 1).sum()), "two_off": int((edits == 2).sum()),
            "more_off": int((edits > 2).sum()), "never_stopped": sum(not h.stopped for h in heard)}


def by_length(heard: list[Heard], beam: bool = True) -> dict[int, dict]:
    groups: dict[int, list] = {}
    for h in heard:
        groups.setdefault(len(h.said), []).append(h)
    out = {}
    for n, items in sorted(groups.items()):
        edits = [distance(h.said, best_of(h, beam)) for h in items]
        out[n] = {"strings": len(items), "cer": sum(edits) / (n * len(items)), "exact": edits.count(0) / len(items)}
    return out

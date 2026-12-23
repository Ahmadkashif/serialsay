"""Single spoken digits from Speech Commands, trimmed and split by speaker.

What it is: 38,908 one-second clips of "zero" to "nine". The dataset's own
lists say who is in validation and who is in test, and nobody is in two splits.
Each clip is trimmed to its speech and kept in one file, so strings are quick
to build.

Why it exists in a voice agent: a recognizer that has met the caller before
looks better than it is. Splitting by speaker is what makes the score honest.

Deck slide: "Joined clips".
"""
from __future__ import annotations

from collections import defaultdict
from functools import lru_cache
from typing import NamedTuple

import numpy as np
import soundfile as sf

from p08_saynumber import CACHE_DIR, DIGIT_WORDS, FSDD_DIR, SAMPLE_RATE_HZ, SPEECH_COMMANDS_DIR

SPLITS = ("train", "val", "test")
TRIM_WINDOW_MS = 25
TRIM_FLOOR_DB = 20.0            # quieter than the loudest moment by this much counts as silence
TRIM_KEEP_MS = 25               # kept on each side of the speech
SHORTEST_WORD_MS = 120          # training clips outside these limits are dropped
LONGEST_WORD_MS = 900
STORE = CACHE_DIR / "clips.npz"


class ClipBook(NamedTuple):
    """All clips in one array, with one row of facts for each."""
    audio: np.ndarray           # int16, joined end to end
    start: np.ndarray
    length: np.ndarray
    digit: np.ndarray
    speaker: np.ndarray         # a number given here. The dataset's own code isn't kept
    split: np.ndarray

    def clip(self, i: int) -> np.ndarray:
        return self.audio[self.start[i]:self.start[i] + self.length[i]].astype(np.float32) / 32768


def trim(x: np.ndarray, floor_db: float = TRIM_FLOOR_DB) -> np.ndarray:
    """Cut the silence before and after the word."""
    window = SAMPLE_RATE_HZ * TRIM_WINDOW_MS // 1000
    power = np.convolve(x ** 2, np.ones(window) / window, "same")
    loud = np.flatnonzero(power > power.max() * 10 ** (-floor_db / 10))
    keep = SAMPLE_RATE_HZ * TRIM_KEEP_MS // 1000
    return x[max(0, loud[0] - keep):loud[-1] + keep] if len(loud) and power.max() > 0 else x


def _official_lists() -> tuple[set, set]:
    read = lambda name: set((SPEECH_COMMANDS_DIR / name).read_text().split())
    return read("validation_list.txt"), read("testing_list.txt")


# [S4] the dataset's own lists decide the split, so nobody is in two of them
def build_store() -> None:
    val, test = _official_lists()
    parts, facts, people, start = [], [], {}, 0
    for digit, word in enumerate(DIGIT_WORDS):
        for path in sorted((SPEECH_COMMANDS_DIR / word).glob("*.wav")):
            name = f"{word}/{path.name}"
            split = 1 if name in val else 2 if name in test else 0
            x = trim(sf.read(path, dtype="float32")[0])
            ms = 1000 * len(x) / SAMPLE_RATE_HZ
            if split == 0 and not SHORTEST_WORD_MS <= ms <= LONGEST_WORD_MS:
                continue
            person = people.setdefault(path.name.split("_")[0], len(people))
            parts.append((np.clip(x, -1, 1) * 32767).astype(np.int16))
            facts.append((start, len(x), digit, person, split))
            start += len(x)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(STORE, audio=np.concatenate(parts), facts=np.array(facts))


@lru_cache(maxsize=1)
def load_clips() -> ClipBook:
    if not STORE.exists():
        build_store()
    with np.load(STORE) as saved:
        return ClipBook(saved["audio"], *saved["facts"].T)


@lru_cache(maxsize=None)
def by_speaker(split: str, all_ten: bool = False) -> dict[int, dict[int, list[int]]]:
    """speaker -> digit -> clip numbers. all_ten keeps only people who recorded every digit."""
    book, people = load_clips(), defaultdict(lambda: defaultdict(list))
    for i in np.flatnonzero(book.split == SPLITS.index(split)):
        people[int(book.speaker[i])][int(book.digit[i])].append(int(i))
    return {s: dict(d) for s, d in people.items() if not all_ten or len(d) == len(DIGIT_WORDS)}


@lru_cache(maxsize=1)
def fsdd() -> dict[str, dict[int, list[np.ndarray]]]:
    """Six speakers from another dataset, moved from 8 to 16 kHz. Test only."""
    from scipy.signal import resample_poly
    people: dict = defaultdict(lambda: defaultdict(list))
    for path in sorted(FSDD_DIR.glob("*.wav")):
        digit, name, _ = path.stem.split("_")
        x, rate = sf.read(path, dtype="float32")
        people[name][int(digit)].append(trim(resample_poly(x, SAMPLE_RATE_HZ, rate).astype(np.float32)))
    return {s: dict(d) for s, d in people.items()}


def describe() -> list[list]:
    """One row per split: clips, speakers, and speakers with all ten digits."""
    return [[s, int((load_clips().split == i).sum()), len(by_speaker(s)), len(by_speaker(s, True))]
            for i, s in enumerate(SPLITS)]

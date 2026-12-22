"""The mock build-record table, and three ways a maker might number its products.

What it is: about 2,000 invented records in SQLite: serial, model, build date
and firmware. Serials have 8 to 12 digits. How they are numbered decides how
close two real serials can be:

    random       any digits, so near neighbours are rare unless we plant them
    runs         product line, year, then a counter: 24 0101, 24 0102, 24 0103
    runs+check   the same, with a check digit at the end

Why it exists in a voice agent: a misheard digit is harmless if it leads
nowhere. It is a wrong record if it leads to another real serial.

Deck slides: "The record lookup", "How close are the serials?".
"""
from __future__ import annotations

import sqlite3
from datetime import date, timedelta
from typing import NamedTuple, Optional

import numpy as np

SCHEMES = ("random", "runs", "runs+check")
LENGTHS = (8, 9, 10, 11, 12)
TABLE_SIZE = 2000
MISSING_SHARE = 0.2             # one caller in five reads a serial that isn't on file
MODELS = ("Alder 20", "Birch 35", "Cedar 40", "Dogwood 55", "Elm 70")
FIRMWARE = ("1.4.2", "2.0.1", "2.3.0", "3.1.5")
FIRST_BUILD = date(2023, 1, 2)
PADDING = 10                    # stands for "no digit" in the search table


class Record(NamedTuple):
    serial: str
    model: str
    built: str
    firmware: str


def check_digit(body: str) -> str:
    """Luhn: double every second digit from the right. Any one swapped digit breaks it."""
    total = 0
    for i, c in enumerate(reversed(body)):
        value = int(c) * (2 if i % 2 == 0 else 1)
        total += value - 9 if value > 9 else value
    return str(-total % 10)


def random_serial(rng: np.random.Generator) -> str:
    return "".join(map(str, rng.integers(0, 10, LENGTHS[rng.integers(len(LENGTHS))])))


def runs(rng: np.random.Generator, count: int, check: bool) -> list[str]:
    """One run of consecutive counters per product line. Each line has its own serial length."""
    serials, per_line = [], count // len(LENGTHS)
    for line, length in enumerate(LENGTHS):
        width = length - 3 - check                      # 1 digit for the line, 2 for the year
        first = int(rng.integers(10 ** (width - 1), 10 ** width - per_line))
        bodies = [f"{line + 1}{24 + line % 2}{first + k:0{width}d}" for k in range(per_line)]
        serials += [b + check_digit(b) if check else b for b in bodies]
    return serials


# [S21] real serials that differ from this one in a single digit
def neighbours(serial: str, count: int, rng: np.random.Generator, taken: set) -> list[str]:
    options = [serial[:i] + str(d) + serial[i + 1:] for i in range(len(serial)) for d in range(10)
               if str(d) != serial[i]]
    options = [s for s in options if s not in taken]
    return [options[k] for k in rng.permutation(len(options))[:count]]


class CallList(NamedTuple):
    spoken: list[str]           # what each caller reads out
    on_file: list[bool]


def plan_calls(scheme: str, count: int, seed: int) -> tuple[CallList, list[str]]:
    """Who calls about what. Also returns the serials on file before any neighbours are planted."""
    rng = np.random.default_rng([seed, SCHEMES.index(scheme)])
    missing = int(count * MISSING_SHARE)
    if scheme == "random":
        serials = list(dict.fromkeys(random_serial(rng) for _ in range(count + TABLE_SIZE)))
        spoken, rest = serials[:count], serials[count:]
        filed = spoken[missing:] + rest[: TABLE_SIZE - (count - missing)]
    else:
        # the missing ones are holes in the runs: units that were built but never registered
        everything = runs(rng, TABLE_SIZE + missing, scheme.endswith("check"))
        order = rng.permutation(len(everything))
        spoken = [everything[k] for k in order[:count]]
        filed = [everything[k] for k in order[missing:]]
    on_file = [k >= missing for k in range(count)]
    order = rng.permutation(count)
    return CallList([spoken[k] for k in order], [on_file[k] for k in order]), filed


def add_neighbours(calls: CallList, filed: list[str], per_call: int, seed: int) -> list[str]:
    """Plant `per_call` one-digit neighbours around each caller's serial, then drop filler to keep the size."""
    rng = np.random.default_rng([seed, 77])
    spoken = set(calls.spoken)
    keep = [s for s in filed if s in spoken]
    filler = [s for s in filed if s not in spoken]
    taken, planted = set(filed) | spoken, []
    for serial in calls.spoken:
        new = neighbours(serial, per_call, rng, taken)
        taken.update(new)
        planted += new
    return keep + planted + filler[: max(0, TABLE_SIZE - len(keep) - len(planted))]


class RecordBook:
    """The table: SQLite for exact lookups, and a digit matrix for fast nearest search."""

    def __init__(self, serials: list[str], seed: int = 0) -> None:
        self.db = sqlite3.connect(":memory:")
        self.db.execute("CREATE TABLE records (serial TEXT PRIMARY KEY, model TEXT, built TEXT, firmware TEXT)")
        self.serials = sorted(set(serials))
        self.db.executemany("INSERT INTO records VALUES (?, ?, ?, ?)", self._invent(seed))
        self.lengths = np.array([len(s) for s in self.serials])
        self.matrix = np.array([self._row(s) for s in self.serials])

    def _row(self, serial: str) -> list[int]:
        return [int(c) for c in serial] + [PADDING] * (int(self.lengths.max()) - len(serial))

    def _invent(self, seed: int) -> list[Record]:
        rng = np.random.default_rng([seed, 5])
        return [Record(s, MODELS[LENGTHS.index(len(s))], str(FIRST_BUILD + timedelta(int(rng.integers(1000)))),
                       FIRMWARE[rng.integers(len(FIRMWARE))]) for s in self.serials]

    def __len__(self) -> int:
        return len(self.serials)

    def find(self, serial: str) -> Optional[Record]:
        """The value goes in as a parameter, so what was heard can never become SQL."""
        row = self.db.execute("SELECT * FROM records WHERE serial = ?", (serial,)).fetchone()
        return Record(*row) if row else None

    # [S19] the edit-distance table for every known serial at once
    def distances(self, heard: str) -> np.ndarray:
        columns = self.matrix.shape[1] + 1
        row = [np.full(len(self), j) for j in range(columns)]
        for i, digit in enumerate(heard, 1):
            previous, row = row, [np.full(len(self), i)]
            for j in range(1, columns):
                swap = previous[j - 1] + (self.matrix[:, j - 1] != int(digit))
                row.append(np.minimum(np.minimum(swap, previous[j] + 1), row[-1] + 1))
        return np.stack(row, 1)[np.arange(len(self)), self.lengths]

    def near(self, heard: str, max_edits: int) -> list[tuple[int, str]]:
        """(edits, serial) for every known serial within reach, closest first."""
        d = self.distances(heard)
        return sorted((int(d[k]), self.serials[k]) for k in np.flatnonzero(d <= max_edits))


def crowding(serials: list[str]) -> tuple[float, float]:
    """Mean number of real serials one swapped digit away, and the chance that a random swap hits one."""
    known = set(serials)
    hits = [sum(s[:i] + str(d) + s[i + 1:] in known for i in range(len(s)) for d in range(10) if str(d) != s[i])
            for s in serials]
    return float(np.mean(hits)), float(np.mean([h / (9 * len(s)) for h, s in zip(hits, serials)]))

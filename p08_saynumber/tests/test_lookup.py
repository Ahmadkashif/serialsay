"""The table, the search and the rule that only a sure exact match opens a record."""
import random

import numpy as np
import pytest

from p08_saynumber import to_symbols
from p08_saynumber.decoders import Reading
from p08_saynumber.edit import distance
from p08_saynumber.lookup import CONFIRM, OFFER, OPEN, REPEAT, decide, say
from p08_saynumber.records import (LENGTHS, SCHEMES, TABLE_SIZE, RecordBook, add_neighbours, check_digit, crowding,
                                   plan_calls)

BOOK = RecordBook(["12345678", "12345679", "9080706050", "555500001111"])


def heard(digits: str, gap: float = 9.0) -> list[Reading]:
    return [Reading(tuple(to_symbols(digits)), -1.0), Reading((1,), -1.0 - gap)]


def test_a_sure_exact_match_opens():
    d = decide(heard("12345678"), BOOK, 2.0)
    assert d.action == OPEN and d.record.serial == "12345678" and "123 456 78" in say(d)


def test_an_unsure_exact_match_asks():
    assert decide(heard("12345678", gap=0.5), BOOK, 2.0).action == CONFIRM


def test_a_near_miss_only_offers():
    d = decide(heard("908070605"), BOOK, 0.0)
    assert d.action == OFFER and d.record is None and d.candidates == ((1, "9080706050"),)


@pytest.mark.parametrize("readings", [heard("31313131313"), [], heard("")])
def test_nothing_near_or_nothing_heard_asks_again(readings):
    d = decide(readings, BOOK, 0.0)
    assert d.action == REPEAT and d.record is None


def test_only_an_exact_match_ever_opens():
    rng = random.Random(0)
    for _ in range(500):
        s = rng.choice(BOOK.serials)
        i = rng.randrange(len(s))
        s = s[:i] + rng.choice(["", "1", "77", s[i]]) + s[i + 1:]
        d = decide(heard(s), BOOK, 0.0)
        assert (d.action == OPEN) == (s in BOOK.serials)
        assert d.record is None or d.record.serial == s


def test_search_equals_plain_edit_distance():
    rng = np.random.default_rng(0)
    filed = plan_calls("random", 100, 1)[1][:200]
    book = RecordBook(filed)
    for _ in range(20):
        word = "".join(map(str, rng.integers(0, 10, rng.integers(1, 14))))
        assert book.distances(word).tolist() == [distance(word, s) for s in book.serials]


def test_heard_text_never_becomes_sql():
    assert BOOK.find("' OR '1'='1") is None and len(BOOK) == 4


@pytest.mark.parametrize("scheme", SCHEMES)
def test_calls_and_table_agree(scheme):
    calls, filed = plan_calls(scheme, 600, 8)
    assert len(set(filed)) == len(filed) and sum(calls.on_file) == 480
    assert all((s in set(filed)) == there for s, there in zip(*calls))
    assert {len(s) for s in filed} == set(LENGTHS)
    assert len(filed) == TABLE_SIZE


def test_planted_neighbours_are_one_digit_away_and_never_a_caller():
    calls, filed = plan_calls("random", 600, 8)
    table = add_neighbours(calls, filed, 1, 8)
    assert len(table) == TABLE_SIZE
    assert all((s in set(table)) == there for s, there in zip(*calls))
    book = RecordBook(table)
    assert all((book.distances(s) == 1).sum() >= 1 for s in calls.spoken[:50])


def test_a_check_digit_removes_every_one_digit_neighbour():
    assert check_digit("7992739871") == "3"
    assert crowding(plan_calls("runs", 600, 8)[1])[0] > 5
    assert crowding(plan_calls("runs+check", 600, 8)[1]) == (0.0, 0.0)

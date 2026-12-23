"""The spec's acceptance criteria, read from the saved runs.

These tests don't train anything. They fail if a saved result is missing or
breaks a promise the README makes.
"""
import numpy as np
import pytest

from p08_saynumber import store

CER_LIMIT = 0.05
RTF_LIMIT = 0.1


def test_digit_errors_meet_the_spec():
    s = store.load("eval_ctc")["serial|clean|20"]
    assert s["strings"] == 600 and s["speakers"] >= 30
    assert s["cer"] <= CER_LIMIT


@pytest.mark.parametrize("model", ["ctc", "attention"])
def test_every_noise_level_is_reported_on_both_lines(model):
    saved = store.load(f"eval_{model}")
    for line in ("clean", "phone"):
        errors = [saved[f"serial|{line}|{snr}"]["cer"] for snr in (20, 10, 5)]
        assert errors[0] < errors[2], "more noise should cost digits"


def test_length_table_is_complete():
    saved = store.load("lengths")
    assert set(saved) == {"ctc", "attention", "ctc-short", "attention-short"}
    for s in saved.values():
        assert set(s["by_length"]) == {"3", "4", "5", "6", "8", "9", "10"}


def test_attention_falls_further_than_ctc_past_its_training_lengths():
    saved = store.load("lengths")
    rise = {m: saved[m]["long"]["cer"] - saved[m]["short"]["cer"] for m in ("ctc-short", "attention-short")}
    assert rise["attention-short"] > rise["ctc-short"]


def test_faster_than_real_time():
    assert store.load("latency")["rtf"] < RTF_LIMIT


def test_clipping_helps_the_gru_on_average():
    """Nothing exploded without it, so this checks the measured effect: fewer errors after the same steps."""
    trials = store.load("clipping_gru")
    errors = {clip: np.mean([t["cer"] for t in trials if t["clip"] == clip]) for clip in (0.0, 1.0)}
    assert errors[1.0] < errors[0.0]


def test_wrong_records_stay_rare_on_the_headline_table():
    for snr in ("20", "10", "5"):
        s = store.load("desk")["serial"][snr]
        assert s["wrong_opened"]["rate"] <= 0.02
        assert sum(s["outcomes"].values()) == s["calls"] == 600


def test_a_check_digit_removes_hidden_one_digit_misses():
    desk = store.load("desk")
    hidden = lambda name: sum(desk[name][snr]["recovery"]["hidden"] for snr in ("20", "10", "5"))
    assert hidden("runs") > hidden("runs+check")


def test_opening_the_nearest_record_is_a_trap():
    trap = store.load("faults")["open-nearest"]
    assert trap["wrong"] > 5 * trap["safe"]
    assert trap["strangers"] == trap["missing"], "everyone not on file gets a stranger's record"


def test_attention_moves_forward_through_the_audio():
    from p08_saynumber.batches import collate, features
    from p08_saynumber.evaluate import spoken, words_for
    from p08_saynumber.train import load_model
    model, moved = load_model("attention"), []
    for k, said in enumerate(words_for("short")[:20]):
        batch = collate([(features(spoken("short", k, said, 20.0, False).audio), [0])])
        weights = np.asarray(model.write(batch.x, batch.frames)[0].weights)
        centres = weights @ np.arange(weights.shape[1]) / weights.sum(1)
        moved.append(np.mean(np.diff(centres) > 0))
    assert np.mean(moved) > 0.9

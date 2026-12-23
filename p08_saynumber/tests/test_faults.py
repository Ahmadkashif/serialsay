"""Each planted fault has to leave its clue. The ones that need trained models read saved runs."""
import math

import torch

from p08_saynumber import ctc, store
from p08_saynumber.faults import no_blank, no_log, too_much_stride


def test_without_a_blank_doubles_vanish():
    found = no_blank(None)
    assert found["healthy"] == "550" and found["broken"] == "50"


def test_too_few_frames_gives_an_impossible_label():
    assert too_much_stride(None)["broken"] == "infinite"
    fits, too_short = (torch.zeros(n, 11).log_softmax(-1) for n in (4, 3))
    assert ctc.frames_needed([6, 6, 1]) == 4
    assert float(ctc.log_prob(fits, [6, 6, 1])) > -20
    assert float(ctc.log_prob(too_short, [6, 6, 1])) < -1e6


def test_plain_probabilities_vanish_and_logs_do_not():
    found = no_log(None)
    assert found["broken"] == 0.0 and math.isfinite(found["healthy"])


def test_saved_faults_show_their_clues():
    found = store.load("faults")
    assert found["no-mask"]["leaked"] > 0
    assert found["no-mask"]["broken"] > found["no-mask"]["healthy"]


def test_with_many_training_voices_the_speaker_leak_is_small():
    """P5 trained on five people and the leak was huge. Here there are 1,935, and it doesn't show."""
    found = store.load("faults")["speaker-leak"]
    assert abs(found["broken"] - found["healthy"]) < 0.03

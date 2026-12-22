"""The guided support call: hear a serial, open the record, or ask.

What it is: eight short steps with sound, about four minutes. The calls are test
calls from people the model never heard. Calls that show a mistake were picked
because they show it, and are labelled so.

Why it exists in a voice agent: it is the ten seconds the customer cares about.

Deck slide: "Watch it run".
"""
from __future__ import annotations

from typing import Callable, NamedTuple

import numpy as np

from p08_saynumber import BLANK, CACHE_DIR, SEED, store, study, to_digits
from p08_saynumber.console import kv, pct, play, save_wav, table
from p08_saynumber.edit import distance, pretty
from p08_saynumber.evaluate import SNRS_DB, best_of, listen, spoken
from p08_saynumber.lookup import CONFIRM, OFFER, OPEN, Decision, decide, say
from p08_saynumber.make_digit_strings import speak
from p08_saynumber.train import load_model
from p08_saynumber.transcribe import transcribe

STEPS = 8


class Picked(NamedTuple):
    """One test call, with everything needed to replay it."""
    set: str
    index: int
    snr_db: float
    said: str
    on_file: bool
    decision: Decision
    scores: np.ndarray

    def audio(self) -> np.ndarray:
        return spoken(self.set, self.index, self.said, self.snr_db, True).audio


def pick(name: str, wanted: Callable[[str, bool, Decision], bool], margin: float, snrs=SNRS_DB) -> Picked:
    """The first test call that fits, from the quietest line to the noisiest."""
    for snr in snrs:
        desk = study.open_desk(name, snr)
        for k, (h, there, s, d) in enumerate(zip(desk.heard, desk.calls.on_file, desk.scores,
                                                 study.answers(desk, margin))):
            if wanted(h.said, there, d):
                return Picked(name, k, snr, h.said, there, d, s)
    raise ValueError(f"no call in '{name}' fits")


def pick_all(margin: float) -> dict[str, Picked]:
    one_off = lambda said, d: distance(said, d.heard) == 1
    return {
        "good": pick("serial", lambda s, f, d: d.action == OPEN and d.record.serial == s and "55" in s, margin),
        "near": pick("serial", lambda s, f, d: d.action == OFFER and one_off(s, d) and d.candidates[0][1] == s, margin),
        "stranger": pick("serial", lambda s, f, d: not f and d.action == OFFER, margin),
        "hidden": pick("runs", lambda s, f, d: d.action in (OPEN, CONFIRM) and d.record.serial != s, margin),
    }


def path_text(scores: np.ndarray) -> str:
    """The best symbol in each frame. A dot is the blank."""
    return "".join("." if s == BLANK else str(s - 1) for s in scores.argmax(1))


def _step(k: int, title: str, args) -> None:
    if k > 1 and not args.no_pause:
        input("\n[Enter] to go on ")
    print("\n" + "=" * 78 + f"\n STEP {k} of {STEPS}  {title}\n" + "=" * 78)


def _call(name: str, call: Picked, args) -> None:
    path = save_wav(CACHE_DIR / "demo" / f"{name}.wav", call.audio())
    kv("noise", f"{call.snr_db:g} dB below the voice, phone line")
    play(path, not args.no_play)
    print(pretty(call.said, call.decision.heard))
    print(f'AGENT  "{say(call.decision)}"')


def _own_serial(args, margin: float) -> None:
    """--serial: a test speaker reads the digits you typed."""
    if not (args.serial.isdigit() and 8 <= len(args.serial) <= 12):
        raise ValueError("--serial takes 8 to 12 digits")
    audio = speak("test", np.random.default_rng(args.seed), digits=args.serial, snr_db=args.snr, phone=True).audio
    heard = transcribe(load_model("ctc"), audio)
    book = study.open_desk("serial", 20.0).book
    decision = decide(heard.readings, book, margin, heard.log_probs)
    play(save_wav(CACHE_DIR / "demo" / "yours.wav", audio), not args.no_play)
    print(pretty(args.serial, decision.heard))
    print(f'AGENT  "{say(decision)}"')


def _scoreboard() -> None:
    desk = store.load("desk")
    rows = []
    for name, label in (("serial", "random serials"), ("runs", "numbered in runs"), ("runs+check", "runs + check digit")):
        for snr in ("20", "10", "5"):
            s = desk[name][snr]
            r = s["recovery"]
            rows.append([f"{label}, {snr} dB", pct(s["exact"]["rate"]), f"{r['top3']} of {r['one_off']}",
                         s["hidden"]["count"], s["wrong_opened"]["count"]])
    table(["600 calls each, phone line", "exact match", "one digit off, recovered", "hidden misses", "wrong opened"], rows)


def run(args) -> None:
    margin = store.load("margin")["chosen"]
    calls = pick_all(margin)
    _step(1, "The caller reads a serial", args)
    print("A technician is on hold. The engineer has three systems to search.\n")
    if args.serial:
        _own_serial(args, margin)
    else:
        _call("good", calls["good"], args)
    _step(2, "What the network wrote", args)
    print("25 guesses a second. A dot is the blank. Merge repeats, drop the dots.\n")
    path = path_text(calls["good"].scores)
    print("\n".join(path[a:a + 76] for a in range(0, len(path), 76)))
    kv("\nafter collapsing", to_digits(calls["good"].decision.heard and [int(c) + 1 for c in calls["good"].decision.heard]))
    _step(3, "One digit wrong (a call picked to show it)", args)
    _call("near", calls["near"], args)
    print("Nothing opens until the technician says which one.")
    _step(4, "A serial that isn't on file (picked)", args)
    _call("stranger", calls["stranger"], args)
    print("None of these is right, and the caller can say so.")
    _step(5, "The miss that asking can't catch (picked)", args)
    _call("hidden", calls["hidden"], args)
    print("The wrong digit made another real serial. It's an exact match, so no search ran.")
    _step(6, "How often that happens", args)
    d = store.load("density")
    table(["numbering", "a random wrong digit hits another record"], [[s, pct(v[1])] for s, v in d["schemes"].items()])
    _step(7, "Longer than it was trained on", args)
    for model in ("ctc-short", "attention-short"):
        heard = listen(model, "long", 20.0, False)[0]
        worst = max(heard, key=lambda h: distance(h.said, best_of(h)))
        print(f"\n{model}, trained on 3 to 6 digits. Its worst answer on 8 to 10:")
        print(pretty(worst.said, best_of(worst)))
    _step(8, "The scoreboard", args)
    _scoreboard()

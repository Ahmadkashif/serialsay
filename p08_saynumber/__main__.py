"""Command line for P8 Say Your Number (Serialsay).

    ./vl -m p08_saynumber demo                          the guided support call
    ./vl -m p08_saynumber transcribe call.wav --lookup  read your own recording
    ./vl -m p08_saynumber <subcommand> -h

Every knob is a flag here.
"""
from __future__ import annotations

import argparse
import contextlib
import re
import sys
from pathlib import Path

from p08_saynumber import OUTPUT_DIR, PROJECT_DIR, SEED, commands as c
from p08_saynumber.evaluate import SETS, SNRS_DB
from p08_saynumber.faults import FAULTS
from p08_saynumber.models import ENCODERS
from p08_saynumber.records import SCHEMES
from p08_saynumber.study import DENSITIES, WRONG_OPEN_LIMIT

LOCAL_PATH = re.compile(re.escape(str(PROJECT_DIR.parent)) + r"/")
MOST_WORKERS = 4

# Everything the deck shows, in order. `all` saves each printout to outputs/<name>.txt.
# Training is left out.
ALL_RUNS = [
    ("ctc", ["ctc"]), ("cells", ["cells"]), ("strings", ["strings"]),
    ("eval_ctc", ["eval", "--set", "serial", "--line", "both", "--save", "ctc"]),
    ("eval_attention", ["eval", "--model", "attention", "--set", "serial", "--line", "both", "--save", "attention"]),
    ("eval_fsdd", ["eval", "--set", "fsdd", "--snr", "20", "--save", "fsdd"]),
    ("lengths", ["lengths"]), ("encoders", ["encoders"]), ("beam", ["beam"]),
    ("desk", ["desk"]), ("density", ["density"]),
    ("lookup", ["lookup", "--serial", "12485860"]), ("faults", ["faults"]),
    ("demo", ["demo", "--no-pause", "--no-play"]), ("report", ["report"]),
]

# Run once, by name: `all --only margin`. The margin is frozen before any test call is scored.
ONE_TIME_RUNS = [("margin", ["margin"]), ("latency", ["latency"])]


class Tee:
    """Print to the screen and to a file, without this computer's folder names."""

    def __init__(self, *streams) -> None:
        self.streams = streams

    def write(self, text: str) -> None:
        for s in self.streams:
            s.write(LOCAL_PATH.sub("", text))

    def flush(self) -> None:
        for s in self.streams:
            s.flush()


def run_logged(name: str, argv: list[str]) -> None:
    with open(OUTPUT_DIR / f"{name}.txt", "w") as log, contextlib.redirect_stdout(Tee(sys.stdout, log)):
        print("$ ./vl -m p08_saynumber " + " ".join(argv))
        main(argv)


def run_all(args) -> None:
    for name, argv in ALL_RUNS + [r for r in ONE_TIME_RUNS if r[0] in (args.only or [])]:
        if not args.only or name in args.only:
            if c.window_held_by_other() and args.workers > 1:
                print("(another worker holds the quiet window: one process only)")
            workers = 1 if c.window_held_by_other() else args.workers
            takes_workers = argv[0] in ("eval", "lengths", "encoders", "beam", "desk", "density", "margin")
            run_logged(name, argv + (["--workers", str(workers)] if takes_workers and workers > 1 else []))


def digits_range(text: str) -> tuple[int, int]:
    low, _, high = text.partition("-")
    return int(low), int(high or low)


def add_learning(sub) -> None:
    p = sub.add_parser("ctc", help="our CTC against every path, and against PyTorch")
    p.add_argument("--steps", type=int, default=5)
    p.add_argument("--labels", type=int, default=3, help="symbols, counting the blank")
    p.add_argument("--trials", type=int, default=100)
    p.set_defaults(run=c.run_ctc)
    p = sub.add_parser("cells", help="RNN, GRU and LSTM by hand, and how far a gradient reaches")
    p.add_argument("--cell", choices=("rnn", "gru", "lstm"), default="gru")
    p.add_argument("--length", type=int, default=100)
    p.set_defaults(run=c.run_cells)
    p = sub.add_parser("strings", help="build a few spoken strings and save them as WAV files")
    p.add_argument("--split", choices=("train", "val", "test"), default="test")
    p.add_argument("--digits", type=digits_range, default=(3, 8), help="for example 8-12")
    p.add_argument("--snr", type=float, default=20.0)
    p.add_argument("--phone", action="store_true")
    p.add_argument("--count", type=int, default=4)
    p.set_defaults(run=c.run_strings)
    p = sub.add_parser("compare", help="line up two digit strings and count the edits")
    p.add_argument("said")
    p.add_argument("heard")
    p.set_defaults(run=c.run_show)


def add_training(sub) -> None:
    p = sub.add_parser("train", help="train one model, or go on with a stopped run")
    p.add_argument("--name", default="ctc", help="a named run, or a new name with the flags below")
    p.add_argument("--model", choices=("ctc", "attention"), default="ctc")
    p.add_argument("--encoder", choices=ENCODERS, default="gru")
    p.add_argument("--digits", type=digits_range)
    p.add_argument("--steps", type=int)
    p.add_argument("--batch", type=int)
    p.add_argument("--lr", type=float)
    p.add_argument("--clip", type=float, help="0 turns clipping off")
    p.add_argument("--minutes", type=float, default=20.0, help="stop and save after this long")
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--workers", type=int, default=1, help="processes for building the strings")
    p.set_defaults(run=c.run_train)
    p = sub.add_parser("clipping", help="short runs at a high learning rate, with and without clipping")
    p.add_argument("--encoder", choices=("gru", "rnn", "lstm"), default="gru")
    p.add_argument("--clip", type=float, nargs="*", default=[0.0, 1.0])
    p.add_argument("--lr", type=float, default=1e-2)
    p.add_argument("--steps", type=int, default=500)
    p.add_argument("--seeds", type=int, nargs="*", default=[1, 2, 3])
    p.set_defaults(run=c.run_clipping)


def add_scoring(sub) -> None:
    p = sub.add_parser("eval", help="digit errors and whole strings right")
    p.add_argument("--model", default="ctc")
    p.add_argument("--set", choices=list(SETS), nargs="*", default=["serial"])
    p.add_argument("--snr", type=float, nargs="*", default=list(SNRS_DB))
    p.add_argument("--line", choices=("clean", "phone", "both"), default="clean")
    p.add_argument("--beam", type=int, default=8, help="0 scores greedy decoding")
    p.add_argument("--save", help="save to outputs/eval_<name>.json")
    p.set_defaults(run=c.run_eval)
    sub.add_parser("lengths", help="longer strings than in training").set_defaults(run=c.run_lengths)
    sub.add_parser("encoders", help="GRU, LSTM or convolutions").set_defaults(run=c.run_encoders)
    p = sub.add_parser("beam", help="greedy against beam search")
    p.add_argument("--beam", type=int, nargs="*", default=[0, 2, 8, 32])
    p.add_argument("--count", type=int, default=600)
    p.set_defaults(run=c.run_beam)
    p = sub.add_parser("margin", help="choose how sure is sure enough, on validation speakers")
    p.add_argument("--limit", type=float, default=WRONG_OPEN_LIMIT)
    p.set_defaults(run=c.run_margin)
    sub.add_parser("desk", help="600 support calls: record, question or wrong record").set_defaults(run=c.run_desk)
    p = sub.add_parser("density", help="the same calls with more and more similar serials on file")
    p.add_argument("--neighbours", type=int, nargs="*", default=list(DENSITIES))
    p.set_defaults(run=c.run_density)
    p = sub.add_parser("latency", help="time per stage; run it on a quiet machine")
    p.add_argument("--repeats", type=int, default=60)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--busy", help="a note on machine load, saved with the result")
    p.set_defaults(run=c.run_latency)
    for name in ("eval", "lengths", "encoders", "beam", "margin", "desk", "density"):
        sub.choices[name].add_argument("--workers", type=int, default=1, help=f"processes, at most {MOST_WORKERS}")


def add_using(sub) -> None:
    p = sub.add_parser("demo", help="the guided support call")
    p.add_argument("--no-pause", action="store_true")
    p.add_argument("--no-play", action="store_true")
    p.add_argument("--serial", help="8 to 12 digits for the first caller to read")
    p.add_argument("--snr", type=float, default=20.0)
    p.set_defaults(run=c.run_demo)
    p = sub.add_parser("transcribe", help="read one WAV file")
    p.add_argument("file")
    p.add_argument("--model", default="ctc")
    p.add_argument("--beam", type=int, default=8, help="0 means greedy")
    p.add_argument("--lookup", action="store_true", help="look the digits up in the mock table")
    p.set_defaults(run=c.run_transcribe)
    p = sub.add_parser("lookup", help="search the mock table with a typed serial")
    p.add_argument("--serial")
    p.add_argument("--table", choices=SCHEMES, default="runs")
    p.add_argument("--max-edits", type=int, default=2)
    p.add_argument("--top", type=int, default=3)
    p.set_defaults(run=c.run_lookup)
    p = sub.add_parser("faults", help="planted mistakes and the clue each one leaves")
    p.add_argument("--only", "--inject", choices=list(FAULTS), nargs="*")
    p.set_defaults(run=c.run_faults)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="./vl -m p08_saynumber", description="Hear a serial, find the record.")
    sub = parser.add_subparsers(dest="command", required=True)
    add_using(sub)
    add_learning(sub)
    add_training(sub)
    add_scoring(sub)
    sub.add_parser("report", help="rebuild the plots and REPORT.md from saved results").set_defaults(run=c.run_report)
    p = sub.add_parser("deck-data", help="write the data behind the deck's widgets")
    p.add_argument("--out", type=Path, required=True)
    p.set_defaults(run=c.run_deck_data)
    p = sub.add_parser("all", help="run everything the deck shows and save the printouts")
    p.add_argument("--only", nargs="*")
    p.add_argument("--workers", type=int, default=1)
    p.set_defaults(run=run_all)
    for name in ("ctc", "cells", "strings", "demo"):
        sub.choices[name].add_argument("--seed", type=int, default=SEED)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    if hasattr(args, "workers"):
        args.workers = min(args.workers, MOST_WORKERS)
    if args.command not in ("train", "latency", "all"):
        c.cap_threads(1)
    try:
        return args.run(args) or 0
    except (FileNotFoundError, ValueError) as error:
        print(f"stopped: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())

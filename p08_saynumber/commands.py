"""What each subcommand prints and saves.

What it is: one run_* function per subcommand. __main__ holds the flags.
Why it exists in a voice agent: every number in the deck comes from one of
these printouts.
"""
from __future__ import annotations

import time
from itertools import product
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from p08_saynumber import CACHE_DIR, SEED, cap_threads, cells, ctc, store, study, to_symbols, window_held_by_other
from p08_saynumber.batches import store_for
from p08_saynumber.clips import describe
from p08_saynumber.console import heading, kv, pct, save_wav, span, table
from p08_saynumber.decoders import prefix_beam
from p08_saynumber.edit import distance, pretty
from p08_saynumber.evaluate import SETS, SNRS_DB, best_of, by_length, listen, score
from p08_saynumber.lookup import decide, say
from p08_saynumber.make_digit_strings import speak
from p08_saynumber.records import SCHEMES, RecordBook, add_neighbours, crowding, plan_calls

SNR_NAMES = {s: f"{s:g} dB" for s in SNRS_DB}
LINE = {False: "clean 16 kHz", True: "phone line"}


# ---------------------------------------------------------------- how it works
def run_ctc(args) -> None:
    torch.manual_seed(args.seed)
    lp = torch.randn(args.steps, args.labels, dtype=torch.float64).log_softmax(-1)
    heading(f"Every path, {args.steps} frames and {args.labels} symbols: {args.labels ** args.steps} paths")
    rows, worst = [], 0.0
    for length in range(args.steps + 1):
        for label in product(range(1, args.labels), repeat=length):
            slow, fast = ctc.brute_force_log_prob(lp, label), ctc.log_prob(lp, label)
            paths = sum(ctc.collapse(p) == label for p in product(range(args.labels), repeat=args.steps))
            if paths:
                worst = max(worst, abs(float(slow - fast)))
                rows.append(["".join(map(str, label)) or "(empty)", paths, f"{slow.exp():.6f}", f"{fast.exp():.6f}"])
    table(["label", "paths", "added up slowly", "forward table"], rows[:12])
    kv("labels compared", len(rows))
    kv("largest difference in log probability", f"{worst:.1e}")
    heading(f"Against torch.nn.functional.ctc_loss, {args.trials} random batches")
    loss_gap, grad_gap = [], []
    for _ in range(args.trials):
        logits = torch.randn(50, 4, 11, requires_grad=True)
        targets, lengths = torch.randint(1, 11, (4, 12)), torch.randint(1, 13, (4,))
        frames = torch.tensor([50, 40, 30, 50])
        mine, ref = (f(logits.log_softmax(-1), targets, frames, lengths) for f in (ctc.ctc_loss, F.ctc_loss))
        g1, g2 = (torch.autograd.grad(v, logits)[0] for v in (mine, ref))
        loss_gap.append(float((mine - ref).abs() / ref.abs()))
        grad_gap.append(float((g1 - g2).norm() / g2.norm()))
    kv("largest relative difference in the loss", f"{max(loss_gap):.1e}  (limit 1e-4)")
    kv("largest relative difference in the gradient", f"{max(grad_gap):.1e}  (limit 1e-3)")
    store.save("ctc", {"labels": len(rows), "worst": worst, "loss_gap": max(loss_gap), "grad_gap": max(grad_gap)})


def run_cells(args) -> None:
    layer = cells.make_layer(args.cell, 6, 8, seed=args.seed)
    xs = torch.randn(20, 6)
    gap = (cells.run_by_hand(args.cell, layer, xs) - layer(xs)[0]).abs().max()
    kv(f"{args.cell} by hand against PyTorch, largest gap", f"{gap:.1e}")
    heading(f"Gradient of the last output with respect to the input k steps back, {args.length} steps")
    curves = {"rnn": cells.reach("rnn", args.length), "gru": cells.reach("gru", args.length),
              "lstm": cells.reach("lstm", args.length), "gru, gate open": cells.reach("gru", args.length, keep_bias=3.0),
              "lstm, gate open": cells.reach("lstm", args.length, keep_bias=3.0)}
    back = [k for k in (0, 5, 10, 20, 40, 80, 160) if k < args.length]
    table(["network"] + [f"{k} back" for k in back],
          [[n] + [f"{c[-1 - k] / c[-1]:.1e}" for k in back] for n, c in curves.items()])
    print("\nUntrained networks, 1 means as strong as the latest input. A gate that starts open keeps the signal alive.")
    store.save("cells", {n: [v / c[-1] for v in c[::-1]] for n, c in curves.items()})


def run_strings(args) -> None:
    heading("Speech Commands digits")
    table(["split", "clips", "speakers", "with all ten digits"], describe())
    rng = np.random.default_rng(args.seed)
    heading(f"{args.count} strings from {args.split} speakers")
    for k in range(args.count):
        s = speak(args.split, rng, lengths=args.digits, snr_db=args.snr, phone=args.phone)
        path = save_wav(CACHE_DIR / "examples" / f"{args.split}_{k}.wav", s.audio)
        print(f"{s.digits:<14} {len(s.audio) / 16000:4.1f} s  digits start at "
              + " ".join(f"{t / 1000:.1f}" for t in s.starts_ms) + f"  {path.name}")


def run_train(args) -> None:
    from dataclasses import replace
    from p08_saynumber.train import RUNS, SHORT, STRINGS, VAL_STRINGS, Plan, Run
    if window_held_by_other() and args.threads > 1:
        print("Another worker holds the quiet window, so this run uses one thread.")
        args.threads = 1
    cap_threads(args.threads)
    digits, plan = RUNS.get(args.name, (SHORT, Plan(model=args.model, encoder=args.encoder)))
    digits = args.digits or digits
    changes = {k: getattr(args, k) for k in ("steps", "lr", "clip", "batch") if getattr(args, k) is not None}
    run = Run(args.name, replace(plan, **changes))
    count = STRINGS.get(digits, 16_000)
    best = run.fit(store_for("train", digits, count, args.workers), store_for("val", digits, VAL_STRINGS),
                   args.minutes)
    kv("best validation CER", pct(best))


def run_clipping(args) -> None:
    from p08_saynumber.report import clipping_rows
    from p08_saynumber.train import SHORT, STRINGS, VAL_STRINGS, clipping_trial
    train, val = store_for("train", SHORT, STRINGS[SHORT]), store_for("val", SHORT, VAL_STRINGS)
    trials = []
    for seed in args.seeds:
        for clip in args.clip:
            trials.append(clipping_trial(args.encoder, clip, args.lr, seed, args.steps, train, val))
            store.save(f"clipping_{args.encoder}", trials)
    show_clipping(clipping_rows(trials))


def show_clipping(rows: list[dict]) -> None:
    table(["encoder", "clip", "loss at the end, by seed", "biggest gradient", "worst jump in loss", "CER, by seed"],
          [[r["encoder"], r["clip"] or "off", r["ends"], f"{r['gradient']:.0f}", f"{r['jump']:.1f}", r["cers"]]
           for r in rows])


# ---------------------------------------------------------------- scores
def _score_row(name, s) -> list:
    return [name, pct(s["cer"]), span(s["cer_range"]), pct(s["exact"]), span(s["exact_range"])]


SCORE_HEAD = ["test set", "digit errors", "95% range", "whole string right", "95% range"]


def run_eval(args) -> None:
    """One model on one or more sets. Saves outputs/eval_<model>.json."""
    rows, saved = [], {}
    for name in args.set:
        for phone in ([False, True] if args.line == "both" else [args.line == "phone"]):
            for snr in args.snr:
                heard, _ = listen(args.model, name, snr, phone, args.workers)
                s = score(heard, beam=args.beam > 0)
                label = f"{name}, {LINE[phone]}, {snr:g} dB"
                rows.append(_score_row(label, s))
                saved[f"{name}|{'phone' if phone else 'clean'}|{snr:g}"] = s | {"by_length": by_length(heard, args.beam > 0)}
    heading(f"{args.model}: digit errors (CER) and whole strings right")
    table(SCORE_HEAD, rows)
    print("\nOne digit is one word, so WER is the same number as CER here.")
    if args.save:
        store.save(f"eval_{args.save}", saved)


def run_lengths(args) -> None:
    """Models trained on 6 digits or fewer, tested on 3 to 6 and on 8 to 10."""
    saved = {}
    for model in ("ctc-short", "attention-short", "ctc", "attention"):
        short, long = (listen(model, name, 20.0, False, args.workers)[0] for name in ("short", "long"))
        saved[model] = {"short": score(short), "long": score(long),
                        "by_length": by_length(short) | by_length(long)}
    heading("Trained on 3 to 6 digits, or 3 to 12, clean 16 kHz at 20 dB")
    table(["model", "CER, 3-6 digits", "right", "CER, 8-10 digits", "right", "never stopped"],
          [[m, pct(s["short"]["cer"]), pct(s["short"]["exact"]), pct(s["long"]["cer"]), pct(s["long"]["exact"]),
            s["long"]["never_stopped"]] for m, s in saved.items()])
    heading("Digit errors by length")
    lengths = sorted(saved["ctc"]["by_length"])
    table(["model"] + [f"{n}" for n in lengths],
          [[m] + [pct(s["by_length"][n]["cer"], 0) for n in lengths] for m, s in saved.items()])
    store.save("lengths", saved)


def run_encoders(args) -> None:
    from p08_saynumber.models import count_weights
    from p08_saynumber.train import load_model
    saved, names = {}, {"ctc-short": "GRU", "ctc-lstm": "LSTM", "ctc-conv": "convolutions only"}
    for model, label in names.items():
        saved[label] = {"weights": count_weights(load_model(model))} | {
            str(snr): score(listen(model, "short", snr, False, args.workers)[0]) for snr in SNRS_DB}
    heading("Same strings, same steps, three encoders. 3 to 6 digits, clean 16 kHz")
    table(["encoder", "weights"] + [f"CER, {n}" for n in SNR_NAMES.values()],
          [[n, f"{s['weights']:,}"] + [pct(s[str(snr)]["cer"]) for snr in SNRS_DB] for n, s in saved.items()])
    store.save("encoders", saved)


# ---------------------------------------------------------------- the lookup
def run_margin(args) -> None:
    """Choose the margin on validation speakers, with the riskiest table."""
    curves = {n: study.margin_curve(study.phone_desks(s, args.workers)) for n, s in
              (("runs", "val-runs"), ("random", "val-serial"))}
    chosen = study.choose_margin(curves["runs"], args.limit)
    heading("Validation speakers, phone line, all three noise levels, serials numbered in runs")
    table(["margin", "right record opened", "asked to confirm", "wrong record opened"],
          [[f"{r['margin']:g}" + (" *" if r["margin"] == chosen else ""), pct(r["right_opened"]), pct(r["confirm"]),
            pct(r["wrong_opened"], 2)] for r in curves["runs"]])
    print(f"\n* chosen: the smallest margin that keeps wrong records at or under {pct(args.limit)} of calls.")
    store.save("margin", {"chosen": chosen, "limit": args.limit, "curves": curves})


def _headline(title: str, results: dict) -> None:
    heading(title)
    rows = []
    for snr, s in results.items():
        r = s["recovery"]
        rows.append([snr, pct(s["exact"]["rate"]), f"{r['first']} of {r['one_off']}", f"{r['top3']} of {r['one_off']}",
                     f"{s['hidden']['count']}", f"{s['wrong_opened']['count']}", pct(s["asked"]["rate"])])
    table(["noise", "exact match", "one-off, first", "one-off, top 3", "hidden misses", "wrong opened", "asked"], rows)


def run_desk(args) -> None:
    """600 calls through the lookup, for each way of numbering."""
    margin, saved = store.load("margin")["chosen"], {"margin": store.load("margin")["chosen"]}
    for name, title in (("serial", "Random serials, one planted neighbour each"), ("runs", "Serials numbered in runs"),
                        ("runs+check", "Serials numbered in runs, with a check digit")):
        desks = study.phone_desks(name, args.workers)
        saved[name] = {f"{snr:g}": study.summary(d, margin) for snr, d in zip(SNRS_DB, desks)}
        saved[name]["curve"] = study.margin_curve(desks)
        saved[name]["crowding"] = crowding(desks[0].book.serials)
        _headline(f"{title}. 600 calls, phone line", {f"{k} dB": saved[name][k] for k in ("20", "10", "5")})
    clean = {f"{snr:g}": study.summary(study.open_desk("serial", snr, False, workers=args.workers), margin)
             for snr in SNRS_DB}
    _headline("Random serials, clean 16 kHz audio", {f"{k} dB": v for k, v in clean.items()})
    saved["serial-clean"] = clean
    plain = {"first": 0, "one_off": 0}
    for desk in study.phone_desks("runs", args.workers):
        r = study.recovery(desk, study.answers(desk, margin, by_sound=False))
        plain = {k: plain[k] + r[k] for k in plain}
    saved["runs_without_sound"] = plain
    store.save("desk", saved)
    print(f"\nMargin {margin:g}. 'Hidden misses' are misheard serials that match another real record.")


def run_density(args) -> None:
    """Same calls, same audio. Only the other records in the table change."""
    margin, rows = store.load("margin")["chosen"], []
    for n in args.neighbours:
        desks = study.phone_desks("serial", args.workers, neighbours=n)
        parts = [study.summary(d, margin) for d in desks]
        calls = sum(p["calls"] for p in parts)
        one_off = sum(p["recovery"]["one_off"] for p in parts)
        rows.append({"neighbours": n, "table": parts[0]["table"], "calls": calls, "one_off": one_off,
                     "hidden_one_off": sum(p["recovery"]["hidden"] for p in parts),
                     "first": sum(p["recovery"]["first"] for p in parts),
                     "top3": sum(p["recovery"]["top3"] for p in parts),
                     "hidden": sum(p["hidden"]["count"] for p in parts),
                     "wrong_opened": sum(p["wrong_opened"]["count"] for p in parts)})
    heading("1,800 phone calls, same audio, more and more similar serials on file")
    table(["neighbours per caller", "records", "one-off misses", "right one first", "in top 3", "hidden misses",
           "wrong opened"],
          [[r["neighbours"], r["table"], r["one_off"], pct(r["first"] / r["one_off"]), pct(r["top3"] / r["one_off"]),
            r["hidden"], r["wrong_opened"]] for r in rows])
    heading("How close are the serials in each numbering scheme?")
    schemes = {s: crowding(plan_calls(s, 600, SEED)[1]) for s in SCHEMES}
    table(["scheme", "real serials one digit away", "a random wrong digit hits another record"],
          [[s, f"{a:.1f}", pct(b)] for s, (a, b) in schemes.items()])
    store.save("density", {"rows": rows, "schemes": schemes})


def run_lookup(args) -> None:
    calls, filed = plan_calls(args.table, 600, SEED)
    book = RecordBook(add_neighbours(calls, filed, 1, SEED) if args.table == "random" else filed)
    serial = args.serial or book.serials[0]
    kv("records on file", len(book))
    from p08_saynumber.decoders import Reading
    decision = decide([Reading(tuple(to_symbols(serial)), 0.0)], book, 0.0, max_edits=args.max_edits, top=args.top)
    kv("typed", serial)
    kv("outcome", decision.action)
    for edits, near in decision.candidates:
        print(f"  {near}  {edits} edit{'s' if edits > 1 else ''} away")
    print(say(decision))


def run_transcribe(args) -> None:
    from p08_saynumber.train import load_model
    from p08_saynumber.transcribe import read_wav, transcribe
    cap_threads(1)
    if not Path(args.file).exists():
        raise FileNotFoundError(args.file)
    model = load_model(args.model)
    if model.kind == "attention":
        raise ValueError("transcribe uses a CTC model: it needs frame scores for the timings.")
    t = transcribe(model, read_wav(args.file), args.beam)
    kv("digits", t.digits or "(none)")
    kv("each digit's spike, seconds", " ".join(f"{x / 1000:.2f}" for x in t.times_ms))
    for r in t.readings[:3]:
        print(f"  {''.join(str(s - 1) for s in r.label):<14} score {r.score:8.2f}")
    if args.lookup:
        calls, filed = plan_calls("random", 600, 8)
        margin = store.load("margin")["chosen"]
        print(say(decide(t.readings, RecordBook(filed), margin, t.log_probs)))


def run_beam(args) -> None:
    """Greedy against the beam on saved frame scores."""
    rows, saved = [], {}
    for snr in SNRS_DB:
        heard, scores = listen("ctc", "serial", snr, True, args.workers)
        said = [h.said for h in heard]
        row = {}
        for width in args.beam:
            start = time.perf_counter()
            guess = [h.greedy for h in heard] if width == 0 else [
                "".join(str(s - 1) for s in prefix_beam(x, width)[0].label) for x in scores[: args.count]]
            took = 1000 * (time.perf_counter() - start) / len(guess)
            edits = [distance(a, b) for a, b in zip(said, guess[: args.count])]
            row[width] = {"cer": sum(edits) / sum(map(len, said[: len(edits)])), "exact": edits.count(0) / len(edits),
                          "ms": None if width == 0 else took}
        saved[f"{snr:g}"] = row
        rows += [[f"{snr:g} dB", "greedy" if w == 0 else f"beam {w}", pct(r["cer"]), pct(r["exact"]),
                  "" if r["ms"] is None else f"{r['ms']:.0f} ms"] for w, r in row.items()]
    heading(f"{min(args.count, 600)} serials on a phone line")
    table(["noise", "decoder", "digit errors", "whole string right", "time per call"], rows)
    store.save("beam", saved)


def run_latency(args) -> None:
    from p08_saynumber.latency import measure
    cap_threads(args.threads)
    result = measure(args.repeats, args.threads) | {"busy": args.busy}
    heading(f"{result['calls']} serials of 8 to 12 digits, {args.threads} thread")
    table(["stage", "median ms", "95th percentile ms"],
          [[k, f"{v[0]:.1f}", f"{v[1]:.1f}"] for k, v in result["stages"].items()])
    kv("audio per call, median", f"{result['audio_s']:.1f} s")
    kv("real-time factor (compute time / audio time)", f"{result['rtf']:.4f}")
    kv("machine load before the run", args.busy or "not noted")
    store.save("latency", result)


def run_show(args) -> None:
    print(pretty(args.said, args.heard))
    kv("edits", distance(args.said, args.heard))


def run_faults(args) -> None:
    from p08_saynumber.faults import FAULTS
    found = {}
    for name in args.only or FAULTS:
        heading(f"{name}: {FAULTS[name].__doc__}")
        found[name] = FAULTS[name](args)
    if not args.only:
        store.save("faults", found)


def run_demo(args) -> None:
    from p08_saynumber.demo import run
    cap_threads(1)
    run(args)


def run_report(args) -> None:
    from p08_saynumber.report import write
    write()


def run_deck_data(args) -> None:
    from p08_saynumber.deck_data import write
    cap_threads(1)
    write(args.out)


assert set(SCHEMES) <= set(SETS) | {"random"}

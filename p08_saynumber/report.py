"""Rebuild the plots and REPORT.md from saved results.

What it is: reads the JSON files in outputs/ and writes seven plots and a report.
Nothing is typed in by hand, so the report can't drift from the runs.

Why it exists in a voice agent: someone else has to be able to check the
numbers without training anything.
"""
from __future__ import annotations

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from p08_saynumber import OUTPUT_DIR, PACKAGE_DIR, store
from p08_saynumber.console import pct, span

BLUE, RED, GREY = "#2563a8", "#c0392b", "#8a8f98"
FRAME_S = 0.04                  # one output frame of the recognizer
SCHEME_NAMES = {"serial": "random serials", "runs": "numbered in runs", "runs+check": "runs, with a check digit"}


def clipping_rows(trials: list[dict]) -> list[dict]:
    """One row per encoder and clip setting, over the seeds."""
    rows, groups = [], {}
    for t in trials:
        groups.setdefault((t["encoder"], t["clip"]), []).append(t)
    for (encoder, clip), runs in groups.items():
        settled = [np.array(t["loss"][len(t["loss"]) // 4:]) for t in runs]
        rows.append({"encoder": encoder, "clip": clip, "seeds": len(runs),
                     "ends": ", ".join(f"{np.mean(t['loss'][-50:]):.2f}" for t in runs),
                     "gradient": max(max(t["gradient"][20:]) for t in runs),
                     "jump": max(float(np.diff(s).max()) for s in settled),
                     "cers": ", ".join("diverged" if t["cer"] is None else f"{100 * t['cer']:.0f}%" for t in runs)})
    return rows


# ---------------------------------------------------------------- plots
def _axes(width: float = 7.0, height: float = 3.6):
    figure, ax = plt.subplots(figsize=(width, height))
    ax.spines[["top", "right"]].set_visible(False)
    return figure, ax


def _finish(figure, name: str) -> None:
    figure.tight_layout()
    figure.savefig(OUTPUT_DIR / f"{name}.png", dpi=130)
    plt.close(figure)


def plot_posteriorgram(name: str, said: str, probs: np.ndarray) -> None:
    figure, ax = _axes(8.0, 3.4)
    ax.imshow(probs.T, aspect="auto", cmap="Blues", vmin=0, vmax=1, extent=(0, len(probs) * FRAME_S, 10.5, -0.5))
    ax.set(yticks=range(11), yticklabels=["blank"] + list("0123456789"), xlabel="seconds",
           title=f"What the network heard. The caller said {said}")
    _finish(figure, name)


def plot_attention(name: str, said: str, heard: str, weights: np.ndarray) -> None:
    figure, ax = _axes(8.0, 3.4)
    ax.imshow(weights / weights.max(1, keepdims=True), aspect="auto", cmap="Blues",
              extent=(0, weights.shape[1] * FRAME_S, len(weights) - 0.5, -0.5))
    ax.set(yticks=range(len(heard)), yticklabels=list(heard), xlabel="seconds", ylabel="digit written",
           title=f"Where attention looked. Said {said}, wrote {heard}")
    _finish(figure, name)


def plot_margin(margin: dict) -> None:
    figure, ax = _axes()
    rows = margin["curves"]["runs"]
    for key, label, color in (("right_opened", "right record opened", BLUE), ("confirm", "asked to confirm", GREY),
                              ("wrong_opened", "wrong record opened", RED)):
        ax.plot([r["margin"] for r in rows], [100 * r[key] for r in rows], "o-", color=color, label=label)
    ax.axvline(margin["chosen"], color="black", linestyle=":", label="chosen")
    ax.set(xlabel="margin between the best two readings (nats)", ylabel="% of calls",
           title="Validation speakers, serials numbered in runs")
    ax.legend(frameon=False)
    _finish(figure, "margin")


def plot_density(rows: list[dict]) -> None:
    figure, ax = _axes()
    names = [str(r["neighbours"]) for r in rows]
    ax.bar(names, [r["hidden"] for r in rows], color=BLUE, label="hidden misses")
    ax.bar(names, [r["wrong_opened"] for r in rows], color=RED, label="wrong record opened")
    ax.set(xlabel="similar serials on file, per caller", ylabel="calls out of 1,800",
           title="The same calls against a more and more crowded table")
    ax.legend(frameon=False)
    _finish(figure, "density")


def plot_lengths(lengths: dict) -> None:
    figure, ax = _axes()
    styles = {"ctc-short": (BLUE, "-"), "attention-short": (RED, "-"), "ctc": (BLUE, ":"), "attention": (RED, ":")}
    for model, (color, line) in styles.items():
        rows = {int(n): 100 * v["cer"] for n, v in lengths[model]["by_length"].items()}
        ax.plot(sorted(rows), [rows[n] for n in sorted(rows)], "o" + line, color=color, label=model)
    ax.axvspan(3, 6, color=GREY, alpha=0.15)
    ax.set(xlabel="digits in the string", ylabel="digit errors, %", title="Shaded: the only lengths the short models saw")
    ax.legend(frameon=False)
    _finish(figure, "lengths")


def plot_clipping(trials: list[dict]) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(9.0, 3.4), sharey=True)
    for ax, encoder in zip(axes, ("gru", "rnn")):
        for t in (t for t in trials if t["encoder"] == encoder):
            ax.semilogy(np.maximum(t["loss"], 1e-2), color=BLUE if t["clip"] else RED, alpha=0.7, linewidth=0.8)
        ax.set(title=f"{encoder.upper()}: red without clipping, blue with", xlabel="step")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("loss")
    _finish(figure, "clipping")


def plot_examples() -> None:
    """One phone call through CTC, and one long string through attention."""
    from p08_saynumber.batches import collate, features
    from p08_saynumber.demo import pick_all
    from p08_saynumber.evaluate import listen, spoken
    from p08_saynumber.train import load_model
    from p08_saynumber import to_digits
    call = pick_all(store.load("margin")["chosen"])["good"]
    plot_posteriorgram("posteriorgram", call.said, np.exp(call.scores))
    model = load_model("attention-short")
    for name, wanted in (("short", True), ("long", False)):
        heard = listen("attention-short", name, 20.0, False)[0]
        k = next((i for i, h in enumerate(heard) if (h.greedy == h.said) == wanted), 0)
        batch = collate([(features(spoken(name, k, heard[k].said, 20.0, False).audio), [0])])
        written = model.write(batch.x, batch.frames)[0]
        plot_attention(f"attention_{name}", heard[k].said, to_digits(written.symbols), np.asarray(written.weights))


def make_plots() -> None:
    density, trials = store.load("density"), store.load("clipping_gru") + store.load("clipping_rnn")
    plot_margin(store.load("margin"))
    plot_density(density["rows"])
    plot_lengths(store.load("lengths"))
    plot_clipping(trials)
    plot_examples()


# ---------------------------------------------------------------- REPORT.md
def md(head: list[str], rows: list[list]) -> str:
    lines = [head, ["---"] * len(head)] + rows
    return "\n".join("| " + " | ".join(map(str, r)) + " |" for r in lines)


def _of(part: int, whole: int) -> str:
    return f"{part} of {whole}"


def headline() -> str:
    """The spec's row and the customer's row, together."""
    desk, scores = store.load("desk"), store.load("eval_ctc")
    rows = []
    for title, line, s in (("Spec: clean 16 kHz audio, 20 dB", "clean", desk["serial-clean"]["20"]),
                           ("Customer: phone line, 20 dB", "phone", desk["serial"]["20"])):
        r = s["recovery"]
        rows.append([title, pct(scores[f"serial|{line}|20"]["cer"]), pct(s["exact"]["rate"]),
                     _of(r["first"], r["one_off"]), s["hidden"]["count"], s["wrong_opened"]["count"],
                     pct(s["asked"]["rate"])])
    return md(["600 serials, 8 to 12 digits", "Digit errors", "Whole serial right", "One-digit misses put right",
               "Hidden misses", "Wrong record opened", "Caller asked a question"], rows)


def desk_table() -> str:
    desk, rows = store.load("desk"), []
    for name, title in SCHEME_NAMES.items():
        for snr in ("20", "10", "5"):
            s, r = desk[name][snr], desk[name][snr]["recovery"]
            rows.append([title, f"{snr} dB", f"{pct(s['exact']['rate'])} ({span(s['exact']['range'])})",
                         _of(r["first"], r["one_off"]), _of(r["top3"], r["one_off"]), _of(r["hidden"], r["one_off"]),
                         s["wrong_opened"]["count"], pct(s["asked"]["rate"])])
    return md(["Numbering", "Noise", "Whole serial right (95% range)", "One-off, right one first", "In the top 3",
               "Hidden", "Wrong opened", "Asked"], rows)


def scores_table() -> str:
    ctc_, att = store.load("eval_ctc"), store.load("eval_attention")
    rows = [[key.split("|")[0], "phone" if "phone" in key else "clean", key.split("|")[2] + " dB", pct(s["cer"]),
             span(s["cer_range"]), pct(s["exact"]), pct(att[key]["cer"]) if key in att else "",
             pct(att[key]["exact"]) if key in att else ""] for key, s in ctc_.items()]
    return md(["Set", "Line", "Noise", "CTC digit errors", "95% range", "CTC whole string", "Attention digit errors",
               "Attention whole string"], rows)


def lengths_table() -> str:
    saved = store.load("lengths")
    return md(["Model", "3 to 6 digits", "Whole", "8 to 10 digits", "Whole", "Never stopped"],
              [[m, pct(s["short"]["cer"]), pct(s["short"]["exact"]), pct(s["long"]["cer"]), pct(s["long"]["exact"]),
                s["long"]["never_stopped"]] for m, s in saved.items()])


def density_table() -> str:
    d = store.load("density")
    first = md(["Similar serials per caller", "Records", "One-off misses", "Right one first", "In top 3",
                "Hidden misses", "Wrong opened"],
               [[r["neighbours"], r["table"], r["one_off"], pct(r["first"] / r["one_off"]),
                 pct(r["top3"] / r["one_off"]), r["hidden"], r["wrong_opened"]] for r in d["rows"]])
    second = md(["Numbering", "Real serials one digit away", "A random wrong digit hits another record"],
                [[n, f"{a:.1f}", pct(b)] for n, (a, b) in d["schemes"].items()])
    return first + "\n\n" + second


def encoders_table() -> str:
    return md(["Encoder", "Weights", "20 dB", "10 dB", "5 dB"],
              [[n, f"{s['weights']:,}"] + [pct(s[k]["cer"]) for k in ("20.0", "10.0", "5.0")]
               for n, s in store.load("encoders").items()])


def clipping_table() -> str:
    rows = clipping_rows(store.load("clipping_gru") + store.load("clipping_rnn"))
    return md(["Encoder", "Clip", "Loss at the end, 3 seeds", "Biggest gradient", "CER, 3 seeds"],
              [[r["encoder"], r["clip"] or "off", r["ends"], f"{r['gradient']:.0f}", r["cers"]] for r in rows])


def latency_table() -> str:
    saved = store.load("latency")
    rows = [[k, f"{v[0]:.1f}", f"{v[1]:.1f}"] for k, v in saved["stages"].items()]
    return (md(["Stage, one CPU thread", "Median ms", "95th percentile ms"], rows)
            + f"\n\nReal-time factor {saved['rtf']:.4f} over {saved['calls']} calls with a median of "
              f"{saved['audio_s']:.1f} s of audio. Machine load noted before the run: {saved['busy'] or 'not noted'}.")


def write() -> None:
    """Fill the words in report_words.md with the tables, then draw the plots."""
    text = (PACKAGE_DIR / "report_words.md").read_text()
    for name, make in (("headline", headline), ("desk", desk_table), ("scores", scores_table),
                       ("lengths", lengths_table), ("density", density_table), ("encoders", encoders_table),
                       ("clipping", clipping_table), ("latency", latency_table)):
        text = text.replace("{" + name + "}", make())
    (PACKAGE_DIR.parent / "REPORT.md").write_text(text)
    make_plots()
    print("wrote REPORT.md and 7 plots")

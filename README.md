# Serialsay

Say the serial number, get the build record, while the technician is still on the line.

P8 of a 20-build voice AI portfolio: **Say Your Number**. Written with Claude Code; `CLAUDE.md` holds the rules the agent follows.

**Customer:** Factory technical-support lines at commercial equipment makers.

**The problem, in their words** (paraphrased from research notes): "The engineer asks for the serial number, then searches three systems while the technician waits on hold."

**Status:** Built. Tested on joined digit clips, not on real callers. Read "What this does not show" first.

## Results

Two rows, because the spec and the customer ask different questions. 600 invented serials, read by 56 speakers the model never heard.

| 600 serials, 8 to 12 digits | Digit errors | Whole serial right | One-digit misses put right | Hidden misses | Wrong record opened | Caller asked a question |
| --- | --- | --- | --- | --- | --- | --- |
| Spec: clean 16 kHz audio, 20 dB | 3.0% | 78.5% | 66 of 67 | 0 | 0 | 43.3% |
| Customer: phone line, 20 dB | 3.7% | 74.8% | 72 of 73 | 0 | 0 | 47.3% |

- The spec asked for at most 5% digit errors on clean audio at 20 dB.
- A record opens by itself only if the serial matches exactly **and** the recognizer is sure. Otherwise the caller gets a question. That happens in about half of all calls, which is safe but slow.
- **These clips are easier than real speech.** Each serial is made of single digits joined together. Real callers run digits together. The data has no "oh" for zero and no "double five".

## The finding: numbering matters more than hearing

A **hidden miss** is a misheard serial that matches another real machine. Nothing looks wrong.

| How serials are numbered | A random wrong digit hits another record | Hidden misses in 1,800 calls | Wrong record opened |
| --- | --- | --- | --- |
| Random, one look-alike planted per caller | 0.0% before planting | 1 | 0 |
| In runs: 0417, 0418, 0419 | 20.8% | 73 | 16 |
| In runs, with a check digit | 0.0% | 2 | 0 |

1,800 calls is 600 serials at three noise levels (20, 10 and 5 dB) on a phone line. A check digit costs one digit and no machine learning.

- **The tempting shortcut fails.** Opening the closest serial without asking opens a wrong record in 22.5% of calls. Asking first: 0.0%, with random serials.
- **The safety setting slipped a little.** We chose it on other speakers to keep wrong records at or under 0.5%. On the test calls, serials in runs came to 0.9%.

## CTC against attention

Both are written here, and both have about the same accuracy when they train on every length. Train them on 3 to 6 digits and test on 8 to 10, and CTC stays at 3.2% digit errors. Attention goes to 23.8%, because it stops too early and skips the middle.

One second of audio takes 4 ms of computing on one CPU thread (real-time factor 0.004). That was measured on 8 logical CPUs that share their physical cores with other work.

All tables, ranges and plots: `REPORT.md`.

## What is written from scratch

- **CTC:** the forward and backward tables in logs, the loss and its gradient. Checked against a list of every path, and against PyTorch.
- **Decoding:** greedy and prefix beam search.
- **RNN, GRU and LSTM steps** by hand, equal to PyTorch's layers. Training uses PyTorch's faster versions.
- **Additive attention** with a decoder that writes one digit at a time.
- **The lookup:** edit distance over a mock table of invented records.

## What this does not show

- Real callers, connected speech, "oh", "double five" or letters. Many real serials mix in letters.
- A real record system. Every serial, model and firmware version is invented.
- Time saved for the customer. The research note's 5,000 engineer hours is its own estimate.
- Streaming. This model waits until the caller stops.
- Clipping as a cure for blow-ups. No run blew up without it. It did help the GRU learn faster on two seeds of three.

## Run it

From this folder:

```
./vl -m p08_saynumber demo                                  # the guided support call, with sound
./vl -m p08_saynumber demo --serial 40155029 --snr 5        # pick what the first caller says
./vl -m p08_saynumber transcribe your.wav --lookup          # your own recording
./vl -m p08_saynumber lookup --serial 12485860              # search the mock table
./vl -m p08_saynumber train --name ctc                      # train the main model again
./vl -m p08_saynumber all                                   # rebuild every printout from trained models
./vl -m pytest p08_saynumber -q
```

Trained models are not committed. Train `ctc`, `attention`, `ctc-short`, `attention-short`, `ctc-lstm` and `ctc-conv` with `train --name` first.

`./vl` runs the shared environment of the study-track workspace on 8 of the 16 cores at low priority. Outside that workspace, use any Python 3.12 environment with numpy, scipy, librosa, matplotlib and torch (CPU), and put Speech Commands v0.02 in `data/speech_commands_v0.02`.

## Read more

- `docs/BRIEF.md`: the customer brief: what changes, the demo, the number, what not to claim.
- `docs/SPEC.md`: the full project spec from the roadmap.
- `PLAN.md`: the plan, written before the build.
- Deck: `../../study-track/tours/p08.html`
- `CLAUDE.md`: the rules the building agent follows.

## Licence

Code and docs: MIT (see `LICENSE`). Third-party data and anything derived from it keep their own licences, listed in `NOTICE.md`.

## Contributing

Commits and pull requests follow `~/Desktop/code/GITHUB-WORKFLOW.md`. Read it before any git or GitHub command.

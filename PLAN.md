# PLAN: P8 Say Your Number (Serialsay)

Status: waiting for approval. No build code exists yet. Numbers marked "checked" come from throwaway runs on 22 Dec 2026. They show what is feasible and are not results. All other numbers are estimates.

## a. Scope

**From the spec**

- CTC loss from scratch in log space: forward, backward and gradient. Checked against brute force and PyTorch.
- RNN, GRU and LSTM cells written out by hand, checked against PyTorch. They explain gates and vanishing gradients. Training uses the PyTorch layers.
- A conv + BiGRU model with CTC. Greedy and prefix beam-search decoding.
- An encoder-decoder with additive attention on the same data, with heatmaps.
- Ablations: GRU, LSTM and conv-only encoders; gradient clipping on and off.
- CER, WER, whole-string accuracy, real-time factor, noise, and length generalisation (train on 6 digits or fewer, test on 8 to 10).
- `transcribe` for any WAV file, and a write-up of CTC against attention.

**From the customer brief (wins over the spec)**

- Serials of 8 to 12 digits, digits only.
- A mock build-record table: model, build date, firmware. All invented.
- When no serial matches, an edit-distance search offers the closest ones. **The technician confirms. The search never opens a record.**
- Three headline numbers: whole-serial exact match, one-digit-miss recovery, wrong-record rate.

**What the checks say**

| Question | Checked |
|---|---|
| Speech Commands digits, official split | 31,158 train, 3,643 validation and 4,107 test clips; 2,032, 246 and 241 speakers; no speaker in two splits |
| Speakers who recorded all ten digits | 386, 46 and 56 |
| A 415,000-weight conv + BiGRU after 400 steps (7 min, one thread, busy machine), on 8 to 12 digit strings from 46 validation speakers | CER 10.5% and still falling; 91 of 192 strings fully right, 53 one edit away |
| One wrong digit lands on another real record, 2,000 serials, 20,000 random digit swaps | Random 10-digit serials 0.0%; serials numbered in runs 13.6%; the same runs with a check digit 0.0% |

Two things follow:

1. A CER of 5% or less looks reachable, but is not certain.
2. **Asking for confirmation does not remove the risk.** If a misheard serial happens to be another real serial, it is an exact match and the fallback never runs. That is where wrong records come from, and it depends on how the serials are numbered.

**Out of scope:** Mini LibriSpeech, wav2vec2 and Whisper fine-tunes, the transformer encoder and streaming CTC. `torchaudio` is not installed, so `forced_align` is replaced by a small best-path aligner of our own.

## b. Files and modules

All under `p08_saynumber/`.

| File | Role |
|---|---|
| `__init__.py`, `__main__.py`, `commands.py` | Constants; the argparse CLI |
| `ctc.py` | Log-space forward, backward, loss, gradient, brute force, best-path alignment |
| `decoders.py` | Greedy and prefix beam search |
| `cells.py` | RNN, GRU and LSTM steps by hand; gradient size against distance |
| `edit.py` | Edit distance and CER, copied from my P5 code with credit |
| `clips.py` | Digit clips: official split, silence trim, bad-clip checks |
| `make_digit_strings.py` | Strings with gaps, speed change, noise and an optional phone line |
| `batches.py` | Log-mel, padding, masks, length buckets |
| `models.py` | Conv front end; GRU, LSTM or conv encoder; CTC head |
| `attention.py` | Encoder-decoder with additive attention, teacher forcing |
| `train.py` | One training loop for both models: clipping, schedule, best checkpoint |
| `evaluate.py` | CER, WER, exact match, intervals, noise, length tests |
| `records.py` | The mock table (SQLite), serial numbering schemes, density |
| `lookup.py` | Exact match, closest candidates, the decision and its margin |
| `transcribe.py` | WAV in, digits, timings and record out |
| `faults.py`, `plots.py`, `report.py`, `demo.py`, `deck_data.py` | As in P5 |
| `tests/`, `outputs/` | Tests; captured stdout, JSON and plots |

**Interfaces kept clean for P11.** `ctc.py` and `decoders.py` import only PyTorch and NumPy. They know nothing about digits.

- `ctc_loss(log_probs, targets, input_lengths, target_lengths, blank=0)`: same argument order and shapes as PyTorch.
- `greedy(log_probs, blank=0)` and `prefix_beam(log_probs, beam, blank=0, scorer=None)`: take a time by symbols array and return label lists with scores. `scorer(prefix, symbol)` is the hook for P11's language model.

Nothing is imported from other projects.

## c. CLI

Run as `./vl -m p08_saynumber <subcommand>`. Random commands take `--seed`.

| Subcommand | Does | Main flags |
|---|---|---|
| `demo` | The guided support call | `--no-pause --no-play --serial --snr --table` |
| `ctc` | Toy example by hand, brute force, PyTorch check | `--steps --labels --trials` |
| `cells` | Gate walk-through and gradient size | `--cell rnn\|gru\|lstm --length` |
| `strings` | Build and describe the data | `--split --digits 3-8 --snr --phone --count` |
| `train` | Train one model | `--model ctc\|attention --encoder gru\|lstm\|conv --digits --minutes --clip --lr --threads` |
| `clipping` | The clipping ablation | `--clip --lr --seeds` |
| `eval` | Score a saved model | `--model --set serial\|short\|long --snr --beam --phone` |
| `transcribe` | Read one WAV file | `file.wav --model --beam --lookup` |
| `lookup` | Search the table with a typed serial | `--serial --max-edits --top --table` |
| `density` | Risk against how close the serials are | `--table --neighbours` |
| `latency` | Real-time factor | `--repeats --threads` |
| `faults`, `report`, `deck-data`, `all` | Rebuild outputs | `--only --workers` |

**Fault injections (`--inject`)**

| Fault | What it shows |
|---|---|
| `no-blank` | Without a blank, "55" collapses to "5" |
| `too-much-stride` | Fewer output frames than digits: infinite loss |
| `no-log` | Probabilities underflow on a long string |
| `no-mask` | Attention looks at the padding |
| `no-clipping` | A high learning rate makes training jump |
| `speaker-leak` | Test speakers in training: scores look better |
| `open-nearest` | The nearest record is opened without asking |

## d. Data

| Set | Use | Licence |
|---|---|---|
| Speech Commands v0.02 digits (present) | All training and test speech | CC BY 4.0 |
| Its `_background_noise_` files (present) | Noise, first part of each file for training, last part for test | CC BY 4.0 |
| FSDD (present) | One extra row: six speakers from another dataset | CC BY-SA 4.0 |

**No downloads.** The cache goes to `data/p08_cache/`, about 1 to 2 GB, and is not committed.

- Each string uses one speaker. Test serials use the 56 test speakers who recorded all ten digits.
- Gaps are 50 to 300 ms. Speed changes of up to 10% are for training only.
- The support line is a phone line, so half the training strings go through an 8 kHz, mu-law path. Scores are given for clean 16 kHz audio and for the phone path.
- "Zero" only. The data has no "oh", no "double five" and no "twenty-six".
- Joined clips are easier than real connected speech. The deck says so.

## e. Packages

**Nothing to install.** `jiwer` 4.0.0 and `threadpoolctl` 3.8.0 are present.

## f. The table and the lookup

**The table.** 2,000 invented records: serial, model, build date, firmware. Lengths 8 to 12. The model names are plain invented words.

**The decision**

| What was heard | What happens |
|---|---|
| Exactly one record, and the decoder is sure | The record opens, and the digits are read back |
| Exactly one record, but the runner-up reading is close | It asks the technician to confirm |
| No record, some within two edits | It shows up to three candidates and asks. Nothing opens |
| No record nearby | It asks for the serial again |

**The numbers**

| Number | Meaning |
|---|---|
| Exact match | All digits right, over all test calls |
| One-digit-miss recovery | Of calls with one edit wrong and the serial on file, how often the right one is offered first, and in the top three |
| Hidden misses | One-edit misses that match another record exactly, so no candidates are shown |
| **Wrong record opened** | Calls where a record that isn't the caller's opens with no confirmation |
| Not on file | One call in five. Reported: nothing opened, or a stranger's record opened |

Recovery counts a candidate as offered. It assumes that the technician picks correctly, and this build does not test that. `open-nearest` is measured once, as the trap.

**Density.** The same test calls and the same audio are looked up in several tables. Only the other records change: 0, 1, 3, 10 or 30 of them within one edit of each caller's serial. That isolates the effect of numbering. A separate set of calls uses a check digit, to show the simplest fix.

## g. Models and benchmark, fixed before the build

| Run | Trained on | Budget |
|---|---|---|
| A. CTC, GRU: the product model | 3 to 12 digits | 20 min |
| B. Attention | 3 to 12 digits | 20 min |
| C. CTC, GRU | 3 to 6 digits | 12 min |
| D. Attention | 3 to 6 digits | 12 min |
| E, F. CTC with LSTM, CTC with convolutions only | 3 to 6 digits | 12 min each |
| G. Clipping on and off, 3 seeds, high learning rate | 3 to 6 digits | About 10 min in all |

- C, D, E and F share one time budget, one data order and similar weight counts.
- Tests: 600 serials of 8 to 12 digits, each at 20, 10 and 5 dB; 300 strings of 3 to 6 digits; 300 of 8 to 10.
- Learning rate, beam width and the margin are set on validation speakers, then frozen. The test set is scored once per model.
- Intervals redraw speakers, then calls.
- Runs stop by step count, set from a short timing run, so that they can be repeated.

## h. Tests

| Criterion | Test | Risk |
|---|---|---|
| [V] CTC equals brute force, T = 5, 3 symbols, every label | `test_ctc.py` | Low |
| [V] Loss matches PyTorch, relative error < 1e-4 | `test_ctc.py`, random batches, repeats, empty labels | Low |
| [V] Gradients match, < 1e-3 | `test_ctc.py`, by autograd and by forward-backward | Low |
| Beam search with a wide beam equals brute force | `test_decoders.py` | Low |
| Hand-written cells match PyTorch | `test_cells.py` | Low |
| No speaker or noise segment crosses a split | `test_data.py` | Low |
| Padding changes no output | `test_models.py` | Medium: batch norm needs a mask |
| [E] CER ≤ 5%, unseen speakers | `test_results.py`, reads the saved run | **Medium**. xfail if missed |
| Attention on the same metrics, heatmap moves forward | `test_results.py` | Medium |
| Length results complete for both models | `test_results.py` | None: reported as measured |
| [E] CPU real-time factor < 0.1 | `test_results.py` | Low |
| [E] Clipping changes stability | `test_results.py`, loss spikes on and off | Medium: GRUs may cope without it |
| Brief: the fallback never opens a record | `test_lookup.py`, every branch | Low |
| Brief: no speech gives no serial | `test_lookup.py` | Low |

Also: table lookup is safe against SQL injection, every fault shows its symptom, and CER equals `jiwer`.

## i. The demo, about 4 minutes with sound

| Time | The user sees | The user hears |
|---|---|---|
| 0:00 | The technician on hold; three systems to search | |
| 0:20 | A serial is spoken; digits appear with their times | An unseen speaker reads a serial |
| 0:50 | The record: model, build date, firmware | |
| 1:10 | What CTC wrote: blanks, spikes, then the collapse | |
| 1:40 | A noisy call with one digit wrong: "no exact match, closest: ..." | The noisy call |
| 2:20 | A serial that isn't on file: candidates, nothing opens | |
| 2:40 | The hidden miss: the wrong digit is another real serial | |
| 3:10 | CTC against attention on a long serial | |
| 3:30 | The scoreboard | |

The noisy and hidden-miss calls are picked from real test results and labelled as picked.

## j. Deck outline

`tours/p08.html`, about 23 slides.

| # | Slide | Widget |
|---|---|---|
| 1 to 3 | Title "One digit off, on hold"; watch it run; where it fits | |
| 4 | Joined clips: how the data is made | Gap and noise sliders |
| 5 | A recurrent network, one step at a time | Step through |
| 6 | Vanishing gradients and gates | Length slider |
| 7 | Clipping | On and off |
| 8 | The alignment problem | |
| 9 | Blank and collapse | Type a path, see it collapse |
| 10 | Every path that spells "55" | Frames slider |
| 11 | The forward table | Step through |
| 12 | The gradient, and parity with PyTorch | |
| 13 | The model, and why stride has a limit | Stride slider |
| 14 | A real posteriorgram | Scrub through a call |
| 15 | Greedy and prefix beam | Beam width |
| 16 | Attention | Pick an output digit, see where it looks |
| 17 | Longer than it was trained on | CTC and attention by length |
| 18 | Results | Set and noise |
| 19 | The record lookup | Type a serial |
| 20 | How close are the serials? | Density slider |
| 21 | Break it, with the open-nearest trap | |
| 22 | Files, and defend it aloud | Reveal questions |
| 23 | Quick check | Seven questions |

## k. Compute, risks, questions, build order

**Compute**

| Work | Estimate |
|---|---|
| Training, checked at 0.88 s per batch of 16 on one thread under load | 1,500 to 2,500 steps in 20 min with several threads in a window |
| All runs in section g | About 100 min: 5 or 6 windows of 25 min or less |
| Building the string cache, 4 single-thread processes | 3 to 6 min, outside a window |
| Scoring all sets | 5 to 10 min, split into commands under 3 min |
| `latency` | 2 min, in a window |

Every script caps its threads with `threadpool_limits` and `torch.set_num_threads`, checks real CPU use, and re-checks the lock before each step. Checkpoints are saved, so a run can stop at the end of its window.

**Risks**

1. CER may end above 5%, most likely at low SNR or on the phone path. It is reported as measured.
2. Attention may need longer to learn than CTC. If it hasn't converged in its budget, the table says so.
3. Clip quality: some Speech Commands clips are cut off or mislabelled. Test clips are not hand-picked.
4. One-digit misses are a small group, so the recovery rate will have a wide interval.

**Questions**

1. **Windows.** OK to use up to 6 training windows and 1 timing window, with at least 2 minutes between them?
2. **Which score is the headline?** I suggest clean 16 kHz audio at 20 dB for the spec's 5% target, with the phone path beside it for the customer. OK?
3. **Opening on an exact match.** I suggest it opens only when the decoder is sure, and asks to confirm otherwise. OK?
4. **Table.** I suggest a headline table with one neighbour per serial on average, and the density sweep around it. OK?
5. **Edit-distance code.** I suggest copying about 60 lines from P5, so that this repo runs on its own. OK?

**Build order**

1. `ctc`, `decoders`, `cells`, `edit`, with parity tests.
2. Clips, strings, batches and the split checks.
3. Models and the training loop; overfit one batch first.
4. Runs A to G in windows. Meanwhile, the table, lookup and density code.
5. Freeze the settings on validation speakers, then score the test sets once.
6. Latency in a window.
7. Faults, demo, report, README, `NOTICE.md`.
8. Deck. Then push, open the PR and send the finish report.

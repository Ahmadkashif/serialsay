# P8 Say Your Number: report

Written by `./vl -m p08_saynumber report` from the saved results in `p08_saynumber/outputs/`. No number in a table is typed by hand.

## The two headlines

The spec asks for digit errors on clean audio. The customer needs whole serials on a phone line. Both rows matter, so both come first.

| 600 serials, 8 to 12 digits | Digit errors | Whole serial right | One-digit misses put right | Hidden misses | Wrong record opened | Caller asked a question |
| --- | --- | --- | --- | --- | --- | --- |
| Spec: clean 16 kHz audio, 20 dB | 3.0% | 78.5% | 66 of 67 | 0 | 0 | 43.3% |
| Customer: phone line, 20 dB | 3.7% | 74.8% | 72 of 73 | 0 | 0 | 47.3% |

A **hidden miss** is a misheard serial that matches another real record. Nothing looks wrong when it happens. A record opens by itself only when the serial matches exactly and the recognizer is sure. Otherwise the caller gets a question. Opened records are read back too.

## What the calls are

- Each serial is made from one speaker's own Speech Commands digit clips, joined with random gaps and speeds, then mixed with recorded noise.
- 600 serials per table. The same clips and the same noise are used at every noise level. Only the loudness changes.
- Test speakers never appear in training. The model was chosen on validation speakers, and so was the margin.
- Ranges are 95%. We redraw speakers first, then calls.
- One digit is one word, so the word error rate equals the digit error rate.

**Joined clips are easier than real callers.** People run digits together. These clips don't. There is also no "oh" for zero and no "double five".

## The support desk, by how serials are numbered

Phone line. "One-off" means the serial is on file and was heard with exactly one edit.

| Numbering | Noise | Whole serial right (95% range) | One-off, right one first | In the top 3 | Hidden | Wrong opened | Asked |
| --- | --- | --- | --- | --- | --- | --- | --- |
| random serials | 20 dB | 74.8% (66% to 82%) | 72 of 73 | 73 of 73 | 0 of 73 | 0 | 47.3% |
| random serials | 10 dB | 70.3% (61% to 78%) | 101 of 101 | 101 of 101 | 0 of 101 | 0 | 53.7% |
| random serials | 5 dB | 60.5% (52% to 69%) | 118 of 119 | 118 of 119 | 1 of 119 | 0 | 65.5% |
| numbered in runs | 20 dB | 73.3% (65% to 81%) | 74 of 92 | 74 of 92 | 18 of 92 | 4 | 49.7% |
| numbered in runs | 10 dB | 69.3% (61% to 78%) | 84 of 100 | 84 of 100 | 16 of 100 | 6 | 53.7% |
| numbered in runs | 5 dB | 60.7% (52% to 69%) | 93 of 115 | 94 of 115 | 20 of 115 | 6 | 63.0% |
| runs, with a check digit | 20 dB | 79.7% (73% to 86%) | 87 of 87 | 87 of 87 | 0 of 87 | 0 | 47.3% |
| runs, with a check digit | 10 dB | 75.0% (67% to 83%) | 92 of 94 | 94 of 94 | 0 of 94 | 0 | 51.2% |
| runs, with a check digit | 5 dB | 67.3% (59% to 76%) | 94 of 95 | 95 of 95 | 0 of 95 | 0 | 59.5% |

The random table has one planted look-alike for each caller's serial. That is a guess about a real table, so the next section changes it.

## How close are the serials?

The same 1,800 calls each time (three noise levels of 600). Only the other records on file change.

| Similar serials per caller | Records | One-off misses | Right one first | In top 3 | Hidden misses | Wrong opened |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 2000 | 293 | 100.0% | 100.0% | 0 | 0 |
| 1 | 2000 | 293 | 99.3% | 99.7% | 1 | 0 |
| 3 | 2280 | 293 | 96.6% | 97.3% | 8 | 2 |
| 10 | 6480 | 293 | 90.1% | 92.2% | 28 | 6 |
| 30 | 18480 | 293 | 62.8% | 70.0% | 112 | 32 |

| Numbering | Real serials one digit away | A random wrong digit hits another record |
| --- | --- | --- |
| random | 0.0 | 0.0% |
| runs | 18.4 | 20.8% |
| runs+check | 0.0 | 0.0% |

When machines are numbered in runs, a wrong digit often lands on another real machine. A check digit makes every single wrong digit an invalid serial. It costs one digit and no machine learning.

![Hidden misses by density](p08_saynumber/outputs/density.png)

## How sure is sure enough?

The margin is the gap between the best two readings. It is set on validation speakers, with serials numbered in runs: the smallest margin that keeps wrong records at or under 0.5% of calls.

On the test calls it did not fully hold for serials in runs: 16 wrong records in 1,800 calls, or 0.9%. With random serials, or with a check digit, no wrong record opened. The price is questions: the caller gets one in about half of all calls.

![Margin](p08_saynumber/outputs/margin.png)

## All scores

| Set | Line | Noise | CTC digit errors | 95% range | CTC whole string | Attention digit errors | Attention whole string |
| --- | --- | --- | --- | --- | --- | --- | --- |
| serial | clean | 20 dB | 3.0% | 2% to 4% | 78.5% | 3.2% | 78.8% |
| serial | clean | 10 dB | 4.2% | 3% to 6% | 71.3% | 4.4% | 71.2% |
| serial | clean | 5 dB | 6.0% | 4% to 8% | 62.2% | 6.3% | 63.0% |
| serial | phone | 20 dB | 3.7% | 2% to 5% | 74.8% | 3.7% | 76.7% |
| serial | phone | 10 dB | 4.3% | 3% to 6% | 70.3% | 5.0% | 69.7% |
| serial | phone | 5 dB | 6.2% | 5% to 8% | 60.5% | 6.9% | 60.7% |

`serial` is the headline set. `short` is 3 to 6 digits and `long` is 8 to 10.

![A phone call, frame by frame](p08_saynumber/outputs/posteriorgram.png)

## Longer strings than in training

`ctc-short` and `attention-short` saw only 3 to 6 digits. The other two saw 3 to 12. Clean audio, 20 dB.

| Model | 3 to 6 digits | Whole | 8 to 10 digits | Whole | Never stopped |
| --- | --- | --- | --- | --- | --- |
| ctc-short | 3.1% | 88.3% | 3.2% | 79.0% | 0 |
| attention-short | 3.0% | 88.7% | 23.8% | 4.7% | 0 |
| ctc | 2.6% | 90.0% | 3.2% | 79.0% | 0 |
| attention | 3.2% | 88.7% | 3.2% | 80.0% | 0 |

CTC did not notice the longer strings. Attention trained on short ones wrote at most 9 digits, usually 7. It keeps the start and the end and skips the middle. Trained on every length, attention does as well as CTC. So "attention can't handle long strings" is too strong: it can't handle lengths it never saw.

![Digit errors by length](p08_saynumber/outputs/lengths.png)

![Attention, a length it knows](p08_saynumber/outputs/attention_short.png)

![Attention, a longer string](p08_saynumber/outputs/attention_long.png)

The picture shows how digits go missing. On 502828014 it looks at both 2s at once, then at both 8s, so 2828 comes out as 28.

## Three encoders

Same strings, same number of steps, 3 to 6 digits, clean audio.

| Encoder | Weights | 20 dB | 10 dB | 5 dB |
| --- | --- | --- | --- | --- |
| GRU | 654,571 | 3.1% | 4.4% | 5.7% |
| LSTM | 868,587 | 3.3% | 3.7% | 6.0% |
| convolutions only | 665,351 | 3.6% | 4.1% | 5.9% |

## Clipping

A high learning rate (0.01), 500 steps, three seeds.

| Encoder | Clip | Loss at the end, 3 seeds | Biggest gradient | CER, 3 seeds |
| --- | --- | --- | --- | --- |
| gru | off | 1.72, 1.78, 2.26 | 12 | 83%, 84%, 81% |
| gru | 1.0 | 1.13, 1.79, 0.47 | 15 | 54%, 83%, 16% |
| rnn | off | 2.72, 2.73, 2.73 | 16 | 100%, 100%, 100% |
| rnn | 1.0 | 2.63, 2.73, 2.75 | 33 | 100%, 100%, 100% |

We expected runs without clipping to blow up. None did. The Adam optimizer already evens out the size of each step, which is our best explanation, not something we tested. Clipping still helped the GRU on two seeds of three. The plain network learned nothing in 500 steps, with or without it. In the main training run the gradient peaked in the first few hundred steps, and clipping was on throughout.

![Clipping](p08_saynumber/outputs/clipping.png)

## Two things that did not matter here

- **Beam search.** It changed almost no answers, because the network is sure of most frames. We keep it for the runner-up reading, which the margin needs.
- **Testing on training speakers.** Usually that flatters a model. Here it scored 4.2% on training voices and 3.5% on new ones (200 strings each, 10 dB). With 1,935 training voices, a new one is nothing special. The headline still uses new speakers only.

## Speed

| Stage, one CPU thread | Median ms | 95th percentile ms |
| --- | --- | --- |
| features | 2.1 | 3.0 |
| network | 18.2 | 23.0 |
| greedy | 0.1 | 0.2 |
| beam search | 2.7 | 3.8 |
| lookup | 0.8 | 2.6 |

Real-time factor 0.0037 over 60 calls with a median of 6.5 s of audio. Machine load noted before the run: cores 0-7 25% busy.

Measured with one thread on 8 logical CPUs that share their physical cores with other work on the same machine. So this is not a clean benchmark, and an idle machine should be faster. Accuracy is not affected.

This model reads the call in both directions, so it can't answer until the caller stops.

## CTC against attention, for a phone agent

**Streaming.** CTC decides frame by frame. With a one-way network it can write digits while the caller is still talking. Ours is two-way, so it waits. The attention model as built looks at the whole recording before each digit, so it can't stream without a different design.

**Alignment.** CTC gives spikes. Each one says roughly when a digit was heard, and `transcribe` prints those times. Nothing in the loss forces the spike to sit on the digit, so treat it as a hint. Attention gives a soft picture of where it looked. It moves left to right because it learned to, not because it must.

**Failure modes.** CTC tends to lose or swap a digit, and one mistake leaves the rest alone. Attention writes from its own last guess. It can lose its place, skip, repeat or stop early, and it does so most on lengths it never saw. The length table above shows how much.

**What each one assumes.** Given the audio, CTC scores each frame on its own. It does not know which digit usually comes next. For a random serial there is nothing to know. For words, a language model goes into the beam search. Attention learns such habits by itself, which helps with text and can mislead on numbers.

**The choice.** For serials on a phone line, CTC.

**The link to P5.** CTC is a hidden Markov model in new clothes. The states are the digits of the label with blanks between them. The forward table adds up every path, as in P5. The difference is that a network gives the frame scores and nobody has to say where each digit is.

## What this does not show

- Real callers, connected speech, accents beyond the dataset, "oh", "double five", or letters.
- A real build-record table. Every record is invented.
- The time the customer would save. The 5,000 engineer hours in the research note is that note's own estimate.
- A streaming recognizer.

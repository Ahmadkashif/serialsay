# P8 Say Your Number: report

Written by `./vl -m p08_saynumber report` from the saved results in `p08_saynumber/outputs/`. No number in a table is typed by hand.

## The two headlines

The spec asks for digit errors on clean audio. The customer needs whole serials on a phone line. Both rows matter, so both come first.

{headline}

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

{desk}

The random table has one planted look-alike for each caller's serial. That is a guess about a real table, so the next section changes it.

## How close are the serials?

The same 1,800 calls each time (three noise levels of 600). Only the other records on file change.

{density}

When machines are numbered in runs, a wrong digit often lands on another real machine. A check digit makes every single wrong digit an invalid serial. It costs one digit and no machine learning.

![Hidden misses by density](p08_saynumber/outputs/density.png)

## How sure is sure enough?

The margin is the gap between the best two readings. It is set on validation speakers, with serials numbered in runs: the smallest margin that keeps wrong records at or under 0.5% of calls.

![Margin](p08_saynumber/outputs/margin.png)

## All scores

{scores}

`serial` is the headline set. `short` is 3 to 6 digits and `long` is 8 to 10.

![A phone call, frame by frame](p08_saynumber/outputs/posteriorgram.png)

## Longer strings than in training

`ctc-short` and `attention-short` saw only 3 to 6 digits. The other two saw 3 to 12. Clean audio, 20 dB.

{lengths}

![Digit errors by length](p08_saynumber/outputs/lengths.png)

![Attention, a length it knows](p08_saynumber/outputs/attention_short.png)

![Attention, a longer string](p08_saynumber/outputs/attention_long.png)

## Three encoders

Same strings, same number of steps, 3 to 6 digits, clean audio.

{encoders}

## Clipping

A high learning rate (0.01), 500 steps, three seeds.

{clipping}

![Clipping](p08_saynumber/outputs/clipping.png)

## Speed

{latency}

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

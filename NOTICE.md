# Third-party material

The code and docs in this repo are MIT-licensed (see `LICENSE`). Datasets are downloaded at build time and are never committed. No audio and no trained model is committed here.

## Files derived from datasets

These files in `p08_saynumber/outputs/` hold scores, counts, plots and printouts computed from the sources below. They keep the licence of their source.

| Files | Source | Licence |
|---|---|---|
| Everything in `outputs/` except `ctc*`, `cells*`, `lookup*` and `eval_fsdd*` | Speech Commands v0.02, Pete Warden, Google, https://arxiv.org/abs/1804.03209. Digit clips and the `_background_noise_` recordings, joined and mixed by us | CC BY 4.0 |
| `eval_fsdd*` | Free Spoken Digit Dataset (FSDD), Zohar Jackson and others, https://github.com/Jakobovski/free-spoken-digit-dataset | CC BY-SA 4.0 |

No speaker codes are stored in this repo. No ESC-50 audio is used in this build.

## Code from an earlier build

`p08_saynumber/edit.py` is adapted from the edit-distance module of P5 Numerito (https://github.com/Ahmadkashif/numerito, MIT, same owner).

## In the deck, outside this repo

The deck's call clips come from Speech Commands v0.02 (CC BY 4.0), joined, mixed with noise and passed through a simulated phone line.

## Telemetry in onnxruntime

The shared environment has onnxruntime 1.31.1, which includes a client for Microsoft's telemetry collector and keeps a device ID and an event queue in `~/.cache/Microsoft/DeveloperTools/.onnxruntime/`. `./vl` sets `ORT_DISABLE_TELEMETRY=1`, so any run here that loads onnxruntime, directly or through another library, leaves it off. In a test with a fresh cache folder, that setting stopped it writing either file. Runs made before 24 December 2026 did not have it set.

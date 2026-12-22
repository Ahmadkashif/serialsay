# Serialsay

Say the serial number, get the build record, while the technician is still on the line.

P8 of a 20-build voice AI portfolio: **Say Your Number**. Written with Claude Code; `CLAUDE.md` holds the rules the agent follows.

**Customer:** Factory technical-support lines at commercial equipment makers.

**The problem, in their words** (paraphrased from research notes): "The engineer asks for the serial number, then searches three systems while the technician waits on hold."

**Status:** Not started.

## Run it

From this folder, once it is built:

```
./vl -m p08_saynumber demo
./vl -m pytest p08_saynumber -q
```

`./vl` runs the shared environment of the study-track workspace on 8 of the 16 cores at low priority. Outside that workspace, use any Python 3.12 environment with numpy, scipy, torch (CPU) and the packages in `requirements-extra.txt`.

## Read more

- `docs/BRIEF.md`: the customer brief: what changes, the demo, the number, what not to claim.
- `docs/SPEC.md`: the full project spec from the roadmap.
- Deck: `../../study-track/tours/p08.html`
- `CLAUDE.md`: the rules the building agent follows.

## Licence

Code and docs: MIT (see `LICENSE`). Third-party data and anything derived from it keep their own licences, listed in `NOTICE.md`.

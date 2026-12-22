# Serialsay

Say the serial number, get the build record, while the technician is still on the line.

P8 of the voice AI study track: **Say Your Number**. Private repo.

**Customer:** Factory technical-support lines at commercial equipment makers.

**Their pain:** "The engineer asks for the serial number, then searches three systems while the technician waits on hold."

**Status:** Not started.

## Run it

From this folder, once it is built:

```
./vl -m p08_saynumber demo
./vl -m pytest p08_saynumber -q
```

`./vl` runs the shared voicelab environment on 8 of the 16 cores at low priority.

## Read more

- `docs/BRIEF.md`: the customer brief: what changes, the demo, the number, what not to claim.
- `docs/SPEC.md`: the full project spec from the roadmap.
- Deck: `../../study-track/tours/p08.html`
- `CLAUDE.md`: the rules the building agent follows.

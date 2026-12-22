# Customer brief: P8 Say Your Number (Serialsay)

From `learning/research_notes/project-customer-briefs.md`, written 22 Dec 2026 around the user's pick. Page: https://claude.ai/artifact/QxpTtjo35z6ZncwyL9KsLu

**Scope:** Fits the spec

**Customer:** Factory technical-support lines at commercial equipment makers

**Their pain:** "The engineer asks for the serial number, then searches three systems while the technician waits on hold."

**Evidence:** Sourced industry · has estimates. Vault entry `niches/commercial-equipment-manufacturers/factory-technical-support-field-diagnosis/buy.md` in `~/Desktop/code/problem-discovery-index/problem-index/`.

## What changes in the build

- Digit strings grow to serial length (8-12 digits).
- The decoded string keys a mock build-record table (model, build date, firmware).
- When no serial matches exactly, edit-distance search over the known serials returns the closest ones.

## The demo you show

Say a serial and see the matching build record, or "no exact match, closest: ...".

## The number that answers the pain

Whole-serial exact match, and how often the edit-distance fallback recovers a one-digit miss.

## Interview line

> CTC gives me the digit string, and edit-distance search over the known serials turns a one-digit miss into the right record.

## Before saying it in public

- Real serials often mix letters and digits, but P8's data is digits only. Letters come with P13's alphanumeric set.
- The 5,000 engineer hours is the vault's estimate.

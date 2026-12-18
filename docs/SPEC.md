# SPEC — deep-svm

> **Status:** TEMPLATE. Fill this in as the deliverable of campaign
> `000-initial-build`. It is not a pre-scaffold gate, but no feature code lands
> before the canonical schema table below is complete (REPO_BUILD_GUIDE §2).

This is the **durable** design document. Campaign documents describe a piece of
work and get archived when it ends; this one is maintained for the life of the
repo, because it is the contract other repos read.

## 1. Purpose and audience

What this exists to do. Who consumes the output, and in what form.

## 2. Domain background

Enough context that someone new can follow the vocabulary. Define every
abbreviation the code uses.

## 3. Sources

| Source | Verified schema | Quirks | What it uniquely provides |
| --- | --- | --- | --- |
| | | | |

**Verify against real data, never documentation** (§2.2). For each source record
the exact column names as they actually appear including case and spacing, row
counts and subtype counts, the candidate key with proof it is unique on the real
sample, units (percent vs fraction — the most common silent corruption), and
which fields are *absent* so nobody assumes they exist.

## 4. Canonical schema

The full column table. This mirrors `src/deep_svm/schema.py`; if they
disagree, the code is right and this document is stale — fix it.

| Column | Type | In CANONICAL / DERIVED | Sources that supply it | Derivation |
| --- | --- | --- | --- | --- |
| `session_date` | date | CANONICAL | all | — |

**Natural key:** `(session_date, entity, metric)`. Proof of uniqueness on the
real sample: <paste the query and its result>.

## 5. Transforms

| Derived column | Rule | Edge cases | Tie-break |
| --- | --- | --- | --- |
| `value_rank` | descending rank of `value` within (session_date, metric) | all-null group | ties take the minimum rank |

## 6. Storage

Backend, write semantics, natural key, idempotency strategy.

## 7. Config and CLI

The flag table and the validity matrix. Keep it in step with `docs/CLI.md`.

## 8. Non-goals

What is explicitly **not** being built, and why. A non-goal written down stops a
future agent helpfully implementing it.

## 9. Open items

| ID | `[PROBE]` / question | Blocks | Proposed default |
| --- | --- | --- | --- |
| P-01 | | | |

Anything that cannot be known without touching the live external system is a
`[PROBE]` and belongs in the discovery phase of the initial-build campaign. Do
not invent a plausible value and proceed; do not block the whole build on it
either. Isolate it (§2.3).

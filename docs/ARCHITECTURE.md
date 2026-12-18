# Architecture

<!-- Replace the specifics. Keep the shape: the flow, the boundaries, and WHY
     each boundary is where it is (REPO_BUILD_GUIDE §9.1). -->

## The flow

```text
  sources/*.py          transforms.py          storage/writer.py
  ┌──────────┐          ┌──────────┐           ┌──────────┐
  │  parse   │          │  derive  │           │  upsert  │
  │  rename  │  ──────► │  in one  │  ───────► │  on KEY  │
  │  type    │          │  order   │           │  idempot.│
  └──────────┘          └──────────┘           └──────────┘
   CANONICAL              +DERIVED              PUBLISHED
        ▲                      ▲                     │
        │                      │                     ▼
   schema.py  ◄── single source of truth ──►   data/*.parquet
                                                     │
                     pipeline.run(cfg) sequences all of the above
                     run.py does nothing but build cfg and call it
```

## The four boundaries, and why

**Source → canonical.** Sources are dumb on purpose (§4.2). If the file path and
the API path each computed their own derived column, they *will* eventually
disagree, and it surfaces months later as a wrong number in a model. One
derivation, shared, in `transforms.py`.

**Canonical → published.** `schema.py` names three sets: what a source must
produce (`CANONICAL`), what derivation adds (`DERIVED`), and what is written and
read by consumers (`PUBLISHED`). Keeping them separate lets validation be strict
at both ends: a source cannot smuggle in a derived column, and a missing
derivation is caught at the write rather than by a consumer three repos away.

**Config → everything.** Validation happens once, in `config.py`, at the
boundary (§5.2). Downstream code receives a `Config` it trusts and never
re-checks. The resolved values are echoed at the start of every run, because
resolution the user cannot see is resolution the user cannot check.

**Storage backend.** Nothing outside `storage/` knows where data physically
lives, so migrating to a warehouse is a config change rather than a code change
(§1.5). Targets are *named* in `settings.yaml`; there is deliberately no flag
that accepts a raw path, because a raw path on the command line is how
production gets clobbered.

## Invariants

| Invariant | Enforced by |
| --- | --- |
| No null in any `KEY` column | `schema.validate` |
| No duplicate rows on `KEY` | `schema.validate` |
| Every row names its source in `provenance` | `schema.validate` |
| Writing the same frame twice leaves the store identical | `tests/test_writer.py` |
| A present-but-unparseable value raises rather than becoming null | `schema.conform` |
| An omitted window means one session, not all history | `config.resolve_window` |

## What is deliberately not here

<!-- Non-goals, with reasons. A non-goal written down stops a future agent
     helpfully implementing it. -->

- No warehouse backend yet. `get_backend` raises for non-local kinds rather
  than half-implementing one, because a stub that silently wrote locally would
  be worse than an error.

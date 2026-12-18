# Architecture

## What runs today

```text
run.py + config/{settings,domain}.yaml → config.build_config → Config
  build → pipeline.run → DemoSource.fetch → validate CANONICAL
        → transforms.apply_all → conform PUBLISHED → writer.upsert
  show  → named backend → writer.read → head
                           ↕
                  data/observations.parquet
```

The CLI parses flags. Config resolves relative paths from the checkout and
rejects unknown targets and invalid windows. The source supplies typed rows.
Transforms own ranking so a second source cannot change its definition.
Schema conformance casts and orders columns. Validation checks names, order,
keys and provenance. The local writer merges on the demo key and sorts.
See the [implemented contract](SPEC.md#4-canonical-schema).

## Planned comparison

```text
versioned query generator → immutable queries ┬→ Fourier reference + refinements
                                             ├→ independent engine + FD checks
                                             └→ frozen candidate predictions
reference diagnostics → per-output eligibility → keyed comparison → slice report
```

The numerical reference must run without any model. Independent checks cannot
reuse the primary characteristic function. A solver failure stays visible in
the counts. A stable price alone cannot qualify a derivative.

The training path draws its own collocation points and sees no reference
labels in the physics-only experiments. Validation selects models. Seal test
inputs and targets separately from training and tuning. Diagnostic grids
intentionally overrepresent the strike and have their own scores.

Discovery belongs in executable probes. After schema review, reusable numerical
logic belongs in tested package modules. Source adapters only parse, rename
and type. Frame derivations live in transforms.py. Keep the demo store apart
from immutable experiment records. See the [Phase 0 contract](campaigns/2026-12-phase0/01_TARGET_STATE.md).

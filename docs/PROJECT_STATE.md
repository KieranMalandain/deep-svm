# PROJECT_STATE

> The handover document. Whoever picks this up next — human or agent — reads
> this first. Keep it current; a stale state document is worse than none,
> because it is trusted.

**Last updated:** <YYYY-MM-DD> by <name / model>

## Next action

<One sentence. The single most useful thing to do next. Not a list.>

## Status at a glance

| Item | State | Reference |
| --- | --- | --- |
| Scaffold | GREEN | generated from kml-repo-template (see .copier-answers.yml) |
| Canonical schema | OPEN | `docs/SPEC.md` §4 not yet filled in |
| Sources | OPEN | only the synthetic `demo` source exists |
| Storage | GREEN | local parquet, idempotent |
| Tests | GREEN | `uv run python scripts/check.py` |
| CI | GREEN | `.github/workflows/ci.yml` |

## Open

- [ ] Fill in `docs/SPEC.md` §4 (canonical schema) against a real sample.
- [ ] Replace `sources/demo.py` with the first real source.
- [ ] Commit a real fixture under `tests/fixtures/` and assert its exact counts.

## Unverified assumptions

<Anything believed but not measured. Label guesses as guesses (§13.8).>

## Superseded

<When this file grows unwieldy, archive it as PROJECT_STATE_<date>.md, start a
fresh one, and say here what it supersedes (§9.3).>

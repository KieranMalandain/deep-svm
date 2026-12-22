STATUS: AMBER
PROCEED: YES-WITH-CAVEATS
BLOCKED-ON: NONE
SUMMARY: Release docs corrected and v1.0.0 changelog and PR drafted; seeds 29/43 and V2-B are still pending.

# B15 — Make every live document true for a v1.0.0 release

| | |
| --- | --- |
| **Branch** | `phase-b/B15-release-docs` |
| **Agent / date** | Claude Sonnet 5.6, 2026-12-21 |
| **Commits** | 1 |

## 1. What was done

Documentation only. README rewritten around one B11 figure; `CHANGELOG.md` gained the model-version rule
and the v1.0.0 draft; [PR draft](../PR_v1.0.0.md) added; stale statements fixed in SPEC, ROADMAP,
PROJECT_STATE, CLI, SETUP, the GPU runbook, the Phase B README and `scripts/README.md`.

## 2. Definition of Done (the task's work items)

- [x] Live documents read and corrected (section 4). No `CITATION` file exists.
- [x] README: purpose, what v1.0.0 reproduces, what is wrong, what is next, one figure.
- [x] Version rule stated once in the changelog header, with pointers.
- [x] v1.0.0 changelog draft with the interface-change check.
- [x] PR draft.
- [x] Historical records and the research plan untouched.
- [x] No `src/`, config, test, lock or version change. `sealed_inputs` not opened.

## 3. The gate

```text
PASS  lockfile        0.0s
PASS  ruff lint       0.5s
PASS  ruff format     0.1s
PASS  pyrefly         1.3s
PASS  pytest         91.0s
All gates passed.   (307 passed, 3 deselected, 1 warning)
```

## 4. What was false or stale

| Document | Statement | Change |
| --- | --- | --- |
| README | "in progress", "more seeds are running"; no statement that the model must not be used; no version rule | Rewritten |
| CHANGELOG | Nothing tied tags to model versions; no release entry | Header rule and draft |
| SPEC | Status listed only the reference and scoring code; layout missed the model, training and labels; §8 followed the old plan order; §9 pointed to closed Phase 0 questions | Corrected |
| SPEC §7 | `probe_reference.py --replay` presented as runnable | It fails (`saved suite or engine differs from current config, code or lock`); limit stated |
| ROADMAP | L-BFGS "cut the loss 4–5 times" (measured 3.7 and 5.3); KΓ omitted that it is worse than zero at the money; separate-from-tags wording | Corrected |
| PROJECT_STATE | B11 and B15 shown as to do; "the model is payoff + c_b" | Corrected |
| Phase B README | "`v0.3.0` is tagged on `main`"; rc3 and rc4 missing; "pinned to c_b" | Corrected |
| GPU runbook | Final tag `v0.3.0`; 2 GB per run in one place and 5 GB in another (B05 measured 3.45 GB) | Corrected |
| CLI | Title covered only reference and evaluation; did not say which commands need data that is not in git | Corrected |
| SETUP, scripts README | Missing the data note and the non-probe drivers | Added |

## 5. Commands run

On this Mac, at most 3 threads: `run.py --help`, `reference`, `score` (reference output against itself),
`train` on the smoke config plus a resume, `checkpoint-diff` (bit identical), `jump-check` (within
tolerance), `preflight --device cpu` (`MAC-DRY-RUN`, no FAIL), `pilot_mac.sh --dry-run`,
`verify-validation` (exits 2: no local data, as expected), `probe_reference.py --replay` (fails, above).
A relative-link and anchor check over tracked Markdown found nothing broken.

## 6. Caveats and what could not be verified

- **Pending B14 and V2-B.** Marked in the changelog draft and PR draft; README and PROJECT_STATE name them.
- Not run: `eval`, the label commands, the findings' reproduction commands, anything on a GPU, Colab or
  Bouchet, and external links.
- That `--replay` works at `482c465` is inferred from the matching lockfile hash, not run.
- The model-version wording in the changelog header is new policy text for Kieran to accept. How an
  interface break without a model change would be numbered is not settled.

## 7. Observations (outside this task)

- The public repository has no licence file.
- `pyproject.toml` describes "O(1) option pricing"; reword it with the version bump.
- `scripts/probe_reference.py --replay` could compare numbers without requiring the old lock hash.
- `docs/campaigns/README.md` says merged campaigns move to `docs/archive/`; Phase 0 and A have not (Phase 0
  manifests are read by code). `AGENTS.md` was not edited.

## 8. Questions raised

NONE.

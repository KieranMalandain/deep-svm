STATUS: GREEN
PROCEED: YES
BLOCKED-ON: NONE
SUMMARY: Docs synced to git: Colab plan, task table with merge SHAs, Q-B02 answer, runbook for both platforms, links resolve.

<!--
The four lines above are MACHINE-READ by the next agent. Keep them as the first
four lines of the file, one per line, in this order, with these exact key names.
-->

# B08 — Docs and repo-state sync before the Colab production runs

| | |
| --- | --- |
| **Branch** | `phase-b/B08-docs-sync` |
| **Agent / date** | Claude Sonnet 5.5, 2026-12-21 |
| **Wall clock** | well under budget (1.5 h) |
| **Commits** | 1 |

---

## 1. What was done

Docs only. The Phase B README task table now carries merge SHAs from `git log --merges` and the Colab plan
(B09, B05, B05M, seeds 29 and 43, Gate B). `PROJECT_STATE.md`, `QUESTIONS.md`, `BOUCHET_HPC.md` (now the GPU
runbook for both platforms, filename kept), `CLI.md`, `ARCHITECTURE.md`, `README.md`, `AGENTS.md`, `SETUP.md` and
`CHANGELOG.md` were corrected. Five broken relative links in Phase A result files were fixed.

---

## 2. Definition of Done

- [x] Every stale item found is fixed or listed with the reason it was left (section 4).
- [x] Every relative link in the touched files resolves (section 4, link check).
- [x] `scripts/check.py` is green, table below. This file follows the template.

---

## 3. The gate

```text
PASS  lockfile        0.0s
PASS  ruff lint       0.4s
PASS  ruff format     0.1s
PASS  pyrefly         1.5s
PASS  pytest        134.3s
All gates passed.   (278 passed, 3 deselected)
```

---

## 4. Measurements

**Stale items.**

| Item | Where | Outcome |
| --- | --- | --- |
| Task table: B01–B04M, B06C, B07 not shown as merged; B06C/B07 missing; B04/B05 rows said Bouchet | Phase B README | Fixed (SHAs `fe2638c`, `a0f158d`, `518cd78`, `297b0ee`, `44a8af8`, `7712bcc`) |
| "Bouchet is the production platform" | Phase B README, PROJECT_STATE, BOUCHET_HPC | Fixed: Colab A100 from a pinned tag, Bouchet an option |
| Pre-release tags `v0.3.0rc1`/`rc2` and who tags | Phase B README, AGENTS.md | Fixed |
| Q-B02 answered but "Blocks: nothing yet", evidence link "once B03 merges" | QUESTIONS.md | Fixed; platform consequence recorded; Q-B01 marked OPEN |
| "Next action" described Gate A, A06 awaiting review, Bouchet first | PROJECT_STATE | Rewritten |
| "nothing has run on CUDA" | PROJECT_STATE | Fixed (B06C) |
| A05/B03 "on its task branch"; B04M, B06C, B07 missing | PROJECT_STATE Open list | Fixed |
| "Phase A cleared; epic PR awaits Kieran" | PROJECT_STATE | Fixed: PR #6 merged, `v0.2.0` |
| README says Phase A and "Branch from epic/phase-a" | README.md | Fixed |
| AGENTS.md Git section covered only Phase A | AGENTS.md | Fixed (Phase B substitutions) |
| `checkpoint-diff` cited as BOUCHET_HPC.md "section 3" (it is section 6) | ARCHITECTURE.md | Fixed |
| Undocumented: `model.base`/`model.epsilon` YAML semantics, `pilot_mac.sh` `RUNS`/`OUT_ROOT`/`--stop`, preflight off Slurm | CLI.md | Fixed |
| Colab section had no cost, tag pin, Drive/tarball, or Mac-side evaluation; mentioned only rc1 numbers | BOUCHET_HPC §10 | Fixed |
| iCloud repo location and `~/deep-svm-runs/` | SETUP.md, PROJECT_STATE, CLI.md | Fixed (paths only) |
| `run.py:203` help text says "BOUCHET_HPC.md section 3" (should be 6) | code | Left: docs-only task. Add to a code task |
| `scripts/colab_preflight_notebook.py` docstring still says tag `v0.3.0rc1` | code | Left: docs-only; noted in runbook §10 |
| Phase A broken links: A02/A03/A04 result files (5 links to `findings/…`, `campaigns/…`, `BOUCHET_HPC.md`, quoted from PROJECT_STATE rows) | Phase A results | Fixed (prefix `../../../`); nothing else in Phase A touched |
| `docs/campaigns/_TEMPLATE/README.md` link to `tasks/A1_example.md` | template | Left: intentional placeholder |
| Research plan | `docs/deepsvm-research-plan.md` | Not edited. A grep for Bouchet, Colab, Slurm and HPC finds nothing, so nothing in it is stale on platform. Not otherwise audited |

**B09 and B05** are described from the B08 spec, not from a task file (B09.md does not exist yet), and the table
says "Not yet specified".

**Link check** (a throwaway script outside the repo, relative markdown links and `.md` anchors, code fences skipped):
0 broken across every tracked `.md` except `docs/REPO_BUILD_GUIDE.md` and `_TEMPLATE/`, including all touched files.

---

## 5. What was ruled out, and by what evidence

- Editing `scripts/colab_preflight_notebook.py` or `run.py` for the two stale strings: out of scope (docs only).
- Compute-unit figure: used 5.7 (measured, B06C findings: 2,142 s at 9.59 units/h); the task's "6–7" is kept as the budget.

---

## 6. Caveats

None.

---

## 7. Observations

- The two stale code strings above need a small code task.
- Result-file statuses were read from the 4 header lines of each `B*_result.md`; the pilots' "still running" state comes from the task brief, not from git.

---

## 8. Questions raised

NONE

---

## 9. Commits

See `git log epic/phase-b..HEAD`.

---

## 10. Files changed

See `git diff --stat epic/phase-b...HEAD`.

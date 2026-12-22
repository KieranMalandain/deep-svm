STATUS: GREEN
PROCEED: YES
BLOCKED-ON: NONE
SUMMARY: Mac pilot configs and detached launch script ready, tested; forecast 3.0-14.0 h per run at 1.1-6.2 closures/iter.

<!--
The four lines above are MACHINE-READ by the next agent. Keep them as the first
four lines of the file, one per line, in this order, with these exact key names.
Everything below is for humans.
-->

# B01 — Mac CPU pilot setup (seed 17, R and B, truncated L-BFGS)

| | |
| --- | --- |
| **Branch** | `phase-b/B01-mac-pilot` |
| **Agent / date** | Sonnet 5.5, 2026-12-20 |
| **Wall clock** | about 40 min (budget: 1.5 hours) |
| **Commits** | 1, listed below |

---

## 1. What was done

Added `config/pilot_cpu_{r,b}.yaml` (baseline recipe; only `device`, `lbfgs.iterations`, `lbfgs.segment` changed), `scripts/pilot_mac.sh` (detached launch, `--dry-run`, `--stop`, dirty-tree refusal, resume) and `tests/test_pilot_configs.py`. Nothing in `src/`, the lock, the baselines, seeds, optimizer or loss changed. The pilot was NOT launched.

---

## 2. Definition of Done

- [x] **Configs.** Pilot R/B differ from each other in the x warp only, and from their baselines only in `device: cpu`, `lbfgs.iterations: 500`, `lbfgs.segment: 50` (plus comments). Tests compare parsed dicts. Baseline fingerprints unchanged: `baseline_r` `9425c881`, `baseline_b` `cf57ec5b` (pinned in a test).
- [x] **Launch script.** `nohup … &` then `disown` per run, each wrapped in `caffeinate -i`; `OMP_NUM_THREADS`/`MKL_NUM_THREADS` = `THREADS` (default 4); runs in `data/b01_pilot/{R,B}/` with `train.log` beside them; `--resume-latest`; refuses a dirty tree (also on `--dry-run`); refuses a second copy of a live run; prints PIDs and the stop command. `bash -n` passes; `--dry-run` and a fake-`uv`/`caffeinate` start/stop test run in `tests/test_pilot_configs.py`.
- [x] **Timing.** See section 4.
- [x] **Gate and result.** Section 3.

---

## 3. The gate

```text
254 passed, 3 deselected, 1 warning in 96.65s (0:01:36)
PASS  lockfile        0.0s
PASS  ruff lint       0.5s
PASS  ruff format     0.1s
PASS  pyrefly         1.1s
PASS  pytest         97.8s
All gates passed.
```

---

## 4. Measurements

Timing sample: temp copies of the pilot configs in scratch (20 Adam steps, 5 L-BFGS iterations, segment 5), R and B concurrently, 4 threads each, M-series Mac, torch 2.16.0 CPU float64. The machine was shared: load average was 35 at launch (a parallel task), 6.7 at the end, so these numbers are probably pessimistic.

| | R | B |
| --- | --- | --- |
| Adam wall (20 updates) | 4.46 s | 4.55 s |
| **s / Adam update** | **0.223** | **0.228** |
| L-BFGS wall (5 iterations) | 104.2 s | 108.3 s |
| closure evaluations | 7 | 7 |
| **s / closure** | **14.9** | **15.5** |
| setup / validation / checkpoint | 2.4 / 0.3 / 0.05 s | 2.4 / 0.3 / 0.05 s |
| peak RSS | 897 MB | 998 MB |

The sample measured 1.4 closures per iteration (7 for 5; this includes the initial evaluation, so it is not a steady-state estimate; hundreds of iterations are what the pilot is for).

Pilot wall-time forecast (500 L-BFGS iterations, B timings as the slower of the pair, 10,000 Adam updates = 38 min; RAR events, 20 of them, not measured and not included: the sample was too short to reach one):

| closures / iteration | L-BFGS | Adam + L-BFGS |
| --- | --- | --- |
| 1.1 | 2.4 h | **3.0 h** |
| 2.3 | 5.0 h | **5.6 h** |
| 6.2 | 13.3 h | **14.0 h** |

## 5. What was ruled out, and by what evidence

Nothing was ruled out. `chunk_size` is left at the baseline's 2048 (no override), so the config fingerprint is the baseline's plus the three allowed edits.

---

## 6. Caveats

- Timing was taken under heavy load from a parallel task, so s/closure may be overstated. The forecast excludes RAR cost (about 20 events, each scoring 50,000 candidates); expect a small addition.
- `THREADS` can differ between start and resume without changing the fingerprint, but BLAS summation order then changes, so resumed trajectories need not be bit-identical.

---

## 7. Observations

- The Mac cannot sleep-proof against a lid close; `caffeinate -i` only blocks idle sleep.

---

## 8. Questions raised

NONE

---

## 9. Commits

See `git log epic/phase-b..HEAD`.

## 10. Files changed

```text
config/pilot_cpu_b.yaml, config/pilot_cpu_r.yaml, scripts/pilot_mac.sh,
tests/test_pilot_configs.py, docs/campaigns/2026-12-phase-b/results/B01_result.md
```

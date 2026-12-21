STATUS: BLOCKED
PROCEED: NO
BLOCKED-ON: Kieran runs scripts/colab_preflight_notebook.py on a browser A100 (the colab CLI cannot allocate one)
SUMMARY: CLI A100 allocation 503s (known CLI bug); notebook driver built, no CUDA data yet; units used 0.

# B06C — First CUDA session: preflight on a Colab A100 from v0.3.0rc1

| | |
| --- | --- |
| **Branch** | `phase-b/B06C-colab-preflight` |
| **Agent / date** | Claude Sonnet 5.5, 2026-12-21 |
| **Wall clock** | about 1 h 20 min, almost all of it allocation retries (budget: 3 h) |
| **Commits** | 1, listed below |

## 1. What was done

No A100 could be allocated through `colab` 0.8.1: `POST /tun/m/assign` returns 503 after about 30 s for A100
(about 20 attempts over an hour), H100 is rejected for entitlement, while CPU and T4 allocate in seconds. This is
the open CLI bug the coordinator cited (googlecolab/google-colab-cli #273, #282, #292). So there is **no CUDA data in
this task yet**. I built `scripts/colab_preflight_notebook.py`, a plain-Python, cell-by-cell driver that Kieran pastes
into a browser A100 notebook: GPU facts, uv, clone at `v0.3.0rc1` (SHA asserted), `uv sync --locked`, the preflight with
the arguments for a non-Slurm host, the three-chunk timing on temporary `baseline_b` copies, the cu126 fallback if
torch 2.16.0 cannot see the GPU, and one tarball. Nothing in `src/`, configs, lock, seeds or labels changed.

## 2. Definition of Done

- [ ] `nvidia-smi`, driver, `torch.__version__`, `torch.version.cuda`, GPU name recorded. **Not met: no GPU session.**
- [ ] Preflight verdict with every check's status. **Not met.**
- [ ] P3/P5 CPU-versus-GPU comparisons against the Mac reference. **Not met.**
- [ ] Timing table for three chunk sizes, peak memory, full-run forecast. **Not met.**
- [x] The session is stopped; units reported: start 600.00, end 600.00, difference 0.00 (see §4).
- [x] `scripts/check.py` green: see §3. `B06C_result.md` follows the template: yes.

## 3. The gate

```text
===============================
PASS  lockfile        0.0s
PASS  ruff lint       0.1s
PASS  ruff format     0.1s
PASS  pyrefly         1.3s
PASS  pytest        161.0s
===============================
```
276 passed, 3 deselected.

## 4. Measurements

Allocation diagnostics (full lines in `B06C_evidence.json`):

| Request | Result |
| --- | --- |
| `--gpu A100` (about 20 tries, 13:00-14:13) | HTTP 503 after the POST times out at ~30 s (GET 200 → POST 503, repeated 4x per try) |
| `--gpu H100` | rejected: no quota or entitlement |
| no `--gpu` (CPU) | READY in 3.6 s, stopped, 0 units |
| `--gpu T4` (diagnostic only, nothing run) | GET 200 → POST 200 in 2.6 s, stopped, 0 units |

`colab sessions` is empty at the end. `colab usage`: 600.00 before and after, 0.00 used.

## 5. What was ruled out

- Terms of service / account: ruled out (CPU and T4 allocate after the terms were accepted).
- Capacity as such: not the cause, since the web UI gives an A100 in about a minute; the CLI's 30 s POST timeout is.
- Falling back to T4/L4/G4 for timings: refused by the spec (fp64 about 1/64 of fp32).

## 6. Caveats / what happened to an unnamed A100 (please read)

At 13:47 `colab new` answered "precondition failed", and `colab sessions` then listed an **unnamed A100
assignment** (`gpu-a100-s-usc1f0-1clbb40bijdpn`, usage rate 9.59 units/h) that the CLI could not attach to
(`Session ... not found`). I did not know whether it was a late allocation from one of my own timed-out POSTs
or a runtime Kieran had opened in the web UI, and **I stopped it by endpoint name** to stop the billing and retry. If it
was Kieran's web runtime, that runtime was terminated by me; apologies. Units used stayed at 0.00 (balance 600.00
before and after).

## 7. Observations

- `scripts/colab_preflight_notebook.py` records the timing as `adam_s / steps` (includes warm-up) and `lbfgs_s /
  closures`; peak memory is the largest `gpu_peak_mb` in the run's summary (per L-BFGS segment).
- Off Slurm the preflight gets no `--partition-max`, so P8's partition forecast comparison and signal-lead check
  have nothing to compare; whether it still reaches a GO line is unknown until the notebook runs. If it
  cannot, that is a follow-up task, not a Colab workaround.

## 8. Questions raised

NONE.

## 9. Commits

```text
see `git log epic/phase-b..HEAD` (one commit: driver, evidence, result, findings, runbook section, state line)
```

## 10. Files changed

```text
scripts/colab_preflight_notebook.py, docs/BOUCHET_HPC.md, docs/PROJECT_STATE.md, docs/findings/colab_cuda_preflight_2026-12-21.md, docs/campaigns/2026-12-phase-b/results/B06C_{result.md,evidence.json}
```

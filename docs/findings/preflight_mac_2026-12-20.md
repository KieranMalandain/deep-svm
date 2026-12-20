# A06 · What the Mac verified before Bouchet · 2026-12-20

A06 turns the [CUDA-readiness review](cuda_readiness_review_2026-12-20.md) into code and gives the
first Bouchet session one command, `run.py preflight`. Bouchet is unreachable for several days, so
everything below was built and tested on the Mac (macOS arm64, torch 2.16.0, float64 CPU). **No
check in this file ran on CUDA.** Each claim says where it was verified:

- **Mac CPU**: real code on the real device the Mac has, float64.
- **MPS**: the same code on the Mac GPU in float32, with `torch.float64` patched to `float32` in a
  scratch driver (MPS has no float64; the scratch drivers are not committed). It catches device
  placement and API errors. It proves nothing about numerics, so every tolerance check fails there
  by design (for example `N[exp x]` came out 7.5e-8, a float32 number).
- **mock**: CUDA-only branches driven with monkeypatched `torch.cuda` queries, or fake `uv`,
  `scontrol`, `nvidia-smi` and `flock` programs on `PATH`.
- **untested on CUDA**: written, reasoned about, not run anywhere.

## 1. Q-A03: Delta at x = 0

Convention (Kieran, 2026-12-20): model Delta at x = 0 is (Δ(0⁻) + Δ(0⁺))/2, which for Eq. 10 is
S(0) + ½; every Delta slice is reported with and without the x = 0 rows; price and KΓ unchanged.

- `train/evaluate.delta_one_sided_limits` differentiates the model's smooth correction plus each
  side's own payoff branch (0 and `expm1`). It never reads `model.payoff` or its `>` tie-break and
  contains no 0.5. `predict(..., x0_delta="midpoint")` applies it to x = 0 rows with τ > 0.
- `tests/test_x0_convention.py`: the midpoint equals S(0) + ½ with S(0) differentiated independently
  (1e-13); equals the mean of the model's real forward at x = ±1e-9 (1e-7);
  `test_pointwise_autodiff_at_x0_is_the_left_limit` **fails if the tie-break flips to `>=`**, and
  the next test patches `payoff` to `>=` to show it fails that way (pointwise becomes the right limit)
  while the derived midpoint stays put; KΓ at −1e-9, 0 and +1e-9 agree to 1e-7 and both payoff
  branches give exactly 0 at x = 0; the scorecard has a `<slice>_excl_x0` Delta row for every
  slice, and none for u or KΓ.
- Scorecard names: `<slice>` keeps the x = 0 rows (carrying the midpoint), `<slice>_excl_x0`
  removes them, Delta only (`scorecard.EXCLUDE_X0_SUFFIX`). `eval` summaries gain
  `conventions` and `kink_rows.delta_x0_pointwise_pre_a06`. **Schema:** only added rows and keys;
  every pre-A06 slice name and field keeps its meaning, so scorecards written earlier stay
  readable. What changed is the VALUE of Delta at x = 0 rows: an old scorecard charged them the
  pointwise (left-limit) value, so old Delta numbers in slices containing x = 0 (headline, atm) are
  not comparable with new ones. The `excl_x0` slices are comparable with the old numbers.

Measured on the untrained A04 smoke checkpoint against the A02 labels (Mac CPU; the model is
untrained, so only the old/new contrast is informative):

| Quantity | Pre-A06 (pointwise) | A06 (midpoint) |
| --- | ---: | ---: |
| x = 0 Delta, mean abs error, 3,891 eligible rows | 0.6087 | **0.1087** |
| x = 0 Delta, max abs error | 0.7875 | **0.2875** |
| headline `atm` Delta MAE / `atm_excl_x0` | 0.4915 / n.a. | 0.3248 / 0.4329 |
| headline `headline` Delta MAE | 0.0570 | 0.0520 |
| headline Delta MAE, wings (no x = 0 rows) | 0.0437 | 0.0437 (identical) |
| headline u MAE, KΓ MAE | 0.019410, 0.27807 | 0.019410, 0.27807 (identical) |
| dense-strike Delta MAE `headline` / `headline_excl_x0` | 0.4617 | 0.4571 / 0.4603 |

The old x = 0 row reproduces Q-A03's 0.609 / 0.788, which checks the harness. The midpoint removes
the structural ~½ at x = 0 but not the genuine near-strike error of an untrained model; after
training, S(0) ≈ Δ_true − ½ makes the midpoint error small.

## 2. What was verified, and where

| Item | Mac CPU | MPS (float32) | mock | untested on CUDA |
| --- | --- | --- | --- | --- |
| CPU smoke stays bit-identical to the A04 reference | **all 8 checkpoints of `data/a04_smoke/uninterrupted`, every leaf, max abs 0.0** (A06 hashes stripped); and a default test pins TINY-config fingerprints produced by the A04 code | | | |
| SIGUSR1 stop at a safe point and bit-identical resume | in-process real signals at 4 points (after an Adam update, at a RAR update, an update with no regular checkpoint, between L-BFGS segments); a subprocess with the real exit code 75; a signal raised inside a closure is deferred | stop at update 30 and resume: bit-identical | fake `uv` forwards to the PID file and the script requeues | the real Slurm `--signal=B:USR1@600` delivery and its timing |
| Slurm script | `bash -n`; placeholder guard; exit-code routing | | fake uv/scontrol/nvidia-smi/flock harness | `uv sync --locked --offline`, a real `scontrol requeue`, `--gres` typed GPU, the whole thing on Slurm |
| Provenance | git checkout and `git archive` export without `.git` (test builds a repo, tags it, archives it) | | | driver, CUDA, cuDNN, GPU, MIG, Slurm fields (only the code paths; values come from `nvidia-smi` and `torch.cuda`) |
| Determinism (I4) | CPU unchanged (fingerprints) | | CUDA requires `CUBLAS_WORKSPACE_CONFIG` and calls `use_deterministic_algorithms(True)` (asserted on a recording stub) | whether any op raises under deterministic mode on CUDA; the preflight P2 row reports it |
| `checkpoint-diff` modes | tests perturb a real checkpoint: 1e-12 passes resume, 1e-6 fails; counters, stage, RNG, pools and RAR hashes fail in every mode; L-BFGS `t`, `d`, trial rows are reported only; cross-device ignores device, config hash and CUDA RNG | resume vs uninterrupted | | a real CUDA-vs-CUDA resume |
| OOM (I8) | | | `torch.OutOfMemoryError` raised by a patched `evaluate_loss`: `oom.json`, exit 3 through the CLI, exactly the pre-failure checkpoints and none from the handler | `torch.cuda.memory_summary()` contents |
| RAR hashes (I9) | recorded and deterministic | | | the cross-device tie behaviour they audit |
| CUDA RNG restore (N5) | | | fewer visible GPUs than saved: restores `min` | a real multi-GPU restore |
| Resume loads to CPU (N1) | spy on `load_checkpoint` | | | the Adam-step host-sync saving on a GPU |
| fsync after replace (N6) | event order file fsync, replace, directory fsync; EINVAL tolerated, EIO raised | | | behaviour on Lustre or GPFS |
| `jump_table` on a non-CPU model | | ran (it had a CPU-only assumption: rows drawn on CPU; fixed) | | |
| Preflight P0, P1 (Python flock, atomic write), P3, P5 (CPU stand-in), P9, P10 | the dry run below | | | P0 driver/CUDA/MIG, P1 shell `flock` (no `flock(1)` on macOS), P2, glibc |
| Preflight P4, P6, P7, P8 logic | P4 with CPU on both sides, P6-P8 on a CPU device with a tiny baseline (chunk choice, forecast, `--time`, partition limit, segment-vs-lead) | the same code ran on MPS: no placement or API error | memory queries wrapped so CPU stands in | everything numerical or timed on a GPU |

What none of this shows: that torch 2.16.0 cu13 imports on Bouchet, that deterministic mode raises
nothing, that fp64 throughput, chunk-size trade-offs and memory are what the inference in the A04
findings says, that `flock` works on the scratch filesystem, or that the signal arrives when Slurm
says it will. That is the job of the first session, and why it is one command.

## 3. The Mac dry run

`uv run python run.py preflight --device cpu --labels --out … --run-dir-parent …` from a clean tree
(HEAD 136b790): **65 s** wall on a loaded machine, 23 checks ran, 0 FAIL, 0 WARN, 9 skipped, and the
last line is `PREFLIGHT MAC-DRY-RUN`, never GO. The P5 rows on the Mac are a CPU stand-in for the
GPU smoke: they compare the Mac with the Mac reference, so they test the checker and the restart
logic, not any GPU. The output is pasted in the result file. The reference
(`docs/campaigns/2026-12-phase-a/results/A06_preflight_reference.json`, 65 KB) is regenerated with
`run.py preflight --write-reference PATH --device cpu --out DIR --run-dir-parent DIR`.

## 4. Decisions worth reading

- **The reference is fingerprints, not weights.** Full weights are 1 MB of JSON, over the 200 KB
  budget. The reference holds per-tensor norms, sums and three fixed random projections (relative
  1e-9 detects a perturbation of a weight tensor that is not orthogonal to those projections; it
  does not bound every weight), hashes where bits must match, the first 1,024 warped-x values of
  the interior pool (4-ulp comparison) and the RAR selection. P3 compares the x column's head
  within 4 ulp and reports when the whole-column hash differs.
- **P10's 1e-9 "same checkpoint" comparison is not automatic.** It needs one `.pt` scored on both
  machines, and the preflight runs on Bouchet alone. P10 runs `label-verify` (213 files, manifest
  `d2af7b87…`) and scores the smoke checkpoint on the node's CPU, writing the scorecard JSON. The
  runbook gives the manual step (rsync one `ckpt_final.pt` home, `run.py eval` on both). This is a
  deliberate narrowing of the spec's wording.
- **Segment size vs the signal lead (I1).** The baselines keep `lbfgs.segment: 250` (an A04-reviewed
  setting, and optimizer settings are out of scope). Whether 250 iterations fit in 600 s depends on
  the GPU; P8 measures it and either passes or names the two fixes. Segmenting is trajectory-neutral
  with tolerance stops off (`test_lbfgs_segment_length_does_not_change_the_trajectory`, 1 vs 4
  iterations per step, to 1e-9), so shortening it in both baselines only changes closure counters.
- **`--chunk-size`** overrides the YAML's chunk size so a read-only deploy needs no edit. It enters
  the config fingerprint, so a run cannot resume under another value, and an OOM cannot be fixed by
  resuming with a smaller chunk: restart the run.
- **Production guard.** `baseline_*` is identified by file name. A deploy without `.git` passes if
  `SOURCE_COMMIT` was expanded (a pinned export) and fails if neither source of the commit exists.
- **No dtype or device knob was added.** Training stays float64 on `cpu` or `cuda`.

## 5. What was not done

- Review **C1** (driver / cu126 contingency): out of scope by the task; it waits for the Bouchet
  driver version. P0 FAILs on driver < 580 and the runbook says STOP.
- **N7** (eval stays on CPU, about 7.5 s per grid): no change needed.
- Not tested anywhere: a real CUDA run of any kind, real Slurm, Bouchet filesystems.

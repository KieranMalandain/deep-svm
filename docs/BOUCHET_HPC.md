# GPU runbook: Colab A100 and Yale Bouchet (Slurm + uv), a read-only, pinned deploy

**Filename.** This file keeps the name `BOUCHET_HPC.md` so existing links do not break. It is the GPU
runbook for both platforms. **Phase B production runs on a Colab A100** (section 10): Bouchet is
unreachable, so sections 1 to 9 (Slurm, `sbatch`, `rsync`) apply only if Bouchet becomes reachable.
The rules in section 0, the preflight (section 4), `checkpoint-diff` (section 6) and the scoring
notes (sections 8 and 9) apply to both.

**Status of the Bouchet sections: written on a laptop, never run on Bouchet.** Everything in `<ANGLE_BRACKETS>` is a site
fact nobody on this project has verified (host, account, partition, GPU type, paths, quotas,
purge policy). Fill them in from the YCRC documentation or the cluster itself, once, and replace
the placeholder here with the checked value and the date. Do not guess a value because it looks
plausible: a wrong partition costs a queue wait, a wrong path can fill `$HOME`.

The first session is one command, `run.py preflight` (section 4). It either ends in
`PREFLIGHT GO chunk_size=… gpu=… forecast_R=… forecast_B=… recommended_time=…` or says exactly what
to fix. What was and was not verified before that, on the Mac, is in
[the A06 findings](findings/preflight_mac_2026-12-20.md).

## 0. Rules of the deploy

- **Bouchet never commits and never pushes.** It holds a read-only copy of one exact tag or
  commit. Results come back by `rsync`, as compact JSON. Nothing is edited on the cluster.
- **One commit for both runs.** R and B run from the same tag, the same locked environment, the
  same typed GPU and the same `CHUNK_SIZE` (the preflight chooses it). They differ only in the x
  warp. Every checkpoint records the commit, lock hash and GPU it was produced on.
- A `baseline_*` run refuses a dirty tree (`--allow-dirty` overrides it and is recorded).

| Step | Where | Needs |
| --- | --- | --- |
| Tests, smoke run, label building | laptop (macOS arm64) | `uv sync --locked`, `data/` |
| **Training (Phase B)** | Colab A100 (section 10), or a Bouchet GPU node | the pinned copy only: points come from the seeded samplers, **no data files** |
| Scoring a checkpoint (`run.py eval`) | the laptop (labels stay there; the Colab plan), or Bouchet (labels copied, section 8) | `data/a02_labels` + `data/p03_frozen` |

## 1. Get the code onto Bouchet (choose one)

Kieran tags the release (agents never tag): `git tag vX.Y.Z` on the commit the results will cite,
pushed to the remote. Both options below deploy exactly that tag. Provenance works with either:
a clone reports the SHA, the dirty flag and `git describe` from git; an export has no `.git` and
reports them from `SOURCE_COMMIT`, a file `git archive` fills in at export time (`export-subst`).

**Option A. A deploy-key clone.**

```bash
ssh <NETID>@<BOUCHET_LOGIN_HOST>
ssh-keygen -t ed25519 -f ~/.ssh/deep_svm_deploy -C "bouchet deploy key (read-only)"
# Add ~/.ssh/deep_svm_deploy.pub in GitHub: repo Settings > Deploy keys, WITHOUT "Allow write access".
cd <PROJECT_DIR>
GIT_SSH_COMMAND='ssh -i ~/.ssh/deep_svm_deploy -o IdentitiesOnly=yes' \
  git clone --branch <TAG> --depth 1 git@github.com:<ORG>/deep-svm.git deep-svm-<TAG>
cd deep-svm-<TAG> && git rev-parse HEAD && git status --short   # the SHA you tagged; no output
```

For: `git status` proves the tree is unmodified, the dirty guard works, `git describe` is real.
Against: needs outbound SSH or HTTPS from the login node (<VERIFY>), and a credential (read-only)
lives on the cluster.

**Option B. A `git archive` copy.**

```bash
# on the laptop, from the tagged commit:
git archive --format=tar.gz --prefix=deep-svm-<TAG>/ -o deep-svm-<TAG>.tar.gz <TAG>
shasum -a 256 deep-svm-<TAG>.tar.gz
scp deep-svm-<TAG>.tar.gz <NETID>@<BOUCHET_LOGIN_HOST>:<PROJECT_DIR>/
# on Bouchet:
cd <PROJECT_DIR> && sha256sum deep-svm-<TAG>.tar.gz && tar -xzf deep-svm-<TAG>.tar.gz
cat deep-svm-<TAG>/SOURCE_COMMIT          # <full SHA> and the tag name, filled in by git archive
```

For: no credential and no network access from the cluster, nothing but the tagged files, no
history to tempt anyone. Against: no `git status`, so an edit after extraction is not detected
(the dirty flag is unknown, recorded as `null`); the tarball checksum (compare it with the one
printed on the laptop) and `chmod -R a-w` on everything except `data/` are the guard.

Either way, nothing on Bouchet runs `git commit`, `git push` or `git pull`. To deploy a new
version, make a new directory from the new tag.

## 2. First verification: the GPU driver (before anything else)

The lock (`uv.lock`, one file for macOS arm64 and Linux x86_64) installs `torch==2.16.0` with the
**CUDA 13 wheels** on Linux (`nvidia-*-cu13` packages). The wheels bring their own CUDA runtime
libraries, so no CUDA toolkit module is needed, but the **NVIDIA driver on the GPU node must be
version 580 or newer**, and the system **glibc must be 2.28 or newer**. The preflight checks both
(P0). To look yourself, on a GPU node, not the login node:

```bash
srun --account=<ACCOUNT> --partition=<GPU_PARTITION> --gres=gpu:<GPU_TYPE>:1 --time=00:10:00 --pty nvidia-smi
ldd --version | head -1
```

Read `Driver Version`: **>= 580** (it also prints `CUDA Version: 13.x`) continue. **< 580: STOP.**
Do not change `pyproject.toml` or `uv.lock`, do not install another torch, do not set an alternate
index. Send the full `nvidia-smi` output to the orchestrator and wait. The CUDA-12 contingency
(torch 2.14.1+cu126 in a second extra, with the whole suite re-run under it) is a decision, not a
workaround; ask YCRC first whether a driver >= 580 or `cuda-compat` is available
([review C1](findings/cuda_readiness_review_2026-12-20.md)).

Pick the GPU type string from `sinfo -o "%G"` and use that same typed request
(`--gres=gpu:<GPU_TYPE>:1`) for the preflight and for both runs: fp64 throughput differs up to 30x
between GPU models, so an untyped request can land R and B, or a requeue, on different hardware.

## 3. Sync once, on the login node

The login node has the network. Build the environment once, from the pinned copy:

```bash
cd <PROJECT_DIR>/deep-svm-<TAG>
export UV_CACHE_DIR=<SCRATCH>/uv-cache                         # not under a small $HOME quota
export UV_PROJECT_ENVIRONMENT=<PROJECT_DIR>/deep-svm-venv
export UV_PYTHON_INSTALL_DIR=<SCRATCH>/uv-python
export UV_LINK_MODE=copy
uv sync --locked                      # about 3.1 GiB of wheels; --locked fails instead of re-locking
```

Install `uv` as in [SETUP.md](SETUP.md) (user-level, no root). Compute nodes then run
`uv sync --locked --offline` (a check, no network) and `uv run --frozen --no-sync`, so two jobs
never race to modify one environment and nothing is installed mid-run. Put the same four `UV_*`
values into the `scripts/slurm_train.sh` placeholders once.

## 4. Preflight: the go/no-go

```bash
mkdir -p <SCRATCH>/deep-svm/{runs,logs,preflight}
srun --account=<ACCOUNT> --partition=<GPU_PARTITION> --gres=gpu:<GPU_TYPE>:1 --cpus-per-task=<CPUS> \
     --mem=<MEMORY> --time=02:00:00 \
  env CUBLAS_WORKSPACE_CONFIG=:4096:8 \
  uv run --frozen --no-sync python run.py preflight \
     --out <SCRATCH>/deep-svm/preflight --run-dir-parent <SCRATCH>/deep-svm/runs \
     --partition-max <PARTITION_TIME_LIMIT> [--p7-budget-s 1200] [--labels]
```

It prints one row per check (PASS, WARN, FAIL or SKIP, the measured value and the threshold) and
ends with exactly one of `PREFLIGHT GO …`, `PREFLIGHT NO-GO: …` or, on the Mac, `PREFLIGHT
MAC-DRY-RUN …`. `preflight.json` in `--out` is the compact record: send it back, not the scratch
run directories. The Mac reference it compares against
(`docs/campaigns/2026-12-phase-a/results/A06_preflight_reference.json`) is regenerated with
`uv run python run.py preflight --write-reference <PATH> --out <DIR> --run-dir-parent <DIR>` on the
Mac, from a clean tree, float64 CPU.

| Check | Verifies | Fails when |
| --- | --- | --- |
| P0 | environment: torch 2.16.0, CUDA 13.x, driver >= 580, lock and tree match the commit, glibc | any of those; prints GPU, MIG, `CUDA_VISIBLE_DEVICES`, CPU and AVX-512 |
| P1 | `fcntl.flock`, shell `flock -n`, a 64 MB atomic write on the run filesystem | any fails |
| P2 | `CUBLAS_WORKSPACE_CONFIG` is set; deterministic mode raised nowhere in P4/P5 | unset, or it raised |
| P3 | seed portability against the Mac reference: initial weights, sample pools (x within 4 ulp), batch indices | initial weights, a pool column or a batch checksum differ |
| P4 | GPU against CPU: `N[1] = -r`, `N[exp x] = 0` to 1e-12, unit-jump table, loss 1e-12, gradient 1e-10 | any out of tolerance |
| P5 | GPU smoke at chunk 512; restarts from `adam_000025`, `rar_before_000050`, `lbfgs_000002`; against the Mac reference | restart differs beyond the section rules, step-1 loss > 1e-12, model > 1e-9, final > 1e-6 (the RAR selection hash only WARNs) |
| P6 | fp64/fp32 GEMM rates; closures over the 208,192 baseline rows at chunks 2,048 to 65,536; Adam and RAR timing | informational (WARN if fp64 < 1/16 of fp32) |
| P7 | 250 L-BFGS iterations after 200 Adam updates at the best chunk | informational |
| P8 | chunk choice, forecast, `--time`, segment against the signal lead | no chunk within 50% of GPU memory |
| P9 | SIGUSR1 to a running smoke: checkpoint, exit 75, bit-identical resume | any step |
| P10 | only with `--labels`: `label-verify` and a scored smoke checkpoint | 213 files and manifest `d2af7b87…` not reproduced |

`preflight.json` is rewritten after every check, so a `scancel` or a crash keeps what ran. P7 has a wall budget (`--p7-budget-s`, default 1200 s); if it runs out the rates are measured on what finished and P7 WARNs.

**GO** needs no FAIL anywhere, a chosen chunk size and a forecast. If the forecast exceeds `--partition-max` the run depends on SIGUSR1 self-requeue, so P8 then also requires one L-BFGS segment (at 6.2 closures/iteration, plus the measured checkpoint write) to fit the `--signal` lead: otherwise it is a FAIL (NO-GO) naming the lead to request and the largest safe `lbfgs.segment`; when it passes, the GO line still states `self_requeue=needed signal_lead>=…s max_lbfgs_segment=…`. Every WARN is listed before the
last line. A FAIL is a stop: fix it or ask. `--allow-dirty` applies to `train` only: a preflight from a dirty tree always FAILs.

## 5. Submit R and B together

Edit the `#SBATCH` placeholders of `scripts/slurm_train.sh` once (account, partition, typed GPU,
CPUs, memory, `--time` = the preflight's `recommended_time`, log path), then, with the **same** typed
GPU and the **same** `CHUNK_SIZE` the preflight printed:

```bash
export CHUNK_SIZE=<from the PREFLIGHT GO line>
CONFIG=config/baseline_r.yaml RUN_DIR=<SCRATCH>/deep-svm/runs/baseline_r sbatch scripts/slurm_train.sh
CONFIG=config/baseline_b.yaml RUN_DIR=<SCRATCH>/deep-svm/runs/baseline_b sbatch scripts/slurm_train.sh
```

R and B differ only in the x warp (a test enforces it) and share every seed. The script verifies the
environment offline, prints the provenance, and forwards Slurm's SIGUSR1 to Python. Both configs
say `device: cuda`; the job fails at start if torch cannot see a GPU, or if CUDA is used without
`CUBLAS_WORKSPACE_CONFIG` (the script sets it). `--chunk-size` applies the preflight's choice
without editing the committed YAML; it is part of the config fingerprint, so a resume must use the
same value.

**Restart and exit codes.** The same `sbatch` command resumes: `--resume-latest` continues from
`RUN_DIR/ckpt_latest.pt` (else the newest named checkpoint) and refuses a different config.

| `run.py train` exit | Meaning | What the script does |
| --- | --- | --- |
| 0 | finished | exit 0 |
| 2 | refused or failed (dirty tree, different config, no GPU, flock, non-finite loss) | exit 2; read the log |
| 3 | GPU out of memory; `RUN_DIR/oom.json` has the chunk size and `memory_summary`; no checkpoint was written | exit 3. The chunk size is in the config fingerprint, so a smaller one cannot resume this run: start it fresh (the preflight picks a chunk within 50% of GPU memory to make this unlikely) |
| 75 | SIGUSR1 honoured at a safe point; `ckpt_latest.pt` is current | `scontrol requeue`; the new job resumes |

SIGUSR1 arrives 600 s before the time limit (`#SBATCH --signal=B:USR1@600`). The process acts on it
after the current Adam update, after the current RAR event, or when the current L-BFGS segment
ends, never inside a closure. One 250-iteration segment must therefore fit in the lead time;
preflight P8 prints the measured segment time and, if it does not fit, the two ways out (a longer
lead, or a shorter `lbfgs.segment` in **both** baselines: trajectory-neutral, tested, closure
counters differ). A `TIMEOUT` that the signal did not prevent is not requeued by Slurm: run the
`sbatch` command again. Requeued jobs append to the same log. One job per `RUN_DIR`: the script
takes `flock` on `RUN_DIR/.slurm.lock` and `run.py` refuses a directory whose `.run.lock` is held.

**Verify flock (<VERIFY>).** The preflight tests it (P1). By hand:

```bash
mkdir -p <SCRATCH>/deep-svm/runs && touch <SCRATCH>/deep-svm/runs/.flock_test
flock -n <SCRATCH>/deep-svm/runs/.flock_test -c 'echo flock works'
```

If it fails, pick a directory that supports it and record which one in this file. Do not remove
the lock: two jobs on one run directory corrupt the checkpoints. **Check the scratch purge policy**
(<VERIFY>) before a multi-day run. Expect about 3.5 GB per run in `RUN_DIR` (measured, B05).

Watch a run: `squeue -u $USER`, `tail -f <SCRATCH>/deep-svm/logs/<job>.out`.

## 6. Comparing checkpoints: `checkpoint-diff --mode`

`run.py checkpoint-diff LEFT RIGHT --mode exact|resume|cross-device` replaces the single "relative
1e-10" rule of the earlier runbook, which raised false alarms: a 1e-16 perturbation of the weights
grows to 1.65e-11 in the weights and 7.3e-5 in the L-BFGS step size `t` (measured on the Mac), because
the strong-Wolfe line search amplifies it. The verdict is `passed`; `violations` says what failed and
`reported_only` what was measured but not judged.

| Sections | `exact` | `resume` | `cross-device` |
| --- | --- | --- | --- |
| counters, RNG state, pools, stage, `lr_next`, RAR selection hashes, config | exact | exact | exact, except the last row |
| model, Adam state, history, `final`, other recorded floats | exact | rel <= 1e-9 per leaf | rel <= 1e-9 per leaf |
| L-BFGS memory (`t`, `al`, `d`, curvature pairs) and the line-search trial rows | exact | reported only | reported only |
| device in the config, config hash, CUDA RNG | exact | exact | ignored |

Use `exact` for the same process on the same machine (the Mac smoke is bit-identical, 0.0). Use
`resume` for a GPU run resumed against the uninterrupted GPU run: PASS if bit-identical or if every
section rule holds. Use `cross-device` for a CUDA checkpoint against a CPU one; pass `--rel-tol 1e-6`
for a final checkpoint (after L-BFGS the amplification above applies). A counter, RNG state, pool or
RAR-hash difference is a restart bug in every mode. `--rel-tol` is relative to each leaf's own
largest value, so a curvature entry of 1e3 and a weight of 1e-2 are judged on their own scales.

## 7. GPU smoke by hand

The preflight does this (P5). To repeat it manually:

```bash
sed 's/^device: cpu/device: cuda/' config/training_smoke.yaml > <SCRATCH>/deep-svm/smoke_gpu.yaml
# on a GPU node, with CUBLAS_WORKSPACE_CONFIG=:4096:8 exported:
uv run --frozen --no-sync python run.py train --config <SCRATCH>/deep-svm/smoke_gpu.yaml \
  --out <SCRATCH>/deep-svm/runs/smoke_gpu
uv run --frozen --no-sync python run.py train --config <SCRATCH>/deep-svm/smoke_gpu.yaml \
  --out <SCRATCH>/deep-svm/runs/smoke_gpu_resumed \
  --resume <SCRATCH>/deep-svm/runs/smoke_gpu/ckpt_adam_000025.pt
uv run --frozen --no-sync python run.py checkpoint-diff <SCRATCH>/deep-svm/runs/smoke_gpu/ckpt_final.pt \
  <SCRATCH>/deep-svm/runs/smoke_gpu_resumed/ckpt_final.pt --mode resume
```

## 8. Labels and validation data on Bouchet (only to score there)

The A02 labels (47 MB) and the frozen public validation arrays (119 MB) are **not in git**. Either
copy them from the machine that has them or regenerate the labels; then verify **by value**.
Never copy or reference `sealed_inputs`:

```bash
rsync -av --exclude 'sealed_inputs' data/a02_labels data/p03_frozen \
  <NETID>@<BOUCHET_LOGIN_HOST>:<PROJECT_DIR>/deep-svm-<TAG>/data/
```

Do **not** regenerate `data/p03_frozen` with `probe_evaluation.py freeze`: it also writes the sealed
test arrays.

A copy is verified with `uv run --frozen --no-sync python run.py label-verify` (or `preflight
--labels`). That re-hashes the stored files, which is valid anywhere because `rsync` preserves bytes;
it must report 213 files and manifest `d2af7b87…`. **Hashes of recomputed labels are
platform-specific** (byte-equal on macOS arm64 only; a Linux ADI solve differs in the last ulp). Do
not use `label-verify --chunk GRID:INDEX` or a fresh `label-bulk` on Linux to "confirm" labels with
hashes. If labels are ever regenerated on Bouchet, compare **values with a stated tolerance**
(proposal, not agreed: absolute 1e-10 on `u`, far below the smallest accepted floor 2.6e-5).

The same checkpoint scored on two platforms should agree within 1e-9 (the P10 intent). To check it,
`rsync` one `ckpt_final.pt` home and run `run.py eval` on it on both machines; the preflight writes
its own scorecard JSON so the Bouchet side already exists.

## 9. Pull compact results back

Training writes under `RUN_DIR`: `summary.json` (losses per phase, counters, wall times, peak memory,
environment), `history.json` (every Adam step, every L-BFGS closure, RAR events), `oom.json` if it
ran out of memory, and the checkpoints (each carrying its `sessions` provenance). Score on Bouchet
if the labels are there (section 8), then bring back the JSON only:

```bash
uv run --frozen --no-sync python run.py eval --checkpoint <RUN_DIR>/ckpt_final.pt --grid headline \
  --out <RUN_DIR>/eval
uv run --frozen --no-sync python run.py eval --checkpoint <RUN_DIR>/ckpt_final.pt --grid dense_strike \
  --out <RUN_DIR>/eval
uv run --frozen --no-sync python run.py eval --checkpoint <RUN_DIR>/ckpt_adam_end.pt --grid headline \
  --out <RUN_DIR>/eval_adam_end        # plan section 3 wants predictions before and after L-BFGS
uv run --frozen --no-sync python run.py jump-check --checkpoint <RUN_DIR>/ckpt_final.pt > <RUN_DIR>/jump.json
# on the laptop:
rsync -av --include='*/' --include='*.json' --exclude='*' \
  <NETID>@<BOUCHET_LOGIN_HOST>:<SCRATCH>/deep-svm/runs/baseline_r/ data/b_runs/baseline_r/
```

Delta scorecards report every slice with and without the x = 0 rows, and score x = 0 as the
midpoint of the model's one-sided limits ([ARCHITECTURE.md](ARCHITECTURE.md), Q-A03). Commit only the
small JSON that a findings document cites, never a `.pt`. Checkpoints load on any machine
(`map_location` is applied), so a checkpoint can also be `rsync`ed home to be scored on the laptop;
that is an exception to "JSON only", not the default.

## 10. Colab A100 or G4 (the Phase B production host; not Slurm)

First CUDA evidence came from here (2026-12-21, [findings](findings/colab_cuda_preflight_2026-12-21.md)). A Colab A100 is
Linux + NVIDIA like Bouchet. H100 is not in Kieran's entitlement. **Use an A100; if none is free, G4. Never T4 or L4**
(a quarter or less of the G4's fp64 rate; the training driver refuses them).

| GPU | fp64 | Time per run | Status |
|---|---|---|---|
| A100 | 1/1.2 of fp32 | about 37 to 44 min, 6 to 7 units | measured |
| G4 (RTX PRO 6000 Blackwell) | 1/64 of fp32, about 1.9 TFLOPS | about 1 to 2.5 h, unit rate unknown | **estimate**, extrapolated; never run here |

One closure is about 0.57 TFLOP and takes 0.30 s on an A100, so this work uses only about 1.9 TFLOPS of it, hence the G4
estimate. The preflight and the P8 budget were measured on the A100 only. A run resumed on another GPU model is not checked
for bit-compatibility: the driver logs `MIXED HARDWARE` and `DONE` records it.

**Runs go through a pasted browser notebook.** The `colab` CLI (0.8.1) cannot allocate an A100 or H100 (`POST /tun/m/assign`
times out after ~30 s with a 503; upstream issues #273, #282, #292), although CPU and T4 allocate. So open an A100 runtime in the
Colab web UI, and paste the driver into notebook cells (comment banners mark the splits; each cell is safe to re-run after a
disconnect; CELL 0 first). `scripts/colab_preflight_notebook.py` is the preflight driver (it writes `/content/b06c_results.tar.gz`;
it resolves the tag's commit with `git ls-remote`, so no SHA is hardcoded). The production training driver is
`scripts/colab_train_notebook.py` (B09; workflow below). Both clone the public repo at a tag and run `uv sync --locked`
with `CUBLAS_WORKSPACE_CONFIG=:4096:8` and `MPLBACKEND=Agg`. Upload
nothing from `data/`: labels never leave the Mac, and evaluation (`run.py eval`) runs on the Mac. Slurm-only checks (signal
lead, requeue) are not meaningful there; P9 (SIGUSR1) still runs.

**Pin the tag.** Production runs from a pinned tag on the epic: `v0.3.0rc2` (`636b883`) has a clean `PREFLIGHT GO` on a Colab
A100 (driver 580.82.07, torch 2.16.0+cu132, chunk 65,536, 2026-12-21; [B06C result](campaigns/2026-12-phase-b/results/B06C_result.md)).
Both drivers take the tag from a `TAG` setting (default `v1.4.0rc1`, the first tag with `baseline_b_iv` and the V2-B seed configs; `v0.3.0rc4` is the first with the V2-B config, `v0.3.0rc3` the first with the training driver and the Eq. 10 seed-29/43 configs); it must contain every config you run. A dirty clone
is refused by P0 (NO-GO), by design. The release tag, `v1.0.0`, goes on `main`.

**Cost.** A full R or B run takes about 37 min and about 6 compute units (measured, B05; V2-B, the Black–Scholes base, took 44 min) at 1.13 closures per L-BFGS iteration (at 6.2 it would
be about 2.8 h and 26 units). The whole preflight session cost 2.3 units. Kieran's balance refills by 200 a month, up to 600.

**Colab traps.** Colab sets `MPLBACKEND=module://matplotlib_inline.backend_inline`, which subprocesses inherit; B07 made
`plotting.py` tolerate it, and the driver still sets `MPLBACKEND=Agg`. When the CLI is fixed: `colab new -s b06c --gpu A100`,
then `colab ssh -s b06c -- CMD`, and always `colab stop`.

### 10.1 Production workflow: mount, settings, walk away, fetch, evaluate (B09)

`scripts/colab_train_notebook.py` trains the runs in `RUNS` unattended, keeps **everything** on Google Drive and then ends the runtime.
`runtime.unassign()` destroys the VM and its disk, so nothing is trusted to survive there.

**Next session: model step v1.4, plus the V2-B seeds.** Paste it unedited. Kieran tags `v1.4.0rc1` first.

| Setting | Value |
|---|---|
| `TAG` | `v1.4.0rc1` |
| `RUNS` | `config/baseline_b_iv.yaml` (v1.4, seed 17), `config/baseline_b_bs_s29.yaml`, `config/baseline_b_bs_s43.yaml` (V2-B seeds 29, 43) |
| `DRIVE_DIR` | `/content/drive/MyDrive/deep-svm-runs/v1.4.0rc1/` |
| `CHUNK`, `AUTO_STOP`, `KEEP` | `65536`, `True`, `"all"` |
| `ALLOWED_GPUS` | `A100`, `H100`, `RTX PRO 6000` (G4) |

Estimated cost: V2-B took 44 min (about 7 units), so three runs take about 2 h 15 min and 21–22 units, plus a few
minutes of set-up. No full `integrated_variance` run has been timed; a CPU pilot of one closure found no difference from
`black_scholes`. Allow about 6 GB of Drive space (about 2 GB per run). The order puts v1.4 first, so a session cut
short still has it. Seeds 29 and 43 of v1.4 are not in this session ([roadmap](ROADMAP.md) section 3).

1. **Open an A100 runtime** (Runtime > Change runtime type > A100 GPU; G4 GPU if no A100 is free) and **keep the tab open**: Colab Pro does not guarantee
   background execution with the tab closed. Time, units and Drive space: see the table above.
2. **CELL 1: the Drive mount, alone.** Paste, run, approve the pop-up. It also checks that `MyDrive` is writable.
3. **CELL 2: settings.** `TAG` (a pinned tag with your configs), `RUNS` (committed config paths; the defaults are in the table
   above, and commented lines in CELL 2 give each older run with its tag), `DRIVE_DIR` (default
   `/content/drive/MyDrive/deep-svm-runs/<TAG>/`), `CHUNK = 65536`, `AUTO_STOP = True`, `KEEP = "all"` (a smaller checkpoint
   set is opt-in; `ckpt_latest.pt`, `ckpt_final.pt` and every non-checkpoint file are always copied).
4. **CELL 3: run and walk away from the screen.** It checks the GPU is in `ALLOWED_GPUS`, clones `TAG` and verifies HEAD against
   `git ls-remote` (peeled `^{}` line), `uv sync --locked`, prints the float64 rate, then per run trains in `/content/runs/<config stem>/` while a thread
   copies each new or changed file (atomically: temp name, then rename) to `DRIVE_DIR/<stem>/`. At the end of a run it
   re-syncs and sha256-checks every file against a re-read of the Drive copy, then writes `DONE` (exit code, wall time,
   commit, per-file sha256). `STATUS.json` records any outcome; a failed or OOM run never gets `DONE`, and the queue stops there.
5. **Auto-stop, and what guards it.** After the last run: `MANIFEST.json` (path, bytes, sha256 of every file, plus measured
   copy time and bytes), `drive.flush_and_unmount()`, then `runtime.unassign()`, once. A failure still syncs and verifies
   first, then stops the runtime. If any verify fails after three re-copy attempts, or the unmount raises, the runtime is
   **left up** with a loud message: do not disconnect until you have the files. If you press stop on the cell, it syncs and
   verifies but leaves the runtime and the mount alone.
6. **After a disconnect:** new A100 or G4 runtime, re-run cells 1-3. Runs with `DONE` on Drive are skipped; others resume from
   `ckpt_latest.pt` on Drive (`--resume-latest`), with their history and `train.log` restored.
7. **Fetch to the Mac** (outside iCloud, B05 evaluates from here):
   `scripts/fetch_colab_runs.sh "$HOME/Library/CloudStorage/GoogleDrive-<you>/My Drive/deep-svm-runs/<TAG>"` (or an unzipped
   Drive download). It copies to `~/deep-svm-runs/colab/<TAG>/` and verifies every sha256 and size against `MANIFEST.json`;
   it refuses a manifest whose `all_verified` is not true, and any destination (resolved) under `~/Documents`, `~/Desktop`, `Mobile Documents` or `Library/CloudStorage`: use a plain local folder. Existing extra files are kept.
8. **Evaluate on the Mac** with `run.py eval` on the fetched run directories; labels stay on the Mac.

Not verifiable off Colab (record the first real run): the exact behaviour of `drive.flush_and_unmount()` and
`runtime.unassign()` on the current Colab image; Drive's re-read can come from a cache, so the sha256 check proves what
the mount returned and `flush_and_unmount` is what flushes it (the Mac-side fetch re-verifies the files from Drive itself).

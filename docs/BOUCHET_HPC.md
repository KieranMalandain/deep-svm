# Running on Yale Bouchet (Slurm + uv)

**Status: written on a laptop, never run on Bouchet.** Everything in `<ANGLE_BRACKETS>` is a site
fact nobody on this project has verified (host, account, partition, GPU type, paths, quotas,
purge policy). Fill them in from the YCRC documentation or the cluster itself, once, and replace
the placeholder here with the checked value and the date. Do not guess a value because it looks
plausible: a wrong partition costs a queue wait, a wrong path can fill `$HOME`.

## What runs where

| Step | Where | Needs |
| --- | --- | --- |
| Tests, smoke run, label building | laptop (macOS arm64) | `uv sync --locked`, `data/` |
| **Training (Phase B)** | Bouchet GPU node | the repo clone only: points come from the seeded samplers, **no data files** |
| Scoring a checkpoint (`run.py eval`) | laptop, or Bouchet | `data/a02_labels` + `data/p03_frozen` (below) |

The simplest safe flow is to train on Bouchet, pull the checkpoint and JSON back, and score on the
laptop where the labels already exist. Copy the labels to Bouchet only if scoring there is wanted.

## 1. SSH and clone

```bash
ssh <NETID>@<BOUCHET_LOGIN_HOST>
cd <PROJECT_DIR>                              # group project space, not a quota-limited $HOME
git clone <REPO_URL> deep-svm && cd deep-svm
git checkout <BRANCH_OR_TAG>                  # the epic or tag the results will cite
```

Install `uv` as in [SETUP.md](SETUP.md) (user-level, no root). If `$HOME` has a small quota, point
uv at project or scratch space **before** the first sync:

```bash
export UV_CACHE_DIR=<SCRATCH>/uv-cache
export UV_PROJECT_ENVIRONMENT=<PROJECT_DIR>/deep-svm-venv
```

## 2. First verification: the GPU driver (do this before anything else)

The lock (`uv.lock`, one file for macOS arm64 and Linux x86_64) installs `torch==2.16.0` with the
**CUDA 13 wheels** on Linux (`nvidia-*-cu13` packages). The wheels bring their own CUDA runtime
libraries, so no CUDA toolkit module is needed, but the **NVIDIA driver on the GPU node must be
version 580 or newer**. Check it on a GPU node, not the login node:

```bash
srun --account=<ACCOUNT> --partition=<GPU_PARTITION> --gres=gpu:1 --time=00:10:00 --pty nvidia-smi
```

Read `Driver Version` in the header. **>= 580** (it also prints `CUDA Version: 13.x`): continue.
**< 580: STOP.** Do not change `pyproject.toml` or `uv.lock`, do not install another torch, do not
set an alternate index. Send the full `nvidia-smi` output to the orchestrator and wait: a different
torch build changes the pinned numerics that A03/A04 were validated on and needs a decision.

Then confirm torch sees the GPU, and note which GPU it is (float64 throughput differs by more than
an order of magnitude between GPU models, which moves the runtime forecast in
`docs/findings/smoke_run_2026-12-19.md`):

```bash
srun --account=<ACCOUNT> --partition=<GPU_PARTITION> --gres=gpu:1 --time=00:10:00 \
  uv run python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

## 3. Sync, test, GPU smoke

Run `uv sync --locked` where the network is available (login node, if compute nodes have no
internet: <VERIFY>). `--locked` fails instead of re-locking, which is what you want.

```bash
uv sync --locked
uv run python scripts/check.py                # optional on the cluster; the tests are CPU-only
mkdir -p <SCRATCH>/deep-svm/runs <SCRATCH>/deep-svm/logs
sed 's/^device: cpu/device: cuda/' config/training_smoke.yaml > <SCRATCH>/deep-svm/smoke_gpu.yaml
# run on a GPU node (srun as above, or sbatch scripts/slurm_train.sh with CONFIG pointing at it):
uv run python run.py train --config <SCRATCH>/deep-svm/smoke_gpu.yaml --out <SCRATCH>/deep-svm/runs/smoke_gpu
```

Resume check on the GPU, the same one the laptop smoke did: resume from
`ckpt_adam_000025.pt` into a new `--out`, then
`uv run python run.py checkpoint-diff <uninterrupted>/ckpt_final.pt <resumed>/ckpt_final.pt`.
On the laptop CPU the difference is exactly 0.0. **On a GPU nobody has measured it**: reduction
order on CUDA is not guaranteed to repeat, so report the number you get and do not assert
bit-identity. `checkpoint-diff` prints the max absolute AND the per-leaf relative difference per
section. Judge the RELATIVE one: a single-thread resume on the laptop gave 3.6e-12 absolute in the
L-BFGS curvature history because its entries are ~1e3 (about 1e-15 relative). A relative difference
near 1e-10 or below in every section, with every counter, RNG state and pool exactly equal, is
floating-point reordering; a difference that is larger, grows with the number of steps, or any
counter/RNG/pool mismatch, is a restart bug.

**Chunk size on a GPU.** The baseline YAMLs keep the plan's starting `chunk_size: 2048`. That size
is a CPU-memory choice; a GPU launches ~1,700 small autograd operations per chunk, so at 2,048
rows per chunk an L-BFGS closure over the whole pool (about 100 chunks) is launch-bound (inference,
see the findings forecast), not FLOP-bound. Adam minibatches are 3,072 rows, so they are one
chunk either way. The gradient does not depend on the chunk size (tested at rtol 1e-10), peak
memory is about 170 KB per row on CPU (measured RSS slope; GPU not measured), so 32,768 rows is
~6 GB. Time the smoke config at 2,048, 8,192 and 32,768 on the GPU and pick one value for BOTH
baselines before the first launch. R and B must share it, and it is part of the config fingerprint.

## 4. Submit a training run

`scripts/slurm_train.sh` is a template: edit the `#SBATCH` placeholders once, then

```bash
CONFIG=config/baseline_r.yaml RUN_DIR=<SCRATCH>/deep-svm/runs/baseline_r sbatch scripts/slurm_train.sh
CONFIG=config/baseline_b.yaml RUN_DIR=<SCRATCH>/deep-svm/runs/baseline_b sbatch scripts/slurm_train.sh
```

R and B differ only in the x warp (a test enforces it) and share every seed, so launch both with
identical resources. Both configs say `device: cuda`; the job fails at start if torch cannot see a
GPU rather than training on CPU.

**Restart.** `--resume-latest` continues from `RUN_DIR/ckpt_latest.pt` if it exists, otherwise starts
fresh, and refuses to resume under a different config (fingerprint check). After a node failure or
preemption `--requeue` reruns the script and it continues from the last checkpoint. After a
`TIMEOUT` Slurm does not requeue: run the same `sbatch` command again. `--resume-latest` uses `ckpt_latest.pt` and, if that is missing, the newest named checkpoint. One job per `RUN_DIR`: the script takes `flock` on `RUN_DIR/.slurm.lock` and `run.py` refuses a directory whose `.run.lock` is held, so a duplicate `sbatch` fails fast instead of clobbering checkpoints. A requeued job appends to its log (`--open-mode=append`). Checkpoints are written at
both sides of every RAR event (every 500 Adam updates) and after every 250 L-BFGS iterations, so
at most that much work is lost. Expect roughly 2 GB per run in `RUN_DIR` (estimated from the smoke
checkpoint sizes: ~17 MB per Adam-stage snapshot, ~62 MB per L-BFGS snapshot).
**Check the scratch purge policy** (<VERIFY>) and copy results off scratch when a run finishes.

**Verify flock (<VERIFY>).** The run-directory lock needs a filesystem that supports `flock`; some
network or parallel filesystems (Lustre, GPFS) can return ENOSYS or EOPNOTSUPP. Test the directory
you will use for `RUN_DIR` once, before the first launch:

```bash
mkdir -p <SCRATCH>/deep-svm/runs && touch <SCRATCH>/deep-svm/runs/.flock_test
flock -n <SCRATCH>/deep-svm/runs/.flock_test -c 'echo flock works'
```

If it fails, `run.py` refuses to start with "flock is unavailable" (it fails safe rather than run
unguarded) and so does the script. Pick another directory that supports it and record which one
in this file. Do not remove the lock to get around it: two jobs on one run directory corrupt
the checkpoints.

Watch a run: `squeue -u $USER`, `tail -f <SCRATCH>/deep-svm/logs/<job>.out`. Each log line is a
validation interval or an RAR/L-BFGS event.

## 5. Labels and validation data on Bouchet (only if scoring there)

The A02 labels and the frozen public validation arrays are **not in git**. Copy them from the
machine that has them, **never** `sealed_inputs`:

```bash
rsync -av --exclude 'sealed_inputs' data/a02_labels data/p03_frozen \
  <NETID>@<BOUCHET_LOGIN_HOST>:<PROJECT_DIR>/deep-svm/data/
```

Do **not** regenerate `data/p03_frozen` with `probe_evaluation.py freeze`: it also writes the sealed
test arrays. Do not open or reference `sealed_inputs` on the cluster either.

Verify the copy with `uv run python run.py label-verify`. That re-hashes the stored files, which
is valid anywhere because `rsync` preserves bytes; it must report 213 files and manifest
`d2af7b87…`. **Do not** use `label-verify --chunk GRID:INDEX` or a fresh `label-bulk` on Linux to
"confirm" the labels with hashes: label chunk SHA-256 hashes are platform-specific (byte-equal on
macOS arm64 only; a Linux ADI solve differs in the last ulp). If labels are ever regenerated on
Bouchet, compare **values with a stated tolerance**, not hashes. Proposal, not yet agreed: absolute
1e-10 on `u`, far below the smallest accepted floor (2.6e-5).

## 6. Pull compact results back

Training writes, under `RUN_DIR`: `summary.json` (losses per phase, counters, wall times, peak
memory, environment), `history.json` (every Adam step, every L-BFGS closure, RAR events) and the
checkpoints. Pull the JSON, the final checkpoint and `ckpt_adam_end.pt` (plan section 3 wants predictions before and after the optimizer change, so both ends need scoring); leave the other checkpoints on scratch:

```bash
rsync -av <NETID>@<BOUCHET_LOGIN_HOST>:<SCRATCH>/deep-svm/runs/baseline_r/{summary.json,history.json,ckpt_adam_end.pt,ckpt_final.pt} \
  data/b_runs/baseline_r/
uv run python run.py eval --checkpoint data/b_runs/baseline_r/ckpt_final.pt --grid headline --out data/b_runs/baseline_r/eval
uv run python run.py eval --checkpoint data/b_runs/baseline_r/ckpt_final.pt --grid dense_strike --out data/b_runs/baseline_r/eval
uv run python run.py jump-check --checkpoint data/b_runs/baseline_r/ckpt_final.pt
```

Checkpoints load on any machine (`map_location` is applied), so a GPU-trained checkpoint scores on
the laptop CPU. Commit only the small JSON that a findings document cites, never a `.pt`.

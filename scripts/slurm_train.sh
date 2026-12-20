#!/bin/bash
# Slurm template for one deep-svm training run on Yale Bouchet (A04, hardened in A06).
#
# NOT YET RUN ON SLURM: written and exercised on a laptop (bash -n, and a fake-uv/fake-scontrol
# harness in tests/test_slurm_script.py). Every <PLACEHOLDER> is a site fact nobody has verified;
# docs/BOUCHET_HPC.md says how to fill each one in. The script refuses to start while any
# placeholder is still in an environment variable it uses.
#
# Deploy model (docs/BOUCHET_HPC.md): Bouchet holds a READ-ONLY copy of one exact tag or commit.
# The environment is built ONCE on the login node (`uv sync --locked`, the runbook's step 2).
# This job only verifies it offline and runs from it; it never installs and never re-locks.
#
# Submit, same GPU type and same CHUNK_SIZE for R and B (R and B are one controlled comparison):
#   CONFIG=config/baseline_r.yaml CHUNK_SIZE=<from preflight> RUN_DIR=<SCRATCH>/deep-svm/runs/baseline_r \
#     sbatch --gres=gpu:<GPU_TYPE>:1 scripts/slurm_train.sh
#
# Restart: the SAME command again. `--resume-latest` continues from RUN_DIR/ckpt_latest.pt when it
# exists and starts fresh when it does not.
#
# Time limit. `--signal=B:USR1@600` makes Slurm send SIGUSR1 to THIS shell 600 s before the limit
# (B: batch shell only). The trap below forwards it to the Python process, which checkpoints at the
# next safe point and exits 75; the script then runs `scontrol requeue` and the job continues from
# that checkpoint. A safe point is at worst one L-BFGS segment away, so 600 s must exceed
# lbfgs.segment x seconds-per-iteration: `run.py preflight` P8 measures it and says so. A plain
# TIMEOUT that the signal did not prevent is NOT requeued by Slurm: just sbatch again.
#
# `set -e` and no `|| true`: a failing nvidia-smi or env check must stop the job before it burns
# GPU hours on a CPU fallback. The config says `device: cuda`; training refuses to start if torch
# cannot see a GPU, and refuses CUDA without a deterministic cuBLAS workspace.
#SBATCH --job-name=deep-svm-train
#SBATCH --account=<ACCOUNT>
#SBATCH --partition=<GPU_PARTITION>
# A TYPED GPU, the same for R and B and for every requeue: fp64 throughput differs up to 30x
# between GPU models. Verify the type string on Bouchet (`sinfo -o "%G"`); not guessed here.
#SBATCH --gres=gpu:<GPU_TYPE>:1
#SBATCH --cpus-per-task=<CPUS>
#SBATCH --mem=<MEMORY>
#SBATCH --time=<HH:MM:SS>
#SBATCH --requeue
#SBATCH --signal=B:USR1@600
# A requeued job appends to the same log instead of overwriting the first attempt's output.
#SBATCH --open-mode=append
#SBATCH --output=<SCRATCH>/deep-svm/logs/%x-%j.out
set -euo pipefail

: "${CONFIG:?set CONFIG, e.g. config/baseline_r.yaml}"
: "${RUN_DIR:?set RUN_DIR to a directory under scratch, not under \$HOME}"
: "${CHUNK_SIZE:?set CHUNK_SIZE to the value run.py preflight chose (same for R and B)}"

# Explicit environment. Slurm batch shells do not load your login profile, so uv may not be on PATH
# and would otherwise pick its own cache and environment locations. Override any of these from
# the submit environment; the defaults below are the placeholders to fill in once.
export PATH="${UV_BIN_DIR:-<UV_BIN_DIR>}:$PATH"
export UV_CACHE_DIR="${UV_CACHE_DIR:-<SCRATCH>/uv-cache}"
export UV_PROJECT_ENVIRONMENT="${UV_PROJECT_ENVIRONMENT:-<PROJECT_DIR>/deep-svm-venv}"
export UV_PYTHON_INSTALL_DIR="${UV_PYTHON_INSTALL_DIR:-<SCRATCH>/uv-python}"
# Copy, never hardlink: the cache and the environment may be on different filesystems.
export UV_LINK_MODE=copy
# One OpenMP thread per allocated CPU: the default (all node cores) oversubscribes a shared node.
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
# Required for deterministic cuBLAS (train/loop.py refuses CUDA without it). Must be in the
# environment BEFORE Python starts.
export CUBLAS_WORKSPACE_CONFIG=":4096:8"

for name in PATH UV_CACHE_DIR UV_PROJECT_ENVIRONMENT UV_PYTHON_INSTALL_DIR; do
  if [[ "${!name}" == *"<"*">"* ]]; then
    echo "$name still contains a <PLACEHOLDER>: $name=${!name}" >&2
    echo "fill it in once (docs/BOUCHET_HPC.md) or set it in the submit environment" >&2
    exit 1
  fi
done

REPO_DIR="${REPO_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
cd "$REPO_DIR"
mkdir -p "$RUN_DIR"

# One job per RUN_DIR. A second job (a duplicate sbatch, or a requeue racing a still-running
# original) would write the same checkpoints. This lock lives for the whole job (fd 9 stays open);
# run.py takes its own lock on RUN_DIR/.run.lock, so the guard also holds outside Slurm.
exec 9>"$RUN_DIR/.slurm.lock"
flock -n 9 || {
  echo "cannot lock $RUN_DIR: another job holds it, or this filesystem has no flock" >&2
  echo "(see docs/BOUCHET_HPC.md, 'Verify flock'); refusing to start" >&2
  exit 1
}

# Site modules, if the cluster needs any for uv/git. Leave empty if it does not.
# module load <MODULE>

echo "host=$(hostname) job=${SLURM_JOB_ID:-none} restart=${SLURM_RESTART_COUNT:-0} config=$CONFIG chunk=$CHUNK_SIZE"
# First check of every GPU job: the locked torch (2.16.0, CUDA 13 wheels) needs driver >= 580.
nvidia-smi

# The environment was built on the login node. Verify it matches the lock without the network.
# `--locked` fails (rather than re-locking) if uv.lock and pyproject.toml disagree.
uv sync --locked --offline

# Provenance into the log: the exact code, lock and stack this job runs. The same record is
# stored in every checkpoint (`sessions`).
uv run --frozen --no-sync python - <<'PY'
import json

import torch

from deep_svm import provenance

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
record = {
    "git": provenance.git_state(),
    "uv_lock_sha256": provenance.sha256_file(provenance.ROOT / "uv.lock"),
    "torch": str(torch.__version__),
    "torch_cuda": torch.version.cuda,
    "cuda_available": torch.cuda.is_available(),
    "gpu": provenance.gpu_properties(device),
    "determinism": provenance.determinism_flags(),
    "glibc": provenance.glibc_version(),
}
print("provenance " + json.dumps(record, sort_keys=True, default=str))
PY

# Run Python in the background so this shell can receive SLURM's SIGUSR1 (a foreground command
# defers traps until it exits). The trap forwards to the PID Python wrote to RUN_DIR/.train.pid:
# `uv run` may or may not exec, so signalling the child here could hit uv instead of Python.
PID_FILE="$RUN_DIR/.train.pid"
forward_usr1() {
  if [[ -s "$PID_FILE" ]]; then
    echo "SIGUSR1 received: asking pid $(cat "$PID_FILE") to checkpoint at its next safe point"
    kill -USR1 "$(cat "$PID_FILE")" 2>/dev/null || true
  else
    echo "SIGUSR1 received but no $PID_FILE: nothing to forward to" >&2
  fi
}
trap forward_usr1 USR1

uv run --frozen --no-sync python run.py train --config "$CONFIG" --out "$RUN_DIR" \
  --chunk-size "$CHUNK_SIZE" --resume-latest &
child=$!
rc=0
while true; do
  # `wait` returns early (status > 128) when the trap fires; loop until the child is really gone.
  wait "$child" && rc=0 || rc=$?
  kill -0 "$child" 2>/dev/null || break
done
trap - USR1

if [[ "$rc" -eq 75 ]]; then
  # run.py stopped at a safe point after SIGUSR1 and wrote ckpt_latest.pt: continue in a new job.
  echo "stopped at a safe point; requeueing job ${SLURM_JOB_ID:-none}"
  scontrol requeue "${SLURM_JOB_ID:?no SLURM_JOB_ID to requeue}"
  exit 0
fi
# 0 finished; 2 refused/failed; 3 out of memory (RUN_DIR/oom.json); anything else is a crash.
exit "$rc"

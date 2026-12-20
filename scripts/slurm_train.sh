#!/bin/bash
# Thin Slurm template for one deep-svm training run on Yale Bouchet (A04).
#
# NOT YET RUN ON SLURM: written and shell-syntax-checked on a laptop. Every <PLACEHOLDER> below
# is a site fact nobody has verified yet; docs/BOUCHET_HPC.md says how to fill each one in.
#
# Submit (from the repo clone, after `uv sync --locked`):
#   CONFIG=config/baseline_r.yaml RUN_DIR=<SCRATCH>/deep-svm/runs/baseline_r sbatch scripts/slurm_train.sh
#
# Restart: the SAME command again. `--resume-latest` continues from RUN_DIR/ckpt_latest.pt when
# it exists and starts fresh when it does not, so one script serves the first launch, a Slurm
# requeue after a node failure or preemption (--requeue below) and a resubmission after
# TIMEOUT (Slurm does not requeue those by itself; just run sbatch again).
#
# `set -e` and no `|| true`: a failing nvidia-smi or uv sync must stop the job before it burns
# GPU hours on a CPU fallback. The config says `device: cuda`; training refuses to start if
# torch cannot see a GPU.
#SBATCH --job-name=deep-svm-train
#SBATCH --account=<ACCOUNT>
#SBATCH --partition=<GPU_PARTITION>
# One GPU. If the site needs a type, write gpu:<GPU_TYPE>:1 (placeholder, unverified).
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=<CPUS>
#SBATCH --mem=<MEMORY>
#SBATCH --time=<HH:MM:SS>
#SBATCH --requeue
# A requeued job appends to the same log instead of overwriting the first attempt's output.
#SBATCH --open-mode=append
#SBATCH --output=<SCRATCH>/deep-svm/logs/%x-%j.out
set -euo pipefail

: "${CONFIG:?set CONFIG, e.g. config/baseline_r.yaml}"
: "${RUN_DIR:?set RUN_DIR to a directory under scratch, not under \$HOME}"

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

echo "host=$(hostname) job=${SLURM_JOB_ID:-none} restart=${SLURM_RESTART_COUNT:-0} config=$CONFIG"
# First check of every GPU job: the locked torch (2.16.0, CUDA 13 wheels) needs driver >= 580.
nvidia-smi

# Never re-lock on the cluster; fail if uv.lock and pyproject.toml disagree.
uv sync --locked

uv run --locked python run.py train --config "$CONFIG" --out "$RUN_DIR" --resume-latest

#!/bin/bash
# B01: launch (or resume) the Mac CPU pilot of the Phase B seed-17 pair, R and B concurrently.
#
#   scripts/pilot_mac.sh            start both runs, fully detached, then return
#   scripts/pilot_mac.sh --dry-run  print the two commands and change nothing
#   scripts/pilot_mac.sh --stop     checkpoint both runs at their next safe point and exit 75
#
# Rerunning the launch command resumes: `--resume-latest` continues from <run>/ckpt_latest.pt when it
# exists and starts fresh when it does not. The two runs share nothing but the machine.
#
# This is a PILOT (config/pilot_cpu_*.yaml: the baseline recipe with L-BFGS cut to 500 iterations,
# on CPU). Its numbers are never the Phase B baseline.
#
# The production guard in `run.py train` refuses a dirty tree only for baseline_* configs, and these
# are pilot_* configs, so this script refuses a dirty tree itself: the checkpoints' provenance must
# name committed, reviewed code.
#
# Environment overrides:
#   THREADS            OMP/MKL threads PER RUN (default 4; the Mac has 10 cores and a parallel
#                      task may hold 2). Changing it between a start and a resume changes only
#                      the summation order inside BLAS, not the configuration fingerprint.
#   PILOT_ROOT         run root (default data/b01_pilot); runs go in $PILOT_ROOT/{R,B}/
#   PILOT_CONFIG_DIR   directory holding pilot_cpu_{r,b}.yaml (default config)
set -euo pipefail

mode="start"
case "${1:-}" in
  "") ;;
  --dry-run) mode="dry" ;;
  --stop) mode="stop" ;;
  *) echo "usage: $0 [--dry-run|--stop]" >&2; exit 2 ;;
esac

cd "$(dirname "${BASH_SOURCE[0]}")/.."
THREADS="${THREADS:-4}"
PILOT_ROOT="${PILOT_ROOT:-data/b01_pilot}"
CONFIG_DIR="${PILOT_CONFIG_DIR:-config}"

if [[ "$mode" == "stop" ]]; then
  for k in R B; do
    pidfile="$PILOT_ROOT/$k/.train.pid"
    if [[ -s "$pidfile" ]] && kill -0 "$(cat "$pidfile")" 2>/dev/null; then
      echo "$k: SIGUSR1 to pid $(cat "$pidfile") (checkpoints at the next safe point, at worst one L-BFGS segment, then exits 75)"
      kill -USR1 "$(cat "$pidfile")"
    else
      echo "$k: not running"
    fi
  done
  exit 0
fi

if [[ -n "$(git status --porcelain)" ]]; then
  echo "refusing to start: the working tree is dirty (provenance must name committed code)" >&2
  git status --short >&2
  exit 1
fi

for k in R B; do
  lower="$(echo "$k" | tr '[:upper:]' '[:lower:]')"
  cfg="$CONFIG_DIR/pilot_cpu_$lower.yaml"
  run="$PILOT_ROOT/$k"
  cmd=(caffeinate -i uv run --frozen --no-sync python run.py train --config "$cfg" --out "$run" --resume-latest)
  if [[ "$mode" == "dry" ]]; then
    echo "$k: OMP_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS ${cmd[*]} > $run/train.log 2>&1"
    continue
  fi
  mkdir -p "$run"
  # Refuse a second launch while this run is alive (run.py also locks, but fail early and loudly).
  if [[ -s "$run/.train.pid" ]] && kill -0 "$(cat "$run/.train.pid")" 2>/dev/null; then
    echo "$k: already running as pid $(cat "$run/.train.pid"); not starting a second copy" >&2
    exit 1
  fi
done

if [[ "$mode" == "dry" ]]; then
  echo "dry run: nothing started"
  exit 0
fi

# Verify the environment matches the lock (no re-locking); a no-op when already synced.
uv sync --locked

for k in R B; do
  lower="$(echo "$k" | tr '[:upper:]' '[:lower:]')"
  run="$PILOT_ROOT/$k"
  OMP_NUM_THREADS="$THREADS" MKL_NUM_THREADS="$THREADS" nohup \
    caffeinate -i uv run --frozen --no-sync python run.py train \
      --config "$CONFIG_DIR/pilot_cpu_$lower.yaml" --out "$run" --resume-latest \
    >> "$run/train.log" 2>&1 < /dev/null &
  echo "$k: launcher pid $! (log $run/train.log)"
  disown
done

cat <<MSG
Started R and B at $THREADS threads each. The training process pid is written to
$PILOT_ROOT/{R,B}/.train.pid once it is up.
Stop cleanly:  scripts/pilot_mac.sh --stop   (SIGUSR1: checkpoint, exit 75)
Resume:        scripts/pilot_mac.sh          (same command)
Progress:      tail -f $PILOT_ROOT/R/train.log $PILOT_ROOT/B/train.log
MSG

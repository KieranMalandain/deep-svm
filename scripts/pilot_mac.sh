#!/bin/bash
# B01/B04M: launch (or resume) Mac CPU pilot runs, concurrently and fully detached.
#
#   scripts/pilot_mac.sh            start the runs, then return
#   scripts/pilot_mac.sh --dry-run  print the commands and change nothing
#   scripts/pilot_mac.sh --stop     checkpoint every run at its next safe point and exit 75
#
# With no RUNS this is the B01 pair, R and B, into data/b01_pilot/{R,B}/ (unchanged since B01).
# B04M generalises it with a run list:
#
#   RUNS="ctl:config/pilot_v2_ctl.yaml a010:config/pilot_v2_a010.yaml:2 bs:config/pilot_v2_bs.yaml"
#
# Each item is NAME:CONFIG[:THREADS]. NAME is the run directory ($PILOT_ROOT/NAME/); the optional
# THREADS overrides $THREADS for that run. With RUNS set, PILOT_ROOT defaults to data/b04m_pilot.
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
#   RUNS               space-separated NAME:CONFIG[:THREADS] list (default: the B01 R and B pair)
#   THREADS            OMP/MKL threads PER RUN (default 4; the Mac has 10 cores and a parallel
#                      task may hold 2). Changing it between a start and a resume changes only
#                      the summation order inside BLAS, not the configuration fingerprint.
#   PILOT_ROOT         run root (default data/b01_pilot, or data/b04m_pilot with RUNS)
#   OUT_ROOT           run root outside the repo (e.g. off iCloud-synced ~/Documents); wins over
#                      PILOT_ROOT. Runs go in $OUT_ROOT/<name>/ (the default pair in $OUT_ROOT/{R,B}/).
#                      Give --stop and every resume the same OUT_ROOT.
#   PILOT_CONFIG_DIR   directory holding pilot_cpu_{r,b}.yaml for the default pair (default config)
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
CONFIG_DIR="${PILOT_CONFIG_DIR:-config}"
if [[ -n "${RUNS:-}" ]]; then
  PILOT_ROOT="${OUT_ROOT:-${PILOT_ROOT:-data/b04m_pilot}}"
  run_list="$RUNS"
else
  PILOT_ROOT="${OUT_ROOT:-${PILOT_ROOT:-data/b01_pilot}}"
  run_list="R:$CONFIG_DIR/pilot_cpu_r.yaml B:$CONFIG_DIR/pilot_cpu_b.yaml"
fi

names=(); configs=(); threads=()
set -f  # the run list is split on spaces only: a '*' in it must not glob-expand
for item in $run_list; do
  IFS=: read -r n c t extra <<< "$item"
  if [[ -z "$n" || -z "$c" || -n "$extra" || ! "$n" =~ ^[A-Za-z0-9_-]+$ ]]; then
    echo "bad run '$item': expected NAME:CONFIG[:THREADS] (NAME in [A-Za-z0-9_-])" >&2; exit 2
  fi
  if [[ -n "${t:-}" && ! "$t" =~ ^[0-9]+$ ]]; then
    echo "bad run '$item': threads '$t' is not a positive integer" >&2; exit 2
  fi
  if [[ "${t:-$THREADS}" == "0" || ! "${t:-$THREADS}" =~ ^[0-9]+$ ]]; then
    echo "bad threads '${t:-$THREADS}' for run '$n'" >&2; exit 2
  fi
  if [[ ! -f "$c" ]]; then
    echo "bad run '$item': config file '$c' does not exist (relative to $PWD)" >&2; exit 2
  fi
  for seen in ${names[@]+"${names[@]}"}; do
    [[ "$seen" == "$n" ]] && { echo "duplicate run name '$n'" >&2; exit 2; }
  done
  names+=("$n"); configs+=("$c"); threads+=("${t:-$THREADS}")
done
set +f
if [[ ${#names[@]} -eq 0 ]]; then echo "RUNS is empty" >&2; exit 2; fi

if [[ "$mode" == "stop" ]]; then
  for k in "${names[@]}"; do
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

for i in "${!names[@]}"; do
  k="${names[$i]}"; cfg="${configs[$i]}"; th="${threads[$i]}"
  run="$PILOT_ROOT/$k"
  cmd=(caffeinate -i uv run --frozen --no-sync python run.py train --config "$cfg" --out "$run" --resume-latest)
  if [[ "$mode" == "dry" ]]; then
    echo "$k: OMP_NUM_THREADS=$th MKL_NUM_THREADS=$th ${cmd[*]} > $run/train.log 2>&1"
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

for i in "${!names[@]}"; do
  k="${names[$i]}"; th="${threads[$i]}"
  run="$PILOT_ROOT/$k"
  OMP_NUM_THREADS="$th" MKL_NUM_THREADS="$th" nohup \
    caffeinate -i uv run --frozen --no-sync python run.py train \
      --config "${configs[$i]}" --out "$run" --resume-latest \
    >> "$run/train.log" 2>&1 < /dev/null &
  echo "$k: launcher pid $! (log $run/train.log)"
  disown
done

cat <<MSG
Started ${names[*]} (threads per run: ${threads[*]}). Each training process pid is written to
$PILOT_ROOT/<name>/.train.pid once it is up.
Stop cleanly:  scripts/pilot_mac.sh --stop   (SIGUSR1: checkpoint, exit 75; same RUNS/PILOT_ROOT)
Resume:        scripts/pilot_mac.sh          (same command)
Progress:      tail -f $PILOT_ROOT/<name>/train.log
MSG

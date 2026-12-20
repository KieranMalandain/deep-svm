"""scripts/slurm_train.sh on a laptop: syntax, placeholder guard, SIGUSR1 forwarding and requeue.

Slurm, uv, nvidia-smi, flock and scontrol are replaced by tiny fakes on PATH, so this tests the
SHELL LOGIC only (trap, background child, wait loop, exit-code routing, requeue call). It says
nothing about the real Slurm signal timing or about Bouchet; both are untested there.
"""

from __future__ import annotations

import os
import signal
import stat
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import pytest

from deep_svm.config import ROOT

SCRIPT = ROOT / "scripts" / "slurm_train.sh"
BASH = "/bin/bash"

FAKE_TRAIN = textwrap.dedent(
    """
    import os, signal, sys, time
    out = sys.argv[sys.argv.index("--out") + 1]
    open(os.path.join(out, ".train.pid"), "w").write(str(os.getpid()))
    stopped = []
    signal.signal(signal.SIGUSR1, lambda *_: stopped.append(1))
    mode = os.environ["FAKE_MODE"]
    if mode == "exit":
        sys.exit(int(os.environ["FAKE_RC"]))
    deadline = time.time() + 30
    while not stopped and time.time() < deadline:
        time.sleep(0.02)
    sys.exit(75 if stopped else 9)
    """
)


def _fake_bin(tmp: Path) -> Path:
    bin_dir = tmp / "bin"
    bin_dir.mkdir()
    (tmp / "fake_train.py").write_text(FAKE_TRAIN, encoding="utf-8")
    scripts = {
        "uv": (
            "#!/bin/bash\n"
            'echo "uv $*" >> "$FAKE_LOG"\n'
            'if [[ "$1" == "sync" ]]; then exit 0; fi\n'
            # `uv run --frozen --no-sync python run.py train ...` -> the fake trainer;
            # `... python -` (the provenance heredoc) just consumes stdin.
            'if [[ "$*" == *"run.py train"* ]]; then shift 4; shift; shift; '
            f'exec {sys.executable} {tmp / "fake_train.py"} "$@"; fi\n'
            "cat > /dev/null\n"
        ),
        "nvidia-smi": '#!/bin/bash\necho "nvidia-smi" >> "$FAKE_LOG"\n',
        "flock": "#!/bin/bash\nexit 0\n",  # macOS has no flock(1); the harness tests the glue only
        "scontrol": '#!/bin/bash\necho "scontrol $*" >> "$FAKE_LOG"\n',
    }
    for name, body in scripts.items():
        path = bin_dir / name
        path.write_text(body, encoding="utf-8")
        path.chmod(path.stat().st_mode | stat.S_IEXEC)
    return bin_dir


def _env(tmp: Path, bin_dir: Path, **extra: str) -> dict[str, str]:
    env = {
        "PATH": f"{bin_dir}:/usr/bin:/bin",
        "HOME": str(tmp),
        "CONFIG": "config/baseline_r.yaml",
        "RUN_DIR": str(tmp / "run"),
        "CHUNK_SIZE": "8192",
        "UV_BIN_DIR": str(bin_dir),
        "UV_CACHE_DIR": str(tmp / "cache"),
        "UV_PROJECT_ENVIRONMENT": str(tmp / "venv"),
        "UV_PYTHON_INSTALL_DIR": str(tmp / "py"),
        "SLURM_JOB_ID": "4242",
        "SLURM_CPUS_PER_TASK": "6",
        "SLURM_RESTART_COUNT": "0",
        "REPO_DIR": str(ROOT),
        "FAKE_LOG": str(tmp / "log.txt"),
        **extra,
    }
    return env


def test_script_is_valid_bash_with_the_required_directives():
    subprocess.run([BASH, "-n", str(SCRIPT)], check=True)
    text = SCRIPT.read_text()
    for needle in (
        "#SBATCH --signal=B:USR1@600",
        "#SBATCH --requeue",
        "#SBATCH --gres=gpu:<GPU_TYPE>:1",
        "uv sync --locked --offline",
        "uv run --frozen --no-sync",
        "UV_LINK_MODE=copy",
        'OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK',
        'CUBLAS_WORKSPACE_CONFIG=":4096:8"',
        "scontrol requeue",
    ):
        assert needle in text, needle
    assert "uv run --locked" not in text  # the old re-syncing form


def test_unfilled_placeholders_stop_the_job_before_anything_runs(tmp_path: Path):
    bin_dir = _fake_bin(tmp_path)
    env = _env(tmp_path, bin_dir)
    del env["UV_CACHE_DIR"]
    done = subprocess.run([BASH, str(SCRIPT)], env=env, capture_output=True, text=True, cwd=ROOT)
    assert done.returncode == 1 and "UV_CACHE_DIR still contains a <PLACEHOLDER>" in done.stderr
    assert not (tmp_path / "log.txt").exists()  # not even uv was called


def test_missing_chunk_size_is_refused(tmp_path: Path):
    bin_dir = _fake_bin(tmp_path)
    env = _env(tmp_path, bin_dir)
    del env["CHUNK_SIZE"]
    done = subprocess.run([BASH, str(SCRIPT)], env=env, capture_output=True, text=True, cwd=ROOT)
    assert done.returncode != 0 and "CHUNK_SIZE" in done.stderr


@pytest.mark.parametrize("rc", [0, 2, 3])
def test_exit_codes_pass_through_and_only_75_requeues(tmp_path: Path, rc: int):
    bin_dir = _fake_bin(tmp_path)
    env = _env(tmp_path, bin_dir, FAKE_MODE="exit", FAKE_RC=str(rc))
    done = subprocess.run([BASH, str(SCRIPT)], env=env, capture_output=True, text=True, cwd=ROOT)
    assert done.returncode == rc, done.stderr
    log = (tmp_path / "log.txt").read_text()
    assert "uv sync --locked --offline" in log and "scontrol" not in log
    assert "--chunk-size 8192 --resume-latest" in log


def test_sigusr1_is_forwarded_to_the_python_pid_and_the_job_requeues(tmp_path: Path):
    bin_dir = _fake_bin(tmp_path)
    env = _env(tmp_path, bin_dir, FAKE_MODE="wait")
    proc = subprocess.Popen(
        [BASH, str(SCRIPT)], env=env, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True,
    )  # fmt: skip
    pid_file = tmp_path / "run" / ".train.pid"
    deadline = time.time() + 30
    while time.time() < deadline and not (pid_file.exists() and pid_file.read_text()):
        time.sleep(0.05)
    assert pid_file.exists(), "the fake trainer never started"
    time.sleep(0.3)  # let the script reach its wait loop
    proc.send_signal(signal.SIGUSR1)  # what Slurm's --signal=B:USR1@600 does to the batch shell
    stdout, stderr = proc.communicate(timeout=30)
    assert proc.returncode == 0, stderr
    assert "SIGUSR1 received: asking pid" in stdout and "requeueing job 4242" in stdout
    assert "scontrol requeue 4242" in (tmp_path / "log.txt").read_text()


def test_the_python_side_of_the_contract_is_exit_75_and_the_pid_file():
    from deep_svm.train import loop

    assert loop.EXIT_INTERRUPTED == 75 and loop.PID_FILE == ".train.pid"
    assert os.name == "posix"

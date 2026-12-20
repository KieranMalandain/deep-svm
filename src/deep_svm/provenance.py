"""Who produced this run: code, environment, hardware and scheduler facts (A06, review I3).

One ``session`` record is built per PROCESS START and appended to the checkpoint's ``sessions``
list, so a run that was requeued three times shows three sessions, each with its own host, GPU,
Slurm restart count and git state. The list is VOLATILE for checkpoint diffs (two correct runs of
the same computation differ in host and time), but it is what makes a result attributable: the
exact commit, lock and config, the driver and CUDA stack, and which GPU computed which segment.

Source commit. Inside a git checkout the SHA, the dirty flag and ``git describe`` come from git.
A ``git archive`` export has no ``.git``; ``.gitattributes`` marks ``SOURCE_COMMIT`` as
``export-subst`` so the archive carries the SHA and ``git describe`` text git substituted at
export time. In a normal checkout that file still holds the literal ``$Format:...$`` placeholders,
which are recognised and ignored. An export's dirty flag is unknowable (``None``): the archive is
by construction a pinned commit, never a working tree.

Production guard. A ``baseline_*`` config is the evidence for the study, so ``enforce_clean``
refuses to train it from a dirty tree, or from a tree whose commit cannot be established at all,
unless ``--allow-dirty`` says so deliberately; the flag is recorded in the session.
"""

from __future__ import annotations

import hashlib
import os
import platform
import re
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import torch

from deep_svm.config import ROOT

SOURCE_COMMIT_FILE = "SOURCE_COMMIT"
_SHA = re.compile(r"[0-9a-f]{40}")
_SLURM_KEYS = (
    "SLURM_JOB_ID",
    "SLURM_JOB_NAME",
    "SLURM_ARRAY_JOB_ID",
    "SLURM_ARRAY_TASK_ID",
    "SLURM_RESTART_COUNT",
    "SLURM_JOB_NODELIST",
    "SLURM_JOB_PARTITION",
    "SLURM_JOB_ACCOUNT",
    "SLURM_CPUS_PER_TASK",
    "SLURM_MEM_PER_NODE",
    "SLURM_JOB_GPUS",
    "SLURM_GPUS_ON_NODE",
    "SLURM_JOB_END_TIME",
)


def sha256_file(path: Path) -> str | None:
    """SHA-256 of a file's bytes, or None when it does not exist."""
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _git(root: Path, *args: str) -> str | None:
    try:
        done = subprocess.run(
            ["git", "-C", str(root), *args],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    return done.stdout.strip() if done.returncode == 0 else None


def parse_source_commit(text: str) -> dict[str, str | None]:
    """The SHA and describe text from an export-subst ``SOURCE_COMMIT`` file, if expanded."""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    sha = lines[0] if lines and _SHA.fullmatch(lines[0]) else None
    describe = lines[1] if sha and len(lines) > 1 and not lines[1].startswith("$Format") else None
    return {"sha": sha, "describe": describe}


def git_state(root: Path = ROOT) -> dict[str, Any]:
    """Commit, dirty flag and describe of the code that is running.

    ``source`` says where the answer came from: ``git`` (a checkout), ``export-subst`` (a
    ``git archive`` export) or ``unknown`` (neither, so the code cannot be attributed).
    """
    if (root / ".git").exists():
        sha = _git(root, "rev-parse", "HEAD")
        if sha is not None:
            status = _git(root, "status", "--porcelain")
            return {
                "source": "git",
                "sha": sha,
                "dirty": None if status is None else bool(status),
                "describe": _git(root, "describe", "--tags", "--always"),
            }
    marker = root / SOURCE_COMMIT_FILE
    if marker.is_file():
        parsed = parse_source_commit(marker.read_text(encoding="utf-8"))
        if parsed["sha"]:
            return {"source": "export-subst", "sha": parsed["sha"], "dirty": None,
                    "describe": parsed["describe"]}  # fmt: skip
    return {"source": "unknown", "sha": None, "dirty": None, "describe": None}


def is_production_config(config_path: Path | None) -> bool:
    """``baseline_*`` configs are the study's evidence; everything else is a trial or a test."""
    return config_path is not None and config_path.name.startswith("baseline_")


def enforce_clean(config_path: Path | None, git: dict[str, Any], allow_dirty: bool) -> None:
    """Refuse to run a production config from a dirty or unattributable tree."""
    if allow_dirty or not is_production_config(config_path):
        return
    if git["source"] == "unknown":
        raise ValueError(
            f"{config_path} is a production config but the code's commit cannot be established "
            "(no .git and no expanded SOURCE_COMMIT): run from a git checkout or a `git archive` "
            "export of an exact commit, or pass --allow-dirty to record that you chose not to."
        )
    if git["source"] == "git" and git["dirty"] is None:
        raise ValueError(
            f"{config_path} is a production config and `git status` failed, so the tree cannot "
            "be shown clean: fix the git checkout or pass --allow-dirty to record the choice."
        )
    if git["dirty"]:
        raise ValueError(
            f"{config_path} is a production config and the working tree is dirty "
            f"(HEAD {git['sha']}): commit or stash first so the results cite a real commit, or "
            "pass --allow-dirty (recorded in the run's provenance)."
        )


def glibc_version() -> str | None:
    """glibc version string on Linux, None elsewhere (torch's CUDA wheels need >= 2.28)."""
    try:
        text = os.confstr("CS_GNU_LIBC_VERSION")
    except (ValueError, OSError, AttributeError):
        text = None
    if text and text.startswith("glibc "):
        return text.split()[1]
    name, version = platform.libc_ver()
    return version if name == "glibc" and version else None


def glibc_at_least(minimum: tuple[int, int], version: str | None = None) -> bool | None:
    """True/False on glibc, None where there is no glibc to compare."""
    found = glibc_version() if version is None else version
    if found is None:
        return None
    major, minor = (int(part) for part in re.findall(r"\d+", found)[:2])
    return (major, minor) >= minimum


def nvidia_smi() -> dict[str, str | None]:
    """Driver version, GPU name and MIG mode from ``nvidia-smi`` (all None without it)."""
    fields = "driver_version,name,mig.mode.current,memory.total"
    try:
        done = subprocess.run(
            ["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        done = None
    empty: dict[str, str | None] = dict.fromkeys(("driver", "name", "mig_mode", "memory"))
    if done is None or done.returncode != 0 or not done.stdout.strip():
        return empty
    first = [part.strip() for part in done.stdout.splitlines()[0].split(",")]
    first += [""] * (4 - len(first))
    return {"driver": first[0], "name": first[1], "mig_mode": first[2], "memory": first[3]}


def cpu_model() -> dict[str, Any]:
    """CPU model string and whether it advertises AVX-512 (N4: np.tanh differs by ulp there)."""
    model, flags = platform.processor() or platform.machine(), ""
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        text = cpuinfo.read_text(encoding="utf-8", errors="replace")
        names = re.findall(r"model name\s*:\s*(.+)", text)
        found = re.findall(r"flags\s*:\s*(.+)", text)
        model = names[0].strip() if names else model
        flags = found[0] if found else ""
    elif sys.platform == "darwin":
        try:
            model = (
                subprocess.run(
                    ["sysctl", "-n", "machdep.cpu.brand_string"],
                    capture_output=True,
                    text=True,
                    timeout=10,
                    check=False,
                ).stdout.strip()
                or model
            )
        except (OSError, subprocess.TimeoutExpired):
            pass
    return {"model": model, "avx512": "avx512f" in flags.split() if flags else None}


def gpu_properties(device: torch.device) -> dict[str, Any] | None:
    """Properties of the CUDA device in use; None on CPU or when CUDA is not usable."""
    if device.type != "cuda" or not torch.cuda.is_available():
        return None
    props = torch.cuda.get_device_properties(device)
    return {
        "name": props.name,
        "capability": f"{props.major}.{props.minor}",
        "sm_count": props.multi_processor_count,
        "memory_bytes": int(props.total_memory),
        "index": device.index if device.index is not None else torch.cuda.current_device(),
    }


def determinism_flags() -> dict[str, Any]:
    """The flags that decide whether a CUDA run repeats itself (review I4)."""
    return {
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
        "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "torch_threads": torch.get_num_threads(),
    }


def gpu_peak_mb(device: torch.device) -> float | None:
    """Peak CUDA memory allocated since the last reset, MiB; None off CUDA."""
    if device.type != "cuda":
        return None
    return torch.cuda.max_memory_allocated(device) / (1024 * 1024)


def reset_gpu_peak(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)


def session_record(
    *,
    config_sha256: str,
    config_path: Path | None,
    device: torch.device,
    allow_dirty: bool,
    root: Path = ROOT,
) -> dict[str, Any]:
    """Everything worth knowing about THIS process, built once at start."""
    smi = nvidia_smi() if device.type == "cuda" else {}
    return {
        "started_unix": time.time(),
        "host": socket.gethostname(),
        "pid": os.getpid(),
        "git": git_state(root),
        "allow_dirty": allow_dirty,
        "uv_lock_sha256": sha256_file(root / "uv.lock"),
        "config_sha256": config_sha256,
        "config_file": None if config_path is None else config_path.name,
        "config_file_sha256": None if config_path is None else sha256_file(config_path),
        "torch": str(torch.__version__),
        "torch_cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version() if device.type == "cuda" else None,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "glibc": glibc_version(),
        "device": device.type,
        "gpu": gpu_properties(device),
        "driver": smi.get("driver"),
        "mig_mode": smi.get("mig_mode"),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "slurm": {key: os.environ[key] for key in _SLURM_KEYS if key in os.environ},
        "determinism": determinism_flags(),
    }

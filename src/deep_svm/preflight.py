"""One go/no-go for the first Bouchet session (A06; checks P0-P10 of the task specification).

``run_preflight`` prints one row per check (PASS, WARN, FAIL or SKIP with the measured value and
the threshold), writes ``preflight.json`` and ends with exactly one line:

    PREFLIGHT GO chunk_size=... gpu=... forecast_R=... forecast_B=... recommended_time=...
    PREFLIGHT NO-GO: ...
    PREFLIGHT MAC-DRY-RUN ...        (device cpu: GPU-only checks skipped; never a GO)

Why a dry run exists at all: the Mac cannot say whether Bouchet works, but it can say whether the
preflight itself runs end to end, so the first minutes on a scarce GPU node are not spent
debugging the checker. Every check that does not need a GPU still runs for real on the Mac (the
seed-portability, signal-path, restart and reference comparisons); the GPU-only ones (P0 driver
and CUDA facts, P2, P4, P6, P7, P8) are SKIPPED with the reason, and nothing here is ever
reported as passed on CUDA unless it ran on CUDA.

The reference. P3 and P5 compare against ``A06_preflight_reference.json``, produced on the Mac
by ``run.py preflight --write-reference`` (float64 CPU). It is deliberately compact (a few tens
of KB): hashes where bits must match, a short head of the warped-x column where a few ulp of
libm difference are allowed, per-tensor norms and fixed random projections of the weights
(a fingerprint, not the weights: it detects a relative change of ~1e-9 in a weight tensor, it
does not bound the difference of every single weight), and the RAR selection itself.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import math
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

from deep_svm import provenance
from deep_svm.config import ROOT, TrainConfig, label_config, train_config
from deep_svm.model import DeepONet, DeepONetConfig
from deep_svm.pde import Points, apply_operator, evaluate_loss
from deep_svm.sampling import sample_points
from deep_svm.train.checkpoint import (
    config_fingerprint,
    diff_checkpoints,
    load_checkpoint,
    save_checkpoint,
)
from deep_svm.train.evaluate import jump_table, model_from_checkpoint, score_validation
from deep_svm.train.loop import (
    EXIT_INTERRUPTED,
    StopFlag,
    TrainingInterrupted,
    TrainingOutOfMemory,
    draw_batch_indices,
    enforce_determinism,
    run_training,
)
from deep_svm.train.rar import refine, to_points
from deep_svm.train.seeds import derive_seed, stream_rng

F64 = torch.float64
REFERENCE_PATH = ROOT / "docs/campaigns/2026-12-phase-a/results/A06_preflight_reference.json"
REFERENCE_COMMAND = (
    "uv run python run.py preflight --write-reference "
    "docs/campaigns/2026-12-phase-a/results/A06_preflight_reference.json "
    "--out <scratch> --run-dir-parent <scratch>   # on the Mac, float64 CPU, clean tree"
)
SMOKE = Path("config/training_smoke.yaml")
BASELINE = Path("config/baseline_r.yaml")
MIN_DRIVER = 580
EXPECTED_TORCH = "2.16.0"
EXPECTED_LABEL_MANIFEST = "d2af7b87"
EXPECTED_LABEL_FILES = 213
CLOSURES_PER_ITERATION = (1.1, 6.2)  # measured bounds on the Mac (A04); the GPU value is P7's
CHUNKS = (2048, 8192, 32768, 65536)
GEMM_N = 8192
ADAM_WARMUP = 5
PROJECTION_SEED = 20261220
BATCH_STEPS = 50
X_HEAD = {"interior": 1024, "atm": 256, "boundary": 256}
ULP_LIMIT = 4
FORECAST_CPI_BOUNDS = CLOSURES_PER_ITERATION
SMOKE_POINTS = ("adam_000025", "rar_before_000050", "lbfgs_000002")

PASS, WARN, FAIL, SKIP = "PASS", "WARN", "FAIL", "SKIP"


@dataclass
class Check:
    id: str
    name: str
    status: str
    measured: str = ""
    threshold: str = ""
    note: str = ""
    data: dict[str, Any] = field(default_factory=dict)

    def line(self) -> str:
        parts = [f"[{self.status:4}] {self.id:<4} {self.name}"]
        if self.measured:
            parts.append(f"measured: {self.measured}")
        if self.threshold:
            parts.append(f"threshold: {self.threshold}")
        if self.note:
            parts.append(self.note)
        return " | ".join(parts)


@dataclass(frozen=True)
class PreflightOptions:
    out: Path
    run_dir_parent: Path
    device: str = "cpu"
    labels: bool = False
    partition_max_s: float | None = None
    lead_seconds: float = 600.0
    p7_budget_s: float = 1200.0
    reference: Path = REFERENCE_PATH
    root: Path = ROOT


class Board:
    """Collects check rows and prints each one as it lands (a long run shows progress)."""

    def __init__(
        self, echo: Callable[[str], None], on_add: Callable[[], None] | None = None
    ) -> None:
        self.rows: list[Check] = []
        self.echo = echo
        self.on_add = on_add  # called after every row: preflight.json is rewritten as it grows

    def add(
        self,
        id: str,
        name: str,
        status: str,
        measured: str = "",
        threshold: str = "",
        note: str = "",
        **data: Any,
    ) -> Check:
        row = Check(id, name, status, measured, threshold, note, data)
        self.rows.append(row)
        self.echo(row.line())
        if self.on_add is not None:
            self.on_add()
        return row

    def statuses(self, *prefixes: str) -> list[Check]:
        return [r for r in self.rows if not prefixes or r.id.startswith(prefixes)]


# ------------------------------------------------------------------------------ small helpers


def _sha(array: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(array, dtype="<f8").tobytes()).hexdigest()


def state_dict_sha256(state: dict[str, torch.Tensor]) -> str:
    h = hashlib.sha256()
    for key in sorted(state):
        h.update(key.encode())
        h.update(state[key].detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def fingerprint_state(state: dict[str, torch.Tensor]) -> dict[str, dict[str, Any]]:
    """Per tensor: shape, L2 norm, sum and three fixed random projections (see module docstring)."""
    rng = np.random.default_rng(PROJECTION_SEED)
    out: dict[str, dict[str, Any]] = {}
    for key in sorted(state):
        values = state[key].detach().cpu().to(torch.float64).numpy().ravel()
        proj = rng.standard_normal((3, values.size)) @ values
        out[key] = {
            "shape": list(state[key].shape),
            "l2": float(np.linalg.norm(values)),
            "sum": float(values.sum()),
            "proj": [float(v) for v in proj],
        }
    return out


def compare_fingerprints(ours: dict[str, dict[str, Any]], ref: dict[str, dict[str, Any]]) -> float:
    """Largest |difference| / tensor L2 over every fingerprint scalar (inf on a shape mismatch)."""
    if set(ours) != set(ref):
        return math.inf
    worst = 0.0
    for key, expected in ref.items():
        got = ours[key]
        if got["shape"] != expected["shape"]:
            return math.inf
        scale = max(expected["l2"], 1e-300)
        for a, b in (
            (got["l2"], expected["l2"]),
            (got["sum"], expected["sum"]),
            *zip(got["proj"], expected["proj"], strict=True),
        ):
            worst = max(worst, abs(a - b) / scale)
    return worst


def ulp_distance(values: np.ndarray, expected: np.ndarray) -> float:
    spacing = np.spacing(np.abs(expected))
    spacing = np.where(spacing == 0, np.spacing(0.0), spacing)
    return float(np.max(np.abs(values - expected) / spacing)) if values.size else 0.0


def _fmt_duration(seconds: float) -> str:
    seconds = max(0, round(seconds))
    days, rest = divmod(seconds, 86400)
    hours, rest = divmod(rest, 3600)
    minutes, secs = divmod(rest, 60)
    base = f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{days}-{base}" if days else base


def parse_duration(text: str) -> float:
    """``HH:MM:SS``, ``D-HH:MM:SS`` or ``MM:SS`` to seconds (Slurm's own time formats)."""
    days = 0
    if "-" in text:
        day_part, text = text.split("-", 1)
        days = int(day_part)
    parts = [int(p) for p in text.split(":")]
    while len(parts) < 3:
        parts.insert(0, 0)
    hours, minutes, seconds = parts[-3:]
    return float(days * 86400 + hours * 3600 + minutes * 60 + seconds)


def _smoke_config(opts: PreflightOptions, **updates: Any) -> TrainConfig:
    cfg = train_config(SMOKE, opts.root)
    return cfg.model_copy(update={"device": opts.device, "chunk_size": 512, **updates})


def _device(opts: PreflightOptions) -> torch.device:
    return torch.device(opts.device)


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


# Memory queries go through these so the throughput logic (P6-P8) can be exercised on a CPU in
# the tests. On CPU there is no device memory to measure: peak 0, capacity effectively unlimited.


def _reset_peak(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)


def _peak_bytes(device: torch.device) -> int:
    return int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0


def _total_memory(device: torch.device) -> int:
    if device.type == "cuda":
        return int(torch.cuda.get_device_properties(device).total_memory)
    return 1 << 40


# ----------------------------------------------------------------------- the Mac reference (P3)


def _pool_record(name: str, trunk: np.ndarray, branch: np.ndarray) -> dict[str, Any]:
    return {
        "rows": int(trunk.shape[0]),
        "branch_sha256": [_sha(branch[:, i]) for i in range(branch.shape[1])],
        "nu_sha256": _sha(trunk[:, 1]),
        "tau_sha256": _sha(trunk[:, 2]),
        "x_sha256": _sha(trunk[:, 0]),
        "x_head": [float(v) for v in trunk[: X_HEAD[name], 0]],
    }


def measure_seed_portability() -> dict[str, Any]:
    """Everything P3 compares: initial weights, baseline sample pools, Adam batch indices."""
    cfg = train_config(BASELINE)
    torch.manual_seed(cfg.seed)
    shape = DeepONetConfig(width=cfg.model.width, p=cfg.model.p, depth=cfg.model.depth)
    model = DeepONet(shape, F64)
    pools: dict[str, Any] = {}
    sizes = {"interior": cfg.data.interior, "atm": cfg.data.atm, "boundary": cfg.data.boundary}
    for warp in ("R", "B"):
        kinds = {"interior": warp, "atm": "atm", "boundary": "boundary"}
        pools[warp] = {}
        for name, count in sizes.items():
            if warp == "B" and name != "interior":
                continue  # ATM and boundary sets do not depend on the interior warp
            draw = sample_points(count, derive_seed(cfg.seed, name), kinds[name])  # type: ignore[arg-type]
            pools[warp][name] = _pool_record(name, draw.trunk, draw.branch)
    assert cfg.adam.batch is not None
    rng = stream_rng(cfg.seed, "batch")
    batches = []
    for _ in range(BATCH_STEPS):
        ii, aa, bb = draw_batch_indices(
            rng, cfg.adam.batch, (sizes["interior"], sizes["atm"], sizes["boundary"])
        )
        batches.append([int(ii.sum()), int(aa.sum()), int(bb.sum())])
    return {
        "initial_state_sha256": state_dict_sha256(model.state_dict()),
        "pools": pools,
        "batch_sums": batches,
    }


def capture_rar_selection(checkpoint: Path, device: torch.device) -> dict[str, list[int]]:
    """Redo the RAR event stored in a ``rar_before`` checkpoint, returning what it selected."""
    payload = load_checkpoint(checkpoint, "cpu")
    cfg = TrainConfig.model_validate(payload["config"])
    shape = DeepONetConfig(cfg.model.width, cfg.model.p, cfg.model.depth)
    model = DeepONet(shape, F64)
    model.load_state_dict(payload["model"])
    model.to(device)
    pool = payload["pools"]["interior"]
    interior = Points(pool["branch"].to(device), pool["trunk"].to(device))
    rng = np.random.default_rng()
    rng.bit_generator.state = payload["rng"]["numpy_rar"]
    capture: dict[str, np.ndarray] = {}
    refine(
        model,
        interior,
        cfg.rar,
        warp=cfg.data.warp,
        seed=derive_seed(cfg.seed, "interior"),
        offset=int(payload["rng"]["interior_sobol_offset"]),
        rng=rng,
        chunk_size=cfg.chunk_size,
        step=int(payload["adam_step"]),
        capture=capture,
    )
    return {k: [int(i) for i in v] for k, v in capture.items()}


def measure_smoke(run: Path, opts: PreflightOptions) -> dict[str, Any]:
    """Run the smoke config end to end in ``run`` and summarise it for comparison."""
    result = run_training(_smoke_config(opts), run)
    first = result.summary
    history = json.loads((run / "history.json").read_text())
    final = load_checkpoint(result.final_checkpoint)
    fingerprints = {
        name: fingerprint_state(load_checkpoint(run / f"ckpt_{name}.pt")["model"])
        for name in ("adam_000025", "adam_end", "final")
    }
    rar = capture_rar_selection(run / "ckpt_rar_before_000050.pt", _device(opts))
    events = final["rar_events"]
    inner = next(iter(final["lbfgs"]["state"].values()))
    return {
        "step1_losses": {
            k: history["adam"][0][k] for k in ("total", "interior", "boundary", "atm")
        },
        "model_fingerprint": fingerprints,
        "final_losses": final["final"],
        "rar": {
            **rar,
            "best_sha256": events[0]["best_sha256"],
            "slots_sha256": events[0]["slots_sha256"],
        },
        "lbfgs_internals": {
            "n_iter": int(inner["n_iter"]),
            "func_evals": int(inner["func_evals"]),
            "t": float(inner["t"]),
        },
        "counters": first["counters"],
    }


def build_reference(opts: PreflightOptions) -> dict[str, Any]:
    """Measure everything P3 and P5 compare, on this machine, as the committed reference."""
    run = opts.run_dir_parent / "reference_smoke"
    shutil.rmtree(run, ignore_errors=True)
    return {
        "about": "Mac float64 CPU reference for run.py preflight (P3, P5). Not a result.",
        "command": REFERENCE_COMMAND,
        "created_with": {
            "torch": str(torch.__version__),
            "numpy": np.__version__,
            "git": provenance.git_state(opts.root),
            "uv_lock_sha256": provenance.sha256_file(opts.root / "uv.lock"),
            "smoke_config_sha256": config_fingerprint(_smoke_config(opts)),
        },
        "projection_seed": PROJECTION_SEED,
        "seed_portability": measure_seed_portability(),
        "smoke": measure_smoke(run, opts),
    }


# ----------------------------------------------------------------------------------- the checks


def _p0(board: Board, opts: PreflightOptions) -> bool:
    """Environment. Returns False when CUDA was demanded and is unusable (later GPU checks skip)."""
    gpu = opts.device == "cuda"
    git = provenance.git_state(opts.root)
    smi = provenance.nvidia_smi() if gpu else {}
    cpu = provenance.cpu_model()
    usable = True
    version = str(torch.__version__).split("+")[0]
    board.add(
        "P0",
        "torch version",
        PASS if version == EXPECTED_TORCH else FAIL,
        str(torch.__version__),
        f"== {EXPECTED_TORCH}",
    )
    lock = provenance.sha256_file(opts.root / "uv.lock")
    committed = _committed_lock_sha(opts.root) if git["source"] == "git" else None
    if committed is None:
        board.add(
            "P0",
            "uv.lock matches the committed lock",
            SKIP,
            f"sha {str(lock)[:12]}",
            note="no git history to compare with (export: pinned by its commit)",
        )
    else:
        board.add(
            "P0",
            "uv.lock matches the committed lock",
            PASS if lock == committed else FAIL,
            f"sha {str(lock)[:12]}",
            f"== HEAD:uv.lock {committed[:12]}",
        )
    if git["source"] == "unknown":
        board.add("P0", "git tree clean", FAIL, "commit unknown", "clean tree or export-subst")
    elif git["source"] == "export-subst":
        board.add("P0", "git tree clean", PASS, f"export of {git['sha'][:12]}", "pinned export")
    else:
        # --allow-dirty belongs to `train` only: a preflight from a dirty tree proves nothing about
        # the commit the runs will cite, so it is always a FAIL.
        status = PASS if git["dirty"] is False else FAIL
        board.add(
            "P0",
            "git tree clean",
            status,
            f"{git['sha'][:12]} dirty={git['dirty']}",
            "dirty == False",
            "",
        )
    glibc = provenance.glibc_version()
    ok = provenance.glibc_at_least((2, 28))
    if ok is None:
        board.add(
            "P0", "glibc >= 2.28", SKIP, "no glibc (not Linux)", ">= 2.28", "Linux-only check"
        )
    else:
        board.add("P0", "glibc >= 2.28", PASS if ok else FAIL, str(glibc), ">= 2.28")
    board.add(
        "P0",
        "CPU",
        PASS,
        f"{cpu['model']} avx512={cpu['avx512']}",
        note="np.tanh/arctanh may differ by ulp on AVX-512 (review N4); P3 allows 4 ulp",
    )
    if not gpu:
        board.add(
            "P0",
            "GPU facts (driver, CUDA, device, MIG)",
            SKIP,
            "device cpu",
            f"driver >= {MIN_DRIVER}, CUDA 13.x",
            "GPU-only",
        )
        return True
    available = torch.cuda.is_available()
    board.add("P0", "CUDA available", PASS if available else FAIL, str(available), "True")
    cuda = str(torch.version.cuda)
    board.add("P0", "torch CUDA build", PASS if cuda.startswith("13.") else FAIL, cuda, "13.x")
    driver = smi.get("driver")
    try:
        major = int(str(driver).split(".")[0])
    except ValueError:
        major = -1
    board.add(
        "P0",
        "NVIDIA driver",
        PASS if major >= MIN_DRIVER else FAIL,
        str(driver),
        f">= {MIN_DRIVER}",
        "" if major >= 0 else "nvidia-smi unavailable",
    )
    if not available:
        return False
    props = provenance.gpu_properties(torch.device("cuda"))
    assert props is not None
    board.add(
        "P0",
        "GPU",
        PASS,
        f"{props['name']} cc{props['capability']} {props['sm_count']} SMs "
        f"{props['memory_bytes'] / 2**30:.1f} GiB MIG={smi.get('mig_mode')} "
        f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')}",
        # One keyword: spreading props collided with ``name`` (TypeError on every CUDA host).
        gpu=props,
    )
    return usable


def _committed_lock_sha(root: Path) -> str | None:
    try:
        done = subprocess.run(
            ["git", "-C", str(root), "show", "HEAD:uv.lock"],
            capture_output=True,
            timeout=30,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    return hashlib.sha256(done.stdout).hexdigest() if done.returncode == 0 else None


def _p1(board: Board, opts: PreflightOptions) -> None:
    """Filesystem: both flock flavours and a 64 MB atomic write on the run-directory filesystem."""
    base = opts.run_dir_parent / ".preflight_fs"
    base.mkdir(parents=True, exist_ok=True)
    lock_path = base / ".lock_test"
    try:
        with lock_path.open("w") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        board.add("P1", "python fcntl.flock on the run directory", PASS, "ok", "no error")
    except OSError as exc:
        board.add("P1", "python fcntl.flock on the run directory", FAIL, f"{exc}", "no error")
    if shutil.which("flock") is None:
        status = SKIP if opts.device == "cpu" else FAIL
        board.add(
            "P1",
            "shell flock -n on the run directory",
            status,
            "flock(1) not installed",
            "exit 0",
            "Linux util-linux tool; the Slurm script needs it"
            if status == FAIL
            else "not on macOS",
        )
    else:
        done = subprocess.run(["flock", "-n", str(lock_path), "-c", "true"], check=False)
        board.add(
            "P1",
            "shell flock -n on the run directory",
            PASS if done.returncode == 0 else FAIL,
            f"exit {done.returncode}",
            "exit 0",
        )
    target = base / "write_test.bin"
    size = 64 * 1024 * 1024
    start = time.perf_counter()
    try:
        tmp = target.with_name(target.name + ".tmp")
        with tmp.open("wb") as stream:
            stream.write(bytes(size))
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, target)
        ok = target.stat().st_size == size
        elapsed = time.perf_counter() - start
        free = shutil.disk_usage(base).free
        board.add(
            "P1",
            "64 MB atomic write (fsync, replace)",
            PASS if ok else FAIL,
            f"{elapsed:.2f} s, {free / 2**30:.0f} GiB free",
            "completes, size correct",
        )
    except OSError as exc:
        board.add("P1", "64 MB atomic write (fsync, replace)", FAIL, str(exc), "completes")
    finally:
        target.unlink(missing_ok=True)


def _p3(board: Board, opts: PreflightOptions, ref: dict[str, Any]) -> None:
    """Seed portability against the Mac reference."""
    expected = ref["seed_portability"]
    got = measure_seed_portability()
    same = got["initial_state_sha256"] == expected["initial_state_sha256"]
    board.add(
        "P3",
        "initial state-dict sha256",
        PASS if same else FAIL,
        got["initial_state_sha256"][:16],
        f"== reference {expected['initial_state_sha256'][:16]}",
    )
    exact_bad, worst_ulp, x_hash_diff = [], 0.0, []
    for warp, pools in got["pools"].items():
        for name, rec in pools.items():
            want = expected["pools"][warp][name]
            for column in ("branch_sha256", "nu_sha256", "tau_sha256"):
                if rec[column] != want[column]:
                    exact_bad.append(f"{warp}/{name}/{column}")
            ulps = ulp_distance(np.array(rec["x_head"]), np.array(want["x_head"]))
            worst_ulp = max(worst_ulp, ulps)
            if rec["x_sha256"] != want["x_sha256"]:
                x_hash_diff.append(f"{warp}/{name}")
    board.add(
        "P3",
        "pool branch, nu, tau columns",
        PASS if not exact_bad else FAIL,
        "identical" if not exact_bad else ", ".join(exact_bad[:4]),
        "bit-identical",
    )
    status = PASS if worst_ulp <= ULP_LIMIT else WARN
    board.add(
        "P3",
        "pool x column (head rows)",
        status,
        f"max {worst_ulp:.1f} ulp",
        f"<= {ULP_LIMIT} ulp",
        "" if not x_hash_diff else f"full-column hash differs in {x_hash_diff} (libm ulp)",
    )
    bad = [
        i + 1
        for i, (a, b) in enumerate(zip(got["batch_sums"], expected["batch_sums"], strict=True))
        if a != b
    ]
    board.add(
        "P3",
        f"batch-index checksums, steps 1-{BATCH_STEPS}",
        PASS if not bad else FAIL,
        "identical" if not bad else f"first mismatch at step {bad[0]}",
        "bit-identical",
    )


def _rel(a: float, b: float) -> float:
    return abs(a - b) / abs(b) if b != 0 else abs(a - b)


def _p5(
    board: Board, opts: PreflightOptions, ref: dict[str, Any], det_errors: list[str]
) -> Path | None:
    """Smoke on the device, restarts from three snapshots, comparison with the Mac reference."""
    device = _device(opts)
    run = opts.run_dir_parent / "p5_smoke"
    shutil.rmtree(run, ignore_errors=True)
    tag = "" if opts.device == "cuda" else " (cpu stand-in for the GPU smoke)"
    try:
        measured = measure_smoke(run, opts)
    except RuntimeError as exc:
        if "eterministic" in str(exc):
            det_errors.append(str(exc).splitlines()[0])
        raise
    expected = ref["smoke"]
    ours = load_checkpoint(run / "ckpt_final.pt")
    for point in SMOKE_POINTS:
        resumed = run_training(
            _smoke_config(opts),
            opts.run_dir_parent / f"p5_resume_{point}",
            resume=run / f"ckpt_{point}.pt",
        )
        diff = diff_checkpoints(ours, load_checkpoint(resumed.final_checkpoint), mode="resume")
        status = PASS if diff["passed"] else FAIL
        how = "bit-identical" if diff["bit_identical"] else "within section rules"
        board.add(
            "P5",
            f"resume from {point}{tag}",
            status,
            how
            if diff["passed"]
            else f"{len(diff['violations'])} violations: {diff['violations'][:1]}",
            "bit-identical or section rules (resume mode)",
            f"L-BFGS internals reported: {diff['reported_only']}"
            if diff["reported_only"] and not diff["bit_identical"]
            else "",
        )
        shutil.rmtree(opts.run_dir_parent / f"p5_resume_{point}", ignore_errors=True)
    step1 = max(
        _rel(measured["step1_losses"][k], expected["step1_losses"][k])
        for k in expected["step1_losses"]
    )
    board.add(
        "P5",
        f"step-1 losses vs Mac reference{tag}",
        PASS if step1 <= 1e-12 else FAIL,
        f"rel {step1:.2e}",
        "rel <= 1e-12",
    )
    for name in ("adam_000025", "adam_end"):
        err = compare_fingerprints(
            measured["model_fingerprint"][name], expected["model_fingerprint"][name]
        )
        board.add(
            "P5",
            f"model at {name} vs Mac reference{tag}",
            PASS if err <= 1e-9 else FAIL,
            f"fingerprint rel {err:.2e}",
            "rel <= 1e-9",
        )
    same_rar = (
        measured["rar"]["best_sha256"] == expected["rar"]["best_sha256"]
        and measured["rar"]["slots_sha256"] == expected["rar"]["slots_sha256"]
    )
    if same_rar:
        board.add("P5", f"RAR selection hash vs Mac reference{tag}", PASS, "identical", "identical")
    else:
        mine = set(zip(measured["rar"]["slots"], measured["rar"]["best"], strict=True))
        theirs = set(zip(expected["rar"]["slots"], expected["rar"]["best"], strict=True))
        board.add(
            "P5",
            f"RAR selection hash vs Mac reference{tag}",
            WARN,
            f"{len(mine - theirs)} of {len(theirs)} (slot, candidate) pairs differ",
            "identical",
            "an argsort tie or a last-bit score difference changed the selection",
        )
    model_err = compare_fingerprints(
        measured["model_fingerprint"]["final"], expected["model_fingerprint"]["final"]
    )
    loss_err = max(
        _rel(measured["final_losses"][k], expected["final_losses"][k])
        for k in ("total", "interior", "boundary", "atm", "val_residual")
    )
    ok = model_err <= 1e-6 and loss_err <= 1e-6
    board.add(
        "P5",
        f"final model and losses vs Mac reference{tag}",
        PASS if ok else FAIL,
        f"model rel {model_err:.2e}, losses rel {loss_err:.2e}",
        "rel <= 1e-6",
    )
    board.add(
        "P5",
        "L-BFGS internals (reported only)",
        PASS,
        f"t={measured['lbfgs_internals']['t']:.6e} (ref {expected['lbfgs_internals']['t']:.6e}), "
        f"n_iter={measured['lbfgs_internals']['n_iter']}, "
        f"func_evals={measured['lbfgs_internals']['func_evals']}",
        "not judged",
        "the strong-Wolfe line search amplifies 1e-16 to 1e-5 in t (review I5)",
    )
    del device
    return run


def _p4(board: Board, opts: PreflightOptions) -> None:
    """GPU against CPU on the same node: operator identities, jump table, loss and gradient."""
    device = _device(opts)
    enforce_determinism(device)
    cfg = _smoke_config(opts, device="cpu")
    torch.manual_seed(cfg.seed)
    shape = DeepONetConfig(cfg.model.width, cfg.model.p, cfg.model.depth)
    cpu_model = DeepONet(shape, F64)
    gpu_model = DeepONet(shape, F64)
    gpu_model.load_state_dict(cpu_model.state_dict())
    gpu_model.to(device)
    interior = sample_points(cfg.data.interior, derive_seed(cfg.seed, "interior"), "R")
    atm = sample_points(cfg.data.atm, derive_seed(cfg.seed, "atm"), "atm")
    boundary = sample_points(cfg.data.boundary, derive_seed(cfg.seed, "boundary"), "boundary")
    cpu_sets = [
        to_points(d.branch, d.trunk, torch.device("cpu")) for d in (interior, atm, boundary)
    ]
    gpu_sets = [to_points(d.branch, d.trunk, device) for d in (interior, atm, boundary)]
    pts = gpu_sets[0]
    r = pts.branch[:, 4]
    ones = apply_operator(lambda b, t: torch.ones_like(t[..., 0]), pts.branch, pts.trunk)
    expx = apply_operator(lambda b, t: torch.exp(t[..., 0]), pts.branch, pts.trunk)
    e1 = float((ones + r).abs().max())
    e2 = float(expx.abs().max())
    board.add(
        "P4",
        "operator identity N[1] = -r on GPU",
        PASS if e1 <= 1e-12 else FAIL,
        f"max abs {e1:.2e}",
        "<= 1e-12",
    )
    board.add(
        "P4",
        "operator identity N[exp(x)] = 0 on GPU",
        PASS if e2 <= 1e-12 else FAIL,
        f"max abs {e2:.2e}",
        "<= 1e-12",
    )
    table = jump_table(gpu_model, seeds=(0, 1))
    worst = max(max(v) for v in table["max_ratio"].values())
    board.add(
        "P4",
        "unit Delta jump table on GPU",
        PASS if table["all_within_tolerance"] else FAIL,
        f"max err/tolerance {worst:.3f}",
        "<= 1 at every eps",
        "row sets seeds 0 and 1",
    )
    cpu_model.zero_grad()
    cpu_parts = evaluate_loss(cpu_model, *cpu_sets, chunk_size=cfg.chunk_size, backward=True)
    gpu_model.zero_grad()
    gpu_parts = evaluate_loss(gpu_model, *gpu_sets, chunk_size=cfg.chunk_size, backward=True)
    parts = [
        (float(getattr(cpu_parts, k)), float(getattr(gpu_parts, k)))
        for k in ("total", "interior", "boundary", "atm")
    ]
    loss_err = max(_rel(g, c) for c, g in parts)
    board.add(
        "P4",
        "loss parts at initialisation, GPU vs CPU",
        PASS if loss_err <= 1e-12 else FAIL,
        f"max rel {loss_err:.2e}",
        "rel <= 1e-12",
    )
    grads_cpu = torch.cat([p.grad.flatten() for p in cpu_model.parameters() if p.grad is not None])
    grads_gpu = torch.cat(
        [p.grad.flatten().cpu() for p in gpu_model.parameters() if p.grad is not None]
    )
    grad_err = float((grads_gpu - grads_cpu).abs().max() / grads_cpu.abs().max())
    board.add(
        "P4",
        "gradient at initialisation, GPU vs CPU",
        PASS if grad_err <= 1e-10 else FAIL,
        f"max|dg|/max|g| {grad_err:.2e}",
        "<= 1e-10",
    )


@dataclass
class ChunkTiming:
    chunk: int
    seconds: float | None
    peak_bytes: int | None
    note: str = ""


def _baseline_sets(cfg: TrainConfig, device: torch.device) -> tuple[Points, Points, Points]:
    data = cfg.data
    interior = sample_points(data.interior, derive_seed(cfg.seed, "interior"), data.warp)
    atm = sample_points(data.atm, derive_seed(cfg.seed, "atm"), "atm")
    boundary = sample_points(
        data.boundary + cfg.lbfgs.extra_boundary, derive_seed(cfg.seed, "boundary"), "boundary"
    )
    return tuple(to_points(d.branch, d.trunk, device) for d in (interior, atm, boundary))  # type: ignore[return-value]


def _time_closures(
    model: DeepONet, sets: tuple[Points, Points, Points], chunk: int, device: torch.device
) -> ChunkTiming:
    _reset_peak(device)
    try:
        for _ in range(1):  # warm-up
            model.zero_grad()
            evaluate_loss(model, *sets, chunk_size=chunk, backward=True)
        _sync(device)
        times = []
        for _ in range(3):
            model.zero_grad()
            start = time.perf_counter()
            evaluate_loss(model, *sets, chunk_size=chunk, backward=True)
            _sync(device)
            times.append(time.perf_counter() - start)
    except torch.OutOfMemoryError:
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return ChunkTiming(chunk, None, None, "out of memory")
    return ChunkTiming(chunk, float(np.mean(times)), _peak_bytes(device))


def _p6(board: Board, opts: PreflightOptions, results: dict[str, Any]) -> int | None:
    """Throughput: GEMM rates, closures at baseline size per chunk size, Adam, RAR."""
    device = _device(opts)
    rates: dict[str, float] = {}
    for name, dtype in (("fp64", torch.float64), ("fp32", torch.float32)):
        a = torch.randn(GEMM_N, GEMM_N, dtype=dtype, device=device)
        b = torch.randn(GEMM_N, GEMM_N, dtype=dtype, device=device)
        a @ b
        _sync(device)
        start = time.perf_counter()
        for _ in range(3):
            a @ b
        _sync(device)
        rates[name] = 3 * 2 * GEMM_N**3 / (time.perf_counter() - start) / 1e12
        del a, b
    ratio = rates["fp64"] / rates["fp32"]
    board.add(
        "P6",
        f"GEMM {GEMM_N}^2 throughput",
        PASS if ratio >= 1 / 16 else WARN,
        f"fp64 {rates['fp64']:.2f} TFLOPS, fp32 {rates['fp32']:.2f} TFLOPS, "
        f"ratio 1/{1 / ratio:.1f}",
        "fp64 >= 1/16 of fp32",
    )
    results["gemm_tflops"] = rates
    cfg = train_config(BASELINE, opts.root).model_copy(update={"device": opts.device})
    torch.manual_seed(cfg.seed)
    model = DeepONet(DeepONetConfig(cfg.model.width, cfg.model.p, cfg.model.depth), F64).to(device)
    sets = _baseline_sets(cfg, device)
    rows = sum(len(p) for p in sets)
    timings = [_time_closures(model, sets, c, device) for c in CHUNKS]
    total = _total_memory(device)
    for t in timings:
        if t.seconds is None:
            board.add(
                "P6",
                f"closure over {rows:,} rows, chunk {t.chunk}",
                SKIP,
                t.note,
                note="informational: the largest chunk need not fit",
            )
        else:
            assert t.peak_bytes is not None
            board.add(
                "P6",
                f"closure over {rows:,} rows, chunk {t.chunk}",
                PASS,
                f"{t.seconds:.3f} s/closure, peak {t.peak_bytes / 2**30:.2f} GiB "
                f"({100 * t.peak_bytes / total:.0f}% of GPU)",
                "informational",
            )
    results["closure_timings"] = [vars(t) for t in timings]
    eligible = [
        t
        for t in timings
        if t.seconds is not None and t.peak_bytes is not None and t.peak_bytes <= 0.5 * total
    ]
    if not eligible:
        results["chunk"] = None
        return None
    best = min(eligible, key=lambda t: t.seconds or math.inf)
    results["chunk"] = best.chunk
    results["s_per_closure"] = best.seconds
    # 20 Adam updates and one RAR event at the chosen chunk size.
    adam_cfg = cfg.model_copy(
        update={
            "chunk_size": best.chunk,
            "adam": cfg.adam.model_copy(update={"steps": ADAM_WARMUP + 20}),
            "lbfgs": cfg.lbfgs.model_copy(update={"iterations": 0}),
            "validation_every": 1000,
        }
    )
    adam_dir = opts.run_dir_parent / "p6_adam"
    shutil.rmtree(adam_dir, ignore_errors=True)
    run_training(adam_cfg, adam_dir)
    # Five warm-up updates (cuBLAS/autograd setup, allocator growth) are excluded: the rate is the
    # elapsed time between the end of update 5 and the end of update 25, 20 updates.
    adam_hist = json.loads((adam_dir / "history.json").read_text())["adam"]
    adam_s = (adam_hist[-1]["elapsed_s"] - adam_hist[ADAM_WARMUP - 1]["elapsed_s"]) / 20
    shutil.rmtree(adam_dir, ignore_errors=True)
    board.add(
        "P6",
        f"20 Adam updates after {ADAM_WARMUP} warm-up updates, chunk {best.chunk}",
        PASS,
        f"{adam_s:.4f} s/update",
        "informational",
    )
    results["adam_s_per_update"] = adam_s
    draw = sample_points(cfg.data.interior, derive_seed(cfg.seed, "interior"), cfg.data.warp)
    interior = to_points(draw.branch, draw.trunk, device)
    _sync(device)
    start = time.perf_counter()
    refine(
        model,
        interior,
        cfg.rar,
        warp=cfg.data.warp,
        seed=derive_seed(cfg.seed, "interior"),
        offset=draw.proposed,
        rng=stream_rng(cfg.seed, "rar"),
        chunk_size=best.chunk,
        step=500,
    )
    _sync(device)
    rar_s = time.perf_counter() - start
    board.add(
        "P6",
        f"one RAR event ({cfg.rar.candidates:,} candidates)",
        PASS,
        f"{rar_s:.2f} s",
        "informational",
    )
    results["rar_s"] = rar_s
    return best.chunk


def _signal_at_budget(budget_s: float, cancel: threading.Event) -> None:
    """After ``budget_s`` send SIGUSR1 to this process, but only once the training loop's handler
    is installed: before that the signal's default action would kill the preflight."""
    if cancel.wait(budget_s):
        return
    while not cancel.wait(0.01):
        if isinstance(signal.getsignal(signal.SIGUSR1), StopFlag):
            os.kill(os.getpid(), signal.SIGUSR1)
            return


def _p7(board: Board, opts: PreflightOptions, results: dict[str, Any], chunk: int) -> None:
    """A long L-BFGS stretch on baseline R at the chosen chunk: the number P8's forecast needs.

    Runs 200 Adam updates and 250 L-BFGS iterations in segments of 50 (so a wall budget can stop
    it at a safe point), or less if ``opts.p7_budget_s`` runs out: a timer sends SIGUSR1 to this
    process, the loop checkpoints and raises ``TrainingInterrupted``, and the rates are measured on
    what finished (WARN). The 4% head-closure overhead of 5 segments instead of 1 only makes the
    measured closures/iteration slightly conservative.
    """
    cfg = train_config(BASELINE, opts.root)
    long = cfg.model_copy(
        update={
            "device": opts.device,
            "chunk_size": chunk,
            "adam": cfg.adam.model_copy(update={"steps": 200}),
            "lbfgs": cfg.lbfgs.model_copy(update={"iterations": 250, "segment": 50}),
            "validation_every": 100,
        }
    )
    run = opts.run_dir_parent / "p7_long_segment"
    shutil.rmtree(run, ignore_errors=True)
    cancel = threading.Event()
    timer = threading.Thread(target=_signal_at_budget, args=(opts.p7_budget_s, cancel), daemon=True)
    timer.start()
    stopped = False
    try:
        run_training(long, run)
    except TrainingInterrupted:
        stopped = True
    finally:
        cancel.set()
        timer.join()
    final = run / "ckpt_final.pt"
    payload = load_checkpoint(final if final.exists() else run / "ckpt_latest.pt")
    counters = payload["counters"]
    iterations, closures = counters["lbfgs_iterations"], counters["lbfgs_closures"]
    if iterations == 0 or closures == 0:
        board.add(
            "P7",
            "L-BFGS rate",
            FAIL,
            f"budget {opts.p7_budget_s:.0f} s ran out before one L-BFGS iteration finished",
            ">= 1 iteration",
            "raise --p7-budget-s",
        )
        return
    cpi = closures / iterations
    s_closure = payload["timings"]["lbfgs_s"] / closures
    start = time.perf_counter()
    save_checkpoint(run / "ckpt_timing_probe.pt", payload)
    write_s = time.perf_counter() - start
    peak = max((seg.get("gpu_peak_mb") or 0.0) for seg in payload["lbfgs_segments"])
    board.add(
        "P7",
        f"{iterations} L-BFGS iterations at chunk {chunk}",
        WARN if stopped else PASS,
        f"{cpi:.2f} closures/iteration, {s_closure:.3f} s/closure, "
        f"checkpoint write {write_s:.2f} s, "
        f"peak {peak / 1024:.2f} GiB",
        "informational (measured Mac range 1.1-6.2 closures/iteration)",
        f"stopped by the {opts.p7_budget_s:.0f} s budget after {iterations} of 250 iterations; "
        "rates measured on what finished"
        if stopped
        else "",
    )
    results.update(
        closures_per_iteration=cpi,
        s_per_closure=s_closure,
        checkpoint_write_s=write_s,
        lbfgs_peak_mb=peak,
        p7_iterations=iterations,
    )
    shutil.rmtree(run, ignore_errors=True)


def forecast(
    adam_s: float,
    rar_s: float,
    s_closure: float,
    cpi: float,
    *,
    steps: int = 10_000,
    rar_events: int = 20,
    iterations: int = 5_000,
) -> float:
    """Seconds for one full run: 10,000 Adam updates + 20 RAR events + 5,000 L-BFGS iterations."""
    return steps * adam_s + rar_events * rar_s + iterations * cpi * s_closure


def _p8(board: Board, opts: PreflightOptions, results: dict[str, Any]) -> dict[str, Any] | None:
    chunk = results.get("chunk")
    if chunk is None or "closures_per_iteration" not in results:
        board.add(
            "P8",
            "chunk size and forecast",
            FAIL,
            "no chunk size fits within 50% of GPU memory",
            "a chunk with peak memory <= 50% of the GPU",
        )
        return None
    a, r, sc = results["adam_s_per_update"], results["rar_s"], results["s_per_closure"]
    central = forecast(a, r, sc, results["closures_per_iteration"])
    low, high = (forecast(a, r, sc, c) for c in FORECAST_CPI_BOUNDS)
    sc7 = sc  # P7's measured rate (it replaces P6's whole-pool closure time in ``results``)
    recommended = 1.3 * high
    limit = opts.partition_max_s
    fits = limit is None or recommended <= limit
    board.add(
        "P8",
        "chunk size (fastest within 50% of GPU memory, same for R and B)",
        PASS,
        str(chunk),
        "peak <= 50% of GPU memory",
    )
    board.add(
        "P8",
        "forecast per run (R and B are identical in cost)",
        PASS,
        f"{_fmt_duration(central)} at {results['closures_per_iteration']:.2f} closures/it; "
        f"{_fmt_duration(low)} at 1.1, {_fmt_duration(high)} at 6.2",
        "informational",
    )
    board.add(
        "P8",
        "recommended --time (1.3 x upper bound)",
        PASS if fits else WARN,
        _fmt_duration(recommended),
        "" if limit is None else f"<= partition max {_fmt_duration(limit)}",
        ""
        if fits
        else "exceeds the partition limit: rely on SIGUSR1 self-requeue (scripts/slurm_train.sh)",
    )
    seg_iter = 250
    write_s = float(results.get("checkpoint_write_s", 0.0))
    seg_seconds = seg_iter * results["closures_per_iteration"] * sc7 + write_s
    seg_seconds_hi = seg_iter * FORECAST_CPI_BOUNDS[1] * sc7 + write_s
    # The signal lead must cover the longest stretch between safe points: one segment at the
    # upper closures-per-iteration bound plus the checkpoint write that ends it.
    required_lead = math.ceil(seg_seconds_hi)
    safe_segment = max(1, int((0.8 * opts.lead_seconds - write_s) / (FORECAST_CPI_BOUNDS[1] * sc7)))
    segment_fits = seg_seconds_hi <= opts.lead_seconds
    # Without self-requeue a late signal only costs a manual resubmit (WARN). WITH self-requeue
    # the job relies on the signal: a USR1 that lands mid-segment means TIMEOUT, which Slurm
    # does not requeue, so that combination must not be a GO.
    seg_status = PASS if segment_fits else (WARN if fits else FAIL)
    board.add(
        "P8",
        f"one {seg_iter}-iteration L-BFGS segment + checkpoint write vs the "
        f"{opts.lead_seconds:.0f} s signal lead",
        seg_status,
        f"{seg_seconds:.0f} s measured rate, {seg_seconds_hi:.0f} s at 6.2 closures/it "
        f"(includes {write_s:.1f} s checkpoint write)",
        f"<= {opts.lead_seconds:.0f} s",
        ""
        if segment_fits
        else "a SIGUSR1 can wait up to one segment: raise #SBATCH --signal lead to >= "
        f"{required_lead} s or set lbfgs.segment <= {safe_segment} "
        "in BOTH baselines (trajectory-exact, tested)"
        + ("" if fits else "; self-requeue is needed, so this is a NO-GO until one is applied"),
    )
    gpu = provenance.gpu_properties(_device(opts))
    return {
        "chunk_size": chunk,
        "gpu": gpu["name"] if gpu else "cpu",
        "forecast_R": _fmt_duration(central),
        "forecast_B": _fmt_duration(central),
        "forecast_bounds": [_fmt_duration(low), _fmt_duration(high)],
        "recommended_time": _fmt_duration(recommended),
        "self_requeue_needed": not fits,
        "required_signal_lead_s": required_lead,
        "safe_lbfgs_segment": safe_segment,
    }


def _p9(board: Board, opts: PreflightOptions) -> None:
    """Signal path: SIGUSR1 to a running smoke -> checkpoint, exit 75, bit-identical resume."""
    base = opts.run_dir_parent / "p9_signal"
    shutil.rmtree(base, ignore_errors=True)
    config = base.with_suffix(".yaml")
    config.parent.mkdir(parents=True, exist_ok=True)
    cfg = _smoke_config(opts)
    config.write_text(yaml.safe_dump(cfg.model_dump(mode="json")), encoding="utf-8")
    command = [
        sys.executable,
        str(opts.root / "run.py"),
        "train",
        "--config",
        str(config),
        "--out",
        str(base),
    ]
    proc = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)  # noqa: S603
    trigger = base / "ckpt_adam_000025.pt"
    deadline = time.time() + 600
    sent = False
    while time.time() < deadline and proc.poll() is None:
        if trigger.exists():
            proc.send_signal(signal.SIGUSR1)
            sent = True
            break
        time.sleep(0.02)
    stdout, stderr = proc.communicate(timeout=600)
    if not sent or proc.returncode != EXIT_INTERRUPTED:
        board.add(
            "P9",
            "SIGUSR1 to a running smoke",
            WARN if proc.returncode == 0 else FAIL,
            f"exit {proc.returncode}, signal sent={sent}",
            f"exit {EXIT_INTERRUPTED}",
            "the smoke finished before the signal arrived; rerun"
            if proc.returncode == 0
            else stderr[-300:],
        )
        return
    board.add(
        "P9",
        "SIGUSR1 to a running smoke: checkpoint and exit 75",
        PASS,
        f"exit {proc.returncode}",
        f"exit {EXIT_INTERRUPTED}",
    )
    resumed = subprocess.run(
        command + ["--resume-latest"], capture_output=True, text=True, check=False
    )  # noqa: S603
    reference = opts.run_dir_parent / "p5_smoke" / "ckpt_final.pt"
    if resumed.returncode != 0 or not reference.exists():
        board.add(
            "P9",
            "resume after the signal stop",
            FAIL,
            f"exit {resumed.returncode}",
            "exit 0",
            resumed.stderr[-300:],
        )
        return
    diff = diff_checkpoints(
        load_checkpoint(reference), load_checkpoint(base / "ckpt_final.pt"), mode="resume"
    )
    board.add(
        "P9",
        "resume after the signal stop vs uninterrupted smoke",
        PASS if diff["passed"] else FAIL,
        "bit-identical"
        if diff["bit_identical"]
        else ("within section rules" if diff["passed"] else str(diff["violations"][:1])),
        "bit-identical or section rules",
    )
    shutil.rmtree(base, ignore_errors=True)


def _p10(board: Board, opts: PreflightOptions, run: Path | None) -> None:
    if not opts.labels:
        board.add("P10", "labels", SKIP, "labels: skipped", note="pass --labels to check them")
        return
    from deep_svm.pipeline import run_label_verify

    report = run_label_verify(label_config(), None)
    ok = (
        report["files"] == EXPECTED_LABEL_FILES
        and report["hashes_match"]
        and str(report["stored_manifest_sha256"]).startswith(EXPECTED_LABEL_MANIFEST)
    )
    board.add(
        "P10",
        "label-verify",
        PASS if ok else FAIL,
        f"{report['files']} files, manifest {str(report['stored_manifest_sha256'])[:8]}",
        f"{EXPECTED_LABEL_FILES} files, manifest {EXPECTED_LABEL_MANIFEST}",
    )
    if run is None or not (run / "ckpt_final.pt").exists():
        board.add("P10", "smoke checkpoint scored on CPU", SKIP, "no smoke checkpoint")
        return
    model, _ = model_from_checkpoint(run / "ckpt_final.pt")
    summary, _ = score_validation(model, label_config(), "headline", chunk_size=4096, vectors=4)
    opts.out.mkdir(parents=True, exist_ok=True)
    out = opts.out / "p10_scorecard_headline_4vectors.json"
    out.write_text(json.dumps(summary, indent=2, allow_nan=False, sort_keys=True), encoding="utf-8")
    board.add(
        "P10",
        "smoke checkpoint scored on CPU (headline, 4 vectors)",
        PASS,
        f"written to {out.name}",
        "informational",
        "the 1e-9 same-checkpoint comparison needs one .pt on both machines: rsync "
        "ckpt_final.pt of the smoke home and run `run.py eval` on the Mac (BOUCHET_HPC.md)",
    )


# -------------------------------------------------------------------------------------- driver


def go_line(decision: dict[str, Any]) -> str:
    """The one-line GO verdict. States the signal lead and segment when self-requeue is needed."""
    line = (
        f'PREFLIGHT GO chunk_size={decision["chunk_size"]} gpu="{decision["gpu"]}" '
        f"forecast_R={decision['forecast_R']} forecast_B={decision['forecast_B']} "
        f"recommended_time={decision['recommended_time']}"
    )
    if decision["self_requeue_needed"]:
        line += (
            f" self_requeue=needed signal_lead>={decision['required_signal_lead_s']}s "
            f"max_lbfgs_segment={decision['safe_lbfgs_segment']}"
        )
    return line


def _write_json(path: Path, report: dict[str, Any]) -> None:
    """Atomic write (temp file then replace) so a reader never sees half a report."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(
        json.dumps(report, indent=2, allow_nan=False, sort_keys=True, default=str), encoding="utf-8"
    )
    os.replace(tmp, path)


def _guarded(board: Board, id: str, name: str, fn: Callable[[], Any], det_errors: list[str]) -> Any:
    """Run one check; a crash in it becomes a FAIL row instead of losing the other results.

    Only the error families a check can legitimately hit are converted. A TypeError or
    AttributeError would be a bug in this file and propagates.
    """
    try:
        return fn()
    except TrainingOutOfMemory as exc:
        board.add(id, name, FAIL, f"out of memory: {exc}", "completes")
    except subprocess.TimeoutExpired as exc:
        board.add(id, name, FAIL, f"timed out after {exc.timeout:.0f} s", "completes in time")
    except (OSError, ValueError, RuntimeError, KeyError, ArithmeticError) as exc:
        if "eterministic" in str(exc):
            det_errors.append(f"{id}: {str(exc).splitlines()[0]}")
        board.add(
            id,
            name,
            FAIL,
            f"crashed: {type(exc).__name__}: {str(exc).splitlines()[0] if str(exc) else ''}",
            "completes",
        )
    return None


def run_preflight(opts: PreflightOptions, echo: Callable[[str], None] = print) -> dict[str, Any]:
    """Run every applicable check, print the rows and the final line, write preflight.json."""
    started = time.perf_counter()
    opts.out.mkdir(parents=True, exist_ok=True)
    opts.run_dir_parent.mkdir(parents=True, exist_ok=True)
    gpu = opts.device == "cuda"
    det_errors: list[str] = []
    results: dict[str, Any] = {}

    def snapshot() -> None:
        """Rewrite preflight.json after every row: a crash or a scancel keeps what ran."""
        partial = {
            "final": None,
            "device": opts.device,
            "elapsed_s": time.perf_counter() - started,
            "measurements": results,
            "rows": [vars(r) for r in board.rows],
        }
        _write_json(opts.out / "preflight.json", partial)

    board = Board(echo, snapshot)
    echo(f"deep-svm preflight: device={opts.device} started {time.strftime('%Y-%m-%d %H:%M:%S')}")
    usable = _p0(board, opts)
    if gpu and usable:
        value = os.environ.get("CUBLAS_WORKSPACE_CONFIG")
        board.add(
            "P2",
            "CUBLAS_WORKSPACE_CONFIG set",
            PASS if value in (":4096:8", ":16:8") else FAIL,
            str(value),
            ":4096:8 or :16:8",
        )
    else:
        board.add(
            "P2",
            "CUBLAS_WORKSPACE_CONFIG set",
            SKIP,
            "device cpu" if not gpu else "CUDA unusable",
            ":4096:8 or :16:8",
            "GPU-only",
        )
    _guarded(board, "P1", "filesystem checks", lambda: _p1(board, opts), det_errors)
    reference = None
    if opts.reference.exists():
        reference = json.loads(opts.reference.read_text(encoding="utf-8"))
    else:
        board.add(
            "P3",
            "Mac reference",
            FAIL,
            f"{opts.reference} missing",
            "file present",
            "generate with the command in docs/BOUCHET_HPC.md",
        )
    if reference is not None:
        _guarded(board, "P3", "seed portability", lambda: _p3(board, opts, reference), det_errors)
    if gpu and usable:
        _guarded(board, "P4", "GPU against CPU", lambda: _p4(board, opts), det_errors)
    else:
        board.add(
            "P4",
            "GPU against CPU on the same node",
            SKIP,
            "device cpu" if not gpu else "CUDA unusable",
            "operators 1e-12, loss 1e-12, gradient 1e-10",
            "GPU-only",
        )
    smoke_run: Path | None = None
    if reference is not None and (usable or not gpu):
        smoke_run = _guarded(
            board,
            "P5",
            "smoke and restarts",
            lambda: _p5(board, opts, reference, det_errors),
            det_errors,
        )
    if gpu and usable:
        board.add(
            "P2",
            "deterministic mode did not raise in P4/P5",
            FAIL if det_errors else PASS,
            "; ".join(det_errors) or "no error",
            "no error",
        )
    else:
        board.add(
            "P2",
            "deterministic mode did not raise in P4/P5",
            SKIP,
            "device cpu",
            "no error",
            "GPU-only",
        )
    chosen = None
    if gpu and usable:
        chosen = _guarded(board, "P6", "throughput", lambda: _p6(board, opts, results), det_errors)
        if chosen is not None:
            _guarded(
                board,
                "P7",
                "long L-BFGS segment",
                lambda: _p7(board, opts, results, chosen),
                det_errors,
            )
    else:
        for pid, name in (("P6", "throughput"), ("P7", "long L-BFGS segment")):
            board.add(pid, name, SKIP, "device cpu" if not gpu else "CUDA unusable", "", "GPU-only")
    decision = _p8(board, opts, results) if gpu and usable else None
    if not (gpu and usable):
        board.add(
            "P8",
            "chunk size and forecast",
            SKIP,
            "device cpu" if not gpu else "CUDA unusable",
            "",
            "GPU-only: needs GPU timings",
        )
    if reference is not None and (usable or not gpu):
        _guarded(board, "P9", "signal path", lambda: _p9(board, opts), det_errors)
    _guarded(board, "P10", "labels", lambda: _p10(board, opts, smoke_run), det_errors)

    fails = [r for r in board.rows if r.status == FAIL]
    warns = [r for r in board.rows if r.status == WARN]
    skips = [r for r in board.rows if r.status == SKIP]
    for row in warns:
        echo(f"WARN {row.id}: {row.name}: {row.measured} {row.note}".rstrip())
    elapsed = time.perf_counter() - started
    if fails:
        final = "PREFLIGHT NO-GO: " + "; ".join(f"{r.id} {r.name} ({r.measured})" for r in fails)
    elif not gpu:
        final = (
            f"PREFLIGHT MAC-DRY-RUN: {len(board.rows) - len(skips)} checks ran, no FAIL, "
            f"{len(warns)} WARN; {len(skips)} GPU- or Linux-only checks skipped "
            f"({', '.join(sorted({r.id for r in skips}))}); this is not a GO"
        )
    elif decision is None:
        final = "PREFLIGHT NO-GO: no chunk size or forecast was produced"
    else:
        final = go_line(decision)
    report = {
        "final": final,
        "device": opts.device,
        "elapsed_s": elapsed,
        "decision": decision,
        "measurements": results,
        "rows": [vars(r) for r in board.rows],
        "provenance": provenance.session_record(
            config_sha256=config_fingerprint(_smoke_config(opts)),
            config_path=None,
            device=_device(opts),
            allow_dirty=False,
            root=opts.root,
        ),
    }
    _write_json(opts.out / "preflight.json", report)
    echo(f"preflight.json written to {opts.out / 'preflight.json'} ({elapsed:.0f} s)")
    echo(final)
    return report

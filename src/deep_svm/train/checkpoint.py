"""Atomic checkpoint files and an exact checkpoint comparison (plan A6, A04).

A checkpoint is ONE ``torch.save`` dict, written to a temporary name and renamed, so a job
killed mid-write (Slurm time limit, preemption) leaves the previous checkpoint intact rather
than a truncated file. It is loaded with ``weights_only=True``: the payload is only tensors,
numbers, strings, lists and dicts, so loading a checkpoint can never execute code.

``diff_checkpoints`` is how "the resumed run matches the uninterrupted run" is MEASURED: it
walks both payloads and reports the maximum absolute difference of every tensor, the equality
of every counter and RNG state, and a single ``bit_identical`` verdict. Wall-clock fields
differ between any two runs and are excluded on purpose.

``diff_checkpoints`` has three modes because three different questions are asked of it:

* ``exact``: same process, same machine. Every leaf must match to the bit (Gate A's claim).
* ``resume``: a run resumed from a snapshot against the uninterrupted run, possibly on a GPU where
  a reduction may reorder. Counters, RNG, pools, stage and the RAR selection hashes stay exact;
  model, Adam, history and the other floating-point records pass at a per-leaf relative 1e-9;
  L-BFGS internals are REPORTED, never judged. That is the WHOLE ``/lbfgs/state`` tensor memory
  (``t``, ``al``, ``d``, ``old_dirs``, ``old_stps``, ``ro``, ``H_diag``, ``prev_flat_grad``), wider
  than the task spec's ``t``/``al``/``d``, because ``old_stps = t * d`` inherits the amplification
  of ``t``; plus the line-search trial rows. Corruption there is not invisible: a damaged curvature
  pair changes the next steps and fails resume mode through the model and the final sections.
  Why: the strong-Wolfe line search amplifies a 1e-16 weight difference to
  1e-5 in ``t`` (measured, CUDA-readiness review I5) while the weights stay within 1e-11.
* ``cross-device``: the same, comparing a CUDA run with a CPU run. Also ignores what must differ:
  the device in the config, the config fingerprint that contains it, and the CUDA RNG state.
"""

from __future__ import annotations

import errno
import hashlib
import json
import os
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import torch

from deep_svm.config import TrainConfig

FORMAT = 1
# Keys (at any depth) that legitimately differ between two runs of the same computation.
_VOLATILE = {
    "elapsed_s",
    "timings",
    "peak_rss_mb",
    "environment",
    "sessions",  # one provenance record per process start (provenance.py)
    "gpu_peak_mb",  # peak CUDA memory of a segment or RAR event
}
MODES = ("exact", "resume", "cross-device")
REL_TOL = 1e-9
# Floating-point leaves that must be bit-equal in every mode (pure functions of integer state).
_EXACT_SECTIONS = {"pools", "rng", "lr_next", "config", "counters"}
_CROSS_DEVICE_IGNORED = ("/config_sha256", "/config/device", "/rng/torch_cuda")


def config_fingerprint(cfg: TrainConfig) -> str:
    """SHA-256 of the canonical JSON of a validated config. Resuming under another is refused."""
    canonical = json.dumps(cfg.model_dump(mode="json"), sort_keys=True, allow_nan=False)
    return hashlib.sha256(canonical.encode()).hexdigest()


def save_checkpoint(path: Path, payload: dict[str, Any]) -> None:
    """Write ``payload`` atomically: temp file in the same directory, flush, fsync, rename."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("wb") as stream:
        torch.save({"format": FORMAT, **payload}, stream)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, path)
    _fsync_directory(path.parent)


def _fsync_directory(directory: Path) -> None:
    """Make the rename itself durable (review N6): without this a power loss can undo it.

    Only the errors of filesystems that cannot fsync a directory are tolerated (EINVAL on some
    network mounts); anything else (a failing disk, EIO) must surface.
    """
    fd = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(fd)
    except OSError as exc:
        if exc.errno not in (errno.EINVAL, errno.ENOTSUP):
            raise
    finally:
        os.close(fd)


def load_checkpoint(path: Path, device: str | torch.device = "cpu") -> dict[str, Any]:
    payload = torch.load(path, map_location=device, weights_only=True)
    if payload.get("format") != FORMAT:
        raise ValueError(f"{path}: checkpoint format {payload.get('format')!r}, expected {FORMAT}")
    return payload


_ORDER = re.compile(
    r"ckpt_(?:(adam)_(\d+)|(rar_before)_(\d+)|(rar_after)_(\d+)|(adam_end)|(lbfgs)_(\d+)|(final))\.pt"
)


def _progress_key(path: Path) -> tuple[int, int, int] | None:
    """Where a named checkpoint sits in a run, from its NAME (None: not a regular checkpoint).

    Order: Adam updates (a RAR "before" file sorts after the plain Adam file at the same update and
    before its "after" file), the Adam/L-BFGS boundary, L-BFGS iterations, final. The name, not
    the file time, so a run directory that was copied or rsynced (times reset) still resumes from
    its true last state.
    """
    m = _ORDER.fullmatch(path.name)
    if m is None:
        return None
    g = m.groups()
    if g[0]:
        return (0, int(g[1]), 0)
    if g[2]:
        return (0, int(g[3]), 1)
    if g[4]:
        return (0, int(g[5]), 2)
    if g[6]:
        return (1, 0, 0)
    if g[7]:
        return (2, int(g[8]), 0)
    return (3, 0, 0)


def newest_checkpoint(out: Path) -> Path | None:
    """Where ``--resume-latest`` continues from: ``ckpt_latest.pt``, else the furthest named file.

    The fallback covers a job killed between writing a named checkpoint and writing latest (or a
    deleted latest). Forensic ``ckpt_nonfinite_*`` files and any unrecognised name are never
    restart points.
    """
    latest = out / "ckpt_latest.pt"
    if latest.exists():
        return latest
    ranked = [(k, p) for p in out.glob("ckpt_*.pt") if (k := _progress_key(p)) is not None]
    return max(ranked, key=lambda kp: kp[0])[1] if ranked else None


def _leaves(obj: Any, path: str = "") -> Iterator[tuple[str, Any]]:
    if isinstance(obj, dict):
        for key in sorted(obj, key=str):
            if key in _VOLATILE:
                continue
            yield from _leaves(obj[key], f"{path}/{key}")
    elif isinstance(obj, list | tuple):
        for i, item in enumerate(obj):
            yield from _leaves(item, f"{path}[{i}]")
    else:
        yield path, obj


def _rule(mode: str, path: str, value: Any) -> str:
    """How a leaf is judged: ``exact``, ``rel`` (relative tolerance) or ``report`` (never)."""
    if mode == "exact":
        return "exact"
    section = path.split("/")[1].split("[")[0]
    floating = isinstance(value, float) or (
        isinstance(value, torch.Tensor) and value.is_floating_point()
    )
    if not floating:
        return "exact"
    if section in _EXACT_SECTIONS:
        return "exact"
    if section == "lbfgs_log" or path.startswith("/lbfgs/state/"):
        return "report"
    return "rel"


def _group(path: str) -> str:
    """Label for the reported-only summary: the section, plus the L-BFGS memory entry name."""
    parts = path.split("/")
    if parts[1].startswith("lbfgs") and len(parts) > 4 and parts[2] == "state":
        return f"lbfgs.{parts[4].split('[')[0]}"
    return parts[1].split("[")[0]


def diff_checkpoints(
    a: dict[str, Any], b: dict[str, Any], *, mode: str = "exact", rel_tol: float = REL_TOL
) -> dict[str, Any]:
    """Compare two payloads leaf by leaf under ``mode`` (see the module docstring).

    Returns, per top-level section (``model``, ``adam``, ``lbfgs``, ``pools``, ``history``, ...),
    the maximum ABSOLUTE difference and the maximum RELATIVE difference of numeric leaves (each
    leaf's max |a - b| divided by that leaf's max |a|, so a curvature history of size 1e3 and a
    weight of size 1e-2 are judged on their own scales), the list of non-numeric or structural
    mismatches, and ``bit_identical`` (every difference exactly 0 and no mismatch).

    ``passed`` is the verdict for ``mode``: ``exact`` means ``bit_identical``; the other modes
    accept per-leaf relative differences up to ``rel_tol`` on ``rel`` leaves and judge ``exact``
    leaves exactly. ``violations`` lists what failed, ``reported_only`` what was measured but not
    judged (never counted for or against ``passed``).

    NaN equal to NaN is identical (a bitwise-equal run must not be called different because both
    hit the same NaN), but NaN against a finite value is a mismatch with an infinite difference:
    ``nan_to_num`` must never turn "one run diverged" into "no difference".
    """
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    left, right = dict(_leaves(a)), dict(_leaves(b))
    if mode == "cross-device":
        left = {p: v for p, v in left.items() if not p.startswith(_CROSS_DEVICE_IGNORED)}
        right = {p: v for p, v in right.items() if not p.startswith(_CROSS_DEVICE_IGNORED)}
    max_abs: dict[str, float] = {}
    max_rel: dict[str, float] = {}
    mismatches: list[str] = []
    violations: list[dict[str, Any]] = []
    reported: dict[str, dict[str, float]] = {}
    for path in sorted(set(left) | set(right)):
        if path not in left or path not in right:
            mismatches.append(f"{path}: present in only one checkpoint")
            violations.append({"path": path, "rule": "exact", "why": "present in only one"})
            continue
        x, y = left[path], right[path]
        section = path.split("/")[1].split("[")[0]
        before = len(mismatches)
        if isinstance(x, torch.Tensor) and isinstance(y, torch.Tensor):
            if x.shape != y.shape or x.dtype != y.dtype:
                mismatches.append(f"{path}: shape or dtype differs")
                violations.append({"path": path, "rule": "exact", "why": "shape or dtype"})
                continue
            if x.numel() == 0:
                continue
            if x.is_floating_point():
                nan_x, nan_y = torch.isnan(x), torch.isnan(y)
                one_sided = nan_x ^ nan_y
                same = (x == y) | (nan_x & nan_y)
            else:
                one_sided = torch.zeros_like(x, dtype=torch.bool)
                same = x == y
            if bool(one_sided.any()):
                mismatches.append(f"{path}: NaN in only one checkpoint")
                delta, rel = float("inf"), float("inf")
            elif bool(same.all()):
                delta, rel = 0.0, 0.0
            else:
                diff = (x.to(torch.float64) - y.to(torch.float64)).abs()
                delta = float(diff[~(torch.isnan(x) & torch.isnan(y))].max())
                scale = float(x.to(torch.float64).abs().nan_to_num().max())
                rel = delta / scale if scale > 0 else float("inf")
        elif isinstance(x, bool | str) or x is None or isinstance(y, bool | str) or y is None:
            if x != y:
                mismatches.append(f"{path}: {x!r} != {y!r}")
                violations.append({"path": path, "rule": "exact", "why": f"{x!r} != {y!r}"})
            continue
        elif isinstance(x, int | float) and isinstance(y, int | float):
            nan_x, nan_y = x != x, y != y
            if nan_x != nan_y:
                mismatches.append(f"{path}: NaN in only one checkpoint")
                delta = rel = float("inf")
            elif x == y or nan_x:
                delta = rel = 0.0
            else:
                delta = abs(float(x) - float(y))
                rel = delta / abs(float(x)) if x != 0 else float("inf")
            if isinstance(x, int) and isinstance(y, int) and x != y:
                mismatches.append(f"{path}: {x} != {y}")
        else:
            mismatches.append(f"{path}: incomparable types {type(x).__name__}/{type(y).__name__}")
            violations.append({"path": path, "rule": "exact", "why": "incomparable types"})
            continue
        max_abs[section] = max(max_abs.get(section, 0.0), delta)
        max_rel[section] = max(max_rel.get(section, 0.0), rel)
        rule = _rule(mode, path, x)
        if len(mismatches) > before and rule != "report":
            violations.append({"path": path, "rule": "exact", "why": mismatches[-1]})
        elif rule == "report":
            group = reported.setdefault(_group(path), {"max_abs": 0.0, "max_rel": 0.0})
            group["max_abs"] = max(group["max_abs"], delta)
            group["max_rel"] = max(group["max_rel"], rel)
        elif rule == "exact" and delta != 0.0:
            violations.append({"path": path, "rule": rule, "abs": delta, "rel": rel})
        elif rule == "rel" and not rel <= rel_tol and delta != 0.0:
            violations.append({"path": path, "rule": rule, "abs": delta, "rel": rel})
    bit_identical = not mismatches and all(v == 0.0 for v in max_abs.values())
    return {
        "mode": mode,
        "rel_tol": rel_tol,
        "max_abs_by_section": max_abs,
        "max_rel_by_section": max_rel,
        "max_abs": max(max_abs.values(), default=0.0),
        "max_rel": max(max_rel.values(), default=0.0),
        "mismatches": mismatches,
        "bit_identical": bit_identical,
        "passed": bit_identical if mode == "exact" else not violations,
        "violations": violations,
        "reported_only": reported,
        "leaves_compared": len(left),
    }

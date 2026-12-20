"""Atomic checkpoint files and an exact checkpoint comparison (plan A6, A04).

A checkpoint is ONE ``torch.save`` dict, written to a temporary name and renamed, so a job
killed mid-write (Slurm time limit, preemption) leaves the previous checkpoint intact rather
than a truncated file. It is loaded with ``weights_only=True``: the payload is only tensors,
numbers, strings, lists and dicts, so loading a checkpoint can never execute code.

``diff_checkpoints`` is how "the resumed run matches the uninterrupted run" is MEASURED: it
walks both payloads and reports the maximum absolute difference of every tensor, the equality
of every counter and RNG state, and a single ``bit_identical`` verdict. Wall-clock fields
differ between any two runs and are excluded on purpose.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import torch

from deep_svm.config import TrainConfig

FORMAT = 1
# Fields that legitimately differ between two runs of the same computation.
_VOLATILE = {"elapsed_s", "timings", "peak_rss_mb", "environment"}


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


def load_checkpoint(path: Path, device: str | torch.device = "cpu") -> dict[str, Any]:
    payload = torch.load(path, map_location=device, weights_only=True)
    if payload.get("format") != FORMAT:
        raise ValueError(f"{path}: checkpoint format {payload.get('format')!r}, expected {FORMAT}")
    return payload


def _leaves(obj: Any, path: str = "") -> Iterator[tuple[str, Any]]:
    if isinstance(obj, dict):
        for key in sorted(obj, key=str):
            if path == "" and key in _VOLATILE:
                continue
            yield from _leaves(obj[key], f"{path}/{key}")
    elif isinstance(obj, list | tuple):
        for i, item in enumerate(obj):
            yield from _leaves(item, f"{path}[{i}]")
    else:
        yield path, obj


def diff_checkpoints(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
    """Compare two payloads leaf by leaf.

    Returns the maximum absolute difference per top-level section (``model``, ``adam``,
    ``lbfgs``, ``pools``, ``history``, ...) for numeric leaves, the list of non-numeric or
    structural mismatches, and ``bit_identical`` (every numeric difference exactly 0 and no
    mismatch). NaN compares equal to NaN: a bitwise-equal run must not be called different
    because both hit the same NaN.
    """
    left, right = dict(_leaves(a)), dict(_leaves(b))
    max_abs: dict[str, float] = {}
    mismatches: list[str] = []
    for path in sorted(set(left) | set(right)):
        if path not in left or path not in right:
            mismatches.append(f"{path}: present in only one checkpoint")
            continue
        x, y = left[path], right[path]
        section = path.split("/")[1].split("[")[0]
        if isinstance(x, torch.Tensor) and isinstance(y, torch.Tensor):
            if x.shape != y.shape or x.dtype != y.dtype:
                mismatches.append(f"{path}: shape or dtype differs")
                continue
            if x.numel() == 0:
                continue
            same = (x == y) | (torch.isnan(x) & torch.isnan(y)) if x.is_floating_point() else x == y
            if same.all():
                delta = 0.0
            else:
                delta = float((x.to(torch.float64) - y.to(torch.float64)).abs().nan_to_num().max())
        elif isinstance(x, bool | str) or x is None or isinstance(y, bool | str) or y is None:
            if x != y:
                mismatches.append(f"{path}: {x!r} != {y!r}")
            continue
        elif isinstance(x, int | float) and isinstance(y, int | float):
            both_nan = x != x and y != y
            delta = 0.0 if x == y or both_nan else abs(float(x) - float(y))
            if isinstance(x, int) and isinstance(y, int) and x != y:
                mismatches.append(f"{path}: {x} != {y}")
        else:
            mismatches.append(f"{path}: incomparable types {type(x).__name__}/{type(y).__name__}")
            continue
        max_abs[section] = max(max_abs.get(section, 0.0), delta)
    return {
        "max_abs_by_section": max_abs,
        "max_abs": max(max_abs.values(), default=0.0),
        "mismatches": mismatches,
        "bit_identical": not mismatches and all(v == 0.0 for v in max_abs.values()),
        "leaves_compared": len(left),
    }

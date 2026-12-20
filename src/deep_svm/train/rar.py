"""Residual-based adaptive refinement of the interior pool (plan A6).

Every ``rar.every`` Adam updates: score ``rar.candidates`` FRESH points by |residual| at the
current weights, then replace ``rar.replace`` randomly chosen active rows (sampled without
replacement) with the highest-scoring candidates. The active size never changes. Only the
interior set is refined: the ATM and boundary sets are fixed for the whole run (plan A4).

Why |e| and not the penalty: P = e^2 + 0.1 e^4 is monotone in |e|, so ranking by |e| picks the
same rows (plan A6 "equivalent to pointwise penalty").

Why candidates come from a CONTINUATION of the interior Sobol stream: ``Draw.proposed`` is the
stream position after the last accepted row, so ``offset=proposed`` yields rows disjoint from
every row drawn so far while keeping the interior set's warp, scramble and Feller filter. The
offset is checkpointed state; it is how the same candidates are drawn again after a restart.
"""

from __future__ import annotations

import hashlib
from typing import Any

import numpy as np
import torch

from deep_svm.config import RarSettings
from deep_svm.model import DeepONet
from deep_svm.pde import Points, residual
from deep_svm.sampling import Kind, sample_points


def _int_hash(indices: np.ndarray) -> str:
    """SHA-256 of an index array as little-endian int64, independent of the platform's int size."""
    return hashlib.sha256(np.ascontiguousarray(indices, dtype="<i8").tobytes()).hexdigest()


def to_points(branch: np.ndarray, trunk: np.ndarray, device: torch.device) -> Points:
    """float64 numpy rows to a ``Points`` on ``device``."""
    return Points(
        torch.as_tensor(branch, dtype=torch.float64, device=device),
        torch.as_tensor(trunk, dtype=torch.float64, device=device),
    )


def abs_residual(model: DeepONet, pts: Points, chunk_size: int) -> torch.Tensor:
    """|e| per row, shape (N,), detached. Needs coordinate autodiff, not parameter gradients.

    Chunked so only one chunk's second-order graph exists at a time (plan A6: "RAR scoring still
    requires coordinate autodiff. Release graphs between chunks").
    """
    out = []
    for start in range(0, len(pts), chunk_size):
        part = pts.chunk(start, start + chunk_size)
        out.append(residual(model, part.branch, part.trunk, create_graph=False).detach().abs())
    return torch.cat(out)


def refine(
    model: DeepONet,
    interior: Points,
    settings: RarSettings,
    *,
    warp: Kind,
    seed: int,
    offset: int,
    rng: np.random.Generator,
    chunk_size: int,
    step: int,
    capture: dict[str, np.ndarray] | None = None,
) -> tuple[Points, int, dict[str, Any]]:
    """One RAR event. Returns the new pool, the new stream offset and an audit record.

    ``capture``, when given, receives the selected candidate indices (``best``) and replaced slots
    (``slots``) so the preflight can count how many rows differ between two devices.
    """
    device = interior.trunk.device
    draw = sample_points(settings.candidates, seed, warp, offset=offset)
    cand = to_points(draw.branch, draw.trunk, device)
    score = abs_residual(model, cand, chunk_size).cpu().numpy()
    # Stable sort: ties resolve by candidate index, so selection is a pure function of scores.
    best = np.argsort(-score, kind="stable")[: settings.replace]
    slots = rng.choice(len(interior), size=settings.replace, replace=False)
    if capture is not None:
        capture["best"], capture["slots"] = best.copy(), slots.copy()
    branch, trunk = interior.branch.clone(), interior.trunk.clone()
    branch[slots] = cand.branch[best]
    trunk[slots] = cand.trunk[best]
    refined = Points(branch, trunk)
    changed = int(
        ((branch != interior.branch).any(dim=1) | (trunk != interior.trunk).any(dim=1)).sum()
    )
    event = {
        "step": step,
        # Review I9: on another device the scores differ in the last bits, and an argsort tie at the
        # rank cutoff would silently choose different rows. These make that auditable: identical
        # hashes mean the same rows were selected and replaced.
        "best_sha256": _int_hash(best),
        "slots_sha256": _int_hash(slots),
        "candidates": settings.candidates,
        "replaced": settings.replace,
        "changed_rows": changed,
        "unique_slots": np.unique(slots).size,
        "offset_before": offset,
        "offset_after": draw.proposed,
        "acceptance": draw.acceptance,
        "candidate_abs_e_mean": float(score.mean()),
        "candidate_abs_e_max": float(score.max()),
        "selected_abs_e_mean": float(score[best].mean()),
        "selected_abs_e_min": float(score[best].min()),
    }
    return refined, draw.proposed, event

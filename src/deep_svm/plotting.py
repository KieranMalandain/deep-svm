"""Smoke-run figure helper. The only module that imports matplotlib (A04).

Figures are diagnostics written under ``data/`` and never committed. The helper takes plain
arrays and dicts, not a model or a store, so it cannot trigger evaluation work, and it builds a
``Figure`` directly instead of going through ``pyplot`` so there is no global backend state to
differ between a laptop, CI and a headless Slurm node.

matplotlib is imported lazily, inside ``smoke_figure`` (B07). Jupyter hosts such as Colab export
``MPLBACKEND=module://matplotlib_inline.backend_inline`` to every subprocess; without
``matplotlib_inline`` installed, importing matplotlib then raises ``ValueError``. ``pipeline``
imports this module, so a top-level import made ``run.py --help``, ``train``, ``eval`` and
``preflight`` all fail on Colab although none of them draws anything. We also drop an unusable
``module://`` backend before the import so a figure can still be drawn there: ``Figure`` needs no
backend at all.
"""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path
from typing import Any

import numpy as np


def _drop_unusable_backend_env() -> None:
    """Remove ``MPLBACKEND`` when it names a ``module://`` backend that is not importable."""
    backend = os.environ.get("MPLBACKEND", "")
    if not backend.startswith("module://"):
        return
    module = backend.removeprefix("module://")
    try:
        found = importlib.util.find_spec(module) is not None
    except (ImportError, ValueError):
        found = False
    if not found:
        del os.environ["MPLBACKEND"]


def smoke_figure(
    history: dict[str, Any],
    curve: dict[str, np.ndarray] | None,
    path: Path,
    title: str = "Gate A smoke run (untrained: plumbing check, not accuracy)",
) -> None:
    """Left: log10 total loss over Adam updates then L-BFGS closure evaluations, with the phase
    change shaded and RAR events marked. Right: model u vs the accepted reference u along x for
    one parameter vector and state (``curve`` from ``evaluate.reference_curve``), if given.

    L-BFGS points are every CLOSURE evaluation (iteration index at the call), not the accepted
    iterates: torch does not expose the accepted loss per iteration, and a line-search trial can
    sit above the accepted loss.
    """
    _drop_unusable_backend_env()
    from matplotlib.figure import Figure

    adam = history["adam"]
    steps = np.array([h["step"] for h in adam], dtype=float)
    total = np.array([h["total"] for h in adam])
    fig = Figure(figsize=(11, 4.2), layout="constrained")
    ax_loss, ax_curve = fig.subplots(1, 2) if curve is not None else (fig.subplots(), None)
    ax_loss.plot(steps, np.log10(total), color="#1f77b4", lw=1.2, label="Adam (every update)")
    n_adam = float(steps[-1]) if steps.size else 0.0
    # Non-finite line-search trials are logged as null; asarray turns them into NaN.
    closures = np.array(history["lbfgs_closures"], dtype=float).reshape(-1, 5)[:, :2]
    if closures.size:
        ax_loss.plot(
            n_adam + closures[:, 0],
            np.log10(closures[:, 1]),
            ".",
            ms=4,
            color="#d62728",
            label="L-BFGS (every closure evaluation)",
        )
        ax_loss.axvspan(n_adam, n_adam + closures[:, 0].max(), color="#d62728", alpha=0.08)
    for k, event in enumerate(history.get("rar_events", [])):
        ax_loss.axvline(
            event["step"], color="#2ca02c", ls="--", lw=1, label="RAR event" if k == 0 else None
        )
    ax_loss.set_xlabel("Adam update, then L-BFGS iteration")
    ax_loss.set_ylabel("log10 total loss (training objective)")
    ax_loss.legend(frameon=False, fontsize=8)
    ax_loss.set_title("Training loss")
    if ax_curve is not None and curve is not None:
        ax_curve.plot(
            curve["x"], curve["u_ref"], color="black", lw=1.5, label="reference (accepted)"
        )
        ax_curve.plot(curve["x"], curve["u_pred"], color="#d62728", lw=1.2, label="smoke model")
        ax_curve.set_xlabel("x = log(S/K)")
        ax_curve.set_ylabel("u = V/K")
        ax_curve.legend(frameon=False, fontsize=8)
        ax_curve.set_title("Price along x, validation vector 0, state 0")
    fig.suptitle(title, fontsize=10)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)

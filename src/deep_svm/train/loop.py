"""Restartable Adam -> RAR -> frozen-pool L-BFGS training (plan A6).

The run is a small state machine whose entire state lives in ``TrainState`` plus the model and
the two optimizers; ``checkpoint_payload`` writes ALL of it and ``run_training`` can resume
from any checkpoint it ever wrote:

    stage "adam"  : update k (k = 1..steps), then RAR if k % rar.every == 0
    stage "lbfgs" : frozen pools, segments of ``lbfgs.segment`` iterations
    stage "done"

Resume invariants (what makes a resumed run equal the uninterrupted one):

* Every random draw is a pure function of checkpointed state: the Sobol sets are functions of
  (seed, warp, offset); RAR replacement slots come from a numpy ``Generator`` whose bit state is
  saved; torch's CPU RNG state is saved too (the loop consumes none after initialisation, but a
  future stochastic component must not silently break restarts).
* A checkpoint written right after update k, BEFORE the RAR at k, is resumable: the loop top
  performs RAR when ``adam_step % every == 0`` and ``last_rar_step < adam_step``. The checkpoint
  written after the RAR carries ``last_rar_step == k`` so the event is never applied twice.
* L-BFGS runs in segments of ``segment`` iterations in BOTH the uninterrupted and the resumed
  run, so their closure counts agree. Each ``optimizer.step`` call re-evaluates the closure once
  at its head (torch restores ``flat_grad`` that way); that is counted and reported, not hidden.

Design choices worth knowing:

* Adam batching follows plan section 3 (governs v1.1): every update draws 2,048 interior, 512
  ATM and 512 boundary rows (config'd) with an independent mean per loss component. Indices come
  from a dedicated numpy Generator (stream "batch" of the run seed) that does not depend on the
  warp, so R and B at the same seed draw identical batches; its state is checkpointed.
  ``batching: full`` is the Appendix A6 historical reconstruction. L-BFGS always uses the entire
  frozen pools.
* L-BFGS stopping tolerances are DISABLED (set to 0) so R and B run the same iteration count and
  the plan's 4,500/5,000/5,500 plateau check is possible. A stop that still happens (a non-descent
  direction, an exactly zero gradient or step) is detected, recorded in ``summary.json`` and ends
  the L-BFGS stage; segments that fail to lower the loss are recorded too. torch's first L-BFGS
  step is min(1, 1/|g|_1) * lr, NOT the plan's "initial step 1" (``lbfgs.py`` line ~433); later
  steps use lr = 1. Segmenting is trajectory-identical BECAUSE tolerance stops are disabled: torch
  checks ``n_iter == max_iter`` (line ~489) before the progress tests (lines ~492-503), so with
  nonzero tolerances the last iteration of a segment would skip a stop that one long call takes.
* ``max_eval`` is set large. torch's default is ``max_iter * 5 // 4`` closure calls per ``step``,
  which with strong-Wolfe line searches silently truncates a "5000 iteration" run well short of
  5000 iterations.
* Graceful stop (review I1). ``run_training`` installs a SIGUSR1 handler that only sets a flag.
  The loop acts on it at SAFE POINTS only: after an Adam update (and its checkpoint), after a RAR
  event, and between L-BFGS segments. It never acts inside a closure or an ``optimizer.step`` (the
  optimizer's internal state is not resumable mid-step). At a safe point the state is exactly the
  state a regular checkpoint holds, so a resumed run equals the uninterrupted one. The process
  then exits with code 75 (EX_TEMPFAIL) and ``slurm_train.sh`` requeues. One L-BFGS segment is
  the longest stretch between safe points, so ``lbfgs.segment`` x seconds-per-iteration must fit
  inside the ``--signal=B:USR1@<lead>`` lead time; ``run.py preflight`` (P7/P8) measures it.
* Gradients are accumulated in chunks inside ``pde.evaluate_loss(..., backward=True)``, which
  ADDS to ``.grad``; the closure zeroes gradients exactly once per evaluation (plan A6).
"""

from __future__ import annotations

import errno
import fcntl
import json
import logging
import os
import platform
import resource
import signal
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch

from deep_svm import provenance
from deep_svm.config import BatchSizes, TrainConfig
from deep_svm.model import DeepONet, DeepONetConfig
from deep_svm.pde import Points, evaluate_loss, residual
from deep_svm.sampling import sample_points
from deep_svm.train.checkpoint import (
    config_fingerprint,
    load_checkpoint,
    save_checkpoint,
)
from deep_svm.train.rar import refine, to_points
from deep_svm.train.schedule import adam_lr
from deep_svm.train.seeds import derive_seed, stream_rng

log = logging.getLogger(__name__)

_COUNTERS = (
    "adam_closures",
    "rar_events",
    "rar_candidates_scored",
    "rar_replaced",
    "lbfgs_iterations",
    "lbfgs_closures",
    "lbfgs_segments",
    "diagnostic_evals",
)
_TIMINGS = ("adam_s", "rar_s", "lbfgs_s", "validation_s", "checkpoint_s", "setup_s")


@dataclass
class TrainState:
    """Everything that is not a tensor inside the model or an optimizer."""

    interior: Points
    atm: Points
    boundary: Points
    interior_offset: int
    rng_rar: np.random.Generator
    rng_batch: np.random.Generator
    stage: str = "adam"
    adam_step: int = 0
    last_rar_step: int = 0
    history: list[dict[str, Any]] = field(default_factory=list)
    lbfgs_log: list[list[float | None]] = field(default_factory=list)
    lbfgs_segments: list[dict[str, Any]] = field(default_factory=list)
    rar_events: list[dict[str, Any]] = field(default_factory=list)
    counters: dict[str, int] = field(default_factory=lambda: dict.fromkeys(_COUNTERS, 0))
    timings: dict[str, float] = field(default_factory=lambda: dict.fromkeys(_TIMINGS, 0.0))
    lbfgs_stop: dict[str, Any] | None = None
    final: dict[str, Any] | None = None
    extra_boundary_added: bool = False
    sessions: list[dict[str, Any]] = field(default_factory=list)


# Errors flock returns on filesystems without lock support (some network/parallel filesystems).
_LOCK_UNSUPPORTED = {errno.ENOSYS, errno.EOPNOTSUPP, errno.ENOLCK}


class NonFiniteLossError(ValueError):
    """A loss or gradient became NaN/inf. ValueError so the CLI exits 2 with the message."""


EXIT_INTERRUPTED = 75  # EX_TEMPFAIL: stopped at a safe point on SIGUSR1; requeue and resume
EXIT_OOM = 3


class TrainingInterrupted(Exception):
    """SIGUSR1 was honoured at a safe point. A checkpoint to resume from has been written."""

    def __init__(self, checkpoint: Path, where: str) -> None:
        super().__init__(f"stopped at {where}; resume from {checkpoint}")
        self.checkpoint, self.where = checkpoint, where


class TrainingOutOfMemory(Exception):
    """The device ran out of memory. ``oom.json`` records the state; no checkpoint was written."""

    def __init__(self, record: Path, message: str) -> None:
        super().__init__(f"out of memory ({message}); forensic record {record}")
        self.record = record


class StopFlag:
    """Set by the SIGUSR1 handler, read at safe points. The handler does nothing else."""

    def __init__(self) -> None:
        self.requested = False

    def __call__(self, signum: int, frame: Any) -> None:
        self.requested = True


_CUBLAS_VALUES = (":4096:8", ":16:8")


def enforce_determinism(device: torch.device) -> None:
    """On CUDA: demand a deterministic cuBLAS workspace and turn on deterministic algorithms.

    ``CUBLAS_WORKSPACE_CONFIG`` must be in the environment BEFORE the first cuBLAS call, which
    is why this runs before the model is built, and why a missing value is an error rather than
    something to set here (setting it after CUDA is initialised does nothing). Review I4.
    On CPU nothing changes: the committed Gate A smoke is bit-identical as it is.
    """
    if device.type != "cuda":
        return
    value = os.environ.get("CUBLAS_WORKSPACE_CONFIG")
    if value not in _CUBLAS_VALUES:
        raise ValueError(
            f"CUBLAS_WORKSPACE_CONFIG is {value!r}; set it to one of {_CUBLAS_VALUES} in the job "
            "environment before starting Python (scripts/slurm_train.sh does). CUDA runs are "
            "only reproducible with a deterministic cuBLAS workspace."
        )
    torch.use_deterministic_algorithms(True)


def restore_cuda_rng(saved: list[torch.Tensor]) -> int:
    """Restore the CUDA generators that exist; returns how many were restored (review N5).

    ``set_rng_state_all`` raises when fewer GPUs are visible than were saved (a requeue onto a
    node with another ``CUDA_VISIBLE_DEVICES``). Nothing in training draws from the CUDA RNG, so
    restoring the first ``min(saved, visible)`` states is exact for every state we could use.
    """
    if not torch.cuda.is_available():
        return 0
    count = min(len(saved), torch.cuda.device_count())
    for index in range(count):
        torch.cuda.set_rng_state(saved[index].cpu(), index)
    return count


def draw_batch_indices(
    rng: np.random.Generator, sizes: BatchSizes, pools: tuple[int, int, int]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One update's row indices: interior, ATM, boundary, each WITHOUT replacement within a batch.

    Always draws in this order from the one "batch" generator, and depends only on pool SIZES,
    so two runs with different warps (same sizes, same seed) draw identical indices.
    """
    return (
        rng.choice(pools[0], size=sizes.interior, replace=False),
        rng.choice(pools[1], size=sizes.atm, replace=False),
        rng.choice(pools[2], size=sizes.boundary, replace=False),
    )


@dataclass(frozen=True)
class TrainResult:
    out: Path
    summary: dict[str, Any]
    final_checkpoint: Path


def _device(cfg: TrainConfig) -> torch.device:
    if cfg.device == "cuda" and not torch.cuda.is_available():
        raise ValueError(
            "config asks for device 'cuda' but torch.cuda.is_available() is False. "
            "Run `nvidia-smi` on the node (docs/BOUCHET_HPC.md) or set device: cpu."
        )
    return torch.device(cfg.device)


def _build_model(cfg: TrainConfig, device: torch.device) -> DeepONet:
    torch.manual_seed(cfg.seed)
    shape = DeepONetConfig(width=cfg.model.width, p=cfg.model.p, depth=cfg.model.depth)
    return DeepONet(shape, torch.float64).to(device)


def _fresh_state(cfg: TrainConfig, device: torch.device) -> TrainState:
    data = cfg.data
    interior = sample_points(data.interior, derive_seed(cfg.seed, "interior"), data.warp)
    atm = sample_points(data.atm, derive_seed(cfg.seed, "atm"), "atm")
    boundary = sample_points(data.boundary, derive_seed(cfg.seed, "boundary"), "boundary")
    return TrainState(
        interior=to_points(interior.branch, interior.trunk, device),
        atm=to_points(atm.branch, atm.trunk, device),
        boundary=to_points(boundary.branch, boundary.trunk, device),
        interior_offset=interior.proposed,
        rng_rar=stream_rng(cfg.seed, "rar"),
        rng_batch=stream_rng(cfg.seed, "batch"),
    )


def _validation_points(cfg: TrainConfig, device: torch.device) -> Points:
    """Held-out rows, identical for R and B: uniform x on [-2, 2], never trained on.

    Warp-independent on purpose. A held-out set drawn with each run's own warp would put the two
    runs' ``val_residual`` on different distributions (R puts 45 % of its mass beyond |x| = 1.6, B
    puts 39 % within |x| < 0.4), so the curves would not be comparable. A pure function of the run
    seed, so never saved.
    """
    draw = sample_points(cfg.data.validation, derive_seed(cfg.seed, "validation"), "uniform")
    return to_points(draw.branch, draw.trunk, device)


def heldout_residual(model: DeepONet, pts: Points, chunk_size: int) -> float:
    """P(held-out) = mean(e^2) + 0.1 mean(e^4): the interior penalty on rows never trained on."""
    total = 0.0
    for start in range(0, len(pts), chunk_size):
        part = pts.chunk(start, start + chunk_size)
        e = residual(model, part.branch, part.trunk, create_graph=False).detach()
        total += float((e**2).sum() + 0.1 * (e**4).sum())
    return total / len(pts)


def _lbfgs(model: DeepONet, cfg: TrainConfig) -> torch.optim.LBFGS:
    s = cfg.lbfgs
    return torch.optim.LBFGS(
        model.parameters(),
        lr=1.0,
        max_iter=s.segment,
        # See the module docstring: the default would cap closure calls below the iteration count.
        max_eval=s.segment * 25 + 1,
        # Disabled: identical iteration counts for R and B, and segmenting stays trajectory-exact.
        tolerance_grad=0.0,
        tolerance_change=0.0,
        history_size=s.history,
        line_search_fn="strong_wolfe",
    )


def _lbfgs_inner(opt: torch.optim.LBFGS) -> dict[str, Any]:
    """torch keeps all L-BFGS state under its first parameter; empty before the first step."""
    return opt.state[opt._params[0]]


def _rss_mb() -> float:
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / (1024 * 1024) if sys.platform == "darwin" else peak / 1024


def _environment() -> dict[str, Any]:
    return {
        "torch": str(torch.__version__),
        "numpy": np.__version__,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "torch_threads": torch.get_num_threads(),
        "cuda": torch.cuda.is_available(),
        "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }


def _warn_if_gpu_changed(previous: list[dict[str, Any]], current: dict[str, Any]) -> None:
    """Review I6: a resumed run on another GPU model changes speed (and rounding) silently."""
    old = (previous[-1].get("gpu") or {}).get("name") if previous else None
    new = (current.get("gpu") or {}).get("name")
    if old and new and old != new:
        message = f"GPU changed on resume: {old!r} -> {new!r}"
        log.warning(message)
        current.setdefault("warnings", []).append(message)


def checkpoint_payload(
    cfg: TrainConfig,
    state: TrainState,
    model: DeepONet,
    adam: torch.optim.Adam,
    lbfgs: torch.optim.LBFGS | None,
    elapsed_s: float,
) -> dict[str, Any]:
    pool = {
        name: {"branch": pts.branch.detach().cpu(), "trunk": pts.trunk.detach().cpu()}
        for name, pts in (
            ("interior", state.interior),
            ("atm", state.atm),
            ("boundary", state.boundary),
        )
    }
    rng: dict[str, Any] = {
        "torch_cpu": torch.get_rng_state(),
        "numpy_rar": state.rng_rar.bit_generator.state,
        "numpy_batch": state.rng_batch.bit_generator.state,
        "interior_sobol_offset": state.interior_offset,
    }
    if cfg.device == "cuda" and torch.cuda.is_available():
        rng["torch_cuda"] = torch.cuda.get_rng_state_all()
    return {
        "config_sha256": config_fingerprint(cfg),
        "config": cfg.model_dump(mode="json"),
        "stage": state.stage,
        "adam_step": state.adam_step,
        "last_rar_step": state.last_rar_step,
        "lr_next": adam_lr(cfg.adam, state.adam_step),
        "extra_boundary_added": state.extra_boundary_added,
        "model": model.state_dict(),
        "adam": adam.state_dict(),
        "lbfgs": lbfgs.state_dict() if lbfgs is not None else None,
        "pools": pool,
        "rng": rng,
        "counters": dict(state.counters),
        "history": state.history,
        "lbfgs_log": state.lbfgs_log,
        "lbfgs_segments": state.lbfgs_segments,
        "lbfgs_stop": state.lbfgs_stop,
        "rar_events": state.rar_events,
        "final": state.final,
        # Volatile, excluded from equality checks (see checkpoint._VOLATILE).
        "sessions": state.sessions,
        "elapsed_s": elapsed_s,
        "timings": dict(state.timings),
        "peak_rss_mb": _rss_mb(),
        "environment": _environment(),
    }


def _restore(
    cfg: TrainConfig,
    payload: dict[str, Any],
    model: DeepONet,
    adam: torch.optim.Adam,
    device: torch.device,
) -> tuple[TrainState, torch.optim.LBFGS | None, float]:
    if payload["config_sha256"] != config_fingerprint(cfg):
        raise ValueError(
            "checkpoint was written under a different config; resume with the identical YAML "
            "(the config fingerprints differ)"
        )
    model.load_state_dict(payload["model"])
    adam.load_state_dict(payload["adam"])
    pools = payload["pools"]
    rng_rar, rng_batch = np.random.default_rng(), np.random.default_rng()
    rng_rar.bit_generator.state = payload["rng"]["numpy_rar"]
    rng_batch.bit_generator.state = payload["rng"]["numpy_batch"]
    torch.set_rng_state(payload["rng"]["torch_cpu"].cpu())
    if "torch_cuda" in payload["rng"]:
        restore_cuda_rng(payload["rng"]["torch_cuda"])
    state = TrainState(
        interior=Points(
            pools["interior"]["branch"].to(device), pools["interior"]["trunk"].to(device)
        ),
        atm=Points(pools["atm"]["branch"].to(device), pools["atm"]["trunk"].to(device)),
        boundary=Points(
            pools["boundary"]["branch"].to(device), pools["boundary"]["trunk"].to(device)
        ),
        interior_offset=int(payload["rng"]["interior_sobol_offset"]),
        rng_rar=rng_rar,
        rng_batch=rng_batch,
        stage=payload["stage"],
        adam_step=int(payload["adam_step"]),
        last_rar_step=int(payload["last_rar_step"]),
        history=list(payload["history"]),
        lbfgs_log=list(payload["lbfgs_log"]),
        lbfgs_segments=list(payload["lbfgs_segments"]),
        rar_events=list(payload["rar_events"]),
        counters={k: int(v) for k, v in payload["counters"].items()},
        timings={k: float(v) for k, v in payload["timings"].items()},
        lbfgs_stop=payload["lbfgs_stop"],
        final=payload["final"],
        extra_boundary_added=bool(payload["extra_boundary_added"]),
        sessions=list(payload.get("sessions", [])),  # absent in checkpoints older than A06
    )
    lbfgs = None
    if payload["lbfgs"] is not None:
        lbfgs = _lbfgs(model, cfg)
        lbfgs.load_state_dict(payload["lbfgs"])
    return state, lbfgs, float(payload["elapsed_s"])


class _Run:
    """Holds the live objects of one run so the stage functions stay short."""

    def __init__(
        self,
        cfg: TrainConfig,
        out: Path,
        resume: Path | None,
        session: dict[str, Any],
        stop: StopFlag,
    ) -> None:
        self.cfg, self.out, self.stop = cfg, out, stop
        self.device = _device(cfg)
        enforce_determinism(self.device)
        session["determinism"] = provenance.determinism_flags()
        start = time.perf_counter()
        self.model = _build_model(cfg, self.device)
        self.adam = torch.optim.Adam(
            self.model.parameters(),
            lr=cfg.adam.lr0,
            betas=cfg.adam.betas,
            eps=cfg.adam.eps,
        )
        self.lbfgs: torch.optim.LBFGS | None = None
        self.elapsed_before = 0.0
        if resume is None:
            self.state = _fresh_state(cfg, self.device)
        else:
            # Always to CPU (review N1): loading onto the GPU would put Adam's step counters
            # there and add host syncs to every update. _restore moves what belongs on device.
            payload = load_checkpoint(resume, "cpu")
            self.state, self.lbfgs, self.elapsed_before = _restore(
                cfg, payload, self.model, self.adam, self.device
            )
            _warn_if_gpu_changed(self.state.sessions, session)
        self.state.sessions.append(session)
        self.val = _validation_points(cfg, self.device)
        self.started = time.perf_counter()
        self.state.timings["setup_s"] += self.started - start

    # ------------------------------------------------------------------ bookkeeping

    def elapsed(self) -> float:
        return self.elapsed_before + time.perf_counter() - self.started

    def save(self, name: str, *, latest: bool = True, named: bool = True) -> Path:
        """Write ``ckpt_<name>.pt`` and (unless forensic) ``ckpt_latest.pt``, both atomically.

        ``ckpt_latest.pt`` goes through the same temp-file + fsync + ``os.replace`` path as the
        named file, never a plain copy, so a kill at any instant leaves a complete file.
        """
        start = time.perf_counter()
        path = self.out / f"ckpt_{name}.pt"
        payload = checkpoint_payload(
            self.cfg, self.state, self.model, self.adam, self.lbfgs, self.elapsed()
        )
        if named:
            save_checkpoint(path, payload)
        if latest:
            save_checkpoint(self.out / "ckpt_latest.pt", payload)
        self.state.timings["checkpoint_s"] += time.perf_counter() - start
        return path if named else self.out / "ckpt_latest.pt"

    def safe_point(self, where: str, *, saved: bool) -> None:
        """Honour a pending SIGUSR1: make sure ``ckpt_latest.pt`` is current, then stop.

        ``saved`` says the caller has just written a regular checkpoint of this exact state.
        Otherwise only ``ckpt_latest.pt`` is written (no extra named file to clutter the run).
        """
        if not self.stop.requested:
            return
        if not saved:
            self.save("signal", named=False)
        raise TrainingInterrupted(self.out / "ckpt_latest.pt", where)

    def validate(self) -> float:
        start = time.perf_counter()
        value = heldout_residual(self.model, self.val, self.cfg.chunk_size)
        self.state.timings["validation_s"] += time.perf_counter() - start
        return value

    def _loss(self, interior: Points, atm: Points, boundary: Points) -> Any:
        """One loss and gradient: zero once, then chunks ADD into ``.grad`` (independent means)."""
        self.model.zero_grad()
        return evaluate_loss(
            self.model, interior, atm, boundary, chunk_size=self.cfg.chunk_size, backward=True
        )

    def _full_loss(self) -> Any:
        s = self.state
        return self._loss(s.interior, s.atm, s.boundary)

    def _check_finite(self, parts: Any, phase: str, step: int) -> None:
        """Fail loudly, with a forensic checkpoint, on a non-finite loss or gradient.

        The forensic file is NOT ``ckpt_latest`` and is never picked by ``--resume-latest``: it
        records the state at the failure (for L-BFGS that is a line-search trial point, so it is
        evidence, not a restart point). Resume from the last regular checkpoint instead.
        """
        # One reduction and one host sync instead of one per parameter tensor (review N2).
        flags = [
            torch.isfinite(p.grad).all() for p in self.model.parameters() if p.grad is not None
        ]
        grads_ok = bool(torch.stack(flags).all()) if flags else True
        if bool(torch.isfinite(parts.total)) and grads_ok:
            return
        path = self.save(f"nonfinite_{phase}_{step:06d}", latest=False)
        raise NonFiniteLossError(
            f"non-finite loss or gradient in {phase} at step {step} "
            f"(loss={float(parts.total)}, gradients finite={grads_ok}); forensic checkpoint "
            f"{path}. Resume from the last regular checkpoint with a smaller learning rate."
        )

    def _check_accepted_iterate(self, step: int) -> None:
        """After an L-BFGS segment the parameters ARE the accepted iterate: they must be finite.

        The loss and gradient at that point are checked by the next segment's head closure, or by
        the final diagnostic evaluation, without an extra evaluation here.
        """
        if all(bool(torch.isfinite(p).all()) for p in self.model.parameters()):
            return
        path = self.save(f"nonfinite_lbfgs_{step:06d}", latest=False)
        raise NonFiniteLossError(
            f"non-finite parameters after the L-BFGS segment ending at iteration {step}: the "
            f"accepted iterate is NaN/inf; forensic checkpoint {path}. Resume from the last "
            "regular checkpoint."
        )

    def _batch(self) -> tuple[Points, Points, Points, dict[str, int]]:
        """This update's training rows: the whole pools, or a plan-section-3 minibatch."""
        s, cfg = self.state, self.cfg
        if cfg.adam.batching == "full":
            return s.interior, s.atm, s.boundary, {}
        assert cfg.adam.batch is not None
        ii, aa, bb = draw_batch_indices(
            s.rng_batch, cfg.adam.batch, (len(s.interior), len(s.atm), len(s.boundary))
        )
        sel = [torch.as_tensor(ix, device=self.device) for ix in (ii, aa, bb)]
        pools = (s.interior, s.atm, s.boundary)
        sub = [Points(p.branch[ix], p.trunk[ix]) for p, ix in zip(pools, sel, strict=True)]
        sums = {
            "batch_sum_interior": int(ii.sum()),
            "batch_sum_atm": int(aa.sum()),
            "batch_sum_boundary": int(bb.sum()),
        }
        return sub[0], sub[1], sub[2], sums

    # ------------------------------------------------------------------ Adam + RAR

    def adam_update(self) -> None:
        s, cfg = self.state, self.cfg
        start = time.perf_counter()
        lr = adam_lr(cfg.adam, s.adam_step)
        for group in self.adam.param_groups:
            group["lr"] = lr
        interior, atm, boundary, batch_sums = self._batch()
        parts = self._loss(interior, atm, boundary)
        s.counters["adam_closures"] += 1
        self._check_finite(parts, "adam", s.adam_step + 1)
        self.adam.step()
        s.adam_step += 1
        entry: dict[str, Any] = {
            "phase": "adam",
            "step": s.adam_step,
            "lr": lr,
            "total": float(parts.total),
            "interior": float(parts.interior),
            "boundary": float(parts.boundary),
            "atm": float(parts.atm),
            "closures": s.counters["adam_closures"],
            **batch_sums,
            "elapsed_s": self.elapsed(),
        }
        s.timings["adam_s"] += time.perf_counter() - start
        last = s.adam_step == cfg.adam.steps
        if s.adam_step % cfg.validation_every == 0 or last:
            entry["val_residual"] = self.validate()
        s.history.append(entry)
        if s.adam_step % cfg.validation_every == 0 or last:
            log.info(
                "adam %d/%d lr=%.3e loss=%.6e val=%.6e",
                s.adam_step, cfg.adam.steps, lr, entry["total"], entry["val_residual"],
            )  # fmt: skip

    def rar_event(self) -> None:
        s, cfg = self.state, self.cfg
        start = time.perf_counter()
        provenance.reset_gpu_peak(self.device)
        s.interior, s.interior_offset, event = refine(
            self.model,
            s.interior,
            cfg.rar,
            warp=cfg.data.warp,
            seed=derive_seed(cfg.seed, "interior"),
            offset=s.interior_offset,
            rng=s.rng_rar,
            chunk_size=cfg.chunk_size,
            step=s.adam_step,
        )
        event["gpu_peak_mb"] = provenance.gpu_peak_mb(self.device)
        s.rar_events.append(event)
        s.last_rar_step = s.adam_step
        s.counters["rar_events"] += 1
        s.counters["rar_candidates_scored"] += cfg.rar.candidates
        s.counters["rar_replaced"] += cfg.rar.replace
        s.timings["rar_s"] += time.perf_counter() - start
        log.info(
            "rar @%d: replaced %d of %d (mean |e| candidates %.3e -> selected %.3e)",
            s.adam_step, event["replaced"], len(s.interior),
            event["candidate_abs_e_mean"], event["selected_abs_e_mean"],
        )  # fmt: skip

    def run_adam(self) -> None:
        s, cfg = self.state, self.cfg
        while True:
            due = (
                s.adam_step > 0
                and s.adam_step % cfg.rar.every == 0
                and s.last_rar_step < s.adam_step
            )
            if due:
                self.rar_event()
                self.save(f"rar_after_{s.adam_step:06d}")
            self.safe_point(f"adam step {s.adam_step}", saved=due)
            if s.adam_step >= cfg.adam.steps:
                break
            self.adam_update()
            saved = True
            if s.adam_step % cfg.rar.every == 0:
                self.save(f"rar_before_{s.adam_step:06d}")
            elif s.adam_step % cfg.checkpoint.adam_every == 0:
                self.save(f"adam_{s.adam_step:06d}")
            else:
                saved = False
            self.safe_point(f"adam step {s.adam_step}", saved=saved)
        self.save("adam_end")

    # ------------------------------------------------------------------ L-BFGS

    def enter_lbfgs(self) -> None:
        s, cfg = self.state, self.cfg
        if cfg.lbfgs.extra_boundary and not s.extra_boundary_added:
            extra = sample_points(
                cfg.lbfgs.extra_boundary, derive_seed(cfg.seed, "extra_boundary"), "boundary"
            )
            more = to_points(extra.branch, extra.trunk, self.device)
            s.boundary = Points(
                torch.cat([s.boundary.branch, more.branch]),
                torch.cat([s.boundary.trunk, more.trunk]),
            )
            s.extra_boundary_added = True
        s.stage = "lbfgs"
        self.lbfgs = _lbfgs(self.model, cfg)

    def run_lbfgs(self) -> None:
        s, cfg = self.state, self.cfg
        if s.stage == "adam":
            self.enter_lbfgs()
        opt = self.lbfgs
        assert opt is not None
        total = cfg.lbfgs.iterations

        calls_in_segment = [0]
        saw_nonfinite_trial = [False]

        def closure() -> torch.Tensor:
            """Loss and gradient at torch's current point.

            The first call of a segment is at an ACCEPTED iterate (the previous segment's end), so a
            non-finite value there is a real failure. Later calls are line-search TRIAL points; a
            strong-Wolfe search can back off from an inf/NaN trial, so they return their value
            unchecked (an unattended run must not die on a step that torch would have rejected).
            Whether the accepted iterate is finite is checked after every segment and at the end.
            """
            parts = self._full_loss()
            inner = _lbfgs_inner(opt)
            s.counters["lbfgs_closures"] += 1
            n_iter = int(inner.get("n_iter", 0))
            calls_in_segment[0] += 1
            if calls_in_segment[0] == 1:
                self._check_finite(parts, "lbfgs", n_iter)
            if not bool(torch.isfinite(parts.total)):
                saw_nonfinite_trial[0] = True
            row = [parts.total, parts.interior, parts.boundary, parts.atm]
            # JSON has no inf/NaN: a non-finite trial is logged as null.
            s.lbfgs_log.append(
                [float(n_iter)] + [float(v) if bool(torch.isfinite(v)) else None for v in row]
            )
            return parts.total

        while s.stage == "lbfgs" and s.counters["lbfgs_iterations"] < total:
            start = time.perf_counter()
            provenance.reset_gpu_peak(self.device)
            done = s.counters["lbfgs_iterations"]
            want = min(cfg.lbfgs.segment, total - done)
            opt.param_groups[0]["max_iter"] = want
            closures_before = s.counters["lbfgs_closures"]
            calls_in_segment[0] = 0
            saw_nonfinite_trial[0] = False
            try:
                head_loss = float(opt.step(closure))
            except IndexError as exc:
                # torch's strong-Wolfe search indexes an empty bracket when a trial value is NaN
                # at the wrong moment. Only that case is translated; any other IndexError is a bug.
                if not saw_nonfinite_trial[0]:
                    raise
                path = self.save(f"nonfinite_lbfgs_{done + want:06d}", latest=False)
                raise NonFiniteLossError(
                    "L-BFGS line search failed after a non-finite trial point (torch could not "
                    f"back off); forensic checkpoint {path}. Resume from the last regular "
                    "checkpoint."
                ) from exc
            self._check_accepted_iterate(s.counters["lbfgs_iterations"] + want)
            s.timings["lbfgs_s"] += time.perf_counter() - start
            inner = _lbfgs_inner(opt)
            now = int(inner["n_iter"])
            s.counters["lbfgs_iterations"] = now
            s.counters["lbfgs_segments"] += 1
            previous = s.lbfgs_segments[-1]["loss_at_segment_start"] if s.lbfgs_segments else None
            s.lbfgs_segments.append(
                {
                    "iterations_before": done,
                    "iterations_after": now,
                    "requested": want,
                    "closures": s.counters["lbfgs_closures"] - closures_before,
                    "loss_at_segment_start": head_loss,
                    # Positive: the previous segment lowered the loss. <= 0 is recorded.
                    "loss_decrease_over_previous_segment": None
                    if previous is None
                    else previous - head_loss,
                    "val_residual": self.validate(),
                    "gpu_peak_mb": provenance.gpu_peak_mb(self.device),
                    "elapsed_s": self.elapsed(),
                }
            )
            log.info(
                "lbfgs iter %d/%d closures=%d loss(start of segment)=%.6e",
                now, total, s.counters["lbfgs_closures"], head_loss,
            )  # fmt: skip
            if now - done < want:
                grad_max = max(
                    float(p.grad.abs().max()) for p in self.model.parameters() if p.grad is not None
                )
                s.lbfgs_stop = {
                    "iterations_done": now,
                    "requested_total": total,
                    "reason": "torch LBFGS ended a segment early although tolerance stops are "
                    "disabled: a non-descent direction (g.d > 0) or an exactly zero gradient/step",
                    "max_abs_grad_at_stop": grad_max,
                }
                break
            if now < total:
                self.save(f"lbfgs_{now:06d}")
                self.safe_point(f"lbfgs iteration {now}", saved=True)
        s.stage = "done"

    # ------------------------------------------------------------------ driver

    def finish(self) -> TrainResult:
        s = self.state
        if s.final is None:
            # Final loss at the final weights. Counted apart from the optimizer's own closures.
            parts = self._full_loss()
            s.counters["diagnostic_evals"] += 1
            self._check_finite(parts, "final", s.counters["lbfgs_iterations"])
            s.final = {
                "total": float(parts.total),
                "interior": float(parts.interior),
                "boundary": float(parts.boundary),
                "atm": float(parts.atm),
                "val_residual": self.validate(),
            }
        final = self.save("final")
        summary = self.summary()
        (self.out / "summary.json").write_text(_json(summary), encoding="utf-8")
        history = {
            "adam": s.history,
            "lbfgs_closures": s.lbfgs_log,
            "rar_events": s.rar_events,
            "lbfgs_segments": s.lbfgs_segments,
        }
        (self.out / "history.json").write_text(_json(history), encoding="utf-8")
        return TrainResult(self.out, summary, final)

    def summary(self) -> dict[str, Any]:
        s, cfg = self.state, self.cfg
        adam_hist = s.history
        inner = _lbfgs_inner(self.lbfgs) if self.lbfgs is not None else {}
        phases: dict[str, Any] = {
            "initial": {k: adam_hist[0][k] for k in ("total", "interior", "boundary", "atm")}
            if adam_hist
            else None,
            "adam_end": {k: adam_hist[-1][k] for k in ("total", "interior", "boundary", "atm")}
            if adam_hist
            else None,
            "final": s.final,
        }
        return {
            "config_sha256": config_fingerprint(cfg),
            "config": cfg.model_dump(mode="json"),
            "stage": s.stage,
            "phases": phases,
            "adam_steps": s.adam_step,
            "counters": dict(s.counters),
            "lbfgs": {
                "iterations": s.counters["lbfgs_iterations"],
                "closure_evaluations": s.counters["lbfgs_closures"],
                "segments": s.counters["lbfgs_segments"],
                "torch_func_evals": int(inner.get("func_evals", 0)),
                "torch_n_iter": int(inner.get("n_iter", 0)),
                "stopped_early": s.lbfgs_stop,
                "segments_without_loss_decrease": [
                    seg["iterations_before"]
                    for seg in s.lbfgs_segments
                    if seg["loss_decrease_over_previous_segment"] is not None
                    and seg["loss_decrease_over_previous_segment"] <= 0.0
                ],
                "pool_boundary_rows": len(s.boundary),
            },
            "rar": {"events": s.rar_events},
            "pool_sizes": {
                "interior": len(s.interior),
                "atm": len(s.atm),
                "boundary": len(s.boundary),
            },
            "wall": {"elapsed_s": self.elapsed(), **s.timings},
            "peak_rss_mb": _rss_mb(),
            "environment": _environment(),
        }


def _json(obj: Any) -> str:
    return json.dumps(obj, indent=2, allow_nan=False, sort_keys=True)


def run_training(
    cfg: TrainConfig,
    out: Path,
    *,
    resume: Path | None = None,
    config_path: Path | None = None,
    allow_dirty: bool = False,
) -> TrainResult:
    """Run (or finish) one training run, writing checkpoints and ``summary.json`` under ``out``.

    ``resume`` is a checkpoint written by an earlier run of the SAME config. The run continues
    from exactly that point and its final state equals the uninterrupted run's (tested).
    Refuses to start a fresh run in a directory that already holds checkpoints: silently
    overwriting a previous run's ``ckpt_latest.pt`` would destroy the thing resume depends on.

    ``config_path`` names the YAML the config came from: a ``baseline_*`` file is a production
    run and then refuses a dirty tree unless ``allow_dirty`` (provenance.enforce_clean).
    Raises ``TrainingInterrupted`` after a SIGUSR1 stop (exit 75) and ``TrainingOutOfMemory``
    after a device out-of-memory (exit 3, no checkpoint written).
    """
    git = provenance.git_state()
    provenance.enforce_clean(config_path, git, allow_dirty)
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".run.lock").open("w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError(
                f"{out} is locked by another running job (.run.lock). Two jobs writing the same "
                "checkpoints would corrupt the run; wait for it or use another --out."
            ) from exc
        except OSError as exc:
            if exc.errno in _LOCK_UNSUPPORTED:
                raise ValueError(
                    f"{out} is on a filesystem where flock is unavailable ({exc.strerror}). The "
                    "run-directory lock is a safety guard, so the run refuses to start without "
                    "it: use a directory on a filesystem that supports flock (BOUCHET_HPC.md)."
                ) from exc
            raise
        stop = StopFlag()
        session = provenance.session_record(
            config_sha256=config_fingerprint(cfg),
            config_path=config_path,
            device=torch.device(cfg.device),
            allow_dirty=allow_dirty,
        )
        pid_file = out / PID_FILE
        # Handler first, PID file second: the Slurm script forwards SIGUSR1 to whatever PID the
        # file names, and a signal that arrived before the handler existed would kill the process.
        previous = None
        if threading.current_thread() is threading.main_thread():
            previous = signal.signal(signal.SIGUSR1, stop)
        pid_file.write_text(str(os.getpid()), encoding="utf-8")
        try:
            return _run_locked(cfg, out, resume, session, stop)
        finally:
            if previous is not None:
                signal.signal(signal.SIGUSR1, previous)
            pid_file.unlink(missing_ok=True)


PID_FILE = ".train.pid"  # the Slurm script forwards SIGUSR1 to the PID in this file


def _is_out_of_memory(exc: BaseException) -> bool:
    if isinstance(exc, torch.OutOfMemoryError):
        return True
    text = str(exc)
    return "CUBLAS_STATUS_ALLOC_FAILED" in text or "out of memory" in text.lower()


def _write_oom_record(out: Path, cfg: TrainConfig, run: _Run | None, exc: BaseException) -> Path:
    """Forensic record of a device out-of-memory (review I8). Writes NO checkpoint.

    The training state at the moment of failure is mid-closure and not resumable; the last
    regular checkpoint is the restart point. This file says what to change (chunk size) and why.
    """
    on_cuda = cfg.device == "cuda" and torch.cuda.is_available()
    s = run.state if run is not None else None
    record = {
        "error": str(exc),
        "chunk_size": cfg.chunk_size,
        "device": cfg.device,
        "stage": None if s is None else s.stage,
        "adam_step": None if s is None else s.adam_step,
        "lbfgs_iterations": None if s is None else s.counters["lbfgs_iterations"],
        "max_memory_allocated_mb": provenance.gpu_peak_mb(torch.device(cfg.device)),
        "memory_summary": torch.cuda.memory_summary() if on_cuda else "not on CUDA",
        # chunk_size is part of the config fingerprint (it changes the summation order, and R and B
        # must share it), so a smaller chunk cannot RESUME this run: start a fresh one.
        "advice": "Start a fresh run with a smaller chunk_size (the same for R and B) or on a "
        "GPU with more memory; resuming under another chunk_size is refused.",
    }
    path = out / "oom.json"
    path.write_text(_json(record), encoding="utf-8")
    return path


def _run_locked(
    cfg: TrainConfig,
    out: Path,
    resume: Path | None,
    session: dict[str, Any],
    stop: StopFlag,
) -> TrainResult:
    if resume is None and any(out.glob("ckpt_*.pt")):
        raise ValueError(
            f"{out} already holds checkpoints. Use --resume-latest to continue that run, or "
            "choose an empty --out directory."
        )
    run: _Run | None = None
    try:
        run = _Run(cfg, out, resume, session, stop)
        s = run.state
        log.info(
            "run: warp=%s device=%s chunk=%d interior=%d atm=%d boundary=%d adam=%d rar=%d/%d "
            "lbfgs=%d (resume=%s, stage=%s, step=%d)",
            cfg.data.warp, cfg.device, cfg.chunk_size, len(s.interior), len(s.atm),
            len(s.boundary), cfg.adam.steps, cfg.rar.replace, cfg.rar.candidates,
            cfg.lbfgs.iterations, resume, s.stage, s.adam_step,
        )  # fmt: skip
        if s.stage == "adam":
            run.run_adam()
        if s.stage in ("adam", "lbfgs"):
            run.run_lbfgs()
        return run.finish()
    except RuntimeError as exc:
        # torch.OutOfMemoryError is a RuntimeError. cuBLAS can also report an allocation failure
        # as a plain RuntimeError, so those two messages count as OOM. Nothing else does.
        if not _is_out_of_memory(exc):
            raise
        record = _write_oom_record(out, cfg, run, exc)
        raise TrainingOutOfMemory(record, str(exc).splitlines()[0]) from exc

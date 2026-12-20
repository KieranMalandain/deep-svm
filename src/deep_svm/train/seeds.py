"""Every random stream of a run, derived from ONE run seed (plan section 3, SPEC 8.2).

Plan section 3 pairs R and B: "reuse the initial weights, underlying Sobol draws, batch indices
and replacement RNG". That holds by construction if every stream is a pure function of
(run seed, stream name) and nothing depends on the warp: ``SeedSequence([run_seed, index])`` with
a fixed index per stream name gives statistically independent, reproducible streams, so R and B
at seed 17 see the same Sobol draws (the warp only maps u_x to x), the same Adam batch indices,
the same RAR slot choices and the same initial weights. Indices are append-only: renumbering a
stream would change every run's data.
"""

from __future__ import annotations

import numpy as np

STREAMS = {
    "interior": 1,
    "atm": 2,
    "boundary": 3,
    "extra_boundary": 4,
    "validation": 5,
    "batch": 6,
    "rar": 7,
}


def _sequence(run_seed: int, stream: str) -> np.random.SeedSequence:
    return np.random.SeedSequence([run_seed, STREAMS[stream]])


def derive_seed(run_seed: int, stream: str) -> int:
    """A 32-bit integer seed for scipy's scrambled Sobol engine."""
    return int(_sequence(run_seed, stream).generate_state(1, dtype=np.uint32)[0])


def stream_rng(run_seed: int, stream: str) -> np.random.Generator:
    """A numpy Generator for index draws (Adam batches, RAR replacement slots)."""
    return np.random.default_rng(_sequence(run_seed, stream))

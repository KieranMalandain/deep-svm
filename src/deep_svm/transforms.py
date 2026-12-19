"""Physical input derivations shared by the pricing and evaluation paths."""

from __future__ import annotations

import polars as pl

# The paper box and strict Feller inequality are independent diagnostics (SPEC §2).
PAPER_BOUNDS = {
    "kappa": (0.5, 3.0),
    "theta": (0.01, 0.20),
    "sigma": (0.1, 1.0),
    "rho": (-0.95, -0.05),
    "r": (0.0, 0.08),
    "x": (-2.0, 2.0),
    "nu": (0.01, 0.40),
    "tau": (0.0, 1.0),
}


def derived_inputs() -> tuple[pl.Expr, ...]:
    margin = 2 * pl.col("kappa") * pl.col("theta") - pl.col("sigma").pow(2)
    return (
        (pl.col("strike") * pl.col("x").exp()).alias("spot"),
        margin.alias("feller_margin"),
        pl.all_horizontal(
            pl.col(name).is_between(lower, upper) for name, (lower, upper) in PAPER_BOUNDS.items()
        ).alias("in_box"),
        (margin > 0).alias("passes_feller"),
    )

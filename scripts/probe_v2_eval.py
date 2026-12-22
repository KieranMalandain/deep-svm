"""B05M: evaluate the four V2 base-function pilots against the Eq. 10 B pilot (PILOT, Q-B02).

Everything this script reports is a PILOT measurement: CPU, float64, seed 17, warp B, L-BFGS cut
at 500 of 5,000 iterations, one run per arm. It is not the Phase B baseline and it cannot rank
the bases beyond what one truncated seed supports. It never opens ``sealed_inputs`` and it never
writes into the run directories (checkpoints are read by path).

Arms: ``ctl`` (payoff_signed), ``a010`` and ``a030`` (smooth_payoff, eps 0.10 / 0.30), ``bs``
(black_scholes) from ``--v2-dir`` (``~/deep-svm-runs/b04m_pilot``) and ``eq10`` (the B03 B pilot,
Eq. 10 base) from ``--eq10-dir`` (``data/b01_pilot/B`` of the main checkout). The Eq. 10 arm's
scorecards are NOT re-run: B03 already holds them (``B03_evidence.json``); only its per-row
predictions are recomputed here, from the same checkpoints, and are checked against B03's
scorecard MAEs (stage ``summarize`` fails if they differ).

Stages (each resumable; raw outputs under ``data/b05m_eval/``, which is gitignored):

    collect    copy history/summary/train.log; read the RAR pool changes from the checkpoints
    evals      16 scorecards: 4 arms x {adam_end, final} x {headline, dense_strike}
               (--figure on final)
    jumps      A1 jump (``run.py jump-check``) on adam_end and final, 4 arms
    rows       per-row predictions + labels (parquet, local only) for all 5 arms
    summarize  build ``docs/campaigns/2026-12-phase-b/results/B05M_evidence.json``
    tables     print the markdown tables used in the write-up from that JSON

Reproduce (from the worktree root, 8 threads, evaluations one at a time)::

    for s in collect evals jumps rows; do
        uv run python scripts/probe_v2_eval.py $s --v2-dir ~/deep-svm-runs/b04m_pilot \
            --eq10-dir /path/to/main/data/b01_pilot/B
    done
    uv run python scripts/probe_v2_eval.py summarize
    uv run python scripts/probe_v2_eval.py tables

The helpers are duplicated from ``scripts/probe_pilot_eval.py`` (B03) rather than imported:
scripts are run directly, never imported (guide 4.1), and B03's outputs must not change.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import torch

ROOT = Path(__file__).resolve().parents[1]
EVAL = ROOT / "data/b05m_eval"
RESULTS = ROOT / "docs/campaigns/2026-12-phase-b/results"
EVIDENCE = RESULTS / "B05M_evidence.json"
B03_EVIDENCE = RESULTS / "B03_evidence.json"
V2_ARMS = ("ctl", "a010", "a030", "bs")
ARMS = ("eq10", *V2_ARMS)
BASE_NAME = {
    "eq10": "eq10",
    "ctl": "payoff_signed",
    "a010": "smooth_payoff eps=0.10",
    "a030": "smooth_payoff eps=0.30",
    "bs": "black_scholes",
}
STAGES = ("adam_end", "final")
GRIDS = ("headline", "dense_strike")
OUTPUTS = ("u", "delta", "k_gamma")
METRICS = ("mae", "rmse", "p95", "max")
E_THRESHOLD = 0.05
X_BAND = 0.05
RAR_STEPS = tuple(range(500, 10001, 500))
LABEL = (
    "PILOT (CPU, float64, seed 17, warp B, L-BFGS truncated at 500 of 5,000, one run per arm): "
    "not the Phase B baseline"
)
TABLE_SLICES = (
    "headline", "atm", "wings", "short_positive_time", "low_variance", "high_variance",
    "fails_feller", "out_of_box", "expiry",
)  # fmt: skip
TAU_BANDS = (("tau<0.01", 0.0, 0.01), ("0.01<=tau<0.05", 0.01, 0.05), ("tau>=0.05", 0.05, 99.0))


def _ckpt(v2: Path, eq10: Path, arm: str, stage: str) -> Path:
    return eq10 / f"ckpt_{stage}.pt" if arm == "eq10" else v2 / arm / f"ckpt_{stage}.pt"


def _run_dir(v2: Path, eq10: Path, arm: str) -> Path:
    return eq10 if arm == "eq10" else v2 / arm


def _round_sig(obj: Any, digits: int = 5) -> Any:
    """Round floats to ``digits`` significant digits (keeps the compact evidence under budget)."""
    if isinstance(obj, float):
        return float(f"{obj:.{digits - 1}e}")
    if isinstance(obj, dict):
        return {k: _round_sig(v, digits) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_round_sig(v, digits) for v in obj]
    return obj


def _write_json(path: Path, obj: Any, *, compact: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if compact:
        obj = _round_sig(obj)
    text = (
        json.dumps(obj, sort_keys=True, allow_nan=False, separators=(",", ":"))
        if compact
        else json.dumps(obj, indent=1, sort_keys=True, allow_nan=False)
    )
    path.write_text(text + "\n", encoding="utf-8")


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _opt(v: Any) -> float | None:
    return None if v is None else float(v)


def _run_cli(args: list[str]) -> str:
    done = subprocess.run(
        [sys.executable, "run.py", *args], cwd=ROOT, capture_output=True, text=True, check=False
    )
    if done.returncode != 0:
        raise RuntimeError(f"run.py {' '.join(args)} failed ({done.returncode}):\n{done.stderr}")
    return done.stdout


# ------------------------------------------------------------------------------- collect


def _rar_selection(step: int, before: dict[str, Any], after: dict[str, Any]) -> dict[str, Any]:
    """x and tau of the rows an event replaced, against the whole interior pool before it."""
    changed = ((before["trunk"] != after["trunk"]).any(dim=1)) | (
        (before["branch"] != after["branch"]).any(dim=1)
    )
    sel, pool = after["trunk"][changed], before["trunk"]

    def stats(t: torch.Tensor) -> dict[str, float]:
        ax = t[:, 0].abs()
        return {
            "mean_abs_x": float(ax.mean()),
            "frac_abs_x_le_0p05": float((ax <= X_BAND).double().mean()),
            "mean_nu": float(t[:, 1].mean()),
            "mean_tau": float(t[:, 2].mean()),
            "frac_tau_lt_0p01": float((t[:, 2] < 0.01).double().mean()),
            "frac_tau_le_0p05": float((t[:, 2] <= 0.05).double().mean()),
        }

    return {
        "step": step,
        "changed_rows": int(changed.sum()),
        "selected": stats(sel),
        "pool_before": stats(pool),
    }


def cmd_collect(v2: Path) -> None:
    for arm in V2_ARMS:
        dest = EVAL / "pilot" / arm
        dest.mkdir(parents=True, exist_ok=True)
        for name in ("history.json", "summary.json", "train.log"):
            (dest / name).write_bytes((v2 / arm / name).read_bytes())
        events = []
        for step in RAR_STEPS:
            pools = {}
            for tag in ("before", "after"):
                path = v2 / arm / f"ckpt_rar_{tag}_{step:06d}.pt"
                pools[tag] = torch.load(path, map_location="cpu", weights_only=False)["pools"][
                    "interior"
                ]
            events.append(_rar_selection(step, pools["before"], pools["after"]))
        _write_json(dest / "rar_selected.json", events)
        print(f"collected {arm}: {len(events)} RAR events")


# --------------------------------------------------------------------------------- evals


def cmd_evals(v2: Path, eq10: Path, force: bool) -> None:
    for arm in V2_ARMS:
        for stage in STAGES:
            for grid in GRIDS:
                out = EVAL / arm / stage / grid
                if (out / f"scorecard_{grid}.json").exists() and not force:
                    continue
                args = ["eval", "--checkpoint", str(_ckpt(v2, eq10, arm, stage))]
                args += ["--grid", grid, "--out", str(out)]
                if stage == "final":
                    args.append("--figure")
                _run_cli(args)
                print(f"eval {arm} {stage} {grid} done", flush=True)


def cmd_jumps(v2: Path, eq10: Path, force: bool) -> None:
    for arm in V2_ARMS:
        for stage in STAGES:
            path = EVAL / "jump" / f"{arm}_{stage}.json"
            if path.exists() and not force:
                continue
            text = _run_cli(["jump-check", "--checkpoint", str(_ckpt(v2, eq10, arm, stage))])
            _write_json(path, json.loads(text[text.index("{") :]))
            print(f"jump-check {arm} {stage} done", flush=True)


# ---------------------------------------------------------------------------------- rows


def cmd_rows(v2: Path, eq10: Path, force: bool) -> None:
    from deep_svm.config import label_config
    from deep_svm.frozen import load_validation
    from deep_svm.labeling import read_grid_labels
    from deep_svm.train.evaluate import model_from_checkpoint, predict

    run_cfg = label_config()
    suite = load_validation(run_cfg.target.store, run_cfg.target.manifest)
    cache: dict[str, tuple[pl.DataFrame, pl.DataFrame]] = {}
    for grid in GRIDS:
        frozen = suite.headline if grid == "headline" else suite.dense_strike
        cache[grid] = (
            frozen.queries(range(0, frozen.points.shape[0])),
            read_grid_labels(run_cfg.store, grid),
        )
    for arm in ARMS:
        for stage in STAGES:
            model, _ = model_from_checkpoint(_ckpt(v2, eq10, arm, stage))
            for grid in GRIDS:
                path = EVAL / "rows" / f"{arm}_{stage}_{grid}.parquet"
                if path.exists() and not force:
                    continue
                queries, labels = cache[grid]
                pred = predict(model, queries, 4096)
                ref = labels.select(
                    "suite_hash", "point_id",
                    *[pl.col(o).alias(f"ref_{o}") for o in OUTPUTS],
                    *[pl.col(f"{o}_status").alias(f"st_{o}") for o in OUTPUTS],
                )  # fmt: skip
                frame = pred.select(
                    "suite_hash", "point_id", "x", "nu", "tau", "r",
                    *[pl.col(o).alias(f"p_{o}") for o in OUTPUTS],
                ).join(ref, on=["suite_hash", "point_id"], how="left")  # fmt: skip
                path.parent.mkdir(parents=True, exist_ok=True)
                frame.drop("suite_hash").write_parquet(path)
                print(f"rows {arm} {stage} {grid}: {frame.height}", flush=True)


def _rows(arm: str, stage: str, grid: str) -> pl.DataFrame:
    return pl.read_parquet(EVAL / "rows" / f"{arm}_{stage}_{grid}.parquet").with_columns(
        pl.col("point_id").str.extract(r"-(v\d+)-s", 1).alias("vector"),
        pl.when(pl.col("x") > 0).then(pl.col("x").exp() - 1).otherwise(0.0).alias("pay"),
    )


# ------------------------------------------------------------------------------ summarize


def _compact_card(card: dict[str, Any], *, headline_only: bool) -> dict[str, Any]:
    slices: dict[str, Any] = {}
    for row in card["slices"]:
        base = row["slice"].removesuffix("_excl_x0")
        if base not in TABLE_SLICES or (headline_only and base not in ("headline", "atm")):
            continue
        entry = {k: row[k] for k in ("requested", "eligible", "failed")}
        entry.update({m: row[m] for m in METRICS})
        slices.setdefault(row["slice"], {})[row["output"]] = entry
    keep = (
        "negative_gamma_count", "negative_gamma_frequency", "max_negative_k_gamma",
        "min_k_gamma", "price_violations", "delta_violations", "decreasing_segments",
        "nonconvex_segments", "finite_prices", "finite_deltas", "finite_gammas",
    )  # fmt: skip
    return {
        "rows": card["rows"],
        "slices": slices,
        "shape": {k: card["shape"][k] for k in keep},
        "kink_rows": card["kink_rows"],
    }


def _num_ok(a: float | None, b: float | None) -> bool:
    return a is not None and b is not None and abs(a - b) <= 1e-9 * max(1.0, abs(b))


def _check_eq10_rows_against_b03() -> dict[str, Any]:
    """The Eq. 10 arm's recomputed rows must reproduce B03's scorecard MAE (same slices)."""
    b03 = _read_json(B03_EVIDENCE)["scorecards"]
    out: dict[str, Any] = {}
    for stage in STAGES:
        for grid in GRIDS:
            d = _rows("eq10", stage, grid)
            key = f"B/{stage}/{grid}"
            for sname, mask in _masks().items():
                if sname not in b03[key]["slices"]:
                    continue
                for o in OUTPUTS:
                    sub = d.filter((pl.col(f"st_{o}") == "accepted") & mask)
                    theirs = b03[key]["slices"][sname][o]["mae"]
                    if sub.height == 0:
                        out[f"{key}/{sname}/{o}"] = {
                            "mine": None,
                            "b03": theirs,
                            "agree": theirs is None,
                        }
                        continue
                    mine = float((sub[f"p_{o}"] - sub[f"ref_{o}"]).abs().mean())  # type: ignore[arg-type]
                    out[f"{key}/{sname}/{o}"] = {
                        "mine": mine,
                        "b03": theirs,
                        "agree": _num_ok(mine, theirs),
                    }
    out["all_agree"] = all(v["agree"] for v in out.values())  # type: ignore[index]
    return out


def _masks() -> dict[str, pl.Expr]:
    pos = pl.col("tau") > 0
    atm = pl.col("x").abs() <= X_BAND
    return {
        "headline": pos,
        "atm": pos & atm,
        "wings": pos & ~atm,
        "low_variance": pos & (pl.col("nu") <= 0.04),
        "high_variance": pos & (pl.col("nu") >= 0.30),
    }


def _band_mask(lo: float, hi: float) -> pl.Expr:
    return (pl.col("tau") >= lo) & (pl.col("tau") < hi) & (pl.col("tau") > 0)


def _mae(d: pl.DataFrame, o: str) -> dict[str, Any]:
    sub = d.filter(pl.col(f"st_{o}") == "accepted")
    if sub.height == 0:
        return {"rows": 0, "mae": None, "max": None, "bias": None}
    e = sub[f"p_{o}"] - sub[f"ref_{o}"]
    return {
        "rows": sub.height,
        "mae": float(e.abs().mean()),  # type: ignore[arg-type]
        "max": float(e.abs().max()),  # type: ignore[arg-type]
        "bias": float(e.mean()),  # type: ignore[arg-type]
    }


def _breakdown(stage: str) -> dict[str, Any]:
    """MAE (and signed bias) by tau band and by nu tercile, for ATM (|x| <= 0.05) and headline.

    nu terciles are cut on the headline grid's positive-tau rows, the same cut for every arm.
    """
    ref = _rows("eq10", stage, "headline").filter(pl.col("tau") > 0)
    cuts = [float(c) for c in np.quantile(ref["nu"].to_numpy(), [1 / 3, 2 / 3])]
    nu_bins = (
        (f"nu<={cuts[0]:.4g}", pl.col("nu") <= cuts[0]),
        (f"{cuts[0]:.4g}<nu<={cuts[1]:.4g}", (pl.col("nu") > cuts[0]) & (pl.col("nu") <= cuts[1])),
        (f"nu>{cuts[1]:.4g}", pl.col("nu") > cuts[1]),
    )
    out: dict[str, Any] = {"nu_tercile_cuts": cuts}
    for arm in ARMS:
        d = _rows(arm, stage, "headline")
        arm_out: dict[str, Any] = {}
        for region, rmask in (("atm", pl.col("x").abs() <= X_BAND), ("headline", pl.lit(True))):
            sub = d.filter((pl.col("tau") > 0) & rmask)
            per: dict[str, Any] = {}
            for name, lo, hi in TAU_BANDS:
                per[name] = {o: _mae(sub.filter(_band_mask(lo, hi)), o) for o in OUTPUTS}
            for name, m in nu_bins:
                per[name] = {o: _mae(sub.filter(m), o) for o in OUTPUTS}
            arm_out[region] = per
        out[arm] = arm_out
    return out


def _atm_time_value(stage: str) -> dict[str, Any]:
    """Model vs label time value at x = 0 (u - payoff = u at x = 0), headline grid, tau > 0.

    ``x0_tau_gt_0p05`` is the 3,891 accepted x = 0 rows with tau > 0.05 (256 vectors); it is NOT
    B03's "41 rows", a smaller set used for that task's c_b diagnostic. ``median_per_vector``
    takes each vector's mean over its x = 0 rows first, then the median over vectors, as B05M
    asks; ``mean_rows`` is the row mean. The headline grid has no row with 0 < |x| <= 0.01, so a
    near-ATM band would equal x = 0 and is not reported separately.
    """
    out: dict[str, Any] = {}
    for arm in ARMS:
        d = _rows(arm, stage, "headline").filter(
            (pl.col("st_u") == "accepted") & (pl.col("tau") > 0)
        )
        d = d.with_columns((pl.col("p_u") - pl.col("pay")).alias("m_tv"))
        d = d.with_columns((pl.col("ref_u") - pl.col("pay")).alias("l_tv"))
        res: dict[str, Any] = {}
        for name, m in (
            ("x0_tau_gt_0p05", (pl.col("x") == 0) & (pl.col("tau") > 0.05)),
            ("x0_all_tau", pl.col("x") == 0),
            ("x0_tau_lt_0p05", (pl.col("x") == 0) & (pl.col("tau") < 0.05)),
        ):
            s = d.filter(m)
            if s.height == 0:
                res[name] = {"rows": 0}
                continue
            pv = s.group_by("vector").agg(pl.col("m_tv").mean(), pl.col("l_tv").mean())
            res[name] = {
                "rows": s.height,
                "vectors": pv.height,
                "mean_rows_model": float(s["m_tv"].mean()),  # type: ignore[arg-type]
                "mean_rows_label": float(s["l_tv"].mean()),  # type: ignore[arg-type]
                "median_rows_model": float(s["m_tv"].median()),  # type: ignore[arg-type]
                "median_rows_label": float(s["l_tv"].median()),  # type: ignore[arg-type]
                "median_per_vector_model": float(pv["m_tv"].median()),  # type: ignore[arg-type]
                "median_per_vector_label": float(pv["l_tv"].median()),  # type: ignore[arg-type]
                "mean_abs_err": float((s["m_tv"] - s["l_tv"]).abs().mean()),  # type: ignore[arg-type]
                "median_ratio_model_over_label": float((s["m_tv"] / s["l_tv"]).median()),  # type: ignore[arg-type]
            }
        out[arm] = res
    return out


def _wings(stage: str) -> dict[str, Any]:
    """Price error in the far wings: x <= -1.5 (label ~ 0) and x >= 1.5, per arm."""
    out: dict[str, Any] = {}
    for arm in ARMS:
        d = _rows(arm, stage, "headline").filter(pl.col("st_u") == "accepted")
        arm_out: dict[str, Any] = {}
        for name, m in (("x_le_-1.5", pl.col("x") <= -1.5), ("x_ge_1.5", pl.col("x") >= 1.5)):
            s = d.filter(m)
            e = (s["p_u"] - s["ref_u"]).abs()
            big = s.filter(e > 0.01)
            worst = s.filter(e == e.max())
            arm_out[name] = {
                "rows": s.height,
                "mae": float(e.mean()),  # type: ignore[arg-type]
                "max": float(e.max()),  # type: ignore[arg-type]
                "bias": float((s["p_u"] - s["ref_u"]).mean()),  # type: ignore[arg-type]
                "rows_err_gt_0p01": big.height,
                "vectors_err_gt_0p01": big["vector"].n_unique() if big.height else 0,
                "worst_point_id": worst["point_id"][0],
            }
        out[arm] = arm_out
    return out


def _pairing(stage: str) -> dict[str, Any]:
    """Headline rows matched by key: fraction where arm A's |error| is below arm B's, per output."""
    frames = {a: _rows(a, stage, "headline") for a in ARMS}
    base = frames["ctl"]
    for a, f in frames.items():
        if f.height != base.height or not (f["point_id"] == base["point_id"]).all():
            raise RuntimeError(f"{a} headline rows do not match ctl by key")
    out: dict[str, Any] = {"rows_matched": base.height}
    regions = _masks()
    for challenger in ("a010", "a030", "bs", "ctl"):
        for versus in ("ctl", "eq10"):
            if challenger == versus or (challenger == "ctl" and versus == "ctl"):
                continue
            key = f"{challenger}_vs_{versus}"
            res: dict[str, Any] = {}
            for rname, rmask in regions.items():
                per: dict[str, Any] = {}
                variants = [(o, o, pl.lit(True)) for o in OUTPUTS]
                variants.append(("delta_excl_x0", "delta", pl.col("x") != 0))
                for label, o, extra in variants:
                    j = pl.DataFrame(
                        {
                            "point_id": base["point_id"],
                            "x": base["x"],
                            "nu": base["nu"],
                            "tau": base["tau"],
                            "st": base[f"st_{o}"],
                            "ref": base[f"ref_{o}"],
                            "a": frames[challenger][f"p_{o}"],
                            "b": frames[versus][f"p_{o}"],
                        }
                    ).filter((pl.col("st") == "accepted") & rmask & extra)
                    ea, eb = (j["a"] - j["ref"]).abs(), (j["b"] - j["ref"]).abs()
                    n = j.height
                    per[label] = {
                        "rows": n,
                        "frac_challenger_smaller": float((ea < eb).sum() / n) if n else None,
                        "median_abs_err_challenger": _opt(ea.median()) if n else None,
                        "median_abs_err_versus": _opt(eb.median()) if n else None,
                    }
                res[rname] = per
            out[key] = res
    return out


def _bounds(stage: str, grid: str) -> dict[str, Any]:
    """Count rows violating the bounds, per arm and tau band (tau = 0 reported as its own band).

    ``lower_spec``: u < max(e^x - 1, 0) (B05M's wording, undiscounted). ``lower_disc``: u <
    max(e^x - e^{-r tau}, 0), the scorecard's own ``price_violations`` lower bound (stricter, since
    e^{-r tau} < 1). ``upper``: u > e^x. ``neg_kgamma``: model KGamma < 0 (smooth rows only, as the
    scorecard counts). ``neg_price``: u < 0. Each is counted at any violation and beyond 1e-3
    (``count_1e-3``): the smooth bases are expected to cross by tiny amounts. Rows are all rows of
    the grid.
    """
    out: dict[str, Any] = {}
    bands = (("tau=0", pl.col("tau") == 0), *[(n, _band_mask(lo, hi)) for n, lo, hi in TAU_BANDS])
    for arm in ARMS:
        d = _rows(arm, stage, grid).filter(pl.col("p_u").is_finite())
        d = d.with_columns(
            pl.col("x").exp().alias("up"),
            (pl.col("x").exp() - (-pl.col("r") * pl.col("tau")).exp())
            .clip(lower_bound=0.0)
            .alias("lo_disc"),
            (pl.col("x").exp() - 1).clip(lower_bound=0.0).alias("lo_spec"),
        )
        smooth = (pl.col("tau") > 0) | (pl.col("x") != 0)
        tests = {
            "lower_spec": pl.col("lo_spec") - pl.col("p_u"),
            "lower_disc": pl.col("lo_disc") - pl.col("p_u"),
            "upper": pl.col("p_u") - pl.col("up"),
            "neg_price": -pl.col("p_u"),
        }
        arm_out: dict[str, Any] = {}
        for bname, bmask in (("all", pl.lit(True)), *bands):
            s = d.filter(bmask)
            res: dict[str, Any] = {"rows": s.height}
            for tname, amount in tests.items():
                v = s.select(amount.alias("a"))["a"]
                res[tname] = {
                    "count": int((v > 0).sum()),
                    "count_1e-3": int((v > 1e-3).sum()),
                    "max_amount": float(v.max()) if s.height else None,  # type: ignore[arg-type]
                }
            g = s.filter(smooth & pl.col("p_k_gamma").is_finite())
            res["neg_kgamma"] = {
                "rows": g.height,
                "count": int((g["p_k_gamma"] < 0).sum()),
                "min": float(g["p_k_gamma"].min()) if g.height else None,  # type: ignore[arg-type]
            }
            for t in ("lower_spec", "lower_disc", "upper", "neg_price"):
                res[t]["frac"] = res[t]["count"] / s.height if s.height else None
            res["neg_kgamma"]["frac"] = res["neg_kgamma"]["count"] / g.height if g.height else None
            arm_out[bname] = res
        out[arm] = arm_out
    return out


BARE_CONFIGS = {
    "a010": ("smooth_payoff", 0.10),
    "a030": ("smooth_payoff", 0.30),
    "bs": ("black_scholes", None),
}


def _bare_greeks(arm: str, d: pl.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """u, Delta and K*Gamma of the UNTRAINED base (head = 0) on the rows of ``d``.

    Delta = exp(-x) u_x and K*Gamma = exp(-2x) (u_xx - u_x) by autograd, the same maps the
    evaluator uses. For the kinked payoff base (eq10 and ctl, whose bare base is the same) u is
    the payoff, Delta is the step (0.5 at x = 0, the Q-A03 midpoint) and K*Gamma is 0 away
    from x = 0. This is the "what does the base alone already do" control (B05M review).
    """
    from deep_svm.model import DeepONet, DeepONetConfig

    x_np = d["x"].to_numpy()
    if arm in ("eq10", "ctl"):
        u = np.where(x_np > 0, np.expm1(x_np), 0.0)
        delta = np.where(x_np > 0, 1.0, np.where(x_np < 0, 0.0, 0.5))
        return u, delta, np.zeros_like(u)
    base, eps = BARE_CONFIGS[arm]
    model = DeepONet(DeepONetConfig(base=base, epsilon=eps))
    x = torch.tensor(x_np, dtype=torch.float64, requires_grad=True)
    nu = torch.tensor(d["nu"].to_numpy(), dtype=torch.float64)
    tau = torch.tensor(d["tau"].to_numpy(), dtype=torch.float64)
    branch = torch.zeros(len(x), 5, dtype=torch.float64)
    branch[:, 4] = torch.tensor(d["r"].to_numpy(), dtype=torch.float64)
    u = model.base_value(branch, torch.stack([x, nu, tau], -1))
    (ux,) = torch.autograd.grad(u.sum(), x, create_graph=True)
    (uxx,) = torch.autograd.grad(ux.sum(), x)
    xd = x.detach()
    return (
        u.detach().numpy(),
        (torch.exp(-xd) * ux.detach()).numpy(),
        (torch.exp(-2 * xd) * (uxx - ux.detach())).numpy(),
    )


def _bare_base() -> dict[str, Any]:
    """Bare-base control (final, headline grid): does training beat the base it started from?

    Per arm and per slice: MAE of the untrained base (head = 0) and of the trained model for
    price, Delta and KGamma against the same accepted labels; the time value at x = 0; the
    fraction of rows where the trained model's absolute error is smaller than the base's; and
    the base's own bound breaches. eq10 and ctl share the payoff base. ``zero_kgamma_mae`` is the
    KGamma MAE of the predictor KGamma = 0, the null reference for KGamma.
    """
    out: dict[str, Any] = {}
    for arm in ARMS:
        d = _rows(arm, "final", "headline")
        bu, bd, bg = _bare_greeks(arm, d)
        x = d["x"].to_numpy()
        tau = d["tau"].to_numpy()
        nu = d["nu"].to_numpy()
        r = d["r"].to_numpy()
        pos = tau > 0
        atm = pos & (np.abs(x) <= X_BAND)
        masks = {
            "headline": pos,
            "atm": atm,
            "wings": pos & ~atm,
            "low_variance": pos & (nu <= 0.04),
            "high_variance": pos & (nu >= 0.30),
            "x_le_-1.5": pos & (x <= -1.5),
            "x_ge_1.5": pos & (x >= 1.5),
        }
        base = {"u": bu, "delta": bd, "k_gamma": bg}
        res: dict[str, Any] = {"mae": {}, "frac_trained_beats_base": {}}
        for o in OUTPUTS:
            ref = d[f"ref_{o}"].to_numpy()
            ok = d[f"st_{o}"].to_numpy() == "accepted"
            pred = d[f"p_{o}"].to_numpy()
            res["mae"][o] = {}
            for name, m in masks.items():
                mm = m & ok
                if not mm.any():
                    continue
                res["mae"][o][name] = {
                    "rows": int(mm.sum()),
                    "base": float(np.abs(base[o][mm] - ref[mm]).mean()),
                    "trained": float(np.abs(pred[mm] - ref[mm]).mean()),
                }
                if o == "k_gamma":
                    res["mae"][o][name]["zero_predictor"] = float(np.abs(ref[mm]).mean())
            for name in ("headline", "atm"):
                mm = masks[name] & ok
                res["frac_trained_beats_base"].setdefault(o, {})[name] = float(
                    (np.abs(pred[mm] - ref[mm]) < np.abs(base[o][mm] - ref[mm])).mean()
                )
        ok_u = d["st_u"].to_numpy() == "accepted"
        m0 = (x == 0) & (tau > 0.05) & ok_u
        ref_u = d["ref_u"].to_numpy()
        res["x0_time_value_tau_gt_0p05"] = {
            "rows": int(m0.sum()),
            "label_mean": float(ref_u[m0].mean()),
            "base_mean": float(bu[m0].mean()),
            "trained_mean": float(d["p_u"].to_numpy()[m0].mean()),
            "base_median_ratio_to_label": float(np.median(bu[m0] / ref_u[m0])),
        }
        spec = np.maximum(np.expm1(x), 0.0)
        disc = np.maximum(np.exp(x) - np.exp(-r * tau), 0.0)
        res["base_bounds"] = {
            "lower_spec": int((spec - bu > 0).sum()),
            "lower_spec_1e-3": int((spec - bu > 1e-3).sum()),
            "lower_disc": int((disc - bu > 0).sum()),
            "lower_disc_1e-3": int((disc - bu > 1e-3).sum()),
            "upper": int((bu - np.exp(x) > 0).sum()),
            "negative_price": int((bu < 0).sum()),
            "negative_price_1e-3": int((bu < -1e-3).sum()),
        }
        if arm not in ("eq10", "ctl"):  # the payoff base has no Delta at x = 0 to compare
            dd = _rows(arm, "final", "dense_strike").filter(pl.col("x").abs() <= X_BAND + 1e-12)
            _, dbd, _ = _bare_greeks(arm, dd)
            okd = dd["st_delta"].to_numpy() == "accepted"
            refd = dd["ref_delta"].to_numpy()
            eb = np.abs(dbd - refd)
            et = np.abs(dd["p_delta"].to_numpy() - refd)
            at0 = okd & (dd["x"].to_numpy() == 0)
            res["dense_delta_abs_x_le_0p05"] = {
                "median_e_x0_base": float(np.median(eb[at0])),
                "median_e_x0_trained": float(np.median(et[at0])),
                "median_e_band_base": float(np.median(eb[okd])),
                "median_e_band_trained": float(np.median(et[okd])),
                "frac_trained_beats_base": float((et[okd] < eb[okd]).mean()),
            }
        out[arm] = res
    return out


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    return float(np.corrcoef(ra, rb)[0, 1])


def _quantiles(v: np.ndarray) -> dict[str, float | None]:
    if v.size == 0:
        return {k: None for k in ("p10", "p25", "p50", "p75", "p90", "p99", "max")}
    q = np.quantile(v, [0.1, 0.25, 0.5, 0.75, 0.9, 0.99])
    return {
        "p10": float(q[0]), "p25": float(q[1]), "p50": float(q[2]), "p75": float(q[3]),
        "p90": float(q[4]), "p99": float(q[5]), "max": float(v.max()),
    }  # fmt: skip


def dense_strike_contamination(frame: pl.DataFrame) -> dict[str, Any]:
    """Delta error near the strike on the dense-strike grid (Q-A03), one curve per vector-state.

    Same definitions as B03 (``scripts/probe_pilot_eval.py``): e(x) = |model Delta - label Delta|
    over |x| <= 0.05 on accepted labels; w is the smallest w with e(x) < 0.05 for all
    w < |x| <= 0.05 (">0.05" when a point at |x| = 0.05 already fails); the label's own Delta
    transition has width sqrt(nu tau). Only fully labelled curves are classified.
    """
    sub = frame.filter(pl.col("x").abs() <= X_BAND + 1e-12).with_columns(
        pl.col("point_id").str.replace(r"-x\d+$", "").alias("curve"),
        pl.when(pl.col("st_delta") == "accepted")
        .then((pl.col("p_delta") - pl.col("ref_delta")).abs())
        .otherwise(None)
        .alias("e"),
    )
    sub = sub.sort(["curve", "x"])
    n_curves = sub["curve"].n_unique()
    n_pts = sub.height // n_curves
    if n_curves * n_pts != sub.height:
        raise RuntimeError("dense-strike curves do not all have the same number of points")
    xs = sub["x"].to_numpy().reshape(n_curves, n_pts)
    if not np.allclose(xs, xs[0]):
        raise RuntimeError("dense-strike curves do not share one x grid")
    grid = xs[0]
    err = sub["e"].fill_null(float("nan")).to_numpy().reshape(n_curves, n_pts)
    scale = np.sqrt(
        sub["nu"].to_numpy().reshape(n_curves, n_pts)[:, 0]
        * sub["tau"].to_numpy().reshape(n_curves, n_pts)[:, 0]
    )
    absx = np.abs(grid)
    i0 = int(np.argmin(absx))
    fail = np.nan_to_num(err, nan=0.0) >= E_THRESHOLD
    outer = absx >= X_BAND - 1e-12
    gt = (absx > 0) & fail
    w = np.where(gt.any(axis=1), np.where(gt, absx, 0.0).max(axis=1), 0.0)
    complete = ~np.isnan(err).any(axis=1)
    exceeds = fail[:, outer].any(axis=1) & complete
    finite = ~exceeds & complete
    wv = w[finite]
    nearest = float(np.unique(absx[absx > 0]).min())
    pos_n = int(np.argmin(np.abs(grid - nearest)))
    neg_n = int(np.argmin(np.abs(grid + nearest)))
    median_e = np.nanmedian(err, axis=0)
    edges = [0.0, 1e-3, 1e-2, 0.1, 0.3, 1.0, 3.0, 10.0, math.inf]
    rel = absx[None, :] / scale[:, None]
    binned = []
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        m = (absx[None, :] > 0) & (rel > lo) & (rel <= hi) & ~np.isnan(err)
        vals = err[m]
        binned.append(
            {
                "rel_x_lo": lo,
                "rel_x_hi": hi if math.isfinite(hi) else None,
                "points": int(vals.size),
                "median_e": float(np.median(vals)) if vals.size else None,
                "frac_e_ge_0p05": float((vals >= E_THRESHOLD).mean()) if vals.size else None,
            }
        )
    near = (absx > 0) & (absx <= 0.01)
    return {
        "curves": n_curves,
        "points_per_curve": n_pts,
        "curves_with_missing_label_points": int((~complete).sum()),
        "x_grid_nearest_nonzero_abs": nearest,
        "median_e_at_x0": float(median_e[i0]),
        "median_e_at_plus_nearest": float(median_e[pos_n]),
        "median_e_at_minus_nearest": float(median_e[neg_n]),
        "median_e_over_0_lt_absx_le_0p01": float(np.nanmedian(err[:, near])),
        "median_e_at_absx_0p05": float(np.nanmedian(err[:, np.abs(absx - X_BAND) < 1e-9])),
        "frac_curves_e_x0_ge_0p05": float((err[:, i0] >= E_THRESHOLD).mean()),
        "frac_curves_e_plus_nearest_ge_0p05": float((err[:, pos_n] >= E_THRESHOLD).mean()),
        "frac_curves_e_minus_nearest_ge_0p05": float((err[:, neg_n] >= E_THRESHOLD).mean()),
        "w": {
            "curves_with_finite_w": int(finite.sum()),
            "curves_w_greater_than_0p05": int(exceeds.sum()),
            "complete_curves": int(complete.sum()),
            "frac_greater_than_0p05": float(exceeds.sum() / complete.sum()),
            "frac_w_equal_0": float((wv == 0).mean()) if wv.size else None,
            "quantiles_finite": _quantiles(wv),
            "quantiles_finite_positive": _quantiles(wv[wv > 0]),
        },
        "sqrt_nu_tau": _quantiles(scale),
        "w_over_sqrt_nu_tau": {
            "quantiles_finite": _quantiles(wv / scale[finite]),
            "spearman_w_vs_sqrt_nu_tau": (
                _spearman(wv, scale[finite]) if wv.size > 2 and np.ptp(wv) > 0 else None
            ),
        },
        "median_e_by_rel_x": binned,
    }


def _jump_summary() -> dict[str, Any]:
    out: dict[str, Any] = {
        "tolerance": "A03 mean-value tolerance 2*eps*1.05*max|S'|+1e-12 (max_ratio <= 1 passes)",
        "target": (
            "run.py jump-check uses target 1 for the kinked bases (eq10, payoff_signed) and "
            "target 0 for the smooth bases; max_err is max|J - target| over 5 seeds of random "
            "branch/trunk rows (not the validation set)"
        ),
    }
    b03 = _read_json(B03_EVIDENCE)["a1_jump"]
    out["eq10_final_from_B03"] = b03["B_final"]
    out["eq10_adam_end_from_B03"] = b03["B_adam_end"]
    for arm in V2_ARMS:
        for stage in STAGES:
            j = _read_json(EVAL / "jump" / f"{arm}_{stage}.json")
            by_eps = {
                f"{e:.0e}": {
                    "max_err_vs_target": max(j["max_err"][s][i] for s in j["max_err"]),
                    "max_ratio_to_tolerance": max(j["max_ratio"][s][i] for s in j["max_ratio"]),
                }
                for i, e in enumerate(j["epsilons"])
            }
            out[f"{arm}_{stage}"] = {
                "target": 1.0 if arm == "ctl" else 0.0,
                "max_err_vs_target": max(v["max_err_vs_target"] for v in by_eps.values()),
                "max_ratio_to_tolerance": max(v["max_ratio_to_tolerance"] for v in by_eps.values()),
                "max_smooth_slope": max(j["max_slope"].values()),
                "all_within_tolerance": j["all_within_tolerance"],
                "by_eps": by_eps,
            }
    return out


def _training_record() -> dict[str, Any]:
    out: dict[str, Any] = {}
    for arm in V2_ARMS:
        d = EVAL / "pilot" / arm
        hist = _read_json(d / "history.json")
        summ = _read_json(d / "summary.json")
        segs = hist["lbfgs_segments"]
        losses = [s["loss_at_segment_start"] for s in segs] + [summ["phases"]["final"]["total"]]
        rel = [1.0 - b / a for a, b in zip(losses[:-1], losses[1:], strict=True)]
        its = np.arange(len(losses)) * 50.0
        slope = float(np.polyfit(its[-5:], np.log(np.array(losses)[-5:]), 1)[0])
        out[arm] = {
            "config_sha256": summ["config_sha256"],
            "phases_whole_pool": {k: summ["phases"][k] for k in ("initial", "adam_end", "final")},
            "val_residual_at_segment_heads": [s["val_residual"] for s in segs],
            "lbfgs_loss_at_iteration": {str(int(i)): v for i, v in zip(its, losses, strict=True)},
            "lbfgs_rel_drop_per_segment": rel,
            "still_falling_at_500": bool(rel[-1] > 0),
            "last5_segments_efold_iterations": (-1.0 / slope) if slope < 0 else None,
            "last5_segments_rel_drop_per_segment": 1.0 - math.exp(slope * 50.0),
            "segments_without_loss_decrease": summ["lbfgs"]["segments_without_loss_decrease"],
            "closures": summ["counters"]["lbfgs_closures"],
            "elapsed_h": summ["wall"]["elapsed_s"] / 3600,
            "rar_events": [
                {
                    k: e[k]
                    for k in (
                        "step",
                        "acceptance",
                        "candidate_abs_e_mean",
                        "candidate_abs_e_max",
                        "selected_abs_e_mean",
                        "changed_rows",
                    )
                }  # fmt: skip
                for e in hist["rar_events"]
            ],
            "rar_selected_rows": _read_json(d / "rar_selected.json"),
        }
    return out


def _eq10_training_from_b03() -> dict[str, Any]:
    t = _read_json(B03_EVIDENCE)["training_record"]["B"]
    return {
        "phases_whole_pool": t["phases_whole_pool"],
        "lbfgs_loss_at_iteration": t["lbfgs_loss_at_iteration"],
        "lbfgs_rel_drop_per_segment": t["lbfgs_rel_drop_per_segment"],
        "still_falling_at_500": t["still_falling_at_500"],
        "rar_events": [
            {k: e[k] for k in ("step", "candidate_abs_e_mean", "selected_abs_e_mean")}
            for e in t["rar_events"]
        ],
    }


def cmd_summarize() -> None:
    cards: dict[str, Any] = {}
    for arm in V2_ARMS:
        for stage in STAGES:
            for grid in GRIDS:
                path = EVAL / arm / stage / grid / f"scorecard_{grid}.json"
                cards[f"{arm}/{stage}/{grid}"] = _compact_card(
                    _read_json(path), headline_only=grid == "dense_strike"
                )
    dense = {}
    for arm in ARMS:
        for stage in STAGES:
            dense[f"{arm}/{stage}"] = dense_strike_contamination(_rows(arm, stage, "dense_strike"))
    evidence = {
        "label": LABEL,
        "bases": BASE_NAME,
        "eq10_arm_note": (
            "Eq. 10 scorecards are in B03_evidence.json (B/...); this file recomputes only its "
            "per-row predictions from the same checkpoints and checks them against B03."
        ),
        "eq10_rows_vs_b03_scorecards": _check_eq10_rows_against_b03(),
        "scorecards": cards,
        "a1_jump": _jump_summary(),
        "dense_strike_contamination": dense,
        "atm_time_value": {s: _atm_time_value(s) for s in STAGES},
        "breakdown_tau_nu": {"final": _breakdown("final")},
        "wings": {s: _wings(s) for s in STAGES},
        "bare_base": _bare_base(),
        "paired_rows_headline": {"final": _pairing("final")},
        "bounds": {
            f"{s}/{g}": _bounds(s, g)
            for s in STAGES
            for g in GRIDS
            if (s, g) != ("adam_end", "dense_strike")
        },
        "training_record": _training_record(),
        "training_record_eq10_from_B03": _eq10_training_from_b03(),
    }
    _write_json(EVIDENCE, evidence, compact=True)
    print(f"wrote {EVIDENCE.relative_to(ROOT)} ({EVIDENCE.stat().st_size / 1024:.0f} KB)")


# ----------------------------------------------------------------------------------- tables


def _g(v: float | None, fmt: str = ".3e") -> str:
    return "n/a" if v is None else format(v, fmt)


def _md(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines) + "\n"


def _card(ev: dict[str, Any], b03: dict[str, Any], arm: str, stage: str, grid: str) -> Any:
    return b03[f"B/{stage}/{grid}"] if arm == "eq10" else ev["scorecards"][f"{arm}/{stage}/{grid}"]


def _ratio(a: float | None, b: float | None) -> str:
    return "n/a" if a is None or not b else f"{a / b:.3f}"


def _score_tables(ev: dict[str, Any], b03: dict[str, Any]) -> None:
    for stage in STAGES:
        print(f"### Five-arm scorecard, PILOT, {stage}, headline grid (MAE, ratios)\n")
        for o in OUTPUTS:
            rows = []
            names = [*TABLE_SLICES, *[f"{s}_excl_x0" for s in TABLE_SLICES]]
            for sl in names:
                if sl.endswith("_excl_x0") and o != "delta":
                    continue
                vals = {}
                for arm in ARMS:
                    s = _card(ev, b03, arm, stage, "headline")["slices"].get(sl, {}).get(o)
                    vals[arm] = s
                if vals["eq10"] is None:
                    continue
                if vals["eq10"]["requested"] == 0:
                    rows.append([sl, "0 requested (empty slice, kept visible)"] + [""] * 7)
                    continue
                m = {a: (v["mae"] if v else None) for a, v in vals.items()}
                if all(v is None for v in m.values()):
                    rows.append([sl, "0 eligible"] + [""] * 7)
                    continue
                rows.append(
                    [sl, f"{vals['eq10']['eligible']}/{vals['eq10']['requested']}"]
                    + [_g(m[a], ".3e") for a in ARMS]
                    + [" / ".join(_ratio(m[a], m["ctl"]) for a in ("a010", "a030", "bs"))]
                    + [" / ".join(_ratio(m[a], m["eq10"]) for a in ("ctl", "a010", "a030", "bs"))]
                )
            print(f"**{o} MAE**\n")
            print(
                _md(
                    ["slice", "elig/req", *ARMS, "a010/a030/bs vs ctl", "ctl/a010/a030/bs vs Eq10"],
                    rows,
                )
            )
        print(f"#### Other metrics (RMSE, p95, max), {stage}, headline grid\n")
        for o in OUTPUTS:
            rows = []
            for sl in ("headline", "atm", "wings", "low_variance", "high_variance"):
                for met in ("rmse", "p95", "max"):
                    vals = [
                        (_card(ev, b03, a, stage, "headline")["slices"][sl][o] or {}).get(met)
                        for a in ARMS
                    ]
                    rows.append([sl, met, *[_g(v) for v in vals]])
            print(f"**{o}**\n")
            print(_md(["slice", "metric", *ARMS], rows))
        print(f"#### Gamma shape and kink rows, {stage}, headline grid\n")
        rows = []
        for arm in ARMS:
            c = _card(ev, b03, arm, stage, "headline")
            sh = c["shape"]
            rows.append(
                [
                    arm,
                    str(sh["negative_gamma_count"]),
                    _g(sh["negative_gamma_frequency"], ".4f"),
                    _g(sh["max_negative_k_gamma"], ".3g"),
                    str(sh["price_violations"]),
                    str(sh["delta_violations"]),
                    str(sh["nonconvex_segments"]),
                    str(sh["decreasing_segments"]),
                ]
            )
        print(
            _md(
                [
                    "arm",
                    "neg Gamma count",
                    "neg Gamma freq",
                    "max neg K*Gamma",
                    "price_violations (scorecard)",
                    "delta_violations",
                    "nonconvex",
                    "decreasing",
                ],
                rows,
            )
        )
    print("### Dense-strike grid scorecards (headline slice and atm), PILOT, final\n")
    rows = []
    for sl in ("headline", "atm", "atm_excl_x0"):
        for o in ("u", "delta", "k_gamma"):
            vals = [
                (_card(ev, b03, a, "final", "dense_strike")["slices"].get(sl, {}).get(o) or {}).get(
                    "mae"
                )
                for a in ARMS
            ]
            if all(v is None for v in vals):
                continue
            rows.append([sl, o, *[_g(v) for v in vals]])
    print(_md(["slice", "output", *ARMS], rows))


def _atm_tables(ev: dict[str, Any]) -> None:
    for stage in STAGES:
        print(f"### Time value at x = 0, PILOT, {stage} (model vs label)\n")
        for pop in ("x0_tau_gt_0p05", "x0_all_tau"):
            rows = []
            for arm in ARMS:
                r = ev["atm_time_value"][stage][arm][pop]
                rows.append(
                    [
                        arm,
                        str(r["rows"]),
                        str(r["vectors"]),
                        _g(r["mean_rows_label"], ".4f"),
                        _g(r["mean_rows_model"], ".4f"),
                        _g(r["median_per_vector_label"], ".4f"),
                        _g(r["median_per_vector_model"], ".4f"),
                        _g(r["median_rows_model"], ".4f"),
                        _g(r["median_ratio_model_over_label"], ".3f"),
                        _g(r["mean_abs_err"], ".4f"),
                    ]
                )
            print(f"population `{pop}`\n")
            print(
                _md(
                    [
                        "arm",
                        "rows",
                        "vectors",
                        "label mean",
                        "model mean",
                        "label med/vec",
                        "model med/vec",
                        "model median rows",
                        "median model/label",
                        "mean abs err",
                    ],
                    rows,
                )
            )
    for stage in ("final",):
        bd = ev["breakdown_tau_nu"][stage]
        print(f"### Breakdown, PILOT, {stage}: nu tercile cuts {bd['nu_tercile_cuts']}\n")
        for region in ("atm", "headline"):
            for o in OUTPUTS:
                keys = list(bd["eq10"][region].keys())
                rows = []
                for k in keys:
                    cells = []
                    for a in ARMS:
                        m = bd[a][region][k][o]
                        cells.append(f"{_g(m['mae'], '.3e')} ({m['rows']})")
                    rows.append([k, *cells])
                print(f"**{region}, {o} MAE (rows)**\n")
                print(_md(["band", *ARMS], rows))
        for region in ("atm",):
            rows = []
            for k in bd["eq10"][region]:
                rows.append([k] + [_g(bd[a][region][k]["u"]["bias"], "+.3e") for a in ARMS])
            print("**atm, signed price bias (model - label)**\n")
            print(_md(["band", *ARMS], rows))
    for stage in STAGES:
        print(f"### Far wings, PILOT, {stage}\n")
        rows = []
        for arm in ARMS:
            for side in ("x_le_-1.5", "x_ge_1.5"):
                w = ev["wings"][stage][arm][side]
                rows.append(
                    [
                        arm,
                        side,
                        str(w["rows"]),
                        _g(w["mae"]),
                        _g(w["max"]),
                        _g(w["bias"], "+.3e"),
                        str(w["rows_err_gt_0p01"]),
                        str(w["vectors_err_gt_0p01"]),
                        w["worst_point_id"],
                    ]
                )
        print(
            _md(
                ["arm", "side", "rows", "MAE", "max", "bias", "rows err>0.01", "vectors", "worst"],
                rows,
            )
        )


def _other_tables(ev: dict[str, Any]) -> None:
    print(
        "### Paired rows, headline, final: fraction of rows where the challenger error is smaller\n"
    )
    pr = ev["paired_rows_headline"]["final"]
    for key, res in pr.items():
        if key == "rows_matched":
            continue
        rows = []
        for region in ("headline", "atm", "wings", "low_variance", "high_variance"):
            rows.append(
                [region]
                + [
                    f"{_g(res[region][o]['frac_challenger_smaller'], '.3f')} "
                    f"({res[region][o]['rows']})"
                    for o in (*OUTPUTS, "delta_excl_x0")
                ]
            )
        print(f"**{key}**\n")
        print(_md(["region", *OUTPUTS, "delta_excl_x0"], rows))
    print("### A1 jump on trained weights\n")
    rows = []
    for key, v in ev["a1_jump"].items():
        if key in ("tolerance", "target") or key.startswith("eq10"):
            continue
        rows.append(
            [
                key,
                f"{v['target']:g}",
                _g(v["by_eps"]["1e-02"]["max_err_vs_target"]),
                _g(v["by_eps"]["1e-07"]["max_err_vs_target"]),
                _g(v["max_ratio_to_tolerance"], ".3f"),
                _g(v["max_smooth_slope"], ".3g"),
                str(v["all_within_tolerance"]),
            ]
        )
    for key in ("eq10_adam_end_from_B03", "eq10_final_from_B03"):
        v = ev["a1_jump"][key]
        rows.append(
            [
                key,
                "1",
                _g(v["by_eps"]["1e-02"]["max_abs_J_minus_1"]),
                _g(v["by_eps"]["1e-07"]["max_abs_J_minus_1"]),
                _g(v["max_ratio_to_tolerance"], ".3f"),
                _g(v["max_smooth_slope"], ".3g"),
                str(v["all_within_tolerance"]),
            ]
        )
    print(
        _md(
            [
                "checkpoint",
                "target",
                "max|J-target| eps 1e-2",
                "eps 1e-7",
                "max ratio",
                "max|S'|",
                "within",
            ],
            rows,
        )
    )
    print("### Dense strike near the strike\n")
    rows = []
    for key, v in ev["dense_strike_contamination"].items():
        w = v["w"]
        rows.append(
            [
                key,
                _g(v["median_e_at_x0"], ".4f"),
                _g(v["median_e_at_minus_nearest"], ".4f"),
                _g(v["median_e_at_plus_nearest"], ".4f"),
                _g(v["median_e_over_0_lt_absx_le_0p01"], ".4f"),
                _g(v["median_e_at_absx_0p05"], ".4f"),
                _g(v["frac_curves_e_x0_ge_0p05"], ".3f"),
                f"{w['curves_w_greater_than_0p05']}/{w['complete_curves']}",
                str(w["curves_with_finite_w"]),
                _g(w["quantiles_finite"]["p50"], ".4f"),
                _g(w["quantiles_finite"]["p90"], ".4f"),
                _g(v["sqrt_nu_tau"]["p50"], ".3f"),
            ]
        )
    print(
        _md(
            [
                "arm/stage",
                "med e(0)",
                "med e(-1e-7)",
                "med e(+1e-7)",
                "med e(0<|x|<=.01)",
                "med e(|x|=.05)",
                "frac e(0)>=.05",
                "w>0.05 curves",
                "finite w",
                "w p50",
                "w p90",
                "med sqrt(nu tau)",
            ],
            rows,
        )
    )
    print("median e by |x|/sqrt(nu tau), final\n")
    rows = []
    first = ev["dense_strike_contamination"]["eq10/final"]["median_e_by_rel_x"]
    for i, b in enumerate(first):
        if not b["points"]:
            continue
        rows.append(
            [f"{b['rel_x_lo']:g}-{_g(b['rel_x_hi'], 'g')}"]
            + [
                f"{_g(_bin(ev, a, i)['median_e'], '.3f')} / "
                f"{_g(_bin(ev, a, i)['frac_e_ge_0p05'], '.2f')}"
                for a in ARMS
            ]
        )
    print(_md(["|x|/sqrt(nu tau)", *[f"{a} med e / frac>=.05" for a in ARMS]], rows))


def _bin(ev: dict[str, Any], arm: str, i: int) -> dict[str, Any]:
    return ev["dense_strike_contamination"][arm + "/final"]["median_e_by_rel_x"][i]


def _bounds_tables(ev: dict[str, Any]) -> None:
    for key, per_arm in ev["bounds"].items():
        stage, grid = key.split("/")
        if stage != "final":
            continue
        print(f"### Bounds, PILOT, final, {grid} grid: count (fraction) by tau band\n")
        for test in ("lower_spec", "lower_disc", "upper", "neg_price", "neg_kgamma"):
            rows = []
            for band in ("all", "tau=0", *[n for n, _, _ in TAU_BANDS]):
                cells = []
                for a in ARMS:
                    r = per_arm[a][band]
                    t = r[test]
                    extra = f" >1e-3: {t['count_1e-3']}" if "count_1e-3" in t else ""
                    cells.append(
                        f"{t['count']}/{r['rows'] if test != 'neg_kgamma' else t['rows']}"
                        f" ({_g(t['frac'], '.4f')}){extra}"
                    )
                rows.append([band, *cells])
            print(f"**{test}**\n")
            print(_md(["band", *ARMS], rows))
        rows = []
        for a in ARMS:
            r = per_arm[a]["all"]
            rows.append(
                [a]
                + [_g(r[t]["max_amount"], ".3e") for t in ("lower_spec", "lower_disc", "upper")]
                + [_g(r["neg_kgamma"]["min"], ".3g")]
            )
        print(
            _md(
                [
                    "arm",
                    "max lower_spec breach",
                    "max lower_disc breach",
                    "max upper breach",
                    "min KGamma",
                ],
                rows,
            )
        )
    print("### Bounds at adam_end (counts, all rows)\n")
    for g in ("headline",):
        rows = []
        for a in ARMS:
            r = ev["bounds"][f"adam_end/{g}"][a]["all"]
            rows.append(
                [
                    a,
                    *[str(r[t]["count"]) for t in ("lower_spec", "lower_disc", "upper")],
                    str(r["neg_kgamma"]["count"]),
                ]
            )
        print(f"{g}\n")
        print(_md(["arm", "lower_spec", "lower_disc", "upper", "neg KGamma"], rows))


def _training_tables(ev: dict[str, Any], b03: dict[str, Any]) -> None:
    tr = ev["training_record"]
    tr["eq10"] = ev["training_record_eq10_from_B03"]
    print("### Loss components (whole pool except initial)\n")
    rows = []
    for arm in ARMS:
        for ph, v in tr[arm]["phases_whole_pool"].items():
            if isinstance(v, dict):
                rows.append(
                    [arm, ph]
                    + [
                        _g(v.get(k), ".3e")
                        for k in ("total", "interior", "boundary", "atm", "val_residual")
                    ]
                )
    print(_md(["arm", "phase", "total", "interior", "boundary", "ATM", "val residual"], rows))
    print("### L-BFGS loss at each segment head (iteration)\n")
    its = [str(i) for i in range(0, 501, 50)]
    rows = [[a, *[_g(tr[a]["lbfgs_loss_at_iteration"][i], ".3e") for i in its]] for a in ARMS]
    print(_md(["arm", *its], rows))
    rows = [[a, *[_g(x, ".3f") for x in tr[a]["lbfgs_rel_drop_per_segment"]]] for a in ARMS]
    print("relative drop per 50-iteration segment\n\n" + _md(["arm", *its[1:]], rows))
    for a in V2_ARMS:
        t = tr[a]
        print(
            f"{a}: still falling at 500 = {t['still_falling_at_500']}; last-5-segment e-fold = "
            f"{_g(t['last5_segments_efold_iterations'], '.0f')} iterations, "
            f"{_g(t['last5_segments_rel_drop_per_segment'], '.3f')} per 50 iterations; "
            f"closures {t['closures']}; segments without decrease "
            f"{t['segments_without_loss_decrease']}; elapsed {t['elapsed_h']:.2f} h\n"
        )
    print("### Validation residual at L-BFGS segment heads\n")
    rows = [[a, *[_g(x, ".2e") for x in tr[a]["val_residual_at_segment_heads"]]] for a in V2_ARMS]
    print(_md(["arm", *its[:-1]], rows))
    print("### RAR events: selected rows against the pool before the event\n")
    for a in V2_ARMS:
        rows = []
        for e, s in zip(tr[a]["rar_events"], tr[a]["rar_selected_rows"], strict=True):
            sel, pool = s["selected"], s["pool_before"]
            rows.append(
                [
                    str(e["step"]),
                    _g(e["candidate_abs_e_mean"], ".2e"),
                    _g(e["selected_abs_e_mean"], ".2e"),
                    str(s["changed_rows"]),
                    _g(sel["mean_abs_x"], ".3f"),
                    _g(pool["mean_abs_x"], ".3f"),
                    _g(sel["frac_abs_x_le_0p05"], ".3f"),
                    _g(pool["frac_abs_x_le_0p05"], ".3f"),
                    _g(sel["mean_tau"], ".3f"),
                    _g(pool["mean_tau"], ".3f"),
                    _g(sel["frac_tau_lt_0p01"], ".3f"),
                    _g(pool["frac_tau_lt_0p01"], ".3f"),
                    _g(sel["mean_nu"], ".3f"),
                    _g(pool["mean_nu"], ".3f"),
                ]
            )
        print(
            f"{a}\n\n"
            + _md(
                [
                    "step",
                    "cand |e|",
                    "sel |e|",
                    "rows",
                    "sel |x|",
                    "pool |x|",
                    "sel f(|x|<=.05)",
                    "pool f",
                    "sel tau",
                    "pool tau",
                    "sel f(tau<.01)",
                    "pool f",
                    "sel nu",
                    "pool nu",
                ],
                rows,
            )
        )
    print("### Eq. 10 (B03) RAR candidate vs selected |e|, for reference\n")
    print(
        _md(
            ["step", "cand |e|", "sel |e|"],
            [
                [
                    str(e["step"]),
                    _g(e["candidate_abs_e_mean"], ".2e"),
                    _g(e["selected_abs_e_mean"], ".2e"),
                ]
                for e in tr["eq10"]["rar_events"]
            ],
        )
    )


def _bare_tables(ev: dict[str, Any]) -> None:
    bb = ev["bare_base"]
    print("### Bare base (head = 0) against the trained model, final, headline grid (MAE)\n")
    for o in OUTPUTS:
        rows = []
        for sl in ("headline", "atm", "wings", "low_variance", "high_variance", "x_le_-1.5"):
            cells = []
            for a in ARMS:
                m = bb[a]["mae"][o].get(sl)
                if m is None:
                    cells.append("n/a")
                    continue
                zero = f", zero {_g(m['zero_predictor'], '.3e')}" if "zero_predictor" in m else ""
                cells.append(f"{_g(m['base'])} -> {_g(m['trained'])}{zero}")
            rows.append([sl, *cells])
        print(f"**{o}: base -> trained** (eq10 and ctl share the payoff base)\n")
        print(_md(["slice", *ARMS], rows))
    rows = []
    for a in ARMS:
        t = bb[a]["x0_time_value_tau_gt_0p05"]
        rows.append(
            [a, _g(t["label_mean"], ".4f"), _g(t["base_mean"], ".4f"),
             _g(t["trained_mean"], ".4f"), _g(t["base_median_ratio_to_label"], ".3f")]
        )  # fmt: skip
    print("**time value at x = 0 (tau > 0.05)**\n")
    print(_md(["arm", "label", "base", "trained", "base median/label"], rows))
    rows = []
    for a in ARMS:
        f = bb[a]["frac_trained_beats_base"]
        rows.append([a] + [_g(f[o][s], ".3f") for o in OUTPUTS for s in ("headline", "atm")])
    print("**fraction of rows where trained beats its own base**\n")
    print(_md(["arm", *[f"{o} {s}" for o in OUTPUTS for s in ("headline", "atm")]], rows))
    rows = [[a, *[str(v) for v in bb[a]["base_bounds"].values()]] for a in ARMS]
    print("**bare-base bound breaches (headline rows)**\n")
    print(_md(["arm", *bb["bs"]["base_bounds"].keys()], rows))


def cmd_tables() -> None:
    ev = _read_json(EVIDENCE)
    b03 = _read_json(B03_EVIDENCE)["scorecards"]
    print(f"## {ev['label']}\n")
    print(
        "Eq. 10 rows vs B03 scorecards: all agree =",
        ev["eq10_rows_vs_b03_scorecards"]["all_agree"],
        "\n",
    )
    _score_tables(ev, b03)
    _atm_tables(ev)
    _other_tables(ev)
    _bounds_tables(ev)
    _bare_tables(ev)
    _training_tables(ev, b03)


# -------------------------------------------------------------------------------- entry


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("stage", choices=("collect", "evals", "jumps", "rows", "summarize", "tables"))
    p.add_argument("--v2-dir", type=Path, help="b04m_pilot directory (read-only; ctl/ a010/ ...)")
    p.add_argument(
        "--eq10-dir", type=Path, help="data/b01_pilot/B of the main checkout (read-only)"
    )
    p.add_argument("--force", action="store_true", help="recompute outputs that already exist")
    args = p.parse_args()
    if args.stage in ("collect", "evals", "jumps", "rows") and args.v2_dir is None:
        p.error(f"{args.stage} needs --v2-dir")
    if args.stage in ("evals", "jumps", "rows") and args.eq10_dir is None:
        p.error(f"{args.stage} needs --eq10-dir")
    if args.stage == "collect":
        cmd_collect(args.v2_dir)
    elif args.stage == "evals":
        cmd_evals(args.v2_dir, args.eq10_dir, args.force)
    elif args.stage == "jumps":
        cmd_jumps(args.v2_dir, args.eq10_dir, args.force)
    elif args.stage == "rows":
        cmd_rows(args.v2_dir, args.eq10_dir, args.force)
    elif args.stage == "summarize":
        cmd_summarize()
    else:
        cmd_tables()


if __name__ == "__main__":
    main()

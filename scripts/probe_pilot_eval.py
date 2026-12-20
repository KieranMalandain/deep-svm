"""B03: evaluate the Mac pilot (seed 17, R and B, L-BFGS cut at 500 of 5,000) as PILOT evidence.

Everything this script reports is a PILOT measurement: CPU, float64, one seed, L-BFGS cut at 500
iterations. It is not the Phase B baseline and it cannot rank the two warps. It never opens
``sealed_inputs`` and it never writes into the pilot directory (checkpoints are read by path).

Stages (each resumable, raw outputs under ``data/b03_eval/``, which is gitignored):

    collect    copy history/summary/train.log, read the adam_end timing and the RAR pool changes
    evals      8 scorecards ({R,B} x {adam_end,final} x {headline,dense_strike}, --figure on final)
               plus the 2 regeneration scorecards (final, headline) into ``regen/``
    jumps      A1 unit-Delta jump (``run.py jump-check``) on adam_end and final, R and B
    rows       per-row predictions and labels (parquet, local only) for the paired and
               dense-strike analyses
    residual   the model's own PDE residual e = u_tau - N[u] on the headline validation rows
               (autodiff, x != 0) by region, next to the intrinsic payoff alone (u = payoff)
    summarize  build ``docs/campaigns/2026-12-phase-b/results/B03_evidence.json`` from the above
    tables     print the markdown tables used in the write-up from that JSON

Reproduce (from the worktree root, 8 threads, about 10 minutes in total)::

    PILOT=/path/to/data/b01_pilot
    for s in collect evals jumps rows residual; do
        uv run python scripts/probe_pilot_eval.py $s --pilot-dir $PILOT
    done
    uv run python scripts/probe_pilot_eval.py summarize
    uv run python scripts/probe_pilot_eval.py tables

Why per-row predictions are recomputed here rather than read from the scorecard: ``run.py eval``
writes slice summaries only, and the paired R-vs-B comparison (fraction of rows where B's error
is smaller) and the dense-strike contamination width both need rows. ``predict`` is the same
function ``run.py eval`` calls, so the rows agree with the scorecards.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import torch

ROOT = Path(__file__).resolve().parents[1]
EVAL = ROOT / "data/b03_eval"
EVIDENCE = ROOT / "docs/campaigns/2026-12-phase-b/results/B03_evidence.json"
RUNS = ("R", "B")
STAGES = ("adam_end", "final")
GRIDS = ("headline", "dense_strike")
OUTPUTS = ("u", "delta", "k_gamma")
METRICS = ("mae", "rmse", "p95", "max")
JUMP_TOLERANCE_NOTE = "A03 mean-value tolerance 2*eps*1.05*max|S'| + 1e-12 (max_ratio <= 1 passes)"
E_THRESHOLD = 0.05
X_BAND = 0.05
RAR_STEPS = tuple(range(500, 10001, 500))
LABEL = "PILOT (CPU, float64, seed 17, L-BFGS truncated at 500 of 5,000): not the Phase B baseline"


def _ckpt(pilot: Path, run: str, stage: str) -> Path:
    return pilot / run / f"ckpt_{stage}.pt"


def _write_json(path: Path, obj: Any, *, compact: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = (
        json.dumps(obj, sort_keys=True, allow_nan=False, separators=(",", ":"))
        if compact
        else json.dumps(obj, indent=1, sort_keys=True, allow_nan=False)
    )
    path.write_text(text + "\n", encoding="utf-8")


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


# ------------------------------------------------------------------------------- collect


def cmd_collect(pilot: Path) -> None:
    """Copy the small pilot records locally and extract what only the checkpoints hold."""
    for run in RUNS:
        dest = EVAL / "pilot" / run
        dest.mkdir(parents=True, exist_ok=True)
        for name in ("history.json", "summary.json", "train.log"):
            shutil.copyfile(pilot / run / name, dest / name)
        meta = torch.load(_ckpt(pilot, run, "adam_end"), map_location="cpu", weights_only=False)
        _write_json(
            dest / "adam_end_meta.json",
            {
                "elapsed_s": meta["elapsed_s"],
                "timings": meta["timings"],
                "counters": meta["counters"],
                "adam_step": meta["adam_step"],
            },
        )
        events = []
        for step in RAR_STEPS:
            pools = {}
            for tag in ("before", "after"):
                path = pilot / run / f"ckpt_rar_{tag}_{step:06d}.pt"
                payload = torch.load(path, map_location="cpu", weights_only=False)
                pools[tag] = payload["pools"]["interior"]
            events.append(_rar_selection(step, pools["before"], pools["after"]))
        _write_json(dest / "rar_selected.json", events)
        print(f"collected {run}: {len(events)} RAR events")


def _rar_selection(step: int, before: dict[str, Any], after: dict[str, Any]) -> dict[str, Any]:
    """x and tau of the rows an event replaced, against the whole pool before the event.

    Trunk columns are (x, nu, tau). A row counts as selected when its trunk or branch differs
    between the ``before`` and ``after`` snapshots (the trainer records ``changed_rows``).
    """
    changed = ((before["trunk"] != after["trunk"]).any(dim=1)) | (
        (before["branch"] != after["branch"]).any(dim=1)
    )
    sel = after["trunk"][changed]
    pool = before["trunk"]

    def stats(t: torch.Tensor) -> dict[str, float]:
        ax = t[:, 0].abs()
        return {
            "mean_abs_x": float(ax.mean()),
            "median_abs_x": float(ax.median()),
            "frac_abs_x_le_0p05": float((ax <= X_BAND).double().mean()),
            "frac_abs_x_ge_1": float((ax >= 1.0).double().mean()),
            "mean_nu": float(t[:, 1].mean()),
            "mean_tau": float(t[:, 2].mean()),
            "median_tau": float(t[:, 2].median()),
            "frac_tau_le_0p05": float((t[:, 2] <= 0.05).double().mean()),
        }

    return {
        "step": step,
        "changed_rows": int(changed.sum()),
        "selected": stats(sel),
        "pool_before": stats(pool),
    }


# --------------------------------------------------------------------------------- evals


def _run_cli(args: list[str]) -> str:
    done = subprocess.run(
        [sys.executable, "run.py", *args], cwd=ROOT, capture_output=True, text=True, check=False
    )
    if done.returncode != 0:
        raise RuntimeError(f"run.py {' '.join(args)} failed ({done.returncode}):\n{done.stderr}")
    return done.stdout


def cmd_evals(pilot: Path, force: bool) -> None:
    for run in RUNS:
        for stage in STAGES:
            for grid in GRIDS:
                out = EVAL / run / stage / grid
                if (out / f"scorecard_{grid}.json").exists() and not force:
                    continue
                args = ["eval", "--checkpoint", str(_ckpt(pilot, run, stage)), "--grid", grid]
                args += ["--out", str(out)]
                if stage == "final":
                    args.append("--figure")
                _run_cli(args)
                print(f"eval {run} {stage} {grid} done")
    for run in RUNS:  # Gate B condition 1: regenerate the final headline scorecards again
        out = EVAL / "regen" / run / "final" / "headline"
        if (out / "scorecard_headline.json").exists() and not force:
            continue
        args = ["eval", "--checkpoint", str(_ckpt(pilot, run, "final")), "--grid", "headline"]
        _run_cli([*args, "--out", str(out)])
        print(f"regen {run} final headline done")


def cmd_jumps(pilot: Path, force: bool) -> None:
    for run in RUNS:
        for stage in STAGES:
            path = EVAL / "jump" / f"{run}_{stage}.json"
            if path.exists() and not force:
                continue
            text = _run_cli(["jump-check", "--checkpoint", str(_ckpt(pilot, run, stage))])
            _write_json(path, json.loads(text[text.index("{") :]))
            print(f"jump-check {run} {stage} done")


# ---------------------------------------------------------------------------------- rows


def cmd_rows(pilot: Path, force: bool) -> None:
    """Per-row model outputs joined to the accepted labels, one parquet per run/stage/grid."""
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
    for run in RUNS:
        for stage in STAGES:
            model, _ = model_from_checkpoint(_ckpt(pilot, run, stage))
            for grid in GRIDS:
                path = EVAL / "rows" / f"{run}_{stage}_{grid}.parquet"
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
                    "suite_hash", "point_id", "x", "nu", "tau",
                    *[pl.col(o).alias(f"p_{o}") for o in OUTPUTS],
                ).join(ref, on=["suite_hash", "point_id"], how="left")  # fmt: skip
                path.parent.mkdir(parents=True, exist_ok=True)
                frame.drop("suite_hash").write_parquet(path)
                print(f"rows {run} {stage} {grid}: {frame.height}")


def cmd_residual(pilot: Path, force: bool) -> None:
    """RMS PDE residual on headline validation rows, by |x| band, for the trained models.

    Why: a model whose ATM price is far from the label can still have a small residual if the
    loss cannot see the error (the strike singularity of the payoff is not in the a.e.
    residual). ``intrinsic`` is u = payoff alone, which has e = -r for x > 0 and 0 for x < 0.
    Rows with x = 0 or tau = 0 are skipped (the residual is taken pointwise).
    """
    from deep_svm.config import label_config
    from deep_svm.frozen import load_validation
    from deep_svm.model import payoff
    from deep_svm.pde import residual
    from deep_svm.train.evaluate import model_from_checkpoint

    path = EVAL / "residual.json"
    if path.exists() and not force:
        return
    run_cfg = label_config()
    suite = load_validation(run_cfg.target.store, run_cfg.target.manifest)
    q = suite.headline.queries(range(0, suite.headline.points.shape[0]))
    q = q.filter((pl.col("x") != 0) & (pl.col("tau") > 0))
    branch = torch.as_tensor(
        q.select("kappa", "theta", "sigma", "rho", "r").to_numpy(), dtype=torch.float64
    )
    trunk = torch.as_tensor(q.select("x", "nu", "tau").to_numpy(), dtype=torch.float64)
    ax = trunk[:, 0].abs()
    bands = {
        "all": ax >= 0,
        "abs_x_le_0p05": ax <= X_BAND,
        "abs_x_0p05_to_0p5": (ax > X_BAND) & (ax <= 0.5),
        "abs_x_gt_0p5": ax > 0.5,
    }

    def rms_by_band(fn: Any) -> dict[str, float]:
        e = torch.cat(
            [
                residual(fn, branch[i : i + 4096], trunk[i : i + 4096], create_graph=False).detach()
                for i in range(0, branch.shape[0], 4096)
            ]
        )
        return {name: float(e[m].pow(2).mean().sqrt()) for name, m in bands.items()}

    out: dict[str, Any] = {
        "rows": q.height,
        "rms_e_intrinsic_payoff_only": rms_by_band(lambda b, t: payoff(t[..., 0])),
    }
    for run in RUNS:
        for stage in STAGES:
            model, _ = model_from_checkpoint(_ckpt(pilot, run, stage))
            out[f"rms_e_{run}_{stage}"] = rms_by_band(model)
    _write_json(path, out)
    print("residual:", {k: v["abs_x_le_0p05"] for k, v in out.items() if isinstance(v, dict)})


# ------------------------------------------------------------------------------ summarize


def _compact_card(card: dict[str, Any]) -> dict[str, Any]:
    slices: dict[str, Any] = {}
    for row in card["slices"]:
        entry = {k: row[k] for k in ("requested", "eligible", "scored", "failed", "unresolved")}
        entry.update({m: row[m] for m in METRICS})
        entry["max_point_id"] = row["max_point_id"]
        slices.setdefault(row["slice"], {})[row["output"]] = entry
    keep = (
        "negative_gamma_count", "negative_gamma_frequency", "max_negative_gamma",
        "max_negative_k_gamma", "min_gamma", "min_k_gamma", "price_violations",
        "delta_violations", "decreasing_segments", "spot_segments", "nonconvex_segments",
        "convexity_checks", "finite_prices", "finite_deltas", "finite_gammas",
    )  # fmt: skip
    return {
        "rows": card["rows"],
        "vectors": card["vectors"],
        "slices": slices,
        "shape": {k: card["shape"][k] for k in keep},
        "kink_rows": card["kink_rows"],
    }


def _worst(a: tuple[float, str], b: tuple[float, str]) -> tuple[float, str]:
    return a if a[0] >= b[0] else b


def _numeric_diff(a: Any, b: Any, path: str = "") -> tuple[float, str]:
    """Largest absolute difference between two JSON trees and where it is (inf if shapes differ)."""
    worst = (0.0, "")
    if isinstance(a, dict) and isinstance(b, dict):
        if a.keys() != b.keys():
            return math.inf, path + " (keys)"
        for k in a:
            worst = _worst(worst, _numeric_diff(a[k], b[k], f"{path}/{k}"))
        return worst
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return math.inf, path + " (length)"
        for i, (u, v) in enumerate(zip(a, b, strict=True)):
            worst = _worst(worst, _numeric_diff(u, v, f"{path}[{i}]"))
        return worst
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
        return abs(float(a) - float(b)), path
    return (0.0, path) if a == b else (math.inf, path + " (value)")


def _regeneration() -> dict[str, Any]:
    """Gate B condition 1: the second `eval` of each final headline checkpoint equals the first.

    Wall-clock ``seconds`` and the figure path are not results and are excluded; everything
    else (every slice, shape field, kink split, hashes, checkpoint path) is compared as JSON.
    """
    out: dict[str, Any] = {}
    for run in RUNS:
        first = _read_json(EVAL / run / "final/headline/scorecard_headline.json")
        second = _read_json(EVAL / "regen" / run / "final/headline/scorecard_headline.json")
        for card in (first, second):
            card.pop("seconds", None)
            card.pop("figure", None)
        diff, where = _numeric_diff(first, second)
        out[run] = {
            "identical": first == second,
            "largest_abs_difference": diff,
            "where": where,
            "compared": "scorecard JSON minus 'seconds' and 'figure'",
            "same_machine_only": "no cross-platform comparison is made or implied",
        }
    return out


def _jump_summary() -> dict[str, Any]:
    out: dict[str, Any] = {"tolerance": JUMP_TOLERANCE_NOTE}
    for run in RUNS:
        for stage in STAGES:
            j = _read_json(EVAL / "jump" / f"{run}_{stage}.json")
            by_eps = {
                f"{e:.0e}": {
                    "max_abs_J_minus_1": max(j["max_err"][s][i] for s in j["max_err"]),
                    "max_ratio_to_tolerance": max(j["max_ratio"][s][i] for s in j["max_ratio"]),
                }
                for i, e in enumerate(j["epsilons"])
            }
            out[f"{run}_{stage}"] = {
                "max_abs_J_minus_1": max(v["max_abs_J_minus_1"] for v in by_eps.values()),
                "max_ratio_to_tolerance": max(v["max_ratio_to_tolerance"] for v in by_eps.values()),
                "max_smooth_slope": max(j["max_slope"].values()),
                "all_within_tolerance": j["all_within_tolerance"],
                "by_eps": by_eps,
            }
    return out


def _ratio(num: float | None, den: float | None) -> float | None:
    return None if num is None or den in (None, 0) else num / den


def _paired_scorecards(cards: dict[str, Any]) -> dict[str, Any]:
    """B/R per slice, output and metric, per stage and grid (the values are in ``scorecards``)."""
    out: dict[str, Any] = {}
    for stage in STAGES:
        for grid in GRIDS:
            r = cards[f"R/{stage}/{grid}"]["slices"]
            b = cards[f"B/{stage}/{grid}"]["slices"]
            table: dict[str, Any] = {}
            for name in r:
                for output, rr in r[name].items():
                    bb = b[name][output]
                    table.setdefault(name, {})[output] = {m: _ratio(bb[m], rr[m]) for m in METRICS}
            out[f"{stage}/{grid}"] = table
    return out


def _slice_masks() -> dict[str, pl.Expr]:
    pos = pl.col("tau") > 0
    atm = pl.col("x").abs() <= X_BAND
    return {
        "all_rows": pl.lit(True),
        "atm": pos & atm,
        "wings": pos & ~atm,
        "low_variance": pos & (pl.col("nu") <= 0.04),
        "high_variance": pos & (pl.col("nu") >= 0.30),
    }


def _row_pairing(stage: str) -> dict[str, Any]:
    """Headline rows matched by point_id: how often is B's absolute error smaller than R's."""
    r = pl.read_parquet(EVAL / "rows" / f"R_{stage}_headline.parquet")
    b = pl.read_parquet(EVAL / "rows" / f"B_{stage}_headline.parquet")
    joined = r.join(b, on="point_id", suffix="_B")
    if joined.height != r.height or joined.height != b.height:
        raise RuntimeError("R and B headline rows do not match by key")
    joined = joined.with_columns(pl.col("point_id").str.extract(r"-(v\d+)-s", 1).alias("vector"))
    out: dict[str, Any] = {"rows_matched": joined.height}
    for sname, mask in _slice_masks().items():
        per_out: dict[str, Any] = {}
        variants = [(o, o, pl.lit(True)) for o in OUTPUTS]
        variants.append(("delta_excl_x0", "delta", pl.col("x") != 0))
        for label, o, extra in variants:
            sub = joined.filter((pl.col(f"st_{o}") == "accepted") & mask & extra).with_columns(
                (pl.col(f"p_{o}") - pl.col(f"ref_{o}")).abs().alias("eR"),
                (pl.col(f"p_{o}_B") - pl.col(f"ref_{o}_B")).abs().alias("eB"),
            )
            n = sub.height
            vec = sub.group_by("vector").agg(pl.col("eR").mean(), pl.col("eB").mean())
            per_out[label] = {
                "rows": n,
                "frac_B_smaller": (int((sub["eB"] < sub["eR"]).sum()) / n) if n else None,
                "frac_ties": (int((sub["eB"] == sub["eR"]).sum()) / n) if n else None,
                "median_abs_err_R": _opt(sub["eR"].median()),
                "median_abs_err_B": _opt(sub["eB"].median()),
                "vectors": vec.height,
                "frac_vectors_B_mean_smaller": (
                    int((vec["eB"] < vec["eR"]).sum()) / vec.height if vec.height else None
                ),
            }
        out[sname] = per_out
    return out


def _opt(v: Any) -> float | None:
    return None if v is None else float(v)


def _u_error_by_abs_x(stage: str) -> dict[str, Any]:
    """Price error and the model's recovered time value by |x| band, headline grid, per run.

    time value = u - max(exp(x) - 1, 0). ``ref_tv`` is the label's, ``model_tv`` the model's.
    """
    edges = [0.0, 0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.01]
    out: dict[str, Any] = {}
    for run in RUNS:
        d = pl.read_parquet(EVAL / "rows" / f"{run}_{stage}_headline.parquet")
        d = d.filter((pl.col("st_u") == "accepted") & (pl.col("tau") > 0)).with_columns(
            pl.col("x").abs().alias("ax"),
            pl.when(pl.col("x") > 0).then(pl.col("x").exp() - 1).otherwise(0.0).alias("pay"),
        )
        rows = []
        for lo, hi in zip(edges[:-1], edges[1:], strict=True):
            m = d.filter(((pl.col("ax") > lo) | (lo == 0.0)) & (pl.col("ax") <= hi))
            rows.append(
                {
                    "abs_x_lo": lo,
                    "abs_x_hi": hi,
                    "rows": m.height,
                    "mae_u": float((m["p_u"] - m["ref_u"]).abs().mean()),  # type: ignore[arg-type]
                    "ref_tv_mean": float((m["ref_u"] - m["pay"]).mean()),  # type: ignore[arg-type]
                    "model_tv_mean": float((m["p_u"] - m["pay"]).mean()),  # type: ignore[arg-type]
                }
            )
        out[run] = rows
    return out


def _deep_left_wing() -> dict[str, Any]:
    """Price error at x <= -1.5 (label and boundary target are about 0): MAE is not the max."""
    out: dict[str, Any] = {}
    for run in RUNS:
        for stage in STAGES:
            d = pl.read_parquet(EVAL / "rows" / f"{run}_{stage}_headline.parquet")
            d = d.filter((pl.col("st_u") == "accepted") & (pl.col("x") <= -1.5))
            e = (d["p_u"] - d["ref_u"]).abs()
            big = d.filter(e > 0.01)
            worst = d.filter(e == e.max())
            out[f"{run}/{stage}"] = {
                "rows": d.height,
                "mae": float(e.mean()),  # type: ignore[arg-type]
                "max": float(e.max()),  # type: ignore[arg-type]
                "rows_err_gt_0p01": big.height,
                "vectors_with_err_gt_0p01": int(
                    big["point_id"].str.extract(r"-(v\d+)-s", 1).n_unique() if big.height else 0
                ),
                "worst_point_id": worst["point_id"][0],
            }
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

    A "curve" is one (parameter vector, state) pair: 109 x points. e(x) = |model Delta - label
    Delta| over |x| <= 0.05 on accepted labels. w is the smallest w with e(x) < 0.05 for all
    w < |x| <= 0.05 (">0.05" when some point at |x| = 0.05 already fails). The label's own
    Delta transition has width sqrt(nu * tau); nu and tau are the trunk coordinates.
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
    nu = sub["nu"].to_numpy().reshape(n_curves, n_pts)[:, 0]
    tau = sub["tau"].to_numpy().reshape(n_curves, n_pts)[:, 0]
    scale = np.sqrt(nu * tau)
    absx = np.abs(grid)
    i0 = int(np.argmin(absx))
    fail = np.nan_to_num(err, nan=0.0) >= E_THRESHOLD
    outer = absx >= X_BAND - 1e-12
    gt = (absx > 0) & fail
    w = np.where(gt.any(axis=1), np.where(gt, absx, 0.0).max(axis=1), 0.0)
    complete = ~np.isnan(err).any(axis=1)
    # Only fully labelled curves are classified: a NaN is not a pass, so partial curves are
    # reported separately (curves_with_missing_label_points) and never counted either way.
    exceeds = fail[:, outer].any(axis=1) & complete
    finite = ~exceeds & complete
    wv = w[finite]
    ratio = wv / scale[finite]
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
    return {
        "curves": n_curves,
        "points_per_curve": n_pts,
        "curves_with_missing_label_points": int((~complete).sum()),
        "x_grid_nearest_nonzero_abs": nearest,
        "median_e_at_x0": float(median_e[i0]),
        "median_e_at_plus_nearest": float(median_e[pos_n]),
        "median_e_at_minus_nearest": float(median_e[neg_n]),
        "median_e_by_x": {f"{g:.10g}": float(m) for g, m in zip(grid, median_e, strict=True)},
        "frac_curves_e_x0_ge_0p05": float((err[:, i0] >= E_THRESHOLD).mean()),
        "frac_curves_e_plus_nearest_ge_0p05": float((err[:, pos_n] >= E_THRESHOLD).mean()),
        "frac_curves_e_minus_nearest_ge_0p05": float((err[:, neg_n] >= E_THRESHOLD).mean()),
        "w": {
            "curves_with_finite_w": int(finite.sum()),
            "curves_w_greater_than_0p05": int(exceeds.sum()),
            "complete_curves": int(complete.sum()),
            "frac_greater_than_0p05": float(exceeds.sum() / complete.sum()),
            "frac_w_equal_0": float((wv == 0).mean()) if wv.size else None,
            "frac_w_le_nearest": float((wv <= nearest).mean()) if wv.size else None,
            "quantiles_finite": _quantiles(wv),
            "quantiles_finite_positive": _quantiles(wv[wv > 0]),
        },
        "sqrt_nu_tau": _quantiles(scale),
        "w_over_sqrt_nu_tau": {
            "quantiles_finite": _quantiles(ratio),
            "frac_w_le_sqrt_nu_tau": float((ratio <= 1.0).mean()) if ratio.size else None,
            "spearman_w_vs_sqrt_nu_tau": (
                _spearman(wv, scale[finite]) if wv.size > 2 and np.ptp(wv) > 0 else None
            ),
        },
        "median_e_by_rel_x": binned,
    }


def _training_record() -> dict[str, Any]:
    out: dict[str, Any] = {}
    for run in RUNS:
        d = EVAL / "pilot" / run
        hist = _read_json(d / "history.json")
        summ = _read_json(d / "summary.json")
        segs = hist["lbfgs_segments"]
        losses = [s["loss_at_segment_start"] for s in segs] + [summ["phases"]["final"]["total"]]
        drops = [a - b for a, b in zip(losses[:-1], losses[1:], strict=True)]
        rel = [1.0 - b / a for a, b in zip(losses[:-1], losses[1:], strict=True)]
        its = np.arange(len(losses)) * 50.0
        slope = float(np.polyfit(its[-5:], np.log(np.array(losses)[-5:]), 1)[0])
        val = [(a["step"], a["val_residual"]) for a in hist["adam"] if a.get("val_residual")]
        out[run] = {
            "phases_whole_pool": {
                "initial_note": "initial = Adam update 1 (minibatch); adam_end, final = whole pool",
                **{k: summ["phases"][k] for k in ("initial", "adam_end", "final")},
            },
            "val_residual": {
                "first_logged": val[0],
                "at_adam_end": val[-1],
                "at_final": summ["phases"]["final"]["val_residual"],
                "lbfgs_segment_heads": [s["val_residual"] for s in segs],
            },
            "lbfgs_loss_at_iteration": {str(int(i)): v for i, v in zip(its, losses, strict=True)},
            "lbfgs_loss_drop_per_segment": drops,
            "lbfgs_rel_drop_per_segment": rel,
            "still_falling_at_500": bool(drops[-1] > 0),
            "last5_segments_efold_iterations": (-1.0 / slope) if slope < 0 else None,
            "last5_segments_rel_drop_per_segment": 1.0 - math.exp(slope * 50.0),
            "rar_events": [
                {
                    k: e[k]
                    for k in (
                        "step",
                        "acceptance",
                        "candidate_abs_e_mean",
                        "candidate_abs_e_max",
                        "selected_abs_e_mean",
                        "selected_abs_e_min",
                        "changed_rows",
                    )
                }  # fmt: skip
                for e in hist["rar_events"]
            ],
            "rar_selected_rows": _read_json(d / "rar_selected.json"),
            "val_residual_every_500_adam_steps": [v for v in val if v[0] % 500 == 0],
        }
    return out


def _log_times(log: Path) -> dict[str, Any]:
    stamp = re.compile(r"^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d),\d+ (.*)$")
    rows = [m.groups() for line in log.read_text().splitlines() if (m := stamp.match(line))]

    def t(s: str) -> float:
        return datetime.strptime(s, "%Y-%m-%d %H:%M:%S").timestamp()

    first = next(i for i, (_, msg) in enumerate(rows) if msg.startswith("lbfgs iter"))
    ends = [s for s, msg in rows if msg.startswith("lbfgs iter")]
    stamps = [t(rows[first - 1][0]), *[t(s) for s in ends]]
    return {
        "run_start": rows[0][0],
        "last_line_before_lbfgs": rows[first - 1][0],
        "segment_end_times": ends,
        "segment_seconds_from_log": [b - a for a, b in zip(stamps[:-1], stamps[1:], strict=True)],
    }


def _cost() -> dict[str, Any]:
    """Measured Mac cost per phase (see the caveat about load in the result)."""
    measured: dict[str, Any] = {}
    for run in RUNS:
        d = EVAL / "pilot" / run
        hist = _read_json(d / "history.json")
        summ = _read_json(d / "summary.json")
        meta = _read_json(d / "adam_end_meta.json")
        wall = summ["wall"]
        segs = hist["lbfgs_segments"]
        iters = summ["lbfgs"]["iterations"]
        closures = summ["counters"]["lbfgs_closures"]
        n_seg = summ["counters"]["lbfgs_segments"]
        ends = [meta["elapsed_s"], *[s["elapsed_s"] for s in segs]]
        seg_s = [b - a for a, b in zip(ends[:-1], ends[1:], strict=True)]
        per_seg = [s["closures"] for s in segs]
        measured[run] = {
            "iterations": iters,
            "closures": closures,
            "segments": n_seg,
            "closures_per_iteration_all": closures / iters,
            "closures_per_iteration_excl_segment_heads": (closures - n_seg) / iters,
            "closures_per_segment": per_seg,
            "closures_per_iteration_by_segment": [c / 50 for c in per_seg],
            "segment_wall_s": seg_s,
            "s_per_closure_by_segment": [s / c for s, c in zip(seg_s, per_seg, strict=True)],
            "s_per_closure_overall": wall["lbfgs_s"] / closures,
            "s_per_lbfgs_iteration": wall["lbfgs_s"] / iters,
            "s_per_adam_update": wall["adam_s"] / summ["adam_steps"],
            "s_per_rar_event": wall["rar_s"] / summ["counters"]["rar_events"],
            "wall_s": wall,
            "wall_h": {k: v / 3600 for k, v in wall.items()},
            "threads": summ["environment"]["torch_threads"],
            "log": _log_times(d / "train.log"),
        }
    return {
        "measured": measured,
        "load_note": (
            "Both runs trained at the same time on one Mac, 4 threads each; any other load on "
            "the machine was not recorded."
        ),
    }


def _forecast(cost: dict[str, Any]) -> dict[str, Any]:
    """Full 5,000-iteration forecasts. Every number is arithmetic on the measurements above.

    Mac: closures = 5000 x (closures per iteration excluding heads) + 20 heads (250-iteration
    segments in the baselines), at the measured s/closure; Adam, RAR, validation, checkpoint
    and setup are the pilot's own (the Adam stage is identical in the full run).
    Bouchet: INFERENCE. Per-closure seconds from the A04 GPU model (launch term + FLOP term,
    ``docs/findings/smoke_run_2026-12-19.md``), none of it measured on a GPU.
    """
    iters, heads = 5000, 20
    mac: dict[str, Any] = {}
    for run in RUNS:
        m = cost["measured"][run]
        c_ex = m["closures_per_iteration_excl_segment_heads"]
        s_cl = m["s_per_closure_overall"]
        closures = iters * c_ex + heads
        wall = m["wall_s"]
        fixed = sum(wall[k] for k in ("adam_s", "rar_s", "validation_s", "checkpoint_s", "setup_s"))
        lbfgs = closures * s_cl
        by_seg = m["s_per_closure_by_segment"]
        hi_closures = iters * (max(m["closures_per_iteration_by_segment"]) - 1 / 50) + heads
        mac[run] = {
            "closures_per_iteration_excl_heads": c_ex,
            "closures": closures,
            "s_per_closure": s_cl,
            "lbfgs_s": lbfgs,
            "adam_rar_val_ckpt_setup_s": fixed,
            "total_s": fixed + lbfgs,
            "total_h": (fixed + lbfgs) / 3600,
            "arithmetic": (
                f"{iters} x {c_ex:.4f} + {heads} = {closures:.0f} closures; x {s_cl:.2f} s = "
                f"{lbfgs / 3600:.2f} h; plus {fixed / 3600:.2f} h Adam/RAR/validation/setup"
            ),
            "sensitivity_h": {
                "fastest_segment_s_per_closure": (fixed + closures * min(by_seg)) / 3600,
                "slowest_segment_s_per_closure": (fixed + closures * max(by_seg)) / 3600,
                "highest_closures_per_iteration_segment": (fixed + hi_closures * s_cl) / 3600,
                "closures_doubled": (fixed + 2 * closures * s_cl) / 3600,
                "closures_at_old_6p2_per_iteration": (fixed + (iters * 6.2 + heads) * s_cl) / 3600,
            },
        }
    rows_full, flops_row = 208_192, 2.75e6
    ops, launch = 1700, 10e-6
    gpu: dict[str, Any] = {}
    for name, peak in (("A100-class", 9.7e12), ("H100-class", 34e12), ("fp64-throttled", 1.3e12)):
        flop_s = rows_full * flops_row / (0.25 * peak)
        adam_flop_s = 3 * 2048 * flops_row / (0.25 * peak)
        for chunk, chunks in ((2048, 102), (32768, 9)):
            per: dict[str, Any] = {}
            for kernels in (1, 2):
                launch_s = chunks * ops * kernels * launch
                closure_s = launch_s + flop_s
                adam_s = 3 * ops * kernels * launch + adam_flop_s
                total = mac["R"]["closures"] * closure_s + 10_000 * adam_s
                per[f"{kernels}_kernel_per_op"] = {
                    "launch_s": launch_s,
                    "flop_s": flop_s,
                    "s_per_closure": closure_s,
                    "s_per_adam_update": adam_s,
                    "total_h_at_R_pilot_closures": total / 3600,
                    "arithmetic": (
                        f"{chunks} chunks x {ops} ops x {kernels} x 10 us = {launch_s:.2f} s launch"
                        f" + {rows_full} rows x 2.75 MFLOP / (0.25 x {peak / 1e12:.1f} TFLOP/s) = "
                        f"{flop_s:.3f} s -> {closure_s:.2f} s/closure; x "
                        f"{mac['R']['closures']:.0f} closures + 10,000 Adam x {adam_s:.3f} s = "
                        f"{total / 3600:.2f} h"
                    ),
                }
            gpu[f"{name} chunk {chunk}"] = per
    return {
        "mac_cpu": mac,
        "bouchet_gpu_INFERENCE": gpu,
        "gpu_inputs": {
            "rows_per_full_pool_closure": rows_full,
            "flops_per_row_closure": flops_row,
            "ops_per_chunk": ops,
            "launch_s": launch,
            "fp64_efficiency": 0.25,
            "source": "docs/findings/smoke_run_2026-12-19.md (A04); unverified on any GPU",
        },
        "caveat": (
            "The pilot measured closures per iteration only over L-BFGS iterations 0-500. The "
            "per-segment value was flat (see closures_per_iteration_by_segment), but a line "
            "search can need more evaluations as the loss flattens, so iterations 500-5,000 "
            "are an extrapolation."
        ),
    }


def cmd_summarize() -> None:
    cards: dict[str, Any] = {}
    for run in RUNS:
        for stage in STAGES:
            for grid in GRIDS:
                path = EVAL / run / stage / grid / f"scorecard_{grid}.json"
                cards[f"{run}/{stage}/{grid}"] = _compact_card(_read_json(path))
    dense = {}
    for run in RUNS:
        for stage in STAGES:
            frame = pl.read_parquet(EVAL / "rows" / f"{run}_{stage}_dense_strike.parquet")
            dense[f"{run}/{stage}"] = dense_strike_contamination(frame)
    cost = _cost()
    evidence = {
        "label": LABEL,
        "scorecards": cards,
        "paired_scorecards": _paired_scorecards(cards),
        "paired_rows_headline": {s: _row_pairing(s) for s in STAGES},
        "regeneration_final_headline": _regeneration(),
        "a1_jump": _jump_summary(),
        "dense_strike_contamination": dense,
        "u_error_by_abs_x_headline": {s: _u_error_by_abs_x(s) for s in STAGES},
        "deep_left_wing_price_error": _deep_left_wing(),
        "atm_shortfall_vs_c_b": _read_json(EVAL / "cb_diagnostic.json"),
        "pde_residual_at_validation": _read_json(EVAL / "residual.json"),
        "training_record": _training_record(),
        "cost": cost,
        "forecast": _forecast(cost),
    }
    _write_json(EVIDENCE, evidence, compact=True)  # the size budget is about 200 KB
    print(f"wrote {EVIDENCE.relative_to(ROOT)} ({EVIDENCE.stat().st_size / 1024:.0f} KB)")


# ----------------------------------------------------------------------------------- tables

TABLE_SLICES = (
    "headline", "atm", "wings", "short_positive_time", "low_variance", "high_variance",
    "fails_feller", "out_of_box", "expiry",
)  # fmt: skip


def _g(v: float | None, fmt: str = ".3e") -> str:
    return "n/a" if v is None else format(v, fmt)


def _md(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines) + "\n"


def _score_tables(ev: dict[str, Any]) -> None:
    for stage in STAGES:
        for grid in GRIDS:
            print(f"### Scorecard, PILOT, {stage}, {grid} grid (R | B | B/R)\n")
            tab = ev["paired_scorecards"][f"{stage}/{grid}"]
            req = ev["scorecards"][f"R/{stage}/{grid}"]["slices"]
            bsl = ev["scorecards"][f"B/{stage}/{grid}"]["slices"]
            rows: list[list[str]] = []
            empty: list[str] = []
            for name in tab:
                if name.removesuffix("_excl_x0") not in TABLE_SLICES:
                    continue
                if all(req[name][o]["requested"] == 0 for o in req[name]):
                    empty.append(name)
                    continue
                for o, ratio in tab[name].items():
                    rq, bq = req[name][o], bsl[name][o]
                    rows.append(
                        [name, o, f"{rq['eligible']}/{rq['requested']}"]
                        + [f"{_g(rq[m], '.3e')} / {_g(bq[m], '.3e')}" for m in METRICS]
                        + [_g(ratio["mae"], ".3f")]
                    )
            header = ["slice", "output", "eligible/requested"] + [f"{m} R / B" for m in METRICS]
            print(_md([*header, "MAE B/R"], rows))
            print("Empty slices (0 requested rows, kept visible): " + ", ".join(empty) + "\n")


def _other_tables(ev: dict[str, Any]) -> None:
    print("### Gamma shape (headline grid)\n")
    keys = ("negative_gamma_count", "negative_gamma_frequency", "max_negative_k_gamma")
    keys += ("decreasing_segments", "nonconvex_segments", "price_violations", "delta_violations")
    rows = []
    for stage in STAGES:
        for run in RUNS:
            sh = ev["scorecards"][f"{run}/{stage}/headline"]["shape"]
            rows.append([run, stage] + [_g(sh[k], ".4g") for k in keys])
    print(_md(["run", "stage", *keys], rows))
    print("### Regeneration\n")
    print(json.dumps(ev["regeneration_final_headline"], indent=1) + "\n")
    print("### A1 jump\n")
    rows = []
    for key, v in ev["a1_jump"].items():
        if key == "tolerance":
            continue
        e7 = v["by_eps"]["1e-07"]["max_abs_J_minus_1"]
        e2 = v["by_eps"]["1e-02"]["max_abs_J_minus_1"]
        rows.append(
            [
                key,
                _g(v["max_abs_J_minus_1"]),
                _g(e2),
                _g(e7),
                _g(v["max_ratio_to_tolerance"], ".3f"),
                _g(v["max_smooth_slope"]),
                str(v["all_within_tolerance"]),
            ]
        )
    print(
        _md(
            [
                "checkpoint",
                "max abs(J-1)",
                "at eps 1e-2",
                "at eps 1e-7",
                "max ratio",
                "max abs S'",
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
                _g(v["frac_curves_e_x0_ge_0p05"], ".3f"),
                f"{w['curves_w_greater_than_0p05']}/{v['curves']}",
                str(w["curves_with_finite_w"]),
                _g(v["sqrt_nu_tau"]["p50"], ".3f"),
            ]
        )
    print(
        _md(
            [
                "run/stage",
                "median e(0)",
                "median e(-1e-7)",
                "median e(+1e-7)",
                "frac e(0)>=0.05",
                "w > 0.05 (curves)",
                "finite w",
                "median sqrt(nu tau)",
            ],
            rows,
        )
    )
    print("median e by |x|/sqrt(nu tau) (final):\n")
    for key in ("R/final", "B/final"):
        rows = [
            [
                f"{b['rel_x_lo']:g}-{_g(b['rel_x_hi'], 'g')}",
                str(b["points"]),
                _g(b["median_e"], ".3f"),
                _g(b["frac_e_ge_0p05"], ".3f"),
            ]
            for b in ev["dense_strike_contamination"][key]["median_e_by_rel_x"]
            if b["points"]
        ]
        print(key + "\n\n" + _md(["|x|/sqrt(nu tau)", "points", "median e", "frac e>=0.05"], rows))
    print("### Paired rows (headline, final): fraction of rows with B error < R error\n")
    pr = ev["paired_rows_headline"]["final"]
    rows = []
    for sl, per in pr.items():
        if sl == "rows_matched":
            continue
        for o, x in per.items():
            rows.append(
                [
                    sl,
                    o,
                    str(x["rows"]),
                    _g(x["frac_B_smaller"], ".4f"),
                    _g(x["frac_vectors_B_mean_smaller"], ".3f"),
                    _g(x["median_abs_err_R"]),
                    _g(x["median_abs_err_B"]),
                ]
            )
    print(
        _md(
            [
                "slice",
                "output",
                "rows",
                "frac B smaller",
                "frac vectors B smaller",
                "median err R",
                "median err B",
            ],
            rows,
        )
    )
    print("### Price error by |x| (final, headline): label and model time value\n")
    for run in RUNS:
        rows = [
            [
                f"{b['abs_x_lo']:g}-{b['abs_x_hi']:g}",
                str(b["rows"]),
                _g(b["mae_u"], ".4f"),
                _g(b["ref_tv_mean"], ".4f"),
                _g(b["model_tv_mean"], ".4f"),
            ]
            for b in ev["u_error_by_abs_x_headline"]["final"][run]
        ]
        print(
            run
            + "\n\n"
            + _md(["|x|", "rows", "MAE u", "label time value", "model time value"], rows)
        )
    print("### PDE residual RMS at headline rows (x != 0)\n")
    res = ev["pde_residual_at_validation"]
    names = [k for k in res if k.startswith("rms_e_")]
    print(
        _md(
            ["model", "all", "|x|<=0.05", "0.05<|x|<=0.5", "|x|>0.5"],
            [
                [
                    k,
                    *[
                        _g(res[k][b], ".3e")
                        for b in ("all", "abs_x_le_0p05", "abs_x_0p05_to_0p5", "abs_x_gt_0p5")
                    ],
                ]
                for k in names
            ],
        )
    )


def _training_tables(ev: dict[str, Any]) -> None:
    tr = ev["training_record"]
    print("### Loss components (whole pool except initial)\n")
    rows = []
    for run in RUNS:
        for ph, v in tr[run]["phases_whole_pool"].items():
            if isinstance(v, dict):
                rows.append(
                    [run, ph]
                    + [
                        _g(v.get(k), ".3e")
                        for k in ("total", "interior", "boundary", "atm", "val_residual")
                    ]
                )
    print(_md(["run", "phase", "total", "interior", "boundary", "ATM", "val residual"], rows))
    print("### L-BFGS loss at each segment head (iteration)\n")
    its = [str(i) for i in range(0, 501, 50)]
    rows = [[run, *[_g(tr[run]["lbfgs_loss_at_iteration"][i], ".3e") for i in its]] for run in RUNS]
    print(_md(["run", *its], rows))
    rows = [[run, *[_g(x, ".3f") for x in tr[run]["lbfgs_rel_drop_per_segment"]]] for run in RUNS]
    print("relative drop per 50-iteration segment\n\n" + _md(["run", *its[1:]], rows))
    for run in RUNS:
        t = tr[run]
        print(
            f"{run}: still falling at 500 = {t['still_falling_at_500']}; last-5-segment fit "
            f"e-fold = {_g(t['last5_segments_efold_iterations'], '.0f')} iterations, "
            f"{_g(t['last5_segments_rel_drop_per_segment'], '.3f')} per 50 iterations\n"
        )
    print("### RAR events (selected rows)\n")
    for run in RUNS:
        rows = []
        for ev_, sel in zip(tr[run]["rar_events"], tr[run]["rar_selected_rows"], strict=True):
            s_, p_ = sel["selected"], sel["pool_before"]
            rows.append(
                [
                    str(ev_["step"]),
                    _g(ev_["candidate_abs_e_mean"], ".2e"),
                    _g(ev_["selected_abs_e_mean"], ".2e"),
                    str(sel["changed_rows"]),
                    _g(s_["mean_abs_x"], ".3f"),
                    _g(p_["mean_abs_x"], ".3f"),
                    _g(s_["frac_abs_x_le_0p05"], ".3f"),
                    _g(p_["frac_abs_x_le_0p05"], ".3f"),
                    _g(s_["mean_tau"], ".3f"),
                    _g(p_["mean_tau"], ".3f"),
                ]
            )
        print(
            run
            + "\n\n"
            + _md(
                [
                    "step",
                    "cand mean abs e",
                    "selected mean abs e",
                    "rows",
                    "sel mean abs x",
                    "pool mean abs x",
                    "sel frac abs x<=.05",
                    "pool frac",
                    "sel mean tau",
                    "pool mean tau",
                ],
                rows,
            )
        )


def _cost_tables(ev: dict[str, Any]) -> None:
    c = ev["cost"]["measured"]
    print("### Measured cost (both runs concurrent, 4 threads each)\n")
    rows = []
    for run in RUNS:
        m = c[run]
        rows.append(
            [
                run,
                str(m["closures"]),
                _g(m["closures_per_iteration_all"], ".3f"),
                _g(m["closures_per_iteration_excl_segment_heads"], ".3f"),
                _g(m["s_per_closure_overall"], ".2f"),
                _g(m["s_per_lbfgs_iteration"], ".2f"),
                _g(m["s_per_adam_update"], ".4f"),
                _g(m["s_per_rar_event"], ".2f"),
            ]
        )
    print(
        _md(
            [
                "run",
                "closures",
                "closures/iter (all)",
                "closures/iter (excl heads)",
                "s/closure",
                "s/L-BFGS iteration",
                "s/Adam update",
                "s/RAR event",
            ],
            rows,
        )
    )
    rows = []
    for run in RUNS:
        w = c[run]["wall_s"]
        rows.append(
            [run]
            + [
                _g(w[k] / 3600, ".3f")
                for k in (
                    "setup_s",
                    "adam_s",
                    "rar_s",
                    "validation_s",
                    "checkpoint_s",
                    "lbfgs_s",
                    "elapsed_s",
                )
            ]
        )
    print(
        _md(
            [
                "run (hours)",
                "setup",
                "Adam",
                "RAR",
                "validation",
                "checkpoint",
                "L-BFGS",
                "elapsed",
            ],
            rows,
        )
    )
    for run in RUNS:
        m = c[run]
        print(
            f"{run} per segment: closures {m['closures_per_segment']}; s/closure "
            f"{[round(x, 2) for x in m['s_per_closure_by_segment']]}\n"
        )
    f = ev["forecast"]
    print("### Re-forecast, Mac CPU\n")
    for run in RUNS:
        x = f["mac_cpu"][run]
        print(
            f"{run}: {x['arithmetic']} = {_g(x['total_h'], '.1f')} h; sensitivity (h): "
            f"{ {k: round(v, 1) for k, v in x['sensitivity_h'].items()} }\n"
        )
    print("### Re-forecast, Bouchet GPU (INFERENCE)\n")
    rows = []
    for name, per in f["bouchet_gpu_INFERENCE"].items():
        for kk, x in per.items():
            rows.append(
                [
                    name,
                    kk,
                    _g(x["s_per_closure"], ".3f"),
                    _g(x["total_h_at_R_pilot_closures"], ".2f"),
                ]
            )
    print(_md(["GPU class and chunk", "kernels per op", "s/closure", "total h (R closures)"], rows))
    print(
        f["bouchet_gpu_INFERENCE"]["A100-class chunk 2048"]["1_kernel_per_op"]["arithmetic"] + "\n"
    )


def cmd_tables() -> None:
    ev = _read_json(EVIDENCE)
    print(f"## {ev['label']}\n")
    _score_tables(ev)
    _other_tables(ev)
    _training_tables(ev)
    _cost_tables(ev)


# -------------------------------------------------------------------------------- entry


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument(
        "stage", choices=("collect", "evals", "jumps", "rows", "residual", "summarize", "tables")
    )
    p.add_argument("--pilot-dir", type=Path, help="data/b01_pilot (read-only; has R/ and B/)")
    p.add_argument("--force", action="store_true", help="recompute outputs that already exist")
    args = p.parse_args()
    if args.stage in ("collect", "evals", "jumps", "rows", "residual") and args.pilot_dir is None:
        p.error(f"{args.stage} needs --pilot-dir")
    if args.stage == "collect":
        cmd_collect(args.pilot_dir)
    elif args.stage == "evals":
        cmd_evals(args.pilot_dir, args.force)
    elif args.stage == "jumps":
        cmd_jumps(args.pilot_dir, args.force)
    elif args.stage == "rows":
        cmd_rows(args.pilot_dir, args.force)
    elif args.stage == "residual":
        cmd_residual(args.pilot_dir, args.force)
    elif args.stage == "summarize":
        cmd_summarize()
    else:
        cmd_tables()


if __name__ == "__main__":
    main()

"""B05: evaluate the seed-17 production runs (R and B, full recipe, CUDA-trained) on the Mac CPU.

Everything this script reports is PRODUCTION (seed 17, CUDA-trained on a Colab A100 from the pin
``v0.3.0rc3``, evaluated on the Mac CPU in float64): one seed, the full 5,000-iteration L-BFGS.
It is not a ranking of the warps. The checkpoints were produced on another platform, so nothing
here claims bit-equality across platforms; regeneration is checked on this machine only.
It never opens ``sealed_inputs`` and it never writes into the run directory (checkpoints are
read by path). The B03 PILOT numbers it compares against come from ``B03_evidence.json`` and,
for per-row quantities, from the pilot checkpoints read in place (``--pilot-dir``).

Stages (each resumable, raw outputs under ``data/b05_eval/``, which is gitignored):

    collect     copy history/summary/train.log and the session facts, read the adam_end timing and
                the RAR pool changes
    evals       8 scorecards ({R,B} x {adam_end,final} x {headline,dense_strike}, --figure on final)
                plus the 2 regeneration scorecards (final, headline) into ``regen/``
    jumps       A1 unit-Delta jump (``run.py jump-check``) on adam_end and final, R and B
    rows        per-row predictions and labels (parquet, local only), production checkpoints
    pilot-rows  the same for the PILOT final checkpoints (headline), for like-for-like comparison
    extras      c_b at x = 0 (the c_b trap check) and the model on the 99 B02 stress points
    summarize   build ``docs/campaigns/2026-12-phase-b/results/B05_evidence.json``
    tables      print the markdown tables used in the write-up from that JSON

Reproduce (from the worktree root, 8 threads, evaluations one at a time, about 25 minutes)::

    PROD=~/deep-svm-runs/colab/v0.3.0rc3          # baseline_r/ and baseline_b/, read-only
    PILOT=/path/to/main/data/b01_pilot            # R/ and B/, read-only
    for s in collect evals jumps rows; do
        uv run python scripts/probe_production_eval.py $s --prod-dir $PROD
    done
    uv run python scripts/probe_production_eval.py pilot-rows --pilot-dir $PILOT
    uv run python scripts/probe_production_eval.py extras --prod-dir $PROD --pilot-dir $PILOT
    uv run python scripts/probe_production_eval.py summarize
    uv run python scripts/probe_production_eval.py tables

The helpers are duplicated from ``scripts/probe_pilot_eval.py`` (B03) and
``scripts/probe_v2_eval.py`` (B05M) rather than imported: scripts are run directly, never
imported (guide 4.1), and the earlier tasks' outputs must not change. ``predict`` is the
function ``run.py eval`` calls, so the recomputed rows agree with the scorecards (checked in
``summarize``).

Seeds 29 and 43 (B14) use the same stages with ``--seed N``: the run directories are
``baseline_{r,b}_sN``, everything (the evidence JSON included) goes to ``data/b14_eval/sN/`` and
nothing is compared with the pilot, which exists for seed 17 only. ``--only R`` or ``--only B``
limits ``collect``, ``evals``, ``jumps``, ``rows`` and ``regen-figure`` to one run so that the
two can be evaluated at the same time (set ``OMP_NUM_THREADS``; the total stays at 8 or below).
Without ``--seed`` the script does what it did for B05.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import torch

ROOT = Path(__file__).resolve().parents[1]
EVAL = ROOT / "data/b05_eval"
RESULTS = ROOT / "docs/campaigns/2026-12-phase-b/results"
EVIDENCE = RESULTS / "B05_evidence.json"
B03_EVIDENCE = RESULTS / "B03_evidence.json"
RUN_DIR = {"R": "baseline_r", "B": "baseline_b"}
RUNS = ("R", "B")
STAGES = ("adam_end", "final")
GRIDS = ("headline", "dense_strike")
OUTPUTS = ("u", "delta", "k_gamma")
METRICS = ("mae", "rmse", "p95", "max")
JUMP_TOLERANCE_NOTE = "A03 mean-value tolerance 2*eps*1.05*max|S'| + 1e-12 (max_ratio <= 1 passes)"
E_THRESHOLD = 0.05
X_BAND = 0.05
TAU_BANDS = (("tau<0.01", 0.0, 0.01), ("0.01<=tau<0.05", 0.01, 0.05), ("tau>=0.05", 0.05, 99.0))
B02_EVIDENCE = ROOT / "docs/campaigns/2026-12-phase-b/results/B02_evidence.json"
CB_NODES = 16
OFFX_BANDS = (
    (-0.08, 0.0),
    (0.0, 0.1),
    (0.1, 0.3),
    (0.3, 0.7),
    (0.7, 1.2),
    (1.2, 2.01),
    (-2.01, -0.5),
)
NEG_KG_VECTORS = ("v213", "v137", "v167", "v097", "v070")
RAR_STEPS = tuple(range(500, 10001, 500))
SEED = 17
HAS_PILOT = True  # the B03 pilot is seed 17
LABEL = (
    "PRODUCTION (seed 17, CUDA-trained on a Colab A100, Mac-evaluated on CPU float64, "
    "full 5,000-iteration L-BFGS): one seed"
)


def _use_seed(seed: int) -> None:
    """Point every path, name list and label at seed ``seed`` (B14); 17 changes nothing."""
    global SEED, HAS_PILOT, EVAL, EVIDENCE, RUN_DIR, NAMES, STRESS_ORDER, LABEL
    if seed == 17:
        return
    SEED, HAS_PILOT = seed, False
    EVAL = ROOT / f"data/b14_eval/s{seed}"
    EVIDENCE = EVAL / "evidence.json"
    RUN_DIR = {run: f"{name}_s{seed}" for run, name in RUN_DIR.items()}
    NAMES = PROD_NAMES
    STRESS_ORDER = ("R_final", "B_final", "R_adam_end", "B_adam_end")
    LABEL = LABEL.replace("seed 17", f"seed {seed}")


def _ckpt(prod: Path, run: str, stage: str) -> Path:
    return prod / RUN_DIR[run] / f"ckpt_{stage}.pt"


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


def cmd_collect(prod: Path) -> None:
    """Copy the small run records locally and extract what only the checkpoints hold."""
    sess = EVAL / "prod" / "session"
    sess.mkdir(parents=True, exist_ok=True)
    for f in (prod / "_session").iterdir():
        if f.is_file():
            shutil.copyfile(f, sess / f.name)
    manifest = _read_json(prod / "MANIFEST.json")
    _write_json(sess / "manifest_summary.json", {k: v for k, v in manifest.items() if k != "files"})
    for run in RUNS:
        src = prod / RUN_DIR[run]
        dest = EVAL / "prod" / run
        dest.mkdir(parents=True, exist_ok=True)
        for name in ("history.json", "summary.json", "train.log", "DONE", "STATUS.json"):
            shutil.copyfile(src / name, dest / name)
        meta = torch.load(_ckpt(prod, run, "adam_end"), map_location="cpu", weights_only=False)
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
                path = src / f"ckpt_rar_{tag}_{step:06d}.pt"
                payload = torch.load(path, map_location="cpu", weights_only=False)
                pools[tag] = payload["pools"]["interior"]
            events.append(_rar_selection(step, pools["before"], pools["after"]))
        _write_json(dest / "rar_selected.json", events)
        print(f"collected {run}: {len(events)} RAR events", flush=True)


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


def _run_cli(args: list[str]) -> str:
    done = subprocess.run(
        [sys.executable, "run.py", *args], cwd=ROOT, capture_output=True, text=True, check=False
    )
    if done.returncode != 0:
        raise RuntimeError(f"run.py {' '.join(args)} failed ({done.returncode}):\n{done.stderr}")
    return done.stdout


def cmd_evals(prod: Path, force: bool) -> None:
    for run in RUNS:
        for stage in STAGES:
            for grid in GRIDS:
                out = EVAL / run / stage / grid
                if (out / f"scorecard_{grid}.json").exists() and not force:
                    continue
                args = ["eval", "--checkpoint", str(_ckpt(prod, run, stage)), "--grid", grid]
                args += ["--out", str(out)]
                if stage == "final":
                    args.append("--figure")
                _run_cli(args)
                print(f"eval {run} {stage} {grid} done")
    for run in RUNS:  # Gate B condition 1: regenerate the final headline scorecards again
        out = EVAL / "regen" / run / "final" / "headline"
        if (out / "scorecard_headline.json").exists() and not force:
            continue
        args = ["eval", "--checkpoint", str(_ckpt(prod, run, "final")), "--grid", "headline"]
        _run_cli([*args, "--out", str(out)])
        print(f"regen {run} final headline done")


def cmd_jumps(prod: Path, force: bool) -> None:
    for run in RUNS:
        for stage in STAGES:
            path = EVAL / "jump" / f"{run}_{stage}.json"
            if path.exists() and not force:
                continue
            text = _run_cli(["jump-check", "--checkpoint", str(_ckpt(prod, run, stage))])
            _write_json(path, json.loads(text[text.index("{") :]))
            print(f"jump-check {run} {stage} done")


def _write_rows(names_ckpts: list[tuple[str, Path]], grids: tuple[str, ...], force: bool) -> None:
    """Per-row model outputs joined to the accepted labels, one parquet per name and grid."""
    from deep_svm.config import label_config
    from deep_svm.frozen import load_validation
    from deep_svm.labeling import read_grid_labels
    from deep_svm.train.evaluate import model_from_checkpoint, predict

    run_cfg = label_config()
    suite = load_validation(run_cfg.target.store, run_cfg.target.manifest)
    cache: dict[str, tuple[pl.DataFrame, pl.DataFrame]] = {}
    for grid in grids:
        frozen = suite.headline if grid == "headline" else suite.dense_strike
        cache[grid] = (
            frozen.queries(range(0, frozen.points.shape[0])),
            read_grid_labels(run_cfg.store, grid),
        )
    for name, ckpt in names_ckpts:
        model, _ = model_from_checkpoint(ckpt)
        for grid in grids:
            path = EVAL / "rows" / f"{name}_{grid}.parquet"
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
                "suite_hash", "point_id", "x", "nu", "tau", "kappa", "theta", "sigma", "rho", "r",
                *[pl.col(o).alias(f"p_{o}") for o in OUTPUTS],
            ).join(ref, on=["suite_hash", "point_id"], how="left")  # fmt: skip
            path.parent.mkdir(parents=True, exist_ok=True)
            frame.drop("suite_hash").write_parquet(path)
            print(f"rows {name} {grid}: {frame.height}", flush=True)


def cmd_rows(prod: Path, force: bool) -> None:
    jobs = [(f"{r}_{s}", _ckpt(prod, r, s)) for r in RUNS for s in STAGES]
    _write_rows(jobs, GRIDS, force)


def cmd_pilot_rows(pilot: Path, force: bool) -> None:
    """The B03 PILOT ``final`` checkpoints on the headline grid, for like-for-like comparison."""
    _write_rows(
        [(f"pilot_{r}_final", pilot / r / "ckpt_final.pt") for r in RUNS], ("headline",), force
    )


def _rows(name: str, grid: str = "headline") -> pl.DataFrame:
    return pl.read_parquet(EVAL / "rows" / f"{name}_{grid}.parquet").with_columns(
        pl.col("point_id").str.extract(r"-(v\d+)-s", 1).alias("vector"),
        pl.when(pl.col("x") > 0).then(pl.col("x").exp() - 1).otherwise(0.0).alias("pay"),
    )


# ------------------------------------------------------------------------------- extras


def _c_b(row: dict[str, Any], nodes: int) -> float:
    """c_b(0, tau) = r * int_0^tau (u_x - u)(0, s) ds, by Gauss-Legendre in t with s = tau t^2.

    u is the Fourier price (``reference.fourier``), u_x = S * Delta = Delta at x = 0 (strike 1).
    This is B03's closed form for the smooth zero-loss correction c_b (findings section 8 there).
    """
    from deep_svm.reference import Point, fourier

    t, w = np.polynomial.legendre.leggauss(nodes)
    t, w = 0.5 * (t + 1.0), 0.5 * w
    total = 0.0
    for ti, wi in zip(t, w, strict=True):
        point = Point(
            point_id="cb", case_id="cb", kappa=row["kappa"], theta=row["theta"],
            sigma=row["sigma"], rho=row["rho"], r=row["r"], x=row.get("x", 0.0), nu=row["nu"],
            tau=float(row["tau"] * ti * ti), strike=1.0,
        )  # fmt: skip
        v = fourier(point)
        assert v.delta is not None
        total += wi * (v.delta * math.exp(row.get("x", 0.0)) - v.u) * 2.0 * row["tau"] * ti
    return float(row["r"] * total)


def _cb_stage(force: bool) -> None:
    out = EVAL / "cb_x0.parquet"
    if out.exists() and not force:
        return
    d = _rows("R_final").filter(
        (pl.col("x") == 0) & (pl.col("tau") > 0.05) & (pl.col("st_u") == "accepted")
    )
    rows = d.to_dicts()
    check = [(_c_b(r, CB_NODES), _c_b(r, 48)) for r in rows[:20]]
    err = max(abs(a - b) for a, b in check)
    vals = [_c_b(r, CB_NODES) for r in rows]
    pl.DataFrame({"point_id": d["point_id"], "c_b": vals}).write_parquet(out)
    _write_json(
        EVAL / "cb_check.json",
        {"nodes": CB_NODES, "rows": len(rows), "max_abs_diff_vs_48_nodes_first_20": err},
    )
    print(f"c_b: {len(rows)} rows, quadrature check {err:.2e}", flush=True)


def _stress_stage(prod: Path, pilot: Path, force: bool) -> None:
    """The six models on the B02 stress points (99, Fourier labels), per-row parquet."""
    from deep_svm.train.evaluate import model_from_checkpoint, predict

    out = EVAL / "stress_rows.parquet"
    if out.exists() and not force:
        return
    detail = _read_json(B02_EVIDENCE)["points_detail"]
    cols = ("kappa", "theta", "sigma", "rho", "r", "x", "nu", "tau")
    base = pl.DataFrame(
        {
            "point_id": [p["point_id"] for p in detail],
            "group": [p["group"] for p in detail],
            "source": [p["source"] for p in detail],
            "feller_margin": [float(p["feller_margin"]) for p in detail],
            **{c: [float(p["inputs"][c]) for p in detail] for c in cols},
            **{
                f"ref_{o}": [float(p["label_fourier"][i]) for p in detail]
                for i, o in enumerate(OUTPUTS)
            },
        }
    )
    jobs = [(f"{r}_{s}", _ckpt(prod, r, s)) for r in RUNS for s in STAGES]
    if HAS_PILOT:
        jobs += [(f"pilot_{r}_final", pilot / r / "ckpt_final.pt") for r in RUNS]
    frame = base
    for name, ckpt in jobs:
        model, _ = model_from_checkpoint(ckpt)
        pred = predict(model, base, 4096)
        frame = frame.with_columns(*[pred[o].alias(f"{name}__{o}") for o in OUTPUTS])
    frame.write_parquet(out)
    print(f"stress rows: {frame.height}", flush=True)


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


# ------------------------------------------------------------------------------ analyses

NAMES = ("R_final", "B_final", "R_adam_end", "B_adam_end", "pilot_R_final", "pilot_B_final")
PROD_NAMES = ("R_final", "B_final", "R_adam_end", "B_adam_end")
STRESS_ORDER = ("R_final", "B_final", "pilot_R_final", "pilot_B_final", "R_adam_end", "B_adam_end")


def _round_sig(obj: Any, digits: int = 5) -> Any:
    """Round floats to ``digits`` significant digits (keeps the compact evidence under budget)."""
    if isinstance(obj, float):
        return float(f"{obj:.{digits - 1}e}")
    if isinstance(obj, dict):
        return {k: _round_sig(v, digits) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_round_sig(v, digits) for v in obj]
    return obj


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


def _atm_time_value() -> dict[str, Any]:
    """Model vs label time value at x = 0 (u - payoff = u there), headline grid, accepted labels.

    ``x0_tau_gt_0p05`` is the 3,891 x = 0 rows with tau > 0.05 (256 vectors), the same set B05M
    used; B03's "41 rows" were a smaller set. ``median_per_vector`` takes each vector's mean over
    its x = 0 rows first, then the median over vectors. The pilot rows are recomputed from the
    pilot checkpoints (read in place), not copied from B03's evidence.
    """
    out: dict[str, Any] = {}
    for name in NAMES:
        d = _rows(name).filter((pl.col("st_u") == "accepted") & (pl.col("tau") > 0))
        d = d.with_columns(
            (pl.col("p_u") - pl.col("pay")).alias("m_tv"),
            (pl.col("ref_u") - pl.col("pay")).alias("l_tv"),
        )
        res: dict[str, Any] = {}
        for rname, m in (
            ("x0_tau_gt_0p05", (pl.col("x") == 0) & (pl.col("tau") > 0.05)),
            ("x0_all_tau", pl.col("x") == 0),
        ):
            s = d.filter(m)
            pv = s.group_by("vector").agg(pl.col("m_tv").mean(), pl.col("l_tv").mean())
            res[rname] = {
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
                "mean_model_over_mean_label": float(s["m_tv"].mean() / s["l_tv"].mean()),  # type: ignore[arg-type]
            }
        out[name] = res
    return out


def _cb_compare() -> dict[str, Any]:
    """Distance of each model from c_b and from the label at x = 0 (the c_b trap check)."""
    cb = pl.read_parquet(EVAL / "cb_x0.parquet")
    out: dict[str, Any] = {"check": _read_json(EVAL / "cb_check.json"), "rows": cb.height}
    for name in NAMES:
        d = _rows(name).join(cb, on="point_id", how="inner")
        m, c, lab = d["p_u"].to_numpy(), d["c_b"].to_numpy(), d["ref_u"].to_numpy()
        out[name] = {
            "rows": d.height,
            "mean_model": float(m.mean()),
            "mean_c_b": float(c.mean()),
            "mean_label": float(lab.mean()),
            "mean_abs_model_minus_c_b": float(np.abs(m - c).mean()),
            "max_abs_model_minus_c_b": float(np.abs(m - c).max()),
            "mean_abs_model_minus_label": float(np.abs(m - lab).mean()),
            "corr_model_c_b": float(np.corrcoef(m, c)[0, 1]),
            "median_abs_model_minus_c_b_over_label": float(np.median(np.abs(m - c) / lab)),
            "mean_signed_model_minus_c_b": float((m - c).mean()),
            "label_minus_c_b_mean": float((lab - c).mean()),
        }
    return out


def _bounds(name: str, grid: str) -> dict[str, Any]:
    """Count rows violating the bounds, per tau band (tau = 0 reported as its own band).

    ``lower_spec``: u < max(e^x - 1, 0) (the spec bound, structurally 0 for Eq. 10: the model is
    payoff + tau * Softplus, and Softplus >= 0). ``lower_disc``: u < max(e^x - e^{-r tau}, 0), the
    scorecard's own ``price_violations`` bound. ``upper``: u > e^x. ``neg_price``: u < 0.
    ``neg_kgamma``: model KGamma < 0 on smooth rows, as the scorecard counts. Each is counted at
    any violation and beyond 1e-3.
    """
    d = _rows(name, grid).filter(pl.col("p_u").is_finite())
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
    bands = (("tau=0", pl.col("tau") == 0), *[(n, _band_mask(lo, hi)) for n, lo, hi in TAU_BANDS])
    out: dict[str, Any] = {}
    for bname, bmask in (("all", pl.lit(True)), *bands):
        s = d.filter(bmask)
        res: dict[str, Any] = {"rows": s.height}
        for tname, amount in tests.items():
            v = s.select(amount.alias("a"))["a"]
            res[tname] = {
                "count": int((v > 0).sum()),
                "count_1e-3": int((v > 1e-3).sum()),
                "max_amount": float(v.max()) if s.height else None,  # type: ignore[arg-type]
                "frac": int((v > 0).sum()) / s.height if s.height else None,
            }
        g = s.filter(smooth & pl.col("p_k_gamma").is_finite())
        res["neg_kgamma"] = {
            "rows": g.height,
            "count": int((g["p_k_gamma"] < 0).sum()),
            "min": float(g["p_k_gamma"].min()) if g.height else None,  # type: ignore[arg-type]
            "frac": int((g["p_k_gamma"] < 0).sum()) / g.height if g.height else None,
        }
        out[bname] = res
    return out


def _discounted_breach_split() -> dict[str, Any]:
    """Where the discounted lower bound u >= e^x - e^{-r tau} is breached, headline grid.

    The bound only binds where e^x > e^{-r tau}, i.e. x > -r tau. For x > 0 it reads
    (time value) >= 1 - e^{-r tau}; the model's time value is about 0.01 at every |x| (see
    ``u_error_by_abs_x_headline_final``), so the breach is tested against that need. The labels
    are checked on the same rows (they satisfy the bound to 1e-13, B05M).
    """
    out: dict[str, Any] = {}
    for name in [n for n in NAMES if n.endswith("_final")]:
        d = _rows(name).filter(pl.col("p_u").is_finite())
        d = d.with_columns(
            (pl.col("x").exp() - (-pl.col("r") * pl.col("tau")).exp()).alias("lo"),
            (1 - (-pl.col("r") * pl.col("tau")).exp()).alias("need"),
        )
        d = d.with_columns(
            (pl.col("lo").clip(lower_bound=0.0) - pl.col("p_u")).alias("short"),
            (pl.col("lo").clip(lower_bound=0.0) - pl.col("ref_u")).alias("label_short"),
        )
        regions = {
            "x>0": pl.col("x") > 0,
            "-r*tau<x<=0": (pl.col("x") <= 0) & (pl.col("x") > -pl.col("r") * pl.col("tau")),
            "x<=-r*tau (bound is 0)": pl.col("x") <= -pl.col("r") * pl.col("tau"),
        }
        res: dict[str, Any] = {}
        for rname, m in regions.items():
            s = d.filter(m)
            b = s.filter(pl.col("short") > 0)
            res[rname] = {
                "rows": s.height,
                "breaches": b.height,
                "frac": b.height / s.height if s.height else None,
                "mean_amount": float(b["short"].mean()) if b.height else None,  # type: ignore[arg-type]
                "max_amount": float(b["short"].max()) if b.height else None,  # type: ignore[arg-type]
                "label_breaches_gt_1e-9": int((s["label_short"] > 1e-9).sum()),
                "mean_need_over_rows": float(s["need"].mean()) if s.height else None,  # type: ignore[arg-type]
            }
        out[name] = res
    return out


def _kgamma_null() -> dict[str, Any]:
    """KGamma MAE of each model against the KGamma = 0 predictor, on the scorecard's own rows.

    The recomputed model MAE equals the scorecard's (checked in ``_consistency``). The zero
    predictor's error is mean |label KGamma| over the same accepted rows.
    """
    out: dict[str, Any] = {}
    for name in NAMES:
        d = _rows(name)
        per: dict[str, Any] = {}
        for sname, m in _masks().items():
            s = d.filter((pl.col("st_k_gamma") == "accepted") & m)
            model = float((s["p_k_gamma"] - s["ref_k_gamma"]).abs().mean())  # type: ignore[arg-type]
            null = float(s["ref_k_gamma"].abs().mean())  # type: ignore[arg-type]
            per[sname] = {
                "rows": s.height,
                "model_mae": model,
                "null_mae": null,
                "model_over_null": model / null,
            }
        out[name] = per
    return out


def _consistency(cards: dict[str, Any], b03: dict[str, Any]) -> dict[str, Any]:
    """Recomputed per-row MAEs must equal the scorecards' (same ``predict``); largest gap.

    Production rows are checked against this task's scorecards, the recomputed pilot ``final``
    rows against B03's (``B03_evidence.json``), so the pilot comparisons rest on the same code.
    """
    out: dict[str, Any] = {}
    jobs: list[tuple[str, str, str, dict[str, Any]]] = []
    for name in PROD_NAMES:
        run, stage = name.split("_", 1)
        jobs += [(name, f"{run}/{stage}/{g}", g, cards) for g in GRIDS]
    for run in RUNS if HAS_PILOT else ():
        jobs.append((f"pilot_{run}_final", f"{run}/final/headline", "headline", b03["scorecards"]))
    for name, key, grid, source in jobs:
        d = _rows(name, grid)
        card = source[key]["slices"]
        worst, n = 0.0, 0
        for sname, m in _masks().items():
            for o in OUTPUTS:
                s = d.filter((pl.col(f"st_{o}") == "accepted") & m)
                if s.height == 0 or sname not in card or o not in card[sname]:
                    continue
                if card[sname][o]["eligible"] != s.height:
                    continue
                mae = float((s[f"p_{o}"] - s[f"ref_{o}"]).abs().mean())  # type: ignore[arg-type]
                worst = max(worst, abs(mae - card[sname][o]["mae"]))
                n += 1
        out[f"{name}/{grid}"] = {"comparisons": n, "largest_abs_difference_in_mae": worst}
    out["total_comparisons"] = sum(v["comparisons"] for v in out.values())
    out["largest_abs_difference_in_mae"] = max(
        v["largest_abs_difference_in_mae"] for k, v in out.items() if isinstance(v, dict)
    )
    return out


def _deep_left_wing() -> dict[str, Any]:
    """Price error at x <= -1.5 (label and boundary target about 0), and the v097 row of B03."""
    out: dict[str, Any] = {}
    for name in NAMES:
        d = _rows(name).filter((pl.col("st_u") == "accepted") & (pl.col("x") <= -1.5))
        e = (d["p_u"] - d["ref_u"]).abs()
        big = d.filter(e > 0.01)
        worst = d.filter(e == e.max())
        v97 = _rows(name).filter(pl.col("point_id").str.contains("-v097-s14-x000$"))
        out[name] = {
            "rows": d.height,
            "mae": float(e.mean()),  # type: ignore[arg-type]
            "max": float(e.max()),  # type: ignore[arg-type]
            "rows_err_gt_0p01": big.height,
            "vectors_with_err_gt_0p01": int(big["vector"].n_unique() if big.height else 0),
            "worst_point_id": worst["point_id"][0],
            "v097_s14_x000": {
                "x": float(v97["x"][0]),
                "model_u": float(v97["p_u"][0]),
                "label_u": float(v97["ref_u"][0]),
                "model_delta": float(v97["p_delta"][0]),
                "label_delta": float(v97["ref_delta"][0]),
            },
            "v097_rows_err_gt_0p01": int(
                big.filter(pl.col("vector") == "v097").height if big.height else 0
            ),
        }
    return out


def _worst_rows(name: str, n: int = 5) -> list[dict[str, Any]]:
    """The largest headline price errors, to see which vectors and regions carry the maximum."""
    d = (
        _rows(name)
        .filter(pl.col("st_u") == "accepted")
        .with_columns((pl.col("p_u") - pl.col("ref_u")).abs().alias("e"))
    )
    top = d.sort("e", descending=True).head(n)
    return [
        {"point_id": r["point_id"], "x": r["x"], "tau": r["tau"], "nu": r["nu"], "err": r["e"]}
        for r in top.to_dicts()
    ]


def _pilot_vs_production(cards: dict[str, Any], b03: dict[str, Any]) -> dict[str, Any]:
    """Production `final` over pilot `final`, per slice, output and metric (ratio < 1: improved)."""
    out: dict[str, Any] = {}
    for run in RUNS:
        for grid in GRIDS:
            prod = cards[f"{run}/final/{grid}"]["slices"]
            pil = b03["scorecards"][f"{run}/final/{grid}"]["slices"]
            table: dict[str, Any] = {}
            for sname, per in prod.items():
                for o, v in per.items():
                    w = pil[sname][o]
                    table.setdefault(sname, {})[o] = {
                        "eligible_prod": v["eligible"],
                        **{f"{m}_prod_over_pilot": _ratio(v[m], w[m]) for m in ("mae", "max")},
                        "mae_prod": v["mae"],
                        "mae_pilot": w["mae"],
                        "max_prod": v["max"],
                        "max_pilot": w["max"],
                    }
            out[f"{run}/{grid}"] = table
    shape = {}
    for run in RUNS:
        shape[run] = {
            "prod": {
                k: cards[f"{run}/final/headline"]["shape"][k]
                for k in ("negative_gamma_count", "negative_gamma_frequency", "price_violations")
            },
            "pilot": {
                k: b03["scorecards"][f"{run}/final/headline"]["shape"][k]
                for k in ("negative_gamma_count", "negative_gamma_frequency", "price_violations")
            },
        }
    out["shape_headline"] = shape
    return out


def _stress() -> dict[str, Any]:
    """Model error vs the B02 Fourier labels on the B02 audit set (99 points), per group.

    The 99 points are B02's audit set: 51 labelled ``stress`` and 48 ``ordinary``, selected for
    label difficulty (P02 pilots, near-money audit points and other non-acceptances), not a
    sample; 34 are B02-INCONCLUSIVE for at least one output. The labels are ``label_fourier``
    from B02. B02's measured label-error maxima over the 99 are 4.1e-7 (u), 2.9e-5 (Delta) and
    5.3e-3 (KGamma); its extrapolated-gap maxima are 4.3e-8, 2.8e-6 and 6.0e-4. Both are far below
    the model errors. The validation scorecards have no rows in ``fails_feller``, ``out_of_box``
    and ``expiry``.
    """
    from deep_svm.transforms import PAPER_BOUNDS

    b02 = _read_json(B02_EVIDENCE)
    inconclusive = {p["point_id"] for p in b02["inconclusive"]}
    d = pl.read_parquet(EVAL / "stress_rows.parquet").with_columns(
        (pl.col("feller_margin") < 0).alias("feller_failing"),
        ((pl.col("tau") <= 0.05) & (pl.col("x").abs() <= 0.2)).alias("short_near_money"),
        (pl.col("x").abs() <= X_BAND).alias("atm"),
        pl.col("point_id").is_in(sorted(inconclusive)).alias("inconclusive"),
        pl.all_horizontal(
            pl.col(k).is_between(lo, hi) for k, (lo, hi) in PAPER_BOUNDS.items()
        ).alias("in_box"),
    )
    groups = {
        "B02 audit set (99)": pl.lit(True),
        "B02 stress (51)": pl.col("group") == "stress",
        "B02 ordinary (48)": pl.col("group") == "ordinary",
        "B02-inconclusive (34)": pl.col("inconclusive"),
        "feller_failing": pl.col("feller_failing"),
        "feller_passing": ~pl.col("feller_failing"),
        "short_near_money (tau<=0.05, |x|<=0.2)": pl.col("short_near_money"),
        "other": ~pl.col("short_near_money"),
        "atm (|x|<=0.05)": pl.col("atm"),
    }
    out: dict[str, Any] = {
        "points": d.height,
        "inside_table_I_box": int(d["in_box"].sum()),
        "outside_table_I_box": int((~d["in_box"]).sum()),
        "inconclusive_points": int(d["inconclusive"].sum()),
        "groups": {},
    }
    for gname, m in groups.items():
        s = d.filter(m)
        per: dict[str, Any] = {"points": s.height}
        for name in NAMES:
            per[name] = {}
            for o in OUTPUTS:
                e = (s[f"{name}__{o}"] - s[f"ref_{o}"]).abs()
                per[name][o] = {
                    "mae": float(e.mean()) if s.height else None,  # type: ignore[arg-type]
                    "max": float(e.max()) if s.height else None,  # type: ignore[arg-type]
                }
        out["groups"][gname] = per
    return out


def _training_record() -> dict[str, Any]:
    out: dict[str, Any] = {}
    for run in RUNS:
        d = EVAL / "prod" / run
        hist = _read_json(d / "history.json")
        summ = _read_json(d / "summary.json")
        segs = hist["lbfgs_segments"]
        seg_len = summ["config"]["lbfgs"]["segment"]
        losses = [s["loss_at_segment_start"] for s in segs] + [summ["phases"]["final"]["total"]]
        its = np.arange(len(losses)) * float(seg_len)
        drops = [a - b for a, b in zip(losses[:-1], losses[1:], strict=True)]
        rel = [1.0 - b / a for a, b in zip(losses[:-1], losses[1:], strict=True)]
        slope = float(np.polyfit(its[-5:], np.log(np.array(losses)[-5:]), 1)[0])
        val = [(a["step"], a["val_residual"]) for a in hist["adam"] if a.get("val_residual")]
        out[run] = {
            "segment_iterations": seg_len,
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
            "still_falling_at_5000": bool(drops[-1] > 0),
            "segments_with_decrease": int(sum(x > 0 for x in drops)),
            "last5_segments_efold_iterations": (-1.0 / slope) if slope < 0 else None,
            "last5_segments_rel_drop_per_segment": 1.0 - math.exp(slope * seg_len),
            "segments_without_loss_decrease": summ["lbfgs"]["segments_without_loss_decrease"],
            "stopped_early": summ["lbfgs"]["stopped_early"],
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


def _cost() -> dict[str, Any]:
    """Measured cost per phase on the A100 (from summary.json, history.json and the manifest)."""
    sess = EVAL / "prod" / "session"
    manifest = _read_json(sess / "manifest_summary.json")
    measured: dict[str, Any] = {}
    for run in RUNS:
        d = EVAL / "prod" / run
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
        seg_len = summ["config"]["lbfgs"]["segment"]
        run_info = manifest["runs"][RUN_DIR[run]]
        measured[run] = {
            "iterations": iters,
            "closures": closures,
            "segments": n_seg,
            "closures_per_iteration_all": closures / iters,
            "closures_per_iteration_excl_segment_heads": (closures - n_seg) / iters,
            "closures_per_segment": per_seg,
            "closures_per_iteration_by_segment": [c / seg_len for c in per_seg],
            "segment_wall_s": seg_s,
            "s_per_closure_by_segment": [s / c for s, c in zip(seg_s, per_seg, strict=True)],
            "s_per_closure_overall": wall["lbfgs_s"] / closures,
            "s_per_lbfgs_iteration": wall["lbfgs_s"] / iters,
            "s_per_adam_update": wall["adam_s"] / summ["adam_steps"],
            "s_per_rar_event": wall["rar_s"] / summ["counters"]["rar_events"],
            "wall_s": wall,
            "driver_wall_s": run_info["wall_s"],
            "copy_to_drive_s": run_info["copy_seconds"],
            "copy_bytes": run_info["copy_bytes"],
            "peak_gpu_mb_lbfgs": max(s["gpu_peak_mb"] for s in segs),
            "peak_rss_mb": summ["peak_rss_mb"],
            "threads": summ["environment"]["torch_threads"],
            "device": summ["environment"]["cuda_device"],
            "torch": summ["environment"]["torch"],
        }
    b06c = {
        "source": "B06C_evidence.json forecast_full_run (chunk 65,536)",
        "adam_s": 436.0,
        "rar_s": 0.8,
        "lbfgs_s": 1688.5,
        "checkpoints_s": 17.0,
        "total_s": 2142.0,
        "total_min": 35.7,
        "closures_per_iteration": 1.10,
        "s_per_closure": 0.307,
        "s_per_adam_update": 0.0436,
        "units_per_run": 5.7,
    }
    units = {
        "source": "supplied by the orchestrator (Kieran's Colab balance), not measured here",
        "balance_before": 597.14,
        "balance_after": 584.68,
        "session_units": 597.14 - 584.68,
        "rate_units_per_hour_A100": 9.59,
        "session_minutes": 80.0,
        "session_units_at_rate": 9.59 * 80.0 / 60.0,
        "run_minutes": {"R": 37.3, "B": 37.4},
        "units_per_run_at_rate_derived": {
            "R": 9.59 * 37.3 / 60.0,
            "B": 9.59 * 37.4 / 60.0,
        },
    }
    if not HAS_PILOT:  # the rc4 session trained five runs; the units are not split by run
        units = {
            "source": units["source"],
            "balance_before": 584.68,
            "balance_after": 553.52,
            "session_units": 584.68 - 553.52,
            "rate_units_per_hour_A100": 9.59,
            "session_run_minutes": {
                "b_bs": 44.1, "r_s29": 37.5, "b_s29": 36.9, "r_s43": 36.9, "b_s43": 37.0
            },
        }  # fmt: skip
    return {
        "measured": measured,
        "b06c_forecast": b06c,
        "compute_units": units,
        "manifest": manifest,
    }


# ---------------------------------------------------------------- review follow-up (B05 fixes)


def _offx_stage(force: bool) -> None:
    """c_b away from x = 0: 40 sampled accepted rows in each of 7 x bands (tau > 0.05).

    Tests that the model tracks payoff + c_b off the money, and that the discounted-bound
    breaches are those of c_b itself: for x > 0, c_b = r int e^{-rs} Q(S_s > K) ds < 1 - e^{-r tau}.
    """
    out = EVAL / "offx_cb.parquet"
    if out.exists() and not force:
        return
    r_ = _rows("R_final").filter((pl.col("tau") > 0.05) & (pl.col("st_u") == "accepted"))
    b_ = _rows("B_final").select("point_id", pl.col("p_u").alias("pB"))
    d = r_.join(b_, on="point_id").with_columns(
        (pl.col("x") > -pl.col("r") * pl.col("tau")).alias("bind")
    )
    rng = np.random.default_rng(0)
    recs: list[dict[str, Any]] = []
    for lo, hi in OFFX_BANDS:
        s = d.filter((pl.col("x") > lo) & (pl.col("x") <= hi) & (pl.col("x") != 0))
        if lo < 0 and hi == 0:
            s = s.filter(pl.col("bind"))
        for i in rng.choice(s.height, size=min(40, s.height), replace=False):
            p = s.row(int(i), named=True)
            bound = max(math.exp(p["x"]) - math.exp(-p["r"] * p["tau"]), 0.0)
            recs.append(
                {
                    "band": f"({lo}, {hi}]", "point_id": p["point_id"], "x": p["x"],
                    "c_b": _c_b(p, CB_NODES), "model_R": p["p_u"] - p["pay"],
                    "model_B": p["pB"] - p["pay"], "label": p["ref_u"] - p["pay"],
                    "need": bound - p["pay"],
                }
            )  # fmt: skip
    pl.DataFrame(recs).write_parquet(out)
    print(f"off-x0 c_b: {len(recs)} rows", flush=True)


def _kgamma_jump_stage(force: bool) -> None:
    """The c_b second-derivative jump at the strike against -2r/nu, for the worst-KGamma vectors."""
    out = EVAL / "kgamma_jump.json"
    if out.exists() and not force:
        return
    h = 0.002
    res: list[dict[str, Any]] = []
    r_all, b_all = _rows("R_final"), _rows("B_final")
    for vec in NEG_KG_VECTORS:
        pid = f"validation-headline-{vec}-s14"
        sub = r_all.filter(pl.col("point_id").str.starts_with(pid) & (pl.col("x").abs() <= 0.09))
        subb = b_all.filter(pl.col("point_id").str.starts_with(pid) & (pl.col("x").abs() <= 0.09))
        sub, subb = sub.sort("x"), subb.sort("x")
        if sub.height == 0:
            continue
        p = sub.row(0, named=True)
        c0 = _c_b({**p, "x": 0.0}, CB_NODES)
        cp = [_c_b({**p, "x": k * h}, CB_NODES) for k in (1, 2)]
        cm = [_c_b({**p, "x": -k * h}, CB_NODES) for k in (1, 2)]
        cxx_p, cxx_m = (c0 - 2 * cp[0] + cp[1]) / h**2, (c0 - 2 * cm[0] + cm[1]) / h**2
        cx_p = (cp[0] - c0) / h
        x0 = sub.filter(pl.col("x") == 0)
        x0b = subb.filter(pl.col("x") == 0)
        res.append(
            {
                "vector": vec, "r": p["r"], "nu": p["nu"], "tau": p["tau"],
                "pred_jump_minus_2r_over_nu": -2 * p["r"] / p["nu"],
                "c_b_cxx_left": cxx_m, "c_b_cxx_right": cxx_p, "measured_jump": cxx_p - cxx_m,
                "c_b_kgamma_left": cxx_m - cx_p, "c_b_kgamma_right": cxx_p - cx_p,
                "c_b_kgamma_midpoint": 0.5 * (cxx_m + cxx_p) - cx_p,
                "model_kgamma_x0_R": float(x0["p_k_gamma"][0]),
                "model_kgamma_x0_B": float(x0b["p_k_gamma"][0]),
                "label_kgamma_x0": float(x0["ref_k_gamma"][0]),
            }
        )  # fmt: skip
    _write_json(out, res)
    print(f"kgamma jump: {len(res)} vectors", flush=True)


def _slide8_stage(prod: Path, force: bool) -> None:
    """Plan section 4 stress suite: the accepted slide-8 rows, R and B at `final`."""
    from deep_svm.labeling import read_grid_labels
    from deep_svm.train.evaluate import model_from_checkpoint, predict

    out = EVAL / "slide8.parquet"
    if out.exists() and not force:
        return
    lab = read_grid_labels(ROOT / "data/a02_labels", "slide8")
    keep = ["point_id", "kappa", "theta", "sigma", "rho", "r", "x", "nu", "tau"]
    frame = lab.select(
        *keep, *[pl.col(o).alias(f"ref_{o}") for o in OUTPUTS],
        *[pl.col(f"{o}_status").alias(f"st_{o}") for o in OUTPUTS],
    )  # fmt: skip
    for run in RUNS:
        model, _ = model_from_checkpoint(_ckpt(prod, run, "final"))
        pred = predict(model, lab, 4096)
        frame = frame.with_columns(*[pred[o].alias(f"{run}__{o}") for o in OUTPUTS])
    frame.write_parquet(out)
    print(f"slide8: {frame.height} rows", flush=True)


def cmd_regen_figure(prod: Path) -> None:
    """Gate B condition 1 for plots: re-run the final headline evals WITH --figure and compare."""
    for run in RUNS:
        out = EVAL / "regen_fig" / run / "final" / "headline"
        if not (out / "scorecard_headline.json").exists():
            args = ["eval", "--checkpoint", str(_ckpt(prod, run, "final")), "--grid", "headline"]
            _run_cli([*args, "--figure", "--out", str(out)])
            print(f"regen with figure {run} done", flush=True)


def _regen_figure_summary() -> dict[str, Any]:
    import matplotlib.image as mpimg

    out: dict[str, Any] = {}
    for run in RUNS:
        a = EVAL / run / "final" / "headline"
        b = EVAL / "regen_fig" / run / "final" / "headline"
        ca, cb = (
            _read_json(a / "scorecard_headline.json"),
            _read_json(b / "scorecard_headline.json"),
        )
        for c in (ca, cb):
            c.pop("seconds", None)
            c.pop("figure", None)
        pa, pb = mpimg.imread(a / "smoke_headline.png"), mpimg.imread(b / "smoke_headline.png")
        same_shape = pa.shape == pb.shape
        out[run] = {
            "scorecard_identical": ca == cb,
            "png_shape": list(pa.shape),
            "png_shape_equal": same_shape,
            "png_max_abs_pixel_difference": float(np.abs(pa - pb).max()) if same_shape else None,
            "png_decoded_arrays_identical": bool(same_shape and np.array_equal(pa, pb)),
            "png_file_bytes_identical": (a / "smoke_headline.png").read_bytes()
            == (b / "smoke_headline.png").read_bytes(),
            "compared": "decoded pixel arrays (matplotlib.image.imread), not file bytes",
            "same_machine_only": "no cross-platform comparison is made or implied",
        }
    return out


def _br_range(paired: dict[str, Any], cards: dict[str, Any]) -> dict[str, Any]:
    """Range of the B/R ratio over every scored slice (not a production/pilot ratio)."""
    out: dict[str, Any] = {}
    for label, stages in (("final", ("final",)), ("both_stages", STAGES)):
        for metric in ("mae", "max"):
            vals: list[tuple[float, str]] = []
            for stage in stages:
                for grid in GRIDS:
                    for sname, per in paired[f"{stage}/{grid}"].items():
                        if sname.removesuffix("_excl_x0") not in TABLE_SLICES:
                            continue
                        for o, r in per.items():
                            if r[metric] is not None:
                                vals.append((r[metric], f"{stage}/{grid}/{sname}/{o}"))
            lo, hi = min(vals), max(vals)
            out[f"{label}_{metric}"] = {
                "min": lo[0], "min_at": lo[1], "max": hi[0], "max_at": hi[1], "n": len(vals),
            }  # fmt: skip
    return out


def _cb_null_baselines() -> dict[str, Any]:
    """Is the model near c_b only because c_b is nearly r*tau/2? Null proxy, partial correlation."""
    cb = pl.read_parquet(EVAL / "cb_x0.parquet")
    out: dict[str, Any] = {}
    for name in NAMES:
        d = _rows(name).join(cb, on="point_id", how="inner")
        m, c = d["p_u"].to_numpy(), d["c_b"].to_numpy()
        r, t = d["r"].to_numpy(), d["tau"].to_numpy()
        proxy = r * t / 2
        design = np.c_[r * t, (r * t) ** 2, r * t * t, np.ones_like(t)]

        def resid(y: np.ndarray, design: np.ndarray = design) -> np.ndarray:
            return y - design @ np.linalg.lstsq(design, y, rcond=None)[0]

        out[name] = {
            "proxy_r_tau_over_2_mean_abs_model_minus_proxy": float(np.abs(m - proxy).mean()),
            "proxy_r_tau_over_2_corr_with_model": float(np.corrcoef(m, proxy)[0, 1]),
            "c_b_mean_abs_model_minus_c_b": float(np.abs(m - c).mean()),
            "corr_c_b_with_r_tau": float(np.corrcoef(c, r * t)[0, 1]),
            "partial_corr_model_c_b_given_r_tau_poly": float(np.corrcoef(resid(m), resid(c))[0, 1]),
            "poly": "r*tau, (r*tau)^2, r*tau^2, constant",
        }
    return out


def _offx_summary() -> dict[str, Any]:
    d = pl.read_parquet(EVAL / "offx_cb.parquet").with_columns(
        (pl.col("c_b") < pl.col("need")).alias("c_b_breach"),
        (pl.col("model_R") < pl.col("need")).alias("R_breach"),
        (pl.col("model_B") < pl.col("need")).alias("B_breach"),
        (pl.col("label") < pl.col("need")).alias("label_breach"),
    )
    bands = d.group_by("band", maintain_order=True).agg(
        pl.len().alias("rows"),
        pl.col("c_b_breach").mean().alias("c_b_breach_rate"),
        pl.col("R_breach").mean().alias("R_breach_rate"),
        pl.col("B_breach").mean().alias("B_breach_rate"),
        pl.col("label_breach").mean().alias("label_breach_rate"),
        (pl.col("model_R") - pl.col("c_b")).abs().mean().alias("mean_abs_R_minus_c_b"),
        (pl.col("label") - pl.col("c_b")).abs().mean().alias("mean_abs_label_minus_c_b"),
        pl.col("label").mean().alias("mean_label_time_value"),
        pl.col("c_b").mean().alias("mean_c_b"),
        pl.col("need").mean().alias("mean_need"),
    )
    m, mb = d["model_R"].to_numpy(), d["model_B"].to_numpy()
    c, lab = d["c_b"].to_numpy(), d["label"].to_numpy()
    return {
        "rows": d.height,
        "bands": bands.to_dicts(),
        "overall": {
            "mean_abs_R_minus_c_b": float(np.abs(m - c).mean()),
            "corr_R_c_b": float(np.corrcoef(m, c)[0, 1]),
            "mean_abs_B_minus_c_b": float(np.abs(mb - c).mean()),
            "corr_B_c_b": float(np.corrcoef(mb, c)[0, 1]),
            "mean_abs_R_minus_label": float(np.abs(m - lab).mean()),
            "mean_abs_B_minus_label": float(np.abs(mb - lab).mean()),
        },
        "note": "40 accepted rows per band (tau > 0.05, x != 0), seed 0; "
        f"{CB_NODES}-node quadrature; breach = time value below the discounted-bound need",
    }


def _neg_gamma_by_band() -> dict[str, Any]:
    """Sign count of model KGamma by |x| band, all rows and with |KGamma| > 1e-3."""
    out: dict[str, Any] = {}
    bands = (
        ("|x|<=0.05", pl.col("x").abs() <= 0.05),
        ("0.05<|x|<=0.5", (pl.col("x").abs() > 0.05) & (pl.col("x").abs() <= 0.5)),
        ("0.5<|x|<=1", (pl.col("x").abs() > 0.5) & (pl.col("x").abs() <= 1.0)),
        ("|x|>1", pl.col("x").abs() > 1.0),
    )
    for name in [n for n in NAMES if n.endswith("_final")]:
        d = _rows(name).filter((pl.col("tau") > 0) & (pl.col("st_k_gamma") == "accepted"))
        per: dict[str, Any] = {}
        for bname, m in bands:
            s = d.filter(m)
            big = s.filter(pl.col("p_k_gamma").abs() > 1e-3)
            per[bname] = {
                "rows": s.height,
                "neg_frac": float((s["p_k_gamma"] < 0).mean()),  # type: ignore[arg-type]
                "median_abs_k_gamma": float(s["p_k_gamma"].abs().median()),  # type: ignore[arg-type]
                "median_abs_label_k_gamma": float(s["ref_k_gamma"].abs().median()),  # type: ignore[arg-type]
                "rows_abs_gt_1e-3": big.height,
                "neg_frac_among_abs_gt_1e-3": float((big["p_k_gamma"] < 0).mean())  # type: ignore[arg-type]
                if big.height
                else None,
                "neg_count_abs_gt_1e-3": int((big["p_k_gamma"] < 0).sum()),
            }
        all_ = d.filter(pl.col("p_k_gamma").abs() > 1e-3)
        per["all"] = {
            "rows": d.height,
            "neg_frac": float((d["p_k_gamma"] < 0).mean()),  # type: ignore[arg-type]
            "rows_abs_gt_1e-3": all_.height,
            "neg_count_abs_gt_1e-3": int((all_["p_k_gamma"] < 0).sum()),
            "neg_frac_among_abs_gt_1e-3": float((all_["p_k_gamma"] < 0).mean()),  # type: ignore[arg-type]
        }
        out[name] = per
    for name in ("R_final", "B_final"):
        d = _rows(name).filter(pl.col("tau") > 0)
        big = d.filter(pl.col("p_k_gamma") < -1.0)
        out[name]["rows_kgamma_below_minus_1"] = {
            "count": big.height,
            "x_values": sorted({round(v, 4) for v in big["x"].to_list()}),
            "vectors": big["vector"].n_unique(),
            "rows_by_x": {
                f"{k:g}": int(v) for k, v in big.group_by(pl.col("x").round(4)).len().iter_rows()
            },
            "tau_range": [float(big["tau"].min()), float(big["tau"].max())] if big.height else None,  # type: ignore[arg-type]
            "nu_range": [float(big["nu"].min()), float(big["nu"].max())] if big.height else None,  # type: ignore[arg-type]
        }
    return out


def _slide8_summary() -> dict[str, Any]:
    d = pl.read_parquet(EVAL / "slide8.parquet")
    out: dict[str, Any] = {"rows": d.height}
    status: dict[str, Any] = {}
    for o in OUTPUTS:
        status[o] = {k: int(v) for k, v in d.group_by(f"st_{o}").len().iter_rows()}
    out["label_status"] = status
    out["tau_zero_rows"] = int((d["tau"] == 0).sum())
    out["feller_failing_rows_accepted_u"] = int(
        d.filter(
            (pl.col("st_u") == "accepted")
            & (2 * pl.col("kappa") * pl.col("theta") - pl.col("sigma") ** 2 <= 0)
        ).height
    )
    for o in OUTPUTS:
        s = d.filter((pl.col(f"st_{o}") == "accepted") & (pl.col("tau") > 0))
        eR = (s[f"R__{o}"] - s[f"ref_{o}"]).abs()
        eB = (s[f"B__{o}"] - s[f"ref_{o}"]).abs()
        out[o] = {
            "rows": s.height,
            "mae_R": float(eR.mean()), "mae_B": float(eB.mean()),  # type: ignore[arg-type]
            "ratio_B_over_R": float(eB.mean() / eR.mean()),  # type: ignore[arg-type]
            "max_R": float(eR.max()), "max_B": float(eB.max()),  # type: ignore[arg-type]
            "rmse_R": float((eR**2).mean() ** 0.5), "rmse_B": float((eB**2).mean() ** 0.5),  # type: ignore[arg-type]
            "frac_B_smaller": float((eB < eR).mean()),  # type: ignore[arg-type]
            "zero_predictor_mae": float(s[f"ref_{o}"].abs().mean()),  # type: ignore[arg-type]
        }  # fmt: skip
    return out


def _a1_pilot_vs_production(b03: dict[str, Any]) -> dict[str, Any]:
    """Adam-phase agreement: max |J - 1| at adam_end, pilot (CPU) against production (CUDA)."""
    cur = _jump_summary()
    return {
        k: {
            "pilot": b03["a1_jump"][k]["max_abs_J_minus_1"],
            "production": cur[k]["max_abs_J_minus_1"],
        }
        for k in ("R_adam_end", "B_adam_end", "R_final", "B_final")
    }


def cmd_extras(prod: Path, pilot: Path, force: bool) -> None:
    _cb_stage(force)
    _stress_stage(prod, pilot, force)
    _offx_stage(force)
    _kgamma_jump_stage(force)
    _slide8_stage(prod, force)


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
            if stage == "adam_end":  # evidence size: the per-x curve is kept for `final` only
                dense[f"{run}/{stage}"].pop("median_e_by_x")
    b03 = _read_json(B03_EVIDENCE)
    evidence = {
        "label": LABEL,
        "recomputed_rows_vs_scorecards": _consistency(cards, b03),
        "scorecards": cards,
        "paired_scorecards": _paired_scorecards(cards),
        "paired_rows_headline": {s: _row_pairing(s) for s in STAGES},
        "regeneration_final_headline": _regeneration(),
        "a1_jump": _jump_summary(),
        "dense_strike_contamination": dense,
        "u_error_by_abs_x_headline_final": _u_error_by_abs_x("final"),
        "atm_time_value_x0": _atm_time_value(),
        "c_b_x0": _cb_compare(),
        "bounds": {f"{n}/{g}": _bounds(n, g) for n in PROD_NAMES for g in GRIDS},
        "kgamma_vs_zero_predictor": _kgamma_null(),
        "discounted_bound_breach_split": _discounted_breach_split(),
        "deep_left_wing_price_error": _deep_left_wing(),
        "worst_price_rows_headline": {n: _worst_rows(n) for n in NAMES},
        "stress_b02_points": _stress(),
        "stress_slide8": _slide8_summary(),
        "regen_with_figure": _regen_figure_summary(),
        "br_ratio_range": _br_range(_paired_scorecards(cards), cards),
        "c_b_null_baselines": _cb_null_baselines(),
        "c_b_off_x0": _offx_summary(),
        "kgamma_jump_at_strike": _read_json(EVAL / "kgamma_jump.json"),
        "negative_gamma_by_abs_x": _neg_gamma_by_band(),
        "training_record": _training_record(),
        "cost": _cost(),
    }
    if HAS_PILOT:
        evidence["pilot_vs_production"] = _pilot_vs_production(cards, b03)
        evidence["a1_adam_end_pilot_vs_production"] = _a1_pilot_vs_production(b03)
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
            print(f"### Scorecard, PRODUCTION, {stage}, {grid} grid (R | B | B/R)\n")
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


def _pair_table(ev: dict[str, Any]) -> None:
    print("### Paired R vs B, final, headline grid: MAE R / B and B/R (also max)\n")
    sc = ev["scorecards"]
    tab = ev["paired_scorecards"]["final/headline"]
    rows = []
    for sname in (
        "atm",
        "short_positive_time",
        "low_variance",
        "high_variance",
        "wings",
        "headline",
    ):
        for o in OUTPUTS:
            r, b = (
                sc["R/final/headline"]["slices"][sname][o],
                sc["B/final/headline"]["slices"][sname][o],
            )
            if r["eligible"] == 0:
                rows.append([sname, o, "0 eligible", "", "", "", ""])
                continue
            rows.append(
                [
                    sname, o, str(r["eligible"]),
                    f"{_g(r['mae'])} / {_g(b['mae'])}", _g(tab[sname][o]["mae"], ".3f"),
                    f"{_g(r['max'])} / {_g(b['max'])}", _g(tab[sname][o]["max"], ".3f"),
                ]
            )  # fmt: skip
    print(
        _md(["slice", "output", "eligible", "MAE R / B", "MAE B/R", "max R / B", "max B/R"], rows)
    )


def _other_tables(ev: dict[str, Any]) -> None:
    print("### Recomputed rows vs scorecards\n")
    print(json.dumps(ev["recomputed_rows_vs_scorecards"]) + "\n")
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
        rows.append(
            [
                key, _g(v["max_abs_J_minus_1"]), _g(v["by_eps"]["1e-02"]["max_abs_J_minus_1"]),
                _g(v["by_eps"]["1e-07"]["max_abs_J_minus_1"]),
                _g(v["max_ratio_to_tolerance"], ".3f"), _g(v["max_smooth_slope"]),
                str(v["all_within_tolerance"]),
            ]
        )  # fmt: skip
    hdr = ["checkpoint", "max abs(J-1)", "at eps 1e-2", "at eps 1e-7", "max ratio", "max abs S'"]
    print(_md([*hdr, "within"], rows))
    print("### Dense strike near the strike\n")
    rows = []
    for key, v in ev["dense_strike_contamination"].items():
        w = v["w"]
        rows.append(
            [
                key, _g(v["median_e_at_x0"], ".4f"), _g(v["median_e_at_minus_nearest"], ".4f"),
                _g(v["median_e_at_plus_nearest"], ".4f"), _g(v["frac_curves_e_x0_ge_0p05"], ".3f"),
                f"{w['curves_w_greater_than_0p05']}/{w['complete_curves']}",
                str(w["curves_with_finite_w"]), _g(v["sqrt_nu_tau"]["p50"], ".3f"),
                str(v["curves_with_missing_label_points"]),
            ]
        )  # fmt: skip
    hdr = ["run/stage", "median e(0)", "median e(-1e-7)", "median e(+1e-7)", "frac e(0)>=0.05"]
    print(
        _md([*hdr, "w > 0.05 (curves)", "finite w", "median sqrt(nu tau)", "partial curves"], rows)
    )
    print("median e by |x|/sqrt(nu tau) (final):\n")
    for key in ("R/final", "B/final"):
        rows = [
            [
                f"{b['rel_x_lo']:g}-{_g(b['rel_x_hi'], 'g')}", str(b["points"]),
                _g(b["median_e"], ".3f"), _g(b["frac_e_ge_0p05"], ".3f"),
            ]
            for b in ev["dense_strike_contamination"][key]["median_e_by_rel_x"]
            if b["points"]
        ]  # fmt: skip
        print(key + "\n\n" + _md(["|x|/sqrt(nu tau)", "points", "median e", "frac e>=0.05"], rows))
    for stage in STAGES:
        print(f"### Paired rows (headline, {stage}): fraction of rows with B error < R error\n")
        pr = ev["paired_rows_headline"][stage]
        rows = []
        for sl, per in pr.items():
            if sl == "rows_matched":
                continue
            for o, x in per.items():
                rows.append(
                    [
                        sl, o, str(x["rows"]), _g(x["frac_B_smaller"], ".4f"),
                        _g(x["frac_vectors_B_mean_smaller"], ".3f"),
                        _g(x["median_abs_err_R"]), _g(x["median_abs_err_B"]),
                    ]
                )  # fmt: skip
        hdr = ["slice", "output", "rows", "frac B smaller", "frac vectors B smaller"]
        print(_md([*hdr, "median err R", "median err B"], rows))
    print("### Price error by |x| (final, headline): label and model time value\n")
    for run in RUNS:
        rows = [
            [
                f"{b['abs_x_lo']:g}-{b['abs_x_hi']:g}", str(b["rows"]), _g(b["mae_u"], ".4f"),
                _g(b["ref_tv_mean"], ".4f"), _g(b["model_tv_mean"], ".4f"),
            ]
            for b in ev["u_error_by_abs_x_headline_final"][run]
        ]  # fmt: skip
        print(run + "\n\n" + _md(["|x|", "rows", "MAE u", "label tv", "model tv"], rows))


def _atm_tables(ev: dict[str, Any]) -> None:
    print("### Time value at x = 0 (tau > 0.05), model vs label; pilot rows recomputed\n")
    rows = []
    for name in NAMES:
        v = ev["atm_time_value_x0"][name]["x0_tau_gt_0p05"]
        rows.append(
            [
                name, str(v["rows"]), _g(v["mean_rows_model"], ".4f"),
                _g(v["mean_rows_label"], ".4f"), _g(v["median_per_vector_model"], ".4f"),
                _g(v["median_per_vector_label"], ".4f"),
                _g(v["median_ratio_model_over_label"], ".4f"), _g(v["mean_abs_err"], ".4f"),
            ]
        )  # fmt: skip
    hdr = [
        "model",
        "rows",
        "mean model",
        "mean label",
        "median/vector model",
        "median/vector label",
    ]
    print(_md([*hdr, "median ratio", "mean abs err"], rows))
    print("### c_b at x = 0 (the c_b trap)\n")
    print(json.dumps(ev["c_b_x0"]["check"]) + "\n")
    rows = []
    for name in NAMES:
        v = ev["c_b_x0"][name]
        rows.append(
            [
                name, str(v["rows"]), _g(v["mean_model"], ".5f"), _g(v["mean_c_b"], ".5f"),
                _g(v["mean_label"], ".5f"), _g(v["mean_abs_model_minus_c_b"], ".3e"),
                _g(v["max_abs_model_minus_c_b"], ".3e"), _g(v["corr_model_c_b"], ".4f"),
                _g(v["mean_abs_model_minus_label"], ".4f"),
                _g(v["mean_signed_model_minus_c_b"], ".3e"),
            ]
        )  # fmt: skip
    hdr = ["model", "rows", "mean model", "mean c_b", "mean label", "mean abs(model-c_b)"]
    print(
        _md(
            [*hdr, "max abs(model-c_b)", "corr", "mean abs(model-label)", "mean signed m-c_b"], rows
        )
    )


def _bounds_tables(ev: dict[str, Any]) -> None:
    print("### Bounds (any violation / beyond 1e-3), headline grid, all rows\n")
    rows = []
    for key, v in ev["bounds"].items():
        if not key.endswith("/headline"):
            continue
        a = v["all"]
        rows.append(
            [
                key.removesuffix("/headline"), str(a["rows"]),
                *[
                    f"{a[t]['count']} / {a[t]['count_1e-3']} (max {_g(a[t]['max_amount'], '.2e')})"
                    for t in ("lower_spec", "lower_disc", "upper", "neg_price")
                ],
                f"{a['neg_kgamma']['count']} of {a['neg_kgamma']['rows']}",
            ]
        )  # fmt: skip
    hdr = ["model", "rows", "u < max(e^x-1,0)", "u < discounted bound", "u > e^x", "u < 0"]
    print(_md([*hdr, "KGamma < 0"], rows))
    print("### Bounds, dense-strike grid, all rows\n")
    rows = []
    for key, v in ev["bounds"].items():
        if not key.endswith("/dense_strike"):
            continue
        a = v["all"]
        rows.append(
            [
                key.removesuffix("/dense_strike"), str(a["rows"]),
                *[
                    f"{a[t]['count']} / {a[t]['count_1e-3']}"
                    for t in ("lower_spec", "lower_disc", "upper", "neg_price")
                ],
            ]
        )  # fmt: skip
    print(_md(["model", "rows", "spec lower", "discounted", "upper", "u<0"], rows))
    print("### Headline lower-spec violations by tau band, final\n")
    rows = []
    for name in ("R_final", "B_final"):
        for band, a in ev["bounds"][f"{name}/headline"].items():
            rows.append(
                [name, band, str(a["rows"]), str(a["lower_spec"]["count"]),
                 str(a["lower_disc"]["count"]), str(a["neg_price"]["count"])]
            )  # fmt: skip
    print(_md(["model", "band", "rows", "spec", "discounted", "u<0"], rows))
    print("### Discounted-bound breaches by region (headline grid)\n")
    rows = []
    for name, per in ev["discounted_bound_breach_split"].items():
        for rname, v in per.items():
            rows.append(
                [name, rname, str(v["rows"]), str(v["breaches"]), _g(v["frac"], ".3f"),
                 _g(v["mean_amount"], ".2e"), _g(v["max_amount"], ".2e"),
                 str(v["label_breaches_gt_1e-9"]), _g(v["mean_need_over_rows"], ".4f")]
            )  # fmt: skip
    hdr = ["model", "region", "rows", "breaches", "frac", "mean amount", "max amount"]
    print(_md([*hdr, "label breaches", "mean 1-e^(-r tau)"], rows))
    print("### KGamma MAE against the KGamma = 0 predictor (headline grid slices)\n")
    rows = []
    for name in NAMES:
        for sname, v in ev["kgamma_vs_zero_predictor"][name].items():
            rows.append(
                [name, sname, str(v["rows"]), _g(v["model_mae"], ".4f"), _g(v["null_mae"], ".4f"),
                 _g(v["model_over_null"], ".3f")]
            )  # fmt: skip
    print(_md(["model", "slice", "rows", "model MAE", "zero-predictor MAE", "model / zero"], rows))


def _compare_tables(ev: dict[str, Any]) -> None:
    print("### Production vs pilot (final): MAE prod / pilot, then max prod / pilot\n")
    pv = ev["pilot_vs_production"]
    for run in RUNS:
        for grid in GRIDS:
            tab = pv[f"{run}/{grid}"]
            rows = []
            for sname in tab:
                if sname.removesuffix("_excl_x0") not in TABLE_SLICES:
                    continue
                for o, v in tab[sname].items():
                    if v["eligible_prod"] == 0:
                        continue
                    rows.append(
                        [
                            sname, o, str(v["eligible_prod"]),
                            f"{_g(v['mae_pilot'])} -> {_g(v['mae_prod'])}",
                            _g(v["mae_prod_over_pilot"], ".3f"),
                            f"{_g(v['max_pilot'])} -> {_g(v['max_prod'])}",
                            _g(v["max_prod_over_pilot"], ".3f"),
                        ]
                    )  # fmt: skip
            print(
                f"{run}, {grid}\n\n"
                + _md(
                    [
                        "slice",
                        "output",
                        "eligible",
                        "MAE pilot -> prod",
                        "MAE ratio",
                        "max pilot -> prod",
                        "max ratio",
                    ],
                    rows,
                )
            )
    print("Gamma shape, headline, final: " + json.dumps(pv["shape_headline"]) + "\n")
    print("### Deep left wing (x <= -1.5) and v097-s14-x000\n")
    rows = []
    for name, v in ev["deep_left_wing_price_error"].items():
        x = v["v097_s14_x000"]
        rows.append(
            [name, str(v["rows"]), _g(v["mae"]), _g(v["max"]), str(v["rows_err_gt_0p01"]),
             str(v["v097_rows_err_gt_0p01"]), v["worst_point_id"], _g(x["x"], ".2f"),
             _g(x["model_u"], ".4g"), _g(x["label_u"], ".3g")]
        )  # fmt: skip
    hdr = ["model", "rows", "MAE", "max", "rows err>0.01", "of which v097", "worst point"]
    print(_md([*hdr, "v097-s14 x", "model u", "label u"], rows))
    print("### Largest headline price errors\n")
    for name, rws in ev["worst_price_rows_headline"].items():
        print(
            name
            + ": "
            + "; ".join(
                f"{r['point_id']} x={r['x']:.3g} tau={r['tau']:.3g} err={r['err']:.4f}" for r in rws
            )
            + "\n"
        )
    print("### Stress points (B02, 99, Fourier labels): MAE / max\n")
    sx = ev["stress_b02_points"]
    for o in OUTPUTS:
        rows = []
        for g, per in sx["groups"].items():
            rows.append(
                [g, str(per["points"])]
                + [
                    f"{_g(per[n][o]['mae'], '.3e')} / {_g(per[n][o]['max'], '.3e')}"
                    for n in STRESS_ORDER
                ]
                + [_g(_ratio(per["B_final"][o]["mae"], per["R_final"][o]["mae"]), ".3f")]
            )  # fmt: skip
        hdr = ["group", "n", "R final", "B final", "pilot R final", "pilot B final", "R adam_end"]
        print(o + "\n\n" + _md([*hdr, "B adam_end", "MAE B/R (final)"], rows))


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
    its = sorted(tr["R"]["lbfgs_loss_at_iteration"], key=int)
    rows = [[run, *[_g(tr[run]["lbfgs_loss_at_iteration"][i], ".3e") for i in its]] for run in RUNS]
    print(_md(["run", *its], rows))
    rows = [[run, *[_g(x, ".3f") for x in tr[run]["lbfgs_rel_drop_per_segment"]]] for run in RUNS]
    print("relative drop per segment\n\n" + _md(["run", *its[1:]], rows))
    rows = [
        [run, *[_g(x, ".2e") for x in tr[run]["val_residual"]["lbfgs_segment_heads"]]]
        for run in RUNS
    ]
    print("validation residual at segment heads\n\n" + _md(["run", *its[:-1]], rows))
    for run in RUNS:
        t = tr[run]
        print(
            f"{run}: still falling at 5000 = {t['still_falling_at_5000']}; segments with decrease "
            f"{t['segments_with_decrease']} of {len(t['lbfgs_loss_drop_per_segment'])}; "
            "last-5-segment "
            f"fit e-fold = {_g(t['last5_segments_efold_iterations'], '.0f')} iterations, "
            f"{_g(t['last5_segments_rel_drop_per_segment'], '.3f')} per segment; val residual "
            f"first/adam_end/final = {t['val_residual']['first_logged']} / "
            f"{t['val_residual']['at_adam_end']} / {_g(t['val_residual']['at_final'])}; "
            f"stopped_early {t['stopped_early']}, "
            f"no-decrease {t['segments_without_loss_decrease']}\n"
        )
    print(
        "val residual every 500 Adam steps (R):\n"
        + json.dumps(tr["R"]["val_residual_every_500_adam_steps"])
        + "\n"
    )
    print("### RAR events (selected rows)\n")
    for run in RUNS:
        rows = []
        for ev_, sel in zip(tr[run]["rar_events"], tr[run]["rar_selected_rows"], strict=True):
            s_, p_ = sel["selected"], sel["pool_before"]
            rows.append(
                [
                    str(ev_["step"]), _g(ev_["candidate_abs_e_mean"], ".2e"),
                    _g(ev_["selected_abs_e_mean"], ".2e"), str(sel["changed_rows"]),
                    _g(s_["mean_abs_x"], ".3f"), _g(p_["mean_abs_x"], ".3f"),
                    _g(s_["frac_abs_x_le_0p05"], ".3f"), _g(p_["frac_abs_x_le_0p05"], ".3f"),
                    _g(s_["mean_tau"], ".3f"), _g(p_["mean_tau"], ".3f"),
                ]
            )  # fmt: skip
        hdr = ["step", "cand mean abs e", "selected mean abs e", "rows", "sel mean abs x"]
        hdr += [
            "pool mean abs x",
            "sel frac abs x<=.05",
            "pool frac",
            "sel mean tau",
            "pool mean tau",
        ]
        print(run + "\n\n" + _md(hdr, rows))


WALL_KEYS = ("setup_s", "adam_s", "rar_s", "validation_s", "checkpoint_s", "lbfgs_s", "elapsed_s")


def _cost_tables(ev: dict[str, Any]) -> None:
    c = ev["cost"]["measured"]
    print("### Measured cost (A100, one run at a time on the VM)\n")
    rows = []
    for run in RUNS:
        m = c[run]
        rows.append(
            [
                run, str(m["closures"]), _g(m["closures_per_iteration_all"], ".4f"),
                _g(m["closures_per_iteration_excl_segment_heads"], ".4f"),
                _g(m["s_per_closure_overall"], ".4f"), _g(m["s_per_lbfgs_iteration"], ".4f"),
                _g(m["s_per_adam_update"], ".4f"), _g(m["s_per_rar_event"], ".3f"),
                _g(m["peak_gpu_mb_lbfgs"], ".0f"), _g(m["peak_rss_mb"], ".0f"),
            ]
        )  # fmt: skip
    hdr = ["run", "closures", "closures/iter (all)", "closures/iter (excl heads)", "s/closure"]
    print(
        _md(
            [*hdr, "s/L-BFGS iter", "s/Adam update", "s/RAR event", "peak GPU MB", "peak RSS MB"],
            rows,
        )
    )
    rows = []
    for run in RUNS:
        w, m = c[run]["wall_s"], c[run]
        rows.append(
            [run]
            + [_g(w[k], ".1f") for k in WALL_KEYS]
            + [_g(m["driver_wall_s"], ".1f"), _g(m["copy_to_drive_s"], ".1f")]
            + [_g(m["copy_bytes"] / 1e9, ".2f")]
        )
    hdr = ["run (seconds)", "setup", "Adam", "RAR", "validation", "checkpoint", "L-BFGS", "elapsed"]
    print(_md([*hdr, "driver wall", "copy to Drive", "GB copied"], rows))
    for run in RUNS:
        m = c[run]
        print(
            f"{run} per segment: closures {m['closures_per_segment']}; s/closure "
            f"{[round(x, 3) for x in m['s_per_closure_by_segment']]}; segment wall "
            f"{[round(x, 1) for x in m['segment_wall_s']]}\n"
        )
    b = ev["cost"]["b06c_forecast"]
    print("B06C forecast: " + json.dumps(b) + "\n")
    print("compute units: " + json.dumps(ev["cost"]["compute_units"]) + "\n")


def _review_tables(ev: dict[str, Any]) -> None:
    print("### B/R ratio range over all scored slices\n")
    print(json.dumps(ev["br_ratio_range"], indent=1) + "\n")
    print("### Regeneration with figure\n")
    print(json.dumps(ev["regen_with_figure"], indent=1) + "\n")
    print("### A1 adam_end, pilot vs production\n")
    print(json.dumps(ev["a1_adam_end_pilot_vs_production"]) + "\n")
    print("### c_b null baselines (x = 0)\n")
    rows = [
        [n, _g(v["c_b_mean_abs_model_minus_c_b"]),
         _g(v["proxy_r_tau_over_2_mean_abs_model_minus_proxy"]),
         _g(v["proxy_r_tau_over_2_corr_with_model"], ".4f"), _g(v["corr_c_b_with_r_tau"], ".4f"),
         _g(v["partial_corr_model_c_b_given_r_tau_poly"], ".4f")]
        for n, v in ev["c_b_null_baselines"].items()
    ]  # fmt: skip
    hdr = ["model", "mean abs(m - c_b)", "mean abs(m - r tau/2)", "corr(m, r tau/2)"]
    print(_md([*hdr, "corr(c_b, r tau)", "partial corr(m, c_b)"], rows))
    o = ev["c_b_off_x0"]
    print("### c_b off x = 0 (280 sampled rows)\n")
    print(json.dumps(o["overall"]) + "\n")
    rows = [
        [b["band"], str(b["rows"]), _g(b["c_b_breach_rate"], ".3f"), _g(b["R_breach_rate"], ".3f"),
         _g(b["B_breach_rate"], ".3f"), _g(b["label_breach_rate"], ".3f"),
         _g(b["mean_abs_R_minus_c_b"]), _g(b["mean_abs_label_minus_c_b"]),
         _g(b["mean_label_time_value"], ".4f"), _g(b["mean_c_b"], ".4f"), _g(b["mean_need"], ".4f")]
        for b in o["bands"]
    ]  # fmt: skip
    hdr = ["x band", "rows", "c_b breach", "R breach", "B breach", "label breach"]
    print(_md([*hdr, "abs(R-c_b)", "abs(label-c_b)", "label tv", "c_b", "need"], rows))
    print("### KGamma jump of c_b at the strike\n")
    rows = [
        [v["vector"], _g(v["r"], ".3f"), _g(v["nu"], ".4f"), _g(v["tau"], ".3f"),
         _g(v["pred_jump_minus_2r_over_nu"], ".2f"), _g(v["measured_jump"], ".2f"),
         _g(v["c_b_kgamma_midpoint"], ".2f"), _g(v["model_kgamma_x0_R"], ".2f"),
         _g(v["model_kgamma_x0_B"], ".2f"), _g(v["label_kgamma_x0"], ".2f")]
        for v in ev["kgamma_jump_at_strike"]
    ]  # fmt: skip
    hdr = ["vector s14", "r", "nu", "tau", "-2r/nu", "measured c_xx jump", "c_b KG midpoint"]
    print(_md([*hdr, "model KG R", "model KG B", "label KG"], rows))
    print("### Negative-Gamma by |x| band (final)\n")
    rows = []
    for name, per in ev["negative_gamma_by_abs_x"].items():
        for b, v in per.items():
            if b == "rows_kgamma_below_minus_1":
                continue
            rows.append(
                [name, b, str(v["rows"]), _g(v["neg_frac"], ".3f"),
                 _g(v.get("median_abs_k_gamma"), ".2e"),
                 str(v["rows_abs_gt_1e-3"]), _g(v["neg_frac_among_abs_gt_1e-3"], ".3f"),
                 str(v["neg_count_abs_gt_1e-3"])]
            )  # fmt: skip
    hdr = ["model", "band", "rows", "neg frac", "median abs KG", "rows abs KG>1e-3"]
    print(_md([*hdr, "neg frac among them", "neg count among them"], rows))
    for name in ("R_final", "B_final"):
        print(
            name
            + " KG < -1: "
            + json.dumps(ev["negative_gamma_by_abs_x"][name]["rows_kgamma_below_minus_1"])
            + "\n"
        )
    print("### Stress: B02 audit set groups (MAE, final R / B)\n")
    sx = ev["stress_b02_points"]
    print(
        f"points {sx['points']}, inside Table I box {sx['inside_table_I_box']}, "
        f"outside {sx['outside_table_I_box']}, inconclusive {sx['inconclusive_points']}\n"
    )
    for o_ in OUTPUTS:
        rows = [
            [g, str(per["points"]),
             f"{_g(per['R_final'][o_]['mae'])} / {_g(per['B_final'][o_]['mae'])}",
             _g(_ratio(per["B_final"][o_]["mae"], per["R_final"][o_]["mae"]), ".3f")]
            for g, per in sx["groups"].items()
        ]  # fmt: skip
        print(o_ + "\n\n" + _md(["group", "n", "MAE R / B", "B/R"], rows))
    print("### Slide-8 stress suite (accepted rows, final)\n")
    s8 = ev["stress_slide8"]
    print(
        json.dumps(
            {
                k: s8[k]
                for k in ("rows", "label_status", "tau_zero_rows", "feller_failing_rows_accepted_u")
            }
        )
        + "\n"
    )
    rows = [
        [o_, str(s8[o_]["rows"]), _g(s8[o_]["mae_R"]), _g(s8[o_]["mae_B"]),
         _g(s8[o_]["ratio_B_over_R"], ".3f"), _g(s8[o_]["max_R"]), _g(s8[o_]["max_B"]),
         _g(s8[o_]["frac_B_smaller"], ".3f"), _g(s8[o_]["zero_predictor_mae"])]
        for o_ in OUTPUTS
    ]  # fmt: skip
    print(
        _md(
            [
                "output",
                "rows",
                "MAE R",
                "MAE B",
                "B/R",
                "max R",
                "max B",
                "B smaller",
                "zero-predictor MAE",
            ],
            rows,
        )
    )


def cmd_tables() -> None:
    ev = _read_json(EVIDENCE)
    print(f"## {ev['label']}\n")
    _score_tables(ev)
    _pair_table(ev)
    _other_tables(ev)
    _atm_tables(ev)
    _bounds_tables(ev)
    _compare_tables(ev)
    _training_tables(ev)
    _cost_tables(ev)
    _review_tables(ev)


# -------------------------------------------------------------------------------- entry


def main() -> None:
    global RUNS
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument(
        "stage",
        choices=(
            "collect",
            "evals",
            "jumps",
            "rows",
            "pilot-rows",
            "extras",
            "regen-figure",
            "summarize",
            "tables",
        ),  # fmt: skip
    )
    p.add_argument("--prod-dir", type=Path, help="~/deep-svm-runs/colab/v0.3.0rc3 (read-only)")
    p.add_argument("--pilot-dir", type=Path, help="data/b01_pilot of the main checkout (read-only)")
    p.add_argument("--force", action="store_true", help="recompute outputs that already exist")
    p.add_argument("--seed", type=int, default=17, help="17 (B05), 29 or 43 (B14)")
    p.add_argument("--only", choices=RUNS, help="limit a per-run stage to R or B")
    args = p.parse_args()
    _use_seed(args.seed)
    if args.only:
        if args.stage not in ("collect", "evals", "jumps", "rows", "regen-figure"):
            p.error(f"--only does not apply to {args.stage}")
        RUNS = (args.only,)
    if args.stage == "tables" and not HAS_PILOT:
        p.error("tables is for seed 17; use scripts/probe_seed_summary.py")
    if args.stage == "pilot-rows" and not HAS_PILOT:
        p.error("the pilot is seed 17 only")
    needs_prod = ("collect", "evals", "jumps", "rows", "extras", "regen-figure")
    if args.stage in needs_prod and args.prod_dir is None:
        p.error(f"{args.stage} needs --prod-dir")
    if args.stage in ("pilot-rows", "extras") and args.pilot_dir is None and HAS_PILOT:
        p.error(f"{args.stage} needs --pilot-dir")
    if args.stage == "collect":
        cmd_collect(args.prod_dir)
    elif args.stage == "evals":
        cmd_evals(args.prod_dir, args.force)
    elif args.stage == "jumps":
        cmd_jumps(args.prod_dir, args.force)
    elif args.stage == "rows":
        cmd_rows(args.prod_dir, args.force)
    elif args.stage == "pilot-rows":
        cmd_pilot_rows(args.pilot_dir, args.force)
    elif args.stage == "extras":
        cmd_extras(args.prod_dir, args.pilot_dir, args.force)
    elif args.stage == "regen-figure":
        cmd_regen_figure(args.prod_dir)
    elif args.stage == "summarize":
        cmd_summarize()
    else:
        cmd_tables()


if __name__ == "__main__":
    main()

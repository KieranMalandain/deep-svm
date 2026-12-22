"""C01: score the full-length V2-B run against its untrained base, by rules fixed beforehand.

The rules are in ``docs/campaigns/2026-12-v1y/tasks/C01.md`` (committed ``c232688``, before this
run was scored). The run is one seed (17), trained on CUDA and scored here on the Mac CPU in
float64. Checkpoints are read by path, labels are read only, ``sealed_inputs`` is never opened.

This follows ``probe_v2_eval.py`` (bare-base method) and ``probe_production_eval.py`` (scorecards
and per-row predictions). Scripts are never imported, so the small shared parts are restated; the
integrated-variance base is the ``iv`` formula of ``probe_untrained_base.py`` and ``summarize``
checks that it reproduces B13's numbers. Run B's and the pilot's recomputed rows are checked
against the committed B05 and B05M scorecards, so the comparisons use the same rows.

Stages (raw output under ``data/c01_eval/``, gitignored):

    evals      scorecards (adam_end, final x headline, dense_strike) and the A1 jump check of the
               full run, one process per thread
    rows       per-row predictions: full run, 500-iteration pilot, run B seed 17
    path       the rule quantities at every saved checkpoint of the full run (adam_end, the 19
               L-BFGS checkpoints, final), added after review: the verdict names ``final`` only,
               and this shows how much it depends on that
    summarize  build ``docs/campaigns/2026-12-v1y/results/C01_evidence.json`` and print the tables
    verify     recompute the verdict numbers by a second route (own forward pass and autograd for
               the model, textbook Black-Scholes Greeks in numpy for the base)

Reproduce (from the worktree root, at most 5 threads)::

    P=scripts/probe_v2b_production.py
    for s in evals rows path summarize verify; do uv run python $P $s; done
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import torch

from deep_svm.config import label_config
from deep_svm.frozen import load_validation
from deep_svm.labeling import read_grid_labels
from deep_svm.model import DeepONet, DeepONetConfig
from deep_svm.pde import greeks
from deep_svm.train.evaluate import model_from_checkpoint, predict

ROOT = Path(__file__).resolve().parents[1]
EVAL = ROOT / "data/c01_eval"
PHASE_B = ROOT / "docs/campaigns/2026-12-phase-b/results"
EVIDENCE = ROOT / "docs/campaigns/2026-12-v1y/results/C01_evidence.json"
RUNS = Path.home() / "deep-svm-runs"
FULL = RUNS / "colab/v0.3.0rc4/baseline_b_bs"
RUN_B = RUNS / "colab/v0.3.0rc3/baseline_b"
PILOT = RUNS / "b04m_pilot/bs"
CHECKPOINTS = {
    "final": FULL / "ckpt_final.pt",
    "adam_end": FULL / "ckpt_adam_end.pt",
    "pilot_final": PILOT / "ckpt_final.pt",
    "pilot_adam_end": PILOT / "ckpt_adam_end.pt",
    "run_b": RUN_B / "ckpt_final.pt",
}
OUTPUTS = ("u", "delta", "k_gamma")
BRANCH = ("kappa", "theta", "sigma", "rho", "r")
TRUNK = ("x", "nu", "tau")
BASES = ("bs", "iv")
MODELS = (*CHECKPOINTS, "base_bs", "base_iv")


# --------------------------------------------------------------------------- evals and rows


def _cli(job: tuple[str, list[str]]) -> None:
    name, args = job
    done = subprocess.run(
        [sys.executable, "run.py", *args], cwd=ROOT, capture_output=True, text=True,
        check=False, env=os.environ | {"OMP_NUM_THREADS": "1"},
    )  # fmt: skip
    if done.returncode != 0:
        raise RuntimeError(f"{name} failed:\n{done.stderr}")
    if name.startswith("jump"):
        out = json.loads(done.stdout[done.stdout.index("{") :])
        (EVAL / f"{name}.json").write_text(json.dumps(out), encoding="utf-8")
    print("done", name, flush=True)


def cmd_evals(threads: int) -> None:
    EVAL.mkdir(parents=True, exist_ok=True)
    jobs = []
    for stage in ("final", "adam_end"):
        ckpt = str(CHECKPOINTS[stage])
        for grid in ("headline", "dense_strike"):
            args = ["eval", "--checkpoint", ckpt, "--grid", grid]
            jobs.append((f"{stage}_{grid}", [*args, "--out", str(EVAL / f"{stage}_{grid}")]))
        jobs.append((f"jump_{stage}", ["jump-check", "--checkpoint", ckpt]))
    with ThreadPoolExecutor(threads) as pool:
        list(pool.map(_cli, jobs))


def _queries_and_labels(grid: str) -> pl.DataFrame:
    """Frozen queries of one grid joined to their labels (same join for every model)."""
    run = label_config()
    suite = load_validation(run.target.store, run.target.manifest)
    frozen = suite.headline if grid == "headline" else suite.dense_strike
    queries = frozen.queries(range(0, frozen.points.shape[0]))
    labels = read_grid_labels(run.store, grid).select(
        "suite_hash", "point_id",
        *[pl.col(o).alias(f"ref_{o}") for o in OUTPUTS],
        *[pl.col(f"{o}_status").alias(f"st_{o}") for o in OUTPUTS],
    )  # fmt: skip
    out = queries.join(labels, on=["suite_hash", "point_id"], how="left", maintain_order="left")
    if out.height != queries.height or out["st_u"].null_count():
        raise RuntimeError(f"{grid}: labels do not cover the queries one to one")
    return out


def cmd_rows() -> None:
    (EVAL / "rows").mkdir(parents=True, exist_ok=True)
    for grid in ("headline", "dense_strike"):
        table = _queries_and_labels(grid)
        names = CHECKPOINTS if grid == "headline" else ("final", "pilot_final")
        for name in names:
            model, _ = model_from_checkpoint(CHECKPOINTS[name])
            pred = predict(model, table, 4096).select(
                *[pl.col(o).alias(f"{name}:{o}") for o in OUTPUTS]
            )
            pred.write_parquet(EVAL / "rows" / f"{grid}_{name}.parquet")
            print("rows", grid, name, flush=True)
        table.drop("suite_hash").write_parquet(EVAL / "rows" / f"{grid}_table.parquet")


# ------------------------------------------------------------------- the checkpoint path


def _path_checkpoints() -> dict[str, Path]:
    """L-BFGS iteration -> checkpoint of the full run; 0 is ``adam_end`` and 5000 ``final``."""
    out = {"0": CHECKPOINTS["adam_end"]}
    out |= {str(int(p.stem.split("_")[-1])): p for p in sorted(FULL.glob("ckpt_lbfgs_*.pt"))}
    out["5000"] = CHECKPOINTS["final"]
    if len(out) != 21:
        raise RuntimeError(f"expected 19 L-BFGS checkpoints plus two, found {len(out)}")
    return out


def _path_one(job: tuple[str, Path]) -> tuple[str, dict[str, float]]:
    iteration, ckpt = job
    torch.set_num_threads(1)
    table = _queries_and_labels("headline")
    model, _ = model_from_checkpoint(ckpt)
    pred = predict(model, table, 4096)
    x, tau = table["x"].to_numpy(), table["tau"].to_numpy()
    out: dict[str, float] = {}
    for o in OUTPUTS:
        ref = table[f"ref_{o}"].to_numpy()
        ok = (table[f"st_{o}"].to_numpy() == "accepted") & (tau > 0)
        err = np.abs(pred[o].to_numpy() - ref)
        out[o] = float(err[ok].mean())
        if o == "u":
            out["atm_u"] = float(err[ok & (np.abs(x) <= 0.05)].mean())
            at0 = ok & (x == 0) & (tau > 0.05)
            out["time_value_ratio"] = float(pred[o].to_numpy()[at0].mean() / ref[at0].mean())
        if o == "k_gamma":
            out["k_gamma_x_le_-1p5"] = float(err[ok & (x <= -1.5)].mean())
            out["k_gamma_x_gt_-1p5"] = float(err[ok & (x > -1.5)].mean())
    print("path", iteration, flush=True)
    return iteration, out


def cmd_path(threads: int) -> None:
    EVAL.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(threads) as pool:
        done = dict(pool.map(_path_one, _path_checkpoints().items()))
    (EVAL / "path.json").write_text(json.dumps(done), encoding="utf-8")


def _path(head: Rows) -> dict[str, Any]:
    """The saved path with the training loss and whether each rule would hold at that point.

    Not a verdict: the rules name ``final``. It exists because the K*Gamma margin turned out to
    move far more between checkpoints than it is wide.
    """
    points = json.loads((EVAL / "path.json").read_text(encoding="utf-8"))
    losses = _training()["full"]["lbfgs_loss_at_iteration"]
    base = {o: head.mae("base_bs", o, head.slices["headline"]) for o in OUTPUTS}
    base_atm = head.mae("base_bs", "u", head.slices["atm"])
    for iteration, row in points.items():
        row["loss"] = losses[iteration]
        row["rule1_pass"] = all(row[o] < base[o] for o in OUTPUTS)  # type: ignore[operator]
        row["rule2_pass"] = 0.8 <= row["time_value_ratio"] <= 1.2 and row["atm_u"] <= base_atm
    mask = head.slices["headline"] & head.ok["k_gamma"]
    return {
        "note": "added after review; the rules name final only; the split at x = -1.5 is post hoc",
        "sqrt_nu_base": base
        | {
            "atm_u": base_atm,
            "k_gamma_x_le_-1p5": head.mae("base_bs", "k_gamma", mask & (head.x <= -1.5)),
            "k_gamma_x_gt_-1p5": head.mae("base_bs", "k_gamma", mask & (head.x > -1.5)),
        },
        "by_lbfgs_iteration": points,
    }


# -------------------------------------------------------------------------------- the bases


def _iv_price(branch: torch.Tensor, trunk: torch.Tensor) -> torch.Tensor:
    """B13's ``iv`` base: Black-Scholes at w = theta tau + (nu - theta)(1 - e^{-kappa tau})/kappa.

    Only called on tau > 0 rows.
    """
    kappa, theta, r = branch[:, 0], branch[:, 1], branch[:, 4]
    x, nu, tau = trunk[:, 0], trunk[:, 1], trunk[:, 2]
    w = theta * tau + (nu - theta) * -torch.expm1(-kappa * tau) / kappa
    s = torch.sqrt(w)
    d1 = (x + r * tau + w / 2) / s
    return torch.exp(x) * torch.special.ndtr(d1) - torch.exp(-r * tau) * torch.special.ndtr(d1 - s)


def _base_greeks(name: str, table: pl.DataFrame) -> pl.DataFrame:
    """Untrained base on the rows of ``table``: src's own ``base_value`` for the sqrt(nu) base."""
    if float(table["tau"].min()) <= 0:  # type: ignore[arg-type]
        raise RuntimeError("base Greeks assume tau > 0")
    model = DeepONet(DeepONetConfig(base="black_scholes"))
    u_fn = model.base_value if name == "bs" else _iv_price
    branch = torch.tensor(table.select(BRANCH).to_numpy().copy())
    trunk = torch.tensor(table.select(TRUNK).to_numpy().copy())
    parts = [greeks(u_fn, branch[i : i + 65536], trunk[i : i + 65536])
             for i in range(0, len(branch), 65536)]  # fmt: skip
    return pl.DataFrame(
        {
            f"base_{name}:{o}": torch.cat([p[k] for p in parts]).numpy()
            for k, o in enumerate(OUTPUTS)
        }
    )


def _frame(grid: str) -> pl.DataFrame:
    rows = EVAL / "rows"
    table = pl.read_parquet(rows / f"{grid}_table.parquet")
    parts = [pl.read_parquet(p) for p in sorted(rows.glob(f"{grid}_*.parquet"))
             if not p.stem.endswith("_table")]  # fmt: skip
    return pl.concat([table, *parts, *[_base_greeks(b, table) for b in BASES]], how="horizontal")


# -------------------------------------------------------------------------------- summarize


class Rows:
    """Columns of one grid as numpy, with tau > 0 and accepted-label masks."""

    def __init__(self, grid: str) -> None:
        self.frame = _frame(grid)
        self.x, self.nu, self.tau, self.r = (
            self.frame[c].to_numpy() for c in ("x", "nu", "tau", "r")
        )
        self.ref = {o: self.frame[f"ref_{o}"].to_numpy() for o in OUTPUTS}
        self.ok = {o: self.frame[f"st_{o}"].to_numpy() == "accepted" for o in OUTPUTS}
        self.models = [m for m in MODELS if f"{m}:u" in self.frame.columns]
        pos, ax = self.tau > 0, np.abs(self.x)
        self.slices = {
            "headline": pos,
            "atm": pos & (ax <= 0.05),
            "atm_tau_gt_0p05": pos & (ax <= 0.05) & (self.tau > 0.05),
            "wings": pos & (ax > 0.05),
            "deep_wings_abs_x_ge_1p5": pos & (ax >= 1.5),
            "deep_left_x_le_-1p5": pos & (self.x <= -1.5),
            "deep_right_x_ge_1p5": pos & (self.x >= 1.5),
            "low_variance": pos & (self.nu <= 0.04),
            "high_variance": pos & (self.nu >= 0.30),
            "short_tau_le_0p05": pos & (self.tau <= 0.05),
        }

    def err(self, model: str, o: str) -> np.ndarray:
        return np.abs(self.frame[f"{model}:{o}"].to_numpy() - self.ref[o])

    def mae(self, model: str, o: str, mask: np.ndarray) -> float | None:
        m = mask & self.ok[o]
        return float(self.err(model, o)[m].mean()) if m.any() else None


def _scores(d: Rows) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name, mask in d.slices.items():
        entry: dict[str, Any] = {}
        for o in OUTPUTS:
            m = mask & d.ok[o]
            if not m.any():
                continue
            entry[o] = {"rows": int(m.sum())}
            for model in d.models:
                e = d.err(model, o)[m]
                entry[o][model] = [float(e.mean()), float(e.max())]
        out[name] = entry
    return out


def _paired(d: Rows) -> dict[str, Any]:
    """Share of matched rows where the full run's absolute error is strictly smaller."""
    out: dict[str, Any] = {}
    for other in ("run_b", "base_bs", "base_iv", "adam_end", "pilot_final"):
        if other not in d.models:
            continue
        for name in ("headline", "atm", "wings"):
            for o in OUTPUTS:
                m = d.slices[name] & d.ok[o]
                a, b = d.err("final", o)[m], d.err(other, o)[m]
                out.setdefault(other, {}).setdefault(name, {})[o] = [
                    float((a < b).mean()),
                    float((a > b).mean()),
                ]
    return out


def _time_value(d: Rows) -> dict[str, Any]:
    pay = np.where(d.x > 0, np.expm1(d.x), 0.0)
    out: dict[str, Any] = {}
    for tag, mask in (("tau_gt_0p05", d.tau > 0.05), ("all_tau_gt_0", d.tau > 0)):
        m = (d.x == 0) & mask & d.ok["u"]
        label = d.ref["u"][m] - pay[m]
        entry: dict[str, Any] = {"rows": int(m.sum()), "label_mean": float(label.mean())}
        for model in d.models:
            tv = d.frame[f"{model}:u"].to_numpy()[m] - pay[m]
            entry[model] = {
                "mean": float(tv.mean()),
                "ratio_of_means": float(tv.mean() / label.mean()),
                "median_ratio": float(np.median(tv / label)),
                "ratio_min_max": [float((tv / label).min()), float((tv / label).max())],
            }
        out[tag] = entry
    return out


def _bounds(d: Rows) -> dict[str, Any]:
    """Counts on all rows. Lower bound is the discounted max(e^x - e^{-r tau}, 0), upper is e^x."""
    disc = np.maximum(np.exp(d.x) - np.exp(-d.r * d.tau), 0.0)
    spec = np.maximum(np.expm1(d.x), 0.0)
    out: dict[str, Any] = {"rows": d.frame.height}
    for model in d.models:
        u = d.frame[f"{model}:u"].to_numpy()
        delta = d.frame[f"{model}:delta"].to_numpy()
        kg = d.frame[f"{model}:k_gamma"].to_numpy()
        entry: dict[str, Any] = {}
        for name, amount in (
            ("below_discounted", disc - u),
            ("below_payoff", spec - u),
            ("above_spot", u - np.exp(d.x)),
            ("negative_price", -u),
        ):
            entry[name] = {
                "gt_1e-12": int((amount > 1e-12).sum()),
                "gt_1e-3": int((amount > 1e-3).sum()),
                "max": float(amount.max()),
            }
        entry["delta_outside_0_1"] = int(((delta < -1e-12) | (delta > 1 + 1e-12)).sum())
        entry["k_gamma_lt_-1e-9"] = int((kg < -1e-9).sum())
        entry["k_gamma_lt_-0p01"] = int((kg < -0.01).sum())
        entry["min_k_gamma"] = float(kg.min())
        out[model] = entry
    return out


X_BINS = (-2.0, -1.5, -0.7, -0.3, -0.05, 0.05, 0.3, 0.7, 1.5, 2.0)
NU_BINS = (0.0, 0.04, 0.14, 0.27, 9.0)
TAU_BINS = (0.0, 0.05, 0.25, 0.5, 9.0)


def _bins(values: np.ndarray, edges: tuple[float, ...], *, symmetric: bool) -> list[Any]:
    """(label, mask) pairs covering the range once. The middle x bin is the ATM band |x| <= 0.05."""
    out = []
    for i, (lo, hi) in enumerate(zip(edges[:-1], edges[1:], strict=True)):
        if symmetric:
            if lo < 0 < hi:
                mask = np.abs(values) <= hi + 1e-12
                label = f"[{lo},{hi}]"
            elif hi < 0:
                mask = (values >= lo - 1e-12 if i == 0 else values > lo) & (values <= hi)
                if hi == -0.05:
                    mask = (values > lo) & (values < hi - 1e-12)
                label = f"({lo},{hi}]" if hi != -0.05 else f"({lo},{hi})"
            else:
                mask = (values > lo + 1e-12) & (values <= hi + 1e-12)
                label = f"({lo},{hi}]"
        else:
            mask = (values > lo) & (values <= hi)
            label = f"({lo},{hi if hi < 9 else 'inf'}]"
        out.append((label, mask))
    return out


def _where(d: Rows) -> dict[str, Any]:
    """MAE of base and trained model in x, nu and tau, and their crosses (headline grid).

    Each cell is [rows, sqrt(nu) base MAE, trained MAE]. Cells are cut on inputs only, so they do
    not select on either error. ``by_base_error`` does select on the base's error (a cell of rows
    where the base happens to be exact can only look worse after any change), so it is read
    together with the input cuts, never alone.
    """
    head = d.slices["headline"]
    cuts = {
        "x": _bins(d.x, X_BINS, symmetric=True),
        "nu": _bins(d.nu, NU_BINS, symmetric=False),
        "tau": _bins(d.tau, TAU_BINS, symmetric=False),
    }
    for name, items in cuts.items():
        cover = np.sum([m for _, m in items], axis=0)
        if not (cover[head] == 1).all():
            raise RuntimeError(f"{name} bins do not partition the headline rows")

    def cell(mask: np.ndarray, o: str) -> list[Any] | None:
        m = mask & head & d.ok[o]
        if not m.any():
            return None
        return [int(m.sum()), d.mae("base_bs", o, m), d.mae("final", o, m)]

    out: dict[str, Any] = {}
    for o in OUTPUTS:
        res: dict[str, Any] = {n: {k: cell(m, o) for k, m in items} for n, items in cuts.items()}
        for a, b in (("x", "tau"), ("x", "nu"), ("nu", "tau")):
            res[f"{a}_by_{b}"] = {
                ka: {kb: cell(ma & mb, o) for kb, mb in cuts[b]} for ka, ma in cuts[a]
            }
        eb, et = d.err("base_bs", o), d.err("final", o)
        m = head & d.ok[o]
        net = float((et - eb)[m].sum())
        by_err = {}
        for lo, hi in ((0.0, 1e-5), (1e-5, 1e-4), (1e-4, 1e-3), (1e-3, 1e-2), (1e-2, np.inf)):
            s = m & (eb >= lo) & (eb < hi)
            if s.any():
                by_err[f"[{lo:g},{hi:g})"] = {
                    "rows": int(s.sum()),
                    "base_mae": float(eb[s].mean()),
                    "trained_mae": float(et[s].mean()),
                    "frac_improved": float((et[s] < eb[s]).mean()),
                    "share_of_net_change": float((et - eb)[s].sum() / net),
                }
        res["by_base_error"] = by_err
        res["rows_improved"] = float((et[m] < eb[m]).mean())
        out[o] = res
    return out


def _robustness(d: Rows, draws: int = 10_000) -> dict[str, Any]:
    """How much the headline margins depend on which parameter vectors the grid happens to hold.

    Added after the verdict was read, because the K*Gamma margin is narrow; it changes no rule.
    Resamples the 256 vectors (rows within a vector are not independent) and says nothing about
    another training seed.
    """
    vector = d.frame["point_id"].str.extract(r"-(v\d+)-s", 1).to_numpy()
    _, index = np.unique(vector, return_inverse=True)
    out: dict[str, Any] = {}
    picks = np.random.default_rng(0).integers(0, index.max() + 1, (draws, index.max() + 1))
    for other, name in ((b, n) for b in ("base_bs", "base_iv") for n in ("headline", "wings")):
        for o in OUTPUTS:
            m = d.slices[name] & d.ok[o]
            diff = np.bincount(index[m], (d.err("final", o) - d.err(other, o))[m])
            base = np.bincount(index[m], d.err(other, o)[m])
            ratio = 1 + diff[picks].sum(1) / base[picks].sum(1)
            key = other if name == "headline" else f"{other}_wings"
            out.setdefault(key, {})[o] = {
                "trained_over_base": float(1 + diff.sum() / base.sum()),
                "resampled_2p5_97p5": [float(v) for v in np.quantile(ratio, [0.025, 0.975])],
                "share_of_draws_trained_lower": float((ratio < 1).mean()),
                "vectors_trained_lower": int((diff < 0).sum()),
                "vectors": diff.size,
            }
    inner = d.slices["headline"] & (d.x > -1.5) & d.ok["k_gamma"]
    out["post_hoc_k_gamma_without_x_le_-1p5"] = [d.mae("final", "k_gamma", inner),
                                        d.mae("base_bs", "k_gamma", inner),
                                        d.mae("base_iv", "k_gamma", inner)]  # fmt: skip
    return out


def _dense(d: Rows) -> dict[str, Any]:
    atm = d.slices["atm"]
    at0 = (d.x == 0) & d.ok["delta"] & (d.tau > 0)
    out: dict[str, Any] = {}
    for model in d.models:
        e = d.err(model, "delta")
        out[model] = {
            "atm_mae": {o: d.mae(model, o, atm) for o in OUTPUTS},
            "median_delta_error_at_x0": float(np.median(e[at0])),
            "median_delta_error_abs_x_le_0p05": float(np.median(e[atm & d.ok["delta"]])),
        }
    return out


def _cards() -> dict[str, Any]:
    out: dict[str, Any] = {}
    for stage in ("final", "adam_end"):
        for grid in ("headline", "dense_strike"):
            path = EVAL / f"{stage}_{grid}" / f"scorecard_{grid}.json"
            card = json.loads(path.read_text(encoding="utf-8"))
            slices: dict[str, Any] = {}
            for s in card["slices"]:
                if s["eligible"] and s["slice"] in ("headline", "atm", "wings", "low_variance"):
                    slices.setdefault(s["slice"], {})[s["output"]] = {
                        k: s[k] for k in ("eligible", "failed", "mae", "rmse", "p95", "max")
                    }
            shape = card["shape"]
            out[f"{stage}/{grid}"] = {
                "slices": slices,
                "shape": {
                    k: shape[k]
                    for k in (
                        "negative_gamma_count",
                        "min_k_gamma",
                        "price_violations",
                        "delta_violations",
                        "decreasing_segments",
                        "nonconvex_segments",
                        "finite_prices",
                    )  # fmt: skip
                },
            }
    return out


def _check_committed(d: Rows) -> dict[str, float]:
    """Recomputed rows must reproduce committed MAEs (5 significant digits in those files)."""
    b05 = json.loads((PHASE_B / "B05_evidence.json").read_text(encoding="utf-8"))
    b05m = json.loads((PHASE_B / "B05M_evidence.json").read_text(encoding="utf-8"))
    b13 = json.loads((PHASE_B / "B13_evidence.json").read_text(encoding="utf-8"))
    theirs: list[tuple[str, str, str, float]] = []
    for key, model in (("B/final/headline", "run_b"),):
        card = b05["scorecards"][key]["slices"]
        theirs += [(model, s, o, card[s][o]["mae"]) for s in ("headline", "atm") for o in OUTPUTS]
    for key, model in (("bs/final/headline", "pilot_final"),
                       ("bs/adam_end/headline", "pilot_adam_end")):  # fmt: skip
        card = b05m["scorecards"][key]["slices"]
        theirs += [(model, s, o, card[s][o]["mae"]) for s in ("headline", "atm") for o in OUTPUTS]
    for name in BASES:
        entry = b13["grids"]["headline"][name]
        theirs += [(f"base_{name}", s, o, entry[o][s]["mae"])
                   for s in ("headline", "atm") for o in OUTPUTS]  # fmt: skip
    gaps = [abs(d.mae(m, o, d.slices[s]) / v - 1) for m, s, o, v in theirs]  # type: ignore[operator]
    if max(gaps) > 1e-3:
        raise RuntimeError(f"recomputed rows disagree with committed evidence: {max(gaps)}")
    return {"comparisons": len(gaps), "max_relative_gap": max(gaps)}


def _training() -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name, path in (("full", FULL), ("pilot", PILOT), ("run_b", RUN_B)):
        summary = json.loads((path / "summary.json").read_text(encoding="utf-8"))
        hist = json.loads((path / "history.json").read_text(encoding="utf-8"))
        segs = hist["lbfgs_segments"]
        losses = {str(s["iterations_before"]): s["loss_at_segment_start"] for s in segs}
        losses[str(segs[-1]["iterations_after"])] = summary["phases"]["final"]["total"]
        out[name] = {
            "phases": summary["phases"],
            "lbfgs_loss_at_iteration": losses,
            "segments_without_loss_decrease": summary["lbfgs"]["segments_without_loss_decrease"],
            "closures": summary["counters"]["lbfgs_closures"],
            "elapsed_min": summary["wall"]["elapsed_s"] / 60,
            "torch": summary["environment"]["torch"],
            "device": summary["config"]["device"],
            "config_sha256": summary["config_sha256"],
        }
    return out


def _jumps() -> dict[str, Any]:
    out = {}
    for stage in ("final", "adam_end"):
        j = json.loads((EVAL / f"jump_{stage}.json").read_text(encoding="utf-8"))
        out[stage] = {
            "max_abs_jump_by_eps": {
                f"{e:.0e}": max(j["max_err"][s][i] for s in j["max_err"])
                for i, e in enumerate(j["epsilons"])
            },
            "all_within_tolerance": j["all_within_tolerance"],
        }
    return out


def _verdict(head: Rows) -> dict[str, Any]:
    """C01's two rules at ``final``, against the sqrt(nu) base on the same rows."""
    s = head.slices
    off = {
        o: [head.mae("final", o, s["headline"]), head.mae("base_bs", o, s["headline"])]
        for o in OUTPUTS
    }
    tv = _time_value(head)["tau_gt_0p05"]["final"]["ratio_of_means"]
    atm = [head.mae("final", "u", s["atm"]), head.mae("base_bs", "u", s["atm"])]
    rule1 = all(a < b for a, b in off.values())  # type: ignore[operator]
    rule2 = 0.8 <= tv <= 1.2 and atm[0] <= atm[1]  # type: ignore[operator]
    return {
        "rule1_off_money_trained_vs_base": off,
        "rule1_pass": rule1,
        "rule2_time_value_ratio": tv,
        "rule2_atm_price_trained_vs_base": atm,
        "rule2_pass": rule2,
        "pass": rule1 and rule2,
    }


def _round(obj: Any) -> Any:
    if isinstance(obj, float):
        return float(f"{obj:.4e}") if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _round(v) for k, v in obj.items()}
    return [_round(v) for v in obj] if isinstance(obj, list | tuple) else obj


def cmd_summarize() -> None:
    head, dense = Rows("headline"), Rows("dense_strike")
    evidence = {
        "label": "V2-B full length: ONE seed (17), trained on CUDA, scored on the Mac CPU float64",
        "rules_commit": "c232688",
        "cell_format": {
            "scores": "[mae, max]",
            "where": "[rows, sqrt-nu base mae, trained mae]",
            "paired": "[share full run better, share worse]",
        },  # fmt: skip
        "verdict": _verdict(head),
        "scores_headline_grid": _scores(head),
        "time_value_x0": _time_value(head),
        "paired": _paired(head),
        "bounds_headline_grid": _bounds(head),
        "dense_strike": _dense(dense),
        "where": _where(head),
        "lbfgs_path": _path(head),
        "vector_resampling": _robustness(head),
        "scorecards_full_run": _cards(),
        "rows_vs_committed_evidence": _check_committed(head),
        "training": _training(),
        "a1_jump": _jumps(),
    }
    EVIDENCE.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(_round(evidence), sort_keys=True, separators=(",", ":"), allow_nan=False)
    EVIDENCE.write_text(text + "\n", encoding="utf-8")
    print(f"evidence: {EVIDENCE.stat().st_size} bytes")
    for key in evidence:
        if key in (
            "where",
            "lbfgs_path",
            "scorecards_full_run",
            "training",
            "label",
            "rules_commit",
        ):
            continue
        print(key, json.dumps(_round(evidence[key])))
    print("training", json.dumps(_round(evidence["training"])))
    where = evidence["where"]
    for o, res in where.items():
        print(o, "rows improved", res["rows_improved"])
        for name, table in res.items():
            if name != "rows_improved":
                print(" ", name, json.dumps(_round(table)))


# ----------------------------------------------------------------------------------- verify


def _own_greeks(ckpt: Path, branch: torch.Tensor, trunk: torch.Tensor) -> np.ndarray:
    """(u, Delta, K*Gamma) of a checkpoint by this script's own forward pass and autograd."""
    payload = torch.load(ckpt, map_location="cpu", weights_only=False)
    model = DeepONet(DeepONetConfig(**payload["config"]["model"]))
    model.load_state_dict(payload["model"])
    model.eval()
    out = np.empty((3, len(trunk)))
    for i in range(0, len(trunk), 8192):
        t = trunk[i : i + 8192].clone().requires_grad_()
        u = model(branch[i : i + 8192], t)
        (du,) = torch.autograd.grad(u.sum(), t, create_graph=True)
        (d2u,) = torch.autograd.grad(du[:, 0].sum(), t)
        e = torch.exp(-t[:, 0].detach())
        ux, uxx = du[:, 0].detach(), d2u[:, 0]
        out[:, i : i + 8192] = torch.stack([u.detach(), e * ux, e * e * (uxx - ux)]).numpy()
    return out


def cmd_verify() -> None:
    """Second route for the verdict numbers: nothing from ``predict``, ``pde`` or ``scorecard``."""
    table = _queries_and_labels("headline")
    branch = torch.tensor(table.select(BRANCH).to_numpy().copy())
    trunk = torch.tensor(table.select(TRUNK).to_numpy().copy())
    x, nu, tau, r = (table[c].to_numpy() for c in ("x", "nu", "tau", "r"))
    out = _own_greeks(CHECKPOINTS["final"], branch, trunk)

    s = np.sqrt(nu * tau)
    d1 = (x + (r + nu / 2) * tau) / s
    cdf = np.vectorize(lambda z: 0.5 * math.erfc(-z / math.sqrt(2)))
    base = np.stack([
        np.exp(x) * cdf(d1) - np.exp(-r * tau) * cdf(d1 - s),
        cdf(d1),
        np.exp(-d1 * d1 / 2) / math.sqrt(2 * math.pi) / (np.exp(x) * s),
    ])  # fmt: skip

    stored = json.loads(EVIDENCE.read_text(encoding="utf-8"))["verdict"]
    atm = np.abs(x) <= 0.05
    gaps = []
    for k, o in enumerate(OUTPUTS):
        ref = table[f"ref_{o}"].to_numpy()
        ok = (table[f"st_{o}"].to_numpy() == "accepted") & (tau > 0)
        mine = [float(np.abs(v[k] - ref)[ok].mean()) for v in (out, base)]
        theirs = stored["rule1_off_money_trained_vs_base"][o]
        gaps += [abs(a / b - 1) for a, b in zip(mine, theirs, strict=True)]
        print(f"{o}: headline trained {mine[0]:.5e} base {mine[1]:.5e}")
        if o == "u":
            mine_atm = [float(np.abs(v[0] - ref)[ok & atm].mean()) for v in (out, base)]
            theirs = stored["rule2_atm_price_trained_vs_base"]
            gaps += [abs(a / b - 1) for a, b in zip(mine_atm, theirs, strict=True)]
            print(f"ATM price trained {mine_atm[0]:.5e} base {mine_atm[1]:.5e}")
            m = ok & (x == 0) & (tau > 0.05)
            ratio = float(out[0][m].mean() / ref[m].mean())
            gaps.append(abs(ratio / stored["rule2_time_value_ratio"] - 1))
            print(f"time value ratio at x = 0: {ratio:.5f} on {int(m.sum())} rows")
    path = json.loads(EVIDENCE.read_text(encoding="utf-8"))["lbfgs_path"]["by_lbfgs_iteration"]
    ref = table["ref_k_gamma"].to_numpy()
    ok = (table["st_k_gamma"].to_numpy() == "accepted") & (tau > 0)
    for iteration in ("4250", "4750"):
        kg = _own_greeks(_path_checkpoints()[iteration], branch, trunk)[2]
        mine = float(np.abs(kg - ref)[ok].mean())
        gaps.append(abs(mine / path[iteration]["k_gamma"] - 1))
        print(f"k_gamma at L-BFGS {iteration}: {mine:.5e}")
    print(f"max relative gap to the evidence file (5 digits): {max(gaps):.1e}")
    if max(gaps) > 1e-4:
        raise RuntimeError("second route disagrees with the evidence")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("stage", choices=("evals", "rows", "path", "summarize", "verify"))
    parser.add_argument("--threads", type=int, default=5)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    if args.stage == "evals":
        cmd_evals(args.threads)
    elif args.stage == "rows":
        cmd_rows()
    elif args.stage == "path":
        cmd_path(args.threads)
    elif args.stage == "summarize":
        cmd_summarize()
    else:
        cmd_verify()


if __name__ == "__main__":
    main()

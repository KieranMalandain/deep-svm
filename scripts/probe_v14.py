"""C05: score v1.4 and V2-B's extra seeds by the rules fixed before they were trained.

The rules are in ``docs/campaigns/2026-12-v1y/tasks/C05.md``. This tool was written and tested on
runs that already existed (V2-B seed 17 and scratch weights), before any of the three new runs
reached the Mac, so nothing in it can have been fitted to them.

It follows ``probe_v2b_production.py`` (C01) on the same rows and masks: the headline validation
grid, accepted labels, tau > 0, checkpoints read by path, ``sealed_inputs`` never opened. Each
untrained base is src's own ``base_value``, which is exactly what the trained model adds its
correction to. Every call scores V2-B seed 17 and both bases again and compares them with the
committed C01 and B13 numbers, so a change in rows, masks or code stops the run.

One process per checkpoint, one thread each. Every row is scored; nothing is subsampled.

    uv run python scripts/probe_v14.py                  # the three C05 runs, from the worktree root

Options: ``--runs-dir`` (where the three new runs are), ``--v14`` / ``--v2b`` (explicit run
directories instead), ``--data`` (the data directory, when the checkout has no labels),
``--reproduce-only`` (no new runs: check the committed numbers and stop).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import multiprocessing as mp
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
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
CAMPAIGN = ROOT / "docs/campaigns/2026-12-v1y/results"
C01 = CAMPAIGN / "C01_evidence.json"
B13 = ROOT / "docs/campaigns/2026-12-phase-b/results/B13_evidence.json"
RUNS = Path.home() / "deep-svm-runs/colab"
PARENT = RUNS / "v0.3.0rc4/baseline_b_bs"
NEW_RUNS = RUNS / "v1.4.0rc1"
OUTPUTS = ("u", "delta", "k_gamma")
BRANCH = ("kappa", "theta", "sigma", "rho", "r")
TRUNK = ("x", "nu", "tau")
BASES = {"bs": "black_scholes", "iv": "integrated_variance"}
# The five columns of roadmap section 2, as (key, output, slice).
COLUMNS = (
    ("u", "u", "headline"),
    ("delta", "delta", "headline"),
    ("k_gamma", "k_gamma", "headline"),
    ("atm_u", "u", "atm"),
    ("atm_delta", "delta", "atm"),
)
NAMES = {
    "u": "Price",
    "delta": "Delta",
    "k_gamma": "KΓ",
    "atm_u": "Price ATM",
    "atm_delta": "Delta ATM",
}
C01_COLUMNS = ("u", "delta", "k_gamma")  # C01 rule 1 is the three headline columns
V14_OVER_PARENT = 0.75  # C05 rule 2: at least 25% lower
TIME_VALUE = (0.8, 1.2)  # C01 rule 2


# ------------------------------------------------------------------------------- the rules
# Pure functions of the scored numbers. A NaN compares False everywhere, so it can never pass.


def lower_on(model: dict[str, float], base: dict[str, float], columns: tuple[str, ...]) -> bool:
    return all(model[c] < base[c] for c in columns)


def rule_v14_base(model: dict[str, float], base: dict[str, float]) -> dict[str, Any]:
    """C05 rule 1: lower MAE than the untrained integrated-variance base on all five columns."""
    rows = {k: [model[k], base[k], model[k] < base[k]] for k, _, _ in COLUMNS}
    return {"columns": rows, "pass": all(v[2] for v in rows.values())}


def rule_v14_parent(model: dict[str, float], parent: dict[str, float]) -> dict[str, Any]:
    """C05 rule 2: headline price, Delta and K-Gamma each at least 25% lower than V2-B seed 17."""
    rows = {
        k: [model[k], parent[k], model[k] / parent[k], model[k] <= V14_OVER_PARENT * parent[k]]
        for k in C01_COLUMNS
    }
    return {"columns": rows, "pass": all(v[3] for v in rows.values())}


def rule_c01(model: dict[str, float], base: dict[str, float]) -> dict[str, Any]:
    """C01's two rules (C05 rule 3), against the untrained sqrt(nu) base."""
    rows = {k: [model[k], base[k], model[k] < base[k]] for k in C01_COLUMNS}
    one = all(v[2] for v in rows.values())
    ratio = model["time_value_ratio"]
    two = TIME_VALUE[0] <= ratio <= TIME_VALUE[1] and model["atm_u"] <= base["atm_u"]
    return {
        "columns": rows,
        "time_value_ratio": ratio,
        "atm_price": [model["atm_u"], base["atm_u"]],
        "rule1_pass": one,
        "rule2_pass": two,
        "pass": one and two,
    }


def all_seeds(passes: dict[int, bool]) -> str:
    """Three-seed verdict: one failure settles it, a pass needs seeds 17, 29 and 43."""
    if not all(passes.values()):
        return "FAIL"
    return "PASS" if {17, 29, 43} <= set(passes) else "INCOMPLETE"


# ------------------------------------------------------------------------------- the rows


def load_table(data: Path) -> pl.DataFrame:
    """Headline queries joined to their labels, the same join for every model."""
    run = label_config()
    suite = load_validation(data / "p03_frozen", run.target.manifest)
    queries = suite.headline.queries(range(0, suite.headline.points.shape[0]))
    labels = read_grid_labels(data / "a02_labels", "headline").select(
        "suite_hash", "point_id",
        *[pl.col(o).alias(f"ref_{o}") for o in OUTPUTS],
        *[pl.col(f"{o}_status").alias(f"st_{o}") for o in OUTPUTS],
    )  # fmt: skip
    out = queries.join(labels, on=["suite_hash", "point_id"], how="left", maintain_order="left")
    if out.height != queries.height or out["st_u"].null_count():
        raise RuntimeError("labels do not cover the queries one to one")
    if float(out["tau"].min()) <= 0:  # type: ignore[arg-type]
        raise RuntimeError("the headline grid must have tau > 0")
    return out


def base_values(table: pl.DataFrame, base: str) -> dict[str, np.ndarray]:
    model = DeepONet(DeepONetConfig(base=base))
    branch = torch.tensor(table.select(BRANCH).to_numpy().copy())
    trunk = torch.tensor(table.select(TRUNK).to_numpy().copy())
    parts = [greeks(model.base_value, branch[i : i + 65536], trunk[i : i + 65536])
             for i in range(0, len(branch), 65536)]  # fmt: skip
    return {o: torch.cat([p[k] for p in parts]).numpy() for k, o in enumerate(OUTPUTS)}


class Rows:
    """Labels, inputs, masks and both untrained bases on the headline grid."""

    def __init__(self, data: Path) -> None:
        self.table = load_table(data)
        self.x, self.nu, self.tau, self.r = (
            self.table[c].to_numpy() for c in ("x", "nu", "tau", "r")
        )
        self.ref = {o: self.table[f"ref_{o}"].to_numpy() for o in OUTPUTS}
        self.ok = {o: self.table[f"st_{o}"].to_numpy() == "accepted" for o in OUTPUTS}
        pos, ax = self.tau > 0, np.abs(self.x)
        self.slices = {
            "headline": pos,
            "atm": pos & (ax <= 0.05),
            "wings": pos & (ax > 0.05),
            "low_variance": pos & (self.nu <= 0.04),
            "short_tau_le_0p05": pos & (self.tau <= 0.05),
            "deep_wings_abs_x_ge_1p5": pos & (ax >= 1.5),
            "deep_left_x_le_-1p5": pos & (self.x <= -1.5),
            "deep_right_x_ge_1p5": pos & (self.x >= 1.5),
        }
        self.bases = {name: base_values(self.table, base) for name, base in BASES.items()}

    def score(self, pred: dict[str, np.ndarray]) -> dict[str, Any]:
        """Everything reported for one set of predictions. Bases go through this too."""
        err = {o: np.abs(pred[o] - self.ref[o]) for o in OUTPUTS}

        def mean(o: str, mask: np.ndarray) -> float:
            m = mask & self.ok[o]
            return float(err[o][m].mean()) if m.any() else math.nan

        cols = {k: mean(o, self.slices[s]) for k, o, s in COLUMNS}
        at0 = self.ok["u"] & (self.x == 0) & (self.tau > 0.05)
        cols["time_value_ratio"] = float(pred["u"][at0].mean() / self.ref["u"][at0].mean())
        # The split at -1.5 was chosen after seeing V2-B seed 17. It is not a rule.
        cols["k_gamma_x_le_-1p5"] = mean("k_gamma", self.slices["headline"] & (self.x <= -1.5))
        cols["k_gamma_x_gt_-1p5"] = mean("k_gamma", self.slices["headline"] & (self.x > -1.5))

        slices: dict[str, Any] = {}
        for name, mask in self.slices.items():
            for o in OUTPUTS:
                m = mask & self.ok[o]
                if m.any():
                    e = err[o][m]
                    slices.setdefault(name, {})[o] = [float(e.mean()), float(e.max()), int(m.sum())]

        improved: dict[str, Any] = {}
        for base, values in self.bases.items():
            entry = improved.setdefault(base, {})
            for key, o, s in (*COLUMNS, *((f"wings_{o}", o, "wings") for o in OUTPUTS)):
                m = self.slices[s] & self.ok[o]
                theirs = np.abs(values[o] - self.ref[o])[m]
                entry[key] = float((err[o][m] < theirs).mean())
        return {"cols": cols, "slices": slices, "improved": improved, "bounds": self.bounds(pred)}

    def bounds(self, pred: dict[str, np.ndarray]) -> dict[str, Any]:
        """Counts on all rows. Lower bound is max(e^x - e^{-r tau}, 0), upper is e^x."""
        u, delta, kg = (pred[o] for o in OUTPUTS)
        disc = np.maximum(np.exp(self.x) - np.exp(-self.r * self.tau), 0.0)
        spec = np.maximum(np.expm1(self.x), 0.0)
        out: dict[str, Any] = {}
        for name, amount in (
            ("below_discounted", disc - u),
            ("below_payoff", spec - u),
            ("above_spot", u - np.exp(self.x)),
            ("negative_price", -u),
        ):
            out[name] = {
                "gt_1e-12": int((amount > 1e-12).sum()),
                "gt_1e-3": int((amount > 1e-3).sum()),
                "max": float(amount.max()),
            }
        out["delta_outside_0_1"] = int(((delta < -1e-12) | (delta > 1 + 1e-12)).sum())
        out["k_gamma_lt_-1e-9"] = int((kg < -1e-9).sum())
        out["k_gamma_lt_-0p01"] = int((kg < -0.01).sum())
        out["min_k_gamma"] = float(kg.min())
        out["non_finite"] = int(sum((~np.isfinite(pred[o])).sum() for o in OUTPUTS))
        return out


# ------------------------------------------------------------------------------- the runs


def _json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _gpu(run: Path, done: dict[str, Any], summary: dict[str, Any]) -> dict[str, Any]:
    """The run's GPU from DONE; older runs did not record it, so their session facts are used."""
    if done.get("gpu"):
        keys = ("gpu", "gpu_started", "gpus", "mixed_hardware")
        return {k: done.get(k) for k in keys} | {"source": "DONE"}
    facts = run.parent / "_session/gpu_facts.txt"
    if facts.is_file() and facts.read_text(encoding="utf-8").strip():
        name, source = facts.read_text(encoding="utf-8").split(",")[0].strip(), "_session"
    else:
        name = summary.get("environment", {}).get("cuda_device") or "unknown"
        source = "summary.json"
    return {"gpu": name, "gpu_started": None, "gpus": [name], "mixed_hardware": None,
            "source": source}  # fmt: skip


def open_run(path: Path, role: str) -> dict[str, Any]:
    """One finished, verified run of the expected model. Refuses a wrong or swapped directory."""
    if not (path / "DONE").is_file():
        raise RuntimeError(f"{path.name}: no DONE marker, so the run is not finished and verified")
    done, summary = _json(path / "DONE"), _json(path / "summary.json")
    if done.get("status") != "done" or not done.get("verified"):
        raise RuntimeError(f"{path.name}: DONE says status or verification failed")
    config = summary["config"]
    base = "integrated_variance" if role == "v14" else "black_scholes"
    if config["model"]["base"] != base:
        raise RuntimeError(f"{path.name}: base is {config['model']['base']}, {role} needs {base}")
    seed = int(config["seed"])
    wanted = {"parent": (17,), "v2b": (29, 43), "v14": (17, 29, 43)}[role]
    if seed not in wanted:
        raise RuntimeError(f"{path.name}: seed {seed} is not one of {wanted} for {role}")

    history = _json(path / "history.json")
    segments = history["lbfgs_segments"]
    losses = {int(s["iterations_before"]): s["loss_at_segment_start"] for s in segments}
    last = int(summary["lbfgs"]["iterations"])
    losses[last] = summary["phases"]["final"]["total"]
    ckpts = {int(p.stem.split("_")[-1]): p for p in path.glob("ckpt_lbfgs_*.pt")}
    ckpts = {i: p for i, p in ckpts.items() if i < last}
    ckpts |= {0: path / "ckpt_adam_end.pt", last: path / "ckpt_final.pt"}
    # A file DONE lists but that is not here would silently shorten the path.
    listed = {n for n in done.get("files", {}) if n.startswith("ckpt_lbfgs_")}
    missing = sorted(n for n in listed if not (path / n).is_file())
    if missing:
        raise RuntimeError(f"{path.name}: DONE lists checkpoints that are missing: {missing}")
    for p in ckpts.values():
        expected = done.get("files", {}).get(p.name)
        if expected is None or hashlib.sha256(p.read_bytes()).hexdigest() != expected:
            raise RuntimeError(f"{path.name}/{p.name}: does not match the sha256 in DONE")
    return {
        "key": f"{'v1.4' if role == 'v14' else 'V2-B'} s{seed}",
        "role": role,
        "seed": seed,
        "folder": f"{path.parent.name}/{path.name}",
        "ckpts": dict(sorted(ckpts.items())),
        "final_iteration": last,
        "losses": losses,
        "gpu": _gpu(path, done, summary),
        "facts": {
            "commit": done.get("commit"),
            "config": done.get("config"),
            "config_sha256": summary.get("config_sha256"),
            "seed": seed,
            "torch": summary.get("environment", {}).get("torch"),
            "elapsed_min": summary["wall"]["elapsed_s"] / 60,
            "lbfgs_iterations": last,
            "stopped_early": summary["lbfgs"].get("stopped_early"),
            "segments_without_loss_decrease": summary["lbfgs"].get(
                "segments_without_loss_decrease"
            ),
            "final_loss": summary["phases"]["final"],
        },
    }


_ROWS: Rows | None = None


def _worker(data: Path) -> None:
    global _ROWS
    torch.set_num_threads(1)
    _ROWS = Rows(data)


def _score_checkpoint(job: tuple[str, int, Path]) -> tuple[str, int, dict[str, Any]]:
    key, iteration, ckpt = job
    assert _ROWS is not None
    model, payload = model_from_checkpoint(ckpt)
    pred = predict(model, _ROWS.table, 4096)
    out = _ROWS.score({o: pred[o].to_numpy() for o in OUTPUTS})
    out["base"] = payload["config"]["model"]["base"]
    out["seed"] = payload["config"]["seed"]
    return key, iteration, out


def score_all(
    runs: list[dict[str, Any]], data: Path, procs: int
) -> dict[str, dict[int, dict[str, Any]]]:
    jobs = [(r["key"], i, p) for r in runs for i, p in r["ckpts"].items()]
    out: dict[str, dict[int, dict[str, Any]]] = {r["key"]: {} for r in runs}
    with ProcessPoolExecutor(
        procs, mp_context=mp.get_context("spawn"), initializer=_worker, initargs=(data,)
    ) as pool:
        for n, (key, iteration, scored) in enumerate(pool.map(_score_checkpoint, jobs), 1):
            out[key][iteration] = scored
            print(
                f"scored {n}/{len(jobs)} {key} iteration {iteration}", file=sys.stderr, flush=True
            )
    for r in runs:
        base = "integrated_variance" if r["role"] == "v14" else "black_scholes"
        for iteration, s in out[r["key"]].items():
            if (s["base"], s["seed"]) != (base, r["seed"]):
                raise RuntimeError(f"{r['key']} checkpoint {iteration} is another model or seed")
    return out


# ------------------------------------------------------------------- committed numbers


def check_committed(
    parent: dict[int, dict[str, Any]], bases: dict[str, dict[str, Any]]
) -> dict[str, Any]:
    """Compare V2-B seed 17 and both bases with C01 and B13 (both stored to 5 digits)."""
    c01, b13 = _json(C01), _json(B13)["grids"]["headline"]
    floats: list[tuple[str, float, float]] = []
    counts: list[tuple[str, int, int]] = []
    final = parent[max(parent)]

    models = {"final": final, "base_bs": bases["bs"], "base_iv": bases["iv"]}
    for model, mine in models.items():
        for name, table in mine["slices"].items():
            for o, (mae, worst, rows) in table.items():
                theirs = c01["scores_headline_grid"].get(name, {}).get(o)
                if theirs is None:
                    continue
                floats += [(f"C01 {model} {name} {o} mae", mae, theirs[model][0]),
                           (f"C01 {model} {name} {o} max", worst, theirs[model][1])]  # fmt: skip
                counts.append((f"C01 {name} {o} rows", rows, theirs["rows"]))
        for name, value in mine["bounds"].items():
            theirs = c01["bounds_headline_grid"][model].get(name)
            if isinstance(value, dict):
                counts += [(f"C01 {model} {name} {k}", value[k], theirs[k])
                           for k in ("gt_1e-12", "gt_1e-3")]  # fmt: skip
                floats.append((f"C01 {model} {name} max", value["max"], theirs["max"]))
            elif name == "min_k_gamma":
                floats.append((f"C01 {model} {name}", value, theirs))
            elif theirs is not None:
                counts.append((f"C01 {model} {name}", value, theirs))
        ratio = c01["time_value_x0"]["tau_gt_0p05"][model]["ratio_of_means"]
        floats.append((f"C01 {model} time value", mine["cols"]["time_value_ratio"], ratio))
    for o in OUTPUTS:
        floats.append(
            (
                f"C01 rows improved {o}",
                final["improved"]["bs"][o],
                c01["where"][o]["rows_improved"],
            )
        )

    path = c01["lbfgs_path"]["by_lbfgs_iteration"]
    if {int(i) for i in path} != set(parent):
        raise RuntimeError("seed 17 has different checkpoints from C01's path")
    for i, row in path.items():
        mine = parent[int(i)]["cols"]
        floats += [(f"C01 path {i} {k}", mine[k], row[k]) for k in mine if k in row]
        rule = rule_c01(mine, bases["bs"]["cols"])
        counts += [
            (f"C01 path {i} rule1", rule["rule1_pass"], row["rule1_pass"]),
            (f"C01 path {i} rule2", rule["rule2_pass"], row["rule2_pass"]),
        ]

    renamed = {"x_le_-1.5": "deep_left_x_le_-1p5", "x_ge_1.5": "deep_right_x_ge_1p5"}
    for name in BASES:
        for o in OUTPUTS:
            for b13_slice, theirs in b13[name][o].items():
                slice_name = renamed.get(b13_slice, b13_slice)
                if slice_name not in bases[name]["slices"]:
                    continue
                mae, worst, rows = bases[name]["slices"][slice_name][o]
                label = f"B13 {name} {slice_name} {o}"
                floats += [(f"{label} mae", mae, theirs["mae"]),
                           (f"{label} max", worst, theirs["max"])]  # fmt: skip
                counts.append((f"{label} rows", rows, theirs["rows"]))

    gap, worst_name = max(
        (abs(mine - theirs) / max(abs(theirs), 1e-12), name) for name, mine, theirs in floats
    )
    different = [(n, a, b) for n, a, b in counts if a != b]
    if not gap <= 1e-4 or different:
        raise RuntimeError(
            f"committed numbers not reproduced: gap {gap:.2e} ({worst_name}), {different[:5]}"
        )
    return {
        "floats_compared": len(floats),
        "max_relative_gap": gap,
        "worst": worst_name,
        "counts_and_verdicts_compared": len(counts),
        "counts_that_differ": 0,
    }


# ------------------------------------------------------------------------------- verdicts


def judge(
    runs: list[dict[str, Any]],
    scored: dict[str, dict[int, dict[str, Any]]],
    bases: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    finals = {r["key"]: scored[r["key"]][r["final_iteration"]]["cols"] for r in runs}
    parent = next(r for r in runs if r["role"] == "parent")
    out: dict[str, Any] = {
        "rule1_v14_vs_iv_base": {},
        "rule2_v14_vs_v2b_s17": {},
        "rule3_v2b_c01_rules": {},
        "v2b_s17_c01_rules": rule_c01(finals[parent["key"]], bases["bs"]["cols"]),
    }
    for r in runs:
        key = r["key"]
        if r["role"] == "v14":
            out["rule1_v14_vs_iv_base"][key] = rule_v14_base(finals[key], bases["iv"]["cols"])
            # Rule 2 names seed 17 on both sides.
            if r["seed"] == 17:
                out["rule2_v14_vs_v2b_s17"][key] = rule_v14_parent(
                    finals[key], finals[parent["key"]]
                )
        elif r["role"] == "v2b":
            out["rule3_v2b_c01_rules"][key] = rule_c01(finals[key], bases["bs"]["cols"])
    v14 = {r["seed"]: out["rule1_v14_vs_iv_base"][r["key"]]["pass"] for r in runs
           if r["role"] == "v14"}  # fmt: skip
    v13 = {17: out["v2b_s17_c01_rules"]["pass"]} | {
        r["seed"]: out["rule3_v2b_c01_rules"][r["key"]]["pass"] for r in runs if r["role"] == "v2b"
    }
    out["v1.4_three_seed"] = all_seeds(v14) if v14 else "NOT SCORED"
    out["v1.3_three_seed"] = all_seeds(v13)
    return out


def paths(
    runs: list[dict[str, Any]],
    scored: dict[str, dict[int, dict[str, Any]]],
    bases: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Every saved point, and how many of the last five pass. Not a verdict: rules name final."""
    out: dict[str, Any] = {}
    for r in runs:
        rows = {}
        for i, s in scored[r["key"]].items():
            cols = s["cols"]
            if r["role"] == "v14":
                passes = {"rule1": rule_v14_base(cols, bases["iv"]["cols"])["pass"]}
            else:
                c01 = rule_c01(cols, bases["bs"]["cols"])
                passes = {"rule1": c01["rule1_pass"], "rule2": c01["rule2_pass"]}
            rows[i] = cols | passes | {"loss": r["losses"].get(i)}
        saved = sorted(i for i in rows if i > 0)  # L-BFGS points; final is the last one
        out[r["key"]] = {
            "rows": rows,
            "last_five": saved[-5:],
            "last_five_pass_rule1": sum(rows[i]["rule1"] for i in saved[-5:]),
            "all_saved_pass_rule1": [sum(v["rule1"] for v in rows.values()), len(rows)],
        }
    return out


def v2b_seeds(
    runs: list[dict[str, Any]], scored: dict[str, dict[int, dict[str, Any]]]
) -> dict[str, Any]:
    """Values by seed, mean and range. No significance tests."""
    chosen = sorted((r for r in runs if r["role"] != "v14"), key=lambda r: r["seed"])
    out: dict[str, Any] = {"seeds": [r["seed"] for r in chosen]}
    finals = [scored[r["key"]][r["final_iteration"]]["cols"] for r in chosen]
    for k in finals[0]:
        values = [f[k] for f in finals]
        out[k] = {
            "values": values,
            "mean": float(np.mean(values)),
            "min": min(values),
            "max": max(values),
            "range": max(values) - min(values),
        }
    return out


# --------------------------------------------------------------------------------- tables


def _f(v: float) -> str:
    if v is None or not math.isfinite(v):
        return "–"
    return f"{v:.3e}" if abs(v) < 0.01 else f"{v:.4g}"


def _table(head: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(head) + " |", "|" + " --- |" * len(head)]
    return "\n".join(lines + ["| " + " | ".join(r) + " |" for r in rows]) + "\n"


def _pf(ok: bool) -> str:
    return "pass" if ok else "**FAIL**"


def _gpu_text(gpu: dict[str, Any]) -> str:
    text = str(gpu["gpu"])
    if gpu["mixed_hardware"]:
        text += f" (MIXED: {' + '.join(gpu['gpus'])}, started {gpu['gpu_started']})"
    return text if gpu["source"] == "DONE" else f"{text} (from {gpu['source']})"


def tables(e: dict[str, Any]) -> str:
    runs, v = e["runs"], e["verdicts"]
    gpu = {k: _gpu_text(r["gpu"]) for k, r in runs.items()}
    out = ["## Verdicts at final\n"]
    rows = []
    for key, r in v["rule1_v14_vs_iv_base"].items():
        rows += [[key, gpu[key], NAMES[c], _f(a), _f(b), _pf(ok)]
                 for c, (a, b, ok) in r["columns"].items()]  # fmt: skip
        rows.append([key, gpu[key], "**rule 1**", "", "", _pf(r["pass"])])
    if rows:
        out += [
            "### Rule 1: v1.4 against the untrained integrated-variance base\n",
            _table(["Run", "GPU", "Column", "Trained", "Base", "Verdict"], rows),
        ]
    rows = []
    for key, r in v["rule2_v14_vs_v2b_s17"].items():
        rows += [[key, gpu[key], NAMES[c], _f(a), _f(b), f"{q:.3f}", _pf(ok)]
                 for c, (a, b, q, ok) in r["columns"].items()]  # fmt: skip
        rows.append([key, gpu[key], "**rule 2**", "", "", "", _pf(r["pass"])])
    if rows:
        head = ["Run", "GPU", "Column", "v1.4", f"V2-B s17 ({gpu['V2-B s17']})", "Ratio (≤ 0.75)",
                "Verdict"]  # fmt: skip
        out += ["### Rule 2: 25% below V2-B seed 17\n", _table(head, rows)]
    rows = []
    for key, r in [("V2-B s17", v["v2b_s17_c01_rules"]), *v["rule3_v2b_c01_rules"].items()]:
        cells = [f"{_f(a)} / {_f(b)} {_pf(ok)}" for a, b, ok in r["columns"].values()]
        atm = f"{_f(r['atm_price'][0])} / {_f(r['atm_price'][1])}"
        rows.append([key, gpu[key], *cells, f"{r['time_value_ratio']:.4f}", atm,
                     _pf(r["rule1_pass"]), _pf(r["rule2_pass"]), _pf(r["pass"])])  # fmt: skip
    head = ["Run", "GPU", "Price / base", "Delta / base", "KΓ / base", "Time value",
            "Price ATM / base", "C01 rule 1", "C01 rule 2", "Both"]  # fmt: skip
    out += ["### Rule 3: C01's rules for V2-B\n", _table(head, rows)]
    out.append(f"v1.4, three seeds: {v['v1.4_three_seed']}. v1.3, three seeds: "
               f"{v['v1.3_three_seed']}.\n")  # fmt: skip
    if e["hardware"]["mixed"]:
        out.append(
            "**Limit on rules 2 and 3: mixed hardware** ("
            + ", ".join(e["hardware"]["gpu_models"])
            + ").\n"
        )

    keys = [k for k, _, _ in COLUMNS]
    scored = [(k, gpu[k], r["final"]) for k, r in runs.items()]
    scored += [(f"untrained {n} base", "none", b) for n, b in e["bases"].items()]
    out += [
        "## Scores at final, headline grid, MAE\n",
        _table(
            ["Model", "GPU", *[NAMES[k] for k in keys], "Time value"],
            [
                [n, g, *[_f(s["cols"][k]) for k in keys], f"{s['cols']['time_value_ratio']:.4f}"]
                for n, g, s in scored
            ],
        ),
    ]
    split = ("k_gamma", "k_gamma_x_le_-1p5", "k_gamma_x_gt_-1p5")
    out += [
        "## KΓ split at x = -1.5 (chosen after seeing V2-B seed 17; not a rule)\n",
        _table(
            ["Model", "GPU", "All", "x ≤ -1.5", "x > -1.5"],
            [[n, g, *[_f(s["cols"][k]) for k in split]] for n, g, s in scored],
        ),
    ]

    for key, p in e["paths"].items():
        rows = []
        for i, r in p["rows"].items():
            label = f"{i}" + (" (adam_end)" if i == 0 else "")
            label += " (final)" if i == runs[key]["final_iteration"] else ""
            passes = [_pf(r["rule1"])] + ([_pf(r["rule2"])] if "rule2" in r else [])
            rows.append(
                [label, *[_f(r[k]) for k in (*keys, *split[1:])],
                 f"{r['time_value_ratio']:.4f}", _f(r["loss"]), *passes]
            )  # fmt: skip
        head = ["L-BFGS", *[NAMES[k] for k in keys], "KΓ x≤-1.5", "KΓ x>-1.5", "Time value",
                "Loss", "Rule 1"]  # fmt: skip
        head += ["Rule 2"] if "rule2" in next(iter(p["rows"].values())) else []
        n, total = p["all_saved_pass_rule1"]
        which = "C05" if runs[key]["role"] == "v14" else "C01"
        out += [
            f"## Path: {key}, {gpu[key]}\n",
            _table(head, rows),
            f"{which} rule 1 passes at {p['last_five_pass_rule1']} of the last five L-BFGS points "
            f"({p['last_five'][0]} to {p['last_five'][-1]}), {n} of all {total}.\n",
        ]

    rows = []
    for n, g, s in scored:
        b = s["bounds"]
        sides = ("below_discounted", "below_payoff", "above_spot", "negative_price")
        cells = [f"{b[k]['gt_1e-12']} ({b[k]['gt_1e-3']}), max {_f(b[k]['max'])}" for k in sides]
        rows.append([n, g, *cells, str(b["delta_outside_0_1"]),
                     f"{b['k_gamma_lt_-1e-9']} ({b['k_gamma_lt_-0p01']})", _f(b["min_k_gamma"]),
                     str(b["non_finite"])])  # fmt: skip
    head = ["Model", "GPU", "Below discounted", "Below payoff", "Above spot", "Negative price",
            "Delta outside [0,1]", "KΓ < -1e-9 (< -0.01)", "Lowest KΓ", "Non-finite"]  # fmt: skip
    out += [
        "## Bounds and negative Gamma (rows beyond 1e-12, in brackets 1e-3)\n",
        _table(head, rows),
    ]

    rows = []
    for name in next(iter(e["bases"].values()))["slices"]:
        for n, g, s in scored:
            cells = s["slices"][name]
            rows.append(
                [name, n, g, *[_f(cells[o][0]) if o in cells else "unscored" for o in OUTPUTS]]
            )
    out += [
        "## Slices at final, MAE\n",
        _table(["Slice", "Model", "GPU", "Price", "Delta", "KΓ"], rows),
    ]

    rows = []
    for key, r in runs.items():
        for base, shares in r["final"]["improved"].items():
            own = " (own)" if base == ("iv" if r["role"] == "v14" else "bs") else ""
            wings = [f"{shares[f'wings_{o}']:.1%}" for o in OUTPUTS]
            rows.append([key, gpu[key], base + own, *[f"{shares[k]:.1%}" for k in keys], *wings])
    head = ["Run", "GPU", "Base", *[NAMES[k] for k in keys], "Wings price", "Wings Delta",
            "Wings KΓ"]  # fmt: skip
    out += ["## Share of rows with a strictly smaller error than the base\n", _table(head, rows)]

    seeds = e["v2b_seeds"]
    rows = [
        [NAMES.get(k, k), *[_f(x) for x in s["values"]], _f(s["mean"]), _f(s["range"])]
        for k, s in seeds.items()
        if k != "seeds"
    ]
    head = ["Quantity", *[f"s{n} ({gpu[f'V2-B s{n}']})" for n in seeds["seeds"]], "Mean", "Range"]
    out += ["## V2-B by seed (no significance tests)\n", _table(head, rows)]
    return "\n".join(out)


# ----------------------------------------------------------------------------------- main


def _round(obj: Any) -> Any:
    if isinstance(obj, float):
        return float(f"{obj:.4e}") if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _round(v) for k, v in obj.items()}
    return [_round(v) for v in obj] if isinstance(obj, list | tuple) else obj


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs-dir", type=Path, default=NEW_RUNS)
    parser.add_argument("--v14", type=Path, nargs="*", help="v1.4 run directories")
    parser.add_argument("--v2b", type=Path, nargs="*", help="V2-B run directories, seeds 29 and 43")
    parser.add_argument("--parent", type=Path, default=PARENT, help="V2-B seed 17")
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--out", type=Path, default=CAMPAIGN / "C05_evidence.json")
    parser.add_argument("--procs", type=int, default=8)
    parser.add_argument("--reproduce-only", action="store_true")
    args = parser.parse_args()
    start = time.perf_counter()
    # Spawned workers read these at import; each is meant to use one thread.
    os.environ.update(OMP_NUM_THREADS="1", POLARS_MAX_THREADS="1")
    torch.set_num_threads(1)

    v14, v2b = args.v14, args.v2b
    if args.reproduce_only:
        v14, v2b = [], []
    elif v14 is None and v2b is None:
        v14 = [args.runs_dir / "baseline_b_iv"]
        v2b = [args.runs_dir / f"baseline_b_bs_s{s}" for s in (29, 43)]
    runs = [open_run(p, "v14") for p in v14 or []] + [open_run(args.parent, "parent")]
    runs += [open_run(p, "v2b") for p in v2b or []]
    if len({r["key"] for r in runs}) != len(runs):
        raise RuntimeError("two run directories hold the same model and seed")

    rows = Rows(args.data)
    bases = {name: rows.score(values) for name, values in rows.bases.items()}
    scored = score_all(runs, args.data, args.procs)
    reproduced = check_committed(scored["V2-B s17"], bases)
    print(f"committed numbers reproduced: {json.dumps(_round(reproduced))}", file=sys.stderr)
    if args.reproduce_only:
        print(f"seconds: {time.perf_counter() - start:.0f}", file=sys.stderr)
        return

    models = sorted({g for r in runs for g in r["gpu"]["gpus"]}, key=str)
    evidence = {
        "label": "C05: trained on CUDA, scored on the Mac CPU float64, headline validation grid",
        "cell_format": {
            "slices": "[mae, max, rows]",
            "rule1_columns": "[trained, base, pass]",
            "rule2_columns": "[v1.4, V2-B s17, ratio, pass]",
        },
        "notes": "rules name final only; the split at x = -1.5 was chosen after seeing V2-B s17",
        "verdicts": judge(runs, scored, bases),
        "hardware": {"gpu_models": models, "mixed": len(models) > 1},
        "bases": bases,
        "runs": {
            r["key"]: {
                "role": r["role"],
                "folder": r["folder"],
                "gpu": r["gpu"],
                "final_iteration": r["final_iteration"],
                "facts": r["facts"],
                "final": {
                    k: v
                    for k, v in scored[r["key"]][r["final_iteration"]].items()
                    if k not in ("base", "seed")
                },
            }
            for r in runs
        },
        "paths": paths(runs, scored, bases),
        "v2b_seeds": v2b_seeds(runs, scored),
        "reproduced": reproduced,
    }
    text = json.dumps(_round(evidence), separators=(",", ":"), allow_nan=False) + "\n"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text, encoding="utf-8")
    print(tables(evidence))
    print(f"evidence: {len(text.encode())} bytes", file=sys.stderr)
    print(f"seconds: {time.perf_counter() - start:.0f}", file=sys.stderr)
    if len(text.encode()) > 100_000:
        raise RuntimeError("evidence is over the 100 KB limit")


if __name__ == "__main__":
    main()

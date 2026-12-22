"""B14: put seeds 17, 29 and 43 side by side and apply the rules fixed in the B14 task.

Reads, and computes nothing from checkpoints:

* seed 17: ``docs/campaigns/2026-12-phase-b/results/B05_evidence.json``
* seeds 29 and 43: ``data/b14_eval/sN/evidence.json`` (``probe_production_eval.py --seed N``)
* fidelity: ``data/b11_seeds/{fig2,fig3,posthoc}.json`` (``probe_v1_fidelity.py`` with
  ``--run R29=... --run B29=...`` and the same for 43; its ``R`` and ``B`` are seed 17)

Writes ``docs/campaigns/2026-12-phase-b/results/B14_evidence.json`` (at most 100 kB) and prints
the markdown tables used in ``docs/findings/seeds_2026-12.md``. Run from the repo root::

    uv run python scripts/probe_seed_summary.py
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "docs/campaigns/2026-12-phase-b/results"
OUT = RESULTS / "B14_evidence.json"
FID = ROOT / "data/b11_seeds"
SEEDS = (17, 29, 43)
RUNS = ("R", "B")
STAGES = ("adam_end", "final")
GRIDS = ("headline", "dense_strike")
SLICES = ("headline", "atm", "wings", "low_variance", "high_variance", "short_positive_time")
OUTPUTS = ("u", "delta", "k_gamma")
# the six numbers of the "typical" rule
KEYS = tuple((s, o) for s in ("headline", "atm") for o in OUTPUTS)
NAMES = {"u": "price", "delta": "Delta", "k_gamma": "KΓ"}
TYPICAL_BAND = 0.10
TIME_VALUE_LIMIT = 0.20
WARP_GAIN = 0.10
LIMIT_BYTES = 100_000


def _read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _round(obj: Any) -> Any:
    if isinstance(obj, float):
        return float(f"{obj:.5g}")
    if isinstance(obj, dict):
        return {k: _round(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_round(v) for v in obj]
    return obj


def _md(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + " --- |" * len(header)]
    return "\n".join(lines + ["| " + " | ".join(r) + " |" for r in rows]) + "\n"


def _seed_record(ev: dict[str, Any]) -> dict[str, Any]:
    """The numbers of one seed that the write-up uses, from a B05-shaped evidence file."""
    cards = {
        key: {
            s: {o: [v["mae"], v["max"]] for o, v in card["slices"][s].items()}
            for s in SLICES
            if s in card["slices"]
        }
        for key, card in ev["scorecards"].items()
    }
    shape = {
        key: {
            k: card["shape"][k]
            for k in ("negative_gamma_frequency", "max_negative_k_gamma", "price_violations")
        }
        for key, card in ev["scorecards"].items()
        if key.endswith("/headline")
    }
    tr = ev["training_record"]
    cost = ev["cost"]["measured"]
    keep_cost = (
        "closures",
        "closures_per_iteration_all",
        "s_per_closure_overall",
        "driver_wall_s",
        "copy_to_drive_s",
        "peak_gpu_mb_lbfgs",
    )
    names = [f"{r}_{s}" for r in RUNS for s in STAGES]
    dense = {
        k: {
            m: v[m]
            for m in (
                "median_e_at_x0",
                "median_e_at_minus_nearest",
                "median_e_at_plus_nearest",
                "frac_curves_e_x0_ge_0p05",
            )
        }
        | {"w_gt_0p05": v["w"]["curves_w_greater_than_0p05"], "curves": v["w"]["complete_curves"]}
        for k, v in ev["dense_strike_contamination"].items()
    }
    return {
        "cards_mae_max": cards,
        "shape": shape,
        "br_ratio_range": ev["br_ratio_range"],
        "paired_rows_frac_B_smaller_final": {
            s: {o: v["frac_B_smaller"] for o, v in per.items()}
            for s, per in ev["paired_rows_headline"]["final"].items()
            if s != "rows_matched"
        },
        "recomputed_vs_scorecards": {
            k: ev["recomputed_rows_vs_scorecards"][k]
            for k in ("total_comparisons", "largest_abs_difference_in_mae")
        },
        "regeneration": {
            r: {
                "scorecard_identical": v["identical"],
                "png_pixels_identical": ev["regen_with_figure"][r]["png_decoded_arrays_identical"],
            }
            for r, v in ev["regeneration_final_headline"].items()
        },
        "a1_jump": {
            k: [v["max_abs_J_minus_1"], v["max_ratio_to_tolerance"], v["max_smooth_slope"]]
            for k, v in ev["a1_jump"].items()
            if k != "tolerance"
        },
        "dense_strike": dense,
        "time_value_x0": {n: ev["atm_time_value_x0"][n]["x0_tau_gt_0p05"] for n in names},
        "c_b_x0": {
            n: {
                k: ev["c_b_x0"][n][k]
                for k in ("mean_abs_model_minus_c_b", "mean_abs_model_minus_label")
            }
            | {
                "partial_corr": ev["c_b_null_baselines"][n][
                    "partial_corr_model_c_b_given_r_tau_poly"
                ],
                "proxy_gap": ev["c_b_null_baselines"][n][
                    "proxy_r_tau_over_2_mean_abs_model_minus_proxy"
                ],
            }
            for n in names
        },
        "c_b_off_x0": ev["c_b_off_x0"]["overall"],
        "c_b_off_x0_bands": ev["c_b_off_x0"]["bands"],
        "bounds_final_headline": {
            r: {
                t: ev["bounds"][f"{r}_final/headline"]["all"][t]["count"]
                for t in ("lower_spec", "lower_disc", "upper", "neg_price", "neg_kgamma")
            }
            for r in RUNS
        },
        "kgamma_over_zero_predictor": {
            n: {s: v["model_over_null"] for s, v in ev["kgamma_vs_zero_predictor"][n].items()}
            for n in names
        },
        "neg_gamma_by_abs_x": {
            r: ev["negative_gamma_by_abs_x"][f"{r}_final"]["all"]
            | {
                "below_minus_1": ev["negative_gamma_by_abs_x"][f"{r}_final"][
                    "rows_kgamma_below_minus_1"
                ]["count"]
            }
            for r in RUNS
        },  # fmt: skip
        "deep_left_wing": {
            r: {
                k: ev["deep_left_wing_price_error"][f"{r}_final"][k]
                for k in ("mae", "max", "rows_err_gt_0p01", "vectors_with_err_gt_0p01")
            }
            | {"v097": ev["deep_left_wing_price_error"][f"{r}_final"]["v097_s14_x000"]}
            for r in RUNS
        },
        "kgamma_jump_at_strike": [
            {k: v[k] for k in ("vector", "model_kgamma_x0_R", "model_kgamma_x0_B")}
            for v in ev["kgamma_jump_at_strike"]
        ],
        "x_of_kgamma_below_minus_1": sorted(
            {
                x
                for r in RUNS
                for x in ev["negative_gamma_by_abs_x"][f"{r}_final"]["rows_kgamma_below_minus_1"][
                    "x_values"
                ]
            }
        ),
        "stress_b02_mae_final": {
            g: {r: {o: per[f"{r}_final"][o]["mae"] for o in OUTPUTS} for r in RUNS}
            for g, per in ev["stress_b02_points"]["groups"].items()
        },
        "stress_slide8": {
            o: {
                k: ev["stress_slide8"][o][k]
                for k in (
                    "rows",
                    "mae_R",
                    "mae_B",
                    "ratio_B_over_R",
                    "max_R",
                    "max_B",
                    "frac_B_smaller",
                    "zero_predictor_mae",
                )
            }
            for o in OUTPUTS
        },  # fmt: skip
        "training": {
            r: {
                "phases": {
                    p: {
                        k: tr[r]["phases_whole_pool"][p][k]
                        for k in ("total", "interior", "boundary", "atm")
                    }
                    for p in ("adam_end", "final")
                },
                "val_residual_final": tr[r]["val_residual"]["at_final"],
                "lbfgs_loss_at_iteration": {
                    i: v
                    for i, v in tr[r]["lbfgs_loss_at_iteration"].items()
                    if i in ("0", "500", "2500", "4750", "5000")
                },
                "last_segment_rel_drop": tr[r]["lbfgs_rel_drop_per_segment"][-1],
                "segments_with_decrease": tr[r]["segments_with_decrease"],
                "stopped_early": tr[r]["stopped_early"],
            }
            for r in RUNS
        },
        "cost": {r: {k: cost[r][k] for k in keep_cost} for r in RUNS},
        "compute_units": ev["cost"]["compute_units"],
    }


def _fidelity() -> dict[str, Any]:
    three = _read(FID / "fig3.json")["columns"]
    two = _read(FID / "fig2.json")["runs"]
    readings = _read(FID / "posthoc.json")["loss_readings"]
    out: dict[str, Any] = {}
    for run in RUNS:
        for seed in SEEDS:
            name = run if seed == 17 else f"{run}{seed}"
            cols = []
            for column in three:
                primary = column["primary"]["runs"][name]
                cols.append(
                    {
                        "criteria": column["summary"][name],
                        "primary_gamma": primary["gamma"],
                        "trough_range": column["ranges"][name]["gamma.trough"],
                    }
                )
            out[f"{run}{seed}"] = {
                "columns": cols,
                "c5_pass": two[name]["c5_pass"],
                "c5_ratios": two[name]["ratios"],
                "adam_end_ma100": two[name]["adam_end_ma100"],
                "final": two[name]["final"],
                "loss_readings_over_original": {
                    s: {k: v["over_original"] for k, v in per.items()}
                    for s, per in readings[name].items()
                },
            }
    z = np.load(FID / "fig3_curves.npz")
    i = int(np.argmin(np.abs(np.linspace(-2.0, 2.0, 400) + 0.005)))  # as B11's grid
    for run in RUNS:
        for seed in SEEDS:
            name = run if seed == 17 else f"{run}{seed}"
            out[f"{run}{seed}"]["gamma_at_minus_0p005"] = [
                float(z[f"{c}:{name}:gamma"][i]) for c in range(3)
            ]
    return out


def _mae(rec: dict[str, Any], run: str, slice_: str, output: str) -> float:
    return rec["cards_mae_max"][f"{run}/final/headline"][slice_][output][0]


def _time_value(rec: dict[str, Any], run: str) -> tuple[float, float]:
    v = rec["time_value_x0"][f"{run}_final"]
    return v["mean_rows_model"], v["mean_rows_label"]


def _rules(seeds: dict[int, Any], fid: dict[str, Any]) -> dict[str, Any]:
    typical: dict[str, Any] = {}
    for seed in (29, 43):
        rel = {
            f"{s}.{o}": _mae(seeds[seed], "R", s, o) / _mae(seeds[17], "R", s, o) - 1.0
            for s, o in KEYS
        }
        model, label = _time_value(seeds[seed], "R")
        typical[str(seed)] = {
            "relative_to_seed17": rel,
            "time_value_over_label": model / label,
            "pass": all(abs(v) <= TYPICAL_BAND for v in rel.values())
            and model / label < TIME_VALUE_LIMIT,
        }
    fidelity = {}
    for seed in SEEDS:
        rec = fid[f"R{seed}"]
        passes = {
            c: all(col["criteria"][c]["verdict"] == "pass" for col in rec["columns"])
            for c in ("c1", "c2", "c4")
        }
        passes["c5"] = rec["c5_pass"]
        fidelity[str(seed)] = passes | {"keeps_claim": all(passes.values())}
    ratios = {
        str(seed): _mae(seeds[seed], "B", "atm", "u") / _mae(seeds[seed], "R", "atm", "u")
        for seed in SEEDS
    }
    return {
        "typical": typical,
        "fidelity": fidelity,
        "v1_1": {
            "atm_price_mae_B_over_R": ratios,
            "pass": all(r <= 1.0 - WARP_GAIN for r in ratios.values()),
        },
    }


def _three(values: list[float], fmt: str) -> list[str]:
    cells = [format(v, fmt) for v in values]
    mean = sum(values) / len(values)
    return [*cells, format(mean, fmt), f"{format(min(values), fmt)} to {format(max(values), fmt)}"]


def _tables(ev: dict[str, Any]) -> None:
    seeds = {int(k): v for k, v in ev["seeds"].items()}
    head = ["quantity", "run", *[f"seed {s}" for s in SEEDS], "mean", "range"]
    for stage in STAGES:
        for grid in GRIDS:
            rows = []
            for s in SLICES:
                for o in OUTPUTS:
                    for run in RUNS:
                        got = [
                            seeds[n]["cards_mae_max"][f"{run}/{stage}/{grid}"].get(s, {}).get(o)
                            for n in SEEDS
                        ]
                        if any(g is None or g[0] is None for g in got):
                            continue
                        rows.append(
                            [f"{s} {NAMES[o]}", run, *_three([g[0] for g in got], ".4g")]  # type: ignore[index]
                        )
            print(f"### MAE, {stage}, {grid} grid\n")
            print(_md(head, rows))
    rows = []
    for run in RUNS:
        vals = [_time_value(seeds[n], run) for n in SEEDS]
        rows.append(["model time value", run, *_three([v[0] for v in vals], ".5f")])
        rows.append(["model / label", run, *_three([v[0] / v[1] for v in vals], ".4f")])
    print(f"### x = 0 time value, final (label mean {_time_value(seeds[17], 'R')[1]:.5f})\n")
    print(_md(head, rows))
    print("### Typical rule (R final against seed 17)\n")
    typ = ev["rules"]["typical"]
    rows = [
        [f"{s} {NAMES[o]}", *[f"{typ[str(n)]['relative_to_seed17'][f'{s}.{o}']:+.2%}"
                              for n in (29, 43)]]
        for s, o in KEYS
    ]  # fmt: skip
    rows.append(["x = 0 time value / label",
                 *[f"{typ[str(n)]['time_value_over_label']:.2%}" for n in (29, 43)]])  # fmt: skip
    rows.append(["verdict", *["pass" if typ[str(n)]["pass"] else "MISS" for n in (29, 43)]])
    print(_md(["quantity", "seed 29", "seed 43"], rows))
    print("### v1.1 rule\n")
    print(json.dumps(ev["rules"]["v1_1"]) + "\n")
    print("### Fidelity per run\n")
    rows = []
    for name, rec in ev["fidelity"].items():
        cells = []
        for col in rec["columns"]:
            c = col["criteria"]
            cells.append(
                f"C1 {c['c1']['states_passing']}/{c['c1']['states']}, "
                f"C2 {c['c2']['states_passing']}/{c['c2']['states']} "
                f"[{c['c2']['min']:.3f}-{c['c2']['max']:.3f}], "
                f"C3 {c['c3']['states_passing']}/{c['c3']['states']} "
                f"[{c['c3']['min']:.2f}-{c['c3']['max']:.2f}], "
                f"C4 {c['c4']['states_passing']}/{c['c4']['states']} "
                f"[{c['c4']['min']:.2f}-{c['c4']['max']:.2f}]"
            )
        r = rec["c5_ratios"]
        cells.append(
            f"{'pass' if rec['c5_pass'] else 'FAIL'} "
            f"{r['adam_end_ma100_over_orig']:.2f} / {r['final_over_orig']:.2f}"
        )
        rows.append([name, *cells])
    print(_md(["run", "column 1", "column 2", "column 3", "C5 Adam / final"], rows))
    rows = [
        [
            name,
            *[f"{col['primary_gamma']['peak']:.2f} / {col['primary_gamma']['trough']:.3f}"
              for col in rec["columns"]],
            "[{:.2f}, {:.2f}]".format(*rec["columns"][0]["trough_range"]),
            " / ".join(f"{v:.2f}" for v in rec["gamma_at_minus_0p005"]),
        ]
        for name, rec in ev["fidelity"].items()
    ]  # fmt: skip
    print("### Gamma at the column states (peak / trough)\n")
    print(
        _md(["run", "col 1", "col 2", "col 3", "col 1 trough, all states", "Gamma(-0.005)"], rows)
    )
    print("### Loss over original under other readings\n")
    print(json.dumps({k: v["loss_readings_over_original"] for k, v in ev["fidelity"].items()}))
    print("\n### Per seed\n")
    for n in SEEDS:
        rec = seeds[n]
        for key in (
            "br_ratio_range", "recomputed_vs_scorecards", "regeneration", "a1_jump",
            "dense_strike", "c_b_x0", "c_b_off_x0", "bounds_final_headline",
            "kgamma_over_zero_predictor", "neg_gamma_by_abs_x", "deep_left_wing",
            "stress_slide8", "training", "cost", "compute_units", "shape",
            "paired_rows_frac_B_smaller_final", "kgamma_jump_at_strike",
            "x_of_kgamma_below_minus_1", "c_b_off_x0_bands",
        ):  # fmt: skip
            value = rec[key]
            if key == "br_ratio_range":
                value = {k: [v["min"], v["max"]] for k, v in value.items()}
            print(f"seed {n} {key}: {json.dumps(_round(value))}")
        print(f"seed {n} stress_b02: {json.dumps(_round(rec['stress_b02_mae_final']))}\n")


def main() -> None:
    files = {17: RESULTS / "B05_evidence.json"}
    files |= {n: ROOT / f"data/b14_eval/s{n}/evidence.json" for n in (29, 43)}
    seeds = {n: _seed_record(_read(p)) for n, p in files.items()}
    fid = _fidelity()
    ev = _round(
        {
            "task": "B14",
            "label": "PRODUCTION: seeds 17, 29, 43, CUDA-trained on Colab A100, Mac-evaluated; "
            "Figure 3 states INFERRED",
            "seeds": {str(n): v for n, v in seeds.items()},
            "fidelity": fid,
            "rules": _rules(seeds, fid),
        }
    )
    text = json.dumps(ev, separators=(",", ":"), allow_nan=False, ensure_ascii=False) + "\n"
    OUT.write_text(text, encoding="utf-8")
    print(f"{OUT.relative_to(ROOT)}: {len(text.encode())} bytes")
    if len(text.encode()) > LIMIT_BYTES:
        raise SystemExit(f"evidence is over {LIMIT_BYTES} bytes")
    _tables(ev)


if __name__ == "__main__":
    main()

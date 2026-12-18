"""Freeze evaluation inputs and replay Phase 0 numerical checks from saved validation rows."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field, model_validator
from scipy.stats import qmc

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "config/evaluation.yaml"
RESULTS = ROOT / "docs/campaigns/2026-12-phase0/results"
MANIFEST = RESULTS / "P03_manifest.json"
METRICS = RESULTS / "P03_validation.json"
P02_CONFIG = ROOT / "config/convergence.yaml"
P02_SCRIPT = ROOT / "scripts/probe_convergence.py"
P01_FIXTURE = ROOT / "tests/fixtures/reference.json"
COLUMNS = ("kappa", "theta", "sigma", "rho", "r", "x", "nu", "tau", "strike")
BRANCH_LOWER = np.array([0.5, 0.01, 0.1, -0.95, 0.0])
BRANCH_UPPER = np.array([3.0, 0.2, 1.0, -0.05, 0.08])
OUTPUTS = ("u", "delta", "k_gamma")
FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]
BoolArray = NDArray[np.bool_]
Branch = tuple[float, float, float, float, float]


class Window(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    nu: tuple[float, float]
    tau: tuple[float, float]
    x: list[float] = Field(min_length=1)


class Config(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    vectors: int
    states_per_vector: int
    pilot_vectors: int
    validation_branch_seed: int = Field(ge=0)
    validation_state_seed: int = Field(ge=0)
    sealed_branch_seed: int = Field(ge=0)
    sealed_state_seed: int = Field(ge=0)
    figure4_branch_seed: int = Field(ge=0)
    branch_prefix_power: int = Field(ge=9, le=20)
    strike_offsets: list[float]
    fallback: tuple[float, float, float]
    scale_strike: float = Field(gt=1)
    slides: dict[int, Branch]
    figure3: dict[int, Branch]
    figure4_times: tuple[float, float, float]
    figure4_branches: tuple[Branch, Branch, Branch]
    figure4_printed_mse: tuple[float, float, float, float, float, float]
    reference_windows: dict[str, Window]

    @model_validator(mode="after")
    def check_design(self) -> Config:
        if (self.vectors, self.states_per_vector) != (256, 16):
            raise ValueError("A4 requires 256×16 input groups per split")
        if self.pilot_vectors not in (2, 4, 8, 16, 32, 64, 128):
            raise ValueError("the pilot needs a strictly smaller power-of-two group count")
        seeds = (
            self.validation_branch_seed,
            self.validation_state_seed,
            self.sealed_branch_seed,
            self.sealed_state_seed,
            self.figure4_branch_seed,
        )
        if len(set(seeds)) != len(seeds):
            raise ValueError("all Sobol streams need distinct scramble seeds")
        if set(self.slides) != set(range(1, 11)) or set(self.figure3) != {1, 2, 3}:
            raise ValueError("expected the ten slide cases and three Figure 3 columns")
        if self.strike_offsets != [10.0**-n for n in range(2, 8)]:
            raise ValueError("expected all six A1 absolute strike offsets")
        strike, nu, tau = self.fallback
        if strike <= 0 or not 0.01 <= nu <= 0.4 or not 0 < tau <= 1:
            raise ValueError("fallback needs positive strike and in-box positive state")
        for name, window in self.reference_windows.items():
            if not (0.01 <= window.nu[0] < window.nu[1] < 0.4):
                raise ValueError(f"{name}: variance window must fit coarsest P02 domain")
            if not (0 < window.tau[0] < window.tau[1] <= 1):
                raise ValueError(f"{name}: invalid positive maturity window")
            if len(window.x) != len(set(window.x)) or any(
                x not in headline_x() or abs(x) >= 0.8 for x in window.x
            ):
                raise ValueError(
                    f"{name}: x must be unique headline nodes inside coarsest P02 domain"
                )
        if set(self.reference_windows) != {"ordinary", "short", "high-variance"}:
            raise ValueError("the validation reference experiment expects three state windows")
        return self


def encoded(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, allow_nan=False).encode()


def digest(value: object) -> str:
    return hashlib.sha256(encoded(value)).hexdigest()


def file_hash(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path: Path) -> Any:
    return json.loads(path.read_text())


def write_json(path: Path, payload: object) -> None:
    with path.open("x") as stream:
        stream.write(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n")


def git(*args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def headline_x() -> FloatArray:
    # An exact zero and matching decimal values at slice edges avoid changing ATM counts.
    return np.arange(-50, 51, dtype="<f8") / 25


def feller(branch: FloatArray) -> BoolArray:
    return np.asarray(2 * branch[..., 0] * branch[..., 1] > branch[..., 2] ** 2)


def sobol(dimension: int, power: int, seed: int) -> FloatArray:
    engine = qmc.Sobol(d=dimension, scramble=True, bits=30, rng=np.random.default_rng(seed))
    return np.asarray(engine.random_base2(power), dtype="<f8")


def sample_branches(seed: int, power: int, count: int) -> tuple[FloatArray, IntArray, FloatArray]:
    unit = sobol(5, power, seed)
    branches = BRANCH_LOWER + unit * (BRANCH_UPPER - BRANCH_LOWER)
    offsets = np.flatnonzero(feller(branches))[:count].astype("<i8")
    if len(offsets) != count:
        raise ValueError(f"seed {seed}: found only {len(offsets)} of {count} Feller branches")
    return branches[offsets], offsets, branches


def stream(seed: int, dimension: int, drawn: int, used: int, accepted: int) -> dict[str, Any]:
    return {
        "scramble_seed": seed,
        "dimension": dimension,
        "drawn_offsets": [0, drawn],
        "considered_offsets": [0, used],
        "accepted": accepted,
        "rejected": used - accepted,
        "acceptance_rate": accepted / used,
    }


def expanded(branch: FloatArray, states: FloatArray, x: FloatArray, strike: float) -> FloatArray:
    """Save actual physical coordinates so replay can check coordinates independently of IDs."""
    points = np.empty((*states.shape[:2], len(x), len(COLUMNS)), dtype="<f8")
    points[..., :5] = branch[:, None, None, :]
    points[..., 5] = x[None, None, :]
    points[..., 6:8] = states[:, :, None, :]
    points[..., 8] = strike
    return points


def split_arrays(
    cfg: Config, count: int, branch_seed: int, state_seed: int
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    branch, offsets, unit_prefix = sample_branches(branch_seed, cfg.branch_prefix_power, count)
    size = count * cfg.states_per_vector
    sampled_states = sobol(2, size.bit_length() - 1, state_seed)
    sampled_states[:, 0] = 0.01 + sampled_states[:, 0] * 0.39
    states = sampled_states.reshape(count, cfg.states_per_vector, 2)
    shrinking = np.array([0.0, *cfg.strike_offsets, *(-n for n in cfg.strike_offsets)])
    dense_x = np.unique(np.concatenate((np.arange(-50, 51) / 1000, shrinking)))
    grids = {
        "headline": expanded(branch, states, headline_x(), cfg.fallback[0]),
        "dense_strike": expanded(branch, states, dense_x, cfg.fallback[0]),
        "branch_offsets": offsets,
    }
    streams = {
        "branch": stream(branch_seed, 5, len(unit_prefix), int(offsets[-1]) + 1, count),
        "state": stream(state_seed, 2, size, size, size),
    }
    return grids, streams


def check_split(arrays: dict[str, np.ndarray]) -> FloatArray:
    """Prove full-row uniqueness and cross-split disjointness via the actual branch blocks."""
    branches = arrays["headline"][:, 0, 0, :5]
    if len(np.unique(branches, axis=0)) != len(branches) or not np.all(feller(branches)):
        raise ValueError("expected unique, strictly Feller branch rows")
    for name in ("headline", "dense_strike"):
        points = arrays[name]
        first_state = points[:, :, 0, 6:8]
        x = points[0, 0, :, 5]
        if (
            not np.isfinite(points).all()
            or not np.all(points[..., :5] == branches[:, None, None, :])
            or not np.all(points[..., 6:8] == first_state[:, :, None, :])
            or not np.all(points[..., 5] == x)
            or np.any(np.diff(x) <= 0)
            or not np.all(points[..., 8] == points[0, 0, 0, 8])
            or np.any(branches < BRANCH_LOWER)
            or np.any(branches > BRANCH_UPPER)
            or np.any((first_state[..., 0] < 0.01) | (first_state[..., 0] > 0.4))
            or np.any((first_state[..., 1] <= 0) | (first_state[..., 1] > 1))
        ):
            raise ValueError(f"invalid branch/state/x block or domain in {name}")
        for v, state in enumerate(first_state):
            if len(np.unique(state, axis=0)) != len(state):
                raise ValueError(f"duplicate state in {name} branch {v}")
    if not np.array_equal(arrays["headline"][:, :, 0, 6:8], arrays["dense_strike"][:, :, 0, 6:8]):
        raise ValueError("dense diagnostics must use the same saved validation or test states")
    return branches


def historical(
    cases: dict[int, Branch], x: FloatArray, fallback: tuple[float, float, float]
) -> FloatArray:
    strike, nu, tau = fallback
    states = np.broadcast_to(np.array([nu, tau]), (len(cases), 1, 2))
    branch = np.array([cases[i] for i in sorted(cases)])
    return expanded(branch, states, x, strike)


def diagnostics(cfg: Config) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    offsets = np.array(sorted([*cfg.strike_offsets, *(-n for n in cfg.strike_offsets)]))
    wide = np.arange(-200, 201, dtype="<f8") / 100
    fig4_filtered, selected, fig4_prefix = sample_branches(
        cfg.figure4_branch_seed, cfg.branch_prefix_power, 512
    )
    files = {
        "slide8": historical(cfg.slides, wide, cfg.fallback),
        "slide8_strike_offsets": historical(cfg.slides, offsets, cfg.fallback),
        "figure3": historical(cfg.figure3, wide, cfg.fallback),
        "figure3_strike_offsets": historical(cfg.figure3, offsets, cfg.fallback),
        "figure3_scale": historical(
            cfg.figure3,
            np.array([-0.25, 0.0, 0.25]),
            (cfg.scale_strike, cfg.fallback[1], cfg.fallback[2]),
        ),
        "expiry": historical(
            {1: cfg.slides[3]},
            np.array([-0.25, 0.0, 0.25]),
            (cfg.fallback[0], cfg.fallback[1], 0.0),
        ),
        # Figure 4's Cartesian products store the realized factors; no need to replicate
        # the same axes across tens of millions of coordinates before a model exists.
        "figure4_x": np.arange(-100, 101) / 50,
        "figure4_x_centers": (np.arange(-100, 100) + 0.5) / 50,
        "figure4_exact_atm": np.array([0.0]),
        "figure4_nu": np.arange(81) / 100,
        "figure4_nu_centers": (np.arange(80) + 0.5) / 100,
        "figure4_in_box_nu": np.linspace(0.01, 0.4, 81),
        "figure4_in_box_nu_centers": (
            np.linspace(0.01, 0.4, 81)[:-1] + np.linspace(0.01, 0.4, 81)[1:]
        )
        / 2,
        "figure4_top_fixed_times": np.array(cfg.figure4_times),
        "figure4_top_filtered": fig4_filtered,
        "figure4_top_filtered_offsets": selected,
        "figure4_top_unfiltered": fig4_prefix[:512],
        "figure4_bottom_branches": np.array(cfg.figure4_branches),
        "figure4_bottom_times": np.arange(101) / 100,
        "figure4_bottom_times_doubled": np.arange(201) / 200,
    }
    slide_passes = (np.flatnonzero(feller(files["slide8"][:, 0, 0, :5])) + 1).tolist()
    fig3_passes = (np.flatnonzero(feller(files["figure3"][:, 0, 0, :5])) + 1).tolist()
    if slide_passes != [3, 10] or fig3_passes != [3]:
        raise ValueError("historical case transcriptions disagree with recorded Feller flags")
    metadata = {
        "slide8": {"cases": sorted(cfg.slides), "passes_feller": slide_passes},
        "figure3": {"cases": sorted(cfg.figure3), "passes_feller": fig3_passes},
        "figure4": {
            "panels": [
                "top-left",
                "top-middle",
                "top-right",
                "bottom-left",
                "bottom-middle",
                "bottom-right",
            ],
            "top_filtered_stream": stream(
                cfg.figure4_branch_seed, 5, len(fig4_prefix), int(selected[-1]) + 1, 512
            ),
            "top_unfiltered_offsets": [0, 512],
            "top_primary_prefix": 256,
            "top_sensitivity_prefix": 512,
            "bottom_time_counts": [101, 201],
            "printed_residual_mse": list(cfg.figure4_printed_mse),
            "bottom_in_box_branch": np.all(
                (files["figure4_bottom_branches"] >= BRANCH_LOWER)
                & (files["figure4_bottom_branches"] <= BRANCH_UPPER),
                axis=1,
            ).tolist(),
            "bottom_passes_feller": feller(files["figure4_bottom_branches"]).tolist(),
        },
    }
    return files, metadata


def save_arrays(directory: Path, arrays: dict[str, np.ndarray]) -> dict[str, Any]:
    directory.mkdir(mode=0o700)
    files = {}
    for name, array in arrays.items():
        path = directory / f"{name}.npy"
        dtype = "<i8" if array.dtype.kind == "i" else "<f8"
        with path.open("xb") as stream:
            np.save(stream, np.asarray(array, dtype=dtype), allow_pickle=False)
        files[path.name] = {
            "sha256": file_hash(path),
            "bytes": path.stat().st_size,
            "shape": list(array.shape),
            "dtype": dtype,
        }
    return files


def suite(name: str, streams: dict[str, Any], files: dict[str, Any]) -> dict[str, Any]:
    definition = {"split": name, "columns": COLUMNS, "streams": streams, "files": files}
    counts = {
        grid: math.prod(files[f"{grid}.npy"]["shape"][:-1]) for grid in ("headline", "dense_strike")
    }
    return {**definition, "counts": counts, "suite_sha256": digest(definition)}


def freeze(store: Path, cfg: Config, *, pilot: bool) -> dict[str, Any]:
    count = cfg.pilot_vectors if pilot else cfg.vectors
    names = (
        ("validation", cfg.validation_branch_seed, cfg.validation_state_seed),
        ("sealed_inputs", cfg.sealed_branch_seed, cfg.sealed_state_seed),
    )
    started = time.perf_counter()
    store.mkdir(mode=0o700)
    splits = {}
    branch_sets: list[FloatArray] = []
    for name, branch_seed, state_seed in names:
        arrays, streams = split_arrays(cfg, count, branch_seed, state_seed)
        branch_sets.append(check_split(arrays))
        splits[name] = suite(name, streams, save_arrays(store / name, arrays))
    if len(np.unique(np.concatenate(branch_sets), axis=0)) != 2 * count:
        raise ValueError("duplicate physical branch across validation and sealed test")
    metadata: dict[str, Any] = {}
    if not pilot:
        arrays, metadata = diagnostics(cfg)
        metadata["files"] = save_arrays(store / "diagnostics", arrays)
    manifest = {
        "format": "P03-v1",
        "stage": "pilot" if pilot else "frozen",
        "columns": list(COLUMNS),
        "storage": "NumPy .npy, little-endian IEEE binary64 or signed int64; C order",
        "id_format": (
            "{split}-{grid}-v{zero_based_vector:03d}-s{zero_based_state:02d}-x{zero_based_x:03d}"
        ),
        "configuration_sha256": file_hash(CONFIG),
        "lock_sha256": file_hash(ROOT / "uv.lock"),
        "probe_sha256": file_hash(Path(__file__)),
        "p02_settings_sha256": file_hash(P02_CONFIG),
        "numpy": version("numpy"),
        "scipy": version("scipy"),
        "split_overlap": {"shared_branches": 0, "shared_physical_points": 0},
        "splits": splits,
        "diagnostics": metadata,
    }
    elapsed = time.perf_counter() - started
    count_by_split = {name: entry["counts"] for name, entry in splits.items()}
    print(f"{manifest['stage']} {count_by_split}; zero split overlap; {elapsed:.3f}s")
    write_json(store / "manifest.json", manifest)
    return manifest


def load_validation(store: Path) -> tuple[dict[str, Any], FloatArray]:
    manifest = read_json(MANIFEST)
    if read_json(store / "manifest.json") != manifest:
        raise ValueError("local freeze manifest differs from the tracked manifest")
    for label, path in (
        ("configuration", CONFIG),
        ("lock", ROOT / "uv.lock"),
        ("probe", Path(__file__)),
        ("p02_settings", P02_CONFIG),
    ):
        if manifest[f"{label}_sha256"] != file_hash(path):
            raise ValueError(f"{label} differs from frozen manifest; use the recorded revision")
    split = manifest["splits"]["validation"]
    expected_suite = suite("validation", split["streams"], split["files"])
    if encoded(expected_suite) != encoded(split):
        raise ValueError("validation suite identity mismatch")
    arrays = {}
    for filename, info in split["files"].items():
        path = store / "validation" / filename
        if file_hash(path) != info["sha256"] or path.stat().st_size != info["bytes"]:
            raise ValueError(f"validation array hash or size mismatch: {filename}")
        array = np.load(path, allow_pickle=False, mmap_mode="r")
        if list(array.shape) != info["shape"] or array.dtype.str != info["dtype"]:
            raise ValueError(f"validation array schema mismatch: {filename}")
        arrays[path.stem] = array
    check_split(arrays)
    return split, arrays["headline"]


@dataclass(frozen=True)
class Query:
    index: tuple[int, int, int]
    point_id: str
    physical: dict[str, float]
    case_id: str


def select_validation(points: FloatArray, cfg: Config) -> list[Query]:
    x_grid = points[0, 0, :, 5]
    nu, tau = points[:, :, 0, 6], points[:, :, 0, 7]
    queries = []
    for name, window in cfg.reference_windows.items():
        locations = np.argwhere(
            (window.nu[0] <= nu)
            & (nu <= window.nu[1])
            & (window.tau[0] <= tau)
            & (tau <= window.tau[1])
        )
        if len(locations) == 0:
            raise ValueError(f"no validation row satisfies {name} reference window")
        vector, state = map(int, locations[0])
        for x in window.x:
            x_index = np.flatnonzero(x_grid == x).item()
            index = (vector, state, x_index)
            queries.append(
                Query(
                    index=index,
                    point_id=f"validation-headline-v{vector:03d}-s{state:02d}-x{x_index:03d}",
                    physical=dict(zip(COLUMNS, map(float, points[index]), strict=True)),
                    case_id="stress" if name == "short" else "ordinary",
                )
            )
    if len({q.point_id for q in queries}) != len(queries):
        raise ValueError("duplicated validation reference experiment point")
    return queries


def reference_settings(queries: list[Query]) -> str:
    settings = yaml.safe_load(P02_CONFIG.read_text())
    settings["confirmation"] = [
        {"point_id": q.point_id, "case_id": q.case_id, **q.physical} for q in queries
    ]
    return yaml.safe_dump(settings, sort_keys=True)


def measure_reference(store: Path, cfg: Config) -> None:
    """Run the unchanged P02 CLI in isolation because it reads a fixed config path."""
    _, points = load_validation(store)
    queries = select_validation(points, cfg)
    reference = store / "validation" / "reference"
    reference.mkdir(mode=0o700)
    yaml_text = reference_settings(queries)
    with tempfile.TemporaryDirectory(prefix="deep-svm-p03-p02-") as directory:
        scratch = Path(directory)
        for source in (P02_SCRIPT, P01_FIXTURE, ROOT / "config/reference.yaml", ROOT / "uv.lock"):
            target = scratch / source.relative_to(ROOT)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
        target = scratch / P02_CONFIG.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(yaml_text)
        (reference / "convergence.yaml").write_text(yaml_text)
        print(f"Running P02 on {len(queries)} validation IDs; timeout 120s", flush=True)
        command = [
            sys.executable,
            str(scratch / P02_SCRIPT.relative_to(ROOT)),
            "--stage",
            "confirmation",
            "--write",
            str((reference / "evidence.json").resolve()),
        ]
        env = {**os.environ, "GIT_DIR": git("rev-parse", "--absolute-git-dir")}
        result = subprocess.run(
            command, cwd=scratch, env=env, capture_output=True, text=True, timeout=120
        )
    (reference / "p02.log").write_text(result.stdout + result.stderr)
    if result.returncode and not (
        result.returncode == 1
        and result.stderr.strip() == "Confirmation gate failed. Inspect recorded evidence."
    ):
        raise RuntimeError(f"P02 failed to produce validation evidence: {result.stderr}")
    print(result.stdout, end="")
    if result.returncode:
        print(result.stderr, end="")


@dataclass(frozen=True)
class ReferenceValue:
    status: str
    value: float | None = None
    floor: float | None = None


def index_ids(rows: list[dict[str, Any]], expected: set[str]) -> dict[str, dict[str, Any]]:
    indexed = {}
    for row in rows:
        point_id = row["point_id"]
        if point_id in indexed or point_id not in expected:
            raise ValueError(f"duplicate or unexpected point ID {point_id}")
        indexed[point_id] = row
    if indexed.keys() != expected:
        raise ValueError(f"missing point IDs {sorted(expected - indexed.keys())}")
    return indexed


def score(
    requested: int, refs: dict[str, ReferenceValue], predictions: dict[str, float | None]
) -> tuple[dict[str, Any], dict[str, float]]:
    if refs.keys() != predictions.keys() or len(refs) > requested:
        raise ValueError("comparison must reconcile all measured point IDs")
    unrun = requested - len(refs)
    status = {"failed": 0, "unresolved": unrun, "undefined": 0}
    errors: dict[str, float] = {}
    for point_id, reference in sorted(refs.items()):
        if reference.status != "accepted":
            if (
                reference.status not in status
                or reference.floor is not None
                or (reference.status in {"failed", "undefined"} and reference.value is not None)
            ):
                raise ValueError(f"invalid reference state {reference.status} for {point_id}")
            status[reference.status] += 1
            continue
        predicted = predictions[point_id]
        if (
            reference.value is None
            or not math.isfinite(reference.value)
            or reference.floor is None
            or not math.isfinite(reference.floor)
            or reference.floor < 0
            or predicted is None
            or not math.isfinite(predicted)
        ):
            raise ValueError(f"invalid reference or prediction on eligible point {point_id}")
        errors[point_id] = predicted - reference.value
    n = len(errors)
    magnitudes = sorted(abs(d) for d in errors.values())
    worst = min(errors, key=lambda key: (-abs(errors[key]), key), default=None)
    return {
        "requested": requested,
        "eligible": n,
        "scored": n,
        "unrun": unrun,
        **status,
        "mae": math.fsum(magnitudes) / n if n else None,
        "rmse": math.hypot(*magnitudes) / math.sqrt(n) if n else None,
        "p95": magnitudes[math.ceil(0.95 * n) - 1] if n else None,
        "max": abs(errors[worst]) if worst is not None else None,
        "max_point_id": worst,
    }, errors


def reference_rows(
    store: Path, cfg: Config, queries: list[Query]
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Pair complete, physical-ID-matched engine records using saved P02 identities."""
    reference = store / "validation" / "reference"
    recipe = reference / "convergence.yaml"
    evidence_file = reference / "evidence.json"
    evidence = read_json(evidence_file)
    data = evidence["data"]
    if digest(data) != evidence["data_sha256"] or digest(data["suite"]) != data["suite_hash"]:
        raise ValueError("saved P02 data or suite digest mismatch")
    if (
        recipe.read_text() != reference_settings(queries)
        or data["suite"]["split"] != "confirmation"
    ):
        raise ValueError("saved P02 settings do not match the prescribed validation experiment")
    expected = {q.point_id for q in queries}
    p02_points = index_ids(data["suite"]["points"], expected)
    comparison = index_ids(data["comparisons"], expected)
    controls = data["controls"]
    if not (
        all(row["ok"] for row in controls["expiry"] + controls["limits"])
        and controls["scale"]["ok"]
        and controls["unit_fault"]["rejected"]
    ):
        raise ValueError("saved P02 controls did not pass")
    identities = {}
    runs = {}
    for method in ("fourier", "quantlib", "pde"):
        engine = data["engines"][method]
        if (
            engine["method"] != method
            or engine["settings_sha256"] != file_hash(recipe)
            or engine["script_sha256"] != file_hash(P02_SCRIPT)
            or engine["lock_sha256"] != file_hash(ROOT / "uv.lock")
        ):
            raise ValueError(f"saved {method} engine provenance mismatch")
        identities[method] = digest(engine)
        runs[method] = index_ids(data["runs"][method], expected)
    measured = {}
    for q in queries:
        point_id = q.point_id
        expected_point = {"point_id": point_id, "case_id": q.case_id, **q.physical}
        if p02_points[point_id] != expected_point:
            raise ValueError(f"P02 suite points disagree with validation array at {point_id}")
        physical = {**q.physical, "spot": q.physical["strike"] * math.exp(q.physical["x"])}
        for method, by_id in runs.items():
            row = by_id[point_id]
            if (
                row["suite_hash"] != data["suite_hash"]
                or row["engine_hash"] != identities[method]
                or row["physical"] != physical
            ):
                raise ValueError(
                    f"{method} suite, engine or physical coordinates differ at {point_id}"
                )
        fourier = runs["fourier"][point_id]["estimates"]["nodes"][-1]["values"]
        quantlib = runs["quantlib"][point_id]["estimates"]["order"][-1]["values"]
        pde = runs["pde"][point_id]["estimates"]["space"][-1]["values"]
        for name in OUTPUTS:
            if comparison[point_id]["outputs"][name]["value"] != fourier[name]:
                raise ValueError(f"P02 comparison and Fourier values differ at {point_id} {name}")
        measured[point_id] = {
            name: {
                "reference": fourier[name],
                "comparison": quantlib[name] if name == "u" else pde[name],
                "status": comparison[point_id]["outputs"][name]["status"],
                "floor": comparison[point_id]["outputs"][name]["floor"],
            }
            for name in OUTPUTS
        }
    provenance = {
        "p02_data_sha256": evidence["data_sha256"],
        "p02_suite_sha256": data["suite_hash"],
        "settings_sha256": file_hash(recipe),
        "p02_engine_sha256": identities,
        "p02_script_sha256": file_hash(P02_SCRIPT),
    }
    return measured, provenance


def slice_masks(points: FloatArray) -> dict[str, BoolArray]:
    x, nu, tau = points[..., 5], points[..., 6], points[..., 7]
    atm, expiry = np.abs(x) <= 0.05, tau == 0
    in_box = (
        np.all((points[..., :5] >= BRANCH_LOWER) & (points[..., :5] <= BRANCH_UPPER), axis=-1)
        & (np.abs(x) <= 2)
        & (nu >= 0.01)
        & (nu <= 0.4)
        & (tau >= 0)
        & (tau <= 1)
    )
    passes = feller(points[..., :5])
    return {
        "headline": ~expiry,
        "atm": atm & ~expiry,
        "wings": ~atm & ~expiry,
        "short_positive_time": (tau > 0) & (tau <= 0.05),
        "low_variance": (nu <= 0.04) & ~expiry,
        "high_variance": (nu >= 0.30) & ~expiry,
        "in_box": in_box & ~expiry,
        "out_of_box": ~in_box & ~expiry,
        "passes_feller": passes & ~expiry,
        "fails_feller": ~passes & ~expiry,
        "expiry": expiry,
    }


def replay(store: Path, cfg: Config) -> dict[str, Any]:
    manifest, points = load_validation(store)
    queries = select_validation(points, cfg)
    measured, provenance = reference_rows(store, cfg, queries)
    summaries = {}
    signed = {}
    for label, mask in slice_masks(points).items():
        requested = int(np.count_nonzero(mask))
        ids = [q.point_id for q in queries if mask[q.index]]
        summaries[label] = {}
        for name in OUTPUTS:
            values = {point_id: measured[point_id][name] for point_id in ids}
            refs = {
                point_id: ReferenceValue(item["status"], item["reference"], item["floor"])
                for point_id, item in values.items()
            }
            comparison = {point_id: item["comparison"] for point_id, item in values.items()}
            summaries[label][name], errors = score(requested, refs, comparison)
            if label == "headline":
                signed[name] = errors
    if summaries["headline"]["u"]["requested"] != manifest["counts"]["headline"]:
        raise ValueError("validation headline count does not reconcile to the split manifest")
    return {
        "mode": "independent numerical comparison of measured validation inputs",
        "validation_suite_sha256": manifest["suite_sha256"],
        "provenance": provenance,
        "measured": measured,
        "signed_errors": signed,
        "summary": summaries,
    }


def rejects(action: Any, expected: str) -> None:
    try:
        action()
    except ValueError as error:
        if expected in str(error):
            return
        raise
    raise AssertionError(f"expected ValueError containing {expected}")


def self_test() -> None:
    a = ReferenceValue("accepted", 0.0, 0.0)
    refs = {
        "z": a,
        "a": a,
        "small": a,
        "failed": ReferenceValue("failed"),
        "unresolved": ReferenceValue("unresolved", 0.25),
        "kink": ReferenceValue("undefined"),
    }
    other = {"z": -3.0, "a": 3.0, "small": 1.0, "failed": None, "unresolved": None, "kink": None}
    counts, errors = score(7, refs, other)
    assert math.isclose(counts["rmse"], math.sqrt(19 / 3), rel_tol=1e-15, abs_tol=0.0)
    assert {k: v for k, v in counts.items() if k != "rmse"} == {
        "requested": 7,
        "eligible": 3,
        "scored": 3,
        "unrun": 1,
        "failed": 1,
        "unresolved": 2,
        "undefined": 1,
        "mae": 7 / 3,
        "p95": 3.0,
        "max": 3.0,
        "max_point_id": "a",
    }
    assert errors == {"a": 3.0, "small": 1.0, "z": -3.0}
    many = {str(i): a for i in range(20)}
    ranked, _ = score(20, many, {str(i): float(i) for i in range(20)})
    assert ranked["p95"] == 18 and ranked["max"] == 19
    empty, no_errors = score(0, {}, {})
    assert not no_errors and empty["scored"] == 0
    assert all(empty[k] is None for k in ("mae", "rmse", "p95", "max", "max_point_id"))
    rejects(lambda: score(7, refs, {k: v for k, v in other.items() if k != "a"}), "point IDs")
    rejects(lambda: score(7, refs, {**other, "a": float("nan")}), "eligible point a")
    rejects(lambda: score(7, refs, {**other, "a": float("inf")}), "eligible point a")
    rejects(lambda: score(7, refs, {**other, "a": None}), "eligible point a")
    rejects(lambda: index_ids([{"point_id": "a"}] * 2, {"a"}), "duplicate")
    rejects(lambda: index_ids([], {"a"}), "missing")
    rejects(lambda: index_ids([{"point_id": "b"}], {"a"}), "unexpected")
    print(
        "Metric controls passed: signed errors, nearest rank, ties, status totals, "
        "empty slice, bad IDs and missing/nonfinite eligible values"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command", choices=("pilot", "freeze", "measure-reference", "replay", "self-test")
    )
    parser.add_argument("--store", type=Path)
    parser.add_argument(
        "--write-evidence", action="store_true", help="Create the tracked manifest or metrics once"
    )
    args = parser.parse_args()
    if args.write_evidence and args.command not in {"freeze", "replay"}:
        parser.error("only freeze and replay can write tracked evidence")
    if args.command == "self-test":
        self_test()
        return
    if args.store is None:
        parser.error("--store is required")
    store = args.store.resolve()
    if not store.is_relative_to(ROOT / "data") or store == ROOT / "data":
        parser.error("--store must name an ignored directory under data/")
    cfg = Config.model_validate(yaml.safe_load(CONFIG.read_text()))
    if args.command in {"pilot", "freeze"}:
        manifest = freeze(store, cfg, pilot=args.command == "pilot")
        if args.command == "freeze":
            if args.write_evidence:
                write_json(MANIFEST, manifest)
            elif encoded(read_json(MANIFEST)) != encoded(manifest):
                raise ValueError("regenerated inputs differ from the tracked manifest")
            print(
                "Tracked freeze manifest verified"
                if not args.write_evidence
                else "Tracked freeze manifest written"
            )
    elif args.command == "measure-reference":
        measure_reference(store, cfg)
    else:
        result = replay(store, cfg)
        if args.write_evidence:
            write_json(METRICS, result)
        elif encoded(read_json(METRICS)) != encoded(result):
            raise ValueError("saved validation metrics differ")
        print(f"Validation replay {result['validation_suite_sha256']}")
        for name, row in result["summary"]["headline"].items():
            print(name, row)


if __name__ == "__main__":
    main()

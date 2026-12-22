"""Validate CLI and YAML at the command boundary (REPO_BUILD_GUIDE §5.2)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SerializerFunctionWrapHandler,
    field_validator,
    model_serializer,
    model_validator,
)

from deep_svm.model import DeepONetConfig
from deep_svm.reference import FourierSettings, Point
from deep_svm.schema import public_path

ROOT = Path(__file__).resolve().parents[2]


class SettingsModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Domain(SettingsModel):
    reference_cases: Path


class Target(SettingsModel):
    store: Path
    manifest: Path


class LabelPolicy(BaseModel):
    """Frozen P02 budgets and floors. Nothing here is tuned on the validation split."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    coarse_cutoff: int = Field(gt=0)
    coarse_nodes: int = Field(gt=0)
    coarse_order: int = Field(ge=1, le=192)
    bump_fractions: tuple[float, float]
    price_tolerance: float = Field(gt=0)
    controls_tolerance: float = Field(gt=0)
    greek_tolerances: tuple[float, float]
    pde_tolerances: tuple[float, float, float]
    floors: tuple[float, float, float]
    short_tau: float = Field(gt=0)
    # P02 confirm-short accepted u with this floor, above the ordinary one (Q-A02).
    short_u_floor: float = Field(gt=0)

    @property
    def tolerances(self) -> tuple[float, float, float]:
        return (self.price_tolerance, *self.greek_tolerances)


class AuditSettings(BaseModel):
    """Selection seed, per-stratum sizes and the final two levels of each P02 PDE sweep."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    seed: int
    counts: dict[str, int]
    space: tuple[tuple[float, float], tuple[float, float]]
    steps: tuple[int, int]
    domain: tuple[tuple[float, float], tuple[float, float]]
    chunk_points: int = Field(gt=0)
    # The previous domain level bounds the audit. Queries must lie strictly inside it.
    max_abs_x: float = Field(gt=0)


class LabelSettings(LabelPolicy):
    """Bulk labeling policy plus where and how to run it."""

    store: Path
    chunk_vectors: int = Field(gt=0)
    workers: int = Field(gt=0)
    audit: AuditSettings


class Settings(SettingsModel):
    fourier: FourierSettings
    quantlib_order: int = Field(ge=1, le=192)
    targets: dict[str, Target]
    labels: LabelSettings


class ReferenceConfig(SettingsModel):
    fourier: FourierSettings
    quantlib_order: int = Field(ge=1, le=192)
    points: tuple[Point, ...] = Field(min_length=1)


class ScoreConfig(SettingsModel):
    reference: Path
    predictions: Path

    @field_validator("reference", "predictions")
    @classmethod
    def validate_public_path(cls, path: Path) -> Path:
        return public_path(path)


def _settings(root: Path) -> Settings:
    return Settings.model_validate(
        yaml.safe_load(public_path(root / "config/settings.yaml").read_text(encoding="utf-8"))
    )


def reference_config(root: Path = ROOT) -> ReferenceConfig:
    settings = _settings(root)
    domain = Domain.model_validate(
        yaml.safe_load(public_path(root / "config/domain.yaml").read_text(encoding="utf-8"))
    )
    path = public_path(root / domain.reference_cases)
    cases = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(cases, dict) or "points" not in cases:
        raise ValueError(f"{path}: missing reference points")
    return ReferenceConfig(
        fourier=settings.fourier, quantlib_order=settings.quantlib_order, points=cases["points"]
    )


def validation_config(target: str, root: Path = ROOT) -> Target:
    targets = _settings(root).targets
    if target not in targets:
        raise ValueError(f"unknown target {target!r}; choose from {sorted(targets)}")
    selected = targets[target]
    return Target(
        store=public_path(root / selected.store),
        manifest=public_path(root / selected.manifest),
    )


@dataclass(frozen=True)
class LabelRun:
    """Everything a labeling command needs, validated once at the boundary."""

    root: Path
    fourier: FourierSettings
    order: int
    labels: LabelSettings
    target: Target

    @property
    def store(self) -> Path:
        return public_path(self.root / self.labels.store)


def label_config(target: str = "local", root: Path = ROOT) -> LabelRun:
    settings = _settings(root)
    return LabelRun(
        root,
        settings.fourier,
        settings.quantlib_order,
        settings.labels,
        validation_config(target, root),
    )


# --------------------------------------------------------------------------- training (A04)


class ModelSettings(SettingsModel):
    """Architecture plus (B04M) the base function of the price ansatz.

    ``base`` and ``epsilon`` are left OUT of the canonical dump while they hold their defaults
    (``eq10``, no epsilon). The config fingerprint hashes that dump, so every config and
    checkpoint written before B04M keeps its fingerprint and still resumes; a non-default base
    changes the fingerprint, so a run can never resume under another base.
    """

    width: int = Field(ge=1)
    p: int = Field(ge=1)
    depth: int = Field(ge=1)
    base: Literal[
        "eq10", "payoff_signed", "smooth_payoff", "black_scholes", "integrated_variance"
    ] = "eq10"
    epsilon: float | None = Field(default=None, gt=0, allow_inf_nan=False)

    @model_validator(mode="after")
    def epsilon_matches_base(self) -> ModelSettings:
        if self.base == "smooth_payoff" and self.epsilon is None:
            raise ValueError("model.base 'smooth_payoff' needs model.epsilon > 0")
        if self.base != "smooth_payoff" and self.epsilon is not None:
            raise ValueError(f"model.epsilon is only for base 'smooth_payoff', not {self.base!r}")
        return self

    @model_serializer(mode="wrap")
    def _omit_defaults(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        out = handler(self)
        if self.base == "eq10":
            out.pop("base", None)
        if self.epsilon is None:
            out.pop("epsilon", None)
        return out

    def network(self) -> DeepONetConfig:
        """The model-side config (the one place settings become a DeepONetConfig)."""
        return DeepONetConfig(self.width, self.p, self.depth, self.base, self.epsilon)


class DataSettings(SettingsModel):
    """Point-set sizes. The ONLY field R and B baselines may differ in is ``warp``.

    There are no seed fields on purpose: every Sobol stream and generator is derived from the
    run seed by ``train.seeds.derive_seed`` (a SeedSequence keyed by stream name), so R and B at
    the same run seed share every draw except the x warp, and streams cannot collide.
    """

    warp: Literal["R", "B"]
    interior: int = Field(ge=1)
    atm: int = Field(ge=1)
    boundary: int = Field(ge=2)
    validation: int = Field(ge=1)


class BatchSizes(SettingsModel):
    interior: int = Field(ge=1)
    atm: int = Field(ge=1)
    boundary: int = Field(ge=1)


class AdamSettings(SettingsModel):
    steps: int = Field(ge=1)
    lr0: float = Field(gt=0)
    halving_steps: int = Field(ge=1)
    # Plan A6: continuous 1e-4 * 2^(-step/2000) is the primary schedule; staircase is the
    # sensitivity comparison (halve once every ``halving_steps`` updates).
    schedule: Literal["continuous", "staircase"] = "continuous"
    betas: tuple[float, float] = (0.9, 0.999)
    eps: float = Field(default=1e-8, gt=0)
    # Plan section 3 (governs v1.1): every update draws a minibatch from each set, with an
    # independent mean per loss component. "full" is the Appendix A6 historical reconstruction
    # (whole pools every update) and is kept only for that purpose.
    batching: Literal["minibatch", "full"]
    batch: BatchSizes | None = None

    @model_validator(mode="after")
    def batch_matches_mode(self) -> AdamSettings:
        if self.batching == "minibatch" and self.batch is None:
            raise ValueError("adam.batching 'minibatch' needs adam.batch (interior, atm, boundary)")
        if self.batching == "full" and self.batch is not None:
            raise ValueError("adam.batching 'full' uses whole pools; remove adam.batch")
        return self


class RarSettings(SettingsModel):
    every: int = Field(ge=1)
    candidates: int = Field(ge=1)
    replace: int = Field(ge=1)

    @model_validator(mode="after")
    def replace_fits(self) -> RarSettings:
        if self.replace > self.candidates:
            raise ValueError("rar.replace cannot exceed rar.candidates: nothing to replace with")
        return self


class LbfgsSettings(SettingsModel):
    iterations: int = Field(ge=0)
    history: int = Field(ge=1)
    # New boundary rows appended to the frozen set before L-BFGS (plan A6: "add 2,048").
    extra_boundary: int = Field(ge=0)
    # Iterations per ``optimizer.step`` call; a checkpoint is written after each segment.
    segment: int = Field(ge=1)


class CheckpointSettings(SettingsModel):
    adam_every: int = Field(ge=1)


class TrainConfig(SettingsModel):
    """Everything a training run needs, validated once at the boundary (REPO_BUILD_GUIDE §5.2).

    Float64 only: the derivative gates (A03) are float64 and no float32 evidence exists, so a
    ``dtype`` knob would be an untested promise. ``device`` is explicit, never auto-detected,
    so a run that was asked for CUDA fails loudly instead of silently training on a CPU.
    """

    seed: int
    device: Literal["cpu", "cuda"] = "cpu"
    chunk_size: int = Field(ge=1)
    model: ModelSettings
    data: DataSettings
    adam: AdamSettings
    rar: RarSettings
    lbfgs: LbfgsSettings
    checkpoint: CheckpointSettings
    # Held-out interior residual is evaluated every ``validation_every`` Adam steps.
    validation_every: int = Field(ge=1)

    @model_validator(mode="after")
    def consistent(self) -> TrainConfig:
        if self.rar.replace > self.data.interior:
            raise ValueError("rar.replace cannot exceed the interior pool size")
        batch = self.adam.batch
        if batch is not None and (
            batch.interior > self.data.interior
            or batch.atm > self.data.atm
            or batch.boundary > self.data.boundary
        ):
            raise ValueError("adam.batch cannot exceed the pool sizes in data")
        return self


def train_config(path: Path, root: Path = ROOT) -> TrainConfig:
    """Load and validate a training YAML. Relative paths resolve against the repo root."""
    resolved = public_path(path if path.is_absolute() else root / path)
    payload = yaml.safe_load(resolved.read_text(encoding="utf-8"))
    return TrainConfig.model_validate(payload)

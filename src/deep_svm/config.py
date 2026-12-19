"""Validate CLI and YAML at the command boundary (REPO_BUILD_GUIDE §5.2)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator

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

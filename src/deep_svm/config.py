"""Validate CLI and YAML at the command boundary (REPO_BUILD_GUIDE §5.2)."""

from __future__ import annotations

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


class Settings(SettingsModel):
    fourier: FourierSettings
    quantlib_order: int = Field(ge=1, le=192)
    targets: dict[str, Target]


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

"""Typed, validated configuration.

Every knob that changes a result lives here and is validated on load, so an
invalid run fails at startup with a readable message instead of halfway through
training with a numpy broadcast error.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from dqd.corruption import DEFAULT_WEIGHTS, CorruptionConfig, DefectType

__all__ = [
    "CorruptionSettings",
    "SplitSettings",
    "ModelSettings",
    "ThresholdSettings",
    "PathSettings",
    "Settings",
    "load_settings",
]

DEFAULT_CONFIG_PATH = Path("configs/default.yaml")


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class CorruptionSettings(_Strict):
    """Corruption rate, seed and family mix."""

    rate: float = Field(default=0.15, ge=0.0, lt=1.0)
    seed: int = Field(default=42, ge=0)
    replicas: int = Field(default=8, ge=1, le=64)
    """Independent corruption passes per split.

    The clean dataset has only 545 rows, which leaves roughly 20 defective test
    records - far too few to measure per-family recall. Each replica re-corrupts
    the *same* clean split with a fresh seed, so the evaluation set grows without
    any clean row ever crossing the train/test boundary.
    """
    weights: dict[str, float] = Field(
        default_factory=lambda: {key.value: value for key, value in DEFAULT_WEIGHTS.items()}
    )

    @model_validator(mode="after")
    def _validate_weights(self) -> CorruptionSettings:
        known = {member.value for member in DefectType}
        unknown = sorted(set(self.weights) - known)
        if unknown:
            raise ValueError(f"unknown defect types in weights: {', '.join(unknown)}")
        if any(value < 0 for value in self.weights.values()):
            raise ValueError("corruption weights must be non-negative")
        if sum(self.weights.values()) <= 0:
            raise ValueError("corruption weights must sum to a positive number")
        return self

    def to_corruption_config(self, *, seed_offset: int = 0) -> CorruptionConfig:
        """Build the runtime injector config, offsetting the seed per split."""
        return CorruptionConfig(
            rate=self.rate,
            seed=self.seed + seed_offset,
            weights={DefectType(key): value for key, value in self.weights.items()},
        )


class SplitSettings(_Strict):
    """Train / validation / test proportions, applied to the clean data."""

    test_size: float = Field(default=0.25, gt=0.0, lt=1.0)
    val_size: float = Field(default=0.20, gt=0.0, lt=1.0)
    seed: int = Field(default=7, ge=0)

    @model_validator(mode="after")
    def _validate_sizes(self) -> SplitSettings:
        if self.test_size + self.val_size >= 1.0:
            raise ValueError("test_size + val_size must leave room for a training split")
        return self


class ModelSettings(_Strict):
    """Which estimator to train and with what hyperparameters."""

    name: Literal["hist_gradient_boosting", "random_forest", "logistic_regression"] = (
        "random_forest"
    )
    seed: int = Field(default=42, ge=0)
    params: dict[str, Any] = Field(default_factory=dict)
    compare_with: list[str] = Field(
        default_factory=lambda: ["hist_gradient_boosting", "logistic_regression"]
    )


class ThresholdSettings(_Strict):
    """How the decision threshold is chosen on the validation split."""

    objective: Literal["f1", "recall_at_precision"] = "f1"
    min_precision: float = Field(default=0.90, gt=0.0, le=1.0)


class PathSettings(_Strict):
    """Filesystem layout. Relative paths resolve against the repository root."""

    data: Path = Path("data/raw/housing.csv")
    artifacts: Path = Path("artifacts")
    images: Path = Path("docs/images")


class Settings(_Strict):
    """Root configuration object."""

    corruption: CorruptionSettings = Field(default_factory=CorruptionSettings)
    split: SplitSettings = Field(default_factory=SplitSettings)
    model: ModelSettings = Field(default_factory=ModelSettings)
    threshold: ThresholdSettings = Field(default_factory=ThresholdSettings)
    paths: PathSettings = Field(default_factory=PathSettings)


def load_settings(path: str | Path | None = None) -> Settings:
    """Load settings from YAML, falling back to validated defaults.

    Args:
        path: YAML file to read. ``None`` uses ``configs/default.yaml`` when it
            exists, otherwise the built-in defaults.

    Raises:
        FileNotFoundError: If an explicit ``path`` does not exist.
        ValueError: If the YAML is not a mapping or fails validation.
    """
    if path is None:
        if not DEFAULT_CONFIG_PATH.exists():
            return Settings()
        path = DEFAULT_CONFIG_PATH

    config_path = Path(path)
    if not config_path.exists():
        raise FileNotFoundError(f"config file not found: {config_path}")

    try:
        raw = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as error:
        raise ValueError(f"{config_path} is not valid YAML: {error}") from error

    if not isinstance(raw, dict):
        raise ValueError(f"{config_path} must contain a top-level mapping")
    return Settings.model_validate(raw)

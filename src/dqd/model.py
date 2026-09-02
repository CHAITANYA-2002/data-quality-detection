"""Tier 2: the estimator, its persistence format and the serving-time contract.

:class:`DetectionModel` bundles everything needed to score a record the same way
it was scored during evaluation: the fitted feature extractor, the fitted
estimator, the decision threshold chosen on validation, and the metadata that
says which code and config produced it. Persisting the estimator alone is how
train/serve skew gets in.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from dqd.features import FeatureExtractor
from dqd.rules import RuleEngine
from dqd.schema import HOUSING_SCHEMA, TableSchema

__all__ = ["MODEL_BUILDERS", "build_estimator", "ModelMetadata", "DetectionModel"]

_DEFAULT_PARAMS: dict[str, dict[str, Any]] = {
    "hist_gradient_boosting": {
        "max_iter": 300,
        "learning_rate": 0.08,
        "max_leaf_nodes": 31,
        "min_samples_leaf": 10,
        "l2_regularization": 1.0,
        "early_stopping": True,
        "validation_fraction": 0.15,
        "class_weight": "balanced",
    },
    "random_forest": {
        "n_estimators": 400,
        "min_samples_leaf": 2,
        "max_features": "sqrt",
        "class_weight": "balanced_subsample",
        "n_jobs": -1,
    },
    "logistic_regression": {"C": 1.0, "max_iter": 2000, "class_weight": "balanced"},
}


def _build_hist_gradient_boosting(seed: int, params: dict[str, Any]) -> BaseEstimator:
    return HistGradientBoostingClassifier(random_state=seed, **params)


def _build_random_forest(seed: int, params: dict[str, Any]) -> BaseEstimator:
    return RandomForestClassifier(random_state=seed, **params)


def _build_logistic_regression(seed: int, params: dict[str, Any]) -> BaseEstimator:
    return Pipeline(
        [
            ("scale", StandardScaler()),
            ("clf", LogisticRegression(random_state=seed, **params)),
        ]
    )


MODEL_BUILDERS = {
    "hist_gradient_boosting": _build_hist_gradient_boosting,
    "random_forest": _build_random_forest,
    "logistic_regression": _build_logistic_regression,
}


def build_estimator(name: str, seed: int = 42, params: dict[str, Any] | None = None) -> BaseEstimator:
    """Instantiate a supported estimator with tested defaults.

    Args:
        name: Key from :data:`MODEL_BUILDERS`.
        seed: Random state, threaded through for reproducibility.
        params: Overrides merged over the defaults for ``name``.

    Raises:
        KeyError: If ``name`` is not a supported estimator.
    """
    if name not in MODEL_BUILDERS:
        supported = ", ".join(sorted(MODEL_BUILDERS))
        raise KeyError(f"unknown model {name!r}; supported models are: {supported}")
    merged = {**_DEFAULT_PARAMS[name], **(params or {})}
    return MODEL_BUILDERS[name](seed, merged)


@dataclass(frozen=True, slots=True)
class ModelMetadata:
    """Provenance recorded alongside the weights."""

    model_name: str
    dqd_version: str
    trained_at: str
    n_train_rows: int
    positive_rate: float
    feature_names: tuple[str, ...]
    threshold: float
    config: dict[str, Any] = field(default_factory=dict)

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2, default=str)


@dataclass(frozen=True, slots=True)
class DetectionModel:
    """A trained tier 2 detector plus the tier 1 engine it composes with."""

    extractor: FeatureExtractor
    estimator: BaseEstimator
    metadata: ModelMetadata
    schema: TableSchema = HOUSING_SCHEMA

    @property
    def threshold(self) -> float:
        return self.metadata.threshold

    def score(self, frame: pd.DataFrame, batches: pd.Series | None = None) -> pd.Series:
        """Probability that each record is defective, from tier 2 alone."""
        features = self.extractor.transform(frame, batches)
        aligned = features.reindex(columns=list(self.metadata.feature_names), fill_value=0.0)
        probabilities = self.estimator.predict_proba(aligned.to_numpy())[:, 1]
        return pd.Series(probabilities, index=frame.index, name="defect_probability")

    def predict(
        self,
        frame: pd.DataFrame,
        threshold: float | None = None,
        batches: pd.Series | None = None,
    ) -> pd.Series:
        """Tier 2 verdict at ``threshold`` (defaults to the fitted threshold)."""
        cut = self.threshold if threshold is None else threshold
        return (self.score(frame, batches) >= cut).astype("int8").rename("prediction")

    def detect(
        self,
        frame: pd.DataFrame,
        threshold: float | None = None,
        *,
        batches: pd.Series | None = None,
        check_duplicates: bool = True,
    ) -> pd.DataFrame:
        """Run the full two-tier system and explain every verdict.

        Returns one row per input record with the tier 1 verdict, the tier 2
        probability, the combined decision and the list of rules that fired.
        """
        engine = RuleEngine(self.schema, check_duplicates=check_duplicates)
        report = engine.evaluate(frame, batches)
        rule_hit = report.predictions.astype(bool)
        probability = self.score(frame, batches)
        cut = self.threshold if threshold is None else threshold
        model_hit = probability >= cut

        fired = report.rule_flags.apply(
            lambda row: ", ".join(sorted(report.rule_flags.columns[row.to_numpy()])), axis=1
        )
        return pd.DataFrame(
            {
                "rule_violation": rule_hit.astype("int8"),
                "rules_fired": fired,
                "defect_probability": probability.round(6),
                "model_violation": model_hit.astype("int8"),
                "is_defective": (rule_hit | model_hit).astype("int8"),
                "verdict": np.where(
                    rule_hit, "rule_violation", np.where(model_hit, "model_anomaly", "clean")
                ),
            },
            index=frame.index,
        )

    def save(self, directory: str | Path) -> Path:
        """Persist extractor, estimator and metadata under ``directory``."""
        target = Path(directory)
        target.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {"extractor": self.extractor, "estimator": self.estimator, "metadata": self.metadata},
            target / "model.joblib",
            compress=3,
        )
        (target / "metadata.json").write_text(self.metadata.to_json(), encoding="utf-8")
        return target / "model.joblib"

    @classmethod
    def load(cls, directory: str | Path, schema: TableSchema = HOUSING_SCHEMA) -> DetectionModel:
        """Load a model saved by :meth:`save`.

        Raises:
            FileNotFoundError: If no ``model.joblib`` exists under ``directory``.
        """
        path = Path(directory) / "model.joblib"
        if not path.exists():
            raise FileNotFoundError(
                f"no trained model at {path}. Train one first: `dqd train`"
            )
        payload = joblib.load(path)
        return cls(
            extractor=payload["extractor"],
            estimator=payload["estimator"],
            metadata=payload["metadata"],
            schema=schema,
        )

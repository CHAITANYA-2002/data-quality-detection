"""Learned reconstruction residuals - the signal that catches subtle defects.

A schema rule asks "is this cell inside its allowed set?". A residual asks a
harder question: "given everything else in this record, is this cell the value we
would have predicted?". That is what separates a genuine 4,720 sq ft house from a
7,420 sq ft house whose digits were transposed at data entry - both are perfectly
legal values, only one is inconsistent with the rest of its row.

For each numeric column we fit a small gradient-boosted regressor that predicts
that column from every other column, then feed the robustly standardised residual
to the detector as a feature.

The regressors are fitted on training rows that pass the tier 1 contract. Soft
defects survive that filter, so the fit set carries a few percent contamination;
boosted trees with shallow leaves tolerate that, and the alternative - fitting on
labels - would leak the target into the features.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from dqd.rules import coerce_numeric
from dqd.schema import HOUSING_SCHEMA, TableSchema

__all__ = ["LOG_TARGETS", "ResidualEncoder", "ordinal_encode"]

#: Columns modelled on a log scale, where a 1000x unit error is a constant shift
#: rather than an astronomically large one.
LOG_TARGETS: frozenset[str] = frozenset({"price", "area"})

_MAD_TO_SIGMA = 1.4826
_RESIDUAL_CLIP = 50.0


def ordinal_encode(frame: pd.DataFrame, schema: TableSchema = HOUSING_SCHEMA) -> pd.DataFrame:
    """Encode categoricals by their position in the *contract* vocabulary.

    The mapping comes from the schema, not from the data, so it is identical at
    train time and at serving time and cannot drift between splits. Unknown
    values map to ``-1``; blanks map to NaN, which the regressors handle natively.
    """
    encoded: dict[str, pd.Series] = {}
    for spec in schema.categorical:
        lookup = {value: index for index, value in enumerate(spec.categories)}
        column = frame[spec.name]
        codes = column.astype(str).map(lookup).astype("float64").fillna(-1.0)
        encoded[spec.name] = codes.mask(column.isna(), np.nan)
    return pd.DataFrame(encoded, index=frame.index)


@dataclass(frozen=True, slots=True)
class _ResidualStats:
    median: float
    scale: float


class ResidualEncoder:
    """Per-column reconstruction models and their residual scales.

    Immutable: :meth:`fit` returns a new fitted encoder.
    """

    def __init__(
        self,
        schema: TableSchema = HOUSING_SCHEMA,
        *,
        models: dict[str, HistGradientBoostingRegressor] | None = None,
        stats: dict[str, _ResidualStats] | None = None,
        seed: int = 42,
        fitted: bool = False,
    ) -> None:
        self.schema = schema
        self.models = models or {}
        self.stats = stats or {}
        self.seed = seed
        self._fitted = fitted

    @property
    def feature_names(self) -> tuple[str, ...]:
        return tuple(f"{column}__residual_z" for column in self.schema.numeric_columns)

    @property
    def is_fitted(self) -> bool:
        """True once :meth:`fit` has run, even if no column had enough data.

        A column with too few usable rows is skipped and its residual is reported
        as 0.0. That is graceful degradation, not an unfitted encoder, so the two
        states must be distinguishable.
        """
        return self._fitted

    def fit(self, frame: pd.DataFrame) -> ResidualEncoder:
        """Fit one regressor per numeric column on ``frame``."""
        design = self._design_matrix(frame)
        models: dict[str, HistGradientBoostingRegressor] = {}
        stats: dict[str, _ResidualStats] = {}

        for target in self.schema.numeric_columns:
            observed = self._target_values(design, target)
            usable = observed.notna()
            predictors = design.drop(columns=[target]).loc[usable]
            if usable.sum() < 20 or predictors.empty:
                continue

            model = HistGradientBoostingRegressor(
                max_iter=200,
                learning_rate=0.08,
                max_leaf_nodes=15,
                min_samples_leaf=10,
                l2_regularization=1.0,
                random_state=self.seed,
            )
            model.fit(predictors.to_numpy(), observed[usable].to_numpy())
            residual = observed[usable].to_numpy() - model.predict(predictors.to_numpy())
            models[target] = model
            stats[target] = _residual_stats(residual)

        return ResidualEncoder(
            self.schema, models=models, stats=stats, seed=self.seed, fitted=True
        )

    def transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Standardised residual per numeric column, 0.0 where unmeasurable.

        Raises:
            RuntimeError: If called before :meth:`fit`.
        """
        if not self._fitted:
            raise RuntimeError("ResidualEncoder.transform called before fit")

        design = self._design_matrix(frame)
        features: dict[str, pd.Series] = {}
        for target in self.schema.numeric_columns:
            name = f"{target}__residual_z"
            model, stat = self.models.get(target), self.stats.get(target)
            if model is None or stat is None:
                features[name] = pd.Series(0.0, index=frame.index)
                continue

            predicted = model.predict(design.drop(columns=[target]).to_numpy())
            observed = self._target_values(design, target)
            residual = (observed.to_numpy() - predicted - stat.median) / stat.scale
            features[name] = (
                pd.Series(residual, index=frame.index).fillna(0.0).clip(-_RESIDUAL_CLIP, _RESIDUAL_CLIP)
            )
        return pd.DataFrame(features, index=frame.index)

    def _design_matrix(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Numeric columns coerced to float plus contract-encoded categoricals."""
        numeric = pd.DataFrame(
            {column: coerce_numeric(frame[column]) for column in self.schema.numeric_columns},
            index=frame.index,
        )
        return pd.concat([numeric, ordinal_encode(frame, self.schema)], axis=1)

    def _target_values(self, design: pd.DataFrame, target: str) -> pd.Series:
        values = design[target]
        if target in LOG_TARGETS:
            return np.log1p(values.clip(lower=0))
        return values


def _residual_stats(residual: np.ndarray) -> _ResidualStats:
    median = float(np.median(residual))
    mad = float(np.median(np.abs(residual - median)))
    scale = mad * _MAD_TO_SIGMA
    if scale <= 0:
        scale = float(np.std(residual)) or 1.0
    return _ResidualStats(median=median, scale=scale)

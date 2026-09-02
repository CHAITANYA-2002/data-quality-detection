"""Feature extraction for tier 2.

Two design rules drive this module.

1. **Features are computed from the raw record, never from an imputed one.**
   The original notebook imputed missing values before building ``X`` and then
   asked the model to detect the missingness it had just erased. Here the
   missingness indicator *is* a feature.
2. **Every fitted statistic comes from the training split only.** Reference
   medians and MADs are fitted on training rows that survive the tier 1 rule
   engine, which is exactly the information available at deployment time.

Robust z-scores use the median and the median absolute deviation rather than the
mean and standard deviation: with 15% contamination a mean-based z-score is
dragged toward the outliers it is meant to expose.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from dqd.residuals import ResidualEncoder
from dqd.rules import RuleEngine, RuleReport, coerce_numeric
from dqd.schema import HOUSING_SCHEMA, TableSchema

__all__ = ["RATIO_DEFINITIONS", "Z_CLIP", "FeatureStats", "FeatureExtractor"]

#: Derived quantities whose stability across records carries the relational
#: signal that no single-column rule can express.
RATIO_DEFINITIONS: tuple[tuple[str, str, str], ...] = (
    ("price_per_area", "price", "area"),
    ("price_per_bedroom", "price", "bedrooms"),
    ("area_per_bedroom", "area", "bedrooms"),
    ("area_per_story", "area", "stories"),
    ("bath_per_bed", "bathrooms", "bedrooms"),
    ("parking_per_bed", "parking", "bedrooms"),
)

_MAD_TO_SIGMA = 1.4826

#: Robust z-scores are clipped to this magnitude.
Z_CLIP = 1_000.0


def _safe_ratio(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    """Element-wise division yielding NaN instead of inf for zero denominators."""
    with np.errstate(divide="ignore", invalid="ignore"):
        result = numerator / denominator.replace(0, np.nan)
    return result.replace([np.inf, -np.inf], np.nan)


@dataclass(frozen=True, slots=True)
class FeatureStats:
    """Reference location and scale fitted on the training split."""

    medians: dict[str, float]
    scales: dict[str, float]

    def robust_z(self, key: str, values: pd.Series) -> pd.Series:
        """Standardise ``values`` against the fitted reference for ``key``."""
        median = self.medians.get(key, 0.0)
        scale = self.scales.get(key, 1.0)
        # Clipped so a single absurd cell cannot dominate scale-sensitive models.
        # Anything beyond 1e3 robust sigmas is equally "impossible" for our purposes.
        return ((values - median) / scale).clip(-Z_CLIP, Z_CLIP)


def _fit_location_scale(values: pd.Series) -> tuple[float, float]:
    """Median and MAD-derived scale, with fallbacks for degenerate columns."""
    clean = values.dropna()
    if clean.empty:
        return 0.0, 1.0
    median = float(clean.median())
    mad = float((clean - median).abs().median())
    scale = mad * _MAD_TO_SIGMA
    if scale <= 0:
        iqr = float(clean.quantile(0.75) - clean.quantile(0.25))
        scale = iqr if iqr > 0 else (float(clean.std(ddof=0)) or 1.0)
    return median, scale


class FeatureExtractor:
    """Turns raw (possibly dirty) records into a dense numeric feature matrix.

    Instances are immutable: :meth:`fit` returns a *new* extractor carrying the
    fitted statistics rather than mutating the receiver.
    """

    def __init__(
        self,
        schema: TableSchema = HOUSING_SCHEMA,
        *,
        stats: FeatureStats | None = None,
        residuals: ResidualEncoder | None = None,
        check_duplicates: bool = True,
        seed: int = 42,
    ) -> None:
        self.schema = schema
        self.stats = stats
        self.residuals = residuals
        self.check_duplicates = check_duplicates
        self.seed = seed
        self._engine = RuleEngine(schema, check_duplicates=check_duplicates)

    @property
    def is_fitted(self) -> bool:
        return self.stats is not None and self.residuals is not None

    def fit(self, frame: pd.DataFrame, batches: pd.Series | None = None) -> FeatureExtractor:
        """Fit reference statistics and residual models, returning a fitted copy.

        Rows that violate the tier 1 contract are excluded from the reference so
        injected junk does not define what normal looks like. This uses only
        information available at deployment time: the contract, not the labels.
        """
        report = self._engine.evaluate(frame, batches)
        reference = frame.loc[~report.predictions.astype(bool)]
        if reference.empty:
            reference = frame

        numeric = self._numeric_view(reference)
        medians: dict[str, float] = {}
        scales: dict[str, float] = {}

        for column in self.schema.numeric_columns:
            medians[column], scales[column] = _fit_location_scale(numeric[column])

        for name, left, right in RATIO_DEFINITIONS:
            medians[name], scales[name] = _fit_location_scale(
                _safe_ratio(numeric[left], numeric[right])
            )

        return FeatureExtractor(
            self.schema,
            stats=FeatureStats(medians=medians, scales=scales),
            residuals=ResidualEncoder(self.schema, seed=self.seed).fit(reference),
            check_duplicates=self.check_duplicates,
            seed=self.seed,
        )

    def transform(self, frame: pd.DataFrame, batches: pd.Series | None = None) -> pd.DataFrame:
        """Build the feature matrix for ``frame``.

        Raises:
            RuntimeError: If called before :meth:`fit`.
            ValueError: If contract columns are missing from ``frame``.
        """
        if self.stats is None or self.residuals is None:
            raise RuntimeError("FeatureExtractor.transform called before fit")
        missing = self.schema.missing_columns(list(frame.columns))
        if missing:
            raise ValueError(f"frame is missing contract columns: {', '.join(missing)}")

        report = self._engine.evaluate(frame, batches)
        numeric = self._numeric_view(frame)
        features: dict[str, pd.Series] = {}

        for column in self.schema.numeric_columns:
            values = numeric[column]
            features[f"{column}__is_null"] = report.cell_flags[f"null__{column}"].astype("int8")
            features[f"{column}__is_uncastable"] = report.cell_flags[f"type__{column}"].astype("int8")
            features[f"{column}__out_of_range"] = report.cell_flags[f"range__{column}"].astype("int8")
            features[f"{column}__robust_z"] = self.stats.robust_z(column, values).fillna(0.0)
            features[f"{column}__log1p"] = np.log1p(values.clip(lower=0)).fillna(0.0)

        for column in self.schema.categorical_columns:
            features[f"{column}__is_null"] = report.cell_flags[f"null__{column}"].astype("int8")
            features[f"{column}__unknown_category"] = report.cell_flags[
                f"category__{column}"
            ].astype("int8")

        ratio_z: list[pd.Series] = []
        for name, left, right in RATIO_DEFINITIONS:
            ratio = _safe_ratio(numeric[left], numeric[right])
            standardised = self.stats.robust_z(name, ratio).fillna(0.0).rename(name)
            features[f"{name}__value"] = ratio.fillna(0.0)
            features[f"{name}__robust_z"] = standardised
            ratio_z.append(standardised)

        features.update(self._aggregate_features(report, numeric, ratio_z))
        matrix = pd.DataFrame(features, index=frame.index)
        return pd.concat([matrix, self.residuals.transform(frame)], axis=1).astype("float64")

    def fit_transform(self, frame: pd.DataFrame, batches: pd.Series | None = None) -> pd.DataFrame:
        """Fit on ``frame`` then transform it. Only ever call this on the train split."""
        return self.fit(frame, batches).transform(frame, batches)

    def with_duplicate_check(self, enabled: bool) -> FeatureExtractor:
        """Return a copy whose batch-scoped duplicate features are on or off."""
        return FeatureExtractor(
            self.schema,
            stats=self.stats,
            residuals=self.residuals,
            check_duplicates=enabled,
            seed=self.seed,
        )

    def _numeric_view(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Numeric columns coerced to float, uncastable junk becoming NaN."""
        return pd.DataFrame(
            {column: coerce_numeric(frame[column]) for column in self.schema.numeric_columns},
            index=frame.index,
        )

    def _aggregate_features(
        self,
        report: RuleReport,
        numeric: pd.DataFrame,
        ratio_z: list[pd.Series],
    ) -> dict[str, pd.Series]:
        if self.stats is None:  # pragma: no cover - guarded by transform()
            raise RuntimeError("FeatureExtractor is not fitted")
        columns = report.cell_flags.columns
        numeric_z = pd.concat(
            [
                self.stats.robust_z(column, numeric[column]).fillna(0.0).rename(column)
                for column in self.schema.numeric_columns
            ],
            axis=1,
        )
        all_z = pd.concat([numeric_z, pd.concat(ratio_z, axis=1)], axis=1).abs()

        def _count(prefix: str) -> pd.Series:
            selected = columns[columns.str.startswith(prefix)]
            return report.cell_flags[selected].sum(axis=1).astype("float64")

        return {
            "n_null": _count("null__"),
            "n_uncastable": _count("type__"),
            "n_out_of_range": _count("range__"),
            "n_unknown_category": _count("category__"),
            "n_cross_field_violations": _count("cross_field__"),
            "n_rules_fired": report.violation_counts.astype("float64"),
            "is_duplicate": report.cell_flags["duplicate__row"].astype("float64"),
            "max_abs_robust_z": all_z.max(axis=1).fillna(0.0),
            "mean_abs_robust_z": all_z.mean(axis=1).fillna(0.0),
        }

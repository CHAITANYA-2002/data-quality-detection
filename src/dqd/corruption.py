"""Reproducible corruption injection with per-cell provenance.

Every injector records exactly which row and column it touched and why, so the
supervised label is the *ground truth of the injection*, not a proxy such as
"this row has a NaN". Deriving the label from a proxy is what made the original
notebook unlearnable: three of its four corruption families never produced a NaN
and were therefore labelled clean.

Defects are split into two families:

* **hard** - expressible as a schema constraint, so :mod:`dqd.rules` catches them
  deterministically;
* **soft** - satisfy every schema constraint yet are still wrong. These are the
  defects the model exists for.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import numpy as np
import pandas as pd

from dqd.schema import HOUSING_SCHEMA, TableSchema

__all__ = [
    "DefectType",
    "HARD_DEFECTS",
    "SOFT_DEFECTS",
    "DefectRecord",
    "CorruptionConfig",
    "CorruptionResult",
    "inject",
]


class DefectType(str, Enum):
    """The defect families this project simulates."""

    MISSING = "missing"
    TYPE_VIOLATION = "type_violation"
    RANGE_VIOLATION = "range_violation"
    UNKNOWN_CATEGORY = "unknown_category"
    UNIT_SCALE = "unit_scale"
    DIGIT_TRANSPOSITION = "digit_transposition"
    COLUMN_SWAP = "column_swap"
    DUPLICATE_ROW = "duplicate_row"
    PLAUSIBLE_OUTLIER = "plausible_outlier"


HARD_DEFECTS: frozenset[DefectType] = frozenset(
    {
        DefectType.MISSING,
        DefectType.TYPE_VIOLATION,
        DefectType.RANGE_VIOLATION,
        DefectType.UNKNOWN_CATEGORY,
    }
)

SOFT_DEFECTS: frozenset[DefectType] = frozenset(
    {
        DefectType.UNIT_SCALE,
        DefectType.DIGIT_TRANSPOSITION,
        DefectType.COLUMN_SWAP,
        DefectType.DUPLICATE_ROW,
        DefectType.PLAUSIBLE_OUTLIER,
    }
)

DEFAULT_WEIGHTS: dict[DefectType, float] = {
    DefectType.MISSING: 0.18,
    DefectType.TYPE_VIOLATION: 0.12,
    DefectType.RANGE_VIOLATION: 0.12,
    DefectType.UNKNOWN_CATEGORY: 0.12,
    DefectType.UNIT_SCALE: 0.12,
    DefectType.DIGIT_TRANSPOSITION: 0.12,
    DefectType.COLUMN_SWAP: 0.10,
    DefectType.DUPLICATE_ROW: 0.06,
    DefectType.PLAUSIBLE_OUTLIER: 0.06,
}

# Literal junk seen in real exports: sentinel strings, placeholder markers,
# spreadsheet error cells.
NON_NUMERIC_TOKENS: tuple[str, ...] = ("unknown", "error", "###", "N/A", "n/a", "-", "NULL")

# Category values that are wrong but look plausible: casing drift, whitespace,
# free-text answers.
BAD_CATEGORY_TOKENS: tuple[str, ...] = ("random_value", "YES", "No ", "maybe", "UNKNOWN", "1")

# Columns whose values may be swapped with one another without violating any
# schema constraint (same dtype, overlapping ranges, no cross-field invariant).
SWAPPABLE_PAIRS: tuple[tuple[str, str], ...] = (("bedrooms", "stories"),)

# Multiplier ranges used to push a value far outside the empirical distribution
# while staying inside the contract, keyed by column.
PLAUSIBLE_OUTLIER_RANGES: dict[str, tuple[float, float]] = {
    "price": (2.0e7, 5.0e7),
    "area": (3.0e4, 8.0e4),
    "bedrooms": (12.0, 25.0),
    "bathrooms": (9.0, 18.0),
    "stories": (20.0, 60.0),
    "parking": (10.0, 18.0),
}


@dataclass(frozen=True, slots=True)
class DefectRecord:
    """One injected defect, addressed by positional row index."""

    row: int
    column: str
    defect: DefectType
    original: Any
    corrupted: Any


@dataclass(frozen=True, slots=True)
class CorruptionConfig:
    """How much to corrupt and in what proportions."""

    rate: float = 0.15
    seed: int = 42
    weights: dict[DefectType, float] = field(default_factory=lambda: dict(DEFAULT_WEIGHTS))

    def __post_init__(self) -> None:
        if not 0.0 <= self.rate < 1.0:
            raise ValueError(f"rate must be in [0, 1), got {self.rate}")
        if not self.weights:
            raise ValueError("weights must not be empty")
        if any(weight < 0 for weight in self.weights.values()):
            raise ValueError("weights must be non-negative")
        if sum(self.weights.values()) <= 0:
            raise ValueError("weights must sum to a positive number")

    def normalised_weights(self) -> tuple[tuple[DefectType, ...], np.ndarray]:
        types = tuple(self.weights)
        raw = np.array([self.weights[t] for t in types], dtype=float)
        return types, raw / raw.sum()


@dataclass(frozen=True, slots=True)
class CorruptionResult:
    """A corrupted frame plus the provenance needed to build honest labels."""

    frame: pd.DataFrame
    defects: tuple[DefectRecord, ...]

    @property
    def labels(self) -> pd.Series:
        """Row-level binary target: 1 if the row carries at least one defect."""
        target = pd.Series(0, index=self.frame.index, dtype="int8", name="is_defective")
        if self.defects:
            target.iloc[[record.row for record in self.defects]] = 1
        return target

    @property
    def row_defect_types(self) -> pd.Series:
        """Per-row defect family (empty string for clean rows).

        Rows carry at most one defect family by construction, so the mapping is
        unambiguous and per-family recall is well defined.
        """
        types = pd.Series("", index=self.frame.index, dtype=object, name="defect_type")
        for record in self.defects:
            types.iloc[record.row] = record.defect.value
        return types

    def defect_frame(self) -> pd.DataFrame:
        """Provenance as a tidy frame - the audit trail for every injected cell."""
        return pd.DataFrame(
            [
                {
                    "row": record.row,
                    "column": record.column,
                    "defect": record.defect.value,
                    "family": "hard" if record.defect in HARD_DEFECTS else "soft",
                    "original": record.original,
                    "corrupted": record.corrupted,
                }
                for record in self.defects
            ],
            columns=["row", "column", "defect", "family", "original", "corrupted"],
        )

    def summary(self) -> pd.DataFrame:
        """Counts per defect family, ready for plotting or logging."""
        frame = self.defect_frame()
        if frame.empty:
            return pd.DataFrame(columns=["defect", "family", "rows"])
        grouped = (
            frame.groupby(["defect", "family"], as_index=False)["row"]
            .nunique()
            .rename(columns={"row": "rows"})
        )
        return grouped.sort_values("rows", ascending=False, ignore_index=True)


_CROSS_FIELD_OPERATORS = {
    "<=": lambda left, right: left <= right,
    "<": lambda left, right: left < right,
    ">=": lambda left, right: left >= right,
    ">": lambda left, right: left > right,
}


def _record(row: int, column: str, defect: DefectType, original: Any, corrupted: Any) -> DefectRecord:
    return DefectRecord(row=row, column=column, defect=defect, original=original, corrupted=corrupted)


def _breaks_cross_field(frame: pd.DataFrame, schema: TableSchema, row: int) -> bool:
    """Would this row now trip a cross-field rule?

    Soft injectors call this before committing: a soft defect that trips tier 1
    is not a soft defect, and would silently invalidate the two-tier comparison.
    """
    for rule in schema.cross_field:
        left, right = frame.at[row, rule.left], frame.at[row, rule.right]
        if not isinstance(left, (int, float, np.integer, np.floating)):
            continue
        if not isinstance(right, (int, float, np.integer, np.floating)):
            continue
        if not _CROSS_FIELD_OPERATORS[rule.op](float(left), float(right)):
            return True
    return False


def _inject_missing(
    frame: pd.DataFrame, rng: np.random.Generator, schema: TableSchema, row: int
) -> list[DefectRecord] | None:
    column = str(rng.choice(schema.columns))
    original = frame.at[row, column]
    frame.at[row, column] = None
    return [_record(row, column, DefectType.MISSING, original, None)]


def _inject_type_violation(
    frame: pd.DataFrame, rng: np.random.Generator, schema: TableSchema, row: int
) -> list[DefectRecord] | None:
    column = str(rng.choice(schema.numeric_columns))
    token = str(rng.choice(NON_NUMERIC_TOKENS))
    original = frame.at[row, column]
    frame.at[row, column] = token
    return [_record(row, column, DefectType.TYPE_VIOLATION, original, token)]


def _inject_range_violation(
    frame: pd.DataFrame, rng: np.random.Generator, schema: TableSchema, row: int
) -> list[DefectRecord] | None:
    column = str(rng.choice(schema.numeric_columns))
    spec = schema.numeric_spec(column)
    if rng.random() < 0.5:
        value: float = -float(rng.integers(1, 100_000))
    else:
        value = float(spec.maximum) * float(rng.uniform(10.0, 1_000.0))
    value = round(value) if spec.integer else value
    original = frame.at[row, column]
    frame.at[row, column] = value
    return [_record(row, column, DefectType.RANGE_VIOLATION, original, value)]


def _inject_unknown_category(
    frame: pd.DataFrame, rng: np.random.Generator, schema: TableSchema, row: int
) -> list[DefectRecord] | None:
    column = str(rng.choice(schema.categorical_columns))
    token = str(rng.choice(BAD_CATEGORY_TOKENS))
    original = frame.at[row, column]
    if str(original) == token:
        return None
    frame.at[row, column] = token
    return [_record(row, column, DefectType.UNKNOWN_CATEGORY, original, token)]


def _inject_unit_scale(
    frame: pd.DataFrame, rng: np.random.Generator, schema: TableSchema, row: int
) -> list[DefectRecord] | None:
    """A price recorded in thousands instead of units - in range, wildly wrong."""
    spec = schema.numeric_spec("price")
    original = frame.at[row, "price"]
    if not isinstance(original, (int, float, np.integer, np.floating)):
        return None
    scaled = round(float(original) / 1_000.0)
    if not spec.minimum <= scaled <= spec.maximum or scaled == original:
        return None
    frame.at[row, "price"] = scaled
    return [_record(row, "price", DefectType.UNIT_SCALE, original, scaled)]


def _inject_digit_transposition(
    frame: pd.DataFrame, rng: np.random.Generator, schema: TableSchema, row: int
) -> list[DefectRecord] | None:
    """Two adjacent digits of `area` swapped - a classic manual-entry defect."""
    spec = schema.numeric_spec("area")
    original = frame.at[row, "area"]
    if not isinstance(original, (int, np.integer)):
        return None
    digits = list(str(int(original)))
    positions = list(rng.permutation(len(digits) - 1)) if len(digits) > 1 else []
    for position in positions:
        candidate = digits.copy()
        index = int(position)
        if candidate[index] == candidate[index + 1]:
            continue
        candidate[index], candidate[index + 1] = candidate[index + 1], candidate[index]
        if candidate[0] == "0":
            # "3000" -> "0300" would silently become 300: a digit loss, not a
            # transposition, and a 10x error rather than the subtle one we want.
            continue
        value = int("".join(candidate))
        if spec.minimum <= value <= spec.maximum and value != original:
            frame.at[row, "area"] = value
            return [_record(row, "area", DefectType.DIGIT_TRANSPOSITION, original, value)]
    return None


def _inject_column_swap(
    frame: pd.DataFrame, rng: np.random.Generator, schema: TableSchema, row: int
) -> list[DefectRecord] | None:
    """Two same-dtype columns transposed at load time."""
    left, right = SWAPPABLE_PAIRS[int(rng.integers(len(SWAPPABLE_PAIRS)))]
    left_value, right_value = frame.at[row, left], frame.at[row, right]
    if left_value == right_value:
        return None
    frame.at[row, left] = right_value
    frame.at[row, right] = left_value
    if _breaks_cross_field(frame, schema, row):
        frame.at[row, left] = left_value
        frame.at[row, right] = right_value
        return None
    return [
        _record(row, left, DefectType.COLUMN_SWAP, left_value, right_value),
        _record(row, right, DefectType.COLUMN_SWAP, right_value, left_value),
    ]


def _inject_plausible_outlier(
    frame: pd.DataFrame, rng: np.random.Generator, schema: TableSchema, row: int
) -> list[DefectRecord] | None:
    """A value far outside the empirical distribution but inside the contract."""
    column = str(rng.choice(list(PLAUSIBLE_OUTLIER_RANGES)))
    spec = schema.numeric_spec(column)
    low, high = PLAUSIBLE_OUTLIER_RANGES[column]
    value = float(rng.uniform(low, high))
    value = round(value) if spec.integer else value
    if not spec.minimum <= value <= spec.maximum:
        return None
    original = frame.at[row, column]
    frame.at[row, column] = value
    if _breaks_cross_field(frame, schema, row):
        frame.at[row, column] = original
        return None
    return [_record(row, column, DefectType.PLAUSIBLE_OUTLIER, original, value)]


#: Injectors that corrupt a single row on their own.
_SINGLE_ROW_INJECTORS = {
    DefectType.MISSING: _inject_missing,
    DefectType.TYPE_VIOLATION: _inject_type_violation,
    DefectType.RANGE_VIOLATION: _inject_range_violation,
    DefectType.UNKNOWN_CATEGORY: _inject_unknown_category,
    DefectType.UNIT_SCALE: _inject_unit_scale,
    DefectType.DIGIT_TRANSPOSITION: _inject_digit_transposition,
    DefectType.COLUMN_SWAP: _inject_column_swap,
    DefectType.PLAUSIBLE_OUTLIER: _inject_plausible_outlier,
}


def _inject_duplicate(
    frame: pd.DataFrame, schema: TableSchema, target: int, source: int
) -> list[DefectRecord]:
    """Overwrite ``target`` with ``source`` so the pair becomes an exact duplicate.

    Both members of the pair are labelled defective: given only the data you
    cannot tell which copy is the interloper, so a detector that flags either one
    alone would be scored unfairly.
    """
    frame.loc[target, list(schema.columns)] = frame.loc[source, list(schema.columns)].to_numpy()
    return [
        _record(target, "*", DefectType.DUPLICATE_ROW, None, f"copy of row {source}"),
        _record(source, "*", DefectType.DUPLICATE_ROW, None, f"copied to row {target}"),
    ]


def inject(
    frame: pd.DataFrame,
    config: CorruptionConfig | None = None,
    schema: TableSchema = HOUSING_SCHEMA,
) -> CorruptionResult:
    """Corrupt ``frame`` and return the corrupted copy plus full provenance.

    ``frame`` is never mutated. Each corrupted row receives exactly one defect
    family, so per-family recall is unambiguous. ``duplicate_row`` consumes two
    rows because it labels both members of the duplicate pair.

    Args:
        frame: Clean input records. Must contain every contract column.
        config: Corruption rate, seed and family weights.
        schema: The contract the injectors respect (soft defects) or break (hard).

    Returns:
        A :class:`CorruptionResult` holding the corrupted frame and the audit trail.

    Raises:
        ValueError: If contract columns are missing from ``frame``.
    """
    config = config or CorruptionConfig()
    missing = schema.missing_columns(list(frame.columns))
    if missing:
        raise ValueError(f"input frame is missing contract columns: {', '.join(missing)}")

    working = frame.reset_index(drop=True).loc[:, list(schema.columns)].astype(object).copy()
    n_rows = len(working)
    if n_rows == 0:
        return CorruptionResult(frame=working, defects=())

    rng = np.random.default_rng(config.seed)
    types, probabilities = config.normalised_weights()
    target_rows = int(round(config.rate * n_rows))

    pool: list[int] = [int(index) for index in rng.permutation(n_rows)]
    records: list[DefectRecord] = []
    corrupted: set[int] = set()

    while pool and len(corrupted) < target_rows:
        row = pool.pop()
        applied: list[DefectRecord] | None = None

        # Up to three attempts: some injectors are not applicable to every row
        # (a digit transposition needs two differing adjacent digits, a column
        # swap needs two differing values). Redrawing keeps the realised family
        # mix close to the configured weights instead of silently dropping rows.
        for _ in range(3):
            defect = types[int(rng.choice(len(types), p=probabilities))]
            if defect is DefectType.DUPLICATE_ROW:
                if not pool or len(corrupted) + 2 > target_rows:
                    continue
                applied = _inject_duplicate(working, schema, target=row, source=pool.pop())
            else:
                applied = _SINGLE_ROW_INJECTORS[defect](working, rng, schema, row)
            if applied:
                break

        if not applied:
            continue
        records.extend(applied)
        corrupted.update(record.row for record in applied)

    return CorruptionResult(frame=working, defects=tuple(records))

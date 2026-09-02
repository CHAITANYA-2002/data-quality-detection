"""Tier 1: the deterministic rule engine.

The engine is a pure function of the contract in :mod:`dqd.schema` and the batch
under test. It is never fitted on training data, so it cannot leak and it needs
no retraining when the data drifts - only a contract review.

It answers *"does this record break a stated constraint?"*. It cannot answer
*"is this record wrong?"*, which is why tier 2 exists.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from dqd.schema import HOUSING_SCHEMA, TableSchema

__all__ = ["RULE_NAMES", "RuleReport", "RuleEngine", "coerce_numeric"]

#: Rule identifiers, in evaluation order. Used as column names throughout.
RULE_NAMES: tuple[str, ...] = (
    "null",
    "type",
    "range",
    "integer",
    "category",
    "cross_field",
    "duplicate",
)

_OPERATORS = {
    "<=": np.less_equal,
    "<": np.less,
    ">=": np.greater_equal,
    ">": np.greater,
}


def _is_blank(series: pd.Series) -> pd.Series:
    """True where the value is null or a whitespace-only string."""
    stringified = series.astype(str).str.strip().str.lower()
    return series.isna() | stringified.isin({"", "nan", "none"})


def coerce_numeric(series: pd.Series) -> pd.Series:
    """Best-effort numeric cast; anything uncastable becomes NaN."""
    return pd.to_numeric(series, errors="coerce")


@dataclass(frozen=True, slots=True)
class RuleReport:
    """Outcome of a rule-engine pass over one batch."""

    cell_flags: pd.DataFrame
    """Boolean matrix, one column per ``{rule}__{column}`` pair."""

    rule_flags: pd.DataFrame
    """Boolean matrix, one column per rule in :data:`RULE_NAMES`."""

    @property
    def predictions(self) -> pd.Series:
        """Row-level verdict: 1 if any rule fired."""
        return self.rule_flags.any(axis=1).astype("int8").rename("rule_prediction")

    @property
    def violation_counts(self) -> pd.Series:
        """How many distinct rules fired per row."""
        return self.rule_flags.sum(axis=1).astype("int16").rename("n_rules_fired")

    def violations(self) -> pd.DataFrame:
        """Tidy audit trail: one row per (record, rule, column) violation."""
        stacked = self.cell_flags.stack()
        fired = stacked[stacked].index.to_frame(index=False, name=["row", "flag"])
        if fired.empty:
            return pd.DataFrame(columns=["row", "rule", "column"])
        split = fired["flag"].str.split("__", n=1, expand=True)
        return pd.DataFrame(
            {"row": fired["row"].to_numpy(), "rule": split[0].to_numpy(), "column": split[1].to_numpy()}
        ).sort_values(["row", "rule", "column"], ignore_index=True)

    def summary(self) -> pd.DataFrame:
        """Rows flagged per rule, descending."""
        counts = self.rule_flags.sum().astype(int)
        return (
            counts.rename("rows")
            .rename_axis("rule")
            .reset_index()
            .sort_values("rows", ascending=False, ignore_index=True)
        )


class RuleEngine:
    """Evaluates a table contract against a batch of records.

    The ``duplicate`` rule is batch-scoped by design: whether a record is a
    duplicate is only defined relative to the other records it arrived with.
    Pass ``check_duplicates=False`` when scoring a single record in isolation.
    """

    def __init__(self, schema: TableSchema = HOUSING_SCHEMA, *, check_duplicates: bool = True) -> None:
        self.schema = schema
        self.check_duplicates = check_duplicates

    def evaluate(self, frame: pd.DataFrame, batches: pd.Series | None = None) -> RuleReport:
        """Run every rule over ``frame`` and return the flag matrices.

        Args:
            frame: Records to validate. Must contain every contract column.
            batches: Optional grouping key. Duplicate detection is scoped within
                each batch, matching how records actually arrive - two identical
                rows in different daily files are not a duplicate of each other.

        Raises:
            ValueError: If contract columns are missing.
        """
        missing = self.schema.missing_columns(list(frame.columns))
        if missing:
            raise ValueError(f"frame is missing contract columns: {', '.join(missing)}")

        index = frame.index
        cells: dict[str, pd.Series] = {}
        blanks: dict[str, pd.Series] = {}
        coerced: dict[str, pd.Series] = {}

        for spec in self.schema.numeric:
            column = frame[spec.name]
            blank = _is_blank(column)
            values = coerce_numeric(column)
            uncastable = values.isna() & ~blank
            valid = ~blank & ~uncastable

            blanks[spec.name] = blank
            coerced[spec.name] = values

            cells[f"null__{spec.name}"] = blank & ~spec.nullable
            cells[f"type__{spec.name}"] = uncastable
            cells[f"range__{spec.name}"] = valid & (
                (values < spec.minimum) | (values > spec.maximum)
            )
            cells[f"integer__{spec.name}"] = (
                valid & (values % 1 != 0) if spec.integer else pd.Series(False, index=index)
            )

        for spec in self.schema.categorical:
            column = frame[spec.name]
            blank = _is_blank(column)
            blanks[spec.name] = blank
            cells[f"null__{spec.name}"] = blank & ~spec.nullable
            cells[f"category__{spec.name}"] = ~blank & ~column.astype(str).isin(spec.categories)

        for rule in self.schema.cross_field:
            left, right = coerced[rule.left], coerced[rule.right]
            comparable = left.notna() & right.notna()
            holds = _OPERATORS[rule.op](left.to_numpy(), right.to_numpy())
            cells[f"cross_field__{rule.name}"] = comparable & ~pd.Series(holds, index=index)

        cells["duplicate__row"] = self._duplicate_mask(frame, index, batches)

        cell_flags = pd.DataFrame(cells, index=index).fillna(False).astype(bool)
        rule_flags = pd.DataFrame(
            {
                rule: cell_flags.loc[:, cell_flags.columns.str.startswith(f"{rule}__")].any(axis=1)
                for rule in RULE_NAMES
            },
            index=index,
        )
        return RuleReport(cell_flags=cell_flags, rule_flags=rule_flags)

    def predict(self, frame: pd.DataFrame, batches: pd.Series | None = None) -> pd.Series:
        """Convenience wrapper returning only the row-level verdict."""
        return self.evaluate(frame, batches).predictions

    def _duplicate_mask(
        self, frame: pd.DataFrame, index: pd.Index, batches: pd.Series | None
    ) -> pd.Series:
        if not self.check_duplicates or len(frame) < 2:
            return pd.Series(False, index=index)
        contract = frame.loc[:, list(self.schema.columns)].astype(str)
        if batches is None:
            return contract.duplicated(keep=False)
        keyed = contract.assign(__batch__=batches.astype(str).to_numpy())
        return keyed.duplicated(keep=False)

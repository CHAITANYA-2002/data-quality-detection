"""Tier 1 must be exact: no false positives on clean data, no misses on violations."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from dqd.rules import RULE_NAMES, RuleEngine, coerce_numeric
from dqd.schema import HOUSING_SCHEMA


@pytest.fixture
def engine() -> RuleEngine:
    return RuleEngine()


def test_clean_data_produces_zero_violations(engine, clean_frame):
    report = engine.evaluate(clean_frame)
    assert int(report.predictions.sum()) == 0
    assert report.violations().empty
    assert set(report.rule_flags.columns) == set(RULE_NAMES)


@pytest.mark.parametrize(
    ("column", "value", "rule"),
    [
        ("price", None, "null"),
        ("price", "unknown", "type"),
        ("price", -5, "range"),
        ("area", 10, "range"),
        ("bedrooms", 2.5, "integer"),
        ("mainroad", "maybe", "category"),
        ("furnishingstatus", "FURNISHED", "category"),
        ("mainroad", None, "null"),
    ],
)
def test_each_rule_fires_on_its_own_violation(engine, clean_frame, column, value, rule):
    frame = clean_frame.head(5).astype(object).copy()
    frame.at[0, column] = value
    report = engine.evaluate(frame)
    assert bool(report.rule_flags.loc[0, rule]), f"{rule} did not fire for {column}={value!r}"
    assert not report.predictions.iloc[1:].any(), "an untouched row was flagged"


def test_cross_field_rule_fires_when_the_invariant_breaks(engine, clean_frame):
    frame = clean_frame.head(3).astype(object).copy()
    frame.at[0, "bathrooms"] = int(frame.at[0, "bedrooms"]) + 1
    report = engine.evaluate(frame)
    assert bool(report.rule_flags.loc[0, "cross_field"])


def test_cross_field_rule_is_skipped_when_a_side_is_unusable(engine, clean_frame):
    frame = clean_frame.head(3).astype(object).copy()
    frame.at[0, "bedrooms"] = "unknown"
    report = engine.evaluate(frame)
    assert not bool(report.rule_flags.loc[0, "cross_field"])
    assert bool(report.rule_flags.loc[0, "type"])


def test_whitespace_only_strings_count_as_null(engine, clean_frame):
    frame = clean_frame.head(3).astype(object).copy()
    frame.at[0, "mainroad"] = "   "
    assert bool(engine.evaluate(frame).rule_flags.loc[0, "null"])


def test_duplicate_rule_flags_both_copies(engine, clean_frame):
    frame = pd.concat([clean_frame.head(3), clean_frame.head(1)], ignore_index=True)
    flags = engine.evaluate(frame).rule_flags["duplicate"]
    assert flags.tolist() == [True, False, False, True]


def test_duplicate_detection_is_batch_scoped(engine, clean_frame):
    frame = pd.concat([clean_frame.head(3), clean_frame.head(3)], ignore_index=True)
    batches = pd.Series(["a"] * 3 + ["b"] * 3)
    assert engine.evaluate(frame).rule_flags["duplicate"].all()
    assert not engine.evaluate(frame, batches).rule_flags["duplicate"].any()


def test_duplicate_detection_can_be_disabled(clean_frame):
    frame = pd.concat([clean_frame.head(2), clean_frame.head(2)], ignore_index=True)
    engine = RuleEngine(check_duplicates=False)
    assert not engine.evaluate(frame).rule_flags["duplicate"].any()


def test_violations_frame_names_the_rule_and_column(engine, clean_frame):
    frame = clean_frame.head(2).astype(object).copy()
    frame.at[0, "price"] = "###"
    violations = engine.evaluate(frame).violations()
    assert violations.loc[violations["rule"] == "type", "column"].tolist() == ["price"]


def test_summary_counts_rows_per_rule(engine, clean_frame):
    frame = clean_frame.head(4).astype(object).copy()
    frame.at[0, "price"] = None
    frame.at[1, "area"] = "n/a"
    summary = engine.evaluate(frame).summary().set_index("rule")["rows"]
    assert summary["null"] == 1
    assert summary["type"] == 1
    assert summary["range"] == 0


def test_missing_columns_raise(engine, clean_frame):
    with pytest.raises(ValueError, match="missing contract columns"):
        engine.evaluate(clean_frame.drop(columns=["area"]))


def test_single_row_batches_never_report_duplicates(engine, clean_frame):
    assert not engine.evaluate(clean_frame.head(1)).rule_flags["duplicate"].any()


def test_coerce_numeric_maps_junk_to_nan():
    values = coerce_numeric(pd.Series([1, "2", "unknown", None, "###"]))
    assert values.tolist()[:2] == [1.0, 2.0]
    assert np.isnan(values.iloc[2]) and np.isnan(values.iloc[3]) and np.isnan(values.iloc[4])


def test_violation_counts_track_multiple_rules(engine, clean_frame):
    frame = clean_frame.head(2).astype(object).copy()
    frame.at[0, "price"] = None
    frame.at[0, "mainroad"] = "maybe"
    assert int(engine.evaluate(frame).violation_counts.iloc[0]) == 2


def test_nullable_columns_are_respected(clean_frame):
    from dqd.schema import CategoricalSpec, NumericSpec, TableSchema

    schema = TableSchema(
        numeric=tuple(
            NumericSpec(spec.name, spec.minimum, spec.maximum, spec.integer, nullable=True)
            for spec in HOUSING_SCHEMA.numeric
        ),
        categorical=tuple(
            CategoricalSpec(spec.name, spec.categories, nullable=True)
            for spec in HOUSING_SCHEMA.categorical
        ),
    )
    frame = clean_frame.head(2).astype(object).copy()
    frame.at[0, "price"] = None
    assert not RuleEngine(schema).evaluate(frame).rule_flags["null"].any()

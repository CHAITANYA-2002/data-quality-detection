"""The contract must reject nonsense at construction time."""

from __future__ import annotations

import pytest

from dqd.schema import HOUSING_SCHEMA, CategoricalSpec, CrossFieldSpec, NumericSpec


def test_housing_schema_covers_every_dataset_column(clean_frame):
    assert set(HOUSING_SCHEMA.columns) == set(clean_frame.columns)
    assert len(HOUSING_SCHEMA.numeric) == 6
    assert len(HOUSING_SCHEMA.categorical) == 7


def test_reference_data_satisfies_the_contract(clean_frame):
    """If the reference data broke its own contract, every downstream metric would be noise."""
    for spec in HOUSING_SCHEMA.numeric:
        column = clean_frame[spec.name]
        assert column.between(spec.minimum, spec.maximum).all()
        assert not column.isna().any()
    for spec in HOUSING_SCHEMA.categorical:
        assert set(clean_frame[spec.name].unique()) <= set(spec.categories)


def test_numeric_spec_rejects_inverted_bounds():
    with pytest.raises(ValueError, match="exceeds maximum"):
        NumericSpec("price", minimum=10, maximum=1)


def test_categorical_spec_rejects_empty_and_duplicate_vocabularies():
    with pytest.raises(ValueError, match="must not be empty"):
        CategoricalSpec("mainroad", ())
    with pytest.raises(ValueError, match="duplicate categories"):
        CategoricalSpec("mainroad", ("yes", "yes"))


def test_cross_field_spec_rejects_unknown_operator():
    with pytest.raises(ValueError, match="unsupported operator"):
        CrossFieldSpec("bad", "a", "b", "~=", "nonsense")


def test_missing_columns_preserves_contract_order():
    present = ["area", "mainroad"]
    missing = HOUSING_SCHEMA.missing_columns(present)
    assert "price" in missing
    assert "area" not in missing
    assert missing.index("price") < missing.index("bedrooms")


def test_spec_lookup_raises_for_unknown_column():
    with pytest.raises(KeyError):
        HOUSING_SCHEMA.numeric_spec("nope")
    with pytest.raises(KeyError):
        HOUSING_SCHEMA.categorical_spec("nope")

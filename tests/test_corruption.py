"""The injector is the source of truth for every label, so it gets the most tests.

The load-bearing test here is
:func:`test_soft_defects_never_violate_the_contract`. The entire two-tier framing
rests on that invariant: if a "soft" defect could trip a rule, the claim that the
model is catching something the rules cannot would be false.
"""

from __future__ import annotations

import pandas as pd
import pytest

from dqd.corruption import (
    HARD_DEFECTS,
    SOFT_DEFECTS,
    CorruptionConfig,
    DefectType,
    inject,
)
from dqd.rules import RuleEngine
from dqd.schema import HOUSING_SCHEMA


def _only(defect: DefectType, rate: float = 0.4, seed: int = 5) -> CorruptionConfig:
    """A config that injects one defect family and nothing else."""
    return CorruptionConfig(rate=rate, seed=seed, weights={defect: 1.0})


def test_injection_is_deterministic_for_a_fixed_seed(clean_frame):
    first = inject(clean_frame, CorruptionConfig(rate=0.2, seed=99))
    second = inject(clean_frame, CorruptionConfig(rate=0.2, seed=99))
    pd.testing.assert_frame_equal(first.frame, second.frame)
    assert first.defects == second.defects


def test_different_seeds_produce_different_corruption(clean_frame):
    first = inject(clean_frame, CorruptionConfig(rate=0.2, seed=1))
    second = inject(clean_frame, CorruptionConfig(rate=0.2, seed=2))
    assert not first.frame.equals(second.frame)


def test_input_frame_is_never_mutated(clean_frame):
    before = clean_frame.copy(deep=True)
    inject(clean_frame, CorruptionConfig(rate=0.3, seed=4))
    pd.testing.assert_frame_equal(clean_frame, before)


def test_corruption_rate_is_honoured(clean_frame):
    result = inject(clean_frame, CorruptionConfig(rate=0.2, seed=8))
    assert int(result.labels.sum()) == round(0.2 * len(clean_frame))


def test_zero_rate_produces_no_defects(clean_frame):
    result = inject(clean_frame, CorruptionConfig(rate=0.0, seed=8))
    assert result.defects == ()
    assert int(result.labels.sum()) == 0
    assert result.summary().empty


def test_labels_match_provenance_exactly(clean_frame):
    result = inject(clean_frame, CorruptionConfig(rate=0.25, seed=12))
    labelled = set(result.labels[result.labels == 1].index)
    recorded = {record.row for record in result.defects}
    assert labelled == recorded


def test_every_corrupted_row_actually_changed(clean_frame):
    """A row labelled defective whose values are unchanged would be a poison label.

    The one legitimate exception is the *source* of a duplicate pair: it is
    labelled because its twin exists, not because it was edited.
    """
    result = inject(clean_frame, CorruptionConfig(rate=0.3, seed=21))
    original = clean_frame.reset_index(drop=True).astype(object)
    changed = (result.frame != original).any(axis=1) | result.frame.isna().any(axis=1)
    duplicate_sources = result.row_defect_types == DefectType.DUPLICATE_ROW.value
    assert changed[(result.labels == 1) & ~duplicate_sources].all()


def test_clean_rows_are_untouched(clean_frame):
    result = inject(clean_frame, CorruptionConfig(rate=0.3, seed=22))
    original = clean_frame.reset_index(drop=True).astype(object)
    clean_rows = result.labels == 0
    pd.testing.assert_frame_equal(
        result.frame.loc[clean_rows].astype(str), original.loc[clean_rows].astype(str)
    )


@pytest.mark.parametrize("defect", sorted(HARD_DEFECTS, key=lambda item: item.value))
def test_hard_defects_always_trip_a_rule(clean_frame, defect):
    result = inject(clean_frame, _only(defect))
    flagged = RuleEngine().predict(result.frame)
    assert flagged[result.labels == 1].all(), f"{defect.value} escaped the rule engine"


@pytest.mark.parametrize(
    "defect",
    sorted(SOFT_DEFECTS - {DefectType.DUPLICATE_ROW}, key=lambda item: item.value),
)
def test_soft_defects_never_violate_the_contract(clean_frame, defect):
    """Soft defects must be invisible to tier 1 - that is what makes tier 2 necessary."""
    result = inject(clean_frame, _only(defect))
    engine = RuleEngine(HOUSING_SCHEMA, check_duplicates=False)
    flags = engine.evaluate(result.frame).rule_flags.drop(columns=["duplicate"])
    assert not flags.any(axis=1).any(), f"{defect.value} tripped a schema rule"


def test_duplicate_defect_labels_both_members_of_the_pair(clean_frame):
    result = inject(clean_frame, _only(DefectType.DUPLICATE_ROW, rate=0.2))
    assert int(result.labels.sum()) % 2 == 0
    duplicated = result.frame.astype(str).duplicated(keep=False)
    assert duplicated[result.labels == 1].all()


def test_unit_scale_divides_price_by_a_thousand(clean_frame):
    result = inject(clean_frame, _only(DefectType.UNIT_SCALE))
    for record in result.defects:
        assert record.column == "price"
        assert record.corrupted == round(float(record.original) / 1000)


def test_column_swap_exchanges_two_values(clean_frame):
    result = inject(clean_frame, _only(DefectType.COLUMN_SWAP))
    frame = result.defect_frame()
    for row, group in frame.groupby("row"):
        assert set(group["column"]) == {"bedrooms", "stories"}
        assert group["original"].tolist() == group["corrupted"].tolist()[::-1]


def test_digit_transposition_preserves_the_digit_multiset(clean_frame):
    result = inject(clean_frame, _only(DefectType.DIGIT_TRANSPOSITION))
    for record in result.defects:
        assert sorted(str(int(record.original))) == sorted(str(int(record.corrupted)))
        assert record.original != record.corrupted


def test_each_row_carries_at_most_one_defect_family(clean_frame):
    result = inject(clean_frame, CorruptionConfig(rate=0.3, seed=31))
    families = result.defect_frame().groupby("row")["defect"].nunique()
    assert (families == 1).all()


def test_defect_frame_and_summary_are_consistent(clean_frame):
    result = inject(clean_frame, CorruptionConfig(rate=0.25, seed=17))
    assert int(result.summary()["rows"].sum()) == int(result.labels.sum())
    assert set(result.defect_frame()["family"]) <= {"hard", "soft"}


def test_missing_contract_columns_raise(clean_frame):
    with pytest.raises(ValueError, match="missing contract columns"):
        inject(clean_frame.drop(columns=["price"]))


def test_empty_frame_is_handled(clean_frame):
    result = inject(clean_frame.iloc[0:0])
    assert result.defects == ()
    assert result.frame.empty


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"rate": 1.5}, "rate must be in"),
        ({"rate": -0.1}, "rate must be in"),
        ({"weights": {}}, "must not be empty"),
        ({"weights": {DefectType.MISSING: -1.0}}, "non-negative"),
        ({"weights": {DefectType.MISSING: 0.0}}, "positive number"),
    ],
)
def test_invalid_configs_are_rejected(kwargs, message):
    with pytest.raises(ValueError, match=message):
        CorruptionConfig(**kwargs)

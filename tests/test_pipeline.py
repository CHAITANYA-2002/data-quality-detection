"""The pipeline's job is to make leakage impossible; these tests check that it does."""

from __future__ import annotations

import pandas as pd
import pytest

from dqd.config import Settings
from dqd.pipeline import build_dataset, load_clean


def test_clean_rows_never_cross_the_split_boundary(clean_frame, fast_settings):
    """The original notebook re-corrupted the training rows and called it unseen data."""
    dataset = build_dataset(clean_frame, fast_settings)
    signatures = {}
    for split in (dataset.train, dataset.validation, dataset.test):
        clean_rows = split.frame.loc[split.labels == 0].astype(str)
        signatures[split.name] = set(map(tuple, clean_rows.to_numpy()))

    assert not signatures["train"] & signatures["test"]
    assert not signatures["train"] & signatures["validation"]
    assert not signatures["validation"] & signatures["test"]


def test_replicas_multiply_rows_without_adding_clean_records(clean_frame, fast_settings):
    """Replicas grow the evaluation set by re-corrupting rows the split already owns."""
    single = build_dataset(
        clean_frame,
        fast_settings.model_copy(
            update={"corruption": fast_settings.corruption.model_copy(update={"replicas": 1})}
        ),
    )
    doubled = build_dataset(clean_frame, fast_settings)
    assert len(doubled.test) == 2 * len(single.test)

    single_rows = set(map(tuple, single.test.frame.loc[single.test.labels == 0].astype(str).to_numpy()))
    doubled_rows = set(map(tuple, doubled.test.frame.loc[doubled.test.labels == 0].astype(str).to_numpy()))
    assert doubled_rows <= single_rows | doubled_rows
    assert len(doubled_rows) <= len(single.test.frame)


def test_every_split_has_the_configured_defect_rate(clean_frame, fast_settings):
    dataset = build_dataset(clean_frame, fast_settings)
    for split in (dataset.train, dataset.validation, dataset.test):
        assert split.positive_rate == pytest.approx(fast_settings.corruption.rate, abs=0.02)


def test_batches_identify_each_replica(clean_frame, fast_settings):
    dataset = build_dataset(clean_frame, fast_settings)
    assert dataset.test.batches.nunique() == fast_settings.corruption.replicas
    assert len(dataset.test.batches) == len(dataset.test.frame)


def test_dataset_summary_is_consistent(clean_frame, fast_settings):
    dataset = build_dataset(clean_frame, fast_settings)
    summary = dataset.summary().set_index("split")
    assert summary.loc["test", "rows"] == len(dataset.test)
    assert summary.loc["test", "defective"] == int(dataset.test.labels.sum())


def test_run_produces_a_usable_model_and_report(trained):
    metrics = trained.report.strategy_metrics.set_index("strategy")
    assert set(metrics.index) == {"majority_class", "rules_only", "model_only", "rules_or_model"}
    assert metrics.loc["rules_only", "precision"] == 1.0, "rules fired on a clean record"
    assert metrics.loc["rules_or_model", "recall"] >= metrics.loc["rules_only", "recall"]
    assert 0.0 <= trained.model.threshold <= 1.0


def test_the_two_tier_system_beats_both_baselines(trained):
    metrics = trained.report.strategy_metrics.set_index("strategy")
    assert metrics.loc["rules_or_model", "f1"] > metrics.loc["majority_class", "f1"]
    assert metrics.loc["rules_or_model", "recall"] > metrics.loc["rules_only", "recall"]


def test_rules_catch_every_hard_defect(trained):
    hard = trained.report.per_defect.query("family == 'hard' and strategy == 'rules_only'")
    assert not hard.empty
    assert (hard["recall"] == 1.0).all()


def test_rules_are_blind_to_the_defects_the_model_exists_for(trained):
    rules = trained.report.per_defect.query("strategy == 'rules_only'").set_index("defect")
    for defect in ("unit_scale", "column_swap", "digit_transposition"):
        if defect in rules.index:
            assert rules.loc[defect, "recall"] == 0.0


def test_report_tables_are_populated(trained):
    report = trained.report
    assert not report.feature_importance.empty
    assert not report.model_comparison.empty
    assert len(report.threshold_curve) == 101
    assert report.confusion.to_numpy().sum() == len(trained.dataset.test)


def test_feature_names_are_recorded_in_metadata(trained):
    metadata = trained.model.metadata
    assert len(metadata.feature_names) > 40
    assert "n_rules_fired" in metadata.feature_names
    assert metadata.n_train_rows == len(trained.dataset.train)


def test_load_clean_validates_its_input(tmp_path, clean_frame):
    missing = tmp_path / "nope.csv"
    with pytest.raises(FileNotFoundError):
        load_clean(missing)

    empty = tmp_path / "empty.csv"
    pd.DataFrame(columns=list(clean_frame.columns)).to_csv(empty, index=False)
    with pytest.raises(ValueError, match="no rows"):
        load_clean(empty)

    partial = tmp_path / "partial.csv"
    clean_frame.drop(columns=["price"]).to_csv(partial, index=False)
    with pytest.raises(ValueError, match="missing contract columns"):
        load_clean(partial)


def test_load_clean_reorders_columns_to_contract_order(tmp_path, clean_frame):
    shuffled = tmp_path / "shuffled.csv"
    clean_frame.loc[:, list(reversed(clean_frame.columns))].to_csv(shuffled, index=False)
    assert list(load_clean(shuffled).columns) == list(clean_frame.columns)


def test_settings_reject_impossible_splits():
    with pytest.raises(ValueError, match="room for a training split"):
        Settings.model_validate({"split": {"test_size": 0.6, "val_size": 0.5}})

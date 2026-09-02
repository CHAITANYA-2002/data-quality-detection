"""Metrics must expose the null model rather than flatter it."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from dqd.evaluate import (
    binary_metrics,
    choose_threshold,
    confusion_frame,
    per_defect_recall,
    threshold_sweep,
)


def test_perfect_predictions_score_one():
    truth = np.array([0, 1, 0, 1])
    metrics = binary_metrics(truth, truth, truth.astype(float))
    assert metrics.precision == metrics.recall == metrics.f1 == 1.0
    assert metrics.roc_auc == 1.0
    assert metrics.false_positives == metrics.false_negatives == 0


def test_majority_baseline_scores_high_accuracy_and_zero_recall():
    """The exact failure mode the original notebook's 98% headline was hiding."""
    truth = np.array([0] * 90 + [1] * 10)
    predictions = np.zeros_like(truth)
    metrics = binary_metrics(truth, predictions, strategy="majority_class")
    assert metrics.accuracy == pytest.approx(0.90)
    assert metrics.recall == 0.0
    assert metrics.f1 == 0.0
    assert metrics.balanced_accuracy == pytest.approx(0.5)
    assert metrics.mcc == 0.0


def test_metrics_carry_the_full_confusion_matrix():
    truth = np.array([0, 0, 1, 1])
    predictions = np.array([0, 1, 0, 1])
    metrics = binary_metrics(truth, predictions)
    assert (metrics.true_negatives, metrics.false_positives) == (1, 1)
    assert (metrics.false_negatives, metrics.true_positives) == (1, 1)
    assert metrics.positive_rate == pytest.approx(0.5)


def test_auc_is_omitted_when_only_one_class_is_present():
    truth = np.zeros(5, dtype=int)
    metrics = binary_metrics(truth, truth, np.linspace(0, 1, 5))
    assert metrics.roc_auc is None
    assert metrics.pr_auc is None


def test_length_mismatch_and_empty_input_are_rejected():
    with pytest.raises(ValueError, match="empty split"):
        binary_metrics(np.array([]), np.array([]))
    with pytest.raises(ValueError, match="entries"):
        binary_metrics(np.array([0, 1]), np.array([0]))


def test_per_defect_recall_reports_each_family_separately():
    defect_types = pd.Series(["", "missing", "unit_scale", "unit_scale", ""])
    predictions = pd.Series([0, 1, 1, 0, 0])
    table = per_defect_recall(defect_types, predictions).set_index("defect")
    assert table.loc["missing", "recall"] == 1.0
    assert table.loc["missing", "family"] == "hard"
    assert table.loc["unit_scale", "recall"] == 0.5
    assert table.loc["unit_scale", "family"] == "soft"


def test_per_defect_recall_is_empty_when_nothing_is_defective():
    defect_types = pd.Series(["", ""])
    assert per_defect_recall(defect_types, pd.Series([0, 0])).empty


def test_threshold_sweep_spans_the_full_range():
    truth = np.array([0, 0, 1, 1])
    scores = np.array([0.1, 0.4, 0.6, 0.9])
    sweep = threshold_sweep(truth, scores, n_steps=11)
    assert len(sweep) == 11
    assert sweep["threshold"].iloc[0] == 0.0
    assert sweep["flagged"].iloc[0] == 4
    assert sweep["recall"].iloc[0] == 1.0


def test_choose_threshold_f1_separates_the_classes():
    truth = np.array([0, 0, 1, 1])
    scores = np.array([0.1, 0.2, 0.8, 0.9])
    threshold = choose_threshold(truth, scores, objective="f1")
    assert 0.2 < threshold <= 0.8


def test_choose_threshold_respects_a_precision_floor():
    truth = np.array([0] * 8 + [1] * 2)
    scores = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.75, 0.8, 0.95])
    strict = choose_threshold(truth, scores, objective="recall_at_precision", min_precision=1.0)
    loose = choose_threshold(truth, scores, objective="recall_at_precision", min_precision=0.2)
    assert strict >= loose


def test_choose_threshold_rejects_unknown_objectives():
    with pytest.raises(ValueError, match="unsupported threshold objective"):
        choose_threshold(np.array([0, 1]), np.array([0.1, 0.9]), objective="nope")


def test_confusion_frame_is_labelled():
    frame = confusion_frame([0, 1], [0, 1])
    assert list(frame.index) == ["actual clean", "actual defective"]
    assert list(frame.columns) == ["predicted clean", "predicted defective"]
    assert frame.to_numpy().tolist() == [[1, 0], [0, 1]]

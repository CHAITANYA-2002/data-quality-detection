"""Honest evaluation.

Accuracy is reported but never used to make a decision. On a batch that is 15%
defective, "flag nothing" scores 85% accuracy and catches zero defects; the
original notebook's headline 98% was exactly that null model. Precision, recall,
F1 and average precision are the metrics that can tell the two apart, and
per-defect-family recall is what tells you *which* defects a detector is blind to.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    matthews_corrcoef,
    precision_recall_fscore_support,
    roc_auc_score,
)

from dqd.corruption import HARD_DEFECTS, DefectType

__all__ = [
    "BinaryMetrics",
    "binary_metrics",
    "per_defect_recall",
    "threshold_sweep",
    "choose_threshold",
    "confusion_frame",
]


@dataclass(frozen=True, slots=True)
class BinaryMetrics:
    """Row-level detection metrics for one strategy on one split."""

    strategy: str
    support: int
    positives: int
    positive_rate: float
    precision: float
    recall: float
    f1: float
    accuracy: float
    balanced_accuracy: float
    mcc: float
    roc_auc: float | None
    pr_auc: float | None
    true_positives: int
    false_positives: int
    false_negatives: int
    true_negatives: int

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


def binary_metrics(
    y_true: pd.Series | np.ndarray,
    y_pred: pd.Series | np.ndarray,
    y_score: pd.Series | np.ndarray | None = None,
    *,
    strategy: str = "model",
) -> BinaryMetrics:
    """Compute the full metric set for one set of predictions.

    Args:
        y_true: Ground-truth labels from the injection provenance.
        y_pred: Hard 0/1 predictions.
        y_score: Optional continuous scores, needed for ROC-AUC and PR-AUC.
        strategy: Label recorded in the result, e.g. ``"rules"`` or ``"model"``.

    Raises:
        ValueError: If the inputs have different lengths or are empty.
    """
    truth = np.asarray(y_true).astype(int).ravel()
    predicted = np.asarray(y_pred).astype(int).ravel()
    if truth.size == 0:
        raise ValueError("cannot compute metrics on an empty split")
    if truth.shape != predicted.shape:
        raise ValueError(f"y_true has {truth.shape} entries but y_pred has {predicted.shape}")

    precision, recall, f1, _ = precision_recall_fscore_support(
        truth, predicted, average="binary", zero_division=0
    )
    matrix = confusion_matrix(truth, predicted, labels=[0, 1])
    (true_negatives, false_positives), (false_negatives, true_positives) = matrix

    roc_auc: float | None = None
    pr_auc: float | None = None
    if y_score is not None and len(np.unique(truth)) > 1:
        scores = np.asarray(y_score, dtype=float).ravel()
        roc_auc = float(roc_auc_score(truth, scores))
        pr_auc = float(average_precision_score(truth, scores))

    return BinaryMetrics(
        strategy=strategy,
        support=int(truth.size),
        positives=int(truth.sum()),
        positive_rate=float(truth.mean()),
        precision=float(precision),
        recall=float(recall),
        f1=float(f1),
        accuracy=float(accuracy_score(truth, predicted)),
        balanced_accuracy=float(balanced_accuracy_score(truth, predicted)),
        mcc=float(matthews_corrcoef(truth, predicted)) if len(np.unique(predicted)) > 1 else 0.0,
        roc_auc=roc_auc,
        pr_auc=pr_auc,
        true_positives=int(true_positives),
        false_positives=int(false_positives),
        false_negatives=int(false_negatives),
        true_negatives=int(true_negatives),
    )


def per_defect_recall(defect_types: pd.Series, y_pred: pd.Series | np.ndarray) -> pd.DataFrame:
    """Recall broken down by defect family.

    This is the table that exposes a detector's blind spots: an aggregate recall
    of 0.6 can mean "catches everything a bit" or "catches four families
    perfectly and is blind to five", and only one of those is shippable.
    """
    predicted = pd.Series(np.asarray(y_pred).astype(int).ravel(), index=defect_types.index)
    defective = defect_types.astype(str) != ""
    if not defective.any():
        return pd.DataFrame(columns=["defect", "family", "support", "detected", "recall"])

    grouped = (
        pd.DataFrame({"defect": defect_types[defective], "hit": predicted[defective]})
        .groupby("defect", as_index=False)
        .agg(support=("hit", "size"), detected=("hit", "sum"))
    )
    grouped["family"] = grouped["defect"].map(
        lambda name: "hard" if DefectType(name) in HARD_DEFECTS else "soft"
    )
    grouped["recall"] = grouped["detected"] / grouped["support"]
    return grouped.loc[:, ["defect", "family", "support", "detected", "recall"]].sort_values(
        ["family", "recall"], ascending=[True, False], ignore_index=True
    )


def threshold_sweep(
    y_true: pd.Series | np.ndarray,
    y_score: pd.Series | np.ndarray,
    n_steps: int = 101,
) -> pd.DataFrame:
    """Precision, recall and F1 across the full threshold range."""
    truth = np.asarray(y_true).astype(int).ravel()
    scores = np.asarray(y_score, dtype=float).ravel()
    thresholds = np.linspace(0.0, 1.0, n_steps)

    rows = []
    for threshold in thresholds:
        predicted = (scores >= threshold).astype(int)
        precision, recall, f1, _ = precision_recall_fscore_support(
            truth, predicted, average="binary", zero_division=0
        )
        rows.append(
            {
                "threshold": float(threshold),
                "precision": float(precision),
                "recall": float(recall),
                "f1": float(f1),
                "flagged": int(predicted.sum()),
            }
        )
    return pd.DataFrame(rows)


def choose_threshold(
    y_true: pd.Series | np.ndarray,
    y_score: pd.Series | np.ndarray,
    *,
    objective: str = "f1",
    min_precision: float = 0.90,
) -> float:
    """Pick a decision threshold on the validation split.

    ``f1`` maximises F1. ``recall_at_precision`` maximises recall subject to a
    precision floor, which is what you want when an analyst has to review every
    flagged record and false positives cost real time.

    Raises:
        ValueError: If ``objective`` is not supported.
    """
    sweep = threshold_sweep(y_true, y_score)
    if objective == "f1":
        return float(sweep.loc[sweep["f1"].idxmax(), "threshold"])
    if objective == "recall_at_precision":
        feasible = sweep.loc[sweep["precision"] >= min_precision]
        if feasible.empty:
            return float(sweep.loc[sweep["precision"].idxmax(), "threshold"])
        return float(feasible.loc[feasible["recall"].idxmax(), "threshold"])
    raise ValueError(f"unsupported threshold objective: {objective!r}")


def confusion_frame(
    y_true: pd.Series | np.ndarray, y_pred: pd.Series | np.ndarray
) -> pd.DataFrame:
    """2x2 confusion matrix as a labelled frame."""
    matrix = confusion_matrix(
        np.asarray(y_true).astype(int).ravel(),
        np.asarray(y_pred).astype(int).ravel(),
        labels=[0, 1],
    )
    return pd.DataFrame(
        matrix,
        index=pd.Index(["actual clean", "actual defective"], name="actual"),
        columns=pd.Index(["predicted clean", "predicted defective"], name="predicted"),
    )

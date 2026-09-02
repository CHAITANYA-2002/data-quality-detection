"""End-to-end orchestration: split, inject, fit, threshold, evaluate.

The ordering here is the whole point.

* The **clean** data is split first. Corruption is injected into each split
  independently with a different seed, so no defective record and its clean
  original ever straddle the train/test boundary.
* The feature extractor is fitted on the **training split only**.
* The decision threshold is chosen on the **validation split only**.
* The test split is touched exactly once, at the end.

The original notebook did the opposite of all four, which is why its "new unseen
data" evaluation reused 540 of the 545 rows it had trained on.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split

from dqd import __version__
from dqd.config import Settings
from dqd.corruption import inject
from dqd.evaluate import (
    BinaryMetrics,
    binary_metrics,
    choose_threshold,
    confusion_frame,
    per_defect_recall,
    threshold_sweep,
)
from dqd.features import FeatureExtractor
from dqd.model import DetectionModel, ModelMetadata, build_estimator
from dqd.rules import RuleEngine
from dqd.schema import HOUSING_SCHEMA, TableSchema

__all__ = ["Split", "Dataset", "TrainedRun", "EvaluationReport", "load_clean", "build_dataset", "run"]


@dataclass(frozen=True, slots=True)
class Split:
    """One corrupted split plus its ground truth."""

    name: str
    frame: pd.DataFrame
    labels: pd.Series
    defect_types: pd.Series
    batches: pd.Series
    """Replica identifier. Duplicate detection is scoped within a batch, so
    re-corrupted copies of the same clean row are not mistaken for duplicates."""

    def __len__(self) -> int:
        return len(self.frame)

    @property
    def positive_rate(self) -> float:
        return float(self.labels.mean())


@dataclass(frozen=True, slots=True)
class Dataset:
    """The three splits, corrupted independently."""

    train: Split
    validation: Split
    test: Split

    def summary(self) -> pd.DataFrame:
        return pd.DataFrame(
            [
                {
                    "split": split.name,
                    "rows": len(split),
                    "defective": int(split.labels.sum()),
                    "defect_rate": round(split.positive_rate, 4),
                }
                for split in (self.train, self.validation, self.test)
            ]
        )


@dataclass(frozen=True, slots=True)
class EvaluationReport:
    """Everything the report generator and the CLI need to render."""

    strategy_metrics: pd.DataFrame
    per_defect: pd.DataFrame
    threshold_curve: pd.DataFrame
    confusion: pd.DataFrame
    feature_importance: pd.DataFrame
    model_comparison: pd.DataFrame
    dataset_summary: pd.DataFrame
    corruption_summary: pd.DataFrame
    test_scores: pd.Series
    test_labels: pd.Series


@dataclass(frozen=True, slots=True)
class TrainedRun:
    """A trained model and the evaluation that justifies shipping it."""

    model: DetectionModel
    dataset: Dataset
    report: EvaluationReport


def load_clean(path: str | Path, schema: TableSchema = HOUSING_SCHEMA) -> pd.DataFrame:
    """Read the reference dataset and assert it satisfies the contract.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        ValueError: If contract columns are missing or the file is empty.
    """
    source = Path(path)
    if not source.exists():
        raise FileNotFoundError(f"dataset not found: {source}")

    frame = pd.read_csv(source)
    if frame.empty:
        raise ValueError(f"{source} contains no rows")
    missing = schema.missing_columns(list(frame.columns))
    if missing:
        raise ValueError(f"{source} is missing contract columns: {', '.join(missing)}")
    return frame.loc[:, list(schema.columns)].reset_index(drop=True)


def build_dataset(
    clean: pd.DataFrame, settings: Settings, schema: TableSchema = HOUSING_SCHEMA
) -> Dataset:
    """Split the clean data, then corrupt each split independently."""
    train_val, test_clean = train_test_split(
        clean, test_size=settings.split.test_size, random_state=settings.split.seed, shuffle=True
    )
    relative_val = settings.split.val_size / (1.0 - settings.split.test_size)
    train_clean, val_clean = train_test_split(
        train_val, test_size=relative_val, random_state=settings.split.seed, shuffle=True
    )

    splits = []
    for split_index, (name, frame) in enumerate(
        (("train", train_clean), ("validation", val_clean), ("test", test_clean))
    ):
        splits.append(_replicate(name, frame, split_index, settings, schema))
    return Dataset(train=splits[0], validation=splits[1], test=splits[2])


def _replicate(
    name: str,
    clean_split: pd.DataFrame,
    split_index: int,
    settings: Settings,
    schema: TableSchema,
) -> Split:
    """Corrupt one clean split ``replicas`` times with independent seeds.

    Replicas expand the evaluation set without letting a clean row appear in two
    different splits: every replica draws from the same clean rows this split
    already owns.
    """
    frames, labels, defect_types, batches = [], [], [], []
    for replica in range(settings.corruption.replicas):
        offset = split_index * 1_000 + replica
        result = inject(clean_split, settings.corruption.to_corruption_config(seed_offset=offset), schema)
        frames.append(result.frame)
        labels.append(result.labels)
        defect_types.append(result.row_defect_types)
        batches.append(pd.Series(f"{name}-{replica:02d}", index=result.frame.index))

    return Split(
        name=name,
        frame=pd.concat(frames, ignore_index=True),
        labels=pd.concat(labels, ignore_index=True),
        defect_types=pd.concat(defect_types, ignore_index=True),
        batches=pd.concat(batches, ignore_index=True),
    )


def _fit_estimator(
    name: str, settings: Settings, features: pd.DataFrame, labels: pd.Series
) -> BaseEstimator:
    params = settings.model.params if name == settings.model.name else None
    estimator = build_estimator(name, seed=settings.model.seed, params=params)
    estimator.fit(features.to_numpy(), labels.to_numpy())
    return estimator


def _scores(estimator: BaseEstimator, features: pd.DataFrame) -> np.ndarray:
    return estimator.predict_proba(features.to_numpy())[:, 1]


def _strategy_table(
    dataset: Dataset,
    rule_predictions: pd.Series,
    model_scores: np.ndarray,
    threshold: float,
) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Score every strategy on the test split, including the two baselines."""
    truth = dataset.test.labels
    model_predictions = (model_scores >= threshold).astype(int)
    rules = rule_predictions.to_numpy().astype(int)

    predictions = {
        "majority_class": np.zeros_like(rules),
        "rules_only": rules,
        "model_only": model_predictions,
        "rules_or_model": np.maximum(rules, model_predictions),
    }
    scores = {
        "majority_class": None,
        "rules_only": rules.astype(float),
        "model_only": model_scores,
        "rules_or_model": np.maximum(rules.astype(float), model_scores),
    }

    metrics: list[BinaryMetrics] = [
        binary_metrics(truth, predicted, scores[name], strategy=name)
        for name, predicted in predictions.items()
    ]
    table = pd.DataFrame([metric.as_dict() for metric in metrics])
    return table, predictions


def _per_defect_table(dataset: Dataset, predictions: dict[str, np.ndarray]) -> pd.DataFrame:
    frames = []
    for name, predicted in predictions.items():
        if name == "majority_class":
            continue
        table = per_defect_recall(dataset.test.defect_types, predicted)
        frames.append(table.assign(strategy=name))
    combined = pd.concat(frames, ignore_index=True)
    return combined.loc[:, ["strategy", "defect", "family", "support", "detected", "recall"]]


def _feature_importance(
    estimator: BaseEstimator,
    features: pd.DataFrame,
    labels: pd.Series,
    seed: int,
) -> pd.DataFrame:
    """Permutation importance, measured in average-precision points lost."""
    result = permutation_importance(
        estimator,
        features.to_numpy(),
        labels.to_numpy(),
        scoring="average_precision",
        n_repeats=10,
        random_state=seed,
        n_jobs=1,
    )
    return (
        pd.DataFrame(
            {
                "feature": features.columns,
                "importance": result.importances_mean,
                "std": result.importances_std,
            }
        )
        .sort_values("importance", ascending=False, ignore_index=True)
    )


def _model_comparison(
    settings: Settings,
    train_features: pd.DataFrame,
    val_features: pd.DataFrame,
    test_features: pd.DataFrame,
    dataset: Dataset,
) -> pd.DataFrame:
    """Train every candidate estimator on identical features and compare fairly.

    Each candidate gets its own threshold chosen on validation, then is scored on
    the same held-out test split with the same metric. The original notebook
    compared a test accuracy against a cross-validation score against another
    test accuracy and plotted the three side by side.
    """
    names = [settings.model.name, *[n for n in settings.model.compare_with if n != settings.model.name]]
    rows = []
    for name in names:
        estimator = _fit_estimator(name, settings, train_features, dataset.train.labels)
        threshold = choose_threshold(
            dataset.validation.labels,
            _scores(estimator, val_features),
            objective=settings.threshold.objective,
            min_precision=settings.threshold.min_precision,
        )
        scores = _scores(estimator, test_features)
        metrics = binary_metrics(
            dataset.test.labels, (scores >= threshold).astype(int), scores, strategy=name
        )
        rows.append({**metrics.as_dict(), "threshold": round(threshold, 4)})
    return pd.DataFrame(rows)


def run(settings: Settings, schema: TableSchema = HOUSING_SCHEMA) -> TrainedRun:
    """Execute the full training and evaluation pipeline.

    Raises:
        FileNotFoundError: If the configured dataset is absent.
        ValueError: If the dataset violates the contract.
    """
    clean = load_clean(settings.paths.data, schema)
    dataset = build_dataset(clean, settings, schema)

    extractor = FeatureExtractor(schema, seed=settings.model.seed).fit(
        dataset.train.frame, dataset.train.batches
    )
    train_features = extractor.transform(dataset.train.frame, dataset.train.batches)
    val_features = extractor.transform(dataset.validation.frame, dataset.validation.batches)
    test_features = extractor.transform(dataset.test.frame, dataset.test.batches)

    estimator = _fit_estimator(settings.model.name, settings, train_features, dataset.train.labels)
    threshold = choose_threshold(
        dataset.validation.labels,
        _scores(estimator, val_features),
        objective=settings.threshold.objective,
        min_precision=settings.threshold.min_precision,
    )

    test_scores = _scores(estimator, test_features)
    rule_predictions = RuleEngine(schema).predict(dataset.test.frame, dataset.test.batches)
    strategy_metrics, predictions = _strategy_table(
        dataset, rule_predictions, test_scores, threshold
    )

    corruption_summary = (
        pd.concat(
            [
                split.defect_types[split.defect_types != ""].value_counts().rename(split.name)
                for split in (dataset.train, dataset.validation, dataset.test)
            ],
            axis=1,
        )
        .fillna(0)
        .astype(int)
        .rename_axis("defect")
        .reset_index()
    )

    report = EvaluationReport(
        strategy_metrics=strategy_metrics,
        per_defect=_per_defect_table(dataset, predictions),
        threshold_curve=threshold_sweep(dataset.test.labels, test_scores),
        confusion=confusion_frame(dataset.test.labels, predictions["rules_or_model"]),
        feature_importance=_feature_importance(
            estimator, test_features, dataset.test.labels, settings.model.seed
        ),
        model_comparison=_model_comparison(
            settings, train_features, val_features, test_features, dataset
        ),
        dataset_summary=dataset.summary(),
        corruption_summary=corruption_summary,
        test_scores=pd.Series(test_scores, index=dataset.test.frame.index, name="score"),
        test_labels=dataset.test.labels,
    )

    metadata = ModelMetadata(
        model_name=settings.model.name,
        dqd_version=__version__,
        trained_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        n_train_rows=len(dataset.train),
        positive_rate=round(dataset.train.positive_rate, 6),
        feature_names=tuple(train_features.columns),
        threshold=round(float(threshold), 6),
        config=settings.model_dump(mode="json"),
    )
    model = DetectionModel(
        extractor=extractor, estimator=estimator, metadata=metadata, schema=schema
    )
    return TrainedRun(model=model, dataset=dataset, report=report)

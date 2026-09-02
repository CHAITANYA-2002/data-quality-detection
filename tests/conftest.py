"""Shared fixtures.

The heavyweight fixtures (a full pipeline run) are session-scoped so the whole
suite trains once rather than once per test.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from dqd.config import Settings
from dqd.pipeline import TrainedRun, load_clean, run

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = REPO_ROOT / "data" / "raw" / "housing.csv"


@pytest.fixture(scope="session")
def clean_frame() -> pd.DataFrame:
    """The reference dataset, guaranteed to satisfy the contract."""
    return load_clean(DATA_PATH)


@pytest.fixture(scope="session")
def fast_settings() -> Settings:
    """A small, fast configuration for tests: two replicas, cheap estimators."""
    return Settings.model_validate(
        {
            "corruption": {"rate": 0.2, "seed": 11, "replicas": 2},
            "split": {"test_size": 0.3, "val_size": 0.2, "seed": 3},
            "model": {
                "name": "random_forest",
                "seed": 0,
                "params": {"n_estimators": 40, "n_jobs": 1},
                "compare_with": ["logistic_regression"],
            },
            "threshold": {"objective": "f1", "min_precision": 0.9},
            "paths": {"data": str(DATA_PATH), "artifacts": "artifacts", "images": "docs/images"},
        }
    )


@pytest.fixture(scope="session")
def trained(fast_settings: Settings) -> TrainedRun:
    """One end-to-end run shared across the suite."""
    return run(fast_settings)

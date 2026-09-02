"""Persistence and serving must reproduce evaluation-time behaviour exactly."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from dqd.model import DetectionModel, build_estimator


def test_build_estimator_supports_every_registered_model():
    for name in ("hist_gradient_boosting", "random_forest", "logistic_regression"):
        assert build_estimator(name, seed=0) is not None


def test_build_estimator_merges_overrides():
    estimator = build_estimator("random_forest", seed=0, params={"n_estimators": 7})
    assert estimator.get_params()["n_estimators"] == 7


def test_build_estimator_rejects_unknown_models():
    with pytest.raises(KeyError, match="unknown model"):
        build_estimator("deep_magic")


def test_scores_are_probabilities(trained):
    scores = trained.model.score(trained.dataset.test.frame, trained.dataset.test.batches)
    assert scores.between(0.0, 1.0).all()
    assert len(scores) == len(trained.dataset.test.frame)


def test_detect_explains_every_verdict(trained, clean_frame):
    frame = clean_frame.head(6).astype(object).copy()
    frame.at[0, "price"] = None
    frame.at[1, "mainroad"] = "maybe"

    verdicts = trained.model.detect(frame)
    assert set(verdicts.columns) == {
        "rule_violation", "rules_fired", "defect_probability",
        "model_violation", "is_defective", "verdict",
    }
    assert verdicts.loc[0, "verdict"] == "rule_violation"
    assert "null" in verdicts.loc[0, "rules_fired"]
    assert verdicts.loc[1, "verdict"] == "rule_violation"
    assert "category" in verdicts.loc[1, "rules_fired"]


def test_detect_labels_clean_records_clean(trained, clean_frame):
    verdicts = trained.model.detect(clean_frame.head(20))
    assert (verdicts["rule_violation"] == 0).all()
    assert verdicts["verdict"].isin({"clean", "model_anomaly"}).all()


def test_threshold_override_changes_the_verdict(trained, clean_frame):
    frame = clean_frame.head(10)
    permissive = trained.model.detect(frame, threshold=0.0)
    strict = trained.model.detect(frame, threshold=1.01)
    assert permissive["model_violation"].sum() >= strict["model_violation"].sum()
    assert strict["model_violation"].sum() == 0


def test_save_and_load_round_trip(trained, tmp_path, clean_frame):
    trained.model.save(tmp_path)
    assert (tmp_path / "model.joblib").exists()
    assert (tmp_path / "metadata.json").exists()

    reloaded = DetectionModel.load(tmp_path)
    assert reloaded.metadata == trained.model.metadata
    np.testing.assert_allclose(
        reloaded.score(clean_frame.head(25)).to_numpy(),
        trained.model.score(clean_frame.head(25)).to_numpy(),
    )


def test_load_gives_an_actionable_error_when_no_model_exists(tmp_path):
    with pytest.raises(FileNotFoundError, match="dqd train"):
        DetectionModel.load(tmp_path / "absent")


def test_score_is_robust_to_column_order(trained, clean_frame):
    frame = clean_frame.head(10)
    shuffled = frame.loc[:, list(reversed(frame.columns))]
    np.testing.assert_allclose(
        trained.model.score(frame).to_numpy(), trained.model.score(shuffled).to_numpy()
    )


def test_detect_handles_a_single_record(trained, clean_frame):
    verdicts = trained.model.detect(clean_frame.head(1), check_duplicates=False)
    assert len(verdicts) == 1
    assert verdicts.loc[0, "rule_violation"] == 0


def test_predict_agrees_with_the_fitted_threshold(trained, clean_frame):
    frame = clean_frame.head(30)
    scores = trained.model.score(frame)
    expected = (scores >= trained.model.threshold).astype("int8")
    pd.testing.assert_series_equal(
        trained.model.predict(frame), expected.rename("prediction"), check_names=True
    )


def test_metadata_serialises_to_json(trained):
    import json

    payload = json.loads(trained.model.metadata.to_json())
    assert payload["model_name"] == trained.model.metadata.model_name
    assert payload["threshold"] == trained.model.threshold

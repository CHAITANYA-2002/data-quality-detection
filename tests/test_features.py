"""Feature extraction: no leakage, no NaN, no silent unfitted use."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from dqd.corruption import CorruptionConfig, DefectType, inject
from dqd.features import RATIO_DEFINITIONS, Z_CLIP, FeatureExtractor
from dqd.residuals import ResidualEncoder, ordinal_encode


@pytest.fixture(scope="module")
def corrupted(clean_frame):
    return inject(clean_frame, CorruptionConfig(rate=0.2, seed=13))


@pytest.fixture(scope="module")
def fitted(corrupted) -> FeatureExtractor:
    return FeatureExtractor().fit(corrupted.frame)


def test_transform_before_fit_raises(clean_frame):
    with pytest.raises(RuntimeError, match="before fit"):
        FeatureExtractor().transform(clean_frame)


def test_fit_returns_a_new_instance_and_leaves_the_original_unfitted(corrupted):
    extractor = FeatureExtractor()
    fitted = extractor.fit(corrupted.frame)
    assert not extractor.is_fitted
    assert fitted.is_fitted
    assert fitted is not extractor


def test_feature_matrix_is_finite_and_aligned(fitted, corrupted):
    features = fitted.transform(corrupted.frame)
    assert len(features) == len(corrupted.frame)
    assert features.index.equals(corrupted.frame.index)
    assert not features.isna().to_numpy().any()
    assert np.isfinite(features.to_numpy()).all()


def test_expected_feature_families_are_present(fitted, corrupted):
    columns = set(fitted.transform(corrupted.frame).columns)
    assert {"price__is_null", "price__is_uncastable", "price__out_of_range"} <= columns
    assert {"mainroad__unknown_category", "n_rules_fired", "is_duplicate"} <= columns
    assert {f"{name}__robust_z" for name, _, _ in RATIO_DEFINITIONS} <= columns
    assert {"price__residual_z", "area__residual_z"} <= columns


def test_missingness_survives_into_the_features(fitted, clean_frame):
    """The original notebook imputed this signal away before training on it."""
    frame = clean_frame.head(4).astype(object).copy()
    frame.at[0, "price"] = None
    features = fitted.transform(frame)
    assert features.loc[0, "price__is_null"] == 1.0
    assert features.loc[1:, "price__is_null"].eq(0.0).all()


def test_robust_z_is_clipped(fitted, clean_frame):
    frame = clean_frame.head(3).astype(object).copy()
    frame.at[0, "price"] = 10**12
    assert fitted.transform(frame).loc[0, "price__robust_z"] == pytest.approx(Z_CLIP)


def test_unit_scale_defect_shows_up_in_the_price_residual(fitted, clean_frame):
    frame = clean_frame.head(20).astype(object).copy()
    baseline = fitted.transform(frame).loc[0, "price__residual_z"]
    frame.at[0, "price"] = round(float(clean_frame.at[0, "price"]) / 1000)
    corrupted_z = fitted.transform(frame).loc[0, "price__residual_z"]
    assert abs(corrupted_z) > abs(baseline) + 1.0


def test_duplicate_feature_is_batch_scoped(fitted, clean_frame):
    frame = pd.concat([clean_frame.head(2), clean_frame.head(2)], ignore_index=True)
    batches = pd.Series(["a", "a", "b", "b"])
    assert fitted.transform(frame)["is_duplicate"].eq(1.0).all()
    assert fitted.transform(frame, batches)["is_duplicate"].eq(0.0).all()


def test_with_duplicate_check_keeps_the_fitted_state(fitted, clean_frame):
    single = fitted.with_duplicate_check(False)
    assert single.is_fitted
    assert single.transform(clean_frame.head(3))["is_duplicate"].eq(0.0).all()


def test_missing_columns_raise(fitted, clean_frame):
    with pytest.raises(ValueError, match="missing contract columns"):
        fitted.transform(clean_frame.drop(columns=["price"]))


def test_statistics_come_from_the_fit_frame_only(clean_frame):
    """Two different fit sets must give two different references."""
    low = FeatureExtractor().fit(clean_frame.nsmallest(200, "price"))
    high = FeatureExtractor().fit(clean_frame.nlargest(200, "price"))
    assert low.stats.medians["price"] < high.stats.medians["price"]


def test_ordinal_encode_uses_the_contract_vocabulary(clean_frame):
    frame = clean_frame.head(3).astype(object).copy()
    frame.at[0, "mainroad"] = "not-a-category"
    frame.at[1, "mainroad"] = None
    encoded = ordinal_encode(frame)
    assert encoded.loc[0, "mainroad"] == -1.0
    assert np.isnan(encoded.loc[1, "mainroad"])
    assert encoded.loc[2, "mainroad"] in (0.0, 1.0)


def test_residual_encoder_requires_fitting(clean_frame):
    with pytest.raises(RuntimeError, match="before fit"):
        ResidualEncoder().transform(clean_frame)


def test_residual_encoder_covers_every_numeric_column(clean_frame):
    encoder = ResidualEncoder().fit(clean_frame)
    features = encoder.transform(clean_frame.head(10))
    assert list(features.columns) == list(encoder.feature_names)
    assert np.isfinite(features.to_numpy()).all()


def test_residual_encoder_skips_columns_with_too_little_data(clean_frame):
    encoder = ResidualEncoder().fit(clean_frame.head(5))
    features = encoder.transform(clean_frame.head(5))
    assert features.to_numpy().shape == (5, len(encoder.feature_names))


def test_hard_defect_flags_agree_with_the_rule_engine(fitted, clean_frame):
    frame = clean_frame.head(6).astype(object).copy()
    frame.at[0, "area"] = "###"
    frame.at[1, "price"] = -10
    features = fitted.transform(frame)
    assert features.loc[0, "area__is_uncastable"] == 1.0
    assert features.loc[1, "price__out_of_range"] == 1.0
    assert features.loc[2:, "n_rules_fired"].eq(0.0).all()


def test_defect_free_input_has_no_rule_features_set(fitted, clean_frame):
    features = fitted.transform(clean_frame)
    for column in ("n_null", "n_uncastable", "n_out_of_range", "n_unknown_category"):
        assert features[column].eq(0.0).all()


def test_soft_defects_leave_rule_features_untouched(fitted, clean_frame):
    result = inject(clean_frame, CorruptionConfig(rate=0.3, seed=2, weights={DefectType.UNIT_SCALE: 1.0}))
    features = fitted.transform(result.frame)
    assert features["n_rules_fired"].eq(0.0).all()

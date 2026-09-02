"""Configuration must fail loudly at load time, never silently at run time."""

from __future__ import annotations

import pytest
import yaml

from dqd.config import Settings, load_settings
from dqd.corruption import DefectType


def test_defaults_are_valid():
    settings = Settings()
    assert settings.corruption.rate == 0.15
    assert settings.corruption.replicas >= 1
    assert settings.model.name == "random_forest"
    assert settings.threshold.objective == "f1"


def test_repository_default_config_loads():
    settings = load_settings("configs/default.yaml")
    assert settings.paths.data.name == "housing.csv"
    assert sum(settings.corruption.weights.values()) == pytest.approx(1.0)


def test_yaml_round_trip(tmp_path):
    path = tmp_path / "custom.yaml"
    path.write_text(
        yaml.safe_dump({"corruption": {"rate": 0.3, "seed": 5}, "model": {"name": "logistic_regression"}}),
        encoding="utf-8",
    )
    settings = load_settings(path)
    assert settings.corruption.rate == 0.3
    assert settings.model.name == "logistic_regression"


def test_unknown_keys_are_rejected(tmp_path):
    path = tmp_path / "typo.yaml"
    path.write_text(yaml.safe_dump({"corruption": {"raet": 0.3}}), encoding="utf-8")
    with pytest.raises(ValueError):
        load_settings(path)


def test_unknown_defect_names_are_rejected():
    with pytest.raises(ValueError, match="unknown defect types"):
        Settings.model_validate({"corruption": {"weights": {"typo_defect": 1.0}}})


def test_out_of_range_values_are_rejected():
    with pytest.raises(ValueError):
        Settings.model_validate({"corruption": {"rate": 1.5}})
    with pytest.raises(ValueError):
        Settings.model_validate({"corruption": {"replicas": 0}})
    with pytest.raises(ValueError):
        Settings.model_validate({"model": {"name": "not_a_model"}})


def test_missing_config_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError, match="config file not found"):
        load_settings(tmp_path / "absent.yaml")


def test_non_mapping_yaml_is_rejected(tmp_path):
    path = tmp_path / "list.yaml"
    path.write_text("- one\n- two\n", encoding="utf-8")
    with pytest.raises(ValueError, match="top-level mapping"):
        load_settings(path)


def test_invalid_yaml_is_rejected(tmp_path):
    path = tmp_path / "broken.yaml"
    path.write_text("corruption: [unclosed\n", encoding="utf-8")
    with pytest.raises(ValueError, match="not valid YAML"):
        load_settings(path)


def test_settings_are_immutable():
    settings = Settings()
    with pytest.raises(ValueError):
        settings.corruption = None


def test_seed_offset_produces_distinct_injector_configs():
    settings = Settings()
    first = settings.corruption.to_corruption_config(seed_offset=0)
    second = settings.corruption.to_corruption_config(seed_offset=1)
    assert first.seed != second.seed
    assert set(first.weights) <= set(DefectType)

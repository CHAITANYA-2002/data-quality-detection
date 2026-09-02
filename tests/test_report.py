"""Figures and artifacts must actually render - a broken chart breaks the README."""

from __future__ import annotations

import json

import pandas as pd
import pytest

from dqd.report import PALETTE, generate_figures, write_artifacts

EXPECTED_FIGURES = {
    "accuracy_trap.png",
    "strategy_comparison.png",
    "per_defect_recall.png",
    "pr_roc_curves.png",
    "threshold_sweep.png",
    "confusion_matrix.png",
    "feature_importance.png",
    "model_comparison.png",
    "corruption_mix.png",
    "score_distribution.png",
    "data_profile.png",
}


@pytest.fixture(scope="module")
def figures(trained, clean_frame, tmp_path_factory):
    directory = tmp_path_factory.mktemp("figures")
    return generate_figures(trained, directory, clean_frame)


def test_every_readme_figure_is_produced(figures):
    assert {path.name for path in figures} == EXPECTED_FIGURES


def test_figures_are_non_empty_png_files(figures):
    for path in figures:
        assert path.exists()
        assert path.stat().st_size > 5_000, f"{path.name} looks empty"
        assert path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_artifacts_include_every_metric_table(trained, tmp_path):
    written = write_artifacts(trained, tmp_path)
    assert {
        "strategy_metrics", "per_defect_recall", "model_comparison",
        "feature_importance", "threshold_curve", "dataset_summary",
        "corruption_summary", "summary", "model",
    } <= set(written)
    for path in written.values():
        assert path.exists()


def test_summary_json_matches_the_report(trained, tmp_path):
    written = write_artifacts(trained, tmp_path)
    payload = json.loads(written["summary"].read_text(encoding="utf-8"))
    assert payload["model"] == trained.model.metadata.model_name
    assert payload["threshold"] == trained.model.threshold
    assert len(payload["splits"]) == 3
    assert {row["strategy"] for row in payload["strategies"]} == {
        "majority_class", "rules_only", "model_only", "rules_or_model"
    }


def test_metric_csvs_are_readable(trained, tmp_path):
    written = write_artifacts(trained, tmp_path)
    metrics = pd.read_csv(written["strategy_metrics"])
    assert "precision" in metrics.columns
    assert len(metrics) == 4


def test_palette_covers_every_series_role():
    assert {"hard", "soft", "model", "rules", "union", "baseline"} <= set(PALETTE)

"""Chart and artifact generation.

Every figure in the README is produced by this module from a single pipeline run,
so the numbers in the documentation cannot drift away from the code that made
them. Regenerate with ``dqd report``.

matplotlib is an optional dependency: importing this module without it raises a
clear message rather than an opaque ``ModuleNotFoundError`` deep in a call stack.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve, roc_curve

from dqd.pipeline import TrainedRun

try:  # pragma: no cover - exercised by the import-error path only
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ModuleNotFoundError as error:  # pragma: no cover
    raise ModuleNotFoundError(
        "dqd.report needs matplotlib. Install it with: pip install 'dqd[viz]'"
    ) from error

__all__ = ["PALETTE", "generate_figures", "write_artifacts"]

PALETTE = {
    "hard": "#1f4e79",
    "soft": "#c0504d",
    "model": "#2e7d32",
    "rules": "#1f4e79",
    "union": "#6a1b9a",
    "baseline": "#9e9e9e",
    "grid": "#dddddd",
    "accent": "#ef6c00",
}

_FIGSIZE = (9.0, 5.0)
_DPI = 150


def _style(axis: plt.Axes, title: str, xlabel: str = "", ylabel: str = "") -> None:
    axis.set_title(title, fontsize=13, fontweight="bold", pad=12)
    axis.set_xlabel(xlabel, fontsize=10)
    axis.set_ylabel(ylabel, fontsize=10)
    axis.grid(axis="y", color=PALETTE["grid"], linewidth=0.8, zorder=0)
    axis.set_axisbelow(True)
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)


def _save(figure: plt.Figure, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.tight_layout()
    figure.savefig(path, dpi=_DPI, facecolor="white", bbox_inches="tight")
    plt.close(figure)
    return path


def _annotate(axis: plt.Axes, bars, fmt: str = "{:.2f}", size: int = 9) -> None:
    for bar in bars:
        height = bar.get_height()
        axis.text(
            bar.get_x() + bar.get_width() / 2,
            height + 0.015,
            fmt.format(height),
            ha="center",
            va="bottom",
            fontsize=size,
        )


def _plot_accuracy_trap(run: TrainedRun, path: Path) -> Path:
    """The chart that kills the original 98%-accuracy claim."""
    metrics = run.report.strategy_metrics.set_index("strategy")
    strategies = ["majority_class", "rules_only", "rules_or_model"]
    labels = ["Flag nothing\n(null model)", "Tier 1 rules\nonly", "Tier 1 + Tier 2\n(shipped)"]
    accuracy = [metrics.loc[s, "accuracy"] for s in strategies]
    recall = [metrics.loc[s, "recall"] for s in strategies]

    figure, axis = plt.subplots(figsize=_FIGSIZE)
    positions = np.arange(len(strategies))
    width = 0.38
    left = axis.bar(positions - width / 2, accuracy, width, label="Accuracy", color=PALETTE["baseline"], zorder=3)
    right = axis.bar(positions + width / 2, recall, width, label="Recall (defects caught)", color=PALETTE["model"], zorder=3)

    _annotate(axis, left)
    _annotate(axis, right)
    axis.set_xticks(positions)
    axis.set_xticklabels(labels, fontsize=10)
    axis.set_ylim(0, 1.14)
    axis.legend(frameon=False, fontsize=10, loc="upper left", ncols=2)
    _style(axis, "", ylabel="score on the held-out test split")
    axis.set_title(
        f"A detector that flags nothing scores {accuracy[0]:.1%} accuracy and catches zero defects.",
        fontsize=9.5, style="italic", color="#555555", pad=8,
    )
    figure.suptitle("Why accuracy is the wrong metric here", fontsize=14, fontweight="bold")
    return _save(figure, path)


def _plot_strategy_comparison(run: TrainedRun, path: Path) -> Path:
    metrics = run.report.strategy_metrics.set_index("strategy")
    strategies = ["rules_only", "model_only", "rules_or_model"]
    labels = ["Tier 1 rules", "Tier 2 model", "Both tiers"]
    measures = ["precision", "recall", "f1"]
    colors = [PALETTE["rules"], PALETTE["model"], PALETTE["union"]]

    figure, axis = plt.subplots(figsize=_FIGSIZE)
    positions = np.arange(len(measures))
    width = 0.26
    for offset, (strategy, label, color) in enumerate(zip(strategies, labels, colors, strict=True)):
        values = [metrics.loc[strategy, measure] for measure in measures]
        bars = axis.bar(positions + (offset - 1) * width, values, width, label=label, color=color, zorder=3)
        _annotate(axis, bars, size=8)

    axis.set_xticks(positions)
    axis.set_xticklabels(["Precision", "Recall", "F1"], fontsize=11)
    axis.set_ylim(0, 1.12)
    axis.legend(frameon=False, fontsize=10, ncols=3)
    _style(axis, "Detection quality by strategy (test split)", ylabel="score")
    return _save(figure, path)


def _plot_per_defect_recall(run: TrainedRun, path: Path) -> Path:
    table = run.report.per_defect
    pivot = table.pivot_table(index=["family", "defect"], columns="strategy", values="recall")
    support = table.groupby(["family", "defect"])["support"].first()
    pivot = pivot.reindex(support.sort_index(ascending=False).index)

    labels = [f"{defect}  (n={support[(family, defect)]})" for family, defect in pivot.index]
    positions = np.arange(len(pivot))
    height = 0.38

    figure, axis = plt.subplots(figsize=(9.5, 6.0))
    axis.barh(positions + height / 2, pivot["rules_only"], height, label="Tier 1 rules only", color=PALETTE["rules"], zorder=3)
    axis.barh(positions - height / 2, pivot["rules_or_model"], height, label="Tier 1 + Tier 2", color=PALETTE["model"], zorder=3)

    axis.set_yticks(positions)
    axis.set_yticklabels(labels, fontsize=9)
    axis.set_xlim(0, 1.08)
    axis.legend(frameon=False, fontsize=10, ncols=2, loc="upper center", bbox_to_anchor=(0.5, -0.09))
    _style(axis, "Recall by defect family - where each tier is blind", xlabel="recall")
    axis.grid(axis="y", visible=False)
    axis.grid(axis="x", color=PALETTE["grid"], linewidth=0.8)

    boundary = sum(1 for family, _ in pivot.index if family == "soft")
    if 0 < boundary < len(pivot):
        axis.axhline(boundary - 0.5, color="#999999", linewidth=1.0, linestyle="--")
        axis.text(1.02, boundary - 0.4, "hard", fontsize=9, color="#666666", va="bottom")
        axis.text(1.02, boundary - 0.6, "soft", fontsize=9, color="#666666", va="top")
    return _save(figure, path)


def _plot_curves(run: TrainedRun, path: Path) -> Path:
    truth = run.report.test_labels.to_numpy()
    scores = run.report.test_scores.to_numpy()
    metrics = run.report.strategy_metrics.set_index("strategy")

    figure, (left, right) = plt.subplots(1, 2, figsize=(11.0, 4.6))

    precision, recall, _ = precision_recall_curve(truth, scores)
    left.plot(recall, precision, color=PALETTE["model"], linewidth=2.0, label=f"Tier 2 model (AP={metrics.loc['model_only', 'pr_auc']:.3f})")
    left.scatter(
        [metrics.loc["rules_only", "recall"]],
        [metrics.loc["rules_only", "precision"]],
        color=PALETTE["rules"], s=70, zorder=5, marker="D", label="Tier 1 rules (operating point)",
    )
    left.axhline(truth.mean(), color=PALETTE["baseline"], linestyle="--", linewidth=1.2, label=f"Chance (AP={truth.mean():.3f})")
    left.set_xlim(0, 1.02)
    left.set_ylim(0, 1.05)
    left.legend(frameon=False, fontsize=9, loc="lower left")
    _style(left, "Precision-recall", xlabel="recall", ylabel="precision")

    false_positive_rate, true_positive_rate, _ = roc_curve(truth, scores)
    right.plot(false_positive_rate, true_positive_rate, color=PALETTE["model"], linewidth=2.0, label=f"Tier 2 model (AUC={metrics.loc['model_only', 'roc_auc']:.3f})")
    right.plot([0, 1], [0, 1], color=PALETTE["baseline"], linestyle="--", linewidth=1.2, label="Chance")
    right.legend(frameon=False, fontsize=9, loc="lower right")
    _style(right, "ROC", xlabel="false positive rate", ylabel="true positive rate")
    return _save(figure, path)


def _plot_threshold_sweep(run: TrainedRun, path: Path) -> Path:
    curve = run.report.threshold_curve
    figure, axis = plt.subplots(figsize=_FIGSIZE)
    axis.plot(curve["threshold"], curve["precision"], label="Precision", color=PALETTE["rules"], linewidth=2.0)
    axis.plot(curve["threshold"], curve["recall"], label="Recall", color=PALETTE["model"], linewidth=2.0)
    axis.plot(curve["threshold"], curve["f1"], label="F1", color=PALETTE["accent"], linewidth=2.0, linestyle="--")
    axis.axvline(run.model.threshold, color="#333333", linewidth=1.2, linestyle=":")
    axis.text(
        run.model.threshold,
        1.03,
        f" chosen on validation: {run.model.threshold:.2f}",
        fontsize=9,
        color="#333333",
    )
    axis.set_ylim(0, 1.1)
    axis.legend(frameon=False, fontsize=10, loc="lower left")
    _style(axis, "Operating point: what the threshold buys you", xlabel="decision threshold", ylabel="score")
    return _save(figure, path)


def _plot_confusion(run: TrainedRun, path: Path) -> Path:
    matrix = run.report.confusion.to_numpy()
    figure, axis = plt.subplots(figsize=(5.6, 4.8))
    axis.imshow(matrix, cmap="Blues", vmin=0, vmax=matrix.max())
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            value = matrix[row, column]
            axis.text(
                column, row, f"{value:,}",
                ha="center", va="center", fontsize=15, fontweight="bold",
                color="white" if value > matrix.max() * 0.55 else "#1a1a1a",
            )
    axis.set_xticks([0, 1], ["predicted\nclean", "predicted\ndefective"], fontsize=10)
    axis.set_yticks([0, 1], ["actual\nclean", "actual\ndefective"], fontsize=10)
    axis.set_title("Two-tier system on the held-out test split", fontsize=12, fontweight="bold", pad=12)
    axis.grid(visible=False)
    return _save(figure, path)


def _plot_feature_importance(run: TrainedRun, path: Path, top_n: int = 18) -> Path:
    table = run.report.feature_importance.head(top_n).iloc[::-1]
    figure, axis = plt.subplots(figsize=(9.0, 6.5))
    axis.barh(table["feature"], table["importance"], xerr=table["std"], color=PALETTE["model"], zorder=3, error_kw={"linewidth": 0.8, "ecolor": "#666666"})
    axis.tick_params(axis="y", labelsize=9)
    _style(axis, "Permutation importance (average-precision points lost)", xlabel="drop in average precision when shuffled")
    axis.grid(axis="y", visible=False)
    axis.grid(axis="x", color=PALETTE["grid"], linewidth=0.8)
    return _save(figure, path)


def _plot_model_comparison(run: TrainedRun, path: Path) -> Path:
    table = run.report.model_comparison.set_index("strategy")
    measures = ["precision", "recall", "f1", "pr_auc"]
    positions = np.arange(len(measures))
    width = 0.26
    colors = [PALETTE["model"], PALETTE["rules"], PALETTE["accent"]]

    figure, axis = plt.subplots(figsize=_FIGSIZE)
    for offset, (name, color) in enumerate(zip(table.index, colors, strict=False)):
        values = [table.loc[name, measure] for measure in measures]
        bars = axis.bar(positions + (offset - 1) * width, values, width, label=name, color=color, zorder=3)
        _annotate(axis, bars, size=8)

    axis.set_xticks(positions)
    axis.set_xticklabels(["Precision", "Recall", "F1", "PR-AUC"], fontsize=11)
    axis.set_ylim(0, 1.12)
    axis.legend(frameon=False, fontsize=9, ncols=3)
    _style(axis, "Same features, same test split, same metrics", ylabel="score")
    return _save(figure, path)


def _plot_corruption_mix(run: TrainedRun, path: Path) -> Path:
    from dqd.corruption import HARD_DEFECTS, DefectType

    table = run.report.corruption_summary.set_index("defect")
    totals = table.sum(axis=1).sort_values()
    colors = [
        PALETTE["hard"] if DefectType(name) in HARD_DEFECTS else PALETTE["soft"] for name in totals.index
    ]

    figure, axis = plt.subplots(figsize=(9.0, 5.2))
    axis.barh(list(totals.index), totals.to_numpy(), color=colors, zorder=3)
    for index, value in enumerate(totals.to_numpy()):
        axis.text(value + totals.max() * 0.012, index, f"{value:,}", va="center", fontsize=9)
    handles = [
        plt.Rectangle((0, 0), 1, 1, color=PALETTE["hard"]),
        plt.Rectangle((0, 0), 1, 1, color=PALETTE["soft"]),
    ]
    axis.legend(handles, ["hard - breaks the schema contract", "soft - passes every rule"], frameon=False, fontsize=9, loc="lower right")
    _style(axis, "Injected defects across all splits", xlabel="records")
    axis.grid(axis="y", visible=False)
    axis.grid(axis="x", color=PALETTE["grid"], linewidth=0.8)
    return _save(figure, path)


def _plot_score_distribution(run: TrainedRun, path: Path) -> Path:
    scores = run.report.test_scores.to_numpy()
    truth = run.report.test_labels.to_numpy().astype(bool)
    bins = np.linspace(0, 1, 41)

    figure, axis = plt.subplots(figsize=_FIGSIZE)
    axis.hist(scores[~truth], bins=bins, color=PALETTE["baseline"], alpha=0.85, label="actually clean", zorder=3)
    axis.hist(scores[truth], bins=bins, color=PALETTE["soft"], alpha=0.8, label="actually defective", zorder=3)
    axis.axvline(run.model.threshold, color="#222222", linestyle=":", linewidth=1.4)
    axis.set_yscale("log")
    axis.legend(frameon=False, fontsize=10)
    _style(axis, "Score separation on the test split", xlabel="model probability of defect", ylabel="records (log scale)")
    return _save(figure, path)


def _plot_data_profile(clean: pd.DataFrame, path: Path) -> Path:
    numeric = ["price", "area", "bedrooms", "bathrooms", "stories", "parking"]
    figure, axes = plt.subplots(2, 3, figsize=(11.0, 6.0))
    for axis, column in zip(axes.ravel(), numeric, strict=True):
        axis.hist(clean[column], bins=25, color=PALETTE["hard"], zorder=3)
        axis.set_title(column, fontsize=11, fontweight="bold")
        axis.grid(axis="y", color=PALETTE["grid"], linewidth=0.7)
        axis.set_axisbelow(True)
        for side in ("top", "right"):
            axis.spines[side].set_visible(False)
    figure.suptitle("Reference distributions of the clean dataset (n=545)", fontsize=13, fontweight="bold")
    return _save(figure, path)


def generate_figures(run: TrainedRun, output_dir: str | Path, clean: pd.DataFrame) -> list[Path]:
    """Render every README figure into ``output_dir``."""
    target = Path(output_dir)
    target.mkdir(parents=True, exist_ok=True)
    return [
        _plot_accuracy_trap(run, target / "accuracy_trap.png"),
        _plot_strategy_comparison(run, target / "strategy_comparison.png"),
        _plot_per_defect_recall(run, target / "per_defect_recall.png"),
        _plot_curves(run, target / "pr_roc_curves.png"),
        _plot_threshold_sweep(run, target / "threshold_sweep.png"),
        _plot_confusion(run, target / "confusion_matrix.png"),
        _plot_feature_importance(run, target / "feature_importance.png"),
        _plot_model_comparison(run, target / "model_comparison.png"),
        _plot_corruption_mix(run, target / "corruption_mix.png"),
        _plot_score_distribution(run, target / "score_distribution.png"),
        _plot_data_profile(clean, target / "data_profile.png"),
    ]


def write_artifacts(run: TrainedRun, artifacts_dir: str | Path) -> dict[str, Path]:
    """Persist the model, the metric tables and a machine-readable summary."""
    target = Path(artifacts_dir)
    target.mkdir(parents=True, exist_ok=True)

    tables = {
        "strategy_metrics": run.report.strategy_metrics,
        "per_defect_recall": run.report.per_defect,
        "model_comparison": run.report.model_comparison,
        "feature_importance": run.report.feature_importance,
        "threshold_curve": run.report.threshold_curve,
        "dataset_summary": run.report.dataset_summary,
        "corruption_summary": run.report.corruption_summary,
    }
    written: dict[str, Path] = {}
    for name, table in tables.items():
        path = target / f"{name}.csv"
        table.to_csv(path, index=False)
        written[name] = path

    summary = {
        "model": run.model.metadata.model_name,
        "threshold": run.model.threshold,
        "trained_at": run.model.metadata.trained_at,
        "n_features": len(run.model.metadata.feature_names),
        "splits": run.report.dataset_summary.to_dict(orient="records"),
        "strategies": run.report.strategy_metrics.to_dict(orient="records"),
        "per_defect_recall": run.report.per_defect.to_dict(orient="records"),
    }
    summary_path = target / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, default=float), encoding="utf-8")
    written["summary"] = summary_path
    written["model"] = run.model.save(target)
    return written

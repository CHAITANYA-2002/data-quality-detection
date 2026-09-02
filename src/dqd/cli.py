"""Command-line interface.

Every result in the README is reachable from here, so the documentation and the
tool cannot disagree. Uses argparse rather than a CLI framework to keep the
runtime dependency list to six packages.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from dqd import __version__
from dqd.config import Settings, load_settings
from dqd.corruption import inject
from dqd.model import DetectionModel
from dqd.pipeline import load_clean, run
from dqd.rules import RuleEngine
from dqd.schema import HOUSING_SCHEMA

__all__ = ["build_parser", "main"]

_WIDTH = 78


def _heading(text: str) -> str:
    return f"\n{text}\n{'-' * min(len(text), _WIDTH)}"


def _print_table(title: str, table: pd.DataFrame) -> None:
    print(_heading(title))
    print(table.to_string(index=False))


def build_parser() -> argparse.ArgumentParser:
    """Assemble the argument parser for every subcommand."""
    parser = argparse.ArgumentParser(
        prog="dqd",
        description="Two-tier data-quality defect detection: schema rules plus a learned residual detector.",
    )
    parser.add_argument("--version", action="version", version=f"dqd {__version__}")
    parser.add_argument("-c", "--config", type=Path, default=None, help="path to a YAML config (default: configs/default.yaml)")
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("profile", help="profile the reference dataset and check it against the contract")

    inject_parser = subparsers.add_parser("inject", help="write a corrupted copy of the dataset plus its defect log")
    inject_parser.add_argument("-o", "--out", type=Path, default=Path("data/interim"), help="output directory")
    inject_parser.add_argument("--rate", type=float, default=None, help="override the corruption rate")
    inject_parser.add_argument("--seed", type=int, default=None, help="override the corruption seed")

    train_parser = subparsers.add_parser("train", help="train the detector and persist it")
    train_parser.add_argument("-o", "--out", type=Path, default=None, help="artifact directory (default: from config)")

    subparsers.add_parser("evaluate", help="train, then print every evaluation table")

    report_parser = subparsers.add_parser("report", help="train, persist artifacts and render every README figure")
    report_parser.add_argument("--no-figures", action="store_true", help="skip chart rendering (no matplotlib needed)")

    scan_parser = subparsers.add_parser("scan", help="score a CSV with the saved two-tier detector")
    scan_parser.add_argument("input", type=Path, help="CSV to scan")
    scan_parser.add_argument("-m", "--model", type=Path, default=None, help="artifact directory holding model.joblib")
    scan_parser.add_argument("-o", "--out", type=Path, default=None, help="write the annotated results to this CSV")
    scan_parser.add_argument("--threshold", type=float, default=None, help="override the fitted decision threshold")

    serve_parser = subparsers.add_parser("serve", help="run the FastAPI scoring service")
    serve_parser.add_argument("--host", default="127.0.0.1")
    serve_parser.add_argument("--port", type=int, default=8000)

    return parser


def _command_profile(settings: Settings) -> int:
    clean = load_clean(settings.paths.data)
    report = RuleEngine().evaluate(clean)

    print(_heading(f"Dataset: {settings.paths.data}"))
    print(f"rows: {len(clean):,}   columns: {len(clean.columns)}")
    _print_table("Numeric summary", clean.describe().T.reset_index(names="column").round(2))
    _print_table(
        "Categorical vocabularies",
        pd.DataFrame(
            [
                {"column": spec.name, "allowed": ", ".join(spec.categories),
                 "observed": ", ".join(sorted(clean[spec.name].astype(str).unique()))}
                for spec in HOUSING_SCHEMA.categorical
            ]
        ),
    )
    _print_table("Contract violations in the reference data", report.summary())
    violations = int(report.predictions.sum())
    print(f"\n{violations} of {len(clean)} reference rows violate the contract.")
    return 0


def _command_inject(settings: Settings, out: Path, rate: float | None, seed: int | None) -> int:
    overrides = {}
    if rate is not None:
        overrides["rate"] = rate
    if seed is not None:
        overrides["seed"] = seed
    corruption = settings.corruption.model_copy(update=overrides)

    clean = load_clean(settings.paths.data)
    result = inject(clean, corruption.to_corruption_config())

    out.mkdir(parents=True, exist_ok=True)
    frame_path, log_path = out / "corrupted.csv", out / "defect_log.csv"
    result.frame.to_csv(frame_path, index=False)
    result.defect_frame().to_csv(log_path, index=False)

    _print_table("Injected defects", result.summary())
    print(f"\ncorrupted data -> {frame_path}\ndefect log     -> {log_path}")
    return 0


def _command_train(settings: Settings, out: Path | None) -> int:
    result = run(settings)
    target = out or settings.paths.artifacts
    path = result.model.save(target)
    metrics = result.report.strategy_metrics.set_index("strategy")

    _print_table("Splits", result.report.dataset_summary)
    print(_heading("Held-out performance (tier 1 + tier 2)"))
    for measure in ("precision", "recall", "f1", "pr_auc"):
        print(f"  {measure:<10} {metrics.loc['rules_or_model', measure]:.4f}")
    print(f"\nthreshold: {result.model.threshold:.2f}\nmodel     -> {path}")
    return 0


def _command_evaluate(settings: Settings) -> int:
    result = run(settings)
    columns = ["strategy", "precision", "recall", "f1", "accuracy", "pr_auc", "true_positives", "false_positives", "false_negatives"]

    _print_table("Splits", result.report.dataset_summary)
    _print_table("Injected defect mix", result.report.corruption_summary)
    _print_table("Strategy comparison (test split)", result.report.strategy_metrics[columns].round(4))
    _print_table(
        "Recall by defect family",
        result.report.per_defect.pivot_table(
            index=["family", "defect", "support"], columns="strategy", values="recall"
        ).round(3).reset_index(),
    )
    _print_table("Estimator comparison", result.report.model_comparison[["strategy", "threshold", "precision", "recall", "f1", "pr_auc", "roc_auc"]].round(4))
    _print_table("Top 15 features", result.report.feature_importance.head(15).round(4))
    print(_heading("Confusion matrix"))
    print(result.report.confusion.to_string())
    return 0


def _command_report(settings: Settings, skip_figures: bool) -> int:
    from dqd.report import write_artifacts

    result = run(settings)
    written = write_artifacts(result, settings.paths.artifacts)
    print(_heading("Artifacts"))
    for name, path in written.items():
        print(f"  {name:<20} {path}")

    if skip_figures:
        return 0

    from dqd.report import generate_figures

    figures = generate_figures(result, settings.paths.images, load_clean(settings.paths.data))
    print(_heading("Figures"))
    for path in figures:
        print(f"  {path}")
    return 0


def _command_scan(
    settings: Settings, source: Path, model_dir: Path | None, out: Path | None, threshold: float | None
) -> int:
    model = DetectionModel.load(model_dir or settings.paths.artifacts)
    frame = pd.read_csv(source)
    missing = HOUSING_SCHEMA.missing_columns(list(frame.columns))
    if missing:
        print(f"error: {source} is missing contract columns: {', '.join(missing)}", file=sys.stderr)
        return 2

    verdicts = model.detect(frame, threshold=threshold)
    annotated = pd.concat([frame.reset_index(drop=True), verdicts.reset_index(drop=True)], axis=1)

    counts = verdicts["verdict"].value_counts()
    _print_table("Verdicts", counts.rename("records").rename_axis("verdict").reset_index())
    flagged = annotated.loc[annotated["is_defective"] == 1]
    if not flagged.empty:
        preview = flagged.head(10).loc[:, ["verdict", "rules_fired", "defect_probability"]]
        _print_table(f"First {len(preview)} flagged records", preview.reset_index(names="row"))

    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        annotated.to_csv(out, index=False)
        print(f"\nannotated results -> {out}")
    return 0


def _command_serve(host: str, port: int) -> int:
    try:
        import uvicorn
    except ModuleNotFoundError:
        print("error: the API needs uvicorn. Install it with: pip install 'dqd[api]'", file=sys.stderr)
        return 2
    uvicorn.run("dqd.api:app", host=host, port=port, log_level="info")
    return 0


def main(argv: list[str] | None = None) -> int:
    """CLI entry point. Returns a process exit code."""
    args = build_parser().parse_args(argv)

    try:
        settings = load_settings(args.config)
        if args.command == "profile":
            return _command_profile(settings)
        if args.command == "inject":
            return _command_inject(settings, args.out, args.rate, args.seed)
        if args.command == "train":
            return _command_train(settings, args.out)
        if args.command == "evaluate":
            return _command_evaluate(settings)
        if args.command == "report":
            return _command_report(settings, args.no_figures)
        if args.command == "scan":
            return _command_scan(settings, args.input, args.model, args.out, args.threshold)
        if args.command == "serve":
            return _command_serve(args.host, args.port)
    except (FileNotFoundError, ValueError, KeyError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2

    print(f"error: unknown command {args.command!r}", file=sys.stderr)  # pragma: no cover
    return 2  # pragma: no cover


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())

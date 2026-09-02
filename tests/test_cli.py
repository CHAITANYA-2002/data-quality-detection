"""Every documented command must run and exit 0 - or fail with a readable message."""

from __future__ import annotations

import pandas as pd
import pytest
import yaml

from dqd.cli import build_parser, main


@pytest.fixture(scope="module")
def config_file(tmp_path_factory) -> str:
    """A fast config pointed at a temporary artifacts directory."""
    directory = tmp_path_factory.mktemp("cli")
    payload = {
        "corruption": {"rate": 0.2, "seed": 11, "replicas": 1},
        "split": {"test_size": 0.3, "val_size": 0.2, "seed": 3},
        "model": {"name": "logistic_regression", "seed": 0, "compare_with": []},
        "paths": {
            "data": "data/raw/housing.csv",
            "artifacts": str(directory / "artifacts"),
            "images": str(directory / "images"),
        },
    }
    path = directory / "config.yaml"
    path.write_text(yaml.safe_dump(payload), encoding="utf-8")
    return str(path)


def test_parser_exposes_every_documented_command():
    parser = build_parser()
    actions = [action for action in parser._actions if action.dest == "command"]
    assert set(actions[0].choices) == {
        "profile", "inject", "train", "evaluate", "report", "scan", "serve"
    }


def test_profile_runs(config_file, capsys):
    assert main(["-c", config_file, "profile"]) == 0
    output = capsys.readouterr().out
    assert "Contract violations in the reference data" in output
    assert "0 of 545 reference rows violate the contract." in output


def test_inject_writes_data_and_a_defect_log(config_file, tmp_path, capsys):
    assert main(["-c", config_file, "inject", "-o", str(tmp_path), "--rate", "0.1", "--seed", "3"]) == 0
    corrupted = pd.read_csv(tmp_path / "corrupted.csv")
    log = pd.read_csv(tmp_path / "defect_log.csv")
    assert len(corrupted) == 545
    assert not log.empty
    assert set(log["family"]) <= {"hard", "soft"}
    assert "Injected defects" in capsys.readouterr().out


def test_train_persists_a_model(config_file, tmp_path, capsys):
    assert main(["-c", config_file, "train", "-o", str(tmp_path)]) == 0
    assert (tmp_path / "model.joblib").exists()
    assert "threshold:" in capsys.readouterr().out


def test_evaluate_prints_every_table(config_file, capsys):
    assert main(["-c", config_file, "evaluate"]) == 0
    output = capsys.readouterr().out
    for heading in ("Splits", "Strategy comparison", "Recall by defect family", "Confusion matrix"):
        assert heading in output


def test_report_writes_artifacts_without_figures(config_file, capsys):
    assert main(["-c", config_file, "report", "--no-figures"]) == 0
    output = capsys.readouterr().out
    assert "summary.json" in output
    assert "Figures" not in output


def test_scan_flags_a_corrupted_file(config_file, tmp_path, clean_frame, capsys):
    artifacts = tmp_path / "model"
    assert main(["-c", config_file, "train", "-o", str(artifacts)]) == 0

    dirty = clean_frame.head(20).astype(object).copy()
    dirty.at[0, "price"] = "unknown"
    dirty.at[1, "mainroad"] = "maybe"
    source = tmp_path / "dirty.csv"
    dirty.to_csv(source, index=False)

    out = tmp_path / "scanned.csv"
    code = main(["-c", config_file, "scan", str(source), "-m", str(artifacts), "-o", str(out)])
    assert code == 0

    scanned = pd.read_csv(out)
    assert scanned.loc[0, "verdict"] == "rule_violation"
    assert scanned.loc[1, "verdict"] == "rule_violation"
    assert "Verdicts" in capsys.readouterr().out


def test_scan_rejects_a_file_missing_contract_columns(config_file, tmp_path, clean_frame, capsys):
    artifacts = tmp_path / "model2"
    main(["-c", config_file, "train", "-o", str(artifacts)])
    source = tmp_path / "partial.csv"
    clean_frame.head(5).drop(columns=["price"]).to_csv(source, index=False)

    assert main(["-c", config_file, "scan", str(source), "-m", str(artifacts)]) == 2
    assert "missing contract columns" in capsys.readouterr().err


def test_missing_config_exits_with_code_two(tmp_path, capsys):
    assert main(["-c", str(tmp_path / "absent.yaml"), "profile"]) == 2
    assert "error:" in capsys.readouterr().err


def test_scan_without_a_trained_model_exits_with_code_two(config_file, tmp_path, capsys):
    source = tmp_path / "any.csv"
    pd.DataFrame({"price": [1]}).to_csv(source, index=False)
    assert main(["-c", config_file, "scan", str(source), "-m", str(tmp_path / "nothing")]) == 2
    assert "error:" in capsys.readouterr().err

"""CLI: run, check and config on synthetic recordings only, plus the no-row-leak and static guards."""

from __future__ import annotations

import gzip
import json
import re
import sys
import zipfile
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import replay_synth  # noqa: E402
from replay import cli  # noqa: E402
from replay.config import ReplayConfig  # noqa: E402

PACKAGE = Path(__file__).resolve().parent.parent / "replay"
MODEL = {
    "format": "replay-logreg-v0",
    "name": "lite",
    "features": ["hr_mean", "rmssd", "motion_p90"],
    "lookback_s": 150,
    "scaler": {"mean": [70.0, 40.0, 0.5], "scale": [10.0, 10.0, 5.0]},
    "coef": [1.5, -1.0, -0.5],
    "intercept": -4.0,  # the same intercept as the detector tests: the stress episodes fire, the tail does not
    "threshold": 0.5,
}
CONFIG = {"rule": {"refresh_hours": 1, "learning_days": 0}, "personal": {"n_surveys": 10}}
Q_KEYS = [f"Q{number}" for number in range(1, 9)]
COOLDOWN_PAIRS = [("rule+cooldown", "rule"), ("lite+mute+persist+cooldown", "lite+mute+persist")]
FORBIDDEN_CALLS = (".head(", ".tail(", ".sample(", ".to_string(", ".describe(", "display(", "repr(")
ISO_STAMP = re.compile(r"\d{4}-\d{2}-\d{2}T")
CLOCK = re.compile(r"\d{2}:\d{2}:\d{2}")


@pytest.fixture(scope="module")
def model_file(tmp_path_factory) -> Path:
    path = tmp_path_factory.mktemp("model") / "lite.json"
    path.write_text(json.dumps(MODEL), encoding="utf-8")
    return path


@pytest.fixture(scope="module")
def config_file(tmp_path_factory) -> Path:
    path = tmp_path_factory.mktemp("config") / "config.json"
    path.write_text(json.dumps(CONFIG), encoding="utf-8")
    return path


@pytest.fixture(scope="module")
def two_persons(tmp_path_factory) -> Path:
    root = tmp_path_factory.mktemp("field")
    replay_synth.write_recording(root / "person-ZXQ", seed=1, n_days=1)
    replay_synth.write_recording(root / "person-QWV", seed=2, n_days=1)
    return root


@pytest.fixture(scope="module")
def run_outputs(tmp_path_factory, two_persons, model_file, config_file) -> dict:
    out = tmp_path_factory.mktemp("out")
    code = cli.main(["run", "--input", str(two_persons), "--model", str(model_file),
                     "--config", str(config_file), "--out", str(out)])
    raw, meta = cli.run_replay(two_persons, [model_file], ReplayConfig.load(config_file))
    return {"code": code, "out": out, "raw": raw, "meta": meta}


def test_run_writes_both_reports_and_the_raw_numbers_hold(run_outputs):
    assert run_outputs["code"] == 0
    report = json.loads((run_outputs["out"] / "replay_report.json").read_text(encoding="utf-8"))
    assert {*Q_KEYS, "meta", "pending"} <= set(report)
    markdown = (run_outputs["out"] / "replay_report.md").read_text(encoding="utf-8")
    assert sum(line.startswith("## Q") for line in markdown.splitlines()) == 8
    raw = run_outputs["raw"]
    assert raw["Q2"]["rule"]["events_post_motion"] > raw["Q2"]["lite+mute"]["events_post_motion"]
    assert raw["Q3"]["lite+mute"]["stress_detected"] >= 1
    assert raw["Q1"]["compared"] > 0
    assert raw["Q1"]["rmssd_match"] == raw["Q1"]["compared"]
    assert set(raw["Q8"]) == {"watch", "phone"}
    assert raw["Q6"]["lite+mute+persist+cooldown+personal"]["persons_tuned"] >= 1
    assert run_outputs["meta"]["n_persons"] == 2


@pytest.mark.parametrize(("with_cooldown", "without"), COOLDOWN_PAIRS)
def test_cooldown_never_adds_events(run_outputs, with_cooldown, without):
    q2 = run_outputs["raw"]["Q2"]
    for key, value in q2[without].items():
        if key.startswith("events_"):
            assert q2[with_cooldown][key] <= value, key


def test_no_row_values_or_timestamps_leave_the_tool(tmp_path, capsys, model_file, config_file):
    root = tmp_path / "field"
    truth = replay_synth.write_recording(root / "person-ZXQ", seed=5, n_days=1, sentinel=True)
    out = tmp_path / "out"
    code = cli.main(["run", "--input", str(root), "--model", str(model_file),
                     "--config", str(config_file), "--out", str(out)])
    captured = capsys.readouterr()
    assert code == 0
    report_text = (out / "replay_report.json").read_text(encoding="utf-8")
    markdown = (out / "replay_report.md").read_text(encoding="utf-8")
    for text in (report_text, markdown, captured.out, captured.err):
        assert not ISO_STAMP.search(text)
        assert not CLOCK.search(text)
        for forbidden in ("person-ZXQ", "4.56789", "0.0123457", "61.23", "SENTINEL"):
            assert forbidden not in text
    for value in truth.surveys["arousal"].dropna().unique():
        assert f'"arousal": {value}' not in report_text
    _assert_short_lists(json.loads(report_text))


def _assert_short_lists(node) -> None:
    """Every list in the report holds at most 20 items, at any depth."""
    if isinstance(node, dict):
        for value in node.values():
            _assert_short_lists(value)
    elif isinstance(node, list):
        assert len(node) <= 20
        for item in node:
            _assert_short_lists(item)


def test_replay_code_has_no_row_display_calls():
    for path in sorted(PACKAGE.glob("*.py")):
        text = path.read_text(encoding="utf-8")
        for call in FORBIDDEN_CALLS:
            assert call not in text, f"{path.name} contains {call}"


def test_only_the_cli_prints():
    for path in sorted(PACKAGE.glob("*.py")):
        if path.name != "cli.py":
            assert "print(" not in path.read_text(encoding="utf-8"), path.name


def test_config_prints_the_default_settings(capsys):
    assert cli.main(["config"]) == 0
    assert json.loads(capsys.readouterr().out) == ReplayConfig().to_dict()


def test_check_reports_the_schema_without_values(two_persons, capsys):
    assert cli.main(["check", "--input", str(two_persons)]) == 0
    text = capsys.readouterr().out
    assert "persons: 2" in text
    ibi_line = next(line for line in text.splitlines() if line.startswith("ibi:"))
    assert "ok 2" in ibi_line
    assert "person-" not in text


def test_check_names_a_missing_column_and_its_status(tmp_path, capsys):
    folder = tmp_path / "field" / "person-QWV"
    replay_synth.write_recording(folder, seed=6, n_days=1, extended=False)
    ibi_path = next(folder.glob("thelpy-sensor-ibi-*.csv"))
    pd.read_csv(ibi_path, dtype=str).drop(columns=["status"]).to_csv(ibi_path, index=False)
    assert cli.main(["check", "--input", str(tmp_path / "field")]) == 0
    text = capsys.readouterr().out
    ibi_line = next(line for line in text.splitlines() if line.startswith("ibi:"))
    assert "missing_columns 1" in ibi_line
    assert "missing status" in ibi_line


def test_unparseable_cell_exits_2_without_its_value(tmp_path, capsys):
    folder = tmp_path / "field" / "person-QWV"
    replay_synth.write_recording(folder, seed=7, n_days=1, extended=False)
    eda_path = next(folder.glob("thelpy-sensor-eda-*.csv"))
    frame = pd.read_csv(eda_path, dtype=str)
    frame.loc[3, "value"] = "cell-7319-x"
    frame.to_csv(eda_path, index=False)
    assert cli.main(["check", "--input", str(tmp_path / "field")]) == 2
    captured = capsys.readouterr()
    assert "error:" in captured.err
    assert "cell-7319-x" not in captured.out + captured.err


def test_unknown_config_key_exits_2(tmp_path, two_persons, capsys):
    config = tmp_path / "bad.json"
    config.write_text(json.dumps({"no_such_section": {}}), encoding="utf-8")
    assert cli.main(["run", "--input", str(two_persons), "--config", str(config),
                     "--out", str(tmp_path / "out")]) == 2
    assert "no_such_section" in capsys.readouterr().err


def test_an_absurd_timestamp_exits_2_without_its_value(tmp_path, capsys):
    folder = tmp_path / "field" / "person-QWV"
    replay_synth.write_recording(folder, seed=8, n_days=1, extended=False)
    ibi_path = next(folder.glob("thelpy-sensor-ibi-*.csv"))
    lines = ibi_path.read_text(encoding="utf-8").splitlines()
    first = lines[1].split(",")
    first[0] = "9999-12-31T23:59:59.999Z"
    lines[1] = ",".join(first)
    ibi_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    assert cli.main(["check", "--input", str(tmp_path / "field")]) == 2
    captured = capsys.readouterr()
    assert "error:" in captured.err
    assert "9999" not in captured.out + captured.err


def test_an_absurd_epoch_ms_in_a_raw_file_exits_2_without_its_value(tmp_path, capsys):
    root = tmp_path / "field"
    replay_synth.write_zip_export(root / "person-ZXQ", seed=9, n_exports=1, minutes_raw=3)
    zip_path = next((root / "person-ZXQ").glob("thelpy-arousal-*.zip"))
    with zipfile.ZipFile(zip_path) as archive:
        members = {name: archive.read(name) for name in archive.namelist()}
    raw_name = sorted(name for name in members if name.startswith("raw/"))[0]
    row = "bat,123456789012345678,50,0\n"
    members[raw_name] = gzip.compress(gzip.decompress(members[raw_name]) + row.encode(), mtime=0)
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, data in members.items():
            archive.writestr(name, data)
    assert cli.main(["check", "--input", str(root), "--battery"]) == 2
    captured = capsys.readouterr()
    assert "error:" in captured.err
    assert "123456789012345678" not in captured.out + captured.err


def test_a_headerless_file_shows_no_cell_value(tmp_path, capsys):
    folder = tmp_path / "field" / "person-QWV"
    replay_synth.write_recording(folder, seed=10, n_days=1, extended=False)
    eda_path = next(folder.glob("thelpy-sensor-eda-*.csv"))
    eda_path.write_text("2026-12-01T06:30:00.000Z,4711.25\n2026-12-01T06:30:01.000Z,4712.5\n", encoding="utf-8")
    assert cli.main(["check", "--input", str(tmp_path / "field")]) == 0
    text = capsys.readouterr().out
    eda_line = next(line for line in text.splitlines() if line.startswith("eda:"))
    assert "missing ts, value" in eda_line
    assert "extra_unprintable 2" in eda_line
    assert "4711" not in text and "2026-12-01" not in text


def test_an_unexpected_failure_prints_its_type_only(monkeypatch, capsys):
    def leaking(_input_dir, _battery):
        raise ValueError("SECRET-42 quoted from a cell")

    monkeypatch.setattr(cli, "_check", leaking)
    assert cli.main(["check", "--input", "anywhere"]) == 2
    captured = capsys.readouterr()
    assert captured.err == "error: ValueError (details withheld: they may contain data)\n"
    assert captured.out == ""


def test_a_bad_model_file_exits_2_with_its_message(tmp_path, two_persons, capsys):
    model = tmp_path / "bad.json"
    model.write_text(json.dumps({**MODEL, "features": ["no_such_feature", "rmssd", "motion_p90"]}), encoding="utf-8")
    assert cli.main(["run", "--input", str(two_persons), "--model", str(model), "--out", str(tmp_path / "out")]) == 2
    assert "no_such_feature" in capsys.readouterr().err


def test_without_a_model_only_the_rule_variants_run(two_persons, tmp_path):
    out = tmp_path / "out"
    assert cli.main(["run", "--input", str(two_persons), "--out", str(out)]) == 0
    report = json.loads((out / "replay_report.json").read_text(encoding="utf-8"))
    assert {*Q_KEYS} <= set(report)
    assert all("available" in report[key] for key in Q_KEYS)
    assert report["meta"]["variants"] == ["rule", "rule+cooldown", "rule+mute+persist+cooldown"]
    assert "no model JSON given: only the app rule was replayed" in report["pending"]
    assert report["Q6"]["available"] is False

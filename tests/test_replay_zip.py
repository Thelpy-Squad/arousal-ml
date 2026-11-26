"""Zip exports: two overlapping exports of one person, the raw store, and the zip-only checks. Synthetic data only."""

from __future__ import annotations

import gzip
import json
import re
import shutil
import sys
import zipfile
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import replay_synth  # noqa: E402
from replay import cli  # noqa: E402
from replay.config import ReplayConfig  # noqa: E402
from replay.filters import app_cooldown_keep  # noqa: E402
from replay.loader import ReplayInputError, find_person_folders, load_recording  # noqa: E402
from replay.scoring import _live_counts  # noqa: E402

PERSON = "person-ZXQ"
MODEL = {
    "format": "replay-logreg-v0",
    "name": "lite",
    "features": ["hr_mean", "rmssd", "motion_p90"],
    "lookback_s": 150,
    "scaler": {"mean": [70.0, 40.0, 0.5], "scale": [10.0, 10.0, 5.0]},
    "coef": [1.5, -1.0, -0.5],
    "intercept": -4.0,
    "threshold": 0.5,
}
CONFIG = {"rule": {"refresh_hours": 1, "learning_days": 0}, "personal": {"n_surveys": 10}}
ISO_STAMP = re.compile(r"\d{4}-\d{2}-\d{2}T")
CLOCK = re.compile(r"\d{2}:\d{2}:\d{2}")
ALERT_REF = [
    pd.Timestamp("2026-12-01T09:30:00Z"),  # 10:30 local: stress episode 1
    pd.Timestamp("2026-12-01T09:50:00Z"),  # 10:50 local: stress episode 2, saved silently
    pd.Timestamp("2026-12-01T11:15:00Z"),  # 12:15 local: the tail
]


@pytest.fixture(scope="module")
def two_exports(tmp_path_factory):
    folder = tmp_path_factory.mktemp("two") / PERSON
    truth = replay_synth.write_zip_export(folder, seed=3, n_exports=2)
    return folder, truth


@pytest.fixture(scope="module")
def one_export(tmp_path_factory):
    folder = tmp_path_factory.mktemp("one") / PERSON
    replay_synth.write_zip_export(folder, seed=3, n_exports=1)
    return folder


@pytest.fixture(scope="module")
def rec(two_exports):
    return load_recording(two_exports[0])


@pytest.fixture(scope="module")
def rec_one(one_export):
    return load_recording(one_export)


@pytest.fixture(scope="module")
def config_file(tmp_path_factory) -> Path:
    path = tmp_path_factory.mktemp("config") / "config.json"
    path.write_text(json.dumps(CONFIG), encoding="utf-8")
    return path


@pytest.fixture(scope="module")
def model_file(tmp_path_factory) -> Path:
    path = tmp_path_factory.mktemp("model") / "lite.json"
    path.write_text(json.dumps(MODEL), encoding="utf-8")
    return path


def _copy_person(src: Path, tmp_path: Path) -> Path:
    """A private copy of a person folder, to be damaged by a test."""
    return Path(shutil.copytree(src, tmp_path / PERSON))


def _rewrite_zips(folder: Path, edit: Callable[[int, dict[str, bytes]], None]) -> None:
    """Rewrites each export zip of the folder; `edit(index, members)` changes its members (name -> bytes) in place."""
    for index, path in enumerate(sorted(folder.glob("thelpy-arousal-*.zip"))):
        with zipfile.ZipFile(path) as archive:
            members = {name: archive.read(name) for name in archive.namelist()}
        edit(index, members)
        with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
            for name, data in members.items():
                archive.writestr(name, data)


def _first_raw(members: dict[str, bytes]) -> str:
    return sorted(name for name in members if name.startswith("raw/"))[0]


def _stamp_ms(text: str) -> int:
    return int(pd.Timestamp(text).value // 1_000_000)


def test_the_zip_folder_is_found_as_one_person(two_exports):
    folder, _ = two_exports
    assert find_person_folders(folder.parent) == [folder]
    assert find_person_folders(folder) == [folder]


def test_two_exports_give_the_same_tables_as_one(rec, rec_one):
    pd.testing.assert_frame_equal(rec.windows, rec_one.windows)
    pd.testing.assert_frame_equal(rec.ibi, rec_one.ibi)
    pd.testing.assert_frame_equal(rec.eda, rec_one.eda)
    pd.testing.assert_frame_equal(rec.motion, rec_one.motion)
    assert rec.windows.window_start.is_unique
    assert rec.counts["zip_exports"] == 2
    assert rec_one.counts["zip_exports"] == 1


def test_surveys_and_moments_are_not_duplicated(rec, two_exports):
    _, truth = two_exports
    assert rec.surveys.id.is_unique
    assert len(rec.surveys) == len(truth.surveys) == 32
    assert rec.moments.id.is_unique
    assert len(rec.moments) == 4
    assert list(rec.moments.columns) == ["id", "started_at", "source", "status", "detector_version"]
    assert int((rec.moments.source == "WATCH").sum()) == 3


def test_the_later_export_replaces_the_edited_answer(rec):
    tail = rec.surveys[rec.surveys.trigger == "ALERT"].iloc[-1]
    assert tail.arousal == 38.0
    assert tail.updated_at > tail.answered_at


def test_ref_at_follows_the_trigger(rec):
    surveys = rec.surveys
    alerts = surveys[surveys.trigger == "ALERT"]
    assert alerts.ref_at.tolist() == ALERT_REF
    assert alerts.prompted_at.isna().tolist() == [False, True, False]  # the silent one has no notification
    manual = surveys[surveys.trigger == "MANUAL"]
    assert manual.ref_at.tolist() == [pd.Timestamp("2026-12-01T09:52:00Z")]
    assert manual.prompted_at.isna().all()
    randoms = surveys[surveys.trigger == "RANDOM"]
    assert (randoms.ref_at == randoms.prompted_at).all()
    assert ((randoms.prompted_at - randoms.scheduled_at) == pd.Timedelta(minutes=2)).all()


def test_survey_rows_without_any_time_are_counted(two_exports, tmp_path):
    folder = _copy_person(two_exports[0], tmp_path)
    lost = ",".join(["random-lost", "RANDOM", "", "", "", "", "", "40", "50"]) + "\n"

    def add_lost_row(_, members):
        members["survey_responses.csv"] = members["survey_responses.csv"] + lost.encode()

    _rewrite_zips(folder, add_lost_row)
    damaged = load_recording(folder)
    assert damaged.counts["survey_no_time"] == 1  # the row is in both exports, counted once
    assert "random-lost" not in set(damaged.surveys.id)
    assert len(damaged.surveys) == 32


def test_rows_without_an_id_count_once_across_exports(two_exports, tmp_path):
    folder = _copy_person(two_exports[0], tmp_path)
    anonymous_survey = ",".join(["", "RANDOM", "", "2026-12-01T06:00:00.000Z", "2026-12-01T06:02:00.000Z", "", "",
                                 "40", "50"]) + "\n"
    anonymous_moment = ",".join(["", "2026-12-01T06:50:00.000Z", "WATCH", "DESCRIBED", "naive-1"]) + "\n"

    def add_anonymous_rows(_, members):
        members["survey_responses.csv"] = members["survey_responses.csv"] + anonymous_survey.encode()
        members["moments.csv"] = members["moments.csv"] + anonymous_moment.encode()

    _rewrite_zips(folder, add_anonymous_rows)
    damaged = load_recording(folder)
    assert damaged.counts["empty_id_rows"] == 4  # one survey and one moment without id, in each of the two exports
    assert int(damaged.surveys["id"].isna().sum()) == 1  # kept once
    assert len(damaged.surveys) == 33
    assert len(damaged.moments) == 5


def test_battery_has_phone_and_watch(rec):
    battery = rec.battery()
    assert set(battery.device) == {"phone", "watch"}
    assert int((battery.device == "phone").sum()) == 144  # 5-minute samples, not doubled by the overlap
    assert int((battery.device == "watch").sum()) == 30  # one per raw minute
    phone = battery[battery.device == "phone"]
    assert int(phone.charging.sum()) == 6  # 13:00-13:30 local
    assert battery.ts.is_monotonic_increasing


def test_manifest_is_the_latest_export(rec):
    assert rec.manifest == {"app_version": "0.9.2", "raw_retention_days": 30, "branch_flag": True}


def test_raw_store_span_and_range_read_only_the_requested_files(rec, monkeypatch):
    raw = rec.raw
    assert raw is not None
    assert raw.span() == (pd.Timestamp("2026-12-01T06:30:00Z"), pd.Timestamp("2026-12-01T06:59:00Z"))
    opened: list[str] = []
    real_open = zipfile.ZipFile.open

    def counting_open(self, name, *args, **kwargs):
        if str(name).startswith("raw/"):
            opened.append(str(name))
        return real_open(self, name, *args, **kwargs)

    monkeypatch.setattr(zipfile.ZipFile, "open", counting_open)
    start, end = pd.Timestamp("2026-12-01T06:30:10Z"), pd.Timestamp("2026-12-01T06:30:20Z")
    frames = raw.load(["acc", "hr", "ppg", "bat"], start, end, margin_s=300)
    assert len(opened) == 6  # window starts in [06:29:10, 06:35:20): 06:30 to 06:35
    assert len(frames["acc"]) == 500  # 50 Hz over 10 s
    assert len(frames["hr"]) == 10  # 1 Hz
    assert len(frames["ppg"]) == 250  # 25 Hz
    assert len(frames["bat"]) == 0  # the watch battery is sampled at second 59
    acc = frames["acc"]
    assert list(acc.columns) == ["ts", "x", "y", "z"]
    assert str(acc.ts.dtype) == "datetime64[ns, UTC]"
    assert all(acc[col].dtype == np.float64 for col in ("x", "y", "z"))
    assert acc.ts.is_monotonic_increasing
    assert ((acc.ts >= start) & (acc.ts < end)).all()
    for frame in frames.values():
        assert not frame.duplicated().any()


def test_raw_scan_keeps_only_the_battery(rec):
    bat = rec.raw.scan("bat", chunk_files=7)
    assert list(bat.columns) == ["ts", "level", "charging"]
    assert len(bat) == 30
    assert bat.ts.is_monotonic_increasing
    assert bat.level.between(0, 100).all()


def test_an_unknown_raw_stream_is_counted_and_skipped(two_exports, tmp_path):
    folder = _copy_person(two_exports[0], tmp_path)
    ts = _stamp_ms("2026-12-01T06:30:12Z")
    extra = ",".join(["ecg", str(ts), "1.5"] + [""] * 15) + "\n"

    def add_unknown(_, members):
        name = _first_raw(members)
        members[name] = gzip.compress(gzip.decompress(members[name]) + extra.encode(), mtime=0)

    _rewrite_zips(folder, add_unknown)
    damaged = load_recording(folder)
    damaged.battery()  # the raw files are read on demand: the scan counts the unknown rows
    assert damaged.raw.counts["raw_stream_other"] == 1
    assert "ecg" not in damaged.raw.load(["acc"], pd.Timestamp("2026-12-01T06:30:00Z"),
                                         pd.Timestamp("2026-12-01T06:31:00Z"))["acc"].columns


def test_a_raw_file_in_the_older_export_fills_in_for_the_newer(two_exports, tmp_path):
    folder = _copy_person(two_exports[0], tmp_path)
    _rewrite_zips(folder, lambda index, members: members.pop(_first_raw(members)) if index == 1 else None)
    damaged = load_recording(folder)
    assert damaged.counts["raw_files_missing"] == 0
    battery = damaged.battery()
    assert len(battery[battery.device == "watch"]) == 30


def test_a_raw_file_missing_from_every_export_is_counted(two_exports, tmp_path):
    folder = _copy_person(two_exports[0], tmp_path)
    _rewrite_zips(folder, lambda _, members: members.pop(_first_raw(members)))
    damaged = load_recording(folder)
    assert damaged.counts["raw_files_missing"] == 1
    battery = damaged.battery()
    assert len(battery[battery.device == "watch"]) == 29


def test_a_corrupt_raw_file_raises_without_its_content(two_exports, tmp_path):
    folder = _copy_person(two_exports[0], tmp_path)

    def corrupt(_, members):
        members[_first_raw(members)] = b"not gzip SECRET-RAW"

    _rewrite_zips(folder, corrupt)
    damaged = load_recording(folder)  # the raw files are read on demand, not at load
    with pytest.raises(ReplayInputError) as info:
        damaged.battery()
    message = str(info.value)
    assert "1 file" in message
    assert "SECRET" not in message


def test_zip_exports_and_loose_files_cannot_be_mixed(two_exports, tmp_path):
    folder = _copy_person(two_exports[0], tmp_path)
    (folder / "thelpy-sensor-ibi-20261201T200000Z.csv").write_text("ts,ibi_ms,status\n", encoding="utf-8")
    with pytest.raises(ReplayInputError, match="cannot be mixed"):
        load_recording(folder)


def test_check_lists_the_zip_members_without_values(two_exports, capsys):
    folder, _ = two_exports
    assert cli.main(["check", "--input", str(folder.parent)]) == 0
    text = capsys.readouterr().out
    assert "persons: 1" in text
    survey_line = next(line for line in text.splitlines() if line.startswith("survey_responses:"))
    assert "ok 1" in survey_line
    assert "missing none" in survey_line
    assert any(line.startswith("sensor_windows:") for line in text.splitlines())
    assert "raw files missing 0" in text
    assert PERSON not in text


def test_q1_live_check_counts_the_watch_moments(two_exports):
    """The plain rule fires at 10:31:30, 10:51:30 and 12:16:30 (episode starts 10:30, 10:50, 12:15, local time).

    The MANUAL mark at 10:52 comes after the first episode was handled (start + 90 s + one 5-min watch send), so it
    does not block it; the second episode starts 20 min after the first kept one and is dropped by the cooldown. The
    first and the tail's alerts are kept and match their WATCH moments; the 10:50 moment has no kept alert.
    """
    folder, _ = two_exports
    raw, _ = cli.run_replay(folder.parent, [], ReplayConfig.from_dict(CONFIG))
    live = raw["Q1_live"]
    assert live is not None
    assert live["moments"] == 3
    assert live["matched"] == 2
    assert live["unmatched"] == 0
    assert raw["Q1"]["rmssd_match"] == raw["Q1"]["compared"] > 0


def _ns(text: str) -> int:
    return int(pd.Timestamp(text).value)


def _moments(rows: list[tuple[str, str]]) -> pd.DataFrame:
    """Moments as (started_at, source) rows."""
    return pd.DataFrame({
        "started_at": pd.to_datetime([row[0] for row in rows], utc=True),
        "source": [row[1] for row in rows],
    })


def test_app_cooldown_drops_an_episode_20_min_after_a_mark():
    keep = app_cooldown_keep(np.array([_ns("2026-12-01T09:20:00Z")]), np.array([_ns("2026-12-01T09:00:00Z")]))
    assert keep.tolist() == [False]


def test_a_later_mark_within_30_min_also_blocks_the_episode():
    keep = app_cooldown_keep(np.array([_ns("2026-12-01T09:00:00Z")]), np.array([_ns("2026-12-01T09:25:00Z")]))
    assert keep.tolist() == [False]


def test_a_mark_40_min_away_does_not_block_the_episode():
    keep = app_cooldown_keep(np.array([_ns("2026-12-01T09:00:00Z")]), np.array([_ns("2026-12-01T09:40:00Z")]))
    assert keep.tolist() == [True]


def test_a_kept_episode_blocks_a_later_one_only_within_30_min():
    starts = np.array([_ns("2026-12-01T09:00:00Z"), _ns("2026-12-01T09:20:00Z"), _ns("2026-12-01T09:31:00Z")])
    keep = app_cooldown_keep(starts, np.array([], dtype=np.int64))
    assert keep.tolist() == [True, False, True]  # 09:20 is blocked by the kept 09:00; 09:31 is 31 min after it


def test_live_check_applies_the_cooldown_before_matching():
    """A WATCH moment at 09:00 whose alert (09:01:30) is dropped by the earlier mark at 08:45; a WATCH moment at 10:00
    whose alert (10:01:30) is kept and matched."""
    moments = _moments([("2026-12-01T09:00:00Z", "WATCH"), ("2026-12-01T08:45:00Z", "MANUAL"),
                        ("2026-12-01T10:00:00Z", "WATCH")])
    alerts = np.array([_ns("2026-12-01T09:01:30Z"), _ns("2026-12-01T10:01:30Z")], dtype=np.int64)
    assert _live_counts(moments, alerts, ReplayConfig()) == {"moments": 2, "matched": 1, "unmatched": 0}


def test_live_check_ignores_marks_stored_after_the_episode_was_handled():
    """A mark at 09:20 is stored after the app handled the 09:00 episode (09:01:30 + one 5-min send), so it does not
    block it; a mark at 09:05 is stored before that and does."""
    alerts = np.array([_ns("2026-12-01T09:01:30Z")], dtype=np.int64)
    later = _moments([("2026-12-01T09:00:00Z", "WATCH"), ("2026-12-01T09:20:00Z", "MANUAL")])
    assert _live_counts(later, alerts, ReplayConfig())["matched"] == 1
    early = _moments([("2026-12-01T09:00:00Z", "WATCH"), ("2026-12-01T09:05:00Z", "MANUAL")])
    assert _live_counts(early, alerts, ReplayConfig())["matched"] == 0


def test_cli_run_on_a_zip_folder(two_exports, model_file, config_file, tmp_path):
    folder, _ = two_exports
    out = tmp_path / "out"
    code = cli.main(["run", "--input", str(folder.parent), "--model", str(model_file),
                     "--config", str(config_file), "--out", str(out)])
    assert code == 0
    report = json.loads((out / "replay_report.json").read_text(encoding="utf-8"))
    assert report["Q1"]["available"] is True
    assert report["Q1"]["live"]["available"] is True
    assert set(report["Q8"]["devices"]) == {"phone", "watch"}
    assert report["meta"]["n_persons"] == 1
    probe_line = "docs/2026-11-25-sensor-probe.md missing: raw stream units follow the export draft only"
    probe_missing = not (Path(cli.__file__).resolve().parent.parent / "docs" / "2026-11-25-sensor-probe.md").exists()
    assert (probe_line in report["pending"]) == probe_missing
    assert "model parity on the device (Q1)" in " ".join(report["pending"])
    assert "## Q1" in (out / "replay_report.md").read_text(encoding="utf-8")


def test_no_row_values_or_timestamps_leave_the_zip_run(tmp_path, capsys, model_file, config_file):
    root = tmp_path / "field"
    truth = replay_synth.write_zip_export(root / PERSON, seed=5, n_exports=2, sentinel=True)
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
        for forbidden in (PERSON, "4.56789", "0.0123457", "61.23", "3.14159", "SENTINEL", "random-2026"):
            assert forbidden not in text
    for value in truth.surveys["arousal"].dropna().unique():
        assert f'"arousal": {value}' not in report_text
    _assert_short_lists(json.loads(report_text))


def test_legacy_loose_recording_has_the_new_fields_empty(tmp_path):
    folder = tmp_path / "legacy" / PERSON
    replay_synth.write_recording(folder, seed=1, n_days=1)
    legacy = load_recording(folder)
    assert legacy.raw is None
    assert legacy.manifest == {}
    assert legacy.moments.empty and "started_at" in legacy.moments.columns
    assert (legacy.surveys.ref_at == legacy.surveys.prompted_at).all()  # legacy surveys: the prompt is the reference


def _assert_short_lists(node) -> None:
    """Every list in the report holds at most 20 items, at any depth."""
    if isinstance(node, dict):
        for value in node.values():
            _assert_short_lists(value)
    elif isinstance(node, list):
        assert len(node) <= 20
        for item in node:
            _assert_short_lists(item)

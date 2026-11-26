"""Replay loader, schema, config and privacy helpers. Synthetic recordings only."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import replay_synth  # noqa: E402
from replay import privacy  # noqa: E402
from replay.config import ReplayConfig, VariantCfg, default_variants  # noqa: E402
from replay.loader import ReplayInputError, find_person_folders, load_recording, load_sessions  # noqa: E402
from replay.schema import validate_header  # noqa: E402

STAMP = "20261201T200000Z"
IBI_HEADER = "ts,ibi_ms,status"
WINDOW_HEADER = "window_start,rmssd,mean_hr,eda_level,motion,valid"
ONE_MINUTE = pd.Timedelta(minutes=1)


def _put(folder: Path, name: str, lines: list[str]) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / name).write_text("\n".join(lines) + "\n", encoding="utf-8")


def _issue(rec, kind: str):
    return next(issue for issue in rec.issues if issue.kind == kind)


@pytest.fixture(scope="module")
def today(tmp_path_factory):
    folder = tmp_path_factory.mktemp("today") / "person"
    truth = replay_synth.write_recording(folder, seed=1, extended=False, with_windows=False)
    return folder, truth


@pytest.fixture(scope="module")
def extended(tmp_path_factory):
    folder = tmp_path_factory.mktemp("extended") / "person"
    truth = replay_synth.write_recording(folder, seed=2, extended=True, with_windows=False)
    return folder, truth


@pytest.fixture(scope="module")
def sentinel_folder(tmp_path_factory):
    folder = tmp_path_factory.mktemp("sentinel") / "person"
    replay_synth.write_recording(folder, seed=5, extended=True, with_windows=False, sentinel=True)
    return folder


# privacy.py

@pytest.mark.parametrize(("n", "shown"), [(0, 0), (1, "suppressed"), (9, "suppressed"), (10, 10), (11, 11)])
def test_count_k(n, shown):
    assert privacy.count_k(n) == shown


@pytest.mark.parametrize(("num", "den", "shown"), [
    (1, 9, "suppressed"), (0, 0, "suppressed"), (5, 10, 0.5), (3, 12, 0.25), (1, 20, 0.05), (0, 10, 0.0),
])
def test_ratio_k(num, den, shown):
    assert privacy.ratio_k(num, den) == shown


@pytest.mark.parametrize(("n_events", "hours", "n_steps", "shown"), [
    (0, 2.0, 9, "suppressed"),  # exposure below K steps
    (0, 2.0, 10, 0.0),
    (5, 2.0, 100, "suppressed"),  # 1..K-1 events
    (10, 2.0, 100, 5.0),
    (12, 3.0, 100, 4.0),
    (10, 0.0, 100, "suppressed"),  # no exposure time
])
def test_per_hour_k(n_events, hours, n_steps, shown):
    assert privacy.per_hour_k(n_events, hours, n_steps) == shown


@pytest.mark.parametrize(("n_events", "days", "shown"), [
    (0, 5.0, 0.0), (5, 5.0, "suppressed"), (10, 2.0, 5.0), (10, 0.0, "suppressed"), (0, 0.0, "suppressed"),
])
def test_per_day_k(n_events, days, shown):
    assert privacy.per_day_k(n_events, days) == shown


def test_stat_k_counts_only_finite_values():
    assert privacy.stat_k([1.0] * 9, "median") == "suppressed"
    assert privacy.stat_k([1.0] * 9 + [float("nan")], "mean") == "suppressed"
    values = [float(i) for i in range(10)]
    assert privacy.stat_k(values, "median") == 4.5
    assert privacy.stat_k(values + [float("nan")], "mean") == 4.5
    with pytest.raises(ValueError):
        privacy.stat_k(values, "max")


@pytest.mark.parametrize(("x", "shown"), [(1.23456, 1.2346), (float("nan"), None), (float("inf"), None)])
def test_safe_round(x, shown):
    assert privacy.safe_round(x) == shown


# config.py

def test_defaults_round_trip_through_dict():
    cfg = ReplayConfig()
    assert ReplayConfig.from_dict(cfg.to_dict()) == cfg
    assert json.loads(json.dumps(cfg.to_dict())) == cfg.to_dict()
    assert cfg.lookback_s == 150.0
    assert cfg.windows.min_accepted_ratio == 0.5


def test_partial_override_keeps_other_defaults():
    cfg = ReplayConfig.from_dict({"rule": {"k": 2.0}, "cooldown": {"daily_limit": 3}})
    assert cfg.rule.k == 2.0
    assert cfg.rule.m == 1.5
    assert cfg.cooldown.daily_limit == 3
    assert cfg.cooldown.minutes == 30.0
    assert cfg.variants is None


def test_unknown_keys_are_named_in_the_error():
    with pytest.raises(ValueError, match="kk"):
        ReplayConfig.from_dict({"rule": {"kk": 1}})
    with pytest.raises(ValueError, match="bogus"):
        ReplayConfig.from_dict({"bogus": 1})


def test_windows_source_must_be_known():
    with pytest.raises(ValueError, match="windows.source"):
        ReplayConfig.from_dict({"windows": {"source": "exprot"}})


def test_variants_from_dict():
    cfg = ReplayConfig.from_dict({"variants": [{"name": "x", "detector": "rule", "mute": True}]})
    assert cfg.variants == [VariantCfg("x", "rule", mute=True)]
    with pytest.raises(ValueError, match="name"):
        ReplayConfig.from_dict({"variants": [{"detector": "rule"}]})


def test_default_variant_names():
    assert [v.name for v in default_variants(["lite"])] == [
        "rule", "rule+cooldown", "rule+mute+persist+cooldown",
        "lite", "lite+mute", "lite+mute+persist", "lite+mute+persist+cooldown",
        "lite+mute+persist+cooldown+personal",
    ]
    assert [v.name for v in default_variants([])] == ["rule", "rule+cooldown", "rule+mute+persist+cooldown"]
    personal = default_variants(["lite"])[-1]
    assert personal.detector == "model:lite"
    assert personal.personal and personal.cooldown and personal.mute and personal.persistence


def test_load_reads_a_json_file(tmp_path):
    path = tmp_path / "cfg.json"
    path.write_text(json.dumps({"lookback_s": 120.0}), encoding="utf-8")
    assert ReplayConfig.load(path).lookback_s == 120.0


# schema.py

def test_validate_header_reports_aliases_extra_and_missing():
    info = validate_header("survey", ["ts", "source", "arousal", "valence", "comment"])
    assert info["renamed"] == {"ts": "prompted_at", "source": "trigger"}
    assert info["missing"] == []
    assert info["extra"] == ["comment"]
    info = validate_header("eda", ["ts", "val"])
    assert info["missing"] == ["value"]
    assert info["extra"] == ["val"]


def test_extra_names_are_shown_only_when_they_are_identifiers():
    header = ["ts", "ibi_ms", "status", "4711", "SENTINEL-X", "2026-12-01T06:30:00Z", "some_col"]
    info = validate_header("ibi", header)
    assert info["extra"] == ["some_col"]
    assert info["extra_unprintable"] == 3


def test_a_headerless_header_names_no_cell():
    info = validate_header("ibi", ["2026-12-01T06:30:00.000Z", "880", "0"])
    assert info["missing"] == ["ts", "ibi_ms", "status"]
    assert info["extra"] == []
    assert info["extra_unprintable"] == 3


def test_headerless_file_is_missing_columns_and_shows_no_cell(tmp_path):
    folder = tmp_path / "person"
    _put(folder, f"thelpy-sensor-ibi-{STAMP}.csv", [IBI_HEADER, "2026-12-01T06:30:00.000Z,880,0"])
    _put(folder, f"thelpy-sensor-eda-{STAMP}.csv",
         ["2026-12-01T06:30:00.000Z,4711.25", "2026-12-01T06:30:01.000Z,4712.5"])
    rec = load_recording(folder)
    issue = _issue(rec, "eda")
    assert issue.status == "missing_columns"
    assert issue.missing == ["ts", "value"]
    assert issue.extra == []
    assert issue.extra_unprintable == 2
    assert rec.eda.empty


def test_out_of_range_timestamp_raises_without_showing_it(tmp_path):
    folder = tmp_path / "person"
    _put(folder, f"thelpy-sensor-ibi-{STAMP}.csv", [IBI_HEADER, "9999-12-31T23:59:59.000Z,880,0"])
    with pytest.raises(ReplayInputError) as info:
        load_recording(folder)
    assert "ibi" in str(info.value)
    assert "9999" not in str(info.value)


# loader.py on synthetic recordings

def test_today_format_loads(today):
    folder, _ = today
    rec = load_recording(folder)
    assert rec.person == "person"
    assert rec.windows is None
    assert rec.extra == {}
    assert _issue(rec, "windows").status == "absent"
    assert _issue(rec, "ibi").status == "ok"
    assert _issue(rec, "hr").status == "absent"
    assert set(rec.surveys.columns) == {"prompted_at", "answered_at", "trigger", "arousal", "valence", "ref_at"}
    assert rec.surveys.empty
    ibi = rec.ibi
    assert ibi.ibi_ms.dtype == np.int64
    assert ibi.status.dtype == np.int64
    assert str(ibi.ts.dt.tz) == "UTC"
    assert ibi.ts.is_monotonic_increasing
    assert 40_000 < len(ibi) < 60_000  # about 1.15 beats per second over 12 h
    assert 0.01 < (ibi.status == -1).mean() < 0.03
    assert len(rec.eda) == len(rec.motion) == 43_200
    assert rec.eda.value.dtype == np.float64
    assert rec.eda.ts.is_monotonic_increasing
    assert rec.motion.ts.is_monotonic_increasing
    assert len(rec.sessions) == 4
    assert rec.counts["ibi"] == len(ibi)
    assert rec.counts["sessions"] == 4
    assert rec.counts["sessions_dropped"] == 0
    assert rec.counts["windows"] == 0


def test_extended_format_loads(extended):
    folder, truth = extended
    rec = load_recording(folder)
    assert set(rec.extra) == {"hr", "battery"}
    assert _issue(rec, "acc").status == "absent"
    assert _issue(rec, "survey").status == "ok"
    assert _issue(rec, "survey").extra == ["comment"]
    assert list(rec.extra["hr"].columns) == ["ts", "bpm", "status"]
    assert len(rec.extra["hr"]) == 43_200
    battery = rec.extra["battery"]
    assert set(battery.device) == {"watch", "phone"}
    assert battery.charging.dtype == bool
    assert int(battery.charging.sum()) == 6  # the phone, 13:00-13:30, one sample per 5 min
    assert battery.level.between(0, 100).all()
    assert rec.counts["survey"] == len(truth.surveys) == 31
    assert rec.counts["survey_trigger_other"] == 0


def test_surveys_match_ground_truth(extended):
    folder, truth = extended
    surveys = load_recording(folder).surveys
    assert surveys.prompted_at.tolist() == truth.surveys.prompted_at.tolist()
    assert surveys.trigger.tolist() == truth.surveys.trigger.tolist()
    assert np.allclose(surveys.arousal, truth.surveys.arousal, equal_nan=True)
    assert np.allclose(surveys.valence, truth.surveys.valence, equal_nan=True)
    assert surveys.answered_at.isna().tolist() == truth.surveys.answered_at.isna().tolist()
    answered_after = (surveys.answered_at - surveys.prompted_at).dropna()
    assert answered_after.between(pd.Timedelta(seconds=30), pd.Timedelta(seconds=120)).all()
    assert int((surveys.arousal == 50).sum()) == 3
    assert int(surveys.arousal.isna().sum()) == 2  # unanswered, both RANDOM
    assert surveys.answered_at[surveys.arousal.isna()].isna().all()
    high_random = (surveys.trigger == "RANDOM") & (surveys.arousal > 50)
    assert int(high_random.sum()) == 2  # the RANDOM surveys at 10:30 and 10:55, inside the stress episodes
    assert surveys.arousal[surveys.trigger == "ALERT"].tolist() == [85.0, 35.0]
    assert surveys.arousal[surveys.trigger == "MANUAL"].tolist() == [80.0]


def test_notes_and_comments_are_never_loaded(extended):
    folder, _ = extended
    rec = load_recording(folder)
    frames = [rec.ibi, rec.eda, rec.motion, rec.surveys, rec.sessions, *rec.extra.values()]
    for frame in frames:
        for col in frame.columns:
            assert not frame[col].astype(str).str.contains("SENTINEL").any()
    assert "comment" not in rec.surveys.columns
    assert list(rec.sessions.columns) == ["start", "end", "type"]


def test_sentinel_values_are_written(sentinel_folder):
    rec = load_recording(sentinel_folder)
    assert (rec.eda.value == 4.56789).all()
    assert int((rec.motion.variance == 0.0123457).sum()) == 43_200 - 900  # everything but the exercise
    assert (rec.surveys.valence.dropna() == 61.23).all()


def test_generator_scenario_levels(today):
    folder, truth = today
    rec = load_recording(folder)
    ibi = rec.ibi[(rec.ibi.status == 0) & rec.ibi.ibi_ms.between(300, 2000)]

    def beats(span):
        sel = ibi[(ibi.ts >= span[0]) & (ibi.ts < span[1])]
        return sel.ibi_ms.to_numpy(dtype=float)

    def motion(span):
        sel = rec.motion[(rec.motion.ts >= span[0]) & (rec.motion.ts < span[1])]
        return sel.variance.to_numpy(dtype=float)

    def rmssd(ibi_ms):
        return float(np.sqrt(np.mean(np.diff(ibi_ms) ** 2)))

    assert len(truth.stress) == 2
    assert len(truth.exercise) == 1
    assert len(truth.tail) == 1
    assert len(truth.rest_sessions) == 1
    for span in truth.stress:
        assert 85 < 60000 / beats(span).mean() < 100
        assert 12 < rmssd(beats(span)) < 25
    exercise = truth.exercise[0]
    assert 60000 / beats(exercise).mean() > 120
    assert motion(exercise).min() > 10
    tail_start, tail_end = truth.tail[0]
    assert 60000 / beats((tail_start, tail_start + pd.Timedelta(minutes=2))).mean() > 110
    assert 60000 / beats((tail_end - pd.Timedelta(minutes=2), tail_end)).mean() < 90
    assert motion(truth.tail[0]).max() < 1
    rest = truth.rest_sessions[0]
    assert 60 < 60000 / beats(rest).mean() < 75
    assert 30 < rmssd(beats(rest)) < 55
    assert motion(rest).max() < 1


def test_windows_export_matches_app_rule_when_available(tmp_path):
    pytest.importorskip("replay.app_rule")
    folder = tmp_path / "person"
    truth = replay_synth.write_recording(folder, seed=4, extended=False, with_windows=True)
    win = load_recording(folder).windows
    assert win is not None
    assert win.valid.dtype == bool
    rest_lo, rest_hi = truth.rest_sessions[0]
    rest = win[(win.window_start >= rest_lo) & (win.window_start + ONE_MINUTE <= rest_hi)]
    assert len(rest) > 0
    assert rest.valid.all()
    assert rest.motion.max() <= 10
    ex_lo, ex_hi = truth.exercise[0]
    exercise = win[(win.window_start >= ex_lo) & (win.window_start + ONE_MINUTE <= ex_hi)]
    assert len(exercise) > 0
    assert (exercise.motion > 10).all()
    assert not exercise.valid.any()


def test_survey_aliases_and_trigger_normalisation(tmp_path):
    folder = tmp_path / "person"
    _put(folder, f"thelpy-sensor-ibi-{STAMP}.csv", [IBI_HEADER, "2026-12-01T06:30:00.000Z,880,0"])
    _put(folder, "thelpy-sensor-survey-20261201T200000Z.csv", [
        "ts,source,arousal,valence,comment",
        "2026-12-01T10:00:00.000Z,WATCH,85,40,free text",
        "2026-12-01T11:00:00.000Z,scheduled,30,50,",
        "2026-12-01T12:00:00.000Z,SELF_TRIGGERED,,,",
        "2026-12-01T13:00:00.000Z,foo,20,60,",
    ])
    rec = load_recording(folder)
    surveys = rec.surveys
    assert surveys.trigger.tolist() == ["ALERT", "RANDOM", "MANUAL", "OTHER"]
    assert rec.counts["survey_trigger_other"] == 1
    assert surveys.arousal.isna().tolist() == [False, False, True, False]
    assert surveys.answered_at.isna().tolist() == [False, False, True, False]
    answered = surveys[surveys.answered_at.notna()]
    assert (answered.answered_at == answered.prompted_at).all()  # no answered_at column: the prompt time
    survey_issue = _issue(rec, "survey")
    assert survey_issue.status == "ok"
    assert survey_issue.missing == []
    assert survey_issue.extra == ["comment"]


def test_missing_columns_mark_the_kind_absent(tmp_path):
    folder = tmp_path / "person"
    _put(folder, f"thelpy-sensor-ibi-{STAMP}.csv", [IBI_HEADER, "2026-12-01T06:30:00.000Z,880,0"])
    _put(folder, f"thelpy-sensor-eda-{STAMP}.csv", ["ts,val", "2026-12-01T06:30:00.000Z,2.0"])
    rec = load_recording(folder)
    eda_issue = _issue(rec, "eda")
    assert eda_issue.status == "missing_columns"
    assert eda_issue.missing == ["value"]
    assert eda_issue.extra == ["val"]
    assert rec.eda.empty
    assert set(rec.eda.columns) == {"ts", "value"}
    assert rec.counts["eda"] == 0


def test_unparseable_cells_raise_without_showing_them(tmp_path):
    folder = tmp_path / "person"
    _put(folder, f"thelpy-sensor-ibi-{STAMP}.csv", [IBI_HEADER, "2026-12-01T06:30:00.000Z,880,0"])
    _put(folder, f"thelpy-sensor-eda-{STAMP}.csv", ["ts,value", "2026-12-01T06:30:00.000Z,SECRET-42"])
    with pytest.raises(ReplayInputError) as info:
        load_recording(folder)
    message = str(info.value)
    assert "eda" in message and "value" in message and "1" in message
    assert "SECRET" not in message


def test_unparseable_timestamp_raises_without_showing_it(tmp_path):
    folder = tmp_path / "person"
    _put(folder, f"thelpy-sensor-ibi-{STAMP}.csv", [IBI_HEADER, "not-a-time-SECRET,880,0"])
    with pytest.raises(ReplayInputError) as info:
        load_recording(folder)
    message = str(info.value)
    assert "ibi" in message and "ts" in message
    assert "SECRET" not in message


def test_bool_cell_that_is_not_true_or_false_raises(tmp_path):
    folder = tmp_path / "person"
    _put(folder, "thelpy-sensor-windows-20261201T100000Z.csv", [
        WINDOW_HEADER,
        "2026-12-01T09:00:00.000Z,40.1,68.2,2.0,0.02,maybe-SECRET",
    ])
    with pytest.raises(ReplayInputError) as info:
        load_recording(folder)
    assert "windows" in str(info.value) and "valid" in str(info.value)
    assert "SECRET" not in str(info.value)


def test_ibi_or_windows_is_required(tmp_path):
    folder = tmp_path / "person"
    _put(folder, f"thelpy-sensor-eda-{STAMP}.csv", ["ts,value", "2026-12-01T06:30:00.000Z,2.0"])
    with pytest.raises(ReplayInputError, match="ibi"):
        load_recording(folder)


def test_overlapping_ibi_exports_keep_same_timestamp_beats(tmp_path):
    folder = tmp_path / "person"
    _put(folder, "thelpy-sensor-ibi-20261201T100000Z.csv", [
        IBI_HEADER,
        "2026-12-01T06:00:00.000Z,800,0",
        "2026-12-01T06:00:01.000Z,810,0",
        "2026-12-01T06:00:02.000Z,820,0",
        "2026-12-01T06:00:02.000Z,821,0",
        "2026-12-01T06:00:03.000Z,830,0",
    ])
    _put(folder, "thelpy-sensor-ibi-20261201T120000Z.csv", [
        IBI_HEADER,
        "2026-12-01T06:00:02.000Z,822,0",
        "2026-12-01T06:00:02.000Z,823,0",
        "2026-12-01T06:00:03.000Z,831,0",
        "2026-12-01T06:00:04.000Z,840,0",
    ])
    rec = load_recording(folder)
    assert rec.ibi.ibi_ms.tolist() == [800, 810, 822, 823, 831, 840]
    assert _issue(rec, "ibi").file_count == 2


def test_overlapping_window_exports_and_bool_parsing(tmp_path):
    folder = tmp_path / "person"
    _put(folder, "thelpy-sensor-windows-20261201T100000Z.csv", [
        WINDOW_HEADER,
        "2026-12-01T09:00:00.000Z,40.1,68.2,2.0,0.02,true",
        "2026-12-01T09:00:30.000Z,41.0,67.9,2.1,0.03,True",
        "2026-12-01T09:01:00.000Z,39.0,69.0,,0.02,false",
    ])
    _put(folder, "thelpy-sensor-windows-20261201T120000Z.csv", [
        WINDOW_HEADER,
        "2026-12-01T09:01:00.000Z,35.0,70.0,2.2,0.5,TRUE",
        "2026-12-01T09:01:30.000Z,36.0,71.0,,,false",
    ])
    rec = load_recording(folder)
    win = rec.windows
    assert win is not None
    assert win.window_start.tolist() == [
        pd.Timestamp("2026-12-01T09:00:00Z"), pd.Timestamp("2026-12-01T09:00:30Z"),
        pd.Timestamp("2026-12-01T09:01:00Z"), pd.Timestamp("2026-12-01T09:01:30Z"),
    ]
    assert win.valid.tolist() == [True, True, True, False]
    assert win.rmssd.tolist()[2] == 35.0  # the later export replaces the earlier 09:01:00 window
    assert np.isnan(win.eda_level.tolist()[3])
    assert np.isnan(win.motion.tolist()[3])
    assert rec.ibi.empty  # windows alone are enough
    assert rec.counts["windows"] == 4


def test_sessions_parse_offsets_and_drop_bad_rows(tmp_path):
    _put(tmp_path, "sessions.csv", [
        "start,end,type,note",
        "2026-12-01T09:30:00+01:00,2026-12-01T09:45:00+01:00,REST,a",
        "2026-12-01T10:30:00Z,2026-12-01T10:38:00Z,Stress,b",
        "2026-12-01T12:00:00+01:00,2026-12-01T11:00:00+01:00,exercise,c",
        "2026-12-01T13:00:00Z,2026-12-01T13:00:00Z,rest,d",
        "2026-12-01T14:00:00Z,2026-12-01T14:10:00Z,walk,e",
    ])
    sessions, dropped = load_sessions(tmp_path / "sessions.csv")
    assert dropped == 2
    assert sessions.type.tolist() == ["rest", "stress", "other"]
    assert sessions.start.tolist()[0] == pd.Timestamp("2026-12-01T08:30:00Z")
    assert str(sessions.start.dt.tz) == "UTC"
    assert list(sessions.columns) == ["start", "end", "type"]


def test_find_person_folders_both_layouts(tmp_path):
    single = tmp_path / "single"
    _put(single, f"thelpy-sensor-ibi-{STAMP}.csv", [IBI_HEADER])
    assert find_person_folders(single) == [single]
    study = tmp_path / "study"
    _put(study / "b", f"thelpy-sensor-eda-{STAMP}.csv", ["ts,value"])
    _put(study / "a", f"thelpy-sensor-eda-{STAMP}.csv", ["ts,value"])
    (study / "c").mkdir()  # no export files: not a person
    assert find_person_folders(study) == [study / "a", study / "b"]
    empty_root = tmp_path / "empty"
    empty_root.mkdir()
    assert find_person_folders(empty_root) == []
    with pytest.raises(ReplayInputError):
        find_person_folders(tmp_path / "missing")

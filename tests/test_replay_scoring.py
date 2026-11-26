"""Replay scoring and report: hand-built inputs with known answers. Synthetic data only."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from replay import privacy  # noqa: E402
from replay.config import ReplayConfig  # noqa: E402
from replay.loader import Recording  # noqa: E402
from replay.report import (  # noqa: E402
    _q1_parity,
    _q7,
    _random_table,
    _Rules,
    _trigger_cells,
    build_report,
    to_markdown,
    write_report,
)
from replay.scoring import PersonInput, label_surveys, score_all, survey_counts  # noqa: E402

CFG = ReplayConfig()
VARIANTS = ["rule", "silent"]
GRID = pd.date_range("2026-12-01T07:00:00Z", periods=360, freq="30s", name="t")  # 07:00-10:00 UTC
LONG_GRID = pd.date_range("2026-12-01T07:00:00Z", periods=720, freq="30s", name="t")  # to 13:00 UTC
ISO_TIMESTAMP = re.compile(r"\d{4}-\d{2}-\d{2}T")
PERSON = "person-ZXQ"


def make_stream(index: pd.DatetimeIndex = GRID, **columns) -> pd.DataFrame:
    """A decision grid with neutral defaults (worn, no motion, no session, one local date); override any column."""
    n = len(index)
    base = {
        "rmssd": np.full(n, np.nan), "mean_hr": np.full(n, np.nan), "eda_level": np.full(n, np.nan),
        "motion": np.zeros(n), "valid": np.zeros(n, dtype=bool), "has_window": np.zeros(n, dtype=bool),
        "accepted_ratio": np.ones(n), "worn": np.ones(n, dtype=bool),
        "high_motion": np.zeros(n, dtype=bool), "post_motion": np.zeros(n, dtype=bool),
        "session": [""] * n, "session_post": [""] * n,
        "night": np.zeros(n, dtype=bool), "local_date": ["2026-12-01"] * n,
    }
    base.update(columns)
    return pd.DataFrame(base, index=index)


def flags(span, n: int = 360) -> np.ndarray:
    out = np.zeros(n, dtype=bool)
    out[list(span)] = True
    return out


def text_column(spans: dict[str, range], n: int = 360) -> list[str]:
    out = [""] * n
    for value, span in spans.items():
        for i in span:
            out[i] = value
    return out


def events_at(*stamps) -> pd.DataFrame:
    """Detector events at the given times (strings or Timestamps)."""
    return pd.DataFrame({"t": pd.to_datetime(list(stamps), utc=True), "score": 1.0})


def surveys_of(rows: list[tuple[str, str, float | None]]) -> pd.DataFrame:
    """Survey rows as (prompted_at, trigger, arousal). Arousal None is an unanswered survey."""
    prompted = pd.to_datetime([row[0] for row in rows], utc=True)
    answered = np.array([row[2] is not None for row in rows], dtype=bool)
    arousal = np.array([np.nan if row[2] is None else float(row[2]) for row in rows], dtype=float)
    return pd.DataFrame({
        "prompted_at": prompted,
        "answered_at": prompted.where(answered),
        "trigger": [row[1] for row in rows],
        "arousal": arousal,
        "valence": np.full(len(rows), 50.0),
        "ref_at": prompted,  # legacy surveys: the prompt is the reference time
    })


def sessions_of(rows: list[tuple[str, str, str]]) -> pd.DataFrame:
    return pd.DataFrame({
        "start": pd.to_datetime([row[0] for row in rows], utc=True),
        "end": pd.to_datetime([row[1] for row in rows], utc=True),
        "type": [row[2] for row in rows],
    })


def battery_of(rows: list[tuple[str, str, float, bool]]) -> pd.DataFrame:
    return pd.DataFrame({
        "ts": pd.to_datetime([row[0] for row in rows], utc=True),
        "device": [row[1] for row in rows],
        "level": [float(row[2]) for row in rows],
        "charging": [row[3] for row in rows],
    })


def windows_of(rows: list[tuple[str, float, float, bool]]) -> pd.DataFrame:
    """Windows as (window_start, rmssd, mean_hr, valid)."""
    return pd.DataFrame({
        "window_start": pd.to_datetime([row[0] for row in rows], utc=True),
        "rmssd": [row[1] for row in rows],
        "mean_hr": [row[2] for row in rows],
        "eda_level": np.nan,
        "motion": 0.0,
        "valid": [row[3] for row in rows],
    })


def make_person(stream: pd.DataFrame, events: dict[str, pd.DataFrame], surveys: pd.DataFrame | None = None,
                sessions: pd.DataFrame | None = None, battery: pd.DataFrame | None = None,
                fit_times: dict | None = None, windows_export=None, windows_recomputed=None) -> PersonInput:
    extra = {} if battery is None else {"battery": battery}
    rec = Recording(
        person=PERSON, windows=None, ibi=pd.DataFrame(), eda=pd.DataFrame(), motion=pd.DataFrame(),
        extra=extra, surveys=surveys_of([]) if surveys is None else surveys,
        sessions=sessions_of([]) if sessions is None else sessions, issues=[], counts={},
    )
    return PersonInput(rec=rec, stream=stream, events=events, fit_times=fit_times or {},
                       windows_export=windows_export, windows_recomputed=windows_recomputed)


def meta_for(raw: dict, variants: list[str] = VARIANTS) -> dict:
    return {"n_persons": 1, "n_days": raw["n_days"], "config": CFG.to_dict(), "variants": variants,
            "models": [], "surveys": raw["surveys"], "pending": ["Model parity: PENDING (test)"]}


def exposure_stream() -> pd.DataFrame:
    """High motion 100-109, post motion 110-119, exercise 300-309 with its post window 310-319, not worn 340-349."""
    return make_stream(
        high_motion=flags(range(100, 110)),
        post_motion=flags(range(110, 120)),
        session=text_column({"exercise": range(300, 310)}),
        session_post=text_column({"exercise": range(310, 320)}),
        worn=~flags(range(340, 350)),
    )


def random_survey_raw(n_high: int, n_low: int) -> tuple[dict, dict]:
    """RANDOM surveys: n_high high-arousal ones with an event at their prompt, n_low low ones without one."""
    base = pd.Timestamp("2026-12-01T08:00:00Z")
    high_times = [base + pd.Timedelta(minutes=20 * i) for i in range(n_high)]
    low_times = [base + pd.Timedelta(minutes=20 * i + 15) for i in range(n_low)]
    surveys = surveys_of([(t.isoformat(), "RANDOM", 80) for t in high_times]
                         + [(t.isoformat(), "RANDOM", 20) for t in low_times])
    persons = [make_person(make_stream(LONG_GRID), {"rule": events_at(*high_times), "silent": events_at()},
                           surveys=surveys)]
    raw = score_all(persons, VARIANTS, CFG)
    return raw, build_report(raw, meta_for(raw))


def test_label_surveys_drops_exact_50_and_unanswered():
    surveys = surveys_of([
        ("2026-12-01T08:00:00Z", "RANDOM", 80),
        ("2026-12-01T08:25:00Z", "RANDOM", 30),
        ("2026-12-01T08:50:00Z", "RANDOM", 50),
        ("2026-12-01T09:15:00Z", "RANDOM", None),
        ("2026-12-01T09:40:00Z", "ALERT", 85),
        ("2026-12-01T10:00:00Z", "OTHER", 20),
    ])
    labelled = label_surveys(surveys)
    counts = survey_counts(labelled)
    assert counts["RANDOM"] == {"total": 4, "labelled": 2, "high": 1, "exact_50": 1, "unanswered": 1}
    assert counts["ALERT"] == {"total": 1, "labelled": 1, "high": 1, "exact_50": 0, "unanswered": 0}
    assert counts["OTHER"] == {"total": 1, "labelled": 1, "high": 0, "exact_50": 0, "unanswered": 0}
    assert counts["MANUAL"] == {"total": 0, "labelled": 0, "high": 0, "exact_50": 0, "unanswered": 0}


def test_random_confusion_and_alert_precision():
    surveys = surveys_of([
        ("2026-12-01T08:05:00Z", "RANDOM", 80),  # event at 08:00 -> tp
        ("2026-12-01T08:30:00Z", "RANDOM", 80),  # no event -> fn
        ("2026-12-01T09:05:00Z", "RANDOM", 20),  # event at 09:00 -> fp
        ("2026-12-01T09:30:00Z", "RANDOM", 10),  # no event -> tn
        ("2026-12-01T09:50:00Z", "RANDOM", 50),  # exact 50: left out
        ("2026-12-01T08:02:00Z", "ALERT", 90),   # flagged, high
        ("2026-12-01T09:02:00Z", "ALERT", 10),   # flagged, low
        ("2026-12-01T09:40:00Z", "ALERT", 20),   # not flagged
        ("2026-12-01T10:00:00Z", "MANUAL", 80),  # no event in [09:50, 10:00]
    ])
    events = {"rule": events_at("2026-12-01T08:00:00Z", "2026-12-01T09:00:00Z"), "silent": events_at()}
    raw = score_all([make_person(make_stream(), events, surveys=surveys)], VARIANTS, CFG)

    assert raw["surveys"]["by_trigger"]["RANDOM"]["exact_50"] == 1
    assert raw["surveys"]["by_trigger"]["ALERT"]["high"] == 1
    rule = raw["Q5"]["rule"]
    assert (rule["random_tp"], rule["random_fn"], rule["random_fp"], rule["random_tn"]) == (1, 1, 1, 1)
    assert rule["alert_flagged"] == 2
    assert rule["alert_flagged_high"] == 1
    assert rule["manual_flagged_high"] == 0
    silent = raw["Q5"]["silent"]
    assert (silent["random_tp"], silent["random_fn"], silent["random_fp"], silent["random_tn"]) == (0, 2, 0, 2)


@pytest.mark.parametrize(("offset_s", "flagged"), [(-600, 1), (-630, 0), (0, 1), (180, 1), (181, 0)])
def test_hit_window_edges(offset_s, flagged):
    prompted = pd.Timestamp("2026-12-01T08:30:00Z")
    surveys = surveys_of([(prompted.isoformat(), "MANUAL", 80)])
    events = {"rule": events_at(prompted + pd.Timedelta(seconds=offset_s)), "silent": events_at()}
    raw = score_all([make_person(make_stream(), events, surveys=surveys)], VARIANTS, CFG)
    assert raw["Q5"]["rule"]["manual_flagged_high"] == flagged


def test_exposure_hours_and_event_attribution():
    sessions = sessions_of([("2026-12-01T09:30:00Z", "2026-12-01T09:35:00Z", "exercise")])
    events = {
        "rule": events_at(*(GRID[i] for i in (50, 105, 115, 150, 305, 315, 345))),
        "silent": events_at(),
    }
    raw = score_all([make_person(exposure_stream(), events, sessions=sessions)], VARIANTS, CFG)

    assert raw["exposure"] == {"steps_high_motion": 10, "steps_post_motion": 10, "steps_rest": 310,
                               "steps_with_motion": 0}
    assert raw["n_days"] == 1
    assert raw["sessions"]["n_exercise"] == 1
    rule = raw["Q2"]["rule"]
    assert rule["events_high_motion"] == 1  # step 105
    assert rule["events_post_motion"] == 1  # step 115
    assert rule["events_rest"] == 2  # steps 50 and 150; 305 and 315 are exercise, 345 is not worn
    assert rule["exercise_with_event"] == 1
    assert rule["exercise_events_during"] == 1  # 305 is 09:32:30, inside 09:30-09:35
    assert rule["exercise_events_post"] == 1  # 315 is 09:37:30, inside the 10 min after
    assert raw["Q2"]["silent"]["events_rest"] == 0

    report = build_report(raw, meta_for(raw))
    assert report["Q4"]["rest_hours"] == 2.6  # 310 steps
    assert report["Q2"]["hours"]["high_motion"] == 0.1  # 10 steps
    assert report["Q4"]["variants"]["silent"]["per_hour"] == 0.0


def test_stress_sessions_detection_and_delays():
    sessions = sessions_of([
        ("2026-12-01T08:00:00Z", "2026-12-01T08:08:00Z", "stress"),
        ("2026-12-01T09:00:00Z", "2026-12-01T09:08:00Z", "stress"),
        ("2026-12-01T09:30:00Z", "2026-12-01T09:45:00Z", "exercise"),
    ])
    surveys = surveys_of([("2026-12-01T08:04:00Z", "RANDOM", 80), ("2026-12-01T09:55:00Z", "RANDOM", 80)])
    events = {
        "rule": events_at("2026-12-01T08:03:00Z", "2026-12-01T09:15:00Z", "2026-12-01T09:40:00Z"),
        "silent": events_at(),
    }
    raw = score_all([make_person(make_stream(), events, surveys=surveys, sessions=sessions)], VARIANTS, CFG)

    assert raw["sessions"]["n_stress"] == 2
    assert raw["Q3"]["rule"]["stress_detected"] == 2
    assert raw["Q3"]["rule"]["stress_delays_min"] == [3.0, 15.0]
    assert raw["Q3"]["silent"]["stress_detected"] == 0
    assert raw["Q2"]["rule"]["exercise_with_event"] == 1
    assert (raw["Q5"]["rule"]["random_tp"], raw["Q5"]["rule"]["random_fn"]) == (1, 1)


def test_personalised_variant_scores_only_surveys_after_fit_time_plus_margin():
    # The margin is cooldown.minutes (30) + persistence.m (4) x 30 s = 32 min: the hit window must start after 09:02.
    variants = ["rule", "rule+personal"]
    alerts = ["2026-12-01T08:05:00Z", "2026-12-01T09:00:00Z", "2026-12-01T09:15:00Z"]
    events = {name: events_at(*alerts) for name in variants}
    surveys = surveys_of([
        ("2026-12-01T08:10:00Z", "RANDOM", 80),  # hit window from 08:00, before the fit: not counted
        ("2026-12-01T09:05:00Z", "RANDOM", 20),  # window from 08:55, inside the margin: not counted
        ("2026-12-01T09:12:00Z", "RANDOM", 80),  # window from 09:02, exactly at the margin: not counted
        ("2026-12-01T09:20:00Z", "RANDOM", 80),  # window from 09:10, after the margin, flagged by 09:15 -> tp
        ("2026-12-01T09:40:00Z", "RANDOM", 20),  # window from 09:30, not flagged -> tn
        ("2026-12-01T09:30:00Z", "ALERT", 90),   # window from 09:20, not flagged: all-trigger fn only
    ])
    fit = pd.Timestamp("2026-12-01T08:30:00Z")
    tuned = make_person(make_stream(), events, surveys=surveys, fit_times={"rule+personal": fit})
    too_few = make_person(make_stream(), events, surveys=surveys, fit_times={"rule+personal": None})
    raw = score_all([tuned, too_few], variants, CFG)

    for name in ("rule", "rule+personal"):
        row = raw["Q6"][name]
        assert (row["random_tp"], row["random_fn"], row["random_fp"], row["random_tn"]) == (1, 0, 0, 1)
        assert (row["all_tp"], row["all_fn"], row["all_fp"], row["all_tn"]) == (1, 1, 0, 1)
    assert raw["Q6"]["rule+personal"]["persons_tuned"] == 1
    assert raw["Q6"]["rule+personal"]["persons_too_few"] == 1
    assert "persons_tuned" not in raw["Q6"]["rule"]


def test_pulse_day_and_night_shares():
    idx = np.arange(360)
    stream = make_stream(
        night=idx < 40,
        worn=~((idx >= 100) & (idx < 110)),
        accepted_ratio=np.where(idx < 60, 0.9, 0.3),
        valid=idx < 20,
    )
    events = {"rule": events_at(), "silent": events_at()}
    raw = score_all([make_person(stream, events)], VARIANTS, CFG)
    assert raw["Q7"]["night"] == {"minutes": 20, "usable": 20, "valid": 10}
    assert raw["Q7"]["day"] == {"minutes": 155, "usable": 10, "valid": 0}


def test_battery_drain_skips_charging_and_gaps():
    battery = battery_of([
        ("2026-12-01T08:00:00Z", "phone", 80, False),
        ("2026-12-01T08:30:00Z", "phone", 79, False),
        ("2026-12-01T09:00:00Z", "phone", 78, False),
        ("2026-12-01T09:10:00Z", "phone", 78, True),   # charging: not counted, breaks the piece
        ("2026-12-01T09:20:00Z", "phone", 80, True),
        ("2026-12-01T09:30:00Z", "phone", 80, False),
        ("2026-12-01T09:50:00Z", "phone", 79, False),
        ("2026-12-01T11:30:00Z", "phone", 75, False),  # 100 min gap: new piece
        ("2026-12-01T11:45:00Z", "phone", 74, False),
        ("2026-12-01T23:00:00Z", "phone", 60, False),  # night in Warsaw
        ("2026-12-01T23:30:00Z", "phone", 59, False),
        ("2026-12-01T08:00:00Z", "watch", 100, False),
        ("2026-12-01T08:20:00Z", "watch", 98, False),
        ("2026-12-01T09:00:00Z", "watch", 97, False),  # 40 min gap: new piece
        ("2026-12-01T09:20:00Z", "watch", 96, False),
    ])
    events = {"rule": events_at(), "silent": events_at()}
    raw = score_all([make_person(make_stream(), events, battery=battery)], VARIANTS, CFG)

    phone = raw["Q8"]["phone"]
    assert phone["day_hours"] == pytest.approx(19 / 12)  # 1 h + 1/3 h + 1/4 h
    assert phone["day_drop"] == pytest.approx(4.0)
    assert phone["day_samples"] == 7
    assert phone["night_hours"] == pytest.approx(0.5)
    assert phone["night_drop"] == pytest.approx(1.0)
    assert phone["night_samples"] == 2
    watch = raw["Q8"]["watch"]
    assert watch["day_hours"] == pytest.approx(2 / 3)
    assert watch["day_drop"] == pytest.approx(3.0)
    assert watch["day_samples"] == 4


def test_window_parity_counts_matches_and_one_sided_windows():
    export = windows_of([
        ("2026-12-01T08:00:00Z", 40.0, 70.0, True),
        ("2026-12-01T08:01:00Z", 35.0, 72.0, True),
        ("2026-12-01T08:02:00Z", np.nan, 75.0, False),
        ("2026-12-01T08:04:00Z", 30.0, 80.0, True),
    ])
    recomputed = windows_of([
        ("2026-12-01T08:00:00Z", 40.0, 70.0, True),
        ("2026-12-01T08:01:00Z", 35.5, 72.0, True),
        ("2026-12-01T08:02:00Z", np.nan, 75.004, False),
        ("2026-12-01T08:05:00Z", 31.0, 81.0, True),
    ])
    events = {"rule": events_at(), "silent": events_at()}
    person = make_person(make_stream(), events, windows_export=export, windows_recomputed=recomputed)
    q1 = score_all([person], VARIANTS, CFG)["Q1"]
    assert q1 == {"compared": 3, "rmssd_match": 2, "hr_match": 3, "valid_match": 3,
                  "export_only": 1, "recompute_only": 1}


def test_small_counts_are_suppressed_and_zeros_shown():
    surveys = surveys_of([("2026-12-01T08:05:00Z", "RANDOM", 80), ("2026-12-01T08:30:00Z", "RANDOM", 20)])
    events = {"rule": events_at(*(GRID[i] for i in (50, 105, 120, 150))), "silent": events_at()}  # 120 = 08:00
    sessions = sessions_of([("2026-12-01T09:30:00Z", "2026-12-01T09:35:00Z", "exercise")])
    raw = score_all([make_person(exposure_stream(), events, surveys=surveys, sessions=sessions)], VARIANTS, CFG)
    report = build_report(raw, meta_for(raw))

    rule = report["Q2"]["variants"]["rule"]
    assert rule["events_high_motion"] == privacy.SUPPRESSED
    assert rule["events_rest"] == privacy.SUPPRESSED
    assert rule["per_hour_rest"] == privacy.SUPPRESSED
    silent = report["Q2"]["variants"]["silent"]
    assert silent["events_high_motion"] == 0
    assert silent["per_hour_rest"] == 0.0
    q5 = report["Q5"]["variants"]["rule"]
    assert q5["random_tp"] == privacy.SUPPRESSED
    assert q5["random_tn"] == privacy.SUPPRESSED
    assert q5["random_fp"] == 0
    assert q5["random_miss_rate"] == privacy.SUPPRESSED


def test_q2_warns_when_too_few_steps_have_a_motion_value():
    events = {"rule": events_at(), "silent": events_at()}
    without = exposure_stream()
    without.attrs["motion_steps"] = 3
    raw = score_all([make_person(without, events)], VARIANTS, CFG)
    report = build_report(raw, meta_for(raw))
    assert "motion_note" in report["Q2"]
    assert "Warning: fewer than 10 worn steps have a motion value" in to_markdown(report)
    with_motion = exposure_stream()
    with_motion.attrs["motion_steps"] = 200
    raw = score_all([make_person(with_motion, events)], VARIANTS, CFG)
    assert "motion_note" not in build_report(raw, meta_for(raw))["Q2"]


def test_counts_at_k_show_their_values_and_match_raw():
    raw, report = random_survey_raw(n_high=12, n_low=12)
    rule = report["Q5"]["variants"]["rule"]
    assert rule["random_tp"] == 12 == raw["Q5"]["rule"]["random_tp"]
    assert rule["random_tn"] == 12
    assert rule["random_miss_rate"] == 0.0
    assert rule["random_balanced_accuracy"] == 1.0
    silent = report["Q5"]["variants"]["silent"]
    assert silent["random_fn"] == 12
    assert silent["random_miss_rate"] == 1.0
    assert silent["random_balanced_accuracy"] == 0.5


def test_balanced_accuracy_suppressed_when_one_class_is_small():
    _, report = random_survey_raw(n_high=12, n_low=5)
    rule = report["Q5"]["variants"]["rule"]
    assert rule["random_tp"] == 12
    assert rule["random_tn"] == privacy.SUPPRESSED
    assert rule["random_balanced_accuracy"] == privacy.SUPPRESSED
    assert rule["random_miss_rate"] == 0.0


def test_report_has_no_timestamp_or_person_name():
    sessions = sessions_of([("2026-12-01T09:30:00Z", "2026-12-01T09:35:00Z", "exercise")])
    surveys = surveys_of([("2026-12-01T08:05:00Z", "RANDOM", 80), ("2026-12-01T08:30:00Z", "ALERT", 90)])
    battery = battery_of([("2026-12-01T08:00:00Z", "phone", 80, False), ("2026-12-01T08:30:00Z", "phone", 79, False)])
    events = {"rule": events_at("2026-12-01T08:00:00Z"), "silent": events_at(),
              "rule+personal": events_at("2026-12-01T08:00:00Z")}
    person = make_person(exposure_stream(), events, surveys=surveys, sessions=sessions, battery=battery,
                         fit_times={"rule+personal": pd.Timestamp("2026-12-01T08:00:00Z")})
    variants = ["rule", "silent", "rule+personal"]
    raw = score_all([person], variants, CFG)
    report = build_report(raw, meta_for(raw, variants))
    text = json.dumps(report, indent=2) + "\n" + to_markdown(report)
    assert ISO_TIMESTAMP.search(text) is None
    assert PERSON not in text
    assert "## Pending inputs" in text and "Model parity: PENDING" in text


def test_missing_inputs_are_marked_not_available():
    raw = score_all([make_person(make_stream(), {"rule": events_at(), "silent": events_at()})], VARIANTS, CFG)
    report = build_report(raw, meta_for(raw))
    assert report["Q1"] == {"available": False, "reason": "no exported windows to compare with"}
    assert report["Q5"] == {"available": False, "reason": "no survey export"}
    assert report["Q8"] == {"available": False, "reason": "no battery export"}
    assert report["Q3"]["available"] is False
    text = to_markdown(report)
    assert "not available: no survey export" in text
    assert "not available: no sessions log" in text
    for question in range(1, 9):
        assert f"## Q{question} " in text


def test_report_rules_match_privacy_at_default_k():
    rules = _Rules(privacy.K)
    for n in (0, 1, 9, 10, 57):
        assert rules.count(n) == privacy.count_k(n)
        assert rules.per_hour(n, 2.5, 100) == privacy.per_hour_k(n, 2.5, 100)
        assert rules.per_day(n, 3.0) == privacy.per_day_k(n, 3.0)
    for num, den in ((0, 20), (1, 20), (9, 20), (10, 20), (11, 20), (19, 20), (20, 20)):
        assert rules.ratio(num, den) == privacy.rate_k(num, den)
    assert rules.median([float(i) for i in range(9)]) == privacy.stat_k([float(i) for i in range(9)], "median")
    assert rules.median([float(i) for i in range(12)]) == privacy.stat_k([float(i) for i in range(12)], "median")


def test_a_rate_is_hidden_when_its_complement_is_small():
    assert privacy.rate_k(37, 40) == privacy.SUPPRESSED  # 3 left over
    assert privacy.rate_k(31, 40) == privacy.SUPPRESSED  # 9 left over
    assert privacy.rate_k(30, 40) == 0.75  # 10 left over
    assert privacy.rate_k(3, 40) == privacy.SUPPRESSED  # the count itself is small


def test_complementary_suppression_hides_the_count_behind_a_total():
    """The reviewer's case: 37 true and 3 false negatives. Q3 shows their total (40), so fn is suppressed together with
    tp, and the rates that would give either away (miss rate, recall) are suppressed too."""
    table = _random_table(_Rules(privacy.K), {
        "random_tp": 37, "random_fn": 3, "random_fp": 0, "random_tn": 0,
        "alert_flagged": 0, "alert_flagged_high": 0, "manual_flagged_high": 0,
    })
    assert table.count("random_high") == 40
    assert table.count("random_fn") == privacy.SUPPRESSED
    assert table.count("random_tp") == privacy.SUPPRESSED
    assert table.ratio("random_miss_rate") == privacy.SUPPRESSED
    assert table.ratio("random_recall") == privacy.SUPPRESSED


def test_trigger_row_protects_exact_50_against_its_total():
    """exact_50 = 3 would follow from the total (23) and the other parts; the labelled part gives way with it."""
    raw = {"surveys": {"by_trigger": {"RANDOM": {"total": 23, "labelled": 20, "exact_50": 3, "unanswered": 0,
                                                 "high": 12}}}}
    row = _trigger_cells(raw, _Rules(privacy.K))["RANDOM"]
    assert row["total"] == 23
    assert row["exact_50"] == privacy.SUPPRESSED
    assert row["labelled"] == privacy.SUPPRESSED
    assert set(row) == {"total", "labelled", "exact_50", "unanswered", "high"}


def test_pulse_share_with_a_small_usable_count_is_suppressed():
    raw = {"Q7": {"day": {"minutes": 50, "usable": 5, "valid": 40},
                  "night": {"minutes": 50, "usable": 45, "valid": 40}}}
    slices = _q7(raw, _Rules(privacy.K))["slices"]
    assert slices["day"]["usable_share"] == privacy.SUPPRESSED  # 5 of 50
    assert slices["night"]["usable_share"] == privacy.SUPPRESSED  # 45 of 50: the 5 left over are small
    assert slices["day"]["valid_share"] == 0.8
    assert slices["day"]["minutes"] == 50


def test_window_parity_hides_a_small_mismatch_count():
    raw = {"Q1": {"compared": 100, "rmssd_match": 95, "hr_match": 100, "valid_match": 100,
                  "export_only": 0, "recompute_only": 0}}
    parity = _q1_parity(raw, _Rules(privacy.K))
    assert parity["compared"] == 100
    assert parity["rmssd_match"] == privacy.SUPPRESSED  # 5 mismatches would follow from 100 - 95
    assert parity["rmssd_match_share"] == privacy.SUPPRESSED
    assert parity["hr_match"] == 100
    assert parity["hr_match_share"] == 1.0


def test_no_suppressed_cell_is_an_expression_of_the_shown_cells():
    """Random small confusion tables: no suppressed value equals a shown total minus the shown parts, nor the
    numerator implied by a shown rate and its shown denominator (round(rate * den))."""
    rng = np.random.default_rng(7)
    rules = _Rules(privacy.K)
    for _ in range(400):
        row = {f"random_{cell}": int(rng.integers(0, 30)) for cell in ("tp", "fn", "fp", "tn")}
        row.update({name: int(rng.integers(0, 30)) for name in ("alert_flagged", "alert_flagged_high",
                                                               "manual_flagged_high")})
        row["alert_flagged_high"] = min(row["alert_flagged_high"], row["alert_flagged"])
        table = _random_table(rules, row)
        suppressed = {name: table.values[name] for name in table.suppressed}
        printed = {name: value for name, value in table.values.items()
                   if name not in table.hidden and name not in table.suppressed}
        expressions = []
        for total, parts in table.relations:
            if total in printed:
                expressions.append(printed[total] - sum(printed[part] for part in parts if part in printed))
        for name, (_, parts) in table.ratios.items():
            rate = table.ratio(name)
            if not isinstance(rate, str) and all(part in printed for part in parts):
                expressions.append(round(rate * sum(printed[part] for part in parts)))
        for name, value in suppressed.items():
            assert value not in expressions, (name, value, row)


def test_write_report_writes_both_files_atomically(tmp_path):
    raw, report = random_survey_raw(n_high=3, n_low=2)
    out_dir = tmp_path / "out"
    json_path, md_path = write_report(report, out_dir)
    assert sorted(path.name for path in out_dir.iterdir()) == ["replay_report.json", "replay_report.md"]
    assert json.loads(json_path.read_text(encoding="utf-8")) == report
    assert md_path.read_text(encoding="utf-8") == to_markdown(report)

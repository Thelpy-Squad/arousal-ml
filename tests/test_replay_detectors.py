"""Replay stream, detectors, filters, personalisation and variants. Synthetic recordings only."""

from __future__ import annotations

import dataclasses
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import replay_synth  # noqa: E402
from replay import app_rule  # noqa: E402
from replay import detectors as detectors_module  # noqa: E402
from replay.config import (  # noqa: E402
    CooldownCfg,
    MuteCfg,
    PersistenceCfg,
    PersonalCfg,
    ReplayConfig,
    ScoringCfg,
    VariantCfg,
)
from replay.detectors import LogRegDetector, RuleDetector, refresh_instants, sigmoid  # noqa: E402
from replay.features import FeatureContext, compute_features  # noqa: E402
from replay.filters import ActivityMute, Cooldown, Persistence, events_from_fire  # noqa: E402
from replay.loader import load_recording  # noqa: E402
from replay.model_spec import from_dict, load_model  # noqa: E402
from replay.personal import PersonalizedDetector  # noqa: E402
from replay.stream import WARSAW, build_stream, detector_params, pipeline_params, to_ns  # noqa: E402
from replay.variants import build_variants  # noqa: E402

STEP = pd.Timedelta(seconds=30)
ONE_MINUTE = pd.Timedelta(minutes=1)
REPLAY_CFG = ReplayConfig.from_dict({"rule": {"refresh_hours": 1, "learning_days": 0}})
LOOKBACK_S = 150.0
MODEL = {
    "format": "replay-logreg-v0",
    "name": "lite",
    "features": ["hr_mean", "rmssd", "motion_p90"],
    "lookback_s": 150,
    "scaler": {"mean": [70.0, 40.0, 0.5], "scale": [10.0, 10.0, 5.0]},
    "coef": [1.5, -1.0, -0.5],
    "intercept": -4.0,  # -3.0 fired at 12:25:30, the first step after the 10-minute mute from the last high-motion step
    "threshold": 0.5,
}
ALL_VARIANTS = [
    "rule", "rule+cooldown", "rule+mute+persist+cooldown",
    "lite", "lite+mute", "lite+mute+persist", "lite+mute+persist+cooldown",
    "lite+mute+persist+cooldown+personal",
]


def _utc(hhmm: str, day: str = "2026-12-01") -> pd.Timestamp:
    """A Warsaw wall-clock time on the scenario day, as UTC."""
    return pd.Timestamp(f"{day} {hhmm}", tz="Europe/Warsaw").tz_convert("UTC")


def _write_model(path: Path, **changes) -> Path:
    path.write_text(json.dumps({**MODEL, **changes}), encoding="utf-8")
    return path


@pytest.fixture(scope="module")
def scenario(tmp_path_factory):
    folder = tmp_path_factory.mktemp("scenario") / "person"
    truth = replay_synth.write_recording(folder, seed=3, n_days=1)
    return load_recording(folder), truth


@pytest.fixture(scope="module")
def lite_model(tmp_path_factory):
    return load_model(_write_model(tmp_path_factory.mktemp("model") / "lite.json"))


@pytest.fixture(scope="module")
def two_days(tmp_path_factory):
    folder = tmp_path_factory.mktemp("two_days") / "person"
    replay_synth.write_recording(folder, seed=3, n_days=2)
    return load_recording(folder)


@pytest.fixture(scope="module")
def three_days_second_day_without_beats(tmp_path_factory):
    """Three scenario days, the second with no beats at all: it has no windows, so no baseline can come from it."""
    folder = tmp_path_factory.mktemp("three_days") / "person"
    replay_synth.write_recording(folder, seed=3, n_days=3)
    rec = load_recording(folder)
    day_two = (rec.ibi["ts"] >= _utc("00:00", "2026-12-02")) & (rec.ibi["ts"] < _utc("00:00", "2026-12-03"))
    return dataclasses.replace(rec, windows=None, ibi=rec.ibi[~day_two].reset_index(drop=True))


@pytest.fixture(scope="module")
def stream(scenario):
    return build_stream(scenario[0], REPLAY_CFG)


@pytest.fixture(scope="module")
def variant_events(scenario, lite_model) -> dict[str, pd.Series]:
    rec, _ = scenario
    stream = build_stream(rec, REPLAY_CFG)
    variants = build_variants(REPLAY_CFG, {"lite": lite_model})
    return {detector.name: detector.events(rec, stream)["t"] for detector in variants}


def _count(times: pd.Series, lo: pd.Timestamp, hi: pd.Timestamp) -> int:
    return int(((times >= lo) & (times <= hi)).sum())


# 1. stream ------------------------------------------------------------------------------------------------------


def test_stream_columns_and_dtypes(stream):
    assert list(stream.columns) == [
        "rmssd", "mean_hr", "eda_level", "motion", "motion_source", "valid", "has_window", "accepted_ratio", "worn",
        "high_motion", "post_motion", "session", "session_post", "night", "local_date",
    ]
    for column in ("valid", "has_window", "worn", "high_motion", "post_motion", "night"):
        assert stream[column].dtype == bool, column
    for column in ("rmssd", "mean_hr", "eda_level", "motion", "accepted_ratio"):
        assert pd.api.types.is_float_dtype(stream[column]), column
    assert set(stream["motion_source"].unique()) <= {"window", "raw", ""}
    assert (stream["motion_source"] == "window").sum() == stream["motion"].notna().sum()  # no raw files here
    assert stream.index.name == "t"
    assert str(stream.index.tz) == "UTC"


def test_stream_grid_is_regular_and_aligned(stream):
    ns = to_ns(stream.index)
    assert (ns % (30 * 10**9) == 0).all()
    assert (np.diff(ns) == 30 * 10**9).all()


def test_stream_motion_flags_follow_exercise_and_tail(stream, scenario):
    _, truth = scenario
    exercise_lo, exercise_hi = truth.exercise[0]
    tail_lo, tail_hi = truth.tail[0]
    assert stream.loc[exercise_lo + ONE_MINUTE : exercise_hi - ONE_MINUTE, "high_motion"].all()
    assert stream.loc[tail_lo + 2 * ONE_MINUTE : tail_lo + 10 * ONE_MINUTE, "post_motion"].all()
    assert not stream.loc[tail_lo + 2 * ONE_MINUTE : tail_lo + 10 * ONE_MINUTE, "high_motion"].any()
    assert not stream.loc[_utc("09:00") : _utc("10:00"), "high_motion"].any()
    assert not stream.loc[_utc("09:00") : _utc("10:00"), "post_motion"].any()


def test_stream_sessions_match_the_script(stream):
    assert stream.loc[_utc("08:35"), "session"] == "rest"
    assert stream.loc[_utc("10:33"), "session"] == "stress"
    assert stream.loc[_utc("10:53"), "session"] == "stress"
    assert stream.loc[_utc("12:05"), "session"] == "exercise"
    assert stream.loc[_utc("09:00"), "session"] == ""
    assert stream.loc[_utc("10:40"), "session_post"] == "stress"
    assert stream.loc[_utc("12:15"), "session_post"] == "exercise"
    assert stream.loc[_utc("12:20"), "session"] == ""
    assert stream.loc[_utc("12:20"), "session_post"] == "exercise"
    assert stream.loc[_utc("12:05"), "session_post"] == ""


def test_stream_has_no_night_steps_in_the_daytime_scenario(stream):
    assert not stream["night"].any()
    assert stream["local_date"].iloc[0] == "2026-12-01"


def test_window_sources_agree_on_the_synthetic_recording(scenario):
    rec, _ = scenario
    streams = {
        source: build_stream(rec, ReplayConfig.from_dict({"windows": {"source": source}}))
        for source in ("auto", "export", "recompute")
    }
    reference = streams["recompute"]
    for source, other in streams.items():
        assert (other["has_window"] == reference["has_window"]).all(), source
        assert (other["valid"] == reference["valid"]).all(), source
        both = other["has_window"] & reference["has_window"]
        assert (other.loc[both, "rmssd"] - reference.loc[both, "rmssd"]).abs().max() <= 0.01, source
        assert (other.loc[both, "mean_hr"] - reference.loc[both, "mean_hr"]).abs().max() <= 0.01, source
    assert (streams["auto"]["accepted_ratio"].fillna(-1) == reference["accepted_ratio"].fillna(-1)).all()


def test_pipeline_and_detector_params_follow_the_config():
    cfg = ReplayConfig.from_dict({"windows": {"min_accepted_ratio": 0.7}, "rule": {"k": 2.0}})
    assert pipeline_params(cfg).min_accepted_ratio == 0.7
    assert detector_params(cfg).k == 2.0


# 2. rule cross-check --------------------------------------------------------------------------------------------


def test_rule_events_equal_app_detect_candidates(scenario, monkeypatch):
    rec, _ = scenario
    cfg = ReplayConfig.from_dict({"windows": {"source": "recompute"}, "rule": {"learning_days": 0.0}})
    params = detector_params(cfg)
    windows = app_rule.compute_windows(rec.ibi, rec.eda, rec.motion, pipeline_params(cfg))
    fixed = app_rule.compute_baseline(windows[windows["window_start"] < _utc("10:00")], params)
    assert fixed is not None
    monkeypatch.setattr(detectors_module, "compute_baseline", lambda history, params=None: fixed)
    candidates = app_rule.detect(windows, fixed, params)
    expected = [
        c.started_at + (params.min_consecutive_windows - 1) * STEP + pd.Timedelta(seconds=60) for c in candidates
    ]
    got = RuleDetector(cfg).events(rec, build_stream(rec, cfg))["t"].tolist()
    assert len(expected) >= 2
    assert got == expected


# 3. baseline schedule -------------------------------------------------------------------------------------------


def test_no_rule_events_before_the_learning_period_ends(two_days):
    cfg = ReplayConfig.from_dict({"rule": {"refresh_hours": 1, "learning_days": 1}})
    events = RuleDetector(cfg).events(two_days, build_stream(two_days, cfg))["t"]
    assert len(events) >= 1
    assert (events >= _utc("00:00", "2026-12-02")).all()


def test_first_baseline_comes_from_the_learning_period_windows_only(two_days, monkeypatch):
    calls = []
    real_compute = detectors_module.compute_baseline

    def spy(history, params=None):
        calls.append(history)
        return real_compute(history, params)

    monkeypatch.setattr(detectors_module, "compute_baseline", spy)
    cfg = ReplayConfig.from_dict({"rule": {"refresh_hours": 1, "learning_days": 1}})
    RuleDetector(cfg).run(two_days, build_stream(two_days, cfg))
    first = calls[0]
    assert len(first) > 0
    assert first["window_start"].min() >= _utc("00:00", "2026-12-01")
    assert first["window_start"].max() < _utc("00:00", "2026-12-02")


def test_a_refresh_with_too_little_data_keeps_the_previous_baseline(three_days_second_day_without_beats):
    rec = three_days_second_day_without_beats
    cfg = ReplayConfig.from_dict({"rule": {"refresh_hours": 1, "learning_days": 1, "rolling_days": 1}})
    stream = build_stream(rec, cfg)
    out = RuleDetector(cfg).run(rec, stream)
    window = slice(_utc("07:31", "2026-12-03"), _utc("08:00", "2026-12-03"))
    assert stream.loc[window, "has_window"].all()
    # The 07:00 refresh finds no window in its 1-day history, so the baseline stored before it stays in use.
    assert out.loc[window, "score"].notna().all()


def test_learning_end_is_a_warsaw_midnight_across_the_dst_change():
    start = pd.Timestamp("2026-03-28", tz=WARSAW)  # the DST change is on 2026-03-29
    assert detectors_module._learning_end(start, 2.0) == pd.Timestamp("2026-03-30", tz=WARSAW)
    assert detectors_module._learning_end(start, 0.5) == pd.Timestamp("2026-03-28T12:00", tz=WARSAW)


def test_learning_period_longer_than_the_recording_means_no_events(scenario):
    rec, _ = scenario
    cfg = ReplayConfig.from_dict({"rule": {"refresh_hours": 1, "learning_days": 1.0}})
    assert RuleDetector(cfg).events(rec, build_stream(rec, cfg)).empty


def test_rule_score_is_nan_until_a_baseline_exists(scenario):
    rec, _ = scenario
    cfg = ReplayConfig.from_dict({"rule": {"refresh_hours": 1, "learning_days": 0.5}})
    out = RuleDetector(cfg).run(rec, build_stream(rec, cfg))
    assert out.loc[: _utc("11:59"), "score"].isna().all()
    assert set(out["score"].dropna().unique()) <= {0.0, 1.0}
    assert not out.loc[: _utc("11:59"), "fire"].any()


def test_model_score_is_nan_and_fire_false_without_features(scenario, lite_model, stream):
    rec, _ = scenario
    first_step = stream.loc[: _utc("07:30")]  # 07:30:00 has no beat or motion sample before it
    out = LogRegDetector(lite_model, REPLAY_CFG).run(rec, first_step)
    assert len(out) == 1
    assert out["score"].isna().all()
    assert not out["fire"].any()


def test_windows_only_recording_uses_the_exported_windows(scenario):
    rec, _ = scenario
    bare = dataclasses.replace(rec, ibi=rec.ibi.iloc[0:0], eda=rec.eda.iloc[0:0], motion=rec.motion.iloc[0:0])
    out = build_stream(bare, REPLAY_CFG)
    assert out["has_window"].any()
    assert out["accepted_ratio"].isna().all()
    assert not out["worn"].any()
    assert int(out["has_window"].sum()) == len(rec.windows)


def test_daily_refresh_on_a_one_day_recording_has_no_baseline(scenario):
    rec, _ = scenario
    assert RuleDetector(ReplayConfig()).events(rec, build_stream(rec, ReplayConfig())).empty


def test_refresh_instants_are_warsaw_midnights_across_dst():
    midnights = [_utc("00:00", day) for day in ("2026-03-28", "2026-03-29", "2026-03-30")]
    got = refresh_instants(_utc("12:00", "2026-03-28"), _utc("12:00", "2026-03-30"), 24)
    assert got == midnights
    six_hourly = [_utc("00:00"), _utc("06:00"), _utc("12:00"), _utc("18:00")]
    assert refresh_instants(_utc("07:30"), _utc("23:00"), 6) == six_hourly


# 4. expected detector differences on the scenario ---------------------------------------------------------------


def test_rule_and_model_fire_in_stress_episode_one(variant_events, scenario):
    _, truth = scenario
    ep_lo, ep_hi = truth.stress[0]
    assert _count(variant_events["rule"], ep_lo, ep_hi + 3 * ONE_MINUTE) >= 1
    assert _count(variant_events["lite"], ep_lo, ep_hi) >= 1
    assert _count(variant_events["lite+mute"], ep_lo, ep_hi) >= 1


def test_rule_fires_in_the_post_exercise_tail(variant_events, scenario):
    _, truth = scenario
    tail_lo, tail_hi = truth.tail[0]
    assert _count(variant_events["rule"], tail_lo, tail_hi) >= 1


def test_model_fires_during_exercise_or_tail(variant_events, scenario):
    _, truth = scenario
    exercise_lo, _ = truth.exercise[0]
    _, tail_hi = truth.tail[0]
    assert _count(variant_events["lite"], exercise_lo, tail_hi) >= 1


def test_mute_removes_exercise_and_tail_alerts_from_the_model(variant_events, scenario):
    _, truth = scenario
    exercise_lo, _ = truth.exercise[0]
    _, tail_hi = truth.tail[0]
    assert _count(variant_events["lite+mute"], exercise_lo, tail_hi) == 0


def test_cooldown_merges_the_two_stress_episodes(variant_events, scenario):
    _, truth = scenario
    lo = truth.stress[0][0] - 5 * ONE_MINUTE
    hi = truth.stress[1][1] + 5 * ONE_MINUTE
    assert _count(variant_events["rule"], lo, hi) == 2
    assert _count(variant_events["rule+cooldown"], lo, hi) == 1
    assert _count(variant_events["lite+mute+persist"], lo, hi) == 2
    assert _count(variant_events["lite+mute+persist+cooldown"], lo, hi) == 1


def test_no_variant_fires_more_than_once_in_the_rest_block(variant_events):
    lo, hi = _utc("07:30"), _utc("09:30")
    for name in ALL_VARIANTS:
        assert _count(variant_events[name], lo, hi) <= 1, name


# 5. filters -----------------------------------------------------------------------------------------------------


def _steps(fire, start="10:00", score=None) -> pd.DataFrame:
    index = pd.date_range(_utc(start), periods=len(fire), freq=STEP)
    score = np.full(len(fire), 1.0) if score is None else score
    return pd.DataFrame({"fire": np.asarray(fire, dtype=bool), "score": score}, index=index)


def test_persistence_k_of_m_counts_a_missing_grid_step_as_false():
    fire = [True, True, True, False, True, True]
    full = _steps(fire)
    out = Persistence(PersistenceCfg(k=3, m=4)).apply(full, None)
    assert out["fire"].tolist() == [False, False, True, True, True, True]
    gap = full.drop(full.index[3])
    out = Persistence(PersistenceCfg(k=3, m=4)).apply(gap, None)
    assert out.index.tolist() == [full.index[i] for i in (0, 1, 2, 4, 5)]
    assert out["fire"].tolist() == [False, False, True, True, True]


def test_mute_covers_ten_minutes_after_high_motion_with_exact_edges():
    index = pd.date_range(_utc("10:00"), periods=60, freq=STEP)
    stream = pd.DataFrame({"motion": np.full(60, 0.02)}, index=index)
    stream.iloc[10, stream.columns.get_loc("motion")] = 50.0  # 10:05
    steps = _steps(np.ones(60, dtype=bool), start="10:00")
    out = ActivityMute(MuteCfg(minutes=10.0, motion_threshold=10.0)).apply(steps, stream)
    expected = np.ones(60, dtype=bool)
    expected[10:30] = False  # 10:05 up to, not including, 10:15
    assert out["fire"].to_numpy().tolist() == expected.tolist()
    assert out["score"].tolist() == steps["score"].tolist()


def test_cooldown_keeps_alerts_at_least_the_gap_apart():
    events = pd.DataFrame({"t": pd.DatetimeIndex([_utc("10:00"), _utc("10:29"), _utc("10:30"), _utc("10:31")]),
                           "score": 1.0})
    kept = Cooldown(CooldownCfg(minutes=30.0)).apply(events)
    assert kept["t"].tolist() == [_utc("10:00"), _utc("10:30")]


def test_cooldown_daily_limit_counts_per_warsaw_date():
    times = [_utc("08:00"), _utc("09:00"), _utc("10:00"), _utc("08:00", "2026-12-02")]
    events = pd.DataFrame({"t": pd.DatetimeIndex(times), "score": 1.0})
    kept = Cooldown(CooldownCfg(minutes=0.0, daily_limit=2)).apply(events)
    assert kept["t"].tolist() == [times[0], times[1], times[3]]


def test_cooldown_quiet_hours_use_warsaw_local_time():
    times = [_utc("06:59"), _utc("07:00"), _utc("21:59"), _utc("22:00"), _utc("23:30")]
    events = pd.DataFrame({"t": pd.DatetimeIndex(times), "score": 1.0})
    kept = Cooldown(CooldownCfg(minutes=0.0, quiet_start="22:00", quiet_end="07:00")).apply(events)
    assert kept["t"].tolist() == [times[1], times[2]]


def test_cooldown_needs_both_quiet_bounds():
    with pytest.raises(ValueError, match="quiet"):
        Cooldown(CooldownCfg(quiet_start="22:00"))


def test_events_from_fire_breaks_runs_on_false_and_on_gaps():
    index = pd.DatetimeIndex([_utc("10:00"), _utc("10:00:30"), _utc("10:02"), _utc("10:02:30")])
    gapped = pd.DataFrame({"fire": [True, True, True, True], "score": 1.0}, index=index)
    assert events_from_fire(gapped)["t"].tolist() == [index[0], index[2]]
    joined_index = pd.DatetimeIndex([_utc("10:00"), _utc("10:00:30"), _utc("10:01"), _utc("10:01:30")])
    joined = pd.DataFrame({"fire": [True, True, True, True], "score": 1.0}, index=joined_index)
    assert events_from_fire(joined)["t"].tolist() == [_utc("10:00")]
    broken = _steps([True, False, True])
    assert len(events_from_fire(broken)) == 2


# 6. personal ---------------------------------------------------------------------------------------------------


class _FixedLogit:
    """A model-like base detector with the same logit at every step."""

    threshold = 0.5

    def __init__(self, logit: float) -> None:
        self.name = "fixed"
        self.logit = logit

    def run(self, rec, stream: pd.DataFrame) -> pd.DataFrame:
        logit = np.full(len(stream), self.logit)
        score = sigmoid(logit)
        return pd.DataFrame({"score": score, "fire": score >= self.threshold, "logit": logit}, index=stream.index)


class _SeriesLogit:
    """A model-like base detector with its own logit at every step."""

    threshold = 0.5

    def __init__(self, logit: np.ndarray) -> None:
        self.name = "series"
        self.logit = logit

    def run(self, rec, stream: pd.DataFrame) -> pd.DataFrame:
        score = sigmoid(self.logit)
        return pd.DataFrame({"score": score, "fire": score >= self.threshold, "logit": self.logit},
                            index=stream.index)


def _surveys(specs) -> pd.DataFrame:
    """Surveys from (prompt time, arousal or NaN for unanswered, trigger); answered one minute after the prompt."""
    prompted = [_utc(hhmm) for hhmm, _, _ in specs]
    answered = [p + ONE_MINUTE if not np.isnan(a) else pd.NaT for p, (_, a, _) in zip(prompted, specs)]
    return pd.DataFrame({
        "prompted_at": pd.to_datetime(prompted, utc=True),
        "answered_at": pd.to_datetime(answered, utc=True),
        "trigger": [trigger for _, _, trigger in specs],
        "arousal": [a for _, a, _ in specs],
        "valence": np.nan,
        "ref_at": pd.to_datetime(prompted, utc=True),
    })


def _with_surveys(rec, surveys: pd.DataFrame):
    return dataclasses.replace(rec, surveys=surveys)


def test_personal_matches_the_base_up_to_the_fit_time(scenario, lite_model):
    rec, _ = scenario
    stream = build_stream(rec, REPLAY_CFG)
    base = LogRegDetector(lite_model, REPLAY_CFG)
    personal = PersonalizedDetector(base, PersonalCfg(), ScoringCfg(), "tuned")
    out = personal.run(rec, stream)
    fit_time = personal.fit_time[rec.person]
    assert fit_time is not None
    reference = base.run(rec, stream)
    before = stream.index <= fit_time
    pd.testing.assert_frame_equal(out.loc[before], reference.loc[before])
    assert not np.allclose(out.loc[~before, "logit"].to_numpy(), reference.loc[~before, "logit"].to_numpy())


def test_personal_fit_ignores_labels_answered_after_the_fit_time(scenario, lite_model):
    rec, _ = scenario
    stream = build_stream(rec, REPLAY_CFG)
    base = LogRegDetector(lite_model, REPLAY_CFG)
    first = PersonalizedDetector(base, PersonalCfg(), ScoringCfg(), "tuned")
    first.run(rec, stream)
    fit_time = first.fit_time[rec.person]
    changed = rec.surveys.copy()
    later = changed["answered_at"] > fit_time
    changed.loc[later, "arousal"] = 0.0
    second = PersonalizedDetector(base, PersonalCfg(), ScoringCfg(), "tuned")
    second.run(_with_surveys(rec, changed), stream)
    assert second.fit_time[rec.person] == fit_time
    assert second.fitted[rec.person] == first.fitted[rec.person]


def test_personal_fit_reads_no_logit_after_its_fit_time(scenario):
    """Answers come 1 min after the prompt, but each hit window runs 10 min past its prompt. The fit reads those
    windows, so the tuned output must start after the window's end, not after the answer."""
    rec, _ = scenario
    stream = build_stream(rec, REPLAY_CFG)
    scoring = ScoringCfg(hit_after_min=10.0)
    specs = [(f"09:{minute:02d}", 80.0 if minute % 10 == 0 else 20.0, "RANDOM") for minute in range(0, 40, 5)]
    surveys = _with_surveys(rec, _surveys(specs))
    base = np.sin(np.arange(len(stream)) / 7.0) * 2.0
    first = PersonalizedDetector(_SeriesLogit(base), PersonalCfg(n_surveys=4), scoring, "first")
    out = first.run(surveys, stream)
    fit = first.fit_time[rec.person]
    assert fit == _utc("09:25")  # the 4th answer is 09:16; the last window read ends at 09:15 + 10 min
    shifted = base.copy()
    shifted[stream.index > fit] += 5.0  # the logit after the fit time changes; the fit must not see it
    second = PersonalizedDetector(_SeriesLogit(shifted), PersonalCfg(n_surveys=4), scoring, "second")
    second.run(surveys, stream)
    assert second.fit_time[rec.person] == fit
    assert second.fitted[rec.person] == first.fitted[rec.person]
    reference = _SeriesLogit(base).run(rec, stream)
    before = stream.index <= fit
    np.testing.assert_array_equal(out.loc[before, "logit"].to_numpy(), reference.loc[before, "logit"].to_numpy())
    assert not np.allclose(out.loc[~before, "logit"].to_numpy(), reference.loc[~before, "logit"].to_numpy())


def test_personal_offset_moves_scores_in_the_direction_of_the_labels(scenario):
    rec, _ = scenario
    stream = build_stream(rec, REPLAY_CFG)
    specs = [(f"09:{minute:02d}", 80.0, "RANDOM") for minute in range(0, 25, 5)]
    high = PersonalizedDetector(_FixedLogit(-1.0), PersonalCfg(n_surveys=5), ScoringCfg(), "high")
    out_high = high.run(_with_surveys(rec, _surveys(specs)), stream)
    assert high.fitted[rec.person]["offset"] > 0
    late = stream.index > high.fit_time[rec.person]
    assert (out_high.loc[late, "logit"] > -1.0).all()
    low_specs = [(hhmm, 20.0, trigger) for hhmm, _, trigger in specs]
    low = PersonalizedDetector(_FixedLogit(-1.0), PersonalCfg(n_surveys=5), ScoringCfg(), "low")
    out_low = low.run(_with_surveys(rec, _surveys(low_specs)), stream)
    assert low.fitted[rec.person]["offset"] < 0
    assert (out_low.loc[late, "logit"] < -1.0).all()


def test_personal_with_too_few_surveys_leaves_the_base_unchanged(scenario):
    rec, _ = scenario
    stream = build_stream(rec, REPLAY_CFG)
    specs = [(f"09:{minute:02d}", 80.0, "RANDOM") for minute in range(0, 20, 5)]
    personal = PersonalizedDetector(_FixedLogit(-1.0), PersonalCfg(n_surveys=20), ScoringCfg(), "few")
    out = personal.run(_with_surveys(rec, _surveys(specs)), stream)
    assert personal.fit_time[rec.person] is None
    assert (out["logit"] == -1.0).all()


def test_personal_skips_neutral_unanswered_and_other_trigger_surveys(scenario):
    rec, _ = scenario
    stream = build_stream(rec, REPLAY_CFG)
    specs = [
        ("09:00", 80.0, "RANDOM"), ("09:05", 50.0, "RANDOM"), ("09:10", np.nan, "RANDOM"),
        ("09:15", 90.0, "OTHER"), ("09:20", 20.0, "RANDOM"), ("09:30", 90.0, "ALERT"),
    ]
    personal = PersonalizedDetector(_FixedLogit(-1.0), PersonalCfg(n_surveys=3), ScoringCfg(), "clean")
    personal.run(_with_surveys(rec, _surveys(specs)), stream)
    # the 3rd used answer is the ALERT at 09:30 (answered 09:31); its hit window reads to 09:30 + 3 min
    assert personal.fit_time[rec.person] == _utc("09:33")
    assert personal.fitted[rec.person]["n_used"] == 3
    only_two = _surveys(specs[:5])
    other = PersonalizedDetector(_FixedLogit(-1.0), PersonalCfg(n_surveys=3), ScoringCfg(), "short")
    other.run(_with_surveys(rec, only_two), stream)
    assert other.fit_time[rec.person] is None


# features (causality) -------------------------------------------------------------------------------------------


def test_features_only_use_samples_before_each_step(scenario):
    rec, _ = scenario
    grid = build_stream(rec, REPLAY_CFG).index
    cut = _utc("11:00")
    early = dataclasses.replace(
        rec, ibi=rec.ibi[rec.ibi["ts"] < cut], motion=rec.motion[rec.motion["ts"] < cut]
    )
    names = ["hr_mean", "rmssd", "motion_p90"]
    full = compute_features(names, FeatureContext(rec, grid, LOOKBACK_S, REPLAY_CFG))
    cut_off = compute_features(names, FeatureContext(early, grid, LOOKBACK_S, REPLAY_CFG))
    before = grid <= cut
    pd.testing.assert_frame_equal(full.loc[before], cut_off.loc[before])


# 7. model JSON -------------------------------------------------------------------------------------------------


def test_load_model_returns_the_validated_model(lite_model):
    assert lite_model.name == "lite"
    assert lite_model.input_features == ["hr_mean", "rmssd", "motion_p90"]
    assert lite_model.scaler_scale.tolist() == [10.0, 10.0, 5.0]


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"features": ["hr_mean", "rmssd", "no_such_feature"]}, "no_such_feature"),
        ({"coef": [1.5, -1.0]}, "coef"),
        ({"scaler": {"mean": [70.0, 40.0, 0.5], "scale": [10.0, 0.0, 5.0]}}, "scale"),
        ({"threshold": 1.0}, "threshold"),
        ({"threshold": 0.0}, "threshold"),
    ],
)
def test_load_model_rejects_bad_models(tmp_path, changes, message):
    with pytest.raises(ValueError, match=message):
        load_model(_write_model(tmp_path / "bad.json", **changes))


def test_load_model_names_a_missing_key(tmp_path):
    data = {key: value for key, value in MODEL.items() if key != "intercept"}
    path = tmp_path / "missing.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="intercept"):
        load_model(path)


def test_model_lookback_wins_over_the_config():
    assert LogRegDetector(from_dict({**MODEL, "lookback_s": 60}), REPLAY_CFG).lookback_s == 60.0


def test_model_without_lookback_uses_the_config_lookback():
    model = {key: value for key, value in MODEL.items() if key != "lookback_s"}
    cfg = ReplayConfig.from_dict({"lookback_s": 120.0})
    assert LogRegDetector(from_dict(model), cfg).lookback_s == 120.0


# 8. variants ---------------------------------------------------------------------------------------------------


def test_default_variant_names_with_one_model(lite_model):
    names = [detector.name for detector in build_variants(ReplayConfig(), {"lite": lite_model})]
    assert names == ALL_VARIANTS


def test_default_variant_names_without_models():
    names = [detector.name for detector in build_variants(ReplayConfig(), {})]
    assert names == ["rule", "rule+cooldown", "rule+mute+persist+cooldown"]


def test_unknown_model_name_is_an_error(lite_model):
    cfg = ReplayConfig(variants=[VariantCfg("ghost", "model:ghost")])
    with pytest.raises(ValueError, match="ghost"):
        build_variants(cfg, {"lite": lite_model})


def test_personal_on_the_rule_is_an_error():
    cfg = ReplayConfig(variants=[VariantCfg("rule+personal", "rule", personal=True)])
    with pytest.raises(ValueError, match="model"):
        build_variants(cfg, {})

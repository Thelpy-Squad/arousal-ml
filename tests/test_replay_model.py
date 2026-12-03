"""Model files, app-lite features, person baselines and the logistic detector. Synthetic data only."""

from __future__ import annotations

import dataclasses
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

import replay_synth  # noqa: E402
import sensor_features as sf  # noqa: E402
from replay import features, pdev  # noqa: E402
from replay.config import ReplayConfig, ReplayConfigError  # noqa: E402
from replay.detectors import LogRegDetector  # noqa: E402
from replay.features import FeatureContext, compute_features  # noqa: E402
from replay.filters import alert_known_delay_ns  # noqa: E402
from replay.loader import Recording, load_recording  # noqa: E402
from replay.model_spec import from_dict, logits  # noqa: E402
from replay.stream import build_stream, to_ns  # noqa: E402
from replay.variants import build_variants  # noqa: E402

CFG = ReplayConfig()
LITE_MV = [name for name in sf.APP_LITE_FEATURES if name.startswith("lite_mv_")]
LITE_BEAT = [name for name in sf.APP_LITE_FEATURES if not name.startswith("lite_mv_")]
TEN_MIN_NS = 600 * 1_000_000_000
PDEV_V1 = "thelpy-arousal-logreg"

# Planted beats, offsets in ms from t = 10:02:30: (closing beat, IBI ms, status). The comments name the planted case.
BEATS = [
    (-140_000, 800, 0), (-139_200, 810, 0),
    (-138_400, 1700, 0),  # out of range
    (-136_700, 820, 0),  # more than 30 % away from the 1700 before it (that one counts whatever its validity)
    (-135_900, 830, 0),
    (-135_000, 250, 0),  # out of range
    (-134_100, 835, 0),  # more than 30 % away from the 250 before it
    (-133_300, 840, -1),  # status -1
    (-132_500, 845, 0),  # steady again: the 840 before it is steady as well
    (-127_500, 1400, 0),  # after a 5 s gap: first of a run, so valid although +66 % on 845
    (-126_800, 1100, 0), (-125_900, 1050, 0),
    (-50_000, 900, 0), (-49_100, 905, 0),  # after a gap: new run
    (-20_000, 1600, 0),  # out of range
    (-18_500, 1000, 0),  # more than 30 % away from the 1600 before it
    (-10_000, 1000, 0), (-9_200, 1010, 0),  # new run after the gap
    (0, 700, 0),  # at t: not before t, never used
]
BEAT_VALID = [True, True, False, False, True, False, False, False, True, True, True, True, True, True, False, False,
              True, True, True]

V1_PLAIN = {
    "format": PDEV_V1, "format_version": 1, "model": "plain", "version": "step7-test",
    "input_features": ["lite_hr_mean_pre", "lite_rmssd_pre"],
    "impute_median": [70.0, 40.0], "scaler_mean": [70.0, 40.0], "scaler_scale": [10.0, 10.0],
    "coef": [1.0, -1.0], "intercept": -0.5, "threshold": 0.5, "hr_excess": None, "person_baseline": None,
}
# The layout of safe_ml.app_model_spec. Hand-checked: row 1 has no motion, so its HR excess uses motion_impute (0.5),
# not the imputed median (0.1).
V1_EXCESS = {
    "format": PDEV_V1, "format_version": 1, "model": "toy",
    "input_features": ["lite_hr_mean_pre", "lite_mv_mean_pre"],
    "feature_order": ["lite_hr_mean_pre", "lite_mv_mean_pre", "lite_hr_mean_pre_excess"],
    "impute_median": [70.0, 0.1, 0.0],
    "scaler_mean": [70.0, 0.2, 0.0], "scaler_scale": [10.0, 0.1, 5.0],
    "coef": [1.0, -2.0, 0.5], "intercept": -0.3, "threshold": 0.5,
    "hr_excess": {"hr_cols": ["lite_hr_mean_pre"], "motion_cols": ["lite_mv_mean_pre"],
                  "motion_impute": {"lite_mv_mean_pre": 0.5},
                  "regressions": {"lite_hr_mean_pre": {"intercept": 60.0, "coef": {"lite_mv_mean_pre": 10.0}}}},
    "person_baseline": None,
}
V0 = {
    "format": "replay-logreg-v0", "name": "lite", "features": ["hr_mean", "rmssd", "motion_p90"], "lookback_s": 150,
    "scaler": {"mean": [70.0, 40.0, 0.5], "scale": [10.0, 10.0, 5.0]}, "coef": [1.5, -1.0, -0.5], "intercept": -4.0,
    "threshold": 0.5,
}
# Hand-written stress model: heart rate up, RMSSD down, HR excess over motion. Rest sits at logit -6, stress near +6.
STRESS_V1 = {
    "format": PDEV_V1, "format_version": 1, "model": "stress_v1",
    "input_features": ["lite_hr_mean_pre", "lite_rmssd_pre", "lite_mv_mean_pre"],
    "impute_median": [68.0, 42.0, 0.02, 6.0],
    "scaler_mean": [68.0, 42.0, 0.02, 6.0], "scaler_scale": [8.0, 10.0, 0.05, 4.0],
    "coef": [1.2, -1.5, -0.2, 0.8], "intercept": -6.0, "threshold": 0.5,
    "hr_excess": {"hr_cols": ["lite_hr_mean_pre"], "motion_cols": ["lite_mv_mean_pre"],
                  "motion_impute": {"lite_mv_mean_pre": 0.02},
                  "regressions": {"lite_hr_mean_pre": {"intercept": 60.0, "coef": {"lite_mv_mean_pre": 100.0}}}},
    "person_baseline": None,
}


def _utc(text: str) -> pd.Timestamp:
    return pd.Timestamp(text, tz="UTC")


def _ibi_frame(ts, ibi_ms, status) -> pd.DataFrame:
    return pd.DataFrame({"ts": pd.DatetimeIndex(ts, tz="UTC"), "ibi_ms": np.asarray(ibi_ms, dtype=np.int64),
                         "status": np.asarray(status, dtype=np.int64)})


def _motion_frame(ts, variance) -> pd.DataFrame:
    return pd.DataFrame({"ts": pd.DatetimeIndex(ts, tz="UTC"), "variance": np.asarray(variance, dtype=float)})


def _survey_frame(prompted, ref=None, trigger="RANDOM") -> pd.DataFrame:
    frame = pd.DataFrame({"prompted_at": pd.DatetimeIndex(prompted, tz="UTC"), "trigger": trigger})
    if ref is not None:
        frame["ref_at"] = pd.DatetimeIndex(ref, tz="UTC")
    return frame


def _moments_frame(rows) -> pd.DataFrame:
    """Survey rows as (trigger, ref_at, prompted_at or None), with the columns a loaded survey frame has."""
    return pd.DataFrame({
        "trigger": [row[0] for row in rows],
        "ref_at": pd.to_datetime([row[1] for row in rows], utc=True),
        "prompted_at": pd.to_datetime([row[2] for row in rows], utc=True),
    })


def _recording(ibi=None, motion=None, surveys=None) -> Recording:
    """A synthetic recording; frames that are not given are empty."""
    return Recording(
        person="synthetic",
        windows=None,
        ibi=_ibi_frame([], [], []) if ibi is None else ibi,
        eda=pd.DataFrame({"ts": pd.DatetimeIndex([], tz="UTC"), "value": np.zeros(0)}),
        motion=_motion_frame([], []) if motion is None else motion,
        extra={},
        surveys=_survey_frame([]) if surveys is None else surveys,
        sessions=pd.DataFrame({"start": pd.DatetimeIndex([], tz="UTC"), "end": pd.DatetimeIndex([], tz="UTC"),
                               "type": np.zeros(0, dtype=object)}),
        issues=[],
        counts={},
    )


def _accelerometer(start: pd.Timestamp, n: int, seed: int) -> pd.DataFrame:
    """25 Hz accelerometer with exact 40 ms steps from start (a whole second)."""
    rng = np.random.default_rng(seed)
    ts = start + pd.to_timedelta(np.arange(n) * 40, unit="ms")
    return pd.DataFrame({"x": rng.normal(0, 0.6, n), "y": rng.normal(0, 0.6, n),
                         "z": 9.8 + rng.normal(0, 0.6, n)}, index=ts)


def _per_second_variance(acc: pd.DataFrame) -> pd.DataFrame:
    """The watch's MotionReducer: population variance of |a| over each clock second."""
    magnitude = np.sqrt((acc[["x", "y", "z"]].to_numpy() ** 2).sum(axis=1))
    per_second = pd.Series(magnitude, index=acc.index).groupby(acc.index.floor("s")).var(ddof=0)
    return _motion_frame(per_second.index, per_second.to_numpy())


def _random_samples(start: pd.Timestamp, seconds: int, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Beats from start (500 to 1000 ms apart, 1 in 20 with status -1) and one variance per second."""
    rng = np.random.default_rng(seed)
    ibi = rng.integers(500, 1000, size=int(seconds * 1.4))
    ts = start + pd.to_timedelta(np.cumsum(ibi), unit="ms")
    keep = ts < start + pd.Timedelta(seconds=seconds)
    status = np.where(rng.random(ibi.size) < 0.05, -1, 0)
    motion_ts = start + pd.to_timedelta(np.arange(seconds), unit="s")
    return (_ibi_frame(ts[keep], ibi[keep], status[keep]),
            _motion_frame(motion_ts, rng.uniform(0, 2, seconds)))


def _assert_same(got: pd.Series, expected: dict, names: list[str]) -> None:
    np.testing.assert_allclose([got[n] for n in names], [expected[n] for n in names], rtol=0, atol=1e-9)


# 1. app-lite parity with the training code ----------------------------------------------------------------------


def test_motion_block_equals_sensor_features_lite_motion():
    start = _utc("2026-12-01T10:00:00")
    acc = _accelerometer(start, 25 * 240, seed=1)
    rec = _recording(motion=_per_second_variance(acc))
    steps = [start + pd.Timedelta(seconds=s) for s in (30, 60, 150, 180, 210)]
    frame = compute_features(LITE_MV, FeatureContext(rec, pd.DatetimeIndex(steps), 150.0, CFG))
    for t in steps:
        _assert_same(frame.loc[t], sf._lite_motion(acc, t), LITE_MV)


def test_beat_validity_and_beat_block_match_the_planted_case():
    t = _utc("2026-12-01T10:02:30")
    ms = np.array([row[0] for row in BEATS])
    ibi_ms = np.array([row[1] for row in BEATS], dtype=np.int64)
    status = np.array([row[2] for row in BEATS], dtype=np.int64)
    ts = t + pd.to_timedelta(ms, unit="ms")
    rec = _recording(ibi=_ibi_frame(ts, ibi_ms, status))
    valid = features.beat_validity(to_ns(ts), ibi_ms, status)
    np.testing.assert_array_equal(valid, BEAT_VALID)

    def segment(lo_ms: int, hi_ms: int) -> tuple[np.ndarray, np.ndarray, int]:
        inside = (ms >= lo_ms) & (ms < hi_ms)
        good = valid & inside
        return ibi_ms[good].astype(float), ms[good] / 1000.0, int(inside.sum())

    pre_good, pre_rel, pre_n = segment(-150_000, 0)
    early_good, _, _ = segment(-150_000, -90_000)
    last_good, _, last_n = segment(-60_000, 0)
    assert pre_good.tolist() == [800, 810, 830, 845, 1400, 1100, 1050, 900, 905, 1000, 1010]
    assert (pre_n, last_n) == (18, 6)
    pre = sf._ibi_features(pre_good, pre_n, timed=True)
    last = sf._ibi_features(last_good, last_n, timed=True)
    expected = {
        "lite_hr_mean_pre": pre["hr_mean"], "lite_hr_std_pre": pre["hr_std"], "lite_sdnn_pre": pre["sdnn"],
        "lite_rmssd_pre": pre["rmssd"], "lite_pnn50_pre": pre["pnn50"],
        "lite_valid_ibi_frac_pre": pre["valid_ibi_frac"], "lite_n_beats_pre": pre["n_beats"],
        "lite_hr_slope_pre": sf._slope_per_min(pre_rel, 60000.0 / pre_good),
        "lite_hr_mean_early": sf._mean(60000.0 / early_good),
        "lite_hr_mean_last60": last["hr_mean"], "lite_rmssd_last60": last["rmssd"],
    }
    got = compute_features(LITE_BEAT, FeatureContext(rec, pd.DatetimeIndex([t]), 150.0, CFG)).iloc[0]
    for name in LITE_BEAT:
        assert got[name] == pytest.approx(expected[name], rel=1e-12, abs=1e-12), name
    assert got["lite_n_beats_pre"] == 11
    assert got["lite_valid_ibi_frac_pre"] == pytest.approx(11 / 18)
    assert got["lite_rmssd_last60"] == pytest.approx(np.sqrt(3050.0))  # diffs 5, 95, 10 over 900, 905, 1000, 1010
    assert got["lite_hr_mean_last60"] == pytest.approx(63.0927, abs=1e-4)


def test_all_twenty_app_lite_features_are_registered():
    assert set(sf.APP_LITE_FEATURES) <= set(features.REGISTRY)
    assert len(LITE_MV) == 9 and len(LITE_BEAT) == 11
    assert features.is_app_full("motion_linmag_mean_pre")
    assert not features.is_app_full("lite_hr_mean_pre")


# 2. causality ----------------------------------------------------------------------------------------------------


def test_app_lite_features_at_t_ignore_samples_at_or_after_t():
    start = _utc("2026-12-01T10:00:00")
    cut = start + pd.Timedelta(seconds=300)
    ibi, motion = _random_samples(start, 600, seed=4)
    tail_ibi, tail_motion = _random_samples(cut, 300, seed=5)
    altered = _recording(
        ibi=pd.concat([ibi[ibi["ts"] < cut], tail_ibi], ignore_index=True),
        motion=pd.concat([motion[motion["ts"] < cut], tail_motion], ignore_index=True),
    )
    grid = pd.DatetimeIndex([start + pd.Timedelta(seconds=s) for s in range(150, 541, 30)])
    names = [*LITE_MV, *LITE_BEAT]
    original = compute_features(names, FeatureContext(_recording(ibi=ibi, motion=motion), grid, 150.0, CFG))
    changed = compute_features(names, FeatureContext(altered, grid, 150.0, CFG))
    steps = grid[grid <= cut]
    pd.testing.assert_frame_equal(original.loc[steps], changed.loc[steps])


def test_app_lite_block_over_one_day_is_fast():
    start = _utc("2026-12-01T00:00:00")
    ibi, motion = _random_samples(start, 86_400, seed=6)
    rec = _recording(ibi=ibi, motion=motion)
    grid = pd.date_range(start, periods=2880, freq="30s")
    began = time.perf_counter()
    frame = compute_features(list(sf.APP_LITE_FEATURES), FeatureContext(rec, grid, 150.0, CFG))
    elapsed = time.perf_counter() - began
    assert frame.shape == (2880, 20)
    assert elapsed < 5.0, f"{elapsed:.2f} s for one day"


# 3. model files and logits ---------------------------------------------------------------------------------------


def test_v1_logits_match_the_hand_computed_example_with_hr_excess_and_imputation():
    spec = from_dict(V1_EXCESS)
    assert spec.name == "toy"
    assert spec.feature_order == ["lite_hr_mean_pre", "lite_mv_mean_pre", "lite_hr_mean_pre_excess"]
    X = pd.DataFrame({"lite_hr_mean_pre": [80.0, np.nan], "lite_mv_mean_pre": [np.nan, 0.4]})
    # row 1: excess = 80 - (60 + 10 * 0.5) = 15; z = [1, -1, 3]; logit = -0.3 + 1 + 2 + 1.5
    # row 2: no heart rate, so no excess and the excess is imputed to 0; z = [0, 2, 0]; logit = -0.3 - 4
    np.testing.assert_allclose(logits(spec, X), [4.2, -4.3], rtol=0, atol=1e-12)


def test_v0_model_scores_without_imputation():
    spec = from_dict(V0)
    assert spec.format == "replay-logreg-v0"
    X = pd.DataFrame({"hr_mean": [80.0, np.nan], "rmssd": [40.0, 40.0], "motion_p90": [0.5, 0.5]})
    got = logits(spec, X)
    assert got[0] == pytest.approx(-2.5)
    assert math.isnan(got[1])


def test_logits_match_safe_ml_score_from_spec_when_it_exists():
    import safe_ml

    if not hasattr(safe_ml, "score_from_spec"):
        pytest.skip("safe_ml.score_from_spec is not in src/safe_ml.py yet")
    from_dict(V1_EXCESS)
    X = pd.DataFrame({"lite_hr_mean_pre": [80.0, np.nan], "lite_mv_mean_pre": [np.nan, 0.4]})
    probabilities = 1.0 / (1.0 + np.exp(-logits(from_dict(V1_EXCESS), X)))
    np.testing.assert_allclose(probabilities, safe_ml.score_from_spec(V1_EXCESS, X), rtol=0, atol=1e-9)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"input_features": ["lite_hr_mean_pre", "no_such_feature"]}, "no_such_feature"),
        ({"scaler_scale": [10.0, 0.0]}, "scale"),
        ({"threshold": 1.0}, "threshold"),
        ({"impute_median": [70.0]}, "impute_median"),
        ({"feature_order": ["lite_rmssd_pre", "lite_hr_mean_pre"]}, "feature_order"),
        ({"person_baseline": {"columns": ["lite_hr_mean_pre"]}}, "lite_hr_mean_pre_pdev"),
        ({"input_features": ["lite_hr_mean_pre", "lite_rmssd_pre_pdev"]}, "_pdev"),
        ({"hr_excess": {"hr_cols": ["lite_hr_mean_pre"], "motion_cols": ["lite_mv_mean_pre"],
                        "motion_impute": {"lite_mv_mean_pre": 0.5},
                        "regressions": {"lite_hr_mean_pre": {"intercept": 60.0, "coef": {"lite_mv_mean_pre": 1.0}}}}},
         "hr_excess feature"),
        ({"hr_excess": {"hr_cols": ["lite_hr_mean_pre"], "motion_cols": ["lite_rmssd_pre"],
                        "motion_impute": {"lite_rmssd_pre": 40.0},
                        "regressions": {"other": {"intercept": 60.0, "coef": {"lite_rmssd_pre": 1.0}}}}},
         "hr_excess.regressions"),
        ({"format_version": 2}, "format_version"),
    ],
)
def test_load_errors_name_the_key_or_feature(changes, message):
    with pytest.raises(ValueError, match=message):
        from_dict({**V1_PLAIN, **changes})


def test_app_full_names_are_accepted_at_load():
    spec = from_dict({**V1_PLAIN, "input_features": ["lite_hr_mean_pre", "motion_linmag_mean_pre"],
                      "impute_median": [70.0, 0.0], "scaler_mean": [70.0, 0.0], "scaler_scale": [10.0, 1.0],
                      "coef": [1.0, 1.0]})
    assert spec.base_features == ["lite_hr_mean_pre", "motion_linmag_mean_pre"]


def test_v1_accepts_the_name_and_scaler_aliases():
    dropped = ("model", "input_features", "scaler_mean", "scaler_scale")
    renamed = {key: value for key, value in V1_PLAIN.items() if key not in dropped}
    spec = from_dict({**renamed, "name": "renamed", "features": V1_PLAIN["input_features"],
                      "scaler": {"mean": [70.0, 40.0], "scale": [10.0, 10.0]}})
    assert spec.name == "renamed"
    assert spec.input_features == ["lite_hr_mean_pre", "lite_rmssd_pre"]
    assert spec.scaler_mean.tolist() == [70.0, 40.0]


def test_v1_config_section_and_person_baseline_block_are_checked():
    with pytest.raises(ValueError, match="pdev_mode"):
        ReplayConfig.from_dict({"model": {"pdev_mode": "running"}})
    assert ReplayConfig().model.pdev_mode == "survey_moments"
    assert ReplayConfig().model.pdev_refresh_min == 60.0


def test_pdev_record_defaults_to_on_wrist_and_accepts_all():
    assert ReplayConfig().model.pdev_record == "on_wrist"
    assert ReplayConfig.from_dict({"model": {"pdev_record": "all"}}).model.pdev_record == "all"
    with pytest.raises(ValueError, match="pdev_record"):
        ReplayConfig.from_dict({"model": {"pdev_record": "worn"}})
    with pytest.raises(ValueError, match="min_prior"):
        from_dict({**V1_PLAIN, "input_features": ["lite_hr_mean_pre", "lite_hr_mean_pre_pdev"],
                    "impute_median": [70.0, 0.0], "scaler_mean": [70.0, 0.0], "scaler_scale": [10.0, 1.0],
                    "coef": [1.0, 1.0], "person_baseline": {"columns": ["lite_hr_mean_pre"], "min_prior": 0}})


# 4. person baselines ---------------------------------------------------------------------------------------------


def test_survey_mode_equals_safe_ml_causal_baseline():
    import safe_ml

    rng = np.random.default_rng(7)
    n = 60
    moments = _utc("2026-12-01T09:00:00") + pd.to_timedelta(np.arange(n) * 25, unit="min")
    values = rng.normal(size=n)
    values[::7] = np.nan
    frame = pd.DataFrame({"group_id": "p", "emotion_ts": moments, "c": values})
    expected = safe_ml.add_person_baseline_causal(frame, ["c"])[0]["c_pdev"].to_numpy(dtype=float)
    # the moments are read at their own times and known there (RANDOM), so the replay sees the training sequence
    got = pdev.deviation(values, to_ns(moments), pdev.survey_moments(_survey_frame(moments), 0), values,
                         mode="survey_moments", min_prior=5, refresh_ns=3_600_000_000_000)
    np.testing.assert_allclose(got, expected, rtol=0, atol=1e-9, equal_nan=True)


def test_survey_mode_respects_min_prior_and_uses_only_earlier_moments():
    values = np.arange(1, 9, dtype=float)  # step i holds i + 1
    grid = to_ns(pd.DatetimeIndex([_utc("2026-12-01T09:00:00") + pd.Timedelta(minutes=5 * i) for i in range(8)]))
    got = pdev.deviation(values, grid, (grid, grid), values, mode="survey_moments", min_prior=5,
                         refresh_ns=TEN_MIN_NS)
    assert np.isnan(got[:5]).all()
    assert got[5:].tolist() == pytest.approx([3.0, 3.5, 4.0])  # medians of 1..5, 1..6, 1..7


def test_survey_moments_use_ref_at_as_value_time_and_prompted_at_when_there_is_no_ref():
    prompted = [_utc("2026-12-01T10:00:00")]
    ref = [_utc("2026-12-01T10:05:00")]
    value, known = pdev.survey_moments(_survey_frame(prompted), alert_known_delay_ns(CFG))
    assert value.tolist() == known.tolist() == to_ns(pd.DatetimeIndex(prompted)).tolist()
    value, known = pdev.survey_moments(_survey_frame(prompted, ref), alert_known_delay_ns(CFG))
    assert value.tolist() == to_ns(pd.DatetimeIndex(ref)).tolist()
    assert known.tolist() == to_ns(pd.DatetimeIndex(ref)).tolist()  # RANDOM: known at its value time


def test_survey_moments_known_times_by_trigger_and_no_other_or_untimed_rows():
    rows = [
        ("RANDOM", "2026-12-01T10:00:00Z", "2026-12-01T10:00:20Z"),  # known at ref_at
        ("MANUAL", "2026-12-01T11:00:00Z", None),  # known at ref_at
        ("ALERT", "2026-12-01T10:00:00Z", "2026-12-01T10:04:00Z"),  # known at its prompt
        ("ALERT", "2026-12-01T12:00:00Z", None),  # silent: known at ref_at + 90 s + 300 s
        ("OTHER", "2026-12-01T13:00:00Z", None),  # not used
        ("RANDOM", None, "2026-12-01T14:00:00Z"),  # no time: not used
    ]
    value, known = pdev.survey_moments(_moments_frame(rows), alert_known_delay_ns(CFG))
    assert alert_known_delay_ns(CFG) == 390 * 1_000_000_000
    assert value.tolist() == to_ns(pd.DatetimeIndex(["2026-12-01T10:00:00Z", "2026-12-01T11:00:00Z",
                                                     "2026-12-01T10:00:00Z", "2026-12-01T12:00:00Z"])).tolist()
    assert known.tolist() == to_ns(pd.DatetimeIndex(["2026-12-01T10:00:00Z", "2026-12-01T11:00:00Z",
                                                     "2026-12-01T10:04:00Z", "2026-12-01T12:06:30Z"])).tolist()


@pytest.mark.parametrize(("trigger", "prompted", "first_counted"), [
    ("RANDOM", "2026-12-01T10:00:20Z", "2026-12-01T10:00:30Z"),  # known at ref_at: the next step
    ("MANUAL", None, "2026-12-01T10:00:30Z"),
    ("ALERT", "2026-12-01T10:04:00Z", "2026-12-01T10:04:30Z"),  # known at its prompt, not at the episode start
    ("ALERT", None, "2026-12-01T10:07:00Z"),  # silent: known at ref_at + 390 s, so the step at 10:06:30 is not in
])
def test_a_moment_counts_for_the_steps_after_the_app_holds_it(trigger, prompted, first_counted):
    grid = to_ns(pd.DatetimeIndex([_utc("2026-12-01T10:00:00") + pd.Timedelta(seconds=30 * i) for i in range(30)]))
    values = np.full(30, 8.0)
    moment = _moments_frame([(trigger, "2026-12-01T10:00:00Z", prompted)])
    got = pdev.deviation(values, grid, pdev.survey_moments(moment, alert_known_delay_ns(CFG)), np.array([5.0]),
                         mode="survey_moments", min_prior=1, refresh_ns=TEN_MIN_NS)
    counted = grid >= to_ns(pd.DatetimeIndex([first_counted]))[0]
    assert np.isnan(got[~counted]).all()
    assert got[counted] == pytest.approx(3.0)  # 8 - 5


def test_an_other_moment_is_never_used():
    grid = to_ns(pd.DatetimeIndex([_utc("2026-12-01T10:00:00") + pd.Timedelta(seconds=30 * i) for i in range(10)]))
    moment = _moments_frame([("OTHER", "2026-12-01T10:00:00Z", None)])
    got = pdev.deviation(np.full(10, 8.0), grid, pdev.survey_moments(moment, alert_known_delay_ns(CFG)), np.array([5.0]),
                         mode="survey_moments", min_prior=1, refresh_ns=TEN_MIN_NS)
    assert np.isnan(got).all()


def test_a_moment_value_is_the_feature_at_its_own_ref_at_not_at_the_grid_step():
    rng = np.random.default_rng(11)
    ibi = rng.integers(750, 900, size=900)  # beats about 0.8 s apart from 09:50, so every look-back is full
    ts = (_utc("2026-12-01T09:50:00") + pd.to_timedelta(np.cumsum(ibi), unit="ms")).tz_localize(None)
    rec = _recording(ibi=_ibi_frame(ts, ibi, np.zeros(900)))
    detector = LogRegDetector(from_dict(STRESS_V1), CFG)
    names = ["lite_hr_mean_pre", "lite_rmssd_pre"]
    grid = pd.DatetimeIndex([_utc("2026-12-01T10:00:00") + pd.Timedelta(seconds=30 * i) for i in range(2)])
    moment = to_ns(pd.DatetimeIndex([_utc("2026-12-01T10:00:20")]))  # 20 s after the grid step at 10:00:00
    got = detector._moment_values(FeatureContext(rec, grid, detector.lookback_s, CFG), moment, names)
    exact = compute_features(names, FeatureContext(rec, pd.DatetimeIndex(pd.to_datetime(moment, unit="ns", utc=True)),
                                                   detector.lookback_s, CFG))
    on_grid = compute_features(names, FeatureContext(rec, grid, detector.lookback_s, CFG))
    for name in names:
        assert got[name][0] == pytest.approx(exact[name].iloc[0])
        assert got[name][0] != pytest.approx(on_grid[name].iloc[0])


def test_steps_mode_takes_the_median_of_earlier_steps_at_each_refresh():
    values = np.arange(40, dtype=float)
    grid = to_ns(pd.DatetimeIndex([_utc("2026-12-01T10:00:00") + pd.Timedelta(seconds=30 * i) for i in range(40)]))
    refresh_ns = 300 * 1_000_000_000  # every 10 steps
    got = pdev.deviation(values, grid, None, None, mode="steps", min_prior=5, refresh_ns=refresh_ns)
    assert np.isnan(got[:10]).all()
    assert got[10] == pytest.approx(10 - 4.5)  # refresh at step 10: median of steps 0..9
    assert got[25] == pytest.approx(25 - 9.5)  # refresh at step 20: median of steps 0..19


REFRESH_NS = 300 * 1_000_000_000  # steps mode: every 10 steps


def _steps_grid(n: int) -> np.ndarray:
    return to_ns(pd.DatetimeIndex([_utc("2026-12-01T10:00:00") + pd.Timedelta(seconds=30 * i) for i in range(n)]))


def test_record_none_or_all_true_is_the_old_steps_rule():
    values = np.random.default_rng(21).normal(size=40)
    grid = _steps_grid(40)
    kwargs = {"mode": "steps", "min_prior": 5, "refresh_ns": REFRESH_NS}
    old = pdev.deviation(values, grid, None, None, **kwargs)
    assert np.isnan(old[:10]).all() and old[10] == pytest.approx(values[10] - np.median(values[:10]))
    np.testing.assert_array_equal(pdev.deviation(values, grid, None, None, record=None, **kwargs), old)
    np.testing.assert_array_equal(
        pdev.deviation(values, grid, None, None, record=np.ones(40, dtype=bool), **kwargs), old)


def test_off_wrist_values_never_feed_a_median_but_still_get_a_deviation():
    values = np.random.default_rng(22).normal(size=60)
    grid = _steps_grid(60)
    record = np.ones(60, dtype=bool)
    record[[3, 4, 12, 27, 35, 36, 50]] = False
    junk = np.where(record, values, 1e6)
    other = np.where(record, values, -3.5)
    kwargs = {"mode": "steps", "min_prior": 3, "refresh_ns": REFRESH_NS, "record": record}
    got = pdev.deviation(junk, grid, None, None, **kwargs)
    np.testing.assert_allclose(got[record], pdev.deviation(other, grid, None, None, **kwargs)[record], equal_nan=True)
    median = pdev.baseline(junk, grid, None, None, **kwargs)
    np.testing.assert_allclose(got[~record], junk[~record] - median[~record], equal_nan=True)
    later = np.arange(60) >= 10
    assert np.isfinite(got[~record & later]).all()
    everyone = pdev.deviation(junk, grid, None, None, mode="steps", min_prior=3, refresh_ns=REFRESH_NS)
    assert not np.allclose(everyone[record & later], got[record & later], equal_nan=True)  # the old rule does see them


def test_min_prior_counts_recorded_finite_values_only():
    values = np.arange(30, dtype=float)
    grid = _steps_grid(30)
    record = np.zeros(30, dtype=bool)
    record[:5] = True  # five recorded steps before the refresh at step 10; the others are off the wrist
    kwargs = {"mode": "steps", "refresh_ns": REFRESH_NS, "record": record}
    got = pdev.deviation(values, grid, None, None, min_prior=5, **kwargs)
    assert got[10] == pytest.approx(10 - 2.0)  # median of steps 0..4
    assert np.isnan(pdev.deviation(values, grid, None, None, min_prior=6, **kwargs)[10:]).all()
    # without a record the ten steps before the refresh count, so min_prior 6 is met
    everyone = pdev.deviation(values, grid, None, None, mode="steps", min_prior=6, refresh_ns=REFRESH_NS)
    assert everyone[10] == pytest.approx(10 - 4.5)


def test_a_refresh_inside_an_unrecorded_run_uses_the_recorded_steps_before_it():
    values = np.random.default_rng(23).normal(size=40)
    grid = _steps_grid(40)
    record = np.ones(40, dtype=bool)
    record[8:15] = False  # an off-wrist run around the refresh at step 10
    got = pdev.deviation(values, grid, None, None, mode="steps", min_prior=5, refresh_ns=REFRESH_NS, record=record)
    assert got[10] == pytest.approx(values[10] - np.median(values[:8]))  # refresh at 10: steps 0..7 are recorded
    assert got[12] == pytest.approx(values[12] - np.median(values[:8]))  # an off-wrist step in the same slot
    assert got[20] == pytest.approx(values[20] - np.median(values[np.r_[0:8, 15:20]]))  # refresh at 20


def test_person_baselines_are_causal_in_both_modes():
    rng = np.random.default_rng(8)
    grid = to_ns(pd.DatetimeIndex([_utc("2026-12-01T10:00:00") + pd.Timedelta(seconds=30 * i) for i in range(60)]))
    moments = grid[::5]
    values = rng.normal(size=60)
    changed = values.copy()
    changed[30:] = rng.normal(size=30) * 10
    refresh_ns = 300 * 1_000_000_000
    known = (moments, moments)  # every moment is known at its own time
    for mode in ("survey_moments", "steps"):
        kwargs = {"mode": mode, "min_prior": 3, "refresh_ns": refresh_ns}
        before = pdev.deviation(values, grid, known, values[::5], **kwargs)
        after = pdev.deviation(changed, grid, known, changed[::5], **kwargs)
        np.testing.assert_allclose(before[:30], after[:30], rtol=0, atol=1e-12, equal_nan=True)


# 5. the detector -------------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def synth_day(tmp_path_factory):
    folder = tmp_path_factory.mktemp("day") / "person"
    truth = replay_synth.write_recording(folder, seed=3, n_days=1)
    return load_recording(folder), truth


def _utc_local(hhmm: str) -> pd.Timestamp:
    return pd.Timestamp(f"2026-12-01 {hhmm}", tz="Europe/Warsaw").tz_convert("UTC")


def test_stress_model_fires_in_episode_one_and_stays_silent_at_rest(synth_day):
    rec, truth = synth_day
    stream = build_stream(rec, CFG)
    detector = LogRegDetector(from_dict(STRESS_V1), CFG)
    out = detector.run(rec, stream)
    ep_lo, ep_hi = truth.stress[0]
    assert out.loc[ep_lo + pd.Timedelta(minutes=3): ep_hi, "fire"].any()
    assert not out.loc[_utc_local("07:30"): _utc_local("09:30"), "fire"].any()
    events = detector.events(rec, stream)["t"]
    assert ((events >= ep_lo) & (events <= ep_hi)).sum() >= 1
    assert ((events >= _utc_local("07:30")) & (events <= _utc_local("09:30"))).sum() == 0


def test_steps_without_the_watch_get_no_score_and_no_alert(synth_day):
    rec, _ = synth_day
    gap_lo, gap_hi = _utc_local("09:00"), _utc_local("09:10")
    ibi_gap = (rec.ibi["ts"] >= gap_lo) & (rec.ibi["ts"] < gap_hi)
    motion_gap = (rec.motion["ts"] >= gap_lo) & (rec.motion["ts"] < gap_hi)
    gapped = dataclasses.replace(rec, ibi=rec.ibi[~ibi_gap], motion=rec.motion[~motion_gap])
    stream = build_stream(gapped, CFG)
    out = LogRegDetector(from_dict(STRESS_V1), CFG).run(gapped, stream)
    unworn = out.loc[_utc_local("09:00:30"): _utc_local("09:10:00")]
    assert not stream.loc[unworn.index, "worn"].any()
    assert unworn["score"].isna().all()
    assert not unworn["fire"].any()
    assert np.isfinite(out.loc[_utc_local("09:10:30"), "score"])  # worn again


def _pdev_spec():
    return from_dict({
        **STRESS_V1,
        "model": "pdev_v1",
        "input_features": ["lite_hr_mean_pre", "lite_rmssd_pre", "lite_mv_mean_pre", "lite_hr_mean_pre_pdev"],
        "impute_median": [68.0, 42.0, 0.02, 6.0, 0.0],
        "scaler_mean": [68.0, 42.0, 0.02, 6.0, 0.0], "scaler_scale": [8.0, 10.0, 0.05, 4.0, 4.0],
        "coef": [1.2, -1.5, -0.2, 0.8, 0.5],
        "person_baseline": {"columns": ["lite_hr_mean_pre"], "min_prior": 5},
    })


def test_person_baseline_model_runs_in_both_modes_on_the_synthetic_day(synth_day):
    rec, _ = synth_day
    spec = _pdev_spec()
    stream = build_stream(rec, CFG)
    for mode in ("survey_moments", "steps"):
        cfg = ReplayConfig.from_dict({"model": {"pdev_mode": mode, "pdev_record": "all"}})
        out = LogRegDetector(spec, cfg).run(rec, stream)
        late = out.loc[_utc_local("11:00"): _utc_local("12:00")]
        assert late["logit"].notna().all(), mode


def test_on_wrist_steps_refuse_a_recording_without_raw_files(synth_day):
    rec, _ = synth_day
    no_raw = dataclasses.replace(rec, raw=None)
    stream = build_stream(no_raw, CFG)
    spec = _pdev_spec()
    on_wrist = ReplayConfig.from_dict({"model": {"pdev_mode": "steps", "pdev_record": "on_wrist"}})
    with pytest.raises(ReplayConfigError, match="needs raw watch files"):
        LogRegDetector(spec, on_wrist).run(no_raw, stream)
    every_step = ReplayConfig.from_dict({"model": {"pdev_mode": "steps", "pdev_record": "all"}})
    assert LogRegDetector(spec, every_step).run(no_raw, stream)["logit"].notna().any()


def test_variants_accept_model_specs():
    spec = from_dict(STRESS_V1)
    names = [detector.name for detector in build_variants(CFG, {"stress_v1": spec})]
    assert "stress_v1" in names and "stress_v1+mute+persist+cooldown+personal" in names
    with pytest.raises(ValueError, match="ghost"):
        build_variants(ReplayConfig.from_dict({"variants": [{"name": "x", "detector": "model:ghost"}]}),
                       {"stress_v1": spec})

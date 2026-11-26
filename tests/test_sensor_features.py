"""Feature functions on SYNTHETIC sensor windows with known truth. No data is read."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import sensor_features as sf  # noqa: E402

EMOTION = pd.Timestamp("2026-01-05 10:00:00")
START = EMOTION - pd.Timedelta(seconds=150)  # the window is -150 s .. +150 s around the emotion
SENSORS = ("ACC", "GRAV", "GYR", "HRM", "HRM_RAW", "PRESSURE", "LIGHT", "PEDOMETER")


def _grid(n, period_s):
    return pd.date_range(START, periods=n, freq=pd.Timedelta(seconds=period_s))


def _at(seconds):
    """A timestamp at the given seconds relative to the emotion."""
    return EMOTION + pd.Timedelta(seconds=seconds)


def synthetic_window(hz=1.2, seed=0) -> dict:
    """A realistic 300 s window: still wrist, PPG sine at hz (1.2 Hz = 72 bpm), steady pressure drift."""
    rng = np.random.default_rng(seed)
    grav = np.column_stack([rng.normal(0, 0.02, 15001), rng.normal(0, 0.02, 15001),
                            9.81 + rng.normal(0, 0.02, 15001)])
    idx50 = _grid(15001, 0.02)
    acc = pd.DataFrame(grav + rng.normal(0, 0.05, (15001, 3)), index=idx50, columns=list("xyz"))
    return {
        "ACC": acc,
        "GRAV": pd.DataFrame(grav, index=idx50, columns=list("xyz")),
        "GYR": pd.DataFrame(rng.normal(0, 0.01, (15001, 3)), index=idx50, columns=list("xyz")),
        "HRM": pd.DataFrame({"v1": 70 + rng.normal(0, 2, 3751), "v2": rng.normal(0.5, 0.1, 3751),
                             "v3": rng.normal(10, 1, 3751), "v4": rng.normal(20, 1, 3751)},
                            index=_grid(3751, 0.08)),
        "HRM_RAW": pd.DataFrame({"light_intensity": np.sin(2 * np.pi * hz * np.arange(7501) * 0.04)
                                 + rng.normal(0, 0.05, 7501)}, index=_grid(7501, 0.04)),
        "PRESSURE": pd.DataFrame({f"v{i}": 1013.0 + i + 0.2 * np.arange(301) / 60
                                  + rng.normal(0, 0.01, 301) for i in range(1, 5)},
                                 index=_grid(301, 1.0)),
        "LIGHT": pd.DataFrame({"light_level": 100 + rng.normal(0, 5, 301)}, index=_grid(301, 1.0)),
        "PEDOMETER": pd.DataFrame({
            "steps": [100.0, 150.0, 200.0, 260.0], "walking_steps": [90.0, 140.0, 150.0, 190.0],
            "running_steps": [0.0, 0.0, 5.0, 5.0], "speed": [1.1, 1.2, 1.0, 1.3],
            "distance": [70.0, 100.0, 130.0, 170.0], "calories": [5.0, 8.0, 11.0, 15.0],
            "freq": [1.5, 1.6, 1.4, 1.7], "state": [1.0, 1.0, 2.0, 2.0]},
            index=pd.DatetimeIndex([_at(-120), _at(-30), _at(60), _at(120)])),
    }


def _shaking(window, scale_at, seed=1):
    """Replaces the ACC noise: scale_at(seconds from window start) gives the noise std per sample."""
    rng = np.random.default_rng(seed)
    acc = window["ACC"].copy()
    t = (acc.index - START).total_seconds().to_numpy()
    grav = window["GRAV"].to_numpy()
    acc[["x", "y", "z"]] = grav + rng.normal(0, 1, (len(t), 3)) * scale_at(t)[:, None]
    window["ACC"] = acc
    return window


def _ped(times_s, steps):
    """A pedometer frame with the given cumulative steps at the given seconds from the emotion."""
    frame = pd.DataFrame({c: np.zeros(len(times_s)) for c in sf.PED_COLUMNS},
                         index=pd.DatetimeIndex([_at(t) for t in times_s]))
    frame["steps"] = np.asarray(steps, dtype=float)
    return frame


def test_ppg_heart_rate_from_sine_wave():
    f = sf.window_features(synthetic_window(hz=1.2), EMOTION)
    assert abs(f["ppg_hr_mean_all"] - 72) < 3
    assert f["ppg_valid_ibi_frac_all"] > 0.9
    assert f["ppg_spectral_peak_ratio_all"] > 0.5


def test_constant_intervals_give_zero_sdnn():
    n = 7501  # 25 Hz pulses every 20 samples (0.8 s): every inter-beat interval is 800 ms
    pulses = np.exp(-0.5 * (((np.arange(n) % 20) - 10) / 1.5) ** 2)
    ppg = pd.DataFrame({"light_intensity": pulses}, index=_grid(n, 0.04))
    f = sf.ppg_features(ppg, emotion_ts=EMOTION)
    assert f["ppg_sdnn_all"] < 1.0
    assert abs(f["ppg_hr_mean_all"] - 75.0) < 0.5


def test_ppg_too_short_gives_nan():
    short = synthetic_window()["HRM_RAW"].iloc[:200]  # 8 s at 25 Hz: under the 10 s minimum run
    f = sf.ppg_features(short, emotion_ts=EMOTION)
    assert np.isnan(f["ppg_hr_mean_all"]) and np.isnan(f["ppg_spectral_peak_ratio_all"])


def test_ppg_two_second_gap_keeps_the_heart_rate():
    w = synthetic_window(hz=1.2)
    t = (w["HRM_RAW"].index - START).total_seconds()
    w["HRM_RAW"] = w["HRM_RAW"][~((t >= 100) & (t < 102))]  # a 2 s hole: two runs, no IBI across it
    f = sf.ppg_features(w["HRM_RAW"], emotion_ts=EMOTION)
    assert abs(f["ppg_hr_mean_all"] - 72) < 3
    assert f["ppg_n_beats_all"] > 300  # about 357 beats in 300 s, minus the two seconds


def test_still_wrist_has_no_activity_and_shaking_does():
    w = synthetic_window()
    still = sf.motion_features(w["ACC"], w["GRAV"], w["GYR"], EMOTION)
    assert still["motion_active_frac_all"] < 0.01
    w = _shaking(synthetic_window(), lambda t: np.full(len(t), 2.0))
    shaking = sf.motion_features(w["ACC"], w["GRAV"], w["GYR"], EMOTION)
    assert shaking["motion_active_frac_all"] > 0.8


def test_early_segment_is_the_range_from_minus_150_to_minus_90_seconds():
    w = _shaking(synthetic_window(), lambda t: np.where(t < 60, 2.0, 0.05))  # shaking at [-150, -90)
    f = sf.motion_features(w["ACC"], w["GRAV"], w["GYR"], EMOTION)
    assert f["motion_active_frac_early"] > 0.8
    assert f["motion_active_frac_post"] < 0.2  # still from -90 s on, so post (0..150 s) is quiet


def test_early_segment_uses_absolute_time_for_a_late_sensor():
    w = _shaking(synthetic_window(), lambda t: np.where(t < 60, 2.0, 0.05))
    late = w["ACC"][w["ACC"].index >= _at(-120)]  # this sensor starts at -120 s
    full_f = sf.motion_features(w["ACC"], w["GRAV"], w["GYR"], EMOTION)
    late_f = sf.motion_features(late, w["GRAV"], w["GYR"], EMOTION)
    assert full_f["motion_active_frac_early"] > 0.8
    # The early range is [-150, -90) for every sensor: [-120, -90) is shaking, so the late one is busy too.
    # With "the first 60 s of each sensor" it would be [-120, -60), half still, and read about 0.5.
    assert late_f["motion_active_frac_early"] > 0.8


def test_linear_magnitude_does_not_depend_on_grav():
    w = synthetic_window()
    with_g = sf.motion_features(w["ACC"], w["GRAV"], w["GYR"], EMOTION)
    no_g = sf.motion_features(w["ACC"], None, w["GYR"], EMOTION)
    linear = [k for k in with_g if k.startswith(("motion_linmag", "motion_active", "motion_pre_minus"))]
    assert linear
    for k in linear:
        assert np.isclose(with_g[k], no_g[k], rtol=0, atol=1e-12, equal_nan=True), k
    assert np.isfinite(with_g["motion_wrist_z_mean_all"]) and np.isnan(no_g["motion_wrist_z_mean_all"])


def test_pressure_drift_slope_has_right_sign_and_size():
    f = sf.window_features(synthetic_window(), EMOTION)
    assert abs(f["pressure_v1_slope_all"] - 0.2) < 0.01  # 0.2 units per minute
    assert abs(f["pressure_v4_slope_post"] - 0.2) < 0.01


def test_segments_split_exactly_at_the_emotion_time():
    w = synthetic_window()
    idx = w["HRM"].index
    w["HRM"]["v1"] = 1.0 + (idx >= EMOTION).astype(float)  # 1 before the emotion, 2 from the emotion on
    f = sf.hrm_features(w["HRM"], EMOTION)
    assert f["hrm_v1_mean_pre"] == 1.0 and f["hrm_v1_std_pre"] == 0.0
    assert f["hrm_v1_mean_post"] == 2.0  # the sample at the emotion time belongs to post


def test_hrm_column_names_are_sanitized():
    hrm = pd.DataFrame({"v<1d>": np.arange(1.0, 101.0), "v2": np.ones(100)},
                       index=_grid(100, 0.08)[:100])
    f = sf.hrm_features(hrm, EMOTION)
    assert "hrm_v_1d_mean_all" in f and "hrm_v2_valid_frac" in f
    assert all("<" not in k and ">" not in k for k in f)


def test_hrm_zeros_are_not_valid_values():
    values = np.where(np.arange(100) % 2 == 0, 0.0, 5.0)  # half zeros (no contact), half 5
    values[3] = np.nan
    hrm = pd.DataFrame({"v1": values, "v2": values}, index=_grid(100, 0.08))
    f = sf.hrm_features(hrm, EMOTION)
    assert f["hrm_v1_mean_all"] == 5.0 and f["hrm_v1_std_all"] == 0.0  # zeros left out of the stats
    assert f["hrm_v1_mean_pre"] == 5.0
    assert f["hrm_v1_zero_frac_all"] == 0.5  # shares of all samples, the NaN included in the base
    assert f["hrm_v1_nan_frac_all"] == 0.01
    assert f["hrm_v1_valid_frac"] == pytest.approx(0.49)


def test_pedometer_counts_positive_steps_with_a_baseline_and_skips_resets():
    ped = _ped([-140, -100, -60, 30, 100], [100, 150, 20, 60, 70])  # the counter resets at -60
    f = sf.pedometer_features(ped, EMOTION)
    assert f["ped_steps_gain_all"] == 100.0  # 50 + (reset skipped) + 40 + 10
    assert f["ped_steps_gain_pre"] == 50.0
    assert f["ped_steps_gain_post"] == 50.0  # the baseline is the sample at -60 (value 20)
    assert f["ped_missing"] == 0.0


def test_pedometer_single_sample_segment_and_empty_segment_are_zero_not_nan():
    single = sf.pedometer_features(_ped([-100, 60], [100, 130]), EMOTION)
    assert single["ped_steps_gain_pre"] == 0.0  # one sample and no baseline in the window
    assert single["ped_steps_gain_post"] == 30.0  # baseline -100 (value 100), then 130
    empty = sf.pedometer_features(_ped([-100, -50], [100, 140]), EMOTION)
    assert empty["ped_steps_gain_post"] == 0.0  # present, but no sample after the emotion
    assert empty["ped_steps_gain_pre"] == 40.0


def test_missing_light_and_pedometer_flag_and_nan_without_error():
    w = synthetic_window()
    w["LIGHT"], w["PEDOMETER"] = None, None
    f = sf.window_features(w, EMOTION)
    assert f["light_missing"] == 1.0 and f["ped_missing"] == 1.0
    assert np.isnan(f["light_mean_all"]) and np.isnan(f["ped_steps_gain_all"])
    assert f["missing_LIGHT"] == 1.0  # coverage covers the sensors with a known rate only
    assert f["err_LIGHT"] == 0.0 and f["err_PEDOMETER"] == 0.0
    assert f["err_light"] == 0.0 and f["err_pedometer"] == 0.0  # missing is not an error
    assert f["cov_LIGHT"] == 0.0 and f["cov_LIGHT_pre"] == 0.0


def test_empty_pedometer_counts_as_missing():
    w = synthetic_window()
    w["PEDOMETER"] = w["PEDOMETER"].iloc[:0]
    f = sf.window_features(w, EMOTION)
    assert f["ped_missing"] == 1.0 and np.isnan(f["ped_speed_mean_all"])


def test_missing_acc_is_not_an_error_but_the_linear_features_are_nan():
    w = synthetic_window()
    w["ACC"] = None
    f = sf.window_features(w, EMOTION)
    assert f["missing_ACC"] == 1.0 and f["err_ACC"] == 0.0 and f["err_motion"] == 0.0
    assert np.isnan(f["motion_linmag_mean_all"]) and np.isnan(f["motion_active_frac_all"])
    assert np.isfinite(f["motion_gyro_mean_all"]) and np.isfinite(f["motion_wrist_z_mean_all"])


def test_corrupt_acc_is_flagged_not_raised():
    w = synthetic_window()
    w["ACC"] = w["ACC"].rename(columns={"x": "a", "y": "b", "z": "c"})  # wrong columns
    f = sf.window_features(w, EMOTION)
    assert f["err_ACC"] == 1.0 and f["err_GRAV"] == 0.0 and f["err_GYR"] == 0.0
    assert f["err_motion"] == 1.0  # the block lost its input and is all NaN
    assert np.isnan(f["motion_linmag_mean_all"]) and np.isnan(f["motion_gyro_mean_all"])
    assert np.isfinite(f["ppg_hr_mean_all"])  # other blocks are unaffected


def test_block_with_input_that_ends_all_nan_is_flagged():
    w = synthetic_window()
    w["HRM_RAW"] = w["HRM_RAW"].iloc[:200]  # 8 s: too short for any beat feature
    f = sf.window_features(w, EMOTION)
    assert f["err_ppg"] == 1.0 and f["err_HRM_RAW"] == 0.0
    assert np.isnan(f["ppg_hr_mean_all"])
    assert f["err_motion"] == 0.0 and f["err_hrm"] == 0.0


def test_wrong_column_count_flags_hrm_and_removes_its_keys():
    w = synthetic_window()
    w["HRM"] = w["HRM"].iloc[:, :3]
    f = sf.window_features(w, EMOTION)
    assert f["err_HRM"] == 1.0
    assert not any(k.startswith("hrm_") for k in f)


def test_a_block_that_raises_is_flagged_and_nan():
    w = synthetic_window()
    w["HRM"]["v1"] = "not a number"  # the block cannot convert it: raises inside, so err_HRM = 1
    f = sf.window_features(w, EMOTION)
    assert f["err_HRM"] == 1.0 and f["err_hrm"] == 1.0 and not any(k.startswith("hrm_") for k in f)
    assert np.isfinite(f["ppg_hr_mean_all"]) and f["err_HRM_RAW"] == 0.0


def test_garbage_input_never_raises():
    f = sf.window_features(None, EMOTION)
    assert all(f[f"err_{s}"] == 1.0 for s in SENSORS)
    f = sf.window_features({"ACC": 5, "HRM_RAW": "x", "PEDOMETER": [1, 2]}, "not a time")
    assert f["err_ACC"] == 1.0 and f["err_HRM_RAW"] == 1.0 and f["err_PEDOMETER"] == 1.0


def test_no_emotion_time_gives_nan_pre_and_post_only():
    f = sf.window_features(synthetic_window(), None)
    assert np.isnan(f["motion_linmag_mean_pre"]) and np.isnan(f["hrm_v1_mean_post"])
    assert np.isnan(f["cov_ACC_pre"]) and np.isnan(f["ped_steps_gain_pre"])
    assert np.isfinite(f["motion_active_frac_all"]) and np.isfinite(f["hrm_v1_mean_all"])


def test_gap_in_ppg_shows_in_gapmax_and_coverage():
    w = synthetic_window()
    w["HRM_RAW"] = w["HRM_RAW"].drop(w["HRM_RAW"].index[1000:1100])  # 100 samples at 40 ms
    f = sf.coverage_features(w, EMOTION)
    assert abs(f["gapmax_HRM_RAW_s"] - 4.04) < 0.05
    assert abs(f["cov_HRM_RAW"] - 7401 / 7500) < 0.01
    assert abs(f["cov_ACC"] - 1.0) < 0.01 and f["missing_ACC"] == 0.0
    # the hole starts at -110 s, inside pre: 3650 of the 3750 pre samples are left
    assert abs(f["cov_HRM_RAW_pre"] - 3650 / 3750) < 0.01
    assert abs(f["gapmax_HRM_RAW_pre_s"] - 4.04) < 0.05


def test_full_window_keys_are_fixed_and_all_features_are_computed():
    w = synthetic_window()
    f1 = sf.window_features(w, EMOTION)
    f2 = sf.window_features(synthetic_window(), EMOTION)
    assert list(f1) == list(f2)
    assert len(f1) == 198
    assert all(isinstance(v, float) for v in f1.values())
    assert [k for k, v in f1.items() if np.isnan(v)] == []  # every feature is computable on a full window
    fixed = set(sf.window_features({}, EMOTION))  # the same keys, except the per-column HRM and pressure
    assert fixed <= set(f1)


# ---------------------------------------------------------------------------
# Causal mode, app-lite (what the watch app sends) and step7
# ---------------------------------------------------------------------------
def _same(a: dict, b: dict) -> None:
    """The same keys in the same order, and equal values (NaN equals NaN)."""
    assert list(a) == list(b)
    for k in a:
        assert np.isclose(a[k], b[k], rtol=0, atol=0, equal_nan=True), k


def _wild_after_the_moment(window: dict) -> dict:
    """A copy whose samples at or after the emotion time are replaced by wild values: strong shaking, another
    pulse rate, a heart-rate reading of 500, a pressure jump, a pedometer leap, a rotation burst."""
    rng = np.random.default_rng(5)
    out = {k: (v.copy() if isinstance(v, pd.DataFrame) else v) for k, v in window.items()}
    late = out["ACC"].index >= EMOTION
    out["ACC"].loc[late, ["x", "y", "z"]] = rng.normal(0, 8, (late.sum(), 3))
    late = out["HRM_RAW"].index >= EMOTION
    out["HRM_RAW"].loc[late, "light_intensity"] = 3 * np.sin(2 * np.pi * 2.4 * np.arange(late.sum()) * 0.04)
    late = out["HRM"].index >= EMOTION
    out["HRM"].loc[late, :] = 500.0
    late = out["PRESSURE"].index >= EMOTION
    out["PRESSURE"].loc[late, :] = out["PRESSURE"].loc[late, :] + 50
    late = out["PEDOMETER"].index >= EMOTION
    out["PEDOMETER"].loc[late, "steps"] = out["PEDOMETER"].loc[late, "steps"] + 1000
    late = out["GYR"].index >= EMOTION
    out["GYR"].loc[late, :] = out["GYR"].loc[late, :] * 10
    late = out["LIGHT"].index >= EMOTION
    out["LIGHT"].loc[late, "light_level"] = 1000.0
    return out


def _watch_acc(mags_by_second: list, only_first_sample=()) -> pd.DataFrame:
    """ACC as the watch's 25 Hz stream: second k (from START) holds 25 samples at k + j * 0.04 whose
    magnitude is mags_by_second[k][j], along (0.6, 0.8, 0). Seconds in only_first_sample keep one sample."""
    rows = []
    for k, mags in enumerate(mags_by_second):
        for j, m in enumerate(mags):
            if j and k in only_first_sample:
                continue
            rows.append((START + pd.Timedelta(seconds=k + j * 0.04), 0.6 * m, 0.8 * m, 0.0))
    return pd.DataFrame(rows, columns=["t", "x", "y", "z"]).set_index("t")


def test_the_default_mode_is_the_non_causal_one():
    w = synthetic_window(hz=1.2)
    _same(sf.window_features(w, EMOTION), sf.window_features(w, EMOTION, causal=False))
    _same(sf.ppg_features(w["HRM_RAW"], emotion_ts=EMOTION),
          sf.ppg_features(w["HRM_RAW"], emotion_ts=EMOTION, causal=False))
    args = (w["ACC"], w["GRAV"], w["GYR"], EMOTION)
    _same(sf.motion_features(*args), sf.motion_features(*args, causal=False))


def test_causal_features_ignore_everything_at_or_after_the_moment():
    w = synthetic_window(hz=1.2)
    wild = _wild_after_the_moment(w)
    _same(sf.step7_features(w, EMOTION), sf.step7_features(wild, EMOTION))
    _same(sf.window_features(w, EMOTION, causal=True), sf.window_features(wild, EMOTION, causal=True))


def test_the_default_mode_does_use_the_samples_after_the_moment():
    w = synthetic_window(hz=1.2)
    wild = _wild_after_the_moment(w)
    before = sf.motion_features(w["ACC"], w["GRAV"], w["GYR"], EMOTION)["motion_linmag_mean_pre"]
    after = sf.motion_features(wild["ACC"], wild["GRAV"], wild["GYR"], EMOTION)["motion_linmag_mean_pre"]
    assert before != after  # the zero-phase gravity filter looks ahead: the leak the causal mode removes


def test_causal_mode_leaves_the_callers_window_as_it_was():
    w = synthetic_window()
    lengths = {k: len(v) for k, v in w.items() if isinstance(v, pd.DataFrame)}
    sf.window_features(w, EMOTION, causal=True)
    assert {k: len(w[k]) for k in lengths} == lengths


def test_a_time_zone_mismatch_flags_the_sensors_instead_of_raising():
    aware = EMOTION.tz_localize("UTC")
    f = sf.window_features(synthetic_window(), aware, causal=True)
    assert f["err_ACC"] == 1.0 and f["err_HRM_RAW"] == 1.0
    lite = sf.app_lite_features(synthetic_window(), aware)
    assert lite["lite_err"] == 1.0 and np.isnan(lite["lite_hr_mean_pre"])


def test_pre_only_pattern_matches_the_pre_and_early_names():
    assert all(sf.PRE_ONLY.search(k) for k in
               ("motion_linmag_mean_pre", "gapmax_ACC_pre_s", "motion_active_frac_early"))
    assert not any(sf.PRE_ONLY.search(k) for k in ("motion_pre_minus_post", "ppg_hr_mean_post", "cov_ACC"))


def test_app_lite_motion_is_the_watch_reducer_on_25_hz_samples():
    mags = [9.8 + (0.02 if k % 2 == 0 else 0.5) * np.sin(0.7 * np.arange(25) + k) for k in range(150)]
    lite = sf.app_lite_features({"ACC": _watch_acc(mags)}, EMOTION)
    variances = np.array([np.var(m) for m in mags])  # population variance of each clock second
    assert abs(lite["lite_mv_mean_pre"] - variances.mean()) < 1e-9
    assert abs(lite["lite_mv_p90_pre"] - np.percentile(variances, 90)) < 1e-9
    assert lite["lite_mv_active_frac_pre"] == 0.5  # the 75 seconds with a std above 0.1 m/s^2
    assert lite["lite_mv_cov_pre"] == 1.0  # 150 of 150 seconds


def test_a_second_with_one_sample_has_variance_zero():
    mags = [9.8 + 0.5 * np.sin(0.7 * np.arange(25) + k) for k in range(150)]
    lite = sf.app_lite_features({"ACC": _watch_acc(mags, only_first_sample=(149,))}, EMOTION)
    variances = np.array([np.var(m) for m in mags])
    variances[149] = 0.0  # the last second before the moment has one sample
    assert abs(lite["lite_mv_mean_pre"] - variances.mean()) < 1e-9
    assert lite["lite_mv_cov_pre"] == 1.0


def test_app_lite_heart_rate_and_activity_on_the_sine_window():
    lite = sf.app_lite_features(synthetic_window(hz=1.2), EMOTION)
    assert abs(lite["lite_hr_mean_pre"] - 72) < 2
    assert lite["lite_err"] == 0.0
    still = sf.app_lite_features(synthetic_window(), EMOTION)["lite_mv_active_frac_pre"]
    shaking = _shaking(synthetic_window(), lambda t: np.full(len(t), 2.0))
    assert still < sf.app_lite_features(shaking, EMOTION)["lite_mv_active_frac_pre"]


def test_app_lite_beats_are_the_causal_ppg_features():
    w = synthetic_window(hz=1.2)
    lite = sf.app_lite_features(w, EMOTION)
    causal = sf.window_features(w, EMOTION, causal=True)
    pairs = [("lite_hr_mean_pre", "ppg_hr_mean_pre"), ("lite_hr_std_pre", "ppg_hr_std_pre"),
             ("lite_sdnn_pre", "ppg_sdnn_pre"), ("lite_rmssd_pre", "ppg_rmssd_pre"),
             ("lite_pnn50_pre", "ppg_pnn50_pre"), ("lite_valid_ibi_frac_pre", "ppg_valid_ibi_frac_pre"),
             ("lite_n_beats_pre", "ppg_n_beats_pre")]
    for lite_key, ppg_key in pairs:
        assert np.isclose(lite[lite_key], causal[ppg_key], rtol=0, atol=0, equal_nan=True), lite_key


def test_app_lite_and_step7_never_raise_and_keep_their_keys():
    wrong = synthetic_window()
    wrong["ACC"] = wrong["ACC"].rename(columns={"x": "a"})  # wrong columns: NaN block, not an error
    for pkl, ts in [(None, None), ({}, EMOTION), ({"ACC": None}, EMOTION),
                    ({"ACC": 5, "HRM_RAW": "x"}, "not a time"), (wrong, EMOTION)]:
        lite = sf.app_lite_features(pkl, ts)
        assert tuple(lite) == sf.APP_LITE_KEYS
        assert lite["lite_err"] == 0.0
        assert not any(k.endswith(("_all", "_post")) for k in sf.step7_features(pkl, ts))


def test_an_exception_inside_app_lite_gives_all_nan_and_the_error_flag():
    acc = pd.DataFrame({"x": ["a"] * 50, "y": ["b"] * 50, "z": ["c"] * 50}, index=_grid(50, 0.02))
    lite = sf.app_lite_features({"ACC": acc}, EMOTION)
    assert lite["lite_err"] == 1.0
    assert all(np.isnan(lite[k]) for k in sf.APP_LITE_KEYS if k != "lite_err")


def test_step7_keys_are_the_pre_keys_of_a_full_window_plus_the_app_lite_keys():
    full = sf.step7_features(synthetic_window(), EMOTION)
    assert not any(np.isnan(v) for v in full.values())  # every feature is computable on a full window
    fixed = [k for k in full if not k.startswith(("hrm_", "pressure_"))]  # the per-column names
    assert set(sf.step7_features(None, None)) == set(fixed)
    assert set(sf.APP_LITE_KEYS) <= set(fixed)

"""Raw adapter: app-full features from the watch's raw streams through sensor_features, the stream mapping, causality,
the lazy battery and the Q1 app-lite source check. Synthetic data only, written at run time."""

from __future__ import annotations

import dataclasses
import gzip
import json
import re
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

import replay_synth  # noqa: E402
import sensor_features as sf  # noqa: E402
from replay import cli, features, onwrist, raw_features  # noqa: E402
from replay.config import RawCfg, ReplayConfig  # noqa: E402
from replay.detectors import LogRegDetector  # noqa: E402
from replay.features import FeatureContext, compute_features  # noqa: E402
from replay.loader import load_recording  # noqa: E402
from replay.model_spec import from_dict, load_model  # noqa: E402
from replay.rawstore import RawStore  # noqa: E402
from replay.stream import build_stream, to_ns  # noqa: E402

PERSON = "person-R"
T0 = pd.Timestamp("2026-12-01T06:30:00Z")  # 07:30 Warsaw: the first raw minute of the synthetic day
SYNTH = RawCfg(hrm_source="hr", ppg_source="ppg", gyro_scale=1.0)  # the synthetic export carries the SDK heart rate
# stream (hr), the SDK ppg stream, and gyro values built for scale 1
CFG = ReplayConfig(raw=SYNTH)
ISO_STAMP = re.compile(r"\d{4}-\d{2}-\d{2}T")
LITE = list(raw_features.LITE_NAMES)
MODEL_APP_FULL = {
    "format": "thelpy-arousal-logreg", "format_version": 1, "model": "app_full_v1",
    "input_features": ["motion_linmag_mean_pre", "motion_gyro_mean_pre", "ppg_hr_mean_pre", "cov_ACC_pre"],
    "impute_median": [0.5, 0.05, 70.0, 1.0], "scaler_mean": [0.5, 0.05, 70.0, 1.0],
    "scaler_scale": [0.3, 0.05, 10.0, 0.1], "coef": [0.8, -0.4, 0.6, 0.0], "intercept": -0.5, "threshold": 0.5,
    "hr_excess": None, "person_baseline": None,
}


def _ms(stamp) -> int:
    return int(pd.Timestamp(stamp).value // 1_000_000)


def _rows(stream: str, stamps: pd.DatetimeIndex, *columns) -> list[tuple]:
    """Raw rows of one stream: one row per stamp, values taken from the given columns in order."""
    ms = stamps.as_unit("ns").asi8 // 1_000_000
    return [(stream, int(m), *(float(col[i]) for col in columns)) for i, m in enumerate(ms)]


def _store(tmp_path: Path, rows: list[tuple]) -> RawStore:
    """A RawStore over one export zip with one gzip CSV per minute of rows (row: stream, ts ms, v0, v1, ...)."""
    by_minute: dict[pd.Timestamp, list[tuple]] = {}
    for row in rows:
        by_minute.setdefault(pd.Timestamp(row[1], unit="ms", tz="UTC").floor("min"), []).append(row)
    tmp_path.mkdir(parents=True, exist_ok=True)
    zip_path = tmp_path / "thelpy-arousal-20261201T200000Z.zip"
    listing = []
    with zipfile.ZipFile(zip_path, "w") as archive:
        for number, (start, group) in enumerate(sorted(by_minute.items())):
            file_id = f"file-{number:04d}"
            path = f"raw/{_ms(start)}_{file_id}.csv.gz"
            lines = ["stream,ts," + ",".join(f"v{i}" for i in range(16))]
            for stream, ts_ms, *values in group:
                cells = [stream, str(ts_ms)] + [str(v) for v in values] + [""] * (16 - len(values))
                lines.append(",".join(cells))
            archive.writestr(path, gzip.compress(("\n".join(lines) + "\n").encode(), mtime=0))
            listing.append({"file_id": file_id, "window_start": start, "zip_no": 0, "path": path})
    return RawStore([zip_path], pd.DataFrame(listing))


def _steps(*seconds: float) -> pd.DatetimeIndex:
    return pd.DatetimeIndex([T0 + pd.Timedelta(seconds=s) for s in seconds])


@pytest.fixture(scope="module")
def hour_zip(tmp_path_factory):
    """One synthetic person whose raw watch minutes cover 07:30-08:30 Warsaw time (60 files)."""
    folder = tmp_path_factory.mktemp("hour") / PERSON
    truth = replay_synth.write_zip_export(folder, seed=3, n_exports=1, minutes_raw=60)
    return folder, truth


@pytest.fixture(scope="module")
def hour_rec(hour_zip):
    return load_recording(hour_zip[0])


def _hand_window(rec, t: pd.Timestamp) -> dict[str, pd.DataFrame]:
    """The training pkl of one step, built by hand from the raw samples in [t - 150 s, t)."""
    loaded = rec.raw.load(["acc", "gyr", "grav", "hr", "ppg"], t - pd.Timedelta(seconds=150), t)

    def naive(frame: pd.DataFrame) -> pd.DatetimeIndex:
        return pd.DatetimeIndex(frame["ts"].dt.tz_localize(None))

    hr = loaded["hr"]
    hrm = pd.DataFrame({"v1": hr["bpm"].to_numpy(), "v2": np.nan, "v3": np.nan, "v4": np.nan}, index=naive(hr))
    acc, gyr, grav, ppg = loaded["acc"], loaded["gyr"], loaded["grav"], loaded["ppg"]
    return {
        "ACC": pd.DataFrame(acc[["x", "y", "z"]].to_numpy(), index=naive(acc), columns=["x", "y", "z"]),
        "GYR": pd.DataFrame(gyr[["x", "y", "z"]].to_numpy(), index=naive(gyr), columns=["x", "y", "z"]),
        "GRAV": pd.DataFrame(grav[["x", "y", "z"]].to_numpy(), index=naive(grav), columns=["x", "y", "z"]),
        "HRM": hrm,
        "HRM_RAW": pd.DataFrame({"light_intensity": ppg["green"].to_numpy()}, index=naive(ppg)),
    }


# 1. configuration ---------------------------------------------------------------------------------------------------


def test_the_slice_is_exactly_the_training_window():
    assert raw_features.SLICE_S == sf.PRE_S == 150.0


def test_raw_defaults_are_the_documented_ones():
    raw = ReplayConfig().raw
    assert raw.gyro_scale == 57.2958 and raw.ppg_source == "ppg" and raw.hrm_source == "hra"
    assert raw.hrm_columns == ["v1", "v2", "v3", "v4"] and raw.hrm_column == "v1"
    assert raw.pressure_column == "v1" and raw.light_ffill_s == 300.0
    assert raw.cov_rescale is True and raw.field_rates == {"HRM": 1.0} and raw.every_steps == 1
    assert ReplayConfig.from_dict({"raw": {"ppg_source": "ppgr:v1"}}).raw.ppg_source == "ppgr:v1"


@pytest.mark.parametrize(
    "raw",
    [{"hrm_source": "polar"}, {"ppg_source": "ppgr:v16"}, {"gyro_scale": 0}, {"hrm_columns": ["v1", "v2", "v3"]},
     {"hrm_column": "v9"}, {"every_steps": 0}, {"field_rates": {"GPS": 1.0}}, {"light_ffill_s": -1}],
)
def test_raw_config_rejects_bad_values(raw):
    with pytest.raises(ValueError):
        ReplayConfig.from_dict({"raw": raw})


# 2. adapter parity with the training code -----------------------------------------------------------------------------


def test_adapter_equals_window_features_on_hand_built_windows(hour_rec):
    steps = _steps(200, 260, 400)
    expected = [sf.window_features(_hand_window(hour_rec, t), t.tz_localize(None), causal=True) for t in steps]
    names = [name for name in expected[0] if features.is_app_full(name)]
    unscaled = dataclasses.replace(SYNTH, cov_rescale=False)  # the rescale is the adapter's own rule (tested below)
    got = raw_features.app_full_table(hour_rec.raw, steps, names, unscaled)
    assert len(names) > 60
    for i, row in enumerate(expected):
        np.testing.assert_allclose([row[name] for name in names], got.iloc[i][names].to_numpy(float),
                                   rtol=0, atol=0, equal_nan=True)
    assert np.isfinite(got["motion_linmag_mean_pre"]).all()
    assert np.isfinite(got["ppg_hr_mean_pre"]).all()
    assert got["cov_PRESSURE_pre"].eq(0).all()  # the synthetic export has no pressure stream


def test_missing_streams_give_nan_and_the_adapter_flags_them(hour_rec):
    got = raw_features.app_full_table(hour_rec.raw, _steps(200), ["pressure_v1_slope_pre", "light_mean_pre",
                                                                   "ped_steps_gain_pre", "cov_LIGHT_pre"], SYNTH)
    assert got.iloc[0][["pressure_v1_slope_pre", "light_mean_pre", "ped_steps_gain_pre"]].isna().all()
    assert got.iloc[0]["cov_LIGHT_pre"] == 0


def test_every_steps_holds_the_last_computed_values(hour_rec):
    steps = _steps(200, 230, 260, 290)
    names = ["motion_linmag_mean_pre", "ppg_hr_mean_pre", "hrm_v1_mean_pre"]
    every = raw_features.app_full_table(hour_rec.raw, steps, names, SYNTH)
    held = raw_features.app_full_table(hour_rec.raw, steps, names, dataclasses.replace(SYNTH, every_steps=2))
    pd.testing.assert_frame_equal(held.iloc[[0, 2]], every.iloc[[0, 2]])
    pd.testing.assert_frame_equal(held.iloc[[1, 3]].reset_index(drop=True), every.iloc[[0, 2]].reset_index(drop=True),
                                  check_names=False)


def test_moment_values_are_computed_at_each_moment_whatever_every_steps_says(hour_rec):
    names = ["motion_linmag_mean_pre", "ppg_hr_mean_pre", "hrm_v1_mean_pre"]
    moments = to_ns(_steps(220, 270, 305))  # between grid steps, as survey moments are
    grid = _steps(200, 230, 260, 290)
    every_step = LogRegDetector(from_dict(MODEL_APP_FULL), CFG)
    every_third = LogRegDetector(from_dict(MODEL_APP_FULL),
                                 ReplayConfig(raw=dataclasses.replace(SYNTH, every_steps=3)))
    got = every_step._moment_values(FeatureContext(hour_rec, grid, 150.0, CFG), moments, names)
    held = every_third._moment_values(FeatureContext(hour_rec, grid, 150.0, every_third.cfg), moments, names)
    exact = compute_features(names, FeatureContext(hour_rec, _steps(220, 270, 305), 150.0, CFG))
    for name in names:
        np.testing.assert_array_equal(got[name], held[name])
        np.testing.assert_allclose(got[name], exact[name].to_numpy(float), rtol=0, atol=1e-12, equal_nan=True)


def test_one_hour_of_steps_cost_is_reported(hour_rec):
    steps = pd.DatetimeIndex([T0 + pd.Timedelta(seconds=200 + 30 * i) for i in range(100)])
    names = [name for name in raw_features.known_names(SYNTH) if features.is_app_full(name)]
    began = time.perf_counter()
    raw_features.app_full_table(hour_rec.raw, steps, names, SYNTH)
    per_step = (time.perf_counter() - began) / len(steps)
    assert per_step < 0.5, f"{per_step:.3f} s per step"


# 3. stream mappings -----------------------------------------------------------------------------------------------


def test_gyro_scale_multiplies_the_gyro_features(hour_rec):
    steps = _steps(200, 300)
    names = ["motion_gyro_mean_pre", "motion_gyro_std_pre"]
    one = raw_features.app_full_table(hour_rec.raw, steps, names, SYNTH)
    scaled = raw_features.app_full_table(hour_rec.raw, steps, names, dataclasses.replace(SYNTH, gyro_scale=57.2958))
    np.testing.assert_allclose(scaled.to_numpy(), one.to_numpy() * 57.2958, rtol=1e-12)


def test_hra_accuracy_zero_or_below_becomes_zero_bpm(tmp_path):
    t = T0 + pd.Timedelta(seconds=200)
    stamps = pd.DatetimeIndex([t - pd.Timedelta(seconds=150 - k) for k in range(150)])
    accuracy = np.where(np.arange(150) % 10 == 0, -1.0, np.where(np.arange(150) % 10 == 5, 0.0, 3.0))
    rows = _rows("hra", stamps, np.full(150, 70.0), accuracy)
    store = _store(tmp_path, rows)
    got = raw_features.app_full_table(store, _steps(200), ["hrm_v1_zero_frac_all", "hrm_v1_valid_frac",
                                                          "hrm_v1_mean_pre"], RawCfg(hrm_source="hra"))
    assert got.iloc[0]["hrm_v1_zero_frac_all"] == pytest.approx(0.2)  # 30 of 150 have accuracy <= 0
    assert got.iloc[0]["hrm_v1_valid_frac"] == pytest.approx(0.8)
    assert got.iloc[0]["hrm_v1_mean_pre"] == pytest.approx(70.0)


def test_sdk_bpm_zero_or_below_becomes_zero_and_status_is_not_used(tmp_path):
    t = T0 + pd.Timedelta(seconds=200)
    stamps = pd.DatetimeIndex([t - pd.Timedelta(seconds=150 - k) for k in range(150)])
    bpm = np.where(np.arange(150) % 10 == 0, 0.0, np.where(np.arange(150) % 10 == 5, -1.0, 70.0))
    rows = _rows("hr", stamps, bpm, np.full(150, 3.0))
    store = _store(tmp_path, rows)
    got = raw_features.app_full_table(store, _steps(200), ["hrm_v1_zero_frac_all", "hrm_v1_mean_pre"], SYNTH)
    assert got.iloc[0]["hrm_v1_zero_frac_all"] == pytest.approx(0.2)
    assert got.iloc[0]["hrm_v1_mean_pre"] == pytest.approx(70.0)


def test_heart_rate_and_pressure_use_only_the_configured_columns(tmp_path):
    t = T0 + pd.Timedelta(seconds=200)
    stamps = pd.DatetimeIndex([t - pd.Timedelta(seconds=150 - k) for k in range(150)])
    rows = _rows("hr", stamps, np.full(150, 70.0), np.full(150, 3.0))
    rows += _rows("prs", stamps, 1007.0 + 0.01 * np.arange(150))
    store = _store(tmp_path, rows)
    cfg = RawCfg(hrm_source="hr", hrm_column="v3", pressure_column="v2")
    names = ["hrm_v3_mean_pre", "hrm_v1_mean_pre", "pressure_v2_slope_pre", "pressure_v1_slope_pre"]
    got = raw_features.app_full_table(store, _steps(200), names, cfg).iloc[0]
    assert got["hrm_v3_mean_pre"] == pytest.approx(70.0)
    assert np.isnan(got["hrm_v1_mean_pre"])
    assert np.isfinite(got["pressure_v2_slope_pre"]) and got["pressure_v2_slope_pre"] > 0
    assert np.isnan(got["pressure_v1_slope_pre"])


def test_hrm_and_pressure_tables_have_four_columns_with_the_value_in_the_configured_one():
    ts = pd.DatetimeIndex(["2026-12-01 06:30:00", "2026-12-01 06:30:01"], tz="UTC")
    hra = pd.DataFrame({"ts": ts, "bpm": [70.0, 72.0], "accuracy": [3.0, -1.0]})
    prs = pd.DataFrame({"ts": ts, "hpa": [1007.4, 1007.5]})
    cfg = RawCfg(hrm_source="hra", hrm_column="v3", pressure_column="v4")
    hrm = raw_features._sensor_frame("HRM", {"hra": hra}, cfg)
    pressure = raw_features._sensor_frame("PRESSURE", {"prs": prs}, cfg)
    assert list(hrm.columns) == ["v1", "v2", "v3", "v4"] and list(pressure.columns) == ["v1", "v2", "v3", "v4"]
    assert hrm["v3"].tolist() == [70.0, 0.0]  # accuracy -1 is no contact
    assert hrm[["v1", "v2", "v4"]].isna().all().all()
    assert pressure["v4"].tolist() == [1007.4, 1007.5]
    assert pressure[["v1", "v2", "v3"]].isna().all().all()
    assert hrm.index.tz is None  # the naive UTC index of the training windows


def test_light_is_one_value_per_second_labelled_at_its_end_and_filled_for_a_bounded_time():
    base = pd.Timestamp("2026-12-01 06:00:00")  # naive UTC, like the training windows
    samples = pd.Series([5.0, 7.0, 9.0], index=pd.DatetimeIndex([base + pd.Timedelta(seconds=s)
                                                              for s in (10.2, 10.7, 20.1)]))
    light = raw_features.light_one_hz(samples, ffill_s=3)
    assert list(light.index) == [base + pd.Timedelta(seconds=s) for s in (11, 12, 13, 14, 21)]
    assert light["light_level"].tolist() == [7.0, 7.0, 7.0, 7.0, 9.0]


def test_pedometer_gain_sums_the_positive_steps_and_skips_a_reset(tmp_path):
    t = T0 + pd.Timedelta(seconds=200)
    stamps = pd.DatetimeIndex([t - pd.Timedelta(seconds=s) for s in (120, 100, 60, 20)])
    rows = _rows("stp", stamps, np.array([100.0, 110.0, 50.0, 125.0]))  # 110 -> 50 is a reset
    store = _store(tmp_path, rows)
    got = raw_features.app_full_table(store, _steps(200), ["ped_steps_gain_pre"], SYNTH)
    assert got.iloc[0]["ped_steps_gain_pre"] == pytest.approx(10.0 + 75.0)


def test_cov_rescale_turns_a_one_hertz_hr_into_the_training_share(hour_rec):
    steps = _steps(200)
    names = ["cov_HRM_pre"]
    on = raw_features.app_full_table(hour_rec.raw, steps, names, SYNTH).iloc[0, 0]
    off = raw_features.app_full_table(hour_rec.raw, steps, names,
                                      dataclasses.replace(SYNTH, cov_rescale=False)).iloc[0, 0]
    assert off == pytest.approx(0.08, abs=0.01)  # 150 samples over 12.5 Hz x 150 s
    assert on == pytest.approx(off * 12.5)
    hand = sf.window_features(_hand_window(hour_rec, steps[0]), steps[0].tz_localize(None), causal=True)
    assert off == pytest.approx(hand["cov_HRM_pre"])


def test_an_unknown_app_full_name_raises_with_or_without_raw(hour_rec):
    ctx = FeatureContext(hour_rec, _steps(200), 150.0, CFG)
    with pytest.raises(ValueError, match="motion_nope_pre"):
        compute_features(["motion_nope_pre"], ctx)
    bare = FeatureContext(dataclasses.replace(hour_rec, raw=None), _steps(200), 150.0, CFG)
    with pytest.raises(ValueError, match="motion_nope_pre"):
        compute_features(["motion_nope_pre"], bare)


def test_a_recording_without_raw_gives_nan_for_the_app_full_names(hour_rec):
    bare = dataclasses.replace(hour_rec, raw=None)
    names = ["motion_linmag_mean_pre", "cov_ACC_pre", "hrm_v1_mean_pre", "ppg_hr_mean_pre"]
    frame = compute_features(names, FeatureContext(bare, _steps(200, 260), 150.0, CFG))
    assert frame.isna().all().all()


# 4. causality -------------------------------------------------------------------------------------------------------


def test_samples_at_or_after_t_do_not_change_the_features_at_t(tmp_path):
    t = T0 + pd.Timedelta(seconds=200)
    rng = np.random.default_rng(11)
    rows = (_rows("acc", pd.date_range(T0, periods=20_000, freq="20ms", tz="UTC"), rng.normal(0, 0.3, 20_000),
                  rng.normal(0, 0.3, 20_000), 9.8 + rng.normal(0, 0.3, 20_000))
            + _rows("gyr", pd.date_range(T0, periods=20_000, freq="20ms", tz="UTC"), rng.normal(0, 0.02, 20_000),
                    rng.normal(0, 0.02, 20_000), rng.normal(0, 0.02, 20_000))
            + _rows("hr", pd.date_range(T0, periods=400, freq="1s", tz="UTC"), 70 + rng.normal(0, 1, 400),
                    np.full(400, 3.0))
            + _rows("ppg", pd.date_range(T0, periods=10_000, freq="40ms", tz="UTC"), 2.1e6 + rng.normal(0, 300, 10_000)))
    changed = [row if row[1] < _ms(t) else (row[0], row[1], *(v + 1000.0 for v in row[2:])) for row in rows]
    changed += _rows("acc", pd.date_range(t, periods=100, freq="20ms", tz="UTC"), np.full(100, 50.0),
                     np.full(100, -50.0), np.full(100, 50.0))
    names = [name for name in raw_features.known_names(SYNTH) if features.is_app_full(name)]
    grid = pd.DatetimeIndex([t, t + pd.Timedelta(seconds=30)])
    original = raw_features.app_full_table(_store(tmp_path / "a", rows), grid, names, SYNTH)
    altered = raw_features.app_full_table(_store(tmp_path / "b", changed), grid, names, SYNTH)
    assert np.isfinite(original.iloc[0]["motion_linmag_mean_pre"])
    pd.testing.assert_series_equal(original.iloc[0], altered.iloc[0])
    assert not original.iloc[1].equals(altered.iloc[1])  # the later step does see the change


# 5. stream: worn from raw minutes, grid from raw-only recordings -------------------------------------------------


def test_raw_minutes_mark_steps_worn_when_the_beats_and_motion_are_gone(hour_rec):
    gapped = dataclasses.replace(hour_rec, ibi=hour_rec.ibi.iloc[0:0], motion=hour_rec.motion.iloc[0:0])
    stream = build_stream(gapped, CFG)
    assert stream.loc[pd.Timestamp("2026-12-01 08:00", tz="Europe/Warsaw").tz_convert("UTC"), "worn"]
    assert not stream.loc[pd.Timestamp("2026-12-01 09:00", tz="Europe/Warsaw").tz_convert("UTC"), "worn"]


def test_a_recording_with_raw_files_only_still_has_a_grid(hour_rec):
    raw_only = dataclasses.replace(hour_rec, ibi=hour_rec.ibi.iloc[0:0], motion=hour_rec.motion.iloc[0:0],
                                   eda=hour_rec.eda.iloc[0:0], windows=None)
    stream = build_stream(raw_only, CFG)
    assert len(stream) > 100
    assert stream.index.min() == T0
    assert stream["worn"].loc[T0 + pd.Timedelta(minutes=30):].all()


def test_raw_minutes_listing_is_sorted_and_one_per_file(hour_rec):
    minutes = hour_rec.raw.minutes()
    assert len(minutes) == 60
    assert np.all(np.diff(minutes) == 60_000_000_000)


def _accelerometer(stream: str, high_seconds: int, start: pd.Timestamp = T0) -> list[tuple]:
    """One raw minute at 10 Hz from start. The first `high_seconds` seconds alternate |a| between 9.8 and 30
    (population variance 102.01 per second); the other seconds hold 9.8 (variance 0)."""
    k = np.arange(600)
    stamps = pd.DatetimeIndex(start + pd.to_timedelta(k * 100, unit="ms"))
    z = np.where((k // 10 < high_seconds) & (k % 2 == 1), 30.0, 9.8)
    return _rows(stream, stamps, np.zeros(600), np.zeros(600), z)


def _raw_only(rec, store: RawStore):
    """The recording with its raw files only: no beats, no motion, no EDA, no app windows."""
    return dataclasses.replace(rec, raw=store, ibi=rec.ibi.iloc[0:0], motion=rec.motion.iloc[0:0],
                               eda=rec.eda.iloc[0:0], windows=None)


@pytest.mark.parametrize(("stream", "high_seconds", "high"), [("acc_s", 7, True), ("acc_s", 6, False),
                                                              ("acc", 7, True)])
def test_raw_motion_is_the_app_motion_of_the_minute_before_the_step(tmp_path, hour_rec, stream, high_seconds, high):
    frame = build_stream(_raw_only(hour_rec, _store(tmp_path, _accelerometer(stream, high_seconds))), CFG)
    step = T0 + pd.Timedelta(seconds=60)  # the minute [06:30, 06:31): 7 sharp seconds of 60 reach the 90th percentile
    assert frame.loc[step, "motion_source"] == "raw"
    assert bool(frame.loc[step, "high_motion"]) is high
    assert frame.loc[step, "motion"] == pytest.approx(102.01 if high else 0.0, abs=0.01)


def test_acc_s_is_preferred_over_acc(tmp_path, hour_rec):
    rows = _accelerometer("acc", 0) + _accelerometer("acc_s", 7)
    frame = build_stream(_raw_only(hour_rec, _store(tmp_path, rows)), CFG)
    assert frame.loc[T0 + pd.Timedelta(seconds=60), "high_motion"]


def test_each_step_takes_acc_s_only_where_its_own_window_holds_it(tmp_path, hour_rec):
    # The minute [06:30, 06:31) holds acc only (7 sharp seconds); [06:32, 06:33) holds acc_s only (calm). The day holds
    # acc_s, so a per-day choice would leave the first minute without motion.
    rows = _accelerometer("acc", 7) + _accelerometer("acc_s", 0, start=T0 + pd.Timedelta(seconds=120))
    frame = build_stream(_raw_only(hour_rec, _store(tmp_path, rows)), CFG)
    acc_minute = T0 + pd.Timedelta(seconds=60)  # the window [06:30, 06:31)
    acc_s_minute = T0 + pd.Timedelta(seconds=180)  # the window [06:32, 06:33)
    assert frame.loc[acc_minute, "motion_source"] == "raw"
    assert frame.loc[acc_minute, "motion"] == pytest.approx(102.01, abs=0.01)
    assert frame.loc[acc_minute, "high_motion"]
    assert frame.loc[acc_s_minute, "motion"] == pytest.approx(0.0, abs=0.01)
    assert not frame.loc[acc_s_minute, "high_motion"]
    assert np.isnan(frame.loc[T0 + pd.Timedelta(seconds=120), "motion"])  # the window [06:31, 06:32) holds neither


def test_motion_steps_counts_the_worn_steps_with_a_motion_value(tmp_path, hour_rec):
    frame = build_stream(_raw_only(hour_rec, _store(tmp_path, _accelerometer("acc_s", 0))), CFG)
    with_motion = frame["worn"] & frame["motion"].notna()
    assert frame.attrs["motion_steps"] == int(with_motion.sum()) > 0


def test_app_window_motion_is_kept_where_a_window_exists(hour_rec):
    frame = build_stream(hour_rec, CFG)
    windowed = frame["has_window"] & frame["motion"].notna()
    assert windowed.any()
    assert (frame.loc[windowed, "motion_source"] == "window").all()


# 6. end to end: an app-full model -----------------------------------------------------------------------------------


def test_app_full_model_scores_the_raw_covered_worn_steps(hour_rec, hour_zip, tmp_path):
    model_path = tmp_path / "app_full_v1.json"
    model_path.write_text(json.dumps(MODEL_APP_FULL), encoding="utf-8")
    spec = load_model(model_path)
    gapped = dataclasses.replace(hour_rec, ibi=hour_rec.ibi.iloc[0:0], motion=hour_rec.motion.iloc[0:0])
    stream = build_stream(gapped, CFG)
    out = LogRegDetector(spec, CFG).run(gapped, stream)
    covered = (stream.index >= T0 + pd.Timedelta(seconds=150)) & (stream.index <= T0 + pd.Timedelta(seconds=3600))
    uncovered = stream.index >= T0 + pd.Timedelta(minutes=61)
    assert stream.loc[covered, "worn"].all()
    assert np.isfinite(out.loc[covered & stream["worn"].to_numpy(bool), "logit"]).all()
    assert out.loc[uncovered, "logit"].isna().all()
    assert not out.loc[uncovered, "fire"].any()
    raw, _ = cli.run_replay(hour_zip[0].parent, [model_path], CFG)
    assert "app_full_v1" in raw["Q2"] and "app_full_v1+mute" in raw["Q2"]


# 7. laziness and the battery ---------------------------------------------------------------------------------------


def test_loading_reads_no_raw_member_and_q8_keeps_the_watch(hour_zip, monkeypatch):
    folder, _ = hour_zip
    opened: list[str] = []
    real_open = zipfile.ZipFile.open

    def counting_open(self, name, *args, **kwargs):
        if str(name).startswith("raw/"):
            opened.append(str(name))
        return real_open(self, name, *args, **kwargs)

    monkeypatch.setattr(zipfile.ZipFile, "open", counting_open)
    rec = load_recording(folder)
    assert opened == []
    battery = rec.battery()
    assert opened and set(battery.device) == {"phone", "watch"}
    assert int((battery.device == "watch").sum()) == 60
    raw, _ = cli.run_replay(folder.parent, [], CFG)
    assert "watch" in raw["Q8"] and "phone" in raw["Q8"]


def test_check_with_battery_reads_the_raw_scan(hour_zip, capsys):
    assert cli.main(["check", "--input", str(hour_zip[0].parent), "--battery"]) == 0
    text = capsys.readouterr().out
    assert "watch battery rows 60" in text
    assert "raw files missing 0" in text


# 8. Q1: the app-lite source check ----------------------------------------------------------------------------------


def test_q1_lite_source_check_counts_the_whole_five_minute_steps(hour_zip):
    raw, _ = cli.run_replay(hour_zip[0].parent, [], CFG)
    lite = raw["Q1_lite"]
    assert lite is not None and set(lite["features"]) == set(LITE)
    assert lite["steps"] == 12  # 06:35 to 07:30 UTC: whole 5-minute steps whose window holds raw ACC and PPG
    for name in LITE:
        row = lite["features"][name]
        assert row["n_both"] + row["n_status_mismatch"] <= lite["steps"]
        assert len(row["abs_diff"]) == row["n_both"]


def test_q1_lite_section_is_in_the_report_without_rows(hour_zip, tmp_path):
    out = tmp_path / "out"
    code = cli.main(["run", "--input", str(hour_zip[0].parent), "--config", str(_config(tmp_path)),
                     "--out", str(out)])
    assert code == 0
    report = json.loads((out / "replay_report.json").read_text(encoding="utf-8"))
    section = report["Q1"]["lite_source"]
    assert section["available"] is True
    assert set(section["features"]) == set(LITE)
    text = json.dumps(report) + (out / "replay_report.md").read_text(encoding="utf-8")
    assert '"abs_diff"' not in text and "## Q1" in text and "App-lite source check" in text
    assert not ISO_STAMP.search(text)


def _config(tmp_path: Path) -> Path:
    path = tmp_path / "config.json"
    path.write_text(json.dumps({"raw": {"hrm_source": "hr"}}), encoding="utf-8")
    return path


def test_q1_lite_report_leaks_no_sentinel_values(tmp_path):
    root = tmp_path / "field"
    replay_synth.write_zip_export(root / PERSON, seed=5, n_exports=1, sentinel=True, minutes_raw=40)
    out = tmp_path / "out"
    code = cli.main(["run", "--input", str(root), "--config", str(_config(tmp_path)), "--out", str(out)])
    assert code == 0
    report_text = (out / "replay_report.json").read_text(encoding="utf-8")
    markdown = (out / "replay_report.md").read_text(encoding="utf-8")
    for text in (report_text, markdown):
        assert not ISO_STAMP.search(text)
        for forbidden in ("3.14159", "SENTINEL", PERSON):
            assert forbidden not in text
    assert "lite_source" in json.loads(report_text)["Q1"]


# 9. on-wrist steps (onwrist.py) and the steps-mode person baseline that records them --------------------------------


def _hr(seconds: list[int], bpm: float = 70.0, status: float = 1.0) -> list[tuple]:
    """Raw SDK heart-rate rows at the given seconds after T0."""
    return [("hr", _ms(T0 + pd.Timedelta(seconds=s)), bpm, status) for s in seconds]


def _on_wrist(folder: Path, rows: list[tuple], steps: list[float]) -> np.ndarray:
    """on_wrist at the steps (seconds after T0) for the raw rows, written to their own folder."""
    return onwrist.on_wrist(_store(folder, rows), to_ns(_steps(*steps)))


def test_on_wrist_counts_a_heart_rate_from_60_s_before_the_step_but_not_one_at_the_step(tmp_path):
    battery = [("bat", _ms(T0), 80.0, 0.0)]
    assert _on_wrist(tmp_path / "early", battery + _hr([60]), [120]).tolist() == [True]
    assert _on_wrist(tmp_path / "too-early", battery + _hr([59]), [120]).tolist() == [False]
    assert _on_wrist(tmp_path / "at-step", battery + _hr([120]), [120]).tolist() == [False]


@pytest.mark.parametrize(("bpm", "status", "valid"), [(70.0, 1.0, True), (70.0, float("nan"), True),
                                                      (70.0, 0.0, False), (70.0, -1.0, False), (0.0, 1.0, False)])
def test_on_wrist_needs_a_positive_bpm_and_a_status_above_zero_or_empty(tmp_path, bpm, status, valid):
    rows = [("bat", _ms(T0), 80.0, 0.0), ("hr", _ms(T0 + pd.Timedelta(seconds=30)), bpm, status)]
    assert _on_wrist(tmp_path, rows, [60]).tolist() == [valid]


def test_on_wrist_is_false_while_charging_until_a_later_battery_row_says_not(tmp_path):
    rows = [("bat", _ms(T0 - pd.Timedelta(minutes=5)), 80.0, 1.0),  # charging five minutes before the first step
            ("bat", _ms(T0 + pd.Timedelta(seconds=60)), 80.0, 0.0)]  # unplugged a minute in
    rows += _hr([0, 30, 60])
    assert _on_wrist(tmp_path, rows, [30, 90]).tolist() == [False, True]


def test_on_wrist_without_a_battery_row_means_not_charging(tmp_path):
    assert _on_wrist(tmp_path, _hr([0, 30]), [60]).tolist() == [True]


def test_on_wrist_without_raw_files_or_steps_is_all_false():
    assert not onwrist.on_wrist(None, to_ns(_steps(60, 90))).any()
    assert onwrist.on_wrist(None, np.zeros(0, dtype=np.int64)).size == 0


def test_steps_mode_person_baseline_takes_only_on_wrist_values_when_asked(tmp_path, hour_rec):
    # heart rate every 10 s for the first 2 minutes only: step 0 and the steps from 3 minutes on are off the wrist
    rows = [("bat", _ms(T0), 80.0, 0.0)] + _hr(list(range(0, 120, 10)))
    rec = _raw_only(hour_rec, _store(tmp_path, rows))
    grid = pd.DatetimeIndex([T0 + pd.Timedelta(seconds=30 * i) for i in range(20)]).as_unit("ns")
    on = onwrist.on_wrist(rec.raw, to_ns(grid))
    assert not on[0] and on[1:6].all() and not on[6:].any()
    values = np.linspace(0.0, 1.0, 20)
    spec = from_dict({
        **MODEL_APP_FULL, "input_features": ["motion_linmag_mean_pre", "motion_linmag_mean_pre_pdev"],
        "impute_median": [0.5, 0.0], "scaler_mean": [0.5, 0.0], "scaler_scale": [0.3, 1.0], "coef": [0.8, 0.0],
        "person_baseline": {"columns": ["motion_linmag_mean_pre"], "min_prior": 3},
    })
    ctx = FeatureContext(rec, grid, 150.0, CFG)
    got = {}
    for record in ("on_wrist", "all"):
        cfg = ReplayConfig.from_dict({"model": {"pdev_mode": "steps", "pdev_refresh_min": 2.0, "pdev_record": record}})
        detector = LogRegDetector(spec, cfg)
        for name, junk in (("high", 1000.0), ("low", -1000.0)):
            table = pd.DataFrame({"motion_linmag_mean_pre": np.where(on, values, junk)})
            got[record, name] = detector._with_person_baseline(table, ctx)["motion_linmag_mean_pre_pdev"].to_numpy()
    np.testing.assert_allclose(got["on_wrist", "high"][on], got["on_wrist", "low"][on], equal_nan=True)
    assert not np.allclose(got["all", "high"][on], got["all", "low"][on], equal_nan=True)

"""Parity of replay.app_rule with the app's sensing module: Kotlin tests ported, golden vectors, edge cases.

Golden vectors are read from the app repository (THELPY_APP_REPO, default: the sibling checkout). Other tests use
synthetic signals generated here, never recordings.
"""

from __future__ import annotations

import math
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from replay.app_rule import (  # noqa: E402
    VERSION,
    WINDOW_COLUMNS,
    Baseline,
    DetectorParams,
    PipelineParams,
    accepted_mask,
    compute_baseline,
    compute_windows,
    detect,
    load_golden_vector,
    median,
    median_and_mad,
    percentile_nearest_rank,
)

START = pd.Timestamp("2026-03-02T08:00:00Z")  # TestClock.DEFAULT_INSTANT of the app
NS_PER_MS = 1_000_000
BASELINE = Baseline(
    computed_at=START,
    rmssd_median=40.0,
    rmssd_mad=4.0,
    hr_median=70.0,
    hr_mad=2.0,
    days_of_data=7,
)

REST_BPM = 75.0
STRESS_BPM = 95.0
STRESS_JITTER_MS = 3.0
RAMP_S = 10.0


def _ts(values: list[pd.Timestamp]) -> pd.Series:
    return pd.Series(pd.to_datetime(list(values), utc=True)).dt.as_unit("ns")


def _ns_series(offsets_ms) -> pd.Series:
    """Series of UTC timestamps at START plus the given millisecond offsets."""
    nanos = START.as_unit("ns").value + np.asarray(offsets_ms, dtype=np.int64) * NS_PER_MS
    return pd.Series(pd.to_datetime(nanos, unit="ns", utc=True))


def ibi_frame(ts: list[pd.Timestamp], ms: list[int], status: list[int] | None = None) -> pd.DataFrame:
    """IBI rows as the replay loader holds them (ts, ibi_ms, status)."""
    return pd.DataFrame(
        {
            "ts": _ts(ts),
            "ibi_ms": np.asarray(ms, dtype=np.int64),
            "status": np.zeros(len(ms), dtype=np.int64) if status is None else np.asarray(status, dtype=np.int64),
        }
    )


def beats_of(*ms: int, start: pd.Timestamp = START, status: list[int] | None = None) -> pd.DataFrame:
    """Kotlin beatsOf: each beat lands one interval after the previous one."""
    ts: list[pd.Timestamp] = []
    current = start
    for value in ms:
        current = current + pd.Timedelta(milliseconds=value)
        ts.append(current)
    return ibi_frame(ts, list(ms), status)


def beats_for(seconds: int, start: pd.Timestamp = START) -> pd.DataFrame:
    """Constant 800 ms beats (75 bpm) with timestamps strictly inside [start, start + seconds)."""
    count = (seconds * 1000 - 1) // 800
    return beats_of(*([800] * count), start=start)


def eda_frame(ts: list[pd.Timestamp], values: list[float]) -> pd.DataFrame:
    return pd.DataFrame({"ts": _ts(ts), "value": np.asarray(values, dtype=float)})


def motion_frame(ts: list[pd.Timestamp], values: list[float]) -> pd.DataFrame:
    return pd.DataFrame({"ts": _ts(ts), "variance": np.asarray(values, dtype=float)})


def rest_motion(start: pd.Timestamp = START, seconds: int = 60, value: float = 0.01) -> pd.DataFrame:
    return motion_frame([start + pd.Timedelta(seconds=k) for k in range(seconds)], [value] * seconds)


def clean_ms(ibi: pd.DataFrame, params: PipelineParams = PipelineParams()) -> list[int]:
    """IbiCleaner.clean: the accepted beats' ms values in timestamp order."""
    ordered = ibi.sort_values("ts", kind="stable")
    ts_ms = pd.DatetimeIndex(ordered["ts"]).as_unit("ns").asi8 // NS_PER_MS
    values = ordered["ibi_ms"].to_numpy(np.int64)
    mask = accepted_mask(ts_ms, values, ordered["status"].to_numpy(np.int64), params)
    return values[mask].tolist()


def ms_in_window(ibi: pd.DataFrame, window_start: pd.Timestamp) -> list[int]:
    end = window_start + pd.Timedelta(seconds=60)
    picked = ibi[(ibi["ts"] >= window_start) & (ibi["ts"] < end)]
    return picked["ibi_ms"].tolist()


def reference_rmssd(series: list[int]) -> float:
    """Textbook RMSSD: sqrt(mean((x[i+1] - x[i])^2))."""
    diffs = np.diff(np.asarray(series, dtype=float))
    return math.sqrt(float(np.sum(diffs * diffs)) / diffs.size)


@dataclass(frozen=True)
class Signal:
    ibi: pd.DataFrame
    eda: pd.DataFrame
    motion: pd.DataFrame
    start: pd.Timestamp
    end: pd.Timestamp


def _stress_weight(t_s: float, stress: tuple[float, float] | None) -> float:
    """0 at rest, 1 inside the stress episode, linear ramps of RAMP_S seconds at both ends."""
    if stress is None:
        return 0.0
    begin, length = stress
    end = begin + length
    if not begin <= t_s < end:
        return 0.0
    return min(1.0, (t_s - begin) / RAMP_S, (end - t_s) / RAMP_S)


def make_signal(
    minutes: float,
    *,
    seed: int,
    rest_jitter_ms: float = 8.0,
    stress: tuple[float, float] | None = None,
    gap: tuple[float, float] | None = None,
    motion: tuple[float, float] | None = None,
    artefact_every: int | None = None,
) -> Signal:
    """Deterministic synthetic recording: beats around a target HR with jitter, 1 Hz EDA and motion.

    `stress` and `motion` are (from s, length s); `gap` drops beats in (from s, length s); every `artefact_every`-th
    beat reports 2500 ms (out of range) while the timeline keeps its true intervals.
    """
    rng = np.random.default_rng(seed)
    duration_ms = round(minutes * 60_000)
    offsets: list[int] = []
    reported: list[int] = []
    t = 0
    count = 0
    while True:
        weight = _stress_weight(t / 1000, stress)
        bpm = REST_BPM + weight * (STRESS_BPM - REST_BPM)
        jitter = rest_jitter_ms + weight * (STRESS_JITTER_MS - rest_jitter_ms)
        interval = int(round(60_000 / bpm + float(rng.uniform(-jitter, jitter))))
        t += interval
        if t >= duration_ms:
            break
        count += 1
        if gap is not None and gap[0] * 1000 <= t < (gap[0] + gap[1]) * 1000:
            continue
        offsets.append(t)
        reported.append(2500 if artefact_every and count % artefact_every == 0 else interval)

    seconds = list(range(duration_ms // 1000))
    eda_values = [2.0 + 0.6 * _stress_weight(s, stress) + float(rng.normal(0.0, 0.02)) for s in seconds]
    motion_values = [
        50.0 if motion is not None and motion[0] <= s < motion[0] + motion[1] else 0.01 for s in seconds
    ]
    return Signal(
        ibi=pd.DataFrame(
            {
                "ts": _ns_series(offsets),
                "ibi_ms": np.asarray(reported, dtype=np.int64),
                "status": np.zeros(len(reported), dtype=np.int64),
            }
        ),
        eda=pd.DataFrame({"ts": _ns_series([s * 1000 for s in seconds]), "value": eda_values}),
        motion=pd.DataFrame({"ts": _ns_series([s * 1000 for s in seconds]), "variance": motion_values}),
        start=START,
        end=START + pd.Timedelta(milliseconds=duration_ms),
    )


def windows_of(signal: Signal) -> pd.DataFrame:
    return compute_windows(
        signal.ibi,
        signal.eda,
        signal.motion,
        start=signal.start,
        until=signal.end + pd.Timedelta(milliseconds=1),
    )


def empty_eda() -> pd.DataFrame:
    return eda_frame([], [])


def empty_motion() -> pd.DataFrame:
    return motion_frame([], [])


def window(step: int, rmssd: float, hr: float, valid: bool = True, eda: float | None = None) -> dict:
    return {
        "window_start": START + pd.Timedelta(seconds=30 * step),
        "rmssd": rmssd,
        "mean_hr": hr,
        "eda_level": math.nan if eda is None else eda,
        "motion": 0.01,
        "valid": valid,
    }


def rest(step: int, eda: float | None = None) -> dict:
    return window(step, 40.0, 70.0, eda=eda)


def stress(step: int, valid: bool = True, eda: float | None = None) -> dict:
    return window(step, 20.0, 85.0, valid=valid, eda=eda)


def sensor_windows(rows: list[dict]) -> pd.DataFrame:
    frame = pd.DataFrame(rows, columns=["window_start", "rmssd", "mean_hr", "eda_level", "motion", "valid"])
    frame["window_start"] = pd.to_datetime(frame["window_start"], utc=True).dt.as_unit("ns")
    return frame.astype({"rmssd": float, "mean_hr": float, "eda_level": float, "motion": float, "valid": bool})


# --- golden vectors -----------------------------------------------------------------------------------------------

GOLDEN_DIR = (
    Path(os.environ["THELPY_APP_REPO"]) if "THELPY_APP_REPO" in os.environ else ROOT.parent / "thelpy_mobile_and_wearOS"
) / "core" / "sensing" / "src" / "test" / "resources" / "golden"


def _golden_names(folder: Path) -> list[str]:
    if not folder.is_dir():
        return []
    return sorted(
        csv.stem for csv in folder.glob("*.csv") if csv.with_name(f"{csv.stem}.expected.json").is_file()
    )


GOLDEN_NAMES = _golden_names(GOLDEN_DIR)
GOLDEN_SKIP = pytest.mark.skipif(
    not GOLDEN_DIR.is_dir(),
    reason=f"app golden folder missing: {GOLDEN_DIR} (set THELPY_APP_REPO to the app repo root)",
)


@GOLDEN_SKIP
def test_golden_vectors_present() -> None:
    assert len(GOLDEN_NAMES) >= 2, "expected at least 2 golden vectors"


@GOLDEN_SKIP
@pytest.mark.parametrize("name", GOLDEN_NAMES)
def test_golden_vector_parity(name: str) -> None:
    """StressDetectorGoldenTest.check: same baseline rule, same candidate count, starts within tolerance."""
    vector = load_golden_vector(GOLDEN_DIR / f"{name}.csv", GOLDEN_DIR / f"{name}.expected.json")
    windows = vector["windows"]
    detect_from = vector["detect_from"]
    history = windows[windows["window_start"] < detect_from]
    detection = windows[windows["window_start"] >= detect_from]
    baseline = vector["baseline"] if vector["baseline"] is not None else compute_baseline(history)
    assert baseline is not None, f"{name}: no baseline from history"

    candidates = detect(detection, baseline)
    actual = sorted(candidate.started_at for candidate in candidates)
    expected = sorted(vector["expected_starts"])
    message = f"{name} ({vector['description']}): {len(expected)} expected, {len(actual)} found"
    assert len(actual) == len(expected), message
    for exp, act in zip(expected, actual):
        offset_s = abs(int((act - exp).value)) // 1_000_000_000
        assert offset_s <= vector["tolerance_s"], f"{message}: start {offset_s}s off"
    for candidate in candidates:
        assert candidate.detector_version == VERSION, name
        assert candidate.started_at >= detect_from, f"{name}: candidate before detectFrom"


# --- ported SignalPipelineTest ------------------------------------------------------------------------------------


def test_rmssd_knownSeries_matchesHandComputedValue() -> None:
    # Diffs 10, -20, 15, -10 -> sqrt((100 + 400 + 225 + 100) / 4) = sqrt(206.25).
    beats = beats_of(800, 810, 790, 805, 795)
    result = compute_windows(
        beats, empty_eda(), rest_motion(), start=START, until=START + pd.Timedelta(seconds=60)
    )
    assert len(result) == 1
    assert result["rmssd"].iloc[0] == pytest.approx(math.sqrt(206.25), abs=1e-9)
    assert result["mean_hr"].iloc[0] == pytest.approx(60_000.0 * 5 / (800 + 810 + 790 + 805 + 795), abs=1e-9)


def test_rmssd_syntheticRest_within1msOfReference() -> None:
    signal = make_signal(10, seed=11)
    windows = windows_of(signal)
    assert len(windows) >= 18
    for row in windows.itertuples():
        reference = reference_rmssd(ms_in_window(signal.ibi, row.window_start))
        assert abs(row.rmssd - reference) <= 1.0
        assert row.valid, f"rest window {row.window_start} should be valid"


def test_outOfRangeArtefacts_removed_rmssdWithin1msOfReferenceOnCleanSeries() -> None:
    signal = make_signal(10, seed=5, artefact_every=40)
    ibi = signal.ibi
    assert (ibi["ibi_ms"] == 2500).any()

    cleaned = clean_ms(ibi)
    assert 2500 not in cleaned
    assert len(cleaned) == int((ibi["ibi_ms"] != 2500).sum())

    windows = windows_of(signal)
    for row in windows.itertuples():
        series = [ms for ms in ms_in_window(ibi, row.window_start) if 300 <= ms <= 2000]
        assert abs(row.rmssd - reference_rmssd(series)) <= 1.0
        assert row.valid


def test_jumpOver20Percent_removed() -> None:
    beats = beats_of(800, 805, 1200, 800, 795, 400, 810, 800)
    assert clean_ms(beats) == [800, 805, 800, 795, 810, 800]


def test_jumpOfExactly20Percent_kept() -> None:
    assert clean_ms(beats_of(800, 960)) == [800, 960]


def test_rejectedBeat_doesNotBecomeReference() -> None:
    # 1000 is rejected (+25 % vs 800); 1150 is compared with 800, not with 1000.
    assert clean_ms(beats_of(800, 1000, 1150)) == [800]


def test_outOfRangeValues_removed() -> None:
    assert clean_ms(beats_of(800, 299, 2001, 805)) == [800, 805]
    assert clean_ms(beats_of(300)) == [300]
    assert clean_ms(beats_of(2000)) == [2000]


def test_watchStatusNotOk_removed() -> None:
    beats = beats_of(800, 805, 810, status=[0, 1, 0])
    assert clean_ms(beats) == [800, 810]


def test_wrongFirstReference_recoversAfterConsecutiveRejections() -> None:
    # 400 is in range but wrong; the next 5 beats are rejected, the 6th re-anchors.
    beats = beats_of(400, 800, 801, 802, 803, 804, 805, 806)
    assert clean_ms(beats) == [400, 805, 806]


def test_referenceTimeout_afterGap_acceptsNewLevel() -> None:
    before = beats_of(800, 800)
    after = beats_of(1100, 1100, start=before["ts"].iloc[-1] + pd.Timedelta(seconds=20))
    assert clean_ms(pd.concat([before, after], ignore_index=True)) == [800, 800, 1100, 1100]


def test_unsortedInput_sortedBeforeCleaning() -> None:
    beats = beats_of(800, 805, 1200, 810)
    assert clean_ms(beats.iloc[::-1].reset_index(drop=True)) == [800, 805, 810]


def test_motion_invalidatesOverlappingWindows_only() -> None:
    signal = make_signal(10, seed=3, motion=(240.0, 120.0))
    windows = windows_of(signal)
    motion_start = START + pd.Timedelta(minutes=4)
    motion_end = START + pd.Timedelta(minutes=6)
    for row in windows.itertuples():
        overlaps = row.window_start < motion_end and row.window_start + pd.Timedelta(seconds=60) > motion_start
        assert row.valid == (not overlaps), f"window {row.window_start}"
        assert (row.motion > PipelineParams().motion_threshold) == overlaps
    assert (~windows["valid"]).any()


def test_windowMotion_is90thPercentile_soAFewSharpSecondsDoNotRejectTheMinute() -> None:
    # 60 one-second values; 6 sharp seconds (10 %) stay below the 90th percentile, 7 do not (D-093).
    beats = beats_for(60)

    def with_sharp_seconds(sharp: int) -> pd.DataFrame:
        return motion_frame(
            [START + pd.Timedelta(seconds=k) for k in range(60)],
            [50.0 if k < sharp else 0.01 for k in range(60)],
        )

    until = START + pd.Timedelta(seconds=60)
    six = compute_windows(beats, empty_eda(), with_sharp_seconds(6), start=START, until=until)
    seven = compute_windows(beats, empty_eda(), with_sharp_seconds(7), start=START, until=until)
    assert len(six) == 1 and len(seven) == 1
    assert six["motion"].iloc[0] == pytest.approx(0.01, abs=1e-6)
    assert bool(six["valid"].iloc[0])
    assert seven["motion"].iloc[0] == pytest.approx(50.0, abs=1e-6)
    assert not bool(seven["valid"].iloc[0])


def test_noMotionData_windowInvalid() -> None:
    result = compute_windows(
        beats_for(60), empty_eda(), empty_motion(), start=START, until=START + pd.Timedelta(seconds=60)
    )
    assert len(result) == 1
    assert math.isnan(result["motion"].iloc[0])
    assert not bool(result["valid"].iloc[0])


def test_lowCoverage_windowInvalid() -> None:
    # 40 s gap at 95-135 s: [90 s, 150 s) keeps about 20 s of beats, below the 50 % minimum (D-094);
    # [60 s, 120 s) keeps about 35 s and [120 s, 180 s) about 45 s, both above it.
    signal = make_signal(5, seed=9, gap=(95.0, 40.0))
    windows = windows_of(signal)
    gapped = windows[windows["window_start"] == START + pd.Timedelta(seconds=90)]
    assert len(gapped) == 1
    assert not bool(gapped["valid"].iloc[0])
    assert windows.drop(gapped.index)["valid"].all()


def test_windows_60sLong_every30s_alignedToStepGrid() -> None:
    offset = START + pd.Timedelta(milliseconds=12_345)
    result = compute_windows(beats_for(180, start=offset), empty_eda(), rest_motion(start=offset, seconds=180))
    relative = (result["window_start"] - START).dt.total_seconds().tolist()
    assert relative == [0.0, 30.0, 60.0, 90.0, 120.0]


def test_windowsWithoutBeats_skipped() -> None:
    ibi = pd.concat(
        [beats_for(60), beats_for(60, start=START + pd.Timedelta(minutes=10))],
        ignore_index=True,
    )
    result = compute_windows(
        ibi,
        empty_eda(),
        rest_motion(seconds=660),
        start=START,
        until=START + pd.Timedelta(minutes=11),
    )
    lower = START + pd.Timedelta(seconds=60)
    upper = START + pd.Timedelta(seconds=540)
    assert not ((result["window_start"] > lower) & (result["window_start"] < upper)).any()


def test_edaMedian_motionMax_perWindow() -> None:
    beats = beats_for(60)
    eda = eda_frame([START + pd.Timedelta(seconds=10 * i) for i in range(4)], [3.0, 1.0, 2.0, 10.0])
    motion = motion_frame([START + pd.Timedelta(seconds=10 * i) for i in range(3)], [0.1, 0.3, 0.2])
    until = START + pd.Timedelta(seconds=60)
    result = compute_windows(beats, eda, motion, start=START, until=until)
    assert result["eda_level"].iloc[0] == pytest.approx(2.5, abs=1e-6)
    assert result["motion"].iloc[0] == pytest.approx(0.3, abs=1e-6)
    assert bool(result["valid"].iloc[0])
    without_eda = compute_windows(beats, empty_eda(), motion, start=START, until=until)
    assert math.isnan(without_eda["eda_level"].iloc[0])


def test_chunkedProcessing_equalsWholeProcessing() -> None:
    signal = make_signal(20, seed=21, stress=(300.0, 300.0), artefact_every=60)
    whole = windows_of(signal)
    split = START + pd.Timedelta(minutes=10)
    first = compute_windows(signal.ibi, signal.eda, signal.motion, start=START, until=split)
    # The second chunk gets one window of history as the cleaning reference.
    history = split - pd.Timedelta(seconds=60)
    second = compute_windows(
        signal.ibi[signal.ibi["ts"] >= history],
        signal.eda[signal.eda["ts"] >= history],
        signal.motion[signal.motion["ts"] >= history],
        start=split,
        until=signal.end + pd.Timedelta(milliseconds=1),
    )
    assert_frame_equal(
        first.reset_index(drop=True),
        whole[whole["window_start"] + pd.Timedelta(seconds=60) <= split].reset_index(drop=True),
    )
    assert_frame_equal(second.reset_index(drop=True), whole[whole["window_start"] >= split].reset_index(drop=True))


def test_deterministic_sameInputSameOutput() -> None:
    signal = make_signal(15, seed=42, stress=(300.0, 240.0))
    whole = windows_of(signal)
    assert_frame_equal(whole, windows_of(signal))
    # The range-less overload stops at the last beat, so it may miss the final window.
    overload = compute_windows(signal.ibi, signal.eda, signal.motion)
    assert len(overload) >= len(whole) - 1
    assert_frame_equal(overload.reset_index(drop=True), whole.iloc[: len(overload)].reset_index(drop=True))


def test_stressEpisode_lowersRmssd_raisesHeartRate() -> None:
    signal = make_signal(15, seed=8, rest_jitter_ms=15.0, stress=(360.0, 300.0))
    windows = windows_of(signal)
    rest_rows = windows[windows["window_start"] < START + pd.Timedelta(minutes=5)]
    stress_rows = windows[
        (windows["window_start"] >= START + pd.Timedelta(seconds=390))
        & (windows["window_start"] <= START + pd.Timedelta(seconds=570))
    ]
    assert len(stress_rows) > 0
    rest_rmssd = rest_rows["rmssd"].mean()
    rest_hr = rest_rows["mean_hr"].mean()
    rest_eda = rest_rows["eda_level"].mean()
    for row in stress_rows.itertuples():
        assert row.valid
        assert row.rmssd < rest_rmssd * 0.6, f"rmssd {row.rmssd} vs {rest_rmssd}"
        assert row.mean_hr > rest_hr * 1.15, f"hr {row.mean_hr} vs {rest_hr}"
        assert row.eda_level > rest_eda


# --- ported NaiveStressDetectorTest -------------------------------------------------------------------------------


def test_version_isStable() -> None:
    assert VERSION == "naive-1"


def test_baseline_medianAndNormalConsistentMad() -> None:
    # rmssd 30..50 step 1 (median 40, MAD 5 -> 7.413); meanHr 60..80 (median 70, MAD 5 -> 7.413).
    history = sensor_windows([window(k, 30.0 + k, 60.0 + k) for k in range(21)])
    result = compute_baseline(history, DetectorParams(min_baseline_windows=21))
    assert result is not None
    assert result.rmssd_median == pytest.approx(40.0, abs=1e-9)
    assert result.rmssd_mad == pytest.approx(5.0 * 1.4826, abs=1e-9)
    assert result.hr_median == pytest.approx(70.0, abs=1e-9)
    assert result.hr_mad == pytest.approx(5.0 * 1.4826, abs=1e-9)
    assert result.computed_at == START + pd.Timedelta(seconds=20 * 30 + 60)
    assert result.days_of_data == 1


def test_baseline_rawMad_withScaleOne() -> None:
    history = sensor_windows([window(k, v, v) for k, v in enumerate([10.0, 20.0, 30.0, 40.0])])
    result = compute_baseline(history, DetectorParams(min_baseline_windows=4, mad_scale=1.0))
    assert result is not None
    assert result.rmssd_median == pytest.approx(25.0, abs=1e-9)
    assert result.rmssd_mad == pytest.approx(10.0, abs=1e-9)


def test_baseline_ignoresInvalidWindows_andNeedsEnoughValidOnes() -> None:
    valid = [window(k, 40.0, 70.0) for k in range(60)]
    invalid = [window(60 + k, 5.0, 150.0, valid=False) for k in range(40)]
    result = compute_baseline(sensor_windows(invalid + valid))
    assert result is not None
    assert result.rmssd_median == pytest.approx(40.0, abs=1e-9)
    assert result.hr_median == pytest.approx(70.0, abs=1e-9)
    assert compute_baseline(sensor_windows(valid[1:] + invalid)) is None
    assert compute_baseline(sensor_windows([])) is None


def test_baseline_daysOfData_countsWarsawDates() -> None:
    # 2026-03-02T22:30Z is 23:30 in Warsaw (same day); 23:30Z is 00:30 on 2026-03-03.
    first = pd.Timestamp("2026-03-02T22:30:00Z")
    starts = [first, first + pd.Timedelta(seconds=3600), first + pd.Timedelta(days=2)]
    history = sensor_windows(
        [
            {"window_start": s, "rmssd": 40.0, "mean_hr": 70.0, "eda_level": math.nan, "motion": 0.0, "valid": True}
            for s in starts
        ]
    )
    result = compute_baseline(history, DetectorParams(min_baseline_windows=1))
    assert result is not None and result.days_of_data == 3


def test_singleQualifyingWindow_noCandidate() -> None:
    assert detect(sensor_windows([rest(0), stress(1), rest(2)]), BASELINE) == []


def test_twoConsecutiveQualifyingWindows_oneCandidate() -> None:
    candidates = detect(sensor_windows([rest(0), stress(1), stress(2), rest(3)]), BASELINE)
    assert len(candidates) == 1
    candidate = candidates[0]
    assert candidate.started_at == START + pd.Timedelta(seconds=30)
    assert candidate.ended_at == START + pd.Timedelta(seconds=120)
    assert candidate.detector_version == "naive-1"
    assert candidate.confidence == DetectorParams().base_confidence


def test_longEpisode_oneCandidate_untilEnd() -> None:
    candidates = detect(sensor_windows([stress(k) for k in range(10)]), BASELINE)
    assert len(candidates) == 1
    assert candidates[0].started_at == START
    assert candidates[0].ended_at == START + pd.Timedelta(seconds=9 * 30 + 60)


def test_bothConditionsRequired() -> None:
    low_rmssd_only = sensor_windows([window(k, 20.0, 72.0) for k in range(4)])
    high_hr_only = sensor_windows([window(k, 36.0, 90.0) for k in range(4)])
    assert detect(low_rmssd_only, BASELINE) == []
    assert detect(high_hr_only, BASELINE) == []


def test_limitsAreStrict() -> None:
    # Limits: rmssd < 40 - 1.5 * 4 = 34 and meanHr > 70 + 1.5 * 2 = 73.
    at_limits = sensor_windows([window(k, 34.0, 73.0) for k in range(4)])
    assert detect(at_limits, BASELINE) == []


def test_invalidWindow_breaksRun() -> None:
    assert detect(sensor_windows([stress(0), stress(1, valid=False), stress(2)]), BASELINE) == []


def test_gapInWindows_breaksRun() -> None:
    # Windows 0 and 2 are 60 s apart: window 1 is missing (no data).
    assert detect(sensor_windows([stress(0), stress(2)]), BASELINE) == []


def test_twoEpisodes_sortedCandidates_anyInputOrder() -> None:
    rows = [stress(0), stress(1), rest(2), rest(3), stress(4), stress(5), stress(6)]
    candidates = detect(sensor_windows(list(reversed(rows))), BASELINE)
    assert [c.started_at for c in candidates] == [START, START + pd.Timedelta(seconds=120)]


def test_edaRise_raisesConfidence() -> None:
    rising = sensor_windows([rest(0, eda=2.0), stress(1, eda=2.5), stress(2, eda=2.6)])
    assert detect(rising, BASELINE)[0].confidence == DetectorParams().eda_rise_confidence
    flat = sensor_windows([rest(0, eda=2.0), stress(1, eda=2.05), stress(2, eda=2.0)])
    assert detect(flat, BASELINE)[0].confidence == DetectorParams().base_confidence


def test_customParams_threeWindowsRequired() -> None:
    strict = DetectorParams(min_consecutive_windows=3)
    assert detect(sensor_windows([stress(0), stress(1)]), BASELINE, strict) == []
    assert len(detect(sensor_windows([stress(0), stress(1), stress(2)]), BASELINE, strict)) == 1


def test_deterministic() -> None:
    rows = [stress(k) if k % 7 < 3 else rest(k) for k in range(40)]
    assert detect(sensor_windows(rows), BASELINE) == detect(sensor_windows(rows), BASELINE)


# --- extra edge tests ---------------------------------------------------------------------------------------------


def test_empty_input_gives_empty_frame_with_all_columns() -> None:
    result = compute_windows(beats_of(), empty_eda(), empty_motion())
    assert len(result) == 0
    assert list(result.columns) == list(WINDOW_COLUMNS)
    assert detect(sensor_windows([]), BASELINE) == []
    assert compute_baseline(sensor_windows([])) is None


def test_unsorted_input_same_as_sorted() -> None:
    signal = make_signal(5, seed=2, artefact_every=50)
    rng = np.random.default_rng(0)
    ibi_order = rng.permutation(len(signal.ibi))
    eda_order = rng.permutation(len(signal.eda))
    motion_order = rng.permutation(len(signal.motion))
    until = signal.end + pd.Timedelta(milliseconds=1)
    sorted_result = compute_windows(signal.ibi, signal.eda, signal.motion, start=signal.start, until=until)
    shuffled_result = compute_windows(
        signal.ibi.iloc[ibi_order],
        signal.eda.iloc[eda_order],
        signal.motion.iloc[motion_order],
        start=signal.start,
        until=until,
    )
    assert_frame_equal(sorted_result, shuffled_result)

    rows = [stress(k) if k % 9 < 4 else rest(k) for k in range(30)]
    order = rng.permutation(len(rows))
    shuffled_rows = [rows[i] for i in order]
    assert detect(sensor_windows(shuffled_rows), BASELINE) == detect(sensor_windows(rows), BASELINE)


def test_alignment_chunksOnGridGiveSameWindowsAsWhole() -> None:
    # Chunks own window starts [a, b): start = a, until = b + 30 s, history of one window before a.
    signal = make_signal(12, seed=17, stress=(200.0, 120.0), artefact_every=45)
    whole = windows_of(signal)
    edges = [START, START + pd.Timedelta(minutes=4), START + pd.Timedelta(minutes=8)]
    chunks = []
    for i, begin in enumerate(edges):
        end = edges[i + 1] if i + 1 < len(edges) else signal.end
        history = begin - pd.Timedelta(seconds=60)
        until = end + pd.Timedelta(seconds=30) if i + 1 < len(edges) else signal.end + pd.Timedelta(milliseconds=1)
        chunks.append(
            compute_windows(
                signal.ibi[signal.ibi["ts"] >= history],
                signal.eda[signal.eda["ts"] >= history],
                signal.motion[signal.motion["ts"] >= history],
                start=begin,
                until=until,
            )
        )
    assert_frame_equal(pd.concat(chunks, ignore_index=True), whole.reset_index(drop=True))


def test_percentile_nearest_rank_and_median_even_and_odd() -> None:
    assert median([3.0, 1.0, 2.0]) == 2.0
    assert median([4.0, 1.0, 3.0, 2.0]) == 2.5
    assert math.isnan(median([]))
    assert percentile_nearest_rank(list(range(1, 11)), 0.9) == 9.0
    assert percentile_nearest_rank([1.0, 2.0, 3.0, 4.0], 0.5) == 2.0
    assert percentile_nearest_rank([1.0, 2.0, 3.0, 4.0], 0.25) == 1.0
    assert percentile_nearest_rank([5.0, 1.0, 3.0, 2.0], 0.9) == 5.0
    assert percentile_nearest_rank([1.0, 2.0, 3.0], 1.0) == 3.0
    assert math.isnan(percentile_nearest_rank([], 0.9))
    assert median_and_mad([1.0, 2.0, 3.0, 4.0, 100.0]) == (3.0, 1.0)

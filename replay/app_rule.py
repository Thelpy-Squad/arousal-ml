"""Exact Python port of the app's sensing module (core/sensing).

Covers IbiCleaner, SignalPipeline (windows), BaselineCalculator, NaiveStressDetector and the golden-vector format of
GoldenVector.kt. The app is the reference and the port follows it line by line, including strict limits and stable
sorts. Timestamps are UTC. Like the app, the cleaner and the windows work on epoch milliseconds while sorting uses full
nanoseconds; EDA values and motion variances are rounded to float32 first, because the app holds them as Float.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

VERSION = "naive-1"
WARSAW = "Europe/Warsaw"
IBI_STATUS_OK = 0
GOLDEN_HEADER = "window_start,rmssd,mean_hr,eda_level,motion,valid"
GOLDEN_TOLERANCE_S = 120
GOLDEN_BASELINE_DAYS = 7
WINDOW_COLUMNS = (
    "window_start",
    "rmssd",
    "mean_hr",
    "eda_level",
    "motion",
    "valid",
    "accepted_ratio",
    "n_beats",
    "n_accepted",
)

_NS_PER_MS = 1_000_000
_NS_PER_S = 1_000_000_000
_MS_PER_MINUTE = 60_000.0
_WINDOW_DTYPES = {
    "start_ms": "int64",
    "rmssd": float,
    "mean_hr": float,
    "eda_level": float,
    "motion": float,
    "valid": bool,
    "accepted_ratio": float,
    "n_beats": "int64",
    "n_accepted": "int64",
}


@dataclass(frozen=True)
class PipelineParams:
    """SignalPipelineParams: IBI cleaning and window settings."""

    min_ibi_ms: int = 300
    max_ibi_ms: int = 2000
    max_relative_change: float = 0.2
    max_consecutive_rejections: int = 5
    reference_timeout_s: float = 10.0
    window_length_s: int = 60
    window_step_s: int = 30
    min_accepted_ratio: float = 0.5
    motion_threshold: float = 10.0
    motion_percentile: float = 0.9


@dataclass(frozen=True)
class DetectorParams:
    """NaiveDetectorParams plus the baseline settings it uses."""

    k: float = 1.5
    m: float = 1.5
    min_consecutive_windows: int = 2
    window_step_s: int = 30
    window_length_s: int = 60
    min_baseline_windows: int = 60
    mad_scale: float = 1.4826
    base_confidence: float = 0.6
    eda_rise_confidence: float = 0.8
    eda_rise_fraction: float = 0.1


@dataclass(frozen=True)
class Baseline:
    """Personal resting reference: median and scaled MAD of valid windows."""

    computed_at: pd.Timestamp
    rmssd_median: float
    rmssd_mad: float
    hr_median: float
    hr_mad: float
    days_of_data: int


@dataclass(frozen=True)
class Candidate:
    """A possible stress episode found by the detector."""

    started_at: pd.Timestamp
    ended_at: pd.Timestamp
    confidence: float
    detector_version: str


def median(values) -> float:
    """Median (mean of the two middle values for an even count); NaN for no values."""
    arr = np.sort(np.asarray(values, dtype=float))
    n = arr.size
    if n == 0:
        return math.nan
    mid = n // 2
    if n % 2:
        return float(arr[mid])
    return float((arr[mid - 1] + arr[mid]) / 2.0)


def percentile_nearest_rank(values, p: float) -> float:
    """Smallest value with at least share `p` of the values at or below it; NaN for no values."""
    arr = np.sort(np.asarray(values, dtype=float))
    n = arr.size
    if n == 0:
        return math.nan
    rank = min(max(math.ceil(p * n), 1), n)
    return float(arr[rank - 1])


def median_and_mad(values) -> tuple[float, float]:
    """Median and unscaled median absolute deviation."""
    arr = np.asarray(values, dtype=float)
    center = median(arr)
    return center, median(np.abs(arr - center))


def accepted_mask(
    ts_ms: np.ndarray,
    ibi_ms: np.ndarray,
    status: np.ndarray,
    params: PipelineParams = PipelineParams(),
) -> np.ndarray:
    """IbiCleaner.accepted: which beats are accepted. Input must be sorted by timestamp."""
    timeout_ms = round(params.reference_timeout_s * 1000)
    result = np.zeros(len(ts_ms), dtype=bool)
    has_reference = False
    reference_ms = 0
    reference_ts = 0
    jump_rejections = 0
    for i, (ts, ms, st) in enumerate(zip(ts_ms.tolist(), ibi_ms.tolist(), status.tolist())):
        if st != IBI_STATUS_OK or not params.min_ibi_ms <= ms <= params.max_ibi_ms:
            continue
        fresh = has_reference and ts - reference_ts <= timeout_ms
        accept = (
            not fresh
            or jump_rejections >= params.max_consecutive_rejections
            or abs(ms - reference_ms) <= params.max_relative_change * reference_ms
        )
        if accept:
            result[i] = True
            has_reference = True
            reference_ms = ms
            reference_ts = ts
            jump_rejections = 0
        else:
            jump_rejections += 1
    return result


def _ns(values) -> np.ndarray:
    """UTC epoch nanoseconds as int64."""
    return pd.DatetimeIndex(pd.to_datetime(values, utc=True)).as_unit("ns").asi8


def _ms(instant: pd.Timestamp) -> int:
    """Epoch milliseconds, rounded down like Instant.toEpochMilli."""
    return pd.Timestamp(instant).as_unit("ns").value // _NS_PER_MS


def _f32(values: np.ndarray) -> np.ndarray:
    """Round to float32 and back, as the app stores these values."""
    return values.astype(np.float32).astype(np.float64)


def _sorted_samples(ts: pd.Series, values: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """Epoch milliseconds and float32-rounded values, stably sorted by timestamp."""
    ns = _ns(ts)
    order = np.argsort(ns, kind="stable")
    return ns[order] // _NS_PER_MS, _f32(values.to_numpy(float)[order])


def _windows_frame(rows: list[tuple]) -> pd.DataFrame:
    """Window rows (start ms, rmssd, mean_hr, eda_level, motion, valid, accepted_ratio, n_beats, n_accepted)."""
    frame = pd.DataFrame(rows, columns=list(_WINDOW_DTYPES)).astype(_WINDOW_DTYPES)
    frame.insert(0, "window_start", pd.to_datetime(frame.pop("start_ms") * _NS_PER_MS, unit="ns", utc=True))
    return frame


def compute_windows(
    ibi: pd.DataFrame,
    eda: pd.DataFrame,
    motion: pd.DataFrame,
    params: PipelineParams = PipelineParams(),
    start: pd.Timestamp | None = None,
    until: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """SignalPipeline.windows: one row per 60 s window (every 30 s, epoch grid) that holds an IBI sample.

    Without `start`/`until` the range is alignDown(first beat) .. last beat + 1 ms.
    """
    if ibi.empty:
        return _windows_frame([])
    step_ms = params.window_step_s * 1000
    length_ms = params.window_length_s * 1000
    beat_ns = _ns(ibi["ts"])
    order = np.argsort(beat_ns, kind="stable")
    beat_ms = beat_ns[order] // _NS_PER_MS
    beat_ibi = ibi["ibi_ms"].to_numpy(np.int64)[order]
    accepted = accepted_mask(beat_ms, beat_ibi, ibi["status"].to_numpy(np.int64)[order], params)

    from_ms = _ms(start) if start is not None else int(beat_ms[0]) // step_ms * step_ms
    until_ms = _ms(until) if until is not None else int(beat_ms[-1]) + 1
    first_start = -((-from_ms) // step_ms) * step_ms
    starts = np.arange(first_start, until_ms - length_ms + 1, step_ms, dtype=np.int64)
    lo = np.searchsorted(beat_ms, starts, side="left")
    hi = np.searchsorted(beat_ms, starts + length_ms, side="left")
    keep = hi > lo
    starts, lo, hi = starts[keep], lo[keep], hi[keep]

    eda_ms, eda_val = _sorted_samples(eda["ts"], eda["value"])
    motion_ms, motion_val = _sorted_samples(motion["ts"], motion["variance"])
    bounds = [
        arr.tolist()
        for arr in (
            starts,
            lo,
            hi,
            np.searchsorted(eda_ms, starts, side="left"),
            np.searchsorted(eda_ms, starts + length_ms, side="left"),
            np.searchsorted(motion_ms, starts, side="left"),
            np.searchsorted(motion_ms, starts + length_ms, side="left"),
        )
    ]
    rows = []
    for s, a, b, el, eh, ml, mh in zip(*bounds):
        kept = beat_ibi[a:b][accepted[a:b]]
        count = int(kept.size)
        total_ms = int(kept.sum())
        diffs = np.diff(kept)
        rmssd = math.sqrt(int(np.square(diffs).sum()) / diffs.size) if diffs.size else math.nan
        mean_hr = _MS_PER_MINUTE * count / total_ms if count else math.nan
        ratio = min(1.0, total_ms / length_ms)
        motion_value = percentile_nearest_rank(motion_val[ml:mh], params.motion_percentile) if mh > ml else math.nan
        eda_level = median(eda_val[el:eh]) if eh > el else math.nan
        valid = (
            not math.isnan(rmssd)
            and ratio >= params.min_accepted_ratio
            and not math.isnan(motion_value)
            and motion_value <= params.motion_threshold
        )
        rows.append((s, rmssd, mean_hr, eda_level, motion_value, valid, ratio, b - a, count))
    return _windows_frame(rows)


def compute_baseline(windows: pd.DataFrame, params: DetectorParams = DetectorParams()) -> Baseline | None:
    """BaselineCalculator.compute over the valid windows; `computed_at` is the latest window end of all rows."""
    rmssd = windows["rmssd"].to_numpy(float)
    mean_hr = windows["mean_hr"].to_numpy(float)
    usable = windows["valid"].to_numpy(bool) & ~np.isnan(rmssd) & ~np.isnan(mean_hr)
    if usable.sum() < params.min_baseline_windows:
        return None
    rmssd_median, rmssd_mad = median_and_mad(rmssd[usable])
    hr_median, hr_mad = median_and_mad(mean_hr[usable])
    days = windows["window_start"][usable].dt.tz_convert(WARSAW).dt.date.nunique()
    return Baseline(
        computed_at=windows["window_start"].max() + pd.Timedelta(seconds=params.window_length_s),
        rmssd_median=rmssd_median,
        rmssd_mad=rmssd_mad * params.mad_scale,
        hr_median=hr_median,
        hr_mad=hr_mad * params.mad_scale,
        days_of_data=int(days),
    )


def qualifies(windows: pd.DataFrame, baseline: Baseline, params: DetectorParams = DetectorParams()) -> np.ndarray:
    """Per row: valid, rmssd < median − k·MAD and meanHr > median + m·MAD (both strict)."""
    rmssd = windows["rmssd"].to_numpy(float)
    mean_hr = windows["mean_hr"].to_numpy(float)
    rmssd_limit = baseline.rmssd_median - params.k * baseline.rmssd_mad
    hr_limit = baseline.hr_median + params.m * baseline.hr_mad
    return (
        windows["valid"].to_numpy(bool)
        & ~np.isnan(rmssd)
        & ~np.isnan(mean_hr)
        & (rmssd < rmssd_limit)
        & (mean_hr > hr_limit)
    )


def detect(
    windows: pd.DataFrame,
    baseline: Baseline,
    params: DetectorParams = DetectorParams(),
) -> list[Candidate]:
    """NaiveStressDetector.detect: runs of consecutive qualifying windows, sorted by start."""
    starts_ns = _ns(windows["window_start"])
    order = np.argsort(starts_ns, kind="stable")
    ordered = windows.iloc[order].reset_index(drop=True)
    ws = starts_ns[order].tolist()
    eda = ordered["eda_level"].to_numpy(float)
    flags = qualifies(ordered, baseline, params).tolist()
    length = pd.Timedelta(seconds=params.window_length_s)
    result = []
    for lo, hi in _runs(flags, ws, params.window_step_s * _NS_PER_S):
        if hi - lo < params.min_consecutive_windows:
            continue
        rose = _eda_rose(eda, lo, hi, params)
        result.append(
            Candidate(
                started_at=pd.Timestamp(ws[lo], unit="ns", tz="UTC"),
                ended_at=pd.Timestamp(ws[hi - 1], unit="ns", tz="UTC") + length,
                confidence=params.eda_rise_confidence if rose else params.base_confidence,
                detector_version=VERSION,
            )
        )
    return result


def _runs(flags: list[bool], ws: list[int], step_ns: int) -> list[tuple[int, int]]:
    """Half-open index ranges of qualifying windows that follow each other within one step."""
    runs = []
    start = -1
    for i, flag in enumerate(flags):
        if not flag:
            if start >= 0:
                runs.append((start, i))
                start = -1
            continue
        if start >= 0 and ws[i] - ws[i - 1] > step_ns:
            runs.append((start, i))
            start = -1
        if start < 0:
            start = i
    if start >= 0:
        runs.append((start, len(flags)))
    return runs


def _eda_rose(eda: np.ndarray, lo: int, hi: int, params: DetectorParams) -> bool:
    """Median EDA of the run vs. the EDA of the window right before it (if there is one)."""
    before = eda[lo - 1] if lo > 0 else math.nan
    run = eda[lo:hi]
    run = run[~np.isnan(run)]
    return not math.isnan(before) and run.size > 0 and median(run) >= before * (1.0 + params.eda_rise_fraction)


def load_golden_vector(csv_path: Path, expected_path: Path) -> dict:
    """Golden vector as GoldenVector.load: window CSV plus expected JSON (detectFrom, baseline, candidates)."""
    if not expected_path.is_file():
        raise ValueError(f"{csv_path.name}: missing {expected_path.name}")
    expected = json.loads(expected_path.read_text(encoding="utf-8"))
    detect_from = pd.Timestamp(expected["detectFrom"]).as_unit("ns")
    raw_baseline = expected.get("baseline")
    baseline = None
    if isinstance(raw_baseline, dict):
        baseline = Baseline(
            computed_at=detect_from,
            rmssd_median=float(raw_baseline["rmssdMedian"]),
            rmssd_mad=float(raw_baseline["rmssdMad"]),
            hr_median=float(raw_baseline["hrMedian"]),
            hr_mad=float(raw_baseline["hrMad"]),
            days_of_data=GOLDEN_BASELINE_DAYS,
        )
    return {
        "name": csv_path.stem,
        "description": str(expected.get("description", "")),
        "windows": _read_golden_csv(csv_path),
        "detect_from": detect_from,
        "baseline": baseline,
        "tolerance_s": int(expected.get("toleranceSeconds", GOLDEN_TOLERANCE_S)),
        "expected_starts": [pd.Timestamp(item["startedAt"]).as_unit("ns") for item in expected["candidates"]],
    }


def _read_golden_csv(path: Path) -> pd.DataFrame:
    """Window rows of a golden CSV; empty cell = null, valid must be true or false."""
    lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not lines or lines[0].strip() != GOLDEN_HEADER:
        raise ValueError(f"{path.name}: header must be '{GOLDEN_HEADER}'")
    rows = []
    for number, line in enumerate(lines[1:], start=2):
        cells = [cell.strip() for cell in line.split(",")]
        if len(cells) != len(GOLDEN_HEADER.split(",")):
            raise ValueError(f"{path.name}:{number}: expected 6 columns")
        if cells[5] not in ("true", "false"):
            raise ValueError(f"{path.name}:{number}: valid must be true or false")
        rows.append((cells[0], *(_optional_float(cell) for cell in cells[1:5]), cells[5] == "true"))
    frame = pd.DataFrame(rows, columns=GOLDEN_HEADER.split(","))
    frame["window_start"] = pd.to_datetime(frame["window_start"], utc=True, format="ISO8601").dt.as_unit("ns")
    return frame.astype({"rmssd": float, "mean_hr": float, "eda_level": float, "motion": float, "valid": bool})


def _optional_float(cell: str) -> float | None:
    """Empty cell is null, anything else a float."""
    return None if cell == "" else float(cell)

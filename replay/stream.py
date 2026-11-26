"""The 30 s decision grid of one person: app windows, activity flags and scripted-session labels for every step.

A step time t is the end of the app window that starts at t - 60 s. The config maps onto the app's parameters once,
in pipeline_params and detector_params; features and detectors reuse them.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

from replay.app_rule import DetectorParams, PipelineParams, compute_windows, percentile_nearest_rank
from replay.config import ReplayConfig, ReplayConfigError
from replay.loader import Recording
from replay.raw_features import warsaw_day_runs
from replay.rawstore import RawStore

STEP_NS = 30 * 1_000_000_000
WINDOW_NS = 60 * 1_000_000_000
NS_PER_SECOND = 1_000_000_000
RAW_LOOKBACK_NS = 90 * 1_000_000_000  # a raw minute counts for the steps up to 90 s after its start
WARSAW = "Europe/Warsaw"
WINDOW_FIELDS = ("rmssd", "mean_hr", "eda_level", "motion", "valid")
_NS_PER_MINUTE = 60 * 1_000_000_000
_HHMM = re.compile(r"(\d{1,2}):(\d{2})")


def to_ns(values) -> np.ndarray:
    """UTC epoch nanoseconds of timestamps, as int64."""
    return pd.DatetimeIndex(pd.to_datetime(values, utc=True)).as_unit("ns").asi8


def minutes_of_day(hhmm: str) -> int:
    """Minutes after local midnight of an HH:MM setting."""
    match = _HHMM.fullmatch(hhmm.strip())
    if match is None or int(match[1]) > 23 or int(match[2]) > 59:
        raise ReplayConfigError(f"time must be HH:MM, got '{hhmm}'")
    return int(match[1]) * 60 + int(match[2])


def local_minutes(index: pd.DatetimeIndex) -> np.ndarray:
    """Warsaw local minute of the day of every timestamp."""
    local = index.tz_convert(WARSAW)
    return np.asarray(local.hour) * 60 + np.asarray(local.minute)


def in_daily_span(minutes: np.ndarray, start: str, end: str) -> np.ndarray:
    """Local minutes in [start, end) on a daily clock. A span that crosses midnight wraps."""
    lo, hi = minutes_of_day(start), minutes_of_day(end)
    if lo < hi:
        return (minutes >= lo) & (minutes < hi)
    if lo > hi:
        return (minutes >= lo) | (minutes < hi)
    return np.zeros(len(minutes), dtype=bool)


def pipeline_params(cfg: ReplayConfig) -> PipelineParams:
    """The app's window pipeline settings, from the windows section."""
    w = cfg.windows
    return PipelineParams(
        min_ibi_ms=w.min_ibi_ms,
        max_ibi_ms=w.max_ibi_ms,
        max_relative_change=w.max_relative_change,
        max_consecutive_rejections=w.max_consecutive_rejections,
        reference_timeout_s=w.reference_timeout_s,
        min_accepted_ratio=w.min_accepted_ratio,
        motion_threshold=w.motion_threshold,
        motion_percentile=w.motion_percentile,
    )


def detector_params(cfg: ReplayConfig) -> DetectorParams:
    """The app's naive rule settings, from the rule section (the baseline schedule is not part of them)."""
    r = cfg.rule
    return DetectorParams(
        k=r.k,
        m=r.m,
        min_consecutive_windows=r.min_consecutive_windows,
        min_baseline_windows=r.min_baseline_windows,
        mad_scale=r.mad_scale,
        base_confidence=r.base_confidence,
        eda_rise_confidence=r.eda_rise_confidence,
        eda_rise_fraction=r.eda_rise_fraction,
    )


def build_stream(rec: Recording, cfg: ReplayConfig) -> pd.DataFrame:
    """One row per 30 s step, indexed by UTC time t (end of the app window), with window and activity flags.

    A step is worn when a beat or a motion sample lies in the 30 s before it, or a raw watch minute started in the
    90 s before it. The grid also spans the raw minutes, so a recording with raw files only still has steps.

    Motion is the app window's value where the window has one (motion_source "window"), else the raw accelerometer's
    value over the 60 s before the step (motion_source "raw", see _raw_motion). frame.attrs["motion_steps"] counts the
    worn steps that have a motion value; scoring needs at least k of them for the activity rows.
    """
    recomputed = _recomputed(rec, cfg)
    table = _window_table(rec, cfg.windows.source, recomputed)
    grid = _grid_ns(rec, table)
    win = table.reindex(pd.Index(grid, dtype="int64"))
    index = pd.DatetimeIndex(pd.to_datetime(grid, unit="ns", utc=True)).rename("t")

    motion, source = _motion(rec, grid, win["motion"].to_numpy(dtype=float), cfg.windows.motion_percentile)
    high = motion > cfg.scoring.high_motion_threshold
    post = _post_motion(grid, high, round(cfg.scoring.post_motion_min * _NS_PER_MINUTE))
    session, session_post = _session_labels(
        grid, rec.sessions, round(cfg.scoring.session_post_min * _NS_PER_MINUTE)
    )
    worn = (_present(to_ns(rec.ibi["ts"]), grid) | _present(to_ns(rec.motion["ts"]), grid)
            | _present(_raw_minutes(rec), grid, RAW_LOOKBACK_NS))
    frame = pd.DataFrame(
        {
            "rmssd": win["rmssd"].to_numpy(dtype=float),
            "mean_hr": win["mean_hr"].to_numpy(dtype=float),
            "eda_level": win["eda_level"].to_numpy(dtype=float),
            "motion": motion,
            "motion_source": source,
            "valid": win["valid"].fillna(False).astype(bool).to_numpy(),
            "has_window": win["present"].fillna(False).astype(bool).to_numpy(),
            "accepted_ratio": _accepted_ratio(recomputed, grid),
            "worn": worn,
            "high_motion": high,
            "post_motion": post,
            "session": session,
            "session_post": session_post,
            "night": in_daily_span(local_minutes(index), cfg.scoring.night_start, cfg.scoring.night_end),
            "local_date": np.asarray(index.tz_convert(WARSAW).strftime("%Y-%m-%d"), dtype=object),
        },
        index=index,
    )
    frame.attrs["motion_steps"] = int((worn & np.isfinite(motion)).sum())
    return frame


def _motion(rec: Recording, grid: np.ndarray, window_motion: np.ndarray,
            percentile: float) -> tuple[np.ndarray, np.ndarray]:
    """Motion per step and its source: the window's value, else the raw accelerometer's (when the recording has raw
    files), else NaN with source "". Returns the values and the sources as object strings."""
    motion = window_motion.copy()
    missing = np.isnan(window_motion)
    if rec.raw is not None and missing.any():
        motion[missing] = _raw_motion(rec.raw, grid[missing], percentile)
    source = np.where(missing, np.where(np.isnan(motion), "", "raw"), "window")
    return motion, source.astype(object)


def _raw_motion(raw: RawStore, grid: np.ndarray, percentile: float) -> np.ndarray:
    """Per step: the app's motion of the 60 s before it, from the raw accelerometer. That is the nearest-rank
    percentile of the per-second population variance of |a| (the app's MotionReducer). Each step takes the stream
    acc_s where its own 60 s window holds an acc_s sample, else acc. NaN where neither stream has a sample in the
    window. Read one Warsaw day at a time."""
    out = np.full(len(grid), np.nan)
    for first, stop in warsaw_day_runs(grid):
        loaded = raw.load(("acc_s", "acc"), _stamp(grid[first] - WINDOW_NS), _stamp(grid[stop - 1]))
        seconds_s, variance_s = _second_variance(loaded["acc_s"])
        seconds_a, variance_a = _second_variance(loaded["acc"])
        for pos in range(first, stop):
            t = int(grid[pos])
            seconds, variance = seconds_s, variance_s
            lo, hi = np.searchsorted(seconds, [t - WINDOW_NS, t], side="left")
            if hi == lo:  # the window holds no acc_s sample: its acc seconds
                seconds, variance = seconds_a, variance_a
                lo, hi = np.searchsorted(seconds, [t - WINDOW_NS, t], side="left")
            out[pos] = percentile_nearest_rank(variance[lo:hi], percentile)
    return out


def _second_variance(frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Per clock second with samples: its start (epoch ns, sorted) and the population variance of |a| in that second."""
    if frame.empty:
        return np.zeros(0, dtype=np.int64), np.zeros(0)
    x, y, z = (frame[axis].to_numpy(dtype=float) for axis in ("x", "y", "z"))
    magnitude = np.sqrt(x * x + y * y + z * z)
    second = to_ns(frame["ts"]) // NS_PER_SECOND * NS_PER_SECOND
    variance = pd.Series(magnitude).groupby(second).var(ddof=0).dropna()
    return variance.index.to_numpy(dtype=np.int64), variance.to_numpy(dtype=float)


def _stamp(ns: int) -> pd.Timestamp:
    """A UTC timestamp from epoch nanoseconds."""
    return pd.Timestamp(int(ns), unit="ns", tz="UTC")


def _recomputed(rec: Recording, cfg: ReplayConfig) -> pd.DataFrame | None:
    """The app's windows computed from the raw IBI, EDA and motion. None without IBI."""
    if rec.ibi.empty:
        return None
    return compute_windows(rec.ibi, rec.eda, rec.motion, pipeline_params(cfg))


def _keyed(frame: pd.DataFrame) -> pd.DataFrame:
    """Window fields keyed by window end (epoch ns), with a flag that the window exists."""
    ends = to_ns(frame["window_start"]) + WINDOW_NS
    return frame[list(WINDOW_FIELDS)].set_axis(pd.Index(ends, dtype="int64")).assign(present=True)


def _window_table(rec: Recording, source: str, recomputed: pd.DataFrame | None) -> pd.DataFrame:
    """Window values by window end. Exported rows win where they exist; recomputed rows fill the rest."""
    parts = []
    if source in ("export", "auto") and rec.windows is not None and not rec.windows.empty:
        parts.append(_keyed(rec.windows))
    if source in ("recompute", "auto") and recomputed is not None and not recomputed.empty:
        parts.append(_keyed(recomputed))
    if not parts:
        return pd.DataFrame(columns=[*WINDOW_FIELDS, "present"], index=pd.Index([], dtype="int64"))
    table = pd.concat(parts)
    return table[~table.index.duplicated(keep="first")]


def _raw_minutes(rec: Recording) -> np.ndarray:
    """Window start (epoch ns) of every raw watch minute the exports hold; empty without raw files."""
    return rec.raw.minutes() if rec.raw is not None else np.zeros(0, dtype=np.int64)


def _grid_ns(rec: Recording, table: pd.DataFrame) -> np.ndarray:
    """Epoch ns of every step, from the first raw sample, window end or raw minute (rounded up) to the last (rounded down)."""
    spans = [to_ns(frame["ts"]) for frame in (rec.ibi, rec.eda, rec.motion) if not frame.empty]
    if not table.empty:
        spans.append(table.index.to_numpy(dtype="int64"))
    minutes = _raw_minutes(rec)
    if minutes.size:
        spans.append(np.array([minutes.min(), minutes.max() + WINDOW_NS], dtype=np.int64))
    if not spans:
        return np.zeros(0, dtype=np.int64)
    first = min(int(span.min()) for span in spans)
    last = max(int(span.max()) for span in spans)
    start = -(-first // STEP_NS) * STEP_NS
    end = last // STEP_NS * STEP_NS
    return np.arange(start, end + 1, STEP_NS, dtype=np.int64)


def _accepted_ratio(recomputed: pd.DataFrame | None, grid: np.ndarray) -> np.ndarray:
    """Share of the window covered by accepted beats, from the recompute (NaN where there is none)."""
    if recomputed is None or recomputed.empty:
        return np.full(len(grid), np.nan)
    ends = to_ns(recomputed["window_start"]) + WINDOW_NS
    ratio = pd.Series(recomputed["accepted_ratio"].to_numpy(dtype=float), index=pd.Index(ends, dtype="int64"))
    return ratio.reindex(pd.Index(grid, dtype="int64")).to_numpy(dtype=float)


def _present(times: np.ndarray, grid: np.ndarray, lookback_ns: int = STEP_NS) -> np.ndarray:
    """Whether a time lies in [t - lookback, t) for every step t (the default: the 30 s before each step)."""
    times = np.sort(times)
    return np.searchsorted(times, grid, side="left") > np.searchsorted(times, grid - lookback_ns, side="left")


def _post_motion(grid: np.ndarray, high: np.ndarray, span_ns: int) -> np.ndarray:
    """Steps that are not high motion but have a high-motion step in the span before them (open interval)."""
    high_ns = grid[high]
    lo = np.searchsorted(high_ns, grid - span_ns, side="right")
    hi = np.searchsorted(high_ns, grid, side="left")
    return ~high & (hi > lo)


def _session_labels(grid: np.ndarray, sessions: pd.DataFrame, post_ns: int) -> tuple[np.ndarray, np.ndarray]:
    """Type of the scripted session a step is inside, and of the session a step is just after (not inside one)."""
    inside = np.full(len(grid), "", dtype=object)
    after = np.full(len(grid), "", dtype=object)
    starts = to_ns(sessions["start"]).tolist()
    ends = to_ns(sessions["end"]).tolist()
    for start, end, kind in zip(starts, ends, sessions["type"].tolist()):
        inside[(grid >= start) & (grid < end)] = kind
        after[(grid >= end) & (grid < end + post_ns)] = kind
    return inside, np.where(inside == "", after, "").astype(object)

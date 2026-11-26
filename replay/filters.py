"""Alerts from detector output: the shared events() of every detector, step filters and the cooldown.

Step filters change the fire flag of each step and keep score and logit. Cooldown acts on the list of alerts.
BaseDetector.events() is the one place where a run becomes alerts, so plain and filtered detectors agree.
"""

from __future__ import annotations

from collections import Counter
from typing import Protocol

import numpy as np
import pandas as pd

from replay.config import CooldownCfg, MuteCfg, PersistenceCfg, ReplayConfig
from replay.loader import Recording
from replay.stream import STEP_NS, WARSAW, WINDOW_NS, in_daily_span, local_minutes, to_ns

_NS_PER_MINUTE = 60 * 1_000_000_000
APP_COOLDOWN_NS = 30 * _NS_PER_MINUTE
# The watch sends its batches every 5 min (WatchTiming.SEND_INTERVAL): a live episode is handled at most about this
# long after its decision time, so only MANUAL marks stored by then can block it (Q1 live check).
APP_SEND_INTERVAL_NS = 5 * _NS_PER_MINUTE


def decision_ns(cfg: ReplayConfig) -> int:
    """The rule's decision time after an episode's start: the windows past the first, then one window."""
    return (cfg.rule.min_consecutive_windows - 1) * STEP_NS + WINDOW_NS


def alert_known_delay_ns(cfg: ReplayConfig) -> int:
    """When the app holds an ALERT row, after the episode's start: the decision time, then one watch send interval."""
    return decision_ns(cfg) + APP_SEND_INTERVAL_NS


def events_from_fire(steps: pd.DataFrame) -> pd.DataFrame:
    """Alerts at the rising edges of `fire`: the first step of each run of True. A gap of over one step breaks a run."""
    fire = steps["fire"].to_numpy(dtype=bool)
    ns = to_ns(steps.index)
    continues = np.zeros(len(fire), dtype=bool)
    continues[1:] = np.diff(ns) <= STEP_NS
    previous = np.zeros(len(fire), dtype=bool)
    previous[1:] = fire[:-1]
    rising = fire & ~(previous & continues)
    return pd.DataFrame({"t": steps.index[rising], "score": steps["score"].to_numpy(dtype=float)[rising]})


class StepFilter(Protocol):
    """Changes the fire flag of each step, given the detector's steps and the stream."""

    def apply(self, steps: pd.DataFrame, stream: pd.DataFrame) -> pd.DataFrame: ...


class BaseDetector:
    """Shared events(): alerts from the rising edges of run()'s fire, then the optional cooldown."""

    name: str
    cooldown: Cooldown | None = None

    def run(self, rec: Recording, stream: pd.DataFrame) -> pd.DataFrame:
        """Per step: score, fire (and logit for model detectors)."""
        raise NotImplementedError

    def events(self, rec: Recording, stream: pd.DataFrame) -> pd.DataFrame:
        """One row per alert: t (UTC) and score, sorted by t."""
        events = events_from_fire(self.run(rec, stream))
        return events if self.cooldown is None else self.cooldown.apply(events)


class ActivityMute:
    """No alert in the `minutes` after a step whose motion is above the threshold (that step included)."""

    def __init__(self, cfg: MuteCfg) -> None:
        self.span_ns = round(cfg.minutes * _NS_PER_MINUTE)
        self.threshold = cfg.motion_threshold

    def apply(self, steps: pd.DataFrame, stream: pd.DataFrame) -> pd.DataFrame:
        high = to_ns(stream.index[(stream["motion"] > self.threshold).to_numpy()])
        ns = to_ns(steps.index)
        lo = np.searchsorted(high, ns - self.span_ns, side="right")
        hi = np.searchsorted(high, ns, side="right")
        muted = hi > lo
        return steps.assign(fire=steps["fire"].to_numpy(dtype=bool) & ~muted)


class Persistence:
    """Fire only when at least k of the last m grid steps (that step included) fired. Missing steps count as False."""

    def __init__(self, cfg: PersistenceCfg) -> None:
        self.k = cfg.k
        self.m = cfg.m

    def apply(self, steps: pd.DataFrame, stream: pd.DataFrame) -> pd.DataFrame:
        if steps.empty:
            return steps
        grid = pd.date_range(steps.index[0], steps.index[-1], freq=pd.Timedelta(seconds=30))
        raw = steps["fire"].reindex(grid, fill_value=False).astype(float)
        count = raw.rolling(self.m, min_periods=1).sum()
        return steps.assign(fire=(count.reindex(steps.index) >= self.k).to_numpy(dtype=bool))


class Cooldown:
    """Keeps an alert only if it is `minutes` after the last kept one, within the daily limit, outside quiet hours."""

    def __init__(self, cfg: CooldownCfg) -> None:
        if (cfg.quiet_start is None) != (cfg.quiet_end is None):
            raise ValueError("cooldown quiet_start and quiet_end must be set together")
        self.gap_ns = round(cfg.minutes * _NS_PER_MINUTE)
        self.daily_limit = cfg.daily_limit
        self.quiet = (cfg.quiet_start, cfg.quiet_end) if cfg.quiet_start is not None else None

    def apply(self, events: pd.DataFrame) -> pd.DataFrame:
        if events.empty:
            return events
        times = pd.DatetimeIndex(events["t"])
        ns = to_ns(times).tolist()
        if self.quiet is None:
            quiet = np.zeros(len(ns), dtype=bool)
        else:
            quiet = in_daily_span(local_minutes(times), *self.quiet)
        days = np.asarray(times.tz_convert(WARSAW).strftime("%Y-%m-%d"), dtype=object).tolist()
        keep = np.zeros(len(ns), dtype=bool)
        last: int | None = None
        per_day: Counter[str] = Counter()
        for i, (t, is_quiet, day) in enumerate(zip(ns, quiet.tolist(), days)):
            if is_quiet or (last is not None and t - last < self.gap_ns):
                continue
            if self.daily_limit is not None and per_day[day] >= self.daily_limit:
                continue
            keep[i] = True
            last = t
            per_day[day] += 1
        return events[keep].reset_index(drop=True)


def app_cooldown_keep(starts: np.ndarray, marks: np.ndarray, seen_after_start_ns: int = APP_COOLDOWN_NS) -> np.ndarray:
    """Mask of the replayed episodes the app would store, from the episode starts and the MANUAL marks (ns).

    Mirrors DetectionOrchestrator.handle in the app: an episode is skipped when a moment that is already stored lies
    in the open interval (start - 30 min, start + 30 min): MomentDao.countBetween counts `from <= started_at < to`
    with from = start - 30 min + 1 ms and to = start + 30 min. The app handles episodes oldest first and stores each
    kept one at once, so only the nearest kept episode before an episode can block it; a skipped episode is not
    stored. A MANUAL mark blocks only if it is already stored when the episode is handled: marks are counted up to
    `start + seen_after_start_ns` (the caller passes the decision delay plus the watch send interval), never later.
    """
    keep = np.zeros(len(starts), dtype=bool)
    marks = np.sort(marks)
    last_kept: int | None = None
    seen = min(APP_COOLDOWN_NS, seen_after_start_ns)
    for index in np.argsort(starts, kind="stable").tolist():
        start = int(starts[index])
        lo = np.searchsorted(marks, start - APP_COOLDOWN_NS, side="right")
        hi = np.searchsorted(marks, start + seen, side="left")
        if hi > lo or (last_kept is not None and start - last_kept < APP_COOLDOWN_NS):
            continue
        keep[index] = True
        last_kept = start
    return keep


class FilteredDetector(BaseDetector):
    """A detector with its step filters (applied in order) and an optional cooldown on its alerts."""

    def __init__(
        self,
        base: BaseDetector,
        step_filters: list[StepFilter],
        cooldown: Cooldown | None,
        name: str,
    ) -> None:
        self.base = base
        self.step_filters = list(step_filters)
        self.cooldown = cooldown
        self.name = name

    def run(self, rec: Recording, stream: pd.DataFrame) -> pd.DataFrame:
        steps = self.base.run(rec, stream)
        for step_filter in self.step_filters:
            steps = step_filter.apply(steps, stream)
        return steps

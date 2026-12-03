"""Detectors: a per-step score and fire flag from the stream. Alerts come from the shared events() in filters.py.

RuleDetector runs the app's rule on the stream, with the baseline refreshed on the configured schedule.
LogRegDetector scores a logistic model (ModelSpec, model_spec.py) on the registry features (features.py), with the
person baselines of pdev.py.
"""

from __future__ import annotations

import dataclasses
import math
from typing import Protocol

import numpy as np
import pandas as pd

from replay import onwrist, pdev
from replay.app_rule import Baseline, compute_baseline, qualifies
from replay.config import ReplayConfig, ReplayConfigError
from replay.features import FeatureContext, compute_features
from replay.filters import BaseDetector, alert_known_delay_ns
from replay.loader import Recording
from replay.model_spec import PDEV_SUFFIX, ModelSpec, logits
from replay.stream import WARSAW, WINDOW_NS, detector_params, to_ns

_NS_PER_DAY = 86_400 * 1_000_000_000
_NS_PER_MINUTE = 60 * 1_000_000_000


class Detector(Protocol):
    """What variants.py builds and scoring.py runs."""

    name: str

    def run(self, rec: Recording, stream: pd.DataFrame) -> pd.DataFrame:
        """Per step: score (NaN = not computable), fire, and logit for model detectors."""
        ...

    def events(self, rec: Recording, stream: pd.DataFrame) -> pd.DataFrame:
        """One row per alert: t (UTC) and score, sorted by t."""
        ...


class _Memo:
    """Keeps the last output with the recording and grid it was made from. Variants sharing a base detector reuse it."""

    def __init__(self) -> None:
        self._key: tuple[object, object] | None = None
        self._value: pd.DataFrame | None = None

    def get(self, rec: Recording, index: pd.Index, make) -> pd.DataFrame:
        if self._key is None or self._key[0] is not rec or self._key[1] is not index:
            self._value = make()
            self._key = (rec, index)
        assert self._value is not None
        return self._value


def sigmoid(x: np.ndarray) -> np.ndarray:
    """Logistic function; NaN stays NaN."""
    return 0.5 * (1.0 + np.tanh(0.5 * x))


def _warsaw_midnight(instant: pd.Timestamp) -> pd.Timestamp:
    """Midnight (Europe/Warsaw) of the local day of an instant."""
    return pd.Timestamp(instant.tz_convert(WARSAW).tz_localize(None).normalize(), tz=WARSAW)


def _learning_end(learning_start: pd.Timestamp, days: float) -> pd.Timestamp:
    """The Warsaw midnight that ends the learning period: whole calendar days after its start, plus a fraction of a day
    counted from that midnight."""
    whole = math.floor(days)
    midnight = (learning_start.tz_localize(None) + pd.DateOffset(days=whole)).tz_localize(WARSAW)
    return midnight + pd.Timedelta(days=days - whole)


def refresh_instants(first: pd.Timestamp, last: pd.Timestamp, refresh_hours: float) -> list[pd.Timestamp]:
    """Refresh instants up to `last`: Warsaw local midnight of each day, then every refresh_hours inside that day."""
    step = pd.Timedelta(hours=refresh_hours)
    days = pd.date_range(
        first.tz_convert(WARSAW).tz_localize(None).normalize(),
        last.tz_convert(WARSAW).tz_localize(None).normalize(),
        freq="D",
    )
    instants = []
    for day in days:
        midnight = pd.Timestamp(day, tz=WARSAW)
        next_midnight = pd.Timestamp(day + pd.Timedelta(days=1), tz=WARSAW)
        k = 0
        while True:
            instant = midnight + k * step
            if instant >= next_midnight or instant > last:
                break
            instants.append(instant)
            k += 1
    return instants


class RuleDetector(BaseDetector):
    """The app's naive rule on the stream, with the app's baseline schedule (BaselineWorker).

    Nothing is computed before the learning period ends. The first baseline comes from the learning period's windows,
    later refreshes from the rolling history. A refresh with too little data keeps the previous baseline. A refresh
    instant's baseline serves the steps up to the next instant.
    """

    def __init__(self, cfg: ReplayConfig, name: str = "rule") -> None:
        if not 0 < cfg.rule.refresh_hours <= 24:
            raise ReplayConfigError("rule.refresh_hours must be in (0, 24]")
        self.cfg = cfg
        self.name = name
        self.params = detector_params(cfg)
        self._memo = _Memo()

    def run(self, rec: Recording, stream: pd.DataFrame) -> pd.DataFrame:
        return self._memo.get(rec, stream.index, lambda: self._score(stream))

    def _score(self, stream: pd.DataFrame) -> pd.DataFrame:
        index = stream.index
        grid = to_ns(index)
        frame = pd.DataFrame(
            {
                "window_start": index - pd.Timedelta(nanoseconds=WINDOW_NS),
                "rmssd": stream["rmssd"].to_numpy(dtype=float),
                "mean_hr": stream["mean_hr"].to_numpy(dtype=float),
                "eda_level": stream["eda_level"].to_numpy(dtype=float),
                "valid": stream["valid"].to_numpy(dtype=bool),
            }
        )
        has_window = stream["has_window"].to_numpy(dtype=bool)
        n = len(index)
        qualify = np.zeros(n, dtype=bool)
        has_baseline = np.zeros(n, dtype=bool)
        if has_window.any():
            # The learning period starts on the Warsaw day of the first window, as the app's earliest window does.
            first_window = index[int(np.argmax(has_window))] - pd.Timedelta(nanoseconds=WINDOW_NS)
            learning_start = _warsaw_midnight(first_window)
            learning_end = _learning_end(learning_start, self.cfg.rule.learning_days)
            instants = refresh_instants(index[0], index[-1], self.cfg.rule.refresh_hours)
            instant_ns = to_ns(pd.DatetimeIndex(instants))
            starts = np.searchsorted(grid, instant_ns, side="right")
            ends = np.append(starts[1:], n)
            baseline: Baseline | None = None
            for k, instant in enumerate(instants):
                a, b = int(starts[k]), int(ends[k])
                if instant < learning_end or b <= a:  # the app stores nothing during the learning period
                    continue
                baseline = self._refresh(
                    frame, grid, has_window, int(instant_ns[k]), learning_start.value, learning_end.value, baseline
                )
                if baseline is None:
                    continue
                has_baseline[a:b] = True
                qualify[a:b] = qualifies(frame.iloc[a:b], baseline, self.params)
        run_length = _run_lengths(qualify)
        score = np.where(qualify, 1.0, np.where(has_baseline & has_window, 0.0, np.nan))
        fire = run_length >= self.params.min_consecutive_windows
        return pd.DataFrame({"score": score, "fire": fire}, index=index)

    def _refresh(
        self,
        frame: pd.DataFrame,
        grid: np.ndarray,
        has_window: np.ndarray,
        instant_ns: int,
        learning_start_ns: int,
        learning_end_ns: int,
        stored: Baseline | None,
    ) -> Baseline | None:
        """The baseline a refresh stores: the first one from the learning period, later ones from the rolling history.

        Without enough data the stored baseline stays in use (BaselineUpdater keeps the previous one).
        """
        new = None
        if stored is None:
            new = compute_baseline(
                self._windows_between(frame, grid, has_window, learning_start_ns, learning_end_ns), self.params
            )
        if new is None:
            rolling_ns = round(self.cfg.rule.rolling_days * _NS_PER_DAY)
            new = compute_baseline(
                self._windows_between(frame, grid, has_window, instant_ns - rolling_ns, instant_ns), self.params
            )
        return stored if new is None else new

    def _windows_between(
        self, frame: pd.DataFrame, grid: np.ndarray, has_window: np.ndarray, start_ns: int, end_ns: int
    ) -> pd.DataFrame:
        """Existing windows that start at or after start_ns and end at or before end_ns (a window is used once it ends)."""
        lo = np.searchsorted(grid, start_ns + WINDOW_NS, side="left")
        hi = np.searchsorted(grid, end_ns, side="right")
        return frame.iloc[lo:hi][has_window[lo:hi]]


class LogRegDetector(BaseDetector):
    """A logistic model on the registry features: person baselines, then the logit of model_spec.logits.

    Steps where the watch is not worn get NaN (no score, no alert), even when imputation could fill their features.
    """

    def __init__(self, spec: ModelSpec, cfg: ReplayConfig) -> None:
        self.spec = spec
        self.name = spec.name
        self.cfg = cfg
        self.threshold = spec.threshold
        self.lookback_s: float = cfg.lookback_s if spec.lookback_s is None else spec.lookback_s
        centred = [] if spec.person_baseline is None else spec.person_baseline["columns"]
        self.registry_names = list(dict.fromkeys([*spec.base_features, *centred]))
        self._memo = _Memo()

    def run(self, rec: Recording, stream: pd.DataFrame) -> pd.DataFrame:
        return self._memo.get(rec, stream.index, lambda: self._score(rec, stream))

    def _score(self, rec: Recording, stream: pd.DataFrame) -> pd.DataFrame:
        ctx = FeatureContext(rec, stream.index, self.lookback_s, self.cfg)
        table = compute_features(self.registry_names, ctx)
        if self.spec.person_baseline is not None:
            table = self._with_person_baseline(table, ctx)
        logit = np.where(stream["worn"].to_numpy(dtype=bool), logits(self.spec, table), np.nan)
        score = sigmoid(logit)
        return pd.DataFrame({"score": score, "fire": score >= self.threshold, "logit": logit}, index=stream.index)

    def _with_person_baseline(self, table: pd.DataFrame, ctx: FeatureContext) -> pd.DataFrame:
        """The table with one <column>_pdev per person-baseline column, causal (see pdev.py)."""
        baseline = self.spec.person_baseline
        columns = baseline["columns"]
        moments = pdev.survey_moments(ctx.rec.surveys, alert_known_delay_ns(self.cfg))
        survey_mode = self.cfg.model.pdev_mode == "survey_moments"
        at_moments = self._moment_values(ctx, moments[0], columns) if survey_mode else {}
        refresh_ns = round(self.cfg.model.pdev_refresh_min * _NS_PER_MINUTE)
        on_wrist_only = self.cfg.model.pdev_mode == "steps" and self.cfg.model.pdev_record == "on_wrist"
        if on_wrist_only and ctx.rec.raw is None:
            raise ReplayConfigError(
                "model.pdev_record on_wrist needs raw watch files; use pdev_record all for recordings without them"
            )
        record = onwrist.on_wrist(ctx.rec.raw, ctx.grid_ns) if on_wrist_only else None
        deviations = {
            f"{column}{PDEV_SUFFIX}": pdev.deviation(
                table[column].to_numpy(dtype=float), ctx.grid_ns, moments, at_moments.get(column),
                mode=self.cfg.model.pdev_mode, min_prior=baseline["min_prior"], refresh_ns=refresh_ns,
                record=record,
            )
            for column in columns
        }
        return table.assign(**deviations)

    def _moment_values(self, ctx: FeatureContext, value_ns: np.ndarray, columns: list[str]) -> dict[str, np.ndarray]:
        """Each column at the moments' own value times, as training computed it: the window ends at the moment. Every
        moment is computed, so raw.every_steps does not apply to them. A moment outside the raw coverage is NaN."""
        times = np.unique(value_ns)
        if times.size == 0:
            return {column: np.zeros(0) for column in columns}
        cfg = dataclasses.replace(self.cfg, raw=dataclasses.replace(self.cfg.raw, every_steps=1))
        grid = pd.DatetimeIndex(pd.to_datetime(times, unit="ns", utc=True)).as_unit("ns")
        table = compute_features(list(columns), FeatureContext(ctx.rec, grid, self.lookback_s, cfg))
        at = np.searchsorted(times, value_ns)  # each moment's row in the moment grid
        return {column: table[column].to_numpy(dtype=float)[at] for column in columns}


def _run_lengths(flags: np.ndarray) -> np.ndarray:
    """Length of the run of True that each step ends (0 where the step is False)."""
    idx = np.arange(len(flags))
    last_false = np.maximum.accumulate(np.where(flags, -1, idx))
    return np.where(flags, idx - last_false, 0)

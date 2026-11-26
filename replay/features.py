"""Feature registry for the model detectors: one value per grid step, from the look-back [t - lookback_s, t).

Look-back bounds come from np.searchsorted over sorted sample times. Accepted beats are cleaned once per recording
(FeatureContext caches them), so every feature of a run shares one pass.

The app-lite watch features (sensor_features.APP_LITE_FEATURES) read the raw IBIs and the per-second motion variances
with the app's own segments: always the 150 s before t, whatever lookback_s says. Their formulas are sensor_features'
(the training code), so the numbers match. Each block is computed once per context and read by its registry entries.

The app-full features (APP_FULL_PREFIXES) are not in the registry: they come from the raw adapter
(raw_features.app_full_table), which calls sensor_features.window_features per step. They are computed once per
context for all the app-full names asked for; a recording without raw files gives NaN for them.
"""

from __future__ import annotations

import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path

import numpy as np
import pandas as pd

from replay import raw_features
from replay.app_rule import accepted_mask, percentile_nearest_rank
from replay.config import ReplayConfig
from replay.loader import Recording
from replay.stream import pipeline_params, to_ns

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
import sensor_features as sf  # noqa: E402 (the training code, read-only)

MOTION_PERCENTILE = 0.9
MIN_BEATS_HR = 2
MIN_BEATS_RMSSD = 3
RUN_GAP_S = 3.0  # app-lite: beats more than this apart start a new run
APP_FULL_PREFIXES = ("motion_", "hrm_", "ppg_", "pressure_", "light_", "ped_", "cov_", "gapmax_")
_NS_PER_S = 1_000_000_000
_LITE_SEGMENT_NS = {seg: (round(lo * _NS_PER_S), round(hi * _NS_PER_S)) for seg, (lo, hi) in sf._LITE_SEGMENTS.items()}
LITE_MOTION_NAMES = tuple(name for name in sf.APP_LITE_FEATURES if name.startswith("lite_mv_"))
LITE_BEAT_NAMES = tuple(name for name in sf.APP_LITE_FEATURES if not name.startswith("lite_mv_"))
_BEAT_STATS = ("hr_mean", "hr_std", "sdnn", "rmssd", "pnn50", "valid_ibi_frac", "n_beats")


@dataclass(eq=False)
class FeatureContext:
    """One recording on one grid. The cleaned beats and motion samples are computed on first use."""

    rec: Recording
    grid: pd.DatetimeIndex
    lookback_s: float
    cfg: ReplayConfig
    raw_cache: dict[str, np.ndarray] = field(default_factory=dict, repr=False)  # app-full columns, by name

    @cached_property
    def grid_ns(self) -> np.ndarray:
        return to_ns(self.grid)

    @cached_property
    def lookback_ns(self) -> int:
        return round(self.lookback_s * _NS_PER_S)

    @cached_property
    def beats(self) -> tuple[np.ndarray, np.ndarray]:
        """Accepted beats in time order: (ts ns, ibi ms). The accepted mask runs over the whole recording once."""
        ibi = self.rec.ibi
        ns = to_ns(ibi["ts"])
        order = np.argsort(ns, kind="stable")
        ns = ns[order]
        ibi_ms = ibi["ibi_ms"].to_numpy(np.int64)[order]
        status = ibi["status"].to_numpy(np.int64)[order]
        keep = accepted_mask(ns // 1_000_000, ibi_ms, status, pipeline_params(self.cfg))
        return ns[keep], ibi_ms[keep]

    @cached_property
    def motion(self) -> tuple[np.ndarray, np.ndarray]:
        """Motion samples with a value, in time order: (ts ns, variance)."""
        frame = self.rec.motion
        ns = to_ns(frame["ts"])
        values = frame["variance"].to_numpy(float)
        order = np.argsort(ns, kind="stable")
        ns, values = ns[order], values[order]
        keep = ~np.isnan(values)
        return ns[keep], values[keep]

    @cached_property
    def lite_motion(self) -> dict[str, np.ndarray]:
        """The nine app-lite motion features on the grid (see _lite_motion_block)."""
        ts, values = self.motion
        return _lite_motion_block(ts, values, self.grid_ns)

    @cached_property
    def lite_beats(self) -> dict[str, np.ndarray]:
        """The eleven app-lite beat features on the grid, from the raw IBIs in time order (see _lite_beats_block)."""
        ibi = self.rec.ibi
        if ibi.empty:
            return _nan_block(LITE_BEAT_NAMES, self.grid_ns.size)
        ns = to_ns(ibi["ts"])
        order = np.argsort(ns, kind="stable")
        ibi_ms = ibi["ibi_ms"].to_numpy(np.int64)[order]
        status = ibi["status"].to_numpy(np.int64)[order]
        return _lite_beats_block(ns[order], ibi_ms, status, self.grid_ns)

    def bounds(self, ts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Index range [lo, hi) of the sorted sample times `ts` inside [t - lookback, t), for every grid step t."""
        lo = np.searchsorted(ts, self.grid_ns - self.lookback_ns, side="left")
        hi = np.searchsorted(ts, self.grid_ns, side="left")
        return lo, hi


REGISTRY: dict[str, Callable[[FeatureContext], np.ndarray]] = {}


def register(name: str) -> Callable[[Callable[[FeatureContext], np.ndarray]], Callable[[FeatureContext], np.ndarray]]:
    """Adds a feature function to REGISTRY under `name`."""

    def decorator(fn: Callable[[FeatureContext], np.ndarray]) -> Callable[[FeatureContext], np.ndarray]:
        if name in REGISTRY:
            raise ValueError(f"feature {name} is registered twice")
        REGISTRY[name] = fn
        return fn

    return decorator


def is_app_full(name: str) -> bool:
    """Whether a name belongs to the app-full features (computed by the raw adapter, not the registry)."""
    return name.startswith(APP_FULL_PREFIXES)


def _prefix(values: np.ndarray) -> np.ndarray:
    """Running sums with a leading zero: the sum over [lo, hi) is prefix[hi] - prefix[lo]."""
    return np.concatenate([[0], np.cumsum(values)])


def _nan_block(names: tuple[str, ...], size: int) -> dict[str, np.ndarray]:
    """One all-NaN column per name."""
    return {name: np.full(size, np.nan) for name in names}


def _segment_bounds(ts: np.ndarray, grid: np.ndarray) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Index range [start, stop) of the samples of each app-lite segment, for every grid step (ts sorted, ns)."""
    return {seg: (np.searchsorted(ts, grid + lo, side="left"), np.searchsorted(ts, grid + hi, side="left"))
            for seg, (lo, hi) in _LITE_SEGMENT_NS.items()}


def beat_validity(ts: np.ndarray, ibi_ms: np.ndarray, status: np.ndarray) -> np.ndarray:
    """App-lite validity of the beats in time order (ts in ns): status 0, an IBI of 300 to 1500 ms, and steady within
    its run. A run ends at a gap of more than RUN_GAP_S. The first beat of a run is steady; any other differs from the
    IBI before it by less than 30 %, valid or not, as sensor_features._beats does."""
    ibi = ibi_ms.astype(float)
    plausible = (status == 0) & (ibi >= sf.PPG_IBI_MS[0]) & (ibi <= sf.PPG_IBI_MS[1])
    first = np.ones(ibi.size, dtype=bool)
    first[1:] = np.diff(ts) > round(RUN_GAP_S * _NS_PER_S)
    steady = first.copy()
    steady[1:] |= np.abs(np.diff(ibi)) < sf.PPG_MAX_SUCCESSIVE_CHANGE * ibi[:-1]
    return plausible & steady


def _lite_motion_block(ts: np.ndarray, values: np.ndarray, grid: np.ndarray) -> dict[str, np.ndarray]:
    """The nine motion features per grid step, from the per-second variances (ts = the second's start, ns).

    The formulas are sensor_features._lite_motion's after its per-second step. A second belongs to a segment by its
    start. A recording without any motion value gives NaN everywhere, the coverage included."""
    out = _nan_block(LITE_MOTION_NAMES, grid.size)
    if ts.size == 0:
        return out
    bounds = _segment_bounds(ts, grid)
    for k in range(grid.size):
        for seg in _LITE_SEGMENT_NS:
            vs = values[bounds[seg][0][k]:bounds[seg][1][k]]
            out[f"lite_mv_mean_{seg}"][k] = sf._mean(vs)
            out[f"lite_mv_active_frac_{seg}"][k] = float(np.mean(vs > sf.LITE_ACTIVE_VAR)) if vs.size else np.nan
        pre = values[bounds["pre"][0][k]:bounds["pre"][1][k]]
        out["lite_mv_p90_pre"][k] = sf._pct(pre, 90)
        out["lite_mv_logmean_pre"][k] = float(np.mean(np.log10(pre + 1e-4))) if pre.size else np.nan
        out["lite_mv_cov_pre"][k] = pre.size / sf.PRE_S
    return out


def _lite_beats_block(ts: np.ndarray, ibi_ms: np.ndarray, status: np.ndarray, grid: np.ndarray) -> dict[str, np.ndarray]:
    """The eleven beat features per grid step, from the raw IBIs (ts = the closing beat, ns, in time order).

    Each IBI sits in the segment of its closing beat. The features are sensor_features._lite_beats' on the valid IBIs
    (beat_validity); the slope and the segment counts follow it too. Beats at or after t are never used."""
    out = _nan_block(LITE_BEAT_NAMES, grid.size)
    valid = beat_validity(ts, ibi_ms, status)
    ibi = ibi_ms.astype(float)
    bounds = _segment_bounds(ts, grid)
    for k, t in enumerate(grid.tolist()):
        good, rel, n_all = _valid_beats(ts, ibi, valid, bounds, "pre", k, t)
        feats = sf._ibi_features(good, n_all, timed=True)
        for name in _BEAT_STATS:
            out[f"lite_{name}_pre"][k] = feats[name]
        out["lite_hr_slope_pre"][k] = sf._slope_per_min(rel, 60000.0 / good)
        early, _, _ = _valid_beats(ts, ibi, valid, bounds, "early", k, t)
        out["lite_hr_mean_early"][k] = sf._mean(60000.0 / early)
        last, _, n_last = _valid_beats(ts, ibi, valid, bounds, "last60", k, t)
        last_feats = sf._ibi_features(last, n_last, timed=True)
        out["lite_hr_mean_last60"][k] = last_feats["hr_mean"]
        out["lite_rmssd_last60"][k] = last_feats["rmssd"]
    return out


def _valid_beats(ts: np.ndarray, ibi: np.ndarray, valid: np.ndarray, bounds: dict, seg: str, k: int,
                 t: int) -> tuple[np.ndarray, np.ndarray, int]:
    """The valid IBIs (ms) of one segment at grid step k, their closing-beat seconds from t, and the segment's beat count."""
    lo, hi = bounds[seg][0][k], bounds[seg][1][k]
    keep = valid[lo:hi]
    return ibi[lo:hi][keep], (ts[lo:hi][keep] - t) / _NS_PER_S, int(hi - lo)


def _block_feature(block: str, name: str) -> Callable[[FeatureContext], np.ndarray]:
    """A registry function that reads one column of a cached app-lite block of the context."""

    def feature(ctx: FeatureContext) -> np.ndarray:
        return getattr(ctx, block)[name]

    return feature


for _name in LITE_MOTION_NAMES:
    register(_name)(_block_feature("lite_motion", _name))
for _name in LITE_BEAT_NAMES:
    register(_name)(_block_feature("lite_beats", _name))


@register("hr_mean")
def hr_mean(ctx: FeatureContext) -> np.ndarray:
    """Heart rate from the mean accepted IBI in the look-back (NaN with fewer than 2 accepted beats)."""
    ts, ibi = ctx.beats
    lo, hi = ctx.bounds(ts)
    count = hi - lo
    prefix = _prefix(ibi)
    total = prefix[hi] - prefix[lo]
    with np.errstate(divide="ignore", invalid="ignore"):
        bpm = 60_000.0 * count / total
    return np.where(count >= MIN_BEATS_HR, bpm, np.nan)


@register("rmssd")
def rmssd(ctx: FeatureContext) -> np.ndarray:
    """RMSSD of successive accepted beats that both lie in the look-back (NaN with fewer than 3 accepted beats)."""
    ts, ibi = ctx.beats
    lo, hi = ctx.bounds(ts)
    squares = np.zeros(len(ibi), dtype=np.int64)
    squares[1:] = np.square(np.diff(ibi))
    prefix = _prefix(squares)
    count = hi - lo
    start = np.where(count >= 1, lo + 1, hi)
    sums = prefix[hi] - prefix[start]
    with np.errstate(divide="ignore", invalid="ignore"):
        value = np.sqrt(sums / (count - 1))
    return np.where(count >= MIN_BEATS_RMSSD, value, np.nan)


@register("motion_p90")
def motion_p90(ctx: FeatureContext) -> np.ndarray:
    """Nearest-rank 90th percentile of the per-second motion variance in the look-back (NaN without samples)."""
    ts, values = ctx.motion
    lo, hi = ctx.bounds(ts)
    return np.array(
        [percentile_nearest_rank(values[a:b], MOTION_PERCENTILE) for a, b in zip(lo.tolist(), hi.tolist())],
        dtype=float,
    )


def _raw_columns(ctx: FeatureContext, names: list[str]) -> dict[str, np.ndarray]:
    """App-full columns from the raw adapter. The names not yet in the context's cache are computed together, once."""
    missing = [name for name in names if name not in ctx.raw_cache]
    if missing:
        known = raw_features.known_names(ctx.cfg.raw)
        unknown = [name for name in missing if name not in known]
        if unknown:
            raise ValueError(f"unknown feature(s): {', '.join(unknown)}")
        if ctx.rec.raw is None:
            table = pd.DataFrame(np.nan, index=ctx.grid, columns=missing)
        else:
            table = raw_features.app_full_table(ctx.rec.raw, ctx.grid, missing, ctx.cfg.raw)
        ctx.raw_cache.update({name: table[name].to_numpy(float) for name in missing})
    return {name: ctx.raw_cache[name] for name in names}


def compute_features(names: list[str], ctx: FeatureContext) -> pd.DataFrame:
    """Columns `names` (in that order) on the context's grid. App-full names come from the raw adapter."""
    unknown = [name for name in names if name not in REGISTRY and not is_app_full(name)]
    if unknown:
        raise ValueError(f"unknown feature(s): {', '.join(unknown)}")
    raw_names = [name for name in names if name not in REGISTRY]
    columns = _raw_columns(ctx, raw_names) if raw_names else {}
    return pd.DataFrame({name: columns[name] if name in columns else REGISTRY[name](ctx) for name in names},
                        index=ctx.grid, columns=list(names))

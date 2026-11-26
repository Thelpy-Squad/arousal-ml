"""App-full features from the watch's raw streams, through the training code (sensor_features.window_features).

For each grid step t, the samples in [t - 150 s, t) of the raw streams are mapped onto the training sensor tables
(RawCfg and docs/replay-tool.md) and passed to window_features(..., causal=True), so the definitions are the training
code's own. The window is exactly the 150 s before t, as in training. Raw data is read one Warsaw day at a time,
with a lead-in, through RawStore.load; a step only ever slices what lies before it.
"""

from __future__ import annotations

import sys
from collections.abc import Callable, Sequence
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from replay.config import RawCfg
from replay.rawstore import RawStore

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
import sensor_features as sf  # noqa: E402 (the training code, read-only)

SLICE_S = sf.PRE_S  # the samples a step may use: exactly its training window, [t - 150 s, t)
LEAD_S = 300.0  # chunk lead-in before a day's first step; it grows to cover the light fill (see _lead_ns)
WINDOW_SENSORS = ("ACC", "GRAV", "GYR", "HRM", "HRM_RAW", "PRESSURE", "LIGHT", "PEDOMETER")
LITE_NAMES = ("lite_hr_mean_pre", "lite_rmssd_pre")  # the app-lite beat inputs compared by the Q1 source check
WARSAW = "Europe/Warsaw"
_NS = 1_000_000_000

Table = tuple[pd.DataFrame, np.ndarray]  # a sensor's samples and their epoch ns


def _hrm_stream(cfg: RawCfg) -> str:
    return "hra" if cfg.hrm_source == "hra" else "hr"


def _ppg_stream(cfg: RawCfg) -> str:
    return "ppgr" if cfg.ppg_source.startswith("ppgr:") else "ppg"


def _ppg_column(cfg: RawCfg) -> str:
    return cfg.ppg_source.split(":", 1)[1] if cfg.ppg_source.startswith("ppgr:") else "green"


def _streams(sensor: str, cfg: RawCfg) -> tuple[str, ...]:
    """The raw streams a training sensor is built from."""
    streams = {
        "ACC": ("acc",), "ACC_S": ("acc_s",), "GRAV": ("grav",), "GYR": ("gyr",),
        "HRM": (_hrm_stream(cfg),), "HRM_RAW": (_ppg_stream(cfg),), "PRESSURE": ("prs",),
        "LIGHT": ("lux",), "PEDOMETER": ("stp",),
    }
    return streams[sensor]


def _one_column(columns: Sequence[str], column: str, values: np.ndarray) -> dict[str, np.ndarray]:
    """The values in one named column; the other columns are NaN."""
    return {name: values if name == column else np.full(len(values), np.nan) for name in columns}


def _indexed(frame: pd.DataFrame, values: dict[str, np.ndarray]) -> pd.DataFrame:
    """A sensor table on the naive UTC index that the training windows use (they compare it with naive times)."""
    index = pd.DatetimeIndex(frame["ts"].dt.tz_localize(None)).as_unit("ns")
    return pd.DataFrame(values, index=index)


def light_one_hz(samples: pd.Series, ffill_s: float) -> pd.DataFrame:
    """Light as one value per second. Each clock second takes its last sample, labelled with the second's END, so a
    value is only used once its second is over. Forward fill for at most ffill_s seconds; seconds still empty are
    dropped. Returns the column light_level on the naive index."""
    last = pd.Series(samples.to_numpy(float), index=samples.index.floor("s")).groupby(level=0).last()
    labels = last.index + pd.Timedelta(seconds=1)
    grid = pd.date_range(labels[0], labels[-1], freq="1s").as_unit("ns")
    values = pd.Series(last.to_numpy(float), index=labels.as_unit("ns")).reindex(grid).ffill(limit=round(ffill_s))
    values = values.dropna()
    return pd.DataFrame({"light_level": values.to_numpy(float)}, index=pd.DatetimeIndex(values.index).as_unit("ns"))


def _sensor_frame(sensor: str, loaded: dict[str, pd.DataFrame], cfg: RawCfg) -> pd.DataFrame | None:
    """One training sensor table from the loaded streams; None when its stream has no rows in the chunk."""
    frame = loaded.get(_streams(sensor, cfg)[0])
    if frame is None or frame.empty:
        return None
    if sensor in ("ACC", "ACC_S", "GRAV"):
        return _indexed(frame, {c: frame[c].to_numpy(float) for c in ("x", "y", "z")})
    if sensor == "GYR":
        return _indexed(frame, {c: frame[c].to_numpy(float) * cfg.gyro_scale for c in ("x", "y", "z")})
    if sensor == "HRM":
        bpm = frame["bpm"].to_numpy(float)
        zero = frame["accuracy"].to_numpy(float) <= 0 if cfg.hrm_source == "hra" else bpm <= 0
        return _indexed(frame, _one_column(cfg.hrm_columns, cfg.hrm_column, np.where(zero, 0.0, bpm)))
    if sensor == "HRM_RAW":
        return _indexed(frame, {"light_intensity": frame[_ppg_column(cfg)].to_numpy(float)})
    if sensor == "PRESSURE":
        return _indexed(frame, _one_column(cfg.pressure_columns, cfg.pressure_column, frame["hpa"].to_numpy(float)))
    if sensor == "LIGHT":
        return light_one_hz(_indexed(frame, {"lux": frame["lux"].to_numpy(float)})["lux"], cfg.light_ffill_s)
    return _indexed(frame, _one_column(sf.PED_COLUMNS, "steps", frame["steps"].to_numpy(float)))


def _utc(ns: int) -> pd.Timestamp:
    return pd.Timestamp(ns, unit="ns", tz="UTC")


def _chunk_tables(store: RawStore, lo_ns: int, hi_ns: int, sensors: Sequence[str], cfg: RawCfg) -> dict[str, Table]:
    """The samples of each sensor with lo <= ts < hi, with their epoch ns. Sensors without rows are left out."""
    streams = tuple(dict.fromkeys(s for sensor in sensors for s in _streams(sensor, cfg)))
    loaded = store.load(streams, _utc(lo_ns), _utc(hi_ns))
    tables: dict[str, Table] = {}
    for sensor in sensors:
        frame = _sensor_frame(sensor, loaded, cfg)
        if frame is not None and len(frame):
            tables[sensor] = (frame, frame.index.asi8)
    return tables


def _window(tables: dict[str, Table], t_ns: int) -> dict[str, pd.DataFrame]:
    """The samples of each sensor in [t - SLICE_S, t): everything a step at t may use."""
    lo = t_ns - round(SLICE_S * _NS)
    window = {}
    for sensor, (frame, ns) in tables.items():
        a, b = np.searchsorted(ns, [lo, t_ns], side="left")
        if b > a:
            window[sensor] = frame.iloc[a:b]
    return window


def _warsaw_day(ns: np.ndarray) -> np.ndarray:
    """A key per Warsaw calendar day of each epoch-ns time."""
    local = pd.DatetimeIndex(pd.to_datetime(ns, unit="ns", utc=True)).tz_convert(WARSAW)
    return np.asarray(local.tz_localize(None).normalize().asi8)


def _runs(keys: np.ndarray) -> list[tuple[int, int]]:
    """(start, stop) of each run of equal consecutive keys."""
    if keys.size == 0:
        return []
    edges = np.flatnonzero(np.diff(keys)) + 1
    starts = np.concatenate([[0], edges]).tolist()
    stops = np.concatenate([edges, [keys.size]]).tolist()
    return list(zip(starts, stops))


def warsaw_day_runs(grid_ns: np.ndarray) -> list[tuple[int, int]]:
    """(start, stop) positions of the steps of each Warsaw calendar day, for reading the raw data one day at a time."""
    return _runs(_warsaw_day(grid_ns))


def _lead_ns(cfg: RawCfg) -> int:
    """Lead-in of a chunk: the window and, for light, the fill, so every step of the chunk sees its full history."""
    return round(max(LEAD_S, cfg.light_ffill_s + SLICE_S) * _NS)


def _each_step(store: RawStore, grid_ns: np.ndarray, sensors: Sequence[str], cfg: RawCfg,
               step: Callable[[int, dict[str, pd.DataFrame]], None]) -> None:
    """Calls step(position, window) for every step of grid_ns (sorted epoch ns), one Warsaw day's chunk at a time."""
    for first, stop in warsaw_day_runs(grid_ns):
        tables = _chunk_tables(store, int(grid_ns[first]) - _lead_ns(cfg), int(grid_ns[stop - 1]), sensors, cfg)
        for pos in range(first, stop):
            step(pos, _window(tables, int(grid_ns[pos])))


def _cov_factors(cfg: RawCfg) -> dict[str, float]:
    """Factor per cov_<S>_pre: the nominal rate over the field rate (only when cov_rescale is on)."""
    if not cfg.cov_rescale:
        return {}
    return {f"cov_{sensor}_pre": sf.SENSOR_RATE_HZ[sensor] / rate for sensor, rate in cfg.field_rates.items()}


@lru_cache(maxsize=None)
def _template_names(hrm_columns: tuple[str, ...], pressure_columns: tuple[str, ...]) -> frozenset[str]:
    """Every key window_features gives for a window with these column names (one NaN sample per sensor)."""
    t = pd.Timestamp("2026-01-05 12:00:00")
    one = pd.DatetimeIndex([t - pd.Timedelta(seconds=1)])

    def table(columns: Sequence[str]) -> pd.DataFrame:
        return pd.DataFrame({c: [np.nan] for c in columns}, index=one)

    window = {
        "ACC": table(("x", "y", "z")), "GRAV": table(("x", "y", "z")), "GYR": table(("x", "y", "z")),
        "HRM": table(hrm_columns), "HRM_RAW": table(("light_intensity",)),
        "PRESSURE": table(pressure_columns), "LIGHT": table(("light_level",)), "PEDOMETER": table(sf.PED_COLUMNS),
    }
    return frozenset(sf.window_features(window, t, causal=True))


def known_names(cfg: RawCfg) -> frozenset[str]:
    """Every feature name that the adapter can produce with this config."""
    return _template_names(tuple(cfg.hrm_columns), tuple(cfg.pressure_columns))


def app_full_table(store: RawStore, grid: pd.DatetimeIndex, names: Sequence[str], cfg: RawCfg) -> pd.DataFrame:
    """The named app-full features on the grid (one row per step). Step t uses only the samples before t.

    With every_steps = k only every k-th step is computed; the steps in between hold the last computed values.
    """
    names = list(names)
    grid_ns = grid.as_unit("ns").asi8
    computed = np.arange(0, len(grid), cfg.every_steps)
    factors = _cov_factors(cfg)
    values = np.full((computed.size, len(names)), np.nan)

    def store_row(pos: int, window: dict[str, pd.DataFrame]) -> None:
        feats = sf.window_features(window, pd.Timestamp(int(grid_ns[computed[pos]]), unit="ns"), causal=True)
        for name, factor in factors.items():
            feats[name] = feats[name] * factor
        values[pos] = [feats.get(name, np.nan) for name in names]

    _each_step(store, grid_ns[computed], WINDOW_SENSORS, cfg, store_row)
    return pd.DataFrame(values[np.arange(len(grid)) // cfg.every_steps], index=grid, columns=names)


def app_lite_raw(store: RawStore, grid: pd.DatetimeIndex, cfg: RawCfg) -> pd.DataFrame:
    """The training app-lite beat features (LITE_NAMES) from the raw accelerometer and PPG, per step. The column
    has_raw marks the steps whose window holds accelerometer and PPG samples (model-feature-spec section 3.2)."""
    grid_ns = grid.as_unit("ns").asi8
    values = np.full((len(grid), len(LITE_NAMES)), np.nan)
    has_raw = np.zeros(len(grid), dtype=bool)

    def store_row(pos: int, window: dict[str, pd.DataFrame]) -> None:
        acc = window.get("ACC_S", window.get("ACC"))
        ppg = window.get("HRM_RAW")
        if acc is None or ppg is None:
            return
        feats = sf.app_lite_features({"ACC": acc, "HRM_RAW": ppg}, pd.Timestamp(int(grid_ns[pos]), unit="ns"))
        values[pos] = [feats[name] for name in LITE_NAMES]
        has_raw[pos] = True

    _each_step(store, grid_ns, ("ACC_S", "ACC", "HRM_RAW"), cfg, store_row)
    frame = pd.DataFrame(values, index=grid, columns=list(LITE_NAMES))
    return frame.assign(has_raw=has_raw)

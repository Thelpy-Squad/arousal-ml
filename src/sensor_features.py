"""Features of one raw sensor window (step 3). Pure functions: no I/O, nothing printed.

A window is the dict of DataFrames in one event's data.pkl: about 300 s of samples, centred on the
emotion timestamp (-150 s .. +150 s). Each block takes one sensor's DataFrame (or None) and returns a
dict of floats; a feature that cannot be computed is NaN.

Segments, in seconds relative to emotion_ts: all = whole window, pre = [-150, 0), post = [0, +150],
early = [-150, -90). Names are <sensor>_<feature>_<segment>. Exceptions: the flags (missing_*, err_*,
light_missing, ped_missing), the window-level cov_*, gapmax_*_s and hrm_<col>_valid_frac, and the
two derived names motion_pre_minus_post and ped_state_nonzero_frac.

Filters are zero-phase (filtfilt), so pre-segment motion and PPG values also use a little signal
after the pre segment. A causal filter would be needed for a real-time model that uses pre only.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
from scipy import signal

FEATURE_VERSION = 2  # bump when a feature changes; the feature-table cache is keyed on it and on the code
WINDOW_S = 300.0
PRE_S = 150.0
POST_S = 150.0
EARLY_LO_S = -150.0  # early = [-150 s, -90 s) relative to emotion_ts, the same range for every sensor
EARLY_HI_S = -90.0
SEGMENTS = ("all", "pre", "post", "early")
ACTIVE_STD_MS2 = 0.1  # a 1 s epoch is active when the std of its linear-acceleration magnitude exceeds this
ACC_GRID_HZ = 50.0
ACC_GRAVITY_CUT_HZ = 0.3  # gravity = low-pass of ACC (Butterworth, order 2, zero phase)
ACC_GRAVITY_ORDER = 2
RESAMPLE_MAX_GAP_S = 0.5  # grid points between two samples further apart than this stay NaN
SENSOR_RATE_HZ = {"ACC": 50.0, "GYR": 50.0, "GRAV": 50.0, "HRM": 12.5, "HRM_RAW": 25.0,
                  "PRESSURE": 1.0, "LIGHT": 1.0}
PPG_FS = 25.0  # the uniform grid of the PPG (40 ms)
PPG_BAND_HZ = (0.7, 3.5)
PPG_MIN_RUN_S = 10.0  # the filter and the beat detection run per contiguous run of this length
PPG_PEAK_DISTANCE_S = 0.33
PPG_PROMINENCE_STD = 0.5  # peak prominence, in units of the filtered signal's std
PPG_IBI_MS = (300.0, 1500.0)  # plausible inter-beat intervals
PPG_MAX_SUCCESSIVE_CHANGE = 0.3  # an IBI must differ from the one before by less than 30%
PPG_PEAK_HALF_WIDTH_HZ = 0.1
PED_CUMULATIVE = ("steps", "walking_steps", "running_steps", "distance", "calories")
PED_RATE = ("speed", "freq")
PED_COLUMNS = (*PED_CUMULATIVE, *PED_RATE, "state")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _nan_fill(out: dict, keys) -> dict:
    """out restricted to keys, with NaN for every key that out does not have."""
    return {k: out.get(k, np.nan) for k in keys}


def _clean(name) -> str:
    """A column name as a feature-name part: letters and digits, other runs become '_'."""
    return re.sub(r"[^0-9A-Za-z]+", "_", str(name)).strip("_") or "col"


def _sorted(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_index()
    return df[~df.index.duplicated(keep="first")]


def _columns(df: pd.DataFrame) -> list[tuple[str, np.ndarray]]:
    """(name part, float values) per column; a clash after cleaning gets the column position."""
    seen, out = set(), []
    for i, col in enumerate(df.columns):
        name = _clean(col)
        if name in seen:
            name = f"{name}_{i}"
        seen.add(name)
        out.append((name, df.iloc[:, i].to_numpy(dtype=float)))
    return out


def _seconds(index: pd.DatetimeIndex, origin) -> np.ndarray:
    """Seconds from origin to each sample; all NaN when origin is None or NaT."""
    if origin is None or pd.isna(origin):
        return np.full(len(index), np.nan)
    return ((index - pd.Timestamp(origin)) / pd.Timedelta(seconds=1)).to_numpy(dtype=float)


def _masks(index: pd.DatetimeIndex, emotion_ts) -> dict[str, np.ndarray]:
    """Boolean masks of the four segments, one entry per sample of index."""
    rel = _seconds(index, emotion_ts)
    return {"all": np.ones(len(index), dtype=bool),
            "pre": (rel >= -PRE_S) & (rel < 0),
            "post": (rel >= 0) & (rel <= POST_S),
            "early": (rel >= EARLY_LO_S) & (rel < EARLY_HI_S)}


def _timed(emotion_ts) -> bool:
    """True when the pre and post segments are defined (an emotion time is known)."""
    return emotion_ts is not None and not pd.isna(emotion_ts)


def _finite(x: np.ndarray) -> np.ndarray:
    return x[np.isfinite(x)]


def _mean(x: np.ndarray) -> float:
    return float(np.mean(x)) if x.size else np.nan


def _std(x: np.ndarray, ddof: int = 0) -> float:
    return float(np.std(x, ddof=ddof)) if x.size > ddof else np.nan


def _pct(x: np.ndarray, q: float) -> float:
    return float(np.percentile(x, q)) if x.size else np.nan


def _slope_per_min(seconds: np.ndarray, values: np.ndarray) -> float:
    """Least-squares slope of values against time, per minute. NaN samples are dropped."""
    ok = np.isfinite(seconds) & np.isfinite(values)
    if ok.sum() < 2:
        return np.nan
    t = seconds[ok] / 60.0
    v = values[ok]
    tc = t - t.mean()
    var = float(tc @ tc)
    return float(tc @ (v - v.mean())) / var if var > 0 else np.nan


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """(start, stop) of every run of True in a boolean array."""
    m = np.concatenate([[False], np.asarray(mask, dtype=bool), [False]])
    edges = np.flatnonzero(m[1:] != m[:-1])
    return list(zip(edges[::2].tolist(), edges[1::2].tolist()))


def _resample(index: pd.DatetimeIndex, values: np.ndarray, step_s: float,
              max_gap_s: float = RESAMPLE_MAX_GAP_S) -> tuple[pd.DatetimeIndex, np.ndarray]:
    """Samples (rows of values, shape (n, k)) on a uniform grid of step_s, from index[0] on.

    Linear interpolation between neighbouring samples whose rows are all finite. A grid point is NaN
    when its neighbours are more than max_gap_s apart, or it lies outside the samples.
    """
    values = np.asarray(values, dtype=float)
    if values.ndim == 1:
        values = values[:, None]
    t_all = _seconds(index, index[0]) if len(index) else np.zeros(0)
    grid_t = np.arange(0.0, (t_all[-1] if len(index) else 0.0) + 1e-9, step_s)
    grid_index = index[0] + pd.to_timedelta(grid_t, unit="s") if len(index) else pd.DatetimeIndex([])
    out = np.full((grid_t.size, values.shape[1]), np.nan)
    ok = np.all(np.isfinite(values), axis=1) if len(index) else np.zeros(0, dtype=bool)
    t, v = t_all[ok], values[ok]
    if t.size < 2:
        return grid_index, out
    right = np.clip(np.searchsorted(t, grid_t, side="left"), 1, t.size - 1)
    left = right - 1
    span = t[right] - t[left]
    w = (grid_t - t[left]) / span
    interp = v[left] + w[:, None] * (v[right] - v[left])
    usable = (grid_t >= t[0] - 1e-9) & (grid_t <= t[-1] + 1e-9) & (span <= max_gap_s)
    out[usable] = interp[usable]
    return grid_index, out


def _segment_stats(prefix: str, index: pd.DatetimeIndex, values: np.ndarray, emotion_ts,
                   stats: dict, segments: tuple = SEGMENTS) -> dict:
    """<prefix>_<stat>_<segment> for each segment; stats maps a stat name to a function of the
    finite values inside the segment."""
    masks = _masks(index, emotion_ts)
    out = {}
    for seg in segments:
        x = _finite(values[masks[seg]])
        for name, fn in stats.items():
            out[f"{prefix}_{name}_{seg}"] = fn(x)
    return out


def _timestamp(value) -> pd.Timestamp | None:
    """emotion_ts as a Timestamp, or None when it is missing or unreadable."""
    try:
        t = pd.Timestamp(value)
    except Exception:  # never raise: a bad timestamp only makes the segments NaN
        return None
    return None if pd.isna(t) else t


# ---------------------------------------------------------------------------
# Motion: ACC (linear acceleration), GRAV (orientation only), GYR (rotation)
# ---------------------------------------------------------------------------
_MEAN_STD = {"mean": _mean, "std": _std}
_LINMAG_STATS = {"mean": _mean, "std": _std, "p90": lambda x: _pct(x, 90)}
_MOTION_KEYS = (
    *(f"motion_{name}_{seg}" for seg in SEGMENTS
      for name in ("linmag_mean", "linmag_std", "linmag_p90", "active_frac",
                   "gyro_mean", "gyro_std", "wrist_z_mean", "wrist_z_std")),
    "motion_pre_minus_post",
)


def _xyz(df) -> tuple[pd.DatetimeIndex, np.ndarray] | None:
    if df is None or len(df) == 0:
        return None
    d = _sorted(df[["x", "y", "z"]])
    return d.index, d.to_numpy(dtype=float)


def _gravity_removed(xyz: np.ndarray) -> np.ndarray:
    """xyz minus its low-passed part, per contiguous run of finite grid points. Runs of 9 points or
    fewer give NaN (the zero-phase filter needs more samples than its padding)."""
    b, a = signal.butter(ACC_GRAVITY_ORDER, ACC_GRAVITY_CUT_HZ, btype="low", fs=ACC_GRID_HZ)
    out = np.full(xyz.shape, np.nan)
    for start, stop in _runs(np.all(np.isfinite(xyz), axis=1)):
        seg = xyz[start:stop]
        if len(seg) > 9:
            out[start:stop] = seg - signal.filtfilt(b, a, seg, axis=0)
    return out


def _linear_magnitude(acc) -> pd.Series | None:
    """|ACC - gravity| on a 50 Hz grid, gravity being the low-passed ACC. Needs no GRAV. None without ACC."""
    if acc is None:
        return None
    grid, xyz = _resample(acc[0], acc[1], 1.0 / ACC_GRID_HZ)
    return pd.Series(np.linalg.norm(_gravity_removed(xyz), axis=1), index=grid).dropna()


def _active_fraction(lin: pd.Series, emotion_ts) -> dict:
    """Share of active 1 s epochs per segment: the std of the linear magnitude inside the epoch is
    above ACTIVE_STD_MS2. Epochs with a single sample drop out."""
    epochs = lin.groupby(lin.index.floor("s")).std(ddof=1).dropna()
    masks = _masks(epochs.index, emotion_ts)
    active = epochs.to_numpy(dtype=float) > ACTIVE_STD_MS2
    return {f"motion_active_frac_{seg}": float(active[masks[seg]].mean()) if masks[seg].any() else np.nan
            for seg in SEGMENTS}


def motion_features(acc, grav, gyr, emotion_ts) -> dict:
    """Wrist motion. A missing or corrupt input leaves its own features NaN.

    linmag_* : magnitude of linear acceleration (ACC minus its low-passed part, >= 0), mean, std, p90.
               Gravity is always estimated from ACC, so the result does not depend on GRAV.
    active_frac : share of active 1 s epochs (see ACTIVE_STD_MS2).
    gyro_* : magnitude of the rotation rate (GYR).
    wrist_z_* : GRAV z / |GRAV|, the orientation of the wrist (GRAV only).
    motion_pre_minus_post : linmag mean in pre minus linmag mean in post.
    """
    out = {}
    lin = _linear_magnitude(_xyz(acc))
    if lin is not None:
        out.update(_segment_stats("motion_linmag", lin.index, lin.to_numpy(dtype=float), emotion_ts,
                                  _LINMAG_STATS))
        out.update(_active_fraction(lin, emotion_ts))
        out["motion_pre_minus_post"] = out["motion_linmag_mean_pre"] - out["motion_linmag_mean_post"]
    gyro = _xyz(gyr)
    if gyro is not None:
        out.update(_segment_stats("motion_gyro", gyro[0], np.linalg.norm(gyro[1], axis=1), emotion_ts,
                                  _MEAN_STD))
    g = _xyz(grav)
    if g is not None:
        norm = np.linalg.norm(g[1], axis=1)
        wrist = np.divide(g[1][:, 2], norm, out=np.full(len(norm), np.nan), where=norm > 0)
        out.update(_segment_stats("motion_wrist_z", g[0], wrist, emotion_ts, _MEAN_STD))
    return _nan_fill(out, _MOTION_KEYS)


# ---------------------------------------------------------------------------
# HRM: four heart-related columns of unknown meaning, each described on its own
# ---------------------------------------------------------------------------
def hrm_features(hrm, emotion_ts) -> dict:
    """Per column (name as given, sanitized).

    Values above zero (the valid ones; zero means no contact) give mean, std, p10, p90 and the slope
    per minute for all, and mean and std for pre and post. zero_frac and nan_frac are shares of all
    samples; valid_frac is the share of all samples above zero. Names follow the columns, so a window
    without HRM has no hrm_* keys.
    """
    if hrm is None or len(hrm) == 0:
        return {}
    df = _sorted(hrm)
    index = df.index
    masks = _masks(index, emotion_ts)
    seconds = _seconds(index, index[0])
    out = {}
    for name, v in _columns(df):
        finite = np.isfinite(v)
        positive = finite & (v > 0)
        vp = np.where(positive, v, np.nan)
        x = _finite(vp)
        out[f"hrm_{name}_mean_all"] = _mean(x)
        out[f"hrm_{name}_std_all"] = _std(x)
        out[f"hrm_{name}_p10_all"] = _pct(x, 10)
        out[f"hrm_{name}_p90_all"] = _pct(x, 90)
        out[f"hrm_{name}_slope_all"] = _slope_per_min(seconds, vp)
        out[f"hrm_{name}_zero_frac_all"] = float(np.mean(v == 0)) if v.size else np.nan
        out[f"hrm_{name}_nan_frac_all"] = float(np.mean(~finite)) if v.size else np.nan
        out[f"hrm_{name}_valid_frac"] = float(np.mean(positive)) if v.size else np.nan
        for seg in ("pre", "post"):
            xs = _finite(vp[masks[seg]])
            out[f"hrm_{name}_mean_{seg}"] = _mean(xs)
            out[f"hrm_{name}_std_{seg}"] = _std(xs)
    return out


# ---------------------------------------------------------------------------
# PPG: heart rate and beat variability from the raw light intensity (HRM_RAW)
# ---------------------------------------------------------------------------
_PPG_KEYS = (
    *(f"ppg_{name}_{seg}" for seg in ("all", "pre", "post")
      for name in ("hr_mean", "hr_std", "sdnn", "rmssd", "pnn50", "valid_ibi_frac", "n_beats")),
    "ppg_spectral_peak_ratio_all",
)


def _ppg_signal(ppg) -> pd.Series | None:
    """PPG samples as a float Series on a sorted time index (gaps are not filled here)."""
    if ppg is None or len(ppg) == 0:
        return None
    if isinstance(ppg, pd.DataFrame):
        ppg = ppg["light_intensity"] if "light_intensity" in ppg.columns else ppg.iloc[:, 0]
    s = _sorted(ppg.to_frame("v"))["v"]
    return pd.to_numeric(s, errors="coerce").astype(float)


def _peak_ratio(y: np.ndarray, fs: float) -> float:
    """Power of the strongest band peak (+-0.1 Hz) over the total power in the 0.7-3.5 Hz band."""
    f, pxx = signal.welch(y, fs=fs, nperseg=min(len(y), round(16 * fs)))
    band = (f >= PPG_BAND_HZ[0]) & (f <= PPG_BAND_HZ[1])
    if not band.any():
        return np.nan
    total = float(pxx[band].sum())
    if not total > 0:
        return np.nan
    peak_f = f[band][np.argmax(pxx[band])]
    near = band & (np.abs(f - peak_f) <= PPG_PEAK_HALF_WIDTH_HZ)
    return float(pxx[near].sum()) / total


def _beat_features(grid: pd.DatetimeIndex, g: np.ndarray, runs: list, fs: float, emotion_ts) -> dict:
    """Band-pass, peaks and IBIs per contiguous run. IBIs never cross a gap."""
    b, a = signal.butter(3, PPG_BAND_HZ, btype="bandpass", fs=fs)
    distance = max(1, round(PPG_PEAK_DISTANCE_S * fs))
    tips, ibis, valids, filtered = [], [], [], []
    for start, stop in runs:
        y = signal.filtfilt(b, a, g[start:stop])
        peaks, _ = signal.find_peaks(y, distance=distance,
                                     prominence=PPG_PROMINENCE_STD * float(np.std(y)))
        beats = grid[start:stop][peaks].to_numpy(dtype="datetime64[ns]")
        ibi = np.diff(beats.astype(np.int64)) / 1e6  # ms
        plausible = (ibi >= PPG_IBI_MS[0]) & (ibi <= PPG_IBI_MS[1])
        steady = np.ones(ibi.size, dtype=bool)
        steady[1:] = np.abs(np.diff(ibi)) < PPG_MAX_SUCCESSIVE_CHANGE * ibi[:-1]
        tips.append(beats[1:])
        ibis.append(ibi)
        valids.append(plausible & steady)
        filtered.append(y)
    tip = pd.DatetimeIndex(np.concatenate(tips))
    ibi = np.concatenate(ibis)
    valid = np.concatenate(valids)
    masks = _masks(tip, emotion_ts)
    out = {}
    for seg in ("all", "pre", "post"):
        m = masks[seg]
        timed = seg == "all" or _timed(emotion_ts)
        good = ibi[m & valid]
        d = np.diff(good)
        hr = 60000.0 / good
        out[f"ppg_hr_mean_{seg}"] = _mean(hr)
        out[f"ppg_hr_std_{seg}"] = _std(hr)
        out[f"ppg_sdnn_{seg}"] = _std(good, ddof=1)
        out[f"ppg_rmssd_{seg}"] = float(np.sqrt(np.mean(d * d))) if d.size else np.nan
        out[f"ppg_pnn50_{seg}"] = float(np.mean(np.abs(d) > 50.0)) if d.size else np.nan
        out[f"ppg_valid_ibi_frac_{seg}"] = float(good.size / m.sum()) if m.any() else np.nan
        out[f"ppg_n_beats_{seg}"] = float(good.size) if timed else np.nan
    out["ppg_spectral_peak_ratio_all"] = _peak_ratio(np.concatenate(filtered), fs)
    return out


def ppg_features(ppg, fs: float = PPG_FS, *, emotion_ts) -> dict:
    """Beat features from HRM_RAW.

    The signal is resampled to a uniform grid of 1/fs (linear interpolation; grid points within a gap
    longer than 0.5 s stay NaN). Each contiguous run of at least 10 s is band-passed (0.7-3.5 Hz,
    order 3, zero phase) and its peaks give the inter-beat intervals (IBI). IBIs are kept when they lie
    in 300-1500 ms and differ from the previous one by less than 30%. hr = 60000 / IBI.
    valid_ibi_frac = kept IBIs over all IBIs of the segment (by the closing beat). n_beats = kept IBIs.
    Too little signal gives NaN.
    """
    s = _ppg_signal(ppg)
    out = {}
    if s is not None and len(s) >= 2:
        grid, g = _resample(s.index, s.to_numpy(dtype=float)[:, None], 1.0 / fs)
        g = g[:, 0]
        runs = [(a, b) for a, b in _runs(np.isfinite(g)) if b - a >= PPG_MIN_RUN_S * fs]
        if runs:
            out.update(_beat_features(grid, g, runs, fs, emotion_ts))
    return _nan_fill(out, _PPG_KEYS)


# ---------------------------------------------------------------------------
# Pressure, light, pedometer
# ---------------------------------------------------------------------------
def pressure_features(pressure, emotion_ts) -> dict:
    """Per column (name as given, sanitized): slope per minute for all, pre and post; the p90-p10
    range and the std over the whole window."""
    if pressure is None or len(pressure) == 0:
        return {}
    df = _sorted(pressure)
    index = df.index
    masks = _masks(index, emotion_ts)
    seconds = _seconds(index, index[0])
    out = {}
    for name, v in _columns(df):
        x = _finite(v)
        out[f"pressure_{name}_slope_all"] = _slope_per_min(seconds, v)
        out[f"pressure_{name}_slope_pre"] = _slope_per_min(seconds[masks["pre"]], v[masks["pre"]])
        out[f"pressure_{name}_slope_post"] = _slope_per_min(seconds[masks["post"]], v[masks["post"]])
        out[f"pressure_{name}_range_all"] = _pct(x, 90) - _pct(x, 10) if x.size else np.nan
        out[f"pressure_{name}_std_all"] = _std(x)
    return out


_LIGHT_KEYS = ("light_mean_all", "light_std_all", "light_mean_pre", "light_std_pre", "light_missing")


def light_features(light, emotion_ts) -> dict:
    """log1p of the light level: mean and std over the window and over pre. light_missing = 1 for None
    or empty."""
    if light is None or len(light) == 0:
        return _nan_fill({"light_missing": 1.0}, _LIGHT_KEYS)
    df = _sorted(light)
    col = df["light_level"] if "light_level" in df.columns else df.iloc[:, 0]
    values = np.log1p(np.clip(pd.to_numeric(col, errors="coerce").to_numpy(dtype=float), 0.0, None))
    out = _segment_stats("light", df.index, values, emotion_ts, _MEAN_STD, segments=("all", "pre"))
    out["light_missing"] = 0.0
    return _nan_fill(out, _LIGHT_KEYS)


_PED_KEYS = (
    *(f"ped_{col}_gain_{seg}" for seg in ("all", "pre", "post") for col in PED_CUMULATIVE),
    "ped_speed_mean_all", "ped_speed_p90_all", "ped_freq_mean_all", "ped_freq_p90_all",
    "ped_state_nonzero_frac", "ped_missing",
)


def _counter_gain(v: np.ndarray, mask: np.ndarray, baseline: bool) -> float:
    """Sum of the positive increments of a cumulative counter whose later sample lies in mask.

    With baseline, the last sample before the segment gives the first increment. Negative increments
    (counter resets) are skipped. 0.0 when the segment has no samples.
    """
    idx = np.flatnonzero(mask)
    if idx.size == 0:
        return 0.0
    lo = idx[0] - 1 if baseline and idx[0] > 0 else idx[0]
    seq = v[lo: idx[-1] + 1]
    d = np.diff(seq)
    later_in = mask[lo + 1: idx[-1] + 1]
    return float(d[later_in & (d > 0)].sum())


def pedometer_features(ped, emotion_ts) -> dict:
    """The pedometer is sparse.

    Cumulative counters (steps, walking_steps, running_steps, distance, calories): the gain per segment,
    i.e. the sum of the positive increments, with the last sample before the segment as the baseline.
    Counter resets are skipped, and a present pedometer with no change gives 0 (not NaN).
    speed and freq: mean and p90 over the window (p90 instead of max). state: the share of non-zero
    values, since its codes are unknown. ped_missing = 1 when the pedometer is None or empty.
    """
    if ped is None or len(ped) == 0:
        return _nan_fill({"ped_missing": 1.0}, _PED_KEYS)
    df = _sorted(ped)
    masks = _masks(df.index, emotion_ts)
    out = {"ped_missing": 0.0}
    for col in PED_CUMULATIVE:
        v = df[col].to_numpy(dtype=float)
        finite = np.isfinite(v)
        vf = v[finite]
        for seg in ("all", "pre", "post"):
            key = f"ped_{col}_gain_{seg}"
            defined = seg == "all" or _timed(emotion_ts)
            out[key] = (_counter_gain(vf, masks[seg][finite], baseline=seg != "all")
                        if vf.size and defined else np.nan)
    for col in PED_RATE:
        x = _finite(df[col].to_numpy(dtype=float))
        out[f"ped_{col}_mean_all"] = _mean(x)
        out[f"ped_{col}_p90_all"] = _pct(x, 90)
    state = _finite(df["state"].to_numpy(dtype=float))
    out["ped_state_nonzero_frac"] = float(np.mean(state != 0)) if state.size else np.nan
    return _nan_fill(out, _PED_KEYS)


# ---------------------------------------------------------------------------
# Coverage: how complete each sensor is, for the window and for its pre segment
# ---------------------------------------------------------------------------
_COVERAGE_KEYS = tuple(k for s in SENSOR_RATE_HZ
                       for k in (f"cov_{s}", f"gapmax_{s}_s", f"missing_{s}",
                                 f"cov_{s}_pre", f"gapmax_{s}_pre_s"))


def _gap_max(index: pd.DatetimeIndex) -> float:
    """Largest gap in seconds between consecutive samples (NaN below two samples)."""
    gaps = pd.Series(index.sort_values()).diff().dt.total_seconds().dropna()
    return float(gaps.max()) if len(gaps) else np.nan


def _coverage_one(sensor: str, obj, rate: float, emotion_ts) -> dict:
    missing = obj is None or (hasattr(obj, "__len__") and len(obj) == 0)
    n, pre_n, gap, pre_gap = np.nan, np.nan, np.nan, np.nan
    if missing:
        n, pre_n = 0, 0
    elif isinstance(obj, pd.DataFrame):
        n = len(obj)
        if isinstance(obj.index, pd.DatetimeIndex):
            gap = _gap_max(obj.index)
            if emotion_ts is not None:
                rel = _seconds(obj.index, emotion_ts)
                pre_index = obj.index[(rel >= -PRE_S) & (rel < 0)]
                pre_n = len(pre_index)
                pre_gap = _gap_max(pre_index)
    return {f"cov_{sensor}": n / (rate * WINDOW_S), f"gapmax_{sensor}_s": gap,
            f"missing_{sensor}": float(missing),
            f"cov_{sensor}_pre": pre_n / (rate * PRE_S), f"gapmax_{sensor}_pre_s": pre_gap}


def coverage_features(pkl_dict, emotion_ts=None) -> dict:
    """Per sensor with a known rate. cov = samples / (rate x 300 s); gapmax_s = largest gap between
    consecutive samples (s); missing = 1 when the sensor is absent, None or empty. The _pre variants
    use the samples in the pre segment only (rate x 150 s). NaN without emotion_ts."""
    src = pkl_dict if isinstance(pkl_dict, dict) else {}
    out = {}
    for sensor, rate in SENSOR_RATE_HZ.items():
        try:
            out.update(_coverage_one(sensor, src.get(sensor), rate, emotion_ts))
        except Exception:  # one broken sensor must not hide the others
            out.update({f"cov_{sensor}": np.nan, f"gapmax_{sensor}_s": np.nan,
                        f"missing_{sensor}": np.nan, f"cov_{sensor}_pre": np.nan,
                        f"gapmax_{sensor}_pre_s": np.nan})
    return _nan_fill(out, _COVERAGE_KEYS)


# ---------------------------------------------------------------------------
# One window: all blocks, coverage and the error flags
# ---------------------------------------------------------------------------
# Columns that must exist, and the number of columns (None: any number), per sensor.
_SENSOR_SPEC = {
    "ACC": (("x", "y", "z"), None),
    "GRAV": (("x", "y", "z"), None),
    "GYR": (("x", "y", "z"), None),
    "HRM": ((), 4),
    "HRM_RAW": (("light_intensity",), None),
    "PRESSURE": ((), 4),
    "LIGHT": (("light_level",), None),
    "PEDOMETER": (PED_COLUMNS, None),
}
# (block, sensors it reads, function of (sensor dict, emotion_ts))
_BLOCKS = (
    ("motion", ("ACC", "GRAV", "GYR"), lambda s, t: motion_features(s["ACC"], s["GRAV"], s["GYR"], t)),
    ("hrm", ("HRM",), lambda s, t: hrm_features(s["HRM"], t)),
    ("ppg", ("HRM_RAW",), lambda s, t: ppg_features(s["HRM_RAW"], PPG_FS, emotion_ts=t)),
    ("pressure", ("PRESSURE",), lambda s, t: pressure_features(s["PRESSURE"], t)),
    ("light", ("LIGHT",), lambda s, t: light_features(s["LIGHT"], t)),
    ("pedometer", ("PEDOMETER",), lambda s, t: pedometer_features(s["PEDOMETER"], t)),
)
_ABSENT = {sensor: None for sensor in _SENSOR_SPEC}


def _state(obj, columns, n_columns) -> str:
    """'missing' (None or no rows), 'corrupt' (wrong type, index or columns) or 'ok'."""
    if obj is None:
        return "missing"
    if not isinstance(obj, pd.DataFrame):
        return "corrupt"
    if len(obj) == 0:
        return "missing"
    if (not isinstance(obj.index, pd.DatetimeIndex) or any(c not in obj.columns for c in columns)
            or (n_columns is not None and obj.shape[1] != n_columns)):
        return "corrupt"
    return "ok"


def window_features(pkl_dict, emotion_ts) -> dict:
    """All features of one window: the sensor blocks, coverage, and the error flags.

    Flags: err_<sensor> = 1 when the sensor is corrupt (wrong type, index or columns) or its block
    raised; err_<block> = 1 when the block had input but every one of its features is NaN. A missing
    sensor is not an error: its features are NaN and missing_* (and light_missing, ped_missing) say
    so. A corrupt sensor gives NaN for its whole block. Never raises. The keys are the same for every
    complete window with the same column names (the hrm_* and pressure_* names follow their columns).
    """
    t = _timestamp(emotion_ts)
    is_dict = isinstance(pkl_dict, dict)
    raw = pkl_dict if is_dict else {}
    state = {s: _state(raw.get(s), *_SENSOR_SPEC[s]) if is_dict else "corrupt" for s in _SENSOR_SPEC}
    err = {s: int(state[s] == "corrupt") for s in _SENSOR_SPEC}
    use = {s: raw.get(s) if state[s] == "ok" else None for s in _SENSOR_SPEC}
    out, block_err = {}, {}
    for block, sensors, fn in _BLOCKS:
        feats = None
        if not any(state[s] == "corrupt" for s in sensors):
            try:
                feats = fn(use, t)
            except Exception:  # the block's sensors are flagged instead of raising
                for s in sensors:
                    err[s] = 1
        if feats is None:  # the same keys, all NaN
            feats = {k: np.nan for k in fn(_ABSENT, t)}
        out.update(feats)
        present = any(use[s] is not None for s in sensors)
        all_nan = not feats or all(np.isnan(v) for v in feats.values())
        block_err[block] = int(present and all_nan)
    cov = coverage_features(raw, t)
    for s in SENSOR_RATE_HZ:  # a sensor whose coverage could not be computed is an error too
        if np.isnan(cov[f"cov_{s}"]) and raw.get(s) is not None:
            err[s] = 1
    out.update(cov)
    out.update({f"err_{s}": float(err[s]) for s in _SENSOR_SPEC})
    out.update({f"err_{block}": float(block_err[block]) for block, _, _ in _BLOCKS})
    return out

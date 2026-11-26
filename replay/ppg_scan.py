"""Q1 PPG channel scan: which vendor hr_raw channel (ppgr:v0 to ppgr:v15) carries the pulse.

On every whole 5-minute step (UTC) whose 150 s window holds ppgr samples, each of the 16 channels goes through the
training beat detector (sensor_features.ppg_features, causal, as the window features do), and its heart rate is set
next to the watch's own: the raw.hrm_source stream (hra readings with accuracy above 0, or SDK hr readings above 0).
The pulse channel is the one whose heart rate matches the watch's own within PPG_MATCH_BPM. A beat count alone does
not identify it: the detector also finds beats on noise.
Only the per-channel arrays leave this module; scoring.py counts them. The configured channel (RawCfg.ppg_source) is
read from the report, never chosen here.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from replay import raw_features
from replay.config import ReplayConfig
from replay.loader import Recording

import sensor_features as sf  # the training code, put on sys.path by raw_features

PPG_CHANNELS = tuple(f"v{i}" for i in range(16))  # the ppgr columns of the vendor stream
PPG_MATCH_BPM = 5.0  # a channel's heart rate within this many bpm of the watch's counts as a match
Scan = dict[str, dict[str, np.ndarray]]


def ppg_channel_pairs(rec: Recording, grid: pd.DatetimeIndex, cfg: ReplayConfig) -> Scan | None:
    """Per ppgr channel: its heart rate (hr) and beat count (n_beats) on the scanned steps, and the watch's heart rate
    (ref_hr, shared by the channels), aligned. NaN marks a value that could not be computed. None without rec.raw."""
    if rec.raw is None:
        return None
    whole = grid[(grid.minute % 5 == 0) & (grid.second == 0)]
    grid_ns = whole.as_unit("ns").asi8
    hr = {name: [] for name in PPG_CHANNELS}
    beats = {name: [] for name in PPG_CHANNELS}
    ref: list[float] = []
    for first, stop in raw_features.warsaw_day_runs(grid_ns):
        lo = int(grid_ns[first]) - raw_features._lead_ns(cfg.raw)
        hi = int(grid_ns[stop - 1])
        ref_stream = raw_features._hrm_stream(cfg.raw)
        loaded = rec.raw.load(("ppgr", ref_stream), raw_features._utc(lo), raw_features._utc(hi))
        ppgr, hra = loaded["ppgr"], loaded[ref_stream]
        ppgr_frame = raw_features._indexed(ppgr, {c: ppgr[c].to_numpy(float) for c in PPG_CHANNELS})
        bpm = hra["bpm"].to_numpy(float)
        ok = hra["accuracy"].to_numpy(float) > 0 if ref_stream == "hra" else bpm > 0
        hra_frame = raw_features._indexed(hra, {"bpm": bpm, "ok": ok.astype(float)})
        tables = {"ppgr": (ppgr_frame, ppgr_frame.index.asi8), "ref": (hra_frame, hra_frame.index.asi8)}
        for pos in range(first, stop):
            t_ns = int(grid_ns[pos])
            window = raw_features._window(tables, t_ns)
            samples = window.get("ppgr")
            if samples is None:
                continue
            emotion_ts = pd.Timestamp(t_ns, unit="ns")
            ref.append(_reference_bpm(window.get("ref")))
            for name in PPG_CHANNELS:
                channel = pd.DataFrame({"light_intensity": samples[name].to_numpy(float)}, index=samples.index)
                feats = sf.ppg_features(channel, emotion_ts=emotion_ts, causal=True)
                hr[name].append(feats.get("ppg_hr_mean_pre", np.nan))
                beats[name].append(feats.get("ppg_n_beats_pre", np.nan))
    ref_hr = np.asarray(ref, dtype=float)
    return {name: {"hr": np.asarray(hr[name], dtype=float), "n_beats": np.asarray(beats[name], dtype=float),
                   "ref_hr": ref_hr} for name in PPG_CHANNELS}


def _reference_bpm(hra: pd.DataFrame | None) -> float:
    """The mean bpm of the watch's own usable readings in the window (see the module docstring); NaN when none."""
    if hra is None:
        return np.nan
    bpm = hra["bpm"].to_numpy(dtype=float)
    good = (hra["ok"].to_numpy(dtype=float) > 0) & np.isfinite(bpm)
    return float(bpm[good].mean()) if good.any() else np.nan

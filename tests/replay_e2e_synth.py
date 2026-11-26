"""Synthetic end-to-end persons for the replay tests: one zip export each, with the watch's raw minutes.

Never real data; everything is written at run time into pytest folders. One beat sequence drives the IBIs, the raw
heart rate (hra), the PPG pulse (ppgr, channel v1) and the accelerometer, so they agree. Local times are Warsaw clock
times on DAY, converted to UTC.

Person "typical" (A): rest 72 bpm, RMSSD 45 ms; stress episodes at +25 bpm with RMSSD 15 ms; a brisk exercise
09:40-09:55 with strong periodic motion; a seated tail 09:55-10:03 where the heart rate is still high.
Person "high_rest" (B): rest 84 bpm, no exercise, the same stress shape.
"""

from __future__ import annotations

import gzip
import uuid
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from replay_synth import INNOVATION, PHI  # the AR(1) beat noise of the other synthetic recordings

TZ = "Europe/Warsaw"
DAY = "2026-12-01"
EXPORT_STAMP = "20261201T130000Z"
APP_VERSION = "0.9.2"
INSTALL_AT = "2026-11-20T09:00:00.000Z"
NODE = "node-e2e"
ACC_HZ = 50
PPG_HZ = 25
REST_RMSSD = 45.0
STRESS_RMSSD = 15.0
STRESS_RISE = 25.0  # bpm above the rest heart rate
EXERCISE_HR = 140.0
EXERCISE_RAMP_S = 300.0  # the heart rate reaches EXERCISE_HR five minutes into the exercise
EXERCISE_RMSSD = 10.0
TAIL_HR = (130.0, 85.0)  # the heart rate falls from the first to the last second of the tail
TAIL_RMSSD = (12.0, 35.0)
REST_DRIFT_BPM = 1.43  # amplitude of the slow drift of the resting heart rate (bpm)
REST_DRIFT_PERIOD_S = 40 * 60.0  # a slow cycle: each swing back over the threshold is an alert, 40 min apart
STEP_HZ = 2.5  # running cadence: periodic vertical and lateral motion
PULSE_BASE = 2_100_000.0
PULSE_AMP = 2000.0
PULSE_SIGMA_S = 0.1  # the Gaussian bump of one beat in the PPG pulse
PULSE_NOISE = 25.0
PROFILES = {
    "typical": {
        "span": ("08:00", "12:30"),
        "rest_hr": 72.0,
        "stress": (("09:10", "09:20"), ("10:30", "10:40"), ("11:40", "11:50")),
        "exercise": ("09:40", "09:55"),
        "tail": ("09:55", "10:03"),
    },
    "high_rest": {
        "span": ("08:00", "11:30"),
        "rest_hr": 84.0,
        "stress": (("08:50", "09:00"), ("09:50", "10:00"), ("10:50", "11:00")),
        "exercise": None,
        "tail": None,
    },
}
RANDOM_PLAN = {
    "typical": ("08:05", "08:20", "08:35", "08:50", "09:05", "09:15", "09:30", "09:50", "10:00", "10:15", "10:35",
                "10:50", "11:05", "11:20", "11:35", "11:45", "12:00", "12:15"),
    "high_rest": tuple(pd.date_range(f"{DAY} 08:05", f"{DAY} 11:25", freq="10min").strftime("%H:%M")),
}


@dataclass
class E2ETruth:
    """The planted spans (UTC) and the survey answers of one synthetic person."""

    profile: str
    stress: list[tuple[pd.Timestamp, pd.Timestamp]]
    exercise: list[tuple[pd.Timestamp, pd.Timestamp]]
    tail: list[tuple[pd.Timestamp, pd.Timestamp]]
    surveys: pd.DataFrame  # ref_at, trigger, arousal, valence, prompted_at, answered_at


def write_e2e_person(folder: Path, profile: str, seed: int) -> E2ETruth:
    """Writes one person as one zip export into `folder` and returns the planted truth."""
    if profile not in PROFILES:
        raise ValueError(f"unknown profile '{profile}'")
    spec = PROFILES[profile]
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    start = _local(spec["span"][0])
    n_s = int((_local(spec["span"][1]) - start).total_seconds())
    hr, rmssd, exercise = _per_second(spec, start, n_s, rng)
    beats, ibi_ms = _beat_train(rng, hr, rmssd)
    keep = beats < n_s
    beats, ibi_ms = beats[keep], ibi_ms[keep]
    acc, gyr = _accelerometer(exercise, n_s, rng)
    variance = np.linalg.norm(acc, axis=1).reshape(n_s, ACC_HZ).var(axis=1)  # per second, population
    eda = 2.0 + rng.normal(0.0, 0.05, n_s)
    pulse = _pulse(beats, n_s * PPG_HZ, rng)
    v5 = np.round(2_110_000.0 + rng.normal(0.0, 300.0, n_s * PPG_HZ)).astype(np.int64)
    prs = 1007.0 + 1e-4 * np.arange(n_s) + rng.normal(0.0, 0.02, n_s)
    lux = np.maximum(250.0 + rng.normal(0.0, 8.0, n_s // 4), 0.0)
    counter = 1000 + np.floor(np.cumsum(STEP_HZ * exercise))[::5].astype(np.int64)

    ibi = _csv_text(pd.DataFrame({"ts": start + pd.to_timedelta(beats, unit="s"), "ibi_ms": ibi_ms,
                                  "status": 0}), ("ts",))
    seconds = start + pd.to_timedelta(np.arange(n_s), unit="s")
    motion = _csv_text(pd.DataFrame({"ts": seconds, "variance": np.round(variance, 4)}), ("ts",))
    eda_csv = _csv_text(pd.DataFrame({"ts": seconds, "value": np.round(eda, 4)}), ("ts",))
    moments, surveys = _moments_and_surveys(profile, spec, start, rng)
    battery_t = start + pd.to_timedelta(np.arange(0, n_s, 300), unit="s")
    battery = pd.DataFrame({"ts": battery_t, "level": np.round(80.0 - np.arange(0, n_s, 300) / 3600 * 2, 2),
                            "charging": "false"})

    minutes = n_s // 60
    raw_members, raw_index = [], []
    base_ms = _ms(start)
    arrays = {"hr": hr, "exercise": exercise, "pulse": pulse, "v5": v5, "acc": acc, "gyr": gyr, "prs": prs,
              "lux": lux, "counter": counter}
    for minute in range(minutes):
        window_start_ms = base_ms + 60_000 * minute
        file_id = str(uuid.uuid5(uuid.NAMESPACE_URL, f"thelpy-e2e-{profile}-raw-{minute}"))
        path = f"raw/{window_start_ms}_{file_id}.csv.gz"
        content = gzip.compress(_minute_text(arrays, minute, window_start_ms).encode("utf-8"),
                                compresslevel=6, mtime=0)
        raw_members.append((path, content))
        raw_index.append({"file_id": file_id, "window_start": _ms_to_ts(window_start_ms),
                          "received_at": _ms_to_ts(window_start_ms + 40_000), "source_node": NODE,
                          "bytes": len(content), "path": path})

    members: dict[str, str | bytes] = {
        "manifest.csv": _csv_text(pd.DataFrame([{
            "exported_at": _utc(EXPORT_STAMP), "app_version": APP_VERSION, "branch_flag": "true",
            "install_at": INSTALL_AT, "raw_retention_days": 30}]), ("exported_at",)),
        "ibi.csv": ibi,
        "motion.csv": motion,
        "eda.csv": eda_csv,
        "moments.csv": _csv_text(moments, ("started_at",)),
        "survey_responses.csv": _csv_text(surveys.drop(columns="ref_at"),
                                          ("scheduled_at", "prompted_at", "answered_at", "updated_at")),
        "phone_battery.csv": _csv_text(battery, ("ts",)),
        "raw_files.csv": _csv_text(pd.DataFrame(raw_index), ("window_start", "received_at")),
    }
    members.update(raw_members)
    _write_zip(folder / f"thelpy-arousal-{EXPORT_STAMP}.zip", members)
    return E2ETruth(
        profile=profile,
        stress=[_span(span) for span in spec["stress"]],
        exercise=[] if spec["exercise"] is None else [_span(spec["exercise"])],
        tail=[] if spec["tail"] is None else [_span(spec["tail"])],
        surveys=surveys[["ref_at", "trigger", "arousal", "valence", "prompted_at", "answered_at"]].reset_index(
            drop=True),
    )


def _local(hhmm: str) -> pd.Timestamp:
    """A Warsaw wall-clock time on DAY, as UTC."""
    return pd.Timestamp(f"{DAY} {hhmm}", tz=TZ).tz_convert("UTC")


def _utc(stamp: str) -> pd.Timestamp:
    return pd.Timestamp(pd.to_datetime(stamp, format="%Y%m%dT%H%M%SZ", utc=True))


def _span(span: tuple[str, str]) -> tuple[pd.Timestamp, pd.Timestamp]:
    return _local(span[0]), _local(span[1])


def _ms(stamp: pd.Timestamp) -> int:
    return int(stamp.value // 1_000_000)


def _ms_to_ts(ms: int) -> pd.Timestamp:
    return pd.Timestamp(ms, unit="ms", tz="UTC")


def _per_second(spec: dict, start: pd.Timestamp, n_s: int, rng: np.random.Generator):
    """Heart rate (bpm), RMSSD target (ms) and the exercise flag, one value per second from the span start."""
    rest = spec["rest_hr"]
    drift = REST_DRIFT_BPM * np.sin(2 * np.pi * np.arange(n_s) / REST_DRIFT_PERIOD_S)  # the resting rate drifts
    hr = rest + drift + rng.normal(0.0, 0.5, n_s)
    rmssd = np.full(n_s, REST_RMSSD)
    exercise = np.zeros(n_s, dtype=bool)

    def at(hhmm: str) -> int:
        return int((_local(hhmm) - start).total_seconds())

    for lo, hi in spec["stress"]:
        a, b = at(lo), at(hi)
        hr[a:b] = rest + STRESS_RISE + rng.normal(0.0, 1.0, b - a)
        rmssd[a:b] = STRESS_RMSSD
    if spec["exercise"] is not None:
        a, b = at(spec["exercise"][0]), at(spec["exercise"][1])
        ramp = np.minimum(1.0, np.arange(b - a) / EXERCISE_RAMP_S)
        hr[a:b] = rest + (EXERCISE_HR - rest) * ramp + rng.normal(0.0, 1.5, b - a)
        rmssd[a:b] = EXERCISE_RMSSD
        exercise[a:b] = True
        c, d = at(spec["tail"][0]), at(spec["tail"][1])
        frac = np.arange(d - c) / (d - c)
        hr[c:d] = TAIL_HR[0] + (TAIL_HR[1] - TAIL_HR[0]) * frac + rng.normal(0.0, 1.0, d - c)
        rmssd[c:d] = TAIL_RMSSD[0] + (TAIL_RMSSD[1] - TAIL_RMSSD[0]) * frac
    return hr, rmssd, exercise


def _beat_train(rng: np.random.Generator, hr: np.ndarray, rmssd: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Closing-beat times (seconds from the span start) and IBIs (ms). AR(1) noise on the IBI gives the target RMSSD,
    as replay_synth._beats does; no artefacts, so every beat is status 0."""
    n = len(hr)
    z = rng.standard_normal(3 * n).tolist()
    innov = (rmssd * INNOVATION).tolist()
    mean_ibi = (60000.0 / hr).tolist()
    beats, ibis = [], []
    t, x, k = 0.0, 0.0, 0
    while t < n:
        s = int(t)
        x = PHI * x + innov[s] * z[k]
        k += 1
        ibi = round(mean_ibi[s] + x)
        t += ibi / 1000.0
        beats.append(t)
        ibis.append(ibi)
    return np.asarray(beats), np.asarray(ibis, dtype=np.int64)


def _accelerometer(exercise: np.ndarray, n_s: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Accelerometer (m/s^2, gravity included, 50 Hz) and gyroscope (rad/s, 50 Hz) per sample."""
    n = n_s * ACC_HZ
    phase = 2 * np.pi * STEP_HZ * np.arange(n) / ACC_HZ
    active = np.repeat(exercise, ACC_HZ).astype(float)
    acc = rng.normal(0.0, 0.05, (n, 3))
    acc[:, 0] += 4.0 * active * np.sin(phase)
    acc[:, 2] += 9.8 + 8.0 * active * np.sin(phase)
    gyr = rng.normal(0.0, 0.01, (n, 3))
    gyr[:, 0] += 2.0 * active * np.sin(phase)
    gyr[:, 1] += 2.0 * active * np.cos(phase)
    return acc, gyr


def _pulse(beats: np.ndarray, n_ppg: int, rng: np.random.Generator) -> np.ndarray:
    """PPG pulse channel: a Gaussian bump at every beat on a DC baseline, integer counts."""
    t = np.arange(n_ppg) / PPG_HZ
    bumps = np.zeros(n_ppg)
    idx = np.searchsorted(t, beats)
    reach = int(round(4.5 * PULSE_SIGMA_S * PPG_HZ)) + 1
    for offset in range(-reach, reach + 1):
        j = idx + offset
        ok = (j >= 0) & (j < n_ppg)
        jj = j[ok]
        dt = t[jj] - beats[ok]
        bumps[jj] += PULSE_AMP * np.exp(-0.5 * (dt / PULSE_SIGMA_S) ** 2)
    return np.round(PULSE_BASE + bumps + rng.normal(0.0, PULSE_NOISE, n_ppg)).astype(np.int64)


def _moments_and_surveys(profile: str, spec: dict, start: pd.Timestamp,
                         rng: np.random.Generator) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The app's moments and the survey responses, in the export layout, plus ref_at (not exported)."""
    moments, surveys = [], []
    for k, (lo, hi) in enumerate(spec["stress"]):
        mid = _uuid(profile, f"stress-{k}")
        at = _local(lo)
        moments.append({"id": mid, "started_at": at, "source": "WATCH", "status": "DESCRIBED",
                        "detector_version": "naive-1"})
        surveys.append(_survey(f"moment-{mid}", "ALERT", mid, at, at + pd.Timedelta(minutes=2),
                               at + pd.Timedelta(minutes=3), 80.0, _valence(rng), ref=at))
    if spec["tail"] is not None:
        mid = _uuid(profile, "tail")
        at = _local(spec["tail"][0])
        moments.append({"id": mid, "started_at": at, "source": "WATCH", "status": "DESCRIBED",
                        "detector_version": "naive-1"})
        surveys.append(_survey(f"moment-{mid}", "ALERT", mid, at, at + pd.Timedelta(minutes=2),
                               at + pd.Timedelta(minutes=3), 30.0, _valence(rng), ref=at))
        mark = _uuid(profile, "manual")
        at = _local(spec["stress"][1][0]) + pd.Timedelta(minutes=1)
        moments.append({"id": mark, "started_at": at, "source": "MANUAL", "status": "DESCRIBED",
                        "detector_version": ""})
        surveys.append(_survey(f"moment-{mark}", "MANUAL", mark, at, pd.NaT, at + pd.Timedelta(minutes=1), 85.0,
                               _valence(rng), ref=at))
    for index, hhmm in enumerate(RANDOM_PLAN[profile]):
        at = _local(hhmm)
        surveys.append(_survey(f"random-{DAY}-{index}", "RANDOM", "", at, at, at + pd.Timedelta(minutes=1),
                               _random_arousal(at, spec), _valence(rng), ref=at))
    frame = pd.DataFrame(moments, columns=["id", "started_at", "source", "status", "detector_version"])
    return frame, pd.DataFrame(surveys).sort_values("ref_at", kind="stable").reset_index(drop=True)


def _survey(row_id: str, trigger: str, moment: str, scheduled, prompted, answered, arousal: float, valence: float,
            ref) -> dict:
    return {"id": row_id, "trigger": trigger, "moment_id": moment, "scheduled_at": scheduled,
            "prompted_at": prompted, "answered_at": answered, "updated_at": answered, "arousal": arousal,
            "valence": valence, "ref_at": ref}


def _random_arousal(at: pd.Timestamp, spec: dict) -> float:
    """80 inside a stress episode, 35 in the exercise, 30 in the tail, else 25 (the scripted answers of the brief)."""
    if any(_local(lo) <= at < _local(hi) for lo, hi in spec["stress"]):
        return 80.0
    if spec["exercise"] is not None and _local(spec["exercise"][0]) <= at < _local(spec["exercise"][1]):
        return 35.0
    if spec["tail"] is not None and _local(spec["tail"][0]) <= at < _local(spec["tail"][1]):
        return 30.0
    return 25.0


def _valence(rng: np.random.Generator) -> float:
    return float(rng.integers(50, 61))


def _uuid(profile: str, label: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"thelpy-e2e-{profile}-{label}"))


def _minute_text(arrays: dict, minute: int, window_start_ms: int) -> str:
    """One watch minute as the watch sends it: acc, gyr, grav at 50 Hz, ppgr at 25 Hz, hra and prs at 1 Hz, lux, stp
    and bat. Every row has the 16 value columns, with empty cells where a stream has fewer values."""
    header = "stream,ts," + ",".join(f"v{i}" for i in range(16))
    acc_lo, ppg_lo = minute * 60 * ACC_HZ, minute * 60 * PPG_HZ
    sec_lo = minute * 60
    acc_ts = (window_start_ms + np.arange(60 * ACC_HZ) * (1000 // ACC_HZ)).tolist()
    acc = arrays["acc"][acc_lo:acc_lo + 60 * ACC_HZ].tolist()
    gyr = arrays["gyr"][acc_lo:acc_lo + 60 * ACC_HZ].tolist()
    lines = [header]
    lines += _rows("acc", acc_ts, [[row[0] for row in acc], [row[1] for row in acc], [row[2] for row in acc]],
                   "{:.4f},{:.4f},{:.4f}", 3)
    lines += _rows("gyr", acc_ts, [[row[0] for row in gyr], [row[1] for row in gyr], [row[2] for row in gyr]],
                   "{:.4f},{:.4f},{:.4f}", 3)
    lines += _rows("grav", acc_ts, [[0.0] * len(acc_ts), [0.0] * len(acc_ts), [9.8067] * len(acc_ts)],
                   "{:.4f},{:.4f},{:.4f}", 3)
    ppg_ts = (window_start_ms + np.arange(60 * PPG_HZ) * (1000 // PPG_HZ)).tolist()
    zeros = [0] * len(ppg_ts)
    ppg_cols = [[1] * len(ppg_ts), arrays["pulse"][ppg_lo:ppg_lo + 60 * PPG_HZ].tolist(), zeros, zeros, zeros,
                arrays["v5"][ppg_lo:ppg_lo + 60 * PPG_HZ].tolist()] + [zeros] * 10
    lines += _rows("ppgr", ppg_ts, ppg_cols, ",".join(["{}"] * 16), 16)
    sec_ts = (window_start_ms + 1000 * np.arange(60)).tolist()
    lines += _rows("hra", sec_ts, [np.round(arrays["hr"][sec_lo:sec_lo + 60]).tolist(), [3.0] * 60],
                   "{:.0f},{:.1f}", 2)
    lines += _rows("prs", sec_ts, [arrays["prs"][sec_lo:sec_lo + 60].tolist()], "{:.4f}", 1)
    lux_lo = minute * 15
    lux_ts = (window_start_ms + 4000 * np.arange(15)).tolist()
    lines += _rows("lux", lux_ts, [np.round(arrays["lux"][lux_lo:lux_lo + 15], 2).tolist()], "{:.2f}", 1)
    stp_ts = (window_start_ms + 5000 * np.arange(12)).tolist()
    lines += _rows("stp", stp_ts, [arrays["counter"][sec_lo // 5:sec_lo // 5 + 12].tolist()], "{}", 1)
    level = round(80.0 - 2.0 * minute / 60, 2)
    lines += _rows("bat", [window_start_ms + 59_000], [[level], [0]], "{},{}", 2)
    return "\n".join(lines) + "\n"


def _rows(stream: str, ts: list, columns: list, fmt: str, used: int) -> list[str]:
    """Rows of one stream: stream, ts (epoch ms), the `used` value cells formatted by fmt, then empty cells to v15."""
    tail = "," * (16 - used)
    return [f"{stream},{t}," + fmt.format(*row) + tail for t, row in zip(ts, zip(*columns))]


def _csv_text(frame: pd.DataFrame, ts_cols: tuple[str, ...]) -> str:
    out = frame.copy()
    for col in ts_cols:
        out[col] = _iso(out[col])
    return out.to_csv(index=False)


def _iso(values: pd.Series) -> pd.Series:
    """ISO-8601 UTC with Z and milliseconds; an empty cell for a missing time."""
    ts = pd.to_datetime(pd.Series(values), utc=True)
    text = ts.dt.strftime("%Y-%m-%dT%H:%M:%S.%f").str.slice(0, 23) + "Z"
    return text.where(ts.notna(), "")


def _write_zip(path: Path, members: dict[str, str | bytes]) -> None:
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, data in members.items():
            archive.writestr(name, data)

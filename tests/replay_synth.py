"""Synthetic recordings in the export format: rest, two stress episodes, exercise and a post-exercise tail.

Never real data. Times are Warsaw local clock times converted to UTC; one scenario day covers 07:30-19:30.
"""

from __future__ import annotations

import gzip
import uuid
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

TZ = "Europe/Warsaw"
BASE_DATE = pd.Timestamp("2026-12-01")  # local date of scenario day 0
STAMP = "20261201T200000Z"
N_SEC = 12 * 3600  # 07:30-19:30 local, one sample per second
STRESS = (("10:30", "10:38"), ("10:50", "10:56"))
EXERCISE = ("12:00", "12:15")
TAIL = ("12:15", "12:27")
REST_SESSION = ("08:30", "08:45")
PHI = 0.5  # AR(1) coefficient of the IBI noise
INNOVATION = np.sqrt((1 - PHI**2) / (2 * (1 - PHI)))  # IBI innovation sd per ms of target RMSSD
ARTEFACT_RATE = 0.005  # 2500 ms beats, out of range
BAD_STATUS_RATE = 0.02  # status -1 beats
EXPORT_TRIGGER = {"RANDOM": "SCHEDULED", "ALERT": "WATCH", "MANUAL": "SELF_TRIGGERED"}
RANDOM_SLOTS = {3: "exact50", 12: "exact50", 20: "exact50", 5: "unanswered", 18: "unanswered"}


@dataclass
class Truth:
    """Ground truth of a scenario (all UTC Timestamps)."""

    stress: list[tuple[pd.Timestamp, pd.Timestamp]]
    exercise: list[tuple[pd.Timestamp, pd.Timestamp]]
    tail: list[tuple[pd.Timestamp, pd.Timestamp]]  # post-exercise HR tail: seated, high HR, low RMSSD, low motion
    rest_sessions: list[tuple[pd.Timestamp, pd.Timestamp]]
    surveys: pd.DataFrame  # same columns as Recording.surveys, triggers already normalised


def write_recording(folder: Path, seed: int = 0, extended: bool = True, with_windows: bool = True,
                    with_sessions: bool = True, n_days: int = 1, sentinel: bool = False) -> Truth:
    """Write one synthetic person into `folder` and return the ground truth.

    sentinel=True makes raw values recognisable for leak tests (EDA 4.56789, calm motion 0.0123457,
    answered valence 61.23). Notes and comments always carry SENTINEL-NOTE and SENTINEL-COMMENT.
    """
    folder.mkdir(parents=True, exist_ok=True)
    days = [_day(day, seed, sentinel) for day in range(n_days)]
    frames = {kind: pd.concat([day[kind] for day in days], ignore_index=True) for kind in days[0]}
    _to_csv(frames["ibi"], _path(folder, "ibi"))
    _to_csv(frames["eda"], _path(folder, "eda"))
    _to_csv(frames["motion"], _path(folder, "motion"))
    if with_windows:
        _to_csv(_windows_export(frames), _path(folder, "windows"), ts_cols=("window_start",))
    if extended:
        _to_csv(frames["hr"], _path(folder, "hr"))
        _to_csv(frames["battery"], _path(folder, "battery"), ts_cols=("ts",))
        _to_csv(_survey_export(frames["survey"]), _path(folder, "survey"), ts_cols=("prompted_at", "answered_at"))
    if with_sessions:
        _to_csv(_sessions(n_days), folder / "sessions.csv", ts_cols=("start", "end"))
    return Truth(
        stress=[_span(day, span) for day in range(n_days) for span in STRESS],
        exercise=[_span(day, EXERCISE) for day in range(n_days)],
        tail=[_span(day, TAIL) for day in range(n_days)],
        rest_sessions=[_span(day, REST_SESSION) for day in range(n_days)],
        surveys=frames["survey"].sort_values("prompted_at", kind="stable").reset_index(drop=True),
    )


def _local(day: int, hhmm: str) -> pd.Timestamp:
    """A Warsaw wall-clock time on scenario day `day`, as UTC."""
    date = (BASE_DATE + pd.Timedelta(days=day)).strftime("%Y-%m-%d")
    return pd.Timestamp(f"{date} {hhmm}", tz=TZ).tz_convert("UTC")


def _span(day: int, span: tuple[str, str]) -> tuple[pd.Timestamp, pd.Timestamp]:
    return _local(day, span[0]), _local(day, span[1])


def _offsets(day: int, span: tuple[str, str]) -> tuple[int, int]:
    """A span as seconds from the day's 07:30 start."""
    start = _local(day, "07:30")
    lo, hi = (int((_local(day, hhmm) - start).total_seconds()) for hhmm in span)
    return lo, hi


def _day(day: int, seed: int, sentinel: bool) -> dict[str, pd.DataFrame]:
    """Every frame of one scenario day, with UTC timestamps."""
    rng = np.random.default_rng(seed + day)
    profile = _profile(day, rng, sentinel)
    secs, ibi_ms, status = _beats(rng, profile["hr"], profile["rmssd"])
    start = _local(day, "07:30")
    times = start + pd.to_timedelta(np.arange(N_SEC), unit="s")
    return {
        "ibi": pd.DataFrame({"ts": start + pd.to_timedelta(secs, unit="s"), "ibi_ms": ibi_ms, "status": status}),
        "eda": pd.DataFrame({"ts": times, "value": profile["eda"]}),
        "motion": pd.DataFrame({"ts": times, "variance": profile["motion"]}),
        "hr": pd.DataFrame({"ts": times, "bpm": profile["hr"].round(1)}),
        "battery": _battery(day),
        "survey": _surveys(day, rng, sentinel),
    }


def _profile(day: int, rng: np.random.Generator, sentinel: bool) -> dict[str, np.ndarray]:
    """Per-second HR target, RMSSD target, motion variance and EDA for one day."""
    hr = 68 + rng.normal(0, 1, N_SEC)
    rmssd = np.full(N_SEC, 42.0)
    motion = 0.02 * rng.uniform(0.5, 1.5, N_SEC)
    eda = 2.0 + rng.normal(0, 0.05, N_SEC)
    for span in STRESS:
        lo, hi = _offsets(day, span)
        hr[lo:hi] = 92 + rng.normal(0, 1.5, hi - lo)
        rmssd[lo:hi] = 18.0
        eda[lo:hi] = 2.6 + rng.normal(0, 0.05, hi - lo)
    exercise_lo, exercise_hi = _offsets(day, EXERCISE)
    hr[exercise_lo:exercise_hi] = 135 + rng.normal(0, 2, exercise_hi - exercise_lo)
    rmssd[exercise_lo:exercise_hi] = 10.0
    motion[exercise_lo:exercise_hi] = np.clip(25 + rng.normal(0, 3, exercise_hi - exercise_lo), 12, None)
    lo, hi = _offsets(day, TAIL)
    frac = np.arange(hi - lo) / (hi - lo)
    hr[lo:hi] = 125 - 47 * frac + rng.normal(0, 1, hi - lo)
    rmssd[lo:hi] = 12 + 23 * frac
    motion[lo:hi] = 0.03 * rng.uniform(0.5, 1.5, hi - lo)
    if sentinel:
        eda[:] = 4.56789
        calm = np.ones(N_SEC, dtype=bool)
        calm[exercise_lo:exercise_hi] = False
        motion[calm] = 0.0123457
    return {"hr": hr, "rmssd": rmssd, "motion": motion, "eda": eda}


def _beats(rng: np.random.Generator, hr: np.ndarray, rmssd: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Beat train by cumulative IBIs: (data point second, IBI ms, status). AR(1) noise gives the target RMSSD."""
    size = 4 * len(hr)
    z = rng.standard_normal(size).tolist()
    u = rng.random(size).tolist()
    innov = (rmssd * INNOVATION).tolist()
    mean_ibi = (60000.0 / hr).tolist()
    secs, ibis, status = [], [], []
    t, x, k = 0.0, 0.0, 0
    while t < len(hr):
        s = int(t)
        x = PHI * x + innov[s] * z[k]
        ibi = mean_ibi[s] + x
        r = u[k]
        k += 1
        if r < ARTEFACT_RATE:
            ibi = 2500.0
        secs.append(s)
        ibis.append(round(ibi))
        status.append(-1 if ARTEFACT_RATE <= r < ARTEFACT_RATE + BAD_STATUS_RATE else 0)
        t += ibi / 1000.0
    return np.array(secs, dtype=np.int64), np.array(ibis, dtype=np.int64), np.array(status, dtype=np.int64)


def _battery(day: int) -> pd.DataFrame:
    """Watch and phone levels every 5 minutes; the phone charges 13:00-13:30."""
    start = _local(day, "07:30")
    t_s = np.arange(144) * 300.0
    hours = t_s / 3600
    charge_lo, charge_hi = _offsets(day, ("13:00", "13:30"))
    charging = (t_s >= charge_lo) & (t_s < charge_hi)
    gain = 24 * np.clip(t_s - charge_lo, 0, charge_hi - charge_lo) / 3600
    times = start + pd.to_timedelta(t_s, unit="s")
    watch = pd.DataFrame({"ts": times, "device": "watch", "level": np.clip(100 - 3 * hours, 0, 100).round(2),
                          "charging": "false"})
    phone = pd.DataFrame({"ts": times, "device": "phone", "level": np.clip(80 - hours + gain, 0, 100).round(2),
                          "charging": np.where(charging, "true", "false")})
    return pd.concat([watch, phone], ignore_index=True)


def _surveys(day: int, rng: np.random.Generator, sentinel: bool) -> pd.DataFrame:
    """RANDOM every 25 min from 08:00 (plus 12:25), two ALERTs, one MANUAL. Answers in canonical trigger names."""
    stress = [(_local(day, lo), _local(day, hi) + pd.Timedelta(minutes=10)) for lo, hi in STRESS]
    slots = [("RANDOM", _local(day, "08:00") + pd.Timedelta(minutes=25 * k), RANDOM_SLOTS.get(k, ""))
             for k in range(27)]
    slots.append(("RANDOM", _local(day, "12:25"), "tail"))
    slots += [("ALERT", _local(day, "10:33"), 85.0), ("ALERT", _local(day, "12:20"), 35.0),
              ("MANUAL", _local(day, "10:52"), 80.0)]
    rows = []
    for trigger, prompted, tag in sorted(slots, key=lambda slot: slot[1]):
        arousal = _arousal(tag, prompted, stress, rng)
        answered = not np.isnan(arousal)
        valence_draw = round(float(np.clip(rng.normal(55, 15), 0, 100)), 1)
        rows.append({
            "prompted_at": prompted,
            "answered_at": prompted + pd.Timedelta(seconds=int(rng.integers(30, 120))) if answered else pd.NaT,
            "trigger": trigger,
            "arousal": arousal,
            "valence": (61.23 if sentinel else valence_draw) if answered else np.nan,
        })
    frame = pd.DataFrame(rows)
    frame["prompted_at"] = pd.to_datetime(frame["prompted_at"], utc=True)
    frame["answered_at"] = pd.to_datetime(frame["answered_at"], utc=True)
    return frame[["prompted_at", "answered_at", "trigger", "arousal", "valence"]]


def _arousal(tag, prompted: pd.Timestamp, stress: list, rng: np.random.Generator) -> float:
    """Arousal of one survey: fixed for ALERT/MANUAL, ~80 in a stress episode or 10 min after it, else ~30."""
    if tag == "unanswered":
        return np.nan
    if isinstance(tag, float):
        return tag
    if any(lo <= prompted < hi for lo, hi in stress):
        return round(float(np.clip(rng.normal(80, 4), 55, 100)), 1)
    if tag == "exact50":
        return 50.0
    if tag == "tail":
        return 30.0
    return round(float(np.clip(rng.normal(30, 5), 0, 45)), 1)


def _sessions(n_days: int) -> pd.DataFrame:
    rows = []
    for day in range(n_days):
        rows.append(("rest", *_span(day, REST_SESSION)))
        rows += [("stress", *_span(day, span)) for span in STRESS]
        rows.append(("exercise", *_span(day, EXERCISE)))
    frame = pd.DataFrame(rows, columns=["type", "start", "end"])
    frame["note"] = "SENTINEL-NOTE"
    return frame[["start", "end", "type", "note"]]


def _windows_export(frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Windows computed from the raw samples by the app's pipeline, written like the app's export."""
    from replay.app_rule import compute_windows  # written in parallel; imported here so the generator loads without it

    win = compute_windows(frames["ibi"], frames["eda"], frames["motion"])
    return pd.DataFrame({
        "window_start": win["window_start"],
        "rmssd": win["rmssd"].round(3),
        "mean_hr": win["mean_hr"].round(3),
        "eda_level": win["eda_level"].round(3),
        "motion": win["motion"].round(3),
        "valid": np.where(win["valid"], "true", "false"),
    })


def _survey_export(surveys: pd.DataFrame) -> pd.DataFrame:
    """Survey rows as the export writes them: export trigger names, plus a free-text comment that is never loaded."""
    return pd.DataFrame({
        "prompted_at": surveys["prompted_at"],
        "trigger": surveys["trigger"].map(EXPORT_TRIGGER),
        "arousal": surveys["arousal"],
        "valence": surveys["valence"],
        "answered_at": surveys["answered_at"],
        "comment": "SENTINEL-COMMENT",
    })


def _iso(values: pd.Series) -> pd.Series:
    """ISO-8601 UTC with Z and milliseconds, e.g. 2026-12-01T06:30:00.000Z."""
    ts = pd.to_datetime(pd.Series(values), utc=True)
    return ts.dt.strftime("%Y-%m-%dT%H:%M:%S.%f").str.slice(0, 23) + "Z"


def _path(folder: Path, kind: str) -> Path:
    return folder / f"thelpy-sensor-{kind}-{STAMP}.csv"


def _csv_text(frame: pd.DataFrame, ts_cols: tuple[str, ...] = ("ts",)) -> str:
    out = frame.copy()
    for col in ts_cols:
        out[col] = _iso(out[col])
    return out.to_csv(index=False)


def _to_csv(frame: pd.DataFrame, path: Path, ts_cols: tuple[str, ...] = ("ts",)) -> None:
    path.write_text(_csv_text(frame, ts_cols), encoding="utf-8")


# Zip exports (docs/test-export-format.md). Export n covers these local spans; two exports overlap by one hour.
ZIP_SPANS = {1: [("07:30", "19:30")], 2: [("07:30", "12:30"), ("11:30", "19:30")]}
ZIP_APP_VERSIONS = ["0.9.1", "0.9.2"]
ZIP_NODE = "node-0000"
INSTALL_AT = "2026-11-20T09:00:00.000Z"
SURVEY_TS = ("scheduled_at", "prompted_at", "answered_at", "updated_at")
MOMENT_TIMES = {"stress1": "10:30", "stress2": "10:50", "tail": "12:15", "manual": "10:52"}
EPOCH = pd.Timestamp(0, tz="UTC")


def write_zip_export(folder: Path, seed: int = 0, n_exports: int = 2, sentinel: bool = False,
                     minutes_raw: int = 30) -> Truth:
    """Write one synthetic person as zip exports and return the ground truth (day 0 of the scenario).

    With two exports the first covers 07:30-12:30 local and the second 11:30-19:30. The second repeats the overlap
    rows and edits the tail ALERT answer (arousal 38, updated later). Both exports keep the raw watch files of the
    first `minutes_raw` minutes. sessions.csv is written next to the zips.
    """
    if n_exports not in ZIP_SPANS:
        raise ValueError("n_exports must be 1 or 2")
    folder.mkdir(parents=True, exist_ok=True)
    day = _day(0, seed, sentinel)
    moments = _moments(seed)
    surveys = _zip_surveys(day, seed, sentinel)
    edited = _edit_tail_answer(surveys, seed)
    raw = _raw_minutes(day, seed, sentinel, minutes_raw)
    windows = _windows_export(day)
    spans = ZIP_SPANS[n_exports]
    for number, (lo_hhmm, hi_hhmm) in enumerate(spans):
        lo, hi = _local(0, lo_hhmm), _local(0, hi_hhmm)
        last = number == len(spans) - 1
        export_surveys = edited if (last and n_exports == 2) else surveys
        name = f"thelpy-arousal-{hi.strftime('%Y%m%dT%H%M%SZ')}.zip"
        _write_zip(folder / name, _export_members(day, windows, moments, export_surveys, raw, lo, hi,
                                                  ZIP_APP_VERSIONS[number]))
    _to_csv(_sessions(1), folder / "sessions.csv", ts_cols=("start", "end"))
    final = edited if n_exports == 2 else surveys
    truth_surveys = final.sort_values("ref_at", kind="stable")[
        ["prompted_at", "answered_at", "trigger", "arousal", "valence"]].reset_index(drop=True)
    return Truth(
        stress=[_span(0, span) for span in STRESS],
        exercise=[_span(0, EXERCISE)],
        tail=[_span(0, TAIL)],
        rest_sessions=[_span(0, REST_SESSION)],
        surveys=truth_surveys,
    )


def _uuid(seed: int, label: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"thelpy-replay-synth-{seed}-{label}"))


def _ms(stamps) -> np.ndarray:
    """Epoch milliseconds of UTC timestamps (a scalar gives a one-element array)."""
    values = pd.to_datetime(pd.Series(np.atleast_1d(stamps)), utc=True)
    return ((values - EPOCH) // pd.Timedelta(milliseconds=1)).to_numpy(dtype=np.int64)


def _moments(seed: int) -> pd.DataFrame:
    """The app's moments: WATCH episodes at the two stress starts and the tail start, and one MANUAL mark."""
    rows = [
        (_uuid(seed, "stress1"), "WATCH", "10:30", "DESCRIBED", "naive-1"),
        (_uuid(seed, "stress2"), "WATCH", "10:50", "TO_DESCRIBE", "naive-1"),
        (_uuid(seed, "tail"), "WATCH", "12:15", "DESCRIBED", "naive-1"),
        (_uuid(seed, "manual"), "MANUAL", "10:52", "DESCRIBED", ""),
    ]
    return pd.DataFrame({
        "id": [row[0] for row in rows],
        "started_at": [_local(0, MOMENT_TIMES[key]) for key in ("stress1", "stress2", "tail", "manual")],
        "source": [row[1] for row in rows],
        "status": [row[3] for row in rows],
        "detector_version": [row[4] for row in rows],
    })


def _zip_surveys(day: dict[str, pd.DataFrame], seed: int, sentinel: bool) -> pd.DataFrame:
    """Survey responses of the day in the export layout. RANDOM prompts are 2 min after their planned time."""
    survey = day["survey"]
    rows = []
    randoms = survey[survey["trigger"] == "RANDOM"].sort_values("prompted_at", kind="stable")
    date = BASE_DATE.strftime("%Y-%m-%d")
    for index, row in enumerate(randoms.itertuples(index=False)):
        rows.append(_survey_row(f"random-{date}-{index}", "RANDOM", "", row.prompted_at - pd.Timedelta(minutes=2),
                                row.prompted_at, row.answered_at, row.arousal, row.valence))
    moment_at = {_local(0, "10:33"): "stress1", _local(0, "12:20"): "tail"}
    for row in survey[survey["trigger"] == "ALERT"].itertuples(index=False):
        moment = _uuid(seed, moment_at[row.prompted_at])
        scheduled = _local(0, MOMENT_TIMES[moment_at[row.prompted_at]])
        rows.append(_survey_row(f"moment-{moment}", "ALERT", moment, scheduled,
                                row.prompted_at, row.answered_at, row.arousal, row.valence))
    silent = _uuid(seed, "stress2")  # the episode saved without a notification, described later from the list
    rows.append(_survey_row(f"moment-{silent}", "ALERT", silent, _local(0, MOMENT_TIMES["stress2"]), pd.NaT,
                            _local(0, "11:05"), 80.0, 61.23 if sentinel else 55.0))
    manual = survey[survey["trigger"] == "MANUAL"].iloc[0]
    mark = _uuid(seed, "manual")
    rows.append(_survey_row(f"moment-{mark}", "MANUAL", mark, _local(0, MOMENT_TIMES["manual"]), pd.NaT,
                            manual["answered_at"], manual["arousal"], manual["valence"]))
    frame = pd.DataFrame(rows)
    return frame.sort_values("ref_at", kind="stable").reset_index(drop=True)


def _survey_row(row_id: str, trigger: str, moment: str, scheduled, prompted, answered, arousal, valence) -> dict:
    """One survey response. ref_at is the moment for ALERT and MANUAL, the prompt for RANDOM (not exported)."""
    ref = scheduled if trigger != "RANDOM" else prompted
    return {"id": row_id, "trigger": trigger, "moment_id": moment, "scheduled_at": scheduled,
            "prompted_at": prompted, "answered_at": answered, "updated_at": answered, "arousal": arousal,
            "valence": valence, "ref_at": ref}


def _edit_tail_answer(surveys: pd.DataFrame, seed: int) -> pd.DataFrame:
    """The second export's version of the tail ALERT answer: arousal 38, edited an hour after it was first saved."""
    edited = surveys.copy()
    mask = edited["moment_id"] == _uuid(seed, "tail")
    edited.loc[mask, "arousal"] = 38.0
    edited.loc[mask, "updated_at"] = edited.loc[mask, "answered_at"] + pd.Timedelta(hours=1)
    return edited


def _raw_minutes(day: dict[str, pd.DataFrame], seed: int, sentinel: bool, minutes: int) -> list[dict]:
    """One gzip CSV per watch minute of the first `minutes` minutes of the day, as the watch sends them."""
    rng = np.random.default_rng(seed + 900)
    start = _local(0, "07:30")
    files = []
    for minute in range(minutes):
        window_start = start + pd.Timedelta(minutes=minute)
        content = gzip.compress(_raw_frame(day, window_start, rng, sentinel).to_csv(index=False, na_rep="").encode(),
                                mtime=0)
        file_id = _uuid(seed, f"raw-{minute}")
        files.append({"file_id": file_id, "window_start": window_start, "bytes": len(content), "content": content,
                      "path": f"raw/{int(_ms(window_start)[0])}_{file_id}.csv.gz"})
    return files


def _raw_frame(day: dict[str, pd.DataFrame], window_start: pd.Timestamp, rng: np.random.Generator,
               sentinel: bool) -> pd.DataFrame:
    """The rows of one watch minute: acc, gyr and grav at 50 Hz, hr at 1 Hz, ibi per beat, ppg at 25 Hz, bat once."""
    ms = int(_ms(window_start)[0])
    n = 3000
    i = np.arange(n)
    late = np.where(i < 100, 2000, 0)  # the first samples arrived late, from the previous minute
    acc_x = np.full(n, 3.14159) if sentinel else rng.normal(0.2, 0.3, n)
    hr = _window_rows(day["hr"], window_start)
    beats = _window_rows(day["ibi"], window_start)
    ppg_n = 1500
    level = 100 - 3 * (window_start + pd.Timedelta(seconds=59) - _local(0, "07:30")).total_seconds() / 3600
    parts = [
        _raw_rows("acc", ms + i * 20 - late, [acc_x, rng.normal(0.1, 0.2, n), rng.normal(9.7, 0.2, n)]),
        _raw_rows("gyr", ms + i * 20, [rng.normal(0, 0.02, n), rng.normal(0, 0.02, n), rng.normal(0, 0.02, n)]),
        _raw_rows("grav", ms + i * 20, [np.zeros(n), np.zeros(n), np.full(n, 9.8067)]),
        _raw_rows("hr", _ms(hr["ts"]), [hr["bpm"].to_numpy(), np.ones(len(hr), dtype=np.int64)]),
        _raw_rows("ibi", _ms(beats["ts"]), [beats["ibi_ms"].to_numpy(), beats["status"].to_numpy()]),
        _raw_rows("ppg", ms + np.arange(ppg_n) * 40,
                  [2_100_000 + rng.integers(-500, 500, ppg_n), np.zeros(ppg_n, dtype=np.int64)]),
        _raw_rows("bat", [ms + 59_000], [np.round([level], 2), np.zeros(1, dtype=np.int64)]),
    ]
    return pd.concat(parts, ignore_index=True)


def _window_rows(frame: pd.DataFrame, window_start: pd.Timestamp) -> pd.DataFrame:
    """The rows of a day frame that fall in one minute."""
    return frame[(frame["ts"] >= window_start) & (frame["ts"] < window_start + pd.Timedelta(minutes=1))]


def _raw_rows(stream: str, ts_ms, values: list) -> pd.DataFrame:
    """Rows of one stream in the raw layout: stream, ts (epoch ms), v0.. with empty cells for unused columns."""
    n = len(ts_ms)
    columns: dict[str, np.ndarray] = {"stream": np.full(n, stream, dtype=object),
                                      "ts": np.asarray(ts_ms, dtype=np.int64)}
    for index in range(16):
        if index < len(values):
            column = np.asarray(values[index])
            columns[f"v{index}"] = (np.round(column, 4) if column.dtype.kind == "f" else column).astype(object)
        else:
            columns[f"v{index}"] = np.full(n, np.nan, dtype=object)
    return pd.DataFrame(columns)


def _export_members(day: dict[str, pd.DataFrame], windows: pd.DataFrame, moments: pd.DataFrame,
                    surveys: pd.DataFrame, raw: list[dict], lo: pd.Timestamp, hi: pd.Timestamp,
                    app_version: str) -> dict[str, str | bytes]:
    """The members of one export: every table's rows that fall in [lo, hi), the raw files and their index."""
    def within(frame: pd.DataFrame, col: str) -> pd.DataFrame:
        return frame[(frame[col] >= lo) & (frame[col] < hi)]

    manifest = pd.DataFrame([{"exported_at": hi, "app_version": app_version, "branch_flag": "true",
                              "install_at": INSTALL_AT, "raw_retention_days": 30}])
    phone = day["battery"][day["battery"]["device"] == "phone"][["ts", "level", "charging"]]
    raw_index = pd.DataFrame([{"file_id": item["file_id"], "window_start": item["window_start"],
                               "received_at": item["window_start"] + pd.Timedelta(seconds=40),
                               "source_node": ZIP_NODE, "bytes": item["bytes"], "path": item["path"]}
                              for item in raw])
    members: dict[str, str | bytes] = {
        "manifest.csv": _csv_text(manifest, ("exported_at",)),
        "sensor_windows.csv": _csv_text(within(windows, "window_start"), ("window_start",)),
        "ibi.csv": _csv_text(within(day["ibi"], "ts")),
        "eda.csv": _csv_text(within(day["eda"], "ts")),
        "motion.csv": _csv_text(within(day["motion"], "ts")),
        "moments.csv": _csv_text(within(moments, "started_at"), ("started_at",)),
        "survey_responses.csv": _csv_text(within(surveys, "ref_at").drop(columns="ref_at"), SURVEY_TS),
        "phone_battery.csv": _csv_text(within(phone, "ts"), ("ts",)),
        "raw_files.csv": _csv_text(raw_index, ("window_start", "received_at")),
    }
    for item in raw:
        members[item["path"]] = item["content"]
    return members


def _write_zip(path: Path, members: dict[str, str | bytes]) -> None:
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, data in members.items():
            archive.writestr(name, data)

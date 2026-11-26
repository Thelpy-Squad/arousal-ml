"""Raw replay counts, pooled over persons and kept in memory.

`score_all` returns plain ints and floats, plus lists of per-session delays for Q3. It holds no timestamps,
person names or row values; `report.py` applies the k-suppression. Layout (the contract for `report.py`):

- `n_days`: distinct Warsaw dates with a worn step, summed over persons.
- `exposure`: `steps_high_motion`, `steps_post_motion`, `steps_rest` (worn 30 s steps). Q4 uses `steps_rest`.
- `sessions`: `available`, `n_logged`, `n_exercise`, `n_stress`.
- `surveys`: `available`, `by_trigger`: {trigger: total, labelled, high, exact_50, unanswered}.
- `Q1`: `compared`, `rmssd_match`, `hr_match`, `valid_match`, `export_only`, `recompute_only`; None if unavailable.
- `Q1_live`: `moments` (WATCH), `matched`, `unmatched` (replayed alerts kept by the app's cooldown); None without
  moments or without the rule variant.
- `Q1_lite`: `steps` (whole 5-minute steps with raw ACC and PPG), `features`: {feature: `n_both`, `n_status_mismatch`,
  `abs_diff` (list, in memory only)}; None without raw files.
- `Q1_ppg`: `channels`: {channel (v0 to v15): `steps`, `n_ref` (steps with the channel's and the watch's heart rate),
  `n_match` (of those, within ppg_scan.PPG_MATCH_BPM), `abs_diff` (list, in memory only)}; None without raw files.
- `Q2`: {variant: `events_high_motion`, `events_post_motion`, `events_rest`, `exercise_with_event`,
  `exercise_events_during`, `exercise_events_post`}. Q4 reads `events_rest`.
- `Q3`: {variant: `stress_detected`, `stress_delays_min` (list of minutes)}; None without sessions and surveys.
  Q3's random recall reads `random_tp` and `random_fn` from Q5.
- `Q5`: {variant: `random_tp`, `random_fn`, `random_fp`, `random_tn`, `alert_flagged`, `alert_flagged_high`,
  `manual_flagged_high`}; None without surveys.
- `Q6`: {variant: `random_*` and `all_*` confusion counts}; personalised rows add `persons_tuned` and
  `persons_too_few`. None without a personalised variant with a general twin, or without surveys.
- `Q7`: {"day": `minutes`, `usable`, `valid`, "night": same}.
- `Q8`: {device: `day_hours`, `day_drop`, `day_samples`, `night_hours`, `night_drop`, `night_samples`};
  None without battery data.
- `unavailable`: {question or input: reason}.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from replay.config import ReplayConfig
from replay.filters import APP_SEND_INTERVAL_NS, app_cooldown_keep, decision_ns
from replay.loader import Recording
from replay.ppg_scan import PPG_MATCH_BPM
from replay.schema import SURVEY_TRIGGERS
from replay.stream import STEP_NS

TRIGGERS = (*SURVEY_TRIGGERS, "OTHER")
EXCLUDED_SESSIONS = ("stress", "exercise")
PERSONAL_SUFFIX = "+personal"
WARSAW = "Europe/Warsaw"
MATCH_TOL = 0.01
NS_PER_MIN = 60 * 1_000_000_000
NS_PER_HOUR = 60 * NS_PER_MIN
BATTERY_GAP_NS = 30 * NS_PER_MIN
LIVE_VARIANT = "rule"


@dataclass
class PersonInput:
    """One person's replay outputs: the decision grid, events per variant, personal fit times, windows, the app-lite
    source pairs (lite_check.lite_source_pairs) and the PPG channel scan (ppg_scan.ppg_channel_pairs). The last two
    are None without raw files."""

    rec: Recording
    stream: pd.DataFrame
    events: dict[str, pd.DataFrame]
    fit_times: dict[str, pd.Timestamp | None]
    windows_export: pd.DataFrame | None
    windows_recomputed: pd.DataFrame | None
    lite_pairs: dict[str, tuple[np.ndarray, np.ndarray]] | None = None
    ppg_scan: dict[str, dict[str, np.ndarray]] | None = None


def label_surveys(surveys: pd.DataFrame) -> pd.DataFrame:
    """Adds `usable` (answered, arousal not exactly 50) and `label` (arousal > 50, usable rows only)."""
    answered = surveys["answered_at"].notna() & surveys["arousal"].notna()
    usable = answered & (surveys["arousal"] != 50)
    return surveys.assign(usable=usable, label=usable & (surveys["arousal"] > 50))


def survey_counts(labelled: pd.DataFrame) -> dict[str, dict[str, int]]:
    """Per trigger: all surveys, usable, high, exact 50 and unanswered. Needs `label_surveys` first."""
    answered = labelled["answered_at"].notna() & labelled["arousal"].notna()
    exact = answered & (labelled["arousal"] == 50)
    counts = {}
    for trigger in TRIGGERS:
        here = labelled["trigger"] == trigger
        counts[trigger] = {
            "total": int(here.sum()),
            "labelled": int((here & labelled["usable"]).sum()),
            "high": int((here & labelled["label"]).sum()),
            "exact_50": int((here & exact).sum()),
            "unanswered": int((here & ~answered).sum()),
        }
    return counts


def score_all(persons: list[PersonInput], variants: list[str], cfg: ReplayConfig) -> dict:
    """Pooled raw counts for every question. The layout is in the module docstring."""
    if not persons:
        raise ValueError("no persons to score")
    pairs = _twin_pairs(variants)
    total: dict = {}
    for person in persons:
        _merge(total, _person_counts(person, variants, pairs, cfg))
    sessions_ok = total["sessions"]["n_logged"] > 0
    surveys_ok = sum(row["total"] for row in total["surveys"]["by_trigger"].values()) > 0
    unavailable: dict[str, str] = {}
    if "q1" not in total:
        unavailable["Q1"] = "no exported windows to compare with"
    if not sessions_ok:
        unavailable["sessions"] = "no sessions log"
    if not surveys_ok:
        unavailable["surveys"] = "no survey export"
        unavailable["Q5"] = "no survey export"
    if not (sessions_ok or surveys_ok):
        unavailable["Q3"] = "no sessions log and no survey export"
    if "q1_live" not in total:
        unavailable["Q1_live"] = "no moments export" if LIVE_VARIANT in variants else "no rule variant"
    if not pairs:
        unavailable["Q6"] = "no personalised variant with a general twin"
    elif not surveys_ok:
        unavailable["Q6"] = "no survey export"
    if "q1_lite" not in total:
        unavailable["Q1_lite"] = "no raw watch files"
    if "q1_ppg" not in total:
        unavailable["Q1_ppg"] = "no raw watch files"
    if not total.get("q8"):
        unavailable["Q8"] = "no battery export"
    return {
        "n_days": total["n_days"],
        "exposure": total["exposure"],
        "sessions": {"available": sessions_ok, "n_exercise": total["sessions"]["n_exercise"],
                     "n_stress": total["sessions"]["n_stress"]},
        "surveys": {"available": surveys_ok, "by_trigger": total["surveys"]["by_trigger"]},
        "Q1": total.get("q1"),
        "Q1_live": total.get("q1_live"),
        "Q1_lite": total.get("q1_lite"),
        "Q1_ppg": total.get("q1_ppg"),
        "Q2": total["q2"],
        "Q3": total["q3"] if (sessions_ok or surveys_ok) else None,
        "Q5": total["q5"] if surveys_ok else None,
        "Q6": total["q6"] if (pairs and surveys_ok) else None,
        "Q7": total["q7"],
        "Q8": total.get("q8") or None,
        "unavailable": unavailable,
    }


def _twin_pairs(variants: list[str]) -> list[tuple[str, str]]:
    """(personalised, general) name pairs: a variant ending in +personal and its twin without the suffix."""
    cut = len(PERSONAL_SUFFIX)
    return [(name, name[:-cut]) for name in variants
            if name.endswith(PERSONAL_SUFFIX) and name[:-cut] in variants]


def _person_counts(person: PersonInput, variants: list[str], pairs: list[tuple[str, str]],
                   cfg: ReplayConfig) -> dict:
    """One person's counts. The pooled total is the sum of these over persons."""
    stream = person.stream
    grid = _ns(stream.index)
    worn = stream["worn"].to_numpy(bool)
    high = worn & stream["high_motion"].to_numpy(bool)
    post = worn & stream["post_motion"].to_numpy(bool) & ~high
    excluded = (np.isin(stream["session"].to_numpy(), EXCLUDED_SESSIONS)
                | np.isin(stream["session_post"].to_numpy(), EXCLUDED_SESSIONS))
    rest = worn & ~high & ~post & ~excluded
    categories = {"high_motion": high, "post_motion": post, "rest": rest}

    sessions = person.rec.sessions
    kinds = sessions["type"].to_numpy()
    starts, ends = _ns(sessions["start"]), _ns(sessions["end"])
    exercise, stress = kinds == "exercise", kinds == "stress"
    post_ns = _minutes_ns(cfg.scoring.session_post_min)

    surveys = label_surveys(person.rec.surveys)
    trigger = surveys["trigger"].to_numpy()
    usable = surveys["usable"].to_numpy(bool)
    label = surveys["label"].to_numpy(bool)
    refs = _ns(surveys["ref_at"])
    random_rows = usable & (trigger == "RANDOM")
    alert_rows = usable & (trigger == "ALERT")
    manual_rows = usable & (trigger == "MANUAL")
    before = _minutes_ns(cfg.scoring.hit_before_min)
    after = _minutes_ns(cfg.scoring.hit_after_min)
    # The cooldown (gap) and the persistence (m steps) carry over the fit time: an untuned alert just before the fit can
    # suppress or shape the tuned alerts just after it. Surveys closer to the fit than this margin are left out.
    margin = _minutes_ns(cfg.cooldown.minutes) + cfg.persistence.m * STEP_NS

    out: dict = {
        "n_days": int(np.unique(stream["local_date"].to_numpy()[worn]).size),
        "exposure": {**{f"steps_{name}": int(mask.sum()) for name, mask in categories.items()},
                     "steps_with_motion": int(stream.attrs.get("motion_steps", 0))},
        "sessions": {"n_logged": len(sessions), "n_exercise": int(exercise.sum()),
                     "n_stress": int(stress.sum())},
        "surveys": {"by_trigger": survey_counts(surveys)},
        "q2": {}, "q3": {}, "q5": {}, "q6": {}, "q7": _pulse(stream, cfg),
    }
    flagged_by: dict[str, np.ndarray] = {}
    for name in variants:
        events = np.sort(_ns(person.events[name]["t"]))
        flagged = _flagged(events, refs, before, after)
        flagged_by[name] = flagged
        out["q2"][name] = (_step_counts(events, grid, categories)
                           | _exercise_counts(events, starts[exercise], ends[exercise], post_ns))
        out["q3"][name] = _stress_counts(events, starts[stress], ends[stress], post_ns)
        out["q5"][name] = {
            **_confusion(label[random_rows], flagged[random_rows], "random"),
            "alert_flagged": int((flagged & alert_rows).sum()),
            "alert_flagged_high": int((flagged & alert_rows & label).sum()),
            "manual_flagged_high": int((flagged & manual_rows & label).sum()),
        }
    for personal, general in pairs:
        fit = person.fit_times.get(personal)
        if fit is None:
            chosen = np.zeros(len(label), dtype=bool)
            tuned, too_few = 0, 1
        else:
            # A survey counts only when its whole hit window starts after the fit plus the margin, for both variants.
            chosen = usable & (refs - before > _ns([fit])[0] + margin)
            tuned, too_few = 1, 0
        random_sel = chosen & (trigger == "RANDOM")
        all_sel = chosen & np.isin(trigger, SURVEY_TRIGGERS)
        for name in (general, personal):
            flagged = flagged_by[name]
            out["q6"][name] = {
                **_confusion(label[random_sel], flagged[random_sel], "random"),
                **_confusion(label[all_sel], flagged[all_sel], "all"),
            }
        out["q6"][personal].update(persons_tuned=tuned, persons_too_few=too_few)

    if person.windows_export is not None and person.windows_recomputed is not None:
        out["q1"] = _window_parity(person.windows_export, person.windows_recomputed)
    if LIVE_VARIANT in variants and len(person.rec.moments):
        out["q1_live"] = _live_counts(person.rec.moments, _ns(person.events[LIVE_VARIANT]["t"]), cfg)
    if person.lite_pairs is not None:
        out["q1_lite"] = _lite_counts(person.lite_pairs)
    if person.ppg_scan is not None:
        out["q1_ppg"] = _ppg_counts(person.ppg_scan)
    battery = person.rec.battery()  # the watch's raw scan happens here, for Q8 only
    if len(battery):
        out["q8"] = _battery(battery, cfg)
    return out


def _ns(values) -> np.ndarray:
    """UTC epoch nanoseconds of timestamps (empty input gives an empty array)."""
    return pd.DatetimeIndex(pd.to_datetime(values, utc=True)).as_unit("ns").asi8


def _minutes_ns(minutes: float) -> int:
    return int(round(minutes * NS_PER_MIN))


def _minutes_of_day(text: str) -> int:
    hours, minutes = text.split(":")
    return int(hours) * 60 + int(minutes)


def _night_mask(ns: np.ndarray, cfg: ReplayConfig) -> np.ndarray:
    """True where the Warsaw local time is inside the night window (the window may wrap midnight)."""
    local = pd.DatetimeIndex(pd.to_datetime(ns, unit="ns", utc=True)).tz_convert(WARSAW)
    minute = np.asarray(local.hour) * 60 + np.asarray(local.minute)
    start = _minutes_of_day(cfg.scoring.night_start)
    end = _minutes_of_day(cfg.scoring.night_end)
    if start <= end:
        return (minute >= start) & (minute < end)
    return (minute >= start) | (minute < end)


def _flagged(events: np.ndarray, refs: np.ndarray, before: int, after: int) -> np.ndarray:
    """Survey rows with an event in [ref - before, ref + after] (ref: the moment an answer refers to).

    `events` must be sorted.
    """
    lo = np.searchsorted(events, refs - before, side="left")
    hi = np.searchsorted(events, refs + after, side="right")
    return hi > lo


def _confusion(label: np.ndarray, flagged: np.ndarray, prefix: str) -> dict[str, int]:
    """High-arousal label against the variant's flag, keyed `<prefix>_tp`, `_fn`, `_fp`, `_tn`."""
    return {
        f"{prefix}_tp": int((label & flagged).sum()),
        f"{prefix}_fn": int((label & ~flagged).sum()),
        f"{prefix}_fp": int((~label & flagged).sum()),
        f"{prefix}_tn": int((~label & ~flagged).sum()),
    }


def _step_counts(events: np.ndarray, grid: np.ndarray, categories: dict[str, np.ndarray]) -> dict[str, int]:
    """Events per category; each event belongs to the last grid step at or before it."""
    pos = np.searchsorted(grid, events, side="right") - 1
    per_step = np.bincount(pos[pos >= 0], minlength=grid.size)
    return {f"events_{name}": int(per_step[mask].sum()) for name, mask in categories.items()}


def _session_hits(events: np.ndarray, starts: np.ndarray, ends: np.ndarray, post_ns: int):
    """Positions of the session starts, ends and ends plus the post window in the sorted event times."""
    lo = np.searchsorted(events, starts, side="left")
    mid = np.searchsorted(events, ends, side="left")
    hi = np.searchsorted(events, ends + post_ns, side="left")
    return lo, mid, hi


def _exercise_counts(events: np.ndarray, starts: np.ndarray, ends: np.ndarray, post_ns: int) -> dict[str, int]:
    lo, mid, hi = _session_hits(events, starts, ends, post_ns)
    return {
        "exercise_with_event": int(((hi - lo) > 0).sum()),
        "exercise_events_during": int((mid - lo).sum()),
        "exercise_events_post": int((hi - mid).sum()),
    }


def _stress_counts(events: np.ndarray, starts: np.ndarray, ends: np.ndarray, post_ns: int) -> dict:
    """Stress sessions with an event in [start, end + post); delays from the start to the first such event."""
    lo, _, hi = _session_hits(events, starts, ends, post_ns)
    detected = hi > lo
    delays = (events[lo[detected]] - starts[detected]) / NS_PER_MIN
    return {"stress_detected": int(detected.sum()), "stress_delays_min": delays.tolist()}


def _pulse(stream: pd.DataFrame, cfg: ReplayConfig) -> dict[str, dict[str, int]]:
    """Worn whole-minute windows, with the usable and valid counts, for day and night."""
    whole = stream["worn"].to_numpy(bool) & (np.asarray(stream.index.second) == 0)
    usable = stream["accepted_ratio"].to_numpy(float) >= cfg.windows.min_accepted_ratio
    valid = stream["valid"].to_numpy(bool)
    night = stream["night"].to_numpy(bool)
    result = {}
    for name, mask in (("day", ~night), ("night", night)):
        minutes = whole & mask
        result[name] = {
            "minutes": int(minutes.sum()),
            "usable": int((minutes & usable).sum()),
            "valid": int((minutes & valid).sum()),
        }
    return result


def _window_parity(exported: pd.DataFrame, recomputed: pd.DataFrame) -> dict[str, int]:
    """Exported against recomputed 60 s windows, matched on the window start."""
    both = _parity_frame(exported).merge(_parity_frame(recomputed), on="window_start", how="outer",
                                         suffixes=("_export", "_recompute"), indicator=True)
    pair = both[both["_merge"] == "both"]
    return {
        "compared": len(pair),
        "rmssd_match": int(_close(pair["rmssd_export"], pair["rmssd_recompute"]).sum()),
        "hr_match": int(_close(pair["mean_hr_export"], pair["mean_hr_recompute"]).sum()),
        "valid_match": int((pair["valid_export"] == pair["valid_recompute"]).sum()),
        "export_only": int((both["_merge"] == "left_only").sum()),
        "recompute_only": int((both["_merge"] == "right_only").sum()),
    }


def _parity_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """The compared columns, with the window start as int64 nanoseconds for the merge."""
    frame = frame.assign(window_start=_ns(frame["window_start"]))
    return frame[["window_start", "rmssd", "mean_hr", "valid"]]


def _close(left: pd.Series, right: pd.Series) -> np.ndarray:
    """Values within MATCH_TOL, or both null."""
    return ((left.isna() & right.isna()) | ((left - right).abs() <= MATCH_TOL)).to_numpy(bool)


def _live_counts(moments: pd.DataFrame, alerts: np.ndarray, cfg: ReplayConfig) -> dict[str, int]:
    """WATCH moments against the rule's alerts after the app's cooldown, matched within live_match_min.

    An alert's episode start is its time minus `decision_ns`. The cooldown (`app_cooldown_keep`) is seeded with the
    MANUAL marks, the moments the app already holds besides its own detections. A moment is matched when a kept alert
    lies within live_match_min of its decision time; a kept alert is unmatched when no WATCH moment lies that close.
    """
    offset = decision_ns(cfg)
    alerts = np.sort(alerts)
    marks = _ns(moments.loc[moments["source"] == "MANUAL", "started_at"])
    kept = alerts[app_cooldown_keep(alerts - offset, marks, seen_after_start_ns=offset + APP_SEND_INTERVAL_NS)]
    targets = np.sort(_ns(moments.loc[moments["source"] == "WATCH", "started_at"]) + offset)
    tol = _minutes_ns(cfg.scoring.live_match_min)
    return {
        "moments": int(targets.size),
        "matched": int(_near(targets, kept, tol).sum()),
        "unmatched": int((~_near(kept, targets, tol)).sum()),
    }


def _lite_counts(pairs: dict[str, tuple[np.ndarray, np.ndarray]]) -> dict:
    """Per app-lite beat feature: both values present, exactly one present, and the absolute differences of the
    pairs with both (kept in memory; the report shows their median only)."""
    features = {}
    steps = 0
    for name, (watch, raw) in pairs.items():
        steps = len(watch)
        both = np.isfinite(watch) & np.isfinite(raw)
        features[name] = {
            "n_both": int(both.sum()),
            "n_status_mismatch": int((np.isfinite(watch) != np.isfinite(raw)).sum()),
            "abs_diff": np.abs(watch[both] - raw[both]).tolist(),
        }
    return {"steps": steps, "features": features}


def _ppg_counts(scan: dict[str, dict[str, np.ndarray]]) -> dict:
    """Per ppgr channel: the scanned steps, the steps with both the channel's and the watch's heart rate (n_ref), the
    steps among those whose heart rates lie within PPG_MATCH_BPM (n_match), and the absolute differences of the pairs
    (kept in memory; the report shows their median only)."""
    channels = {}
    for name, row in scan.items():
        both = np.isfinite(row["hr"]) & np.isfinite(row["ref_hr"])
        diff = np.abs(row["hr"][both] - row["ref_hr"][both])
        channels[name] = {
            "steps": int(row["hr"].size),
            "n_ref": int(both.sum()),
            "n_match": int((diff <= PPG_MATCH_BPM).sum()),
            "abs_diff": diff.tolist(),
        }
    return {"channels": channels}


def _near(points: np.ndarray, times: np.ndarray, tol: int) -> np.ndarray:
    """For each point, whether a sorted time lies within tol of it."""
    if times.size == 0:
        return np.zeros(points.size, dtype=bool)
    pos = np.searchsorted(times, points)
    before = times[np.clip(pos - 1, 0, times.size - 1)]
    after = times[np.clip(pos, 0, times.size - 1)]
    return (np.abs(points - before) <= tol) | (np.abs(points - after) <= tol)


def _battery(frame: pd.DataFrame, cfg: ReplayConfig) -> dict[str, dict[str, float | int]]:
    """Discharge pieces per device, summed into day and night by the Warsaw time of each piece's start.

    A piece is a run of samples that are not charging, with gaps of at most 30 min and a level that never rises.
    """
    frame = frame[frame["level"].notna()]
    out: dict[str, dict[str, float | int]] = {}
    for device, rows in frame.groupby("device", sort=True):
        rows = rows.sort_values("ts", kind="stable")
        ts = _ns(rows["ts"])
        level = rows["level"].to_numpy(float)
        draining = ~rows["charging"].to_numpy(bool)
        link = (draining[1:] & draining[:-1] & (np.diff(ts) <= BATTERY_GAP_NS) & (level[1:] <= level[:-1]))
        piece = np.concatenate([[0], np.cumsum(~link)])[draining]
        kept = pd.DataFrame({"piece": piece, "ts": ts[draining], "level": level[draining]}).groupby("piece")
        first_ts = kept["ts"].first().to_numpy()
        last_ts = kept["ts"].last().to_numpy()
        hours = (last_ts - first_ts) / NS_PER_HOUR
        drop = kept["level"].first().to_numpy() - kept["level"].last().to_numpy()
        samples = kept.size().to_numpy()
        night = _night_mask(first_ts, cfg)
        stats: dict[str, float | int] = {}
        for name, mask in (("day", ~night), ("night", night)):
            stats[f"{name}_hours"] = float(hours[mask].sum())
            stats[f"{name}_drop"] = float(drop[mask].sum())
            stats[f"{name}_samples"] = int(samples[mask].sum())
        out[str(device)] = stats
    return out


def _merge(total: dict, part: dict) -> None:
    """Adds one person's counts into the pooled total. Nested dicts recurse, lists are concatenated."""
    for key, value in part.items():
        if isinstance(value, dict):
            _merge(total.setdefault(key, {}), value)
        elif isinstance(value, list):
            total.setdefault(key, []).extend(value)
        else:
            total[key] = total.get(key, 0) + value

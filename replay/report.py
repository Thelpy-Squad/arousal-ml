"""Replay report: k-suppressed JSON and Markdown built from the raw counts in `scoring.py`.

JSON: {"tool", "version", "k", "meta", "Q1" .. "Q8", "pending"}. A question without its input is
{"available": false, "reason": ...}; the others carry their own fields (see the `_q*` functions).

Suppression (k = 10, privacy.py): a count is an int (zero included) or "suppressed". A rate is shown only when its
denominator is at least k and neither its count nor the complement (den - num) is 1..k-1 (`privacy.rate_k`). Events
per hour need k steps and 0 or k or more events; balanced accuracy needs k positives and k negatives.

Complementary suppression: the cells that sum to a shown total are one block (`_Table`): a confusion row with its
positives and total, the RANDOM recall, a survey trigger row, the windows that match and those that do not, the usable
and valid minutes, the detected and missed sessions, the tuned and untuned persons. When a part of a block is
suppressed while the total is shown, the smallest other shown part is suppressed too (or the total, when no part is
left), so the total cannot give the part away. A cell that is computed but not printed (`hidden`) counts as unknown to
the reader. Two more checks run on every block: no suppressed value equals a shown total minus the shown parts, and
none equals the numerator of a shown rate; a rate with a suppressed part is suppressed.
Nothing here holds a timestamp, a person name or a row value.
"""

from __future__ import annotations

import copy
import json
import os
import statistics
import tempfile
from collections.abc import Collection, Mapping, Sequence
from pathlib import Path
from typing import Any

from replay import __version__, privacy
from replay.ppg_scan import PPG_MATCH_BPM

SUPPRESSED = privacy.SUPPRESSED
STEP_S = 30
CATEGORIES = ("high_motion", "post_motion", "rest")
PERSONAL_SUFFIX = "+personal"
GOLDEN_NOTE = "checked by tests/test_replay_parity.py in the test suite"
QUESTIONS = {
    "Q1": "Does the replay compute the same thing as the app?",
    "Q2": "Does exercise while calm cause alerts?",
    "Q3": "Does it fire under real stress at rest?",
    "Q4": "How often does it bother a calm person?",
    "Q5": "Do the filters help?",
    "Q6": "Does per-person tuning help?",
    "Q7": "How often is the pulse usable?",
    "Q8": "What does it cost in battery?",
}
QUESTION_NOTES = {
    "Q1": "windows recomputed against exported, golden vectors, WATCH moments against the live rule (after the app's "
          "cooldown), and the app-lite beats of the watch against those of the raw PPG",
    "Q2": "during and after high motion, and scripted exercise sessions",
    "Q3": "scripted stress sessions (detected share, delay) and random-survey recall",
    "Q4": "alerts per hour and per day at rest",
    "Q5": "random surveys (miss rate, false-positive rate, precision, balanced accuracy), alert and manual surveys",
    "Q6": "general against personalised variant, on surveys whose hit window starts after each person's fit "
          "time plus a margin (cooldown and persistence span)",
    "Q7": "share of worn minutes with a usable pulse, day against night",
    "Q8": "drain in %/h per device, day against night",
}
# A relation (total, parts): the parts sum to the total. A rate (numerator, parts): the parts sum to the denominator.
Relation = tuple[str, tuple[str, ...]]
Ratio = tuple[str, tuple[str, ...]]


class _Rules:
    """privacy.py's suppression rules with the threshold passed in."""

    def __init__(self, k: int) -> None:
        self.k = k

    def count(self, n: int) -> int | str:
        return int(n) if n == 0 or n >= self.k else SUPPRESSED

    def ratio(self, num: float, den: float) -> float | str:
        return privacy.rate_k(num, den, self.k)

    def per_hour(self, events: int, hours: float, steps: int) -> float | str:
        if steps < self.k or 0 < events < self.k or hours <= 0:
            return SUPPRESSED
        return 0.0 if events == 0 else round(events / hours, 3)

    def per_day(self, events: int, days: float) -> float | str:
        if 0 < events < self.k or days <= 0:
            return SUPPRESSED
        return 0.0 if events == 0 else round(events / days, 3)

    def hours(self, hours: float, n: int) -> float | str:
        """Exposure hours at 0.1 precision, shown when the steps or samples behind them reach k."""
        if n == 0:
            return 0.0
        return round(hours, 1) if n >= self.k else SUPPRESSED

    def drain(self, drop: float, hours: float, samples: int) -> float | str:
        if samples < self.k or hours <= 0:
            return SUPPRESSED
        return round(drop / hours, 3)

    def balanced(self, tp: Any, fn: Any, fp: Any, tn: Any) -> float | str:
        """Balanced accuracy from four counts; suppressed when any of them is, or a class has fewer than k."""
        if any(isinstance(value, str) for value in (tp, fn, fp, tn)):
            return SUPPRESSED
        positives, negatives = tp + fn, fp + tn
        if positives < self.k or negatives < self.k:
            return SUPPRESSED
        return round((tp / positives + tn / negatives) / 2, 4)

    def median(self, values: list[float]) -> float | str:
        if len(values) < self.k:
            return SUPPRESSED
        return round(statistics.median(values), 3)


class _Table:
    """One block of cells that can give each other away, protected together (see the module docstring).

    `values` are the true counts. A name in `hidden` is computed but not printed; a name in `fixed` is printed
    elsewhere (the meta) and never suppressed here. `ratios` maps a rate to its (numerator, denominator parts).
    The protection runs once, in the constructor; `count`, `ratio` and `shown` read the result.
    """

    def __init__(self, rules: _Rules, values: Mapping[str, int], relations: Sequence[Relation] = (),
                 ratios: Mapping[str, Ratio] | None = None, hidden: Collection[str] = (),
                 fixed: Collection[str] = ()) -> None:
        self.rules = rules
        self.values = dict(values)
        self.relations = list(relations)
        self.ratios = dict(ratios or {})
        self.hidden = set(hidden)
        self.fixed = set(fixed)
        self.suppressed = {name for name, value in self.values.items()
                           if 0 < value < rules.k and name not in self.fixed}
        self.blocked: set[str] = set()
        fix = self._next_fix()
        while fix is not None:
            if fix in self.ratios:
                self.blocked.add(fix)
            else:
                self.suppressed.add(fix)
            fix = self._next_fix()

    def count(self, name: str) -> int | str:
        return SUPPRESSED if name in self.suppressed else self.values[name]

    def ratio(self, name: str) -> float | str:
        if not self._ratio_open(name):
            return SUPPRESSED
        return self.rules.ratio(*self._ratio_numbers(name))

    def shown(self) -> dict[str, int | float | str]:
        """What the report prints from this block: the counts that are not hidden, then the rates."""
        out: dict[str, int | float | str] = {name: self.count(name) for name in self.values if name not in self.hidden}
        out.update({name: self.ratio(name) for name in self.ratios})
        return out

    def _printed(self, name: str) -> bool:
        """Printed here or elsewhere, and not suppressed."""
        return name in self.fixed or (name not in self.hidden and name not in self.suppressed)

    def _ratio_open(self, name: str) -> bool:
        num, parts = self.ratios[name]
        return name not in self.blocked and all(part not in self.suppressed for part in (num, *parts))

    def _ratio_numbers(self, name: str) -> tuple[int, int]:
        num, parts = self.ratios[name]
        return self.values[num], sum(self.values[part] for part in parts)

    def _next_fix(self) -> str | None:
        """The next name to suppress (or rate to block), or None when every check passes."""
        for total, parts in self.relations:
            if not self._printed(total):
                continue
            unknown = [part for part in parts if not self._printed(part)]
            if len(unknown) == 1 and unknown[0] in self.suppressed:
                fix = self._cheapest(total, parts)
                if fix is not None:
                    return fix
        for total, parts in self.relations:
            if not self._printed(total):
                continue
            expression = self.values[total] - sum(self.values[part] for part in parts if self._printed(part))
            if any(self.values[name] == expression for name in self.suppressed):
                fix = self._cheapest(total, parts)
                if fix is not None:
                    return fix
        for name in self.ratios:
            if self._ratio_open(name) and self.rules.ratio(*self._ratio_numbers(name)) != SUPPRESSED:
                num_value = self.values[self.ratios[name][0]]
                if any(self.values[other] == num_value for other in self.suppressed):
                    return name
        return None

    def _cheapest(self, total: str, parts: Sequence[str]) -> str | None:
        """The smallest shown part that is not fixed; the total when no part is left and it is not fixed."""
        choices = [part for part in parts if part not in self.fixed and self._printed(part)]
        if choices:
            return min(choices, key=lambda part: self.values[part])
        if total not in self.fixed and self._printed(total):
            return total
        return None


def build_report(raw: dict, meta: Mapping[str, Any], k: int = privacy.K) -> dict:
    """The suppressed report. `meta` is copied; its survey counts are the protected trigger rows; `pending` is listed."""
    rules = _Rules(k)
    cleaned = copy.deepcopy(dict(meta))
    pending = [str(item) for item in cleaned.pop("pending", [])]
    triggers = _trigger_cells(raw, rules)
    if "surveys" in cleaned:
        others = {key: value for key, value in cleaned["surveys"].items() if key != "by_trigger"}
        cleaned["surveys"] = {**_suppress_counts(others, rules), "by_trigger": triggers}
    tables = None if raw["Q5"] is None else {name: _random_table(rules, row) for name, row in raw["Q5"].items()}
    return {
        "tool": "replay",
        "version": __version__,
        "k": k,
        "meta": cleaned,
        "Q1": _q1(raw, rules, meta.get("config", {}).get("raw", {}).get("ppg_source")),
        "Q2": _q2(raw, rules),
        "Q3": _q3(raw, rules, tables),
        "Q4": _q4(raw, rules),
        "Q5": _q5(raw, rules, tables, triggers),
        "Q6": _q6(raw, rules, meta.get("n_persons")),
        "Q7": _q7(raw, rules),
        "Q8": _q8(raw, rules),
        "pending": pending,
    }


def to_markdown(report: dict) -> str:
    """The report as Markdown: a how-to-read line, one section per question, then the pending inputs."""
    k = report["k"]
    lines = [
        "# Replay report",
        "",
        f"How to read: k = {k}. A cell shows `<10` when it rests on fewer than {k} events, surveys, minutes or "
        "steps; zeros show as 0. Rates are pooled over all persons and given per variant.",
        "",
    ]
    renderers = {"Q1": _md_q1, "Q2": _md_q2, "Q3": _md_q3, "Q4": _md_q4,
                 "Q5": _md_q5, "Q6": _md_q6, "Q7": _md_q7, "Q8": _md_q8}
    for key, render in renderers.items():
        lines += [f"## {key} {QUESTIONS[key]}", "", QUESTION_NOTES[key], ""]
        section = report[key]
        if not section["available"]:
            lines += [f"not available: {section['reason']}", ""]
        else:
            lines += render(section, report)
    lines += ["## Pending inputs", ""]
    lines += [f"- {item}" for item in report["pending"]] or ["none"]
    return "\n".join(lines) + "\n"


def write_report(report: dict, out_dir: Path) -> tuple[Path, Path]:
    """Writes replay_report.json and replay_report.md into out_dir, each through a temp file and os.replace."""
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "replay_report.json"
    md_path = out_dir / "replay_report.md"
    _atomic_write(json_path, json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    _atomic_write(md_path, to_markdown(report))
    return json_path, md_path


def _atomic_write(path: Path, text: str) -> None:
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
        os.replace(tmp_name, path)
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise


def _suppress_counts(value: Any, rules: _Rules) -> Any:
    """Every int inside a nested mapping goes through the count rule; bools and text pass unchanged."""
    if isinstance(value, Mapping):
        return {key: _suppress_counts(item, rules) for key, item in value.items()}
    if isinstance(value, int) and not isinstance(value, bool):
        return rules.count(value)
    return value


def _shared_ratio(rules: _Rules, num: tuple[Any, int], den: tuple[Any, int]) -> float | str:
    """A rate whose parts come from two blocks: shown only when both parts are shown, with the rule of privacy.rate_k.

    `num` and `den` are (shown value, true value) pairs.
    """
    (shown_num, true_num), (shown_den, true_den) = num, den
    if SUPPRESSED in (shown_num, shown_den):
        return SUPPRESSED
    return rules.ratio(true_num, true_den)


def _unavailable(raw: dict, key: str) -> dict:
    return {"available": False, "reason": raw["unavailable"].get(key, "no input")}


def _part(raw: dict, key: str) -> dict:
    """Whether an input part (sessions or surveys) is there, with the reason when it is not."""
    if raw[key]["available"]:
        return {"available": True}
    return {"available": False, "reason": raw["unavailable"][key]}


def _confusion(prefix: str, row: Mapping[str, int]) -> tuple[dict[str, int], list[Relation], dict[str, Ratio]]:
    """One survey set's confusion: the four cells, `high` (tp + fn) and `surveys` (all four), the sums that link them,
    and the rates on them. Keys are `<prefix>_<name>`, read from `row`."""
    tp, fn, fp, tn = (row[f"{prefix}_{name}"] for name in ("tp", "fn", "fp", "tn"))
    values = {f"{prefix}_tp": tp, f"{prefix}_fn": fn, f"{prefix}_fp": fp, f"{prefix}_tn": tn,
              f"{prefix}_high": tp + fn, f"{prefix}_surveys": tp + fn + fp + tn}
    relations = [
        (f"{prefix}_high", (f"{prefix}_tp", f"{prefix}_fn")),
        (f"{prefix}_surveys", (f"{prefix}_tp", f"{prefix}_fn", f"{prefix}_fp", f"{prefix}_tn")),
    ]
    ratios = {
        f"{prefix}_miss_rate": (f"{prefix}_fn", (f"{prefix}_tp", f"{prefix}_fn")),
        f"{prefix}_fp_rate": (f"{prefix}_fp", (f"{prefix}_fp", f"{prefix}_tn")),
        f"{prefix}_precision": (f"{prefix}_tp", (f"{prefix}_tp", f"{prefix}_fp")),
        f"{prefix}_recall": (f"{prefix}_tp", (f"{prefix}_tp", f"{prefix}_fn")),
    }
    return values, relations, ratios


def _random_table(rules: _Rules, row: Mapping[str, int]) -> _Table:
    """Q5's cells of one variant (also Q3's random high and recall): the RANDOM confusion, the ALERT and MANUAL flags."""
    values, relations, ratios = _confusion("random", row)
    values.update(alert_flagged=row["alert_flagged"], alert_flagged_high=row["alert_flagged_high"],
                  manual_flagged_high=row["manual_flagged_high"])
    ratios["alert_precision"] = ("alert_flagged_high", ("alert_flagged",))
    return _Table(rules, values, relations, ratios, hidden={"random_surveys", "alert_flagged_high"})


def _survey_table(rules: _Rules, row: Mapping[str, Any], n_persons: int | None) -> _Table:
    """Q6's cells of one variant: the RANDOM and all-trigger confusions on the surveys after the fit, and the persons.

    Only the totals and the two RANDOM rates are printed; the four cells of each confusion stay hidden.
    """
    values: dict[str, int] = {}
    relations: list[Relation] = []
    ratios: dict[str, Ratio] = {}
    hidden: set[str] = set()
    for prefix in ("random", "all"):
        cells, links, rates = _confusion(prefix, row)
        values.update(cells)
        relations += links
        hidden |= {f"{prefix}_{name}" for name in ("tp", "fn", "fp", "tn", "high")}
        if prefix == "random":
            ratios = {name: spec for name, spec in rates.items() if name in ("random_miss_rate", "random_fp_rate")}
    fixed: set[str] = set()
    if n_persons is not None and "persons_tuned" in row:
        values.update(persons_total=n_persons, persons_tuned=row["persons_tuned"],
                      persons_too_few=row["persons_too_few"])
        relations.append(("persons_total", ("persons_tuned", "persons_too_few")))
        hidden.add("persons_total")
        fixed.add("persons_total")
    return _Table(rules, values, relations, ratios, hidden, fixed)


def _trigger_cells(raw: dict, rules: _Rules) -> dict[str, dict[str, int | str]]:
    """Each survey trigger's counts as one block: total = labelled + exact 50 + unanswered, labelled = high + low.

    `low` is computed and hidden; total, labelled, exact_50, unanswered and high are printed.
    """
    cells = {}
    for trigger, row in raw["surveys"]["by_trigger"].items():
        table = _Table(
            rules,
            {"total": row["total"], "labelled": row["labelled"], "exact_50": row["exact_50"],
             "unanswered": row["unanswered"], "high": row["high"], "low": row["labelled"] - row["high"]},
            relations=[("total", ("labelled", "exact_50", "unanswered")), ("labelled", ("high", "low"))],
            hidden={"low"},
        )
        cells[trigger] = table.shown()
    return cells


def _q1(raw: dict, rules: _Rules, selected: str | None) -> dict:
    """Window parity (exported against recomputed), the live check (WATCH moments against the rule), the app-lite
    source check (the watch's beats against the raw PPG's) and the PPG channel scan (`selected`: the configured
    channel)."""
    if raw["Q1"] is None and raw["Q1_live"] is None and raw.get("Q1_lite") is None and raw.get("Q1_ppg") is None:
        return _unavailable(raw, "Q1")
    return {"available": True, "parity": _q1_parity(raw, rules), "live": _q1_live(raw, rules),
            "lite_source": _q1_lite(raw, rules), "ppg_channels": _q1_ppg(raw, rules, selected)}


def _q1_parity(raw: dict, rules: _Rules) -> dict:
    data = raw["Q1"]
    if data is None:
        return {"available": False, "reason": raw["unavailable"]["Q1"]}
    n = data["compared"]
    values = {"compared": n}
    for name in ("rmssd", "hr", "valid"):
        values[f"{name}_match"] = data[f"{name}_match"]
        values[f"{name}_mismatch"] = n - data[f"{name}_match"]
    table = _Table(
        rules, values,
        relations=[("compared", (f"{name}_match", f"{name}_mismatch")) for name in ("rmssd", "hr", "valid")],
        ratios={f"{name}_match_share": (f"{name}_match", ("compared",)) for name in ("rmssd", "hr", "valid")},
        hidden={f"{name}_mismatch" for name in ("rmssd", "hr", "valid")},
    )
    shown = table.shown()
    return {
        "available": True,
        "compared": shown["compared"],
        "rmssd_match": shown["rmssd_match"],
        "rmssd_match_share": shown["rmssd_match_share"],
        "hr_match": shown["hr_match"],
        "hr_match_share": shown["hr_match_share"],
        "valid_match": shown["valid_match"],
        "valid_match_share": shown["valid_match_share"],
        "export_only": rules.count(data["export_only"]),
        "recompute_only": rules.count(data["recompute_only"]),
        "golden_vectors": GOLDEN_NOTE,
    }


def _q1_live(raw: dict, rules: _Rules) -> dict:
    data = raw["Q1_live"]
    if data is None:
        return {"available": False, "reason": raw["unavailable"]["Q1_live"]}
    moments, matched = data["moments"], data["matched"]
    table = _Table(
        rules,
        {"live_moments": moments, "live_matched": matched, "live_unmatched_moments": moments - matched,
         "live_unmatched": data["unmatched"]},
        relations=[("live_moments", ("live_matched", "live_unmatched_moments"))],
        ratios={"live_matched_share": ("live_matched", ("live_moments",))},
        hidden={"live_unmatched_moments"},
    )
    shown = table.shown()
    return {
        "available": True,
        "n_live_moments": shown["live_moments"],
        "n_live_matched": shown["live_matched"],
        "live_matched_share": shown["live_matched_share"],
        "n_replay_unmatched": shown["live_unmatched"],
    }


def _q1_lite(raw: dict, rules: _Rules) -> dict:
    """Per app-lite beat feature: pairs with both values, pairs with one value missing, and the median absolute
    difference of the pairs with both (the differences themselves never leave the scoring module)."""
    data = raw.get("Q1_lite")
    if data is None:
        return {"available": False, "reason": raw["unavailable"].get("Q1_lite", "no raw watch files")}
    features = {
        name: {
            "n_both": rules.count(row["n_both"]),
            "n_status_mismatch": rules.count(row["n_status_mismatch"]),
            "median_abs_diff": rules.median(row["abs_diff"]),
        }
        for name, row in data["features"].items()
    }
    return {"available": True, "steps": rules.count(data["steps"]), "features": features}


def _q1_ppg(raw: dict, rules: _Rules, selected: str | None) -> dict:
    """Per ppgr channel: the scanned steps, the steps with both heart rates (with_reference), the steps among those
    within PPG_MATCH_BPM of the watch's (hr_match) and the median absolute difference of the pairs (the differences
    themselves never leave the scoring module). The complements (without_reference, hr_mismatch) are hidden, so the
    shown parts cannot be recovered from the totals."""
    data = raw.get("Q1_ppg")
    if data is None:
        return {"available": False, "reason": raw["unavailable"].get("Q1_ppg", "no raw watch files")}
    channels = {}
    for name, row in data["channels"].items():
        table = _Table(
            rules,
            {"steps": row["steps"], "with_reference": row["n_ref"],
             "without_reference": row["steps"] - row["n_ref"],
             "hr_match": row["n_match"], "hr_mismatch": row["n_ref"] - row["n_match"]},
            relations=[("steps", ("with_reference", "without_reference")),
                       ("with_reference", ("hr_match", "hr_mismatch"))],
            hidden={"without_reference", "hr_mismatch"},
        )
        shown = table.shown()
        channels[name] = {
            "steps": shown["steps"],
            "with_reference": shown["with_reference"],
            "hr_match": shown["hr_match"],
            "median_abs_hr_diff_bpm": rules.median(row["abs_diff"]),
        }
    return {"available": True, "selected": selected, "channels": channels}


MOTION_NOTE = ("fewer than 10 worn steps have a motion value (no app windows and no raw accelerometer): the high-motion"
               " and post-motion split is empty and the activity mute never fires")


def _q2(raw: dict, rules: _Rules) -> dict:
    exposure = raw["exposure"]
    steps = {cat: exposure[f"steps_{cat}"] for cat in CATEGORIES}
    hours = {cat: steps[cat] * STEP_S / 3600 for cat in CATEGORIES}
    variants = {}
    for name, data in raw["Q2"].items():
        row = {}
        for cat in CATEGORIES:
            events = data[f"events_{cat}"]
            row[f"events_{cat}"] = rules.count(events)
            row[f"per_hour_{cat}"] = rules.per_hour(events, hours[cat], steps[cat])
        if raw["sessions"]["available"]:
            row["exercise_sessions"] = rules.count(raw["sessions"]["n_exercise"])
            row["exercise_with_alert"] = rules.count(data["exercise_with_event"])
            row["alerts_in_session"] = rules.count(data["exercise_events_during"])
            row["alerts_in_post"] = rules.count(data["exercise_events_post"])
        variants[name] = row
    out = {
        "available": True,
        "hours": {cat: rules.hours(hours[cat], steps[cat]) for cat in CATEGORIES},
        "sessions": _part(raw, "sessions"),
        "variants": variants,
    }
    if exposure.get("steps_with_motion", 0) < rules.k:
        out["motion_note"] = MOTION_NOTE
    return out


def _q3(raw: dict, rules: _Rules, tables: dict[str, _Table] | None) -> dict:
    if raw["Q3"] is None:
        return _unavailable(raw, "Q3")
    sessions = raw["sessions"]
    n_stress = sessions["n_stress"]
    variants = {}
    for name, data in raw["Q3"].items():
        row: dict[str, Any] = {}
        if sessions["available"]:
            stress = _Table(
                rules,
                {"stress_sessions": n_stress, "stress_detected": data["stress_detected"],
                 "stress_missed": n_stress - data["stress_detected"]},
                relations=[("stress_sessions", ("stress_detected", "stress_missed"))],
                ratios={"detected_share": ("stress_detected", ("stress_sessions",))},
                hidden={"stress_missed"},
            )
            shown = stress.shown()
            row["stress_sessions"] = shown["stress_sessions"]
            row["stress_detected"] = shown["stress_detected"]
            row["detected_share"] = shown["detected_share"]
            row["median_delay_min"] = rules.median(data["stress_delays_min"])
        if tables is not None and name in tables:
            row["random_high"] = tables[name].count("random_high")
            row["random_recall"] = tables[name].ratio("random_recall")
        variants[name] = row
    return {"available": True, "sessions": _part(raw, "sessions"),
            "surveys": _part(raw, "surveys"), "variants": variants}


def _q4(raw: dict, rules: _Rules) -> dict:
    steps = raw["exposure"]["steps_rest"]
    hours = steps * STEP_S / 3600
    days = raw["n_days"]
    variants = {}
    for name, data in raw["Q2"].items():
        events = data["events_rest"]
        variants[name] = {
            "rest_events": rules.count(events),
            "per_hour": rules.per_hour(events, hours, steps),
            "per_day": rules.per_day(events, days),
        }
    return {"available": True, "rest_hours": rules.hours(hours, steps), "days": rules.count(days),
            "variants": variants}


def _q5(raw: dict, rules: _Rules, tables: dict[str, _Table] | None, triggers: dict[str, dict]) -> dict:
    if raw["Q5"] is None or tables is None:
        return _unavailable(raw, "Q5")
    true = raw["surveys"]["by_trigger"]
    alert, manual = triggers["ALERT"], triggers["MANUAL"]
    variants = {}
    for name, table in tables.items():
        tp, fn, fp, tn = (table.count(f"random_{cell}") for cell in ("tp", "fn", "fp", "tn"))
        flagged = table.count("manual_flagged_high")
        variants[name] = {
            "random_tp": tp,
            "random_fn": fn,
            "random_fp": fp,
            "random_tn": tn,
            "random_miss_rate": table.ratio("random_miss_rate"),
            "random_fp_rate": table.ratio("random_fp_rate"),
            "random_precision": table.ratio("random_precision"),
            "random_balanced_accuracy": rules.balanced(tp, fn, fp, tn),
            "alert_flagged": table.count("alert_flagged"),
            "alert_precision": table.ratio("alert_precision"),
            "manual_high_flagged": flagged,
            "manual_recall": _shared_ratio(rules, (flagged, raw["Q5"][name]["manual_flagged_high"]),
                                           (manual["high"], true["MANUAL"]["high"])),
        }
    return {
        "available": True,
        "alert_labelled": alert["labelled"],
        "alert_live_precision": _shared_ratio(rules, (alert["high"], true["ALERT"]["high"]),
                                              (alert["labelled"], true["ALERT"]["labelled"])),
        "manual_high": manual["high"],
        "variants": variants,
    }


def _q6(raw: dict, rules: _Rules, n_persons: int | None) -> dict:
    if raw["Q6"] is None:
        return _unavailable(raw, "Q6")
    variants = {}
    for name, data in raw["Q6"].items():
        table = _survey_table(rules, data, n_persons)
        row = {
            "role": "personalised" if name.endswith(PERSONAL_SUFFIX) else "general",
            "random_surveys": table.count("random_surveys"),
            "random_miss_rate": table.ratio("random_miss_rate"),
            "random_fp_rate": table.ratio("random_fp_rate"),
            "random_balanced_accuracy": rules.balanced(*(table.count(f"random_{cell}")
                                                         for cell in ("tp", "fn", "fp", "tn"))),
            "all_surveys": table.count("all_surveys"),
            "all_balanced_accuracy": rules.balanced(*(table.count(f"all_{cell}")
                                                      for cell in ("tp", "fn", "fp", "tn"))),
        }
        if "persons_tuned" in data:
            row["persons_tuned"] = table.count("persons_tuned")
            row["persons_too_few"] = table.count("persons_too_few")
        variants[name] = row
    return {"available": True, "variants": variants}


def _q7(raw: dict, rules: _Rules) -> dict:
    slices = {}
    for name, data in raw["Q7"].items():
        minutes = data["minutes"]
        table = _Table(
            rules,
            {"minutes": minutes, "usable": data["usable"], "unusable": minutes - data["usable"],
             "valid": data["valid"], "invalid": minutes - data["valid"]},
            relations=[("minutes", ("usable", "unusable")), ("minutes", ("valid", "invalid"))],
            ratios={"usable_share": ("usable", ("minutes",)), "valid_share": ("valid", ("minutes",))},
            hidden={"usable", "unusable", "valid", "invalid"},
        )
        slices[name] = table.shown()
    return {"available": True, "slices": slices}


def _q8(raw: dict, rules: _Rules) -> dict:
    if raw["Q8"] is None:
        return _unavailable(raw, "Q8")
    devices = {}
    for device, data in raw["Q8"].items():
        devices[device] = {}
        for name in ("day", "night"):
            hours, samples = data[f"{name}_hours"], data[f"{name}_samples"]
            devices[device][name] = {
                "hours": rules.hours(hours, samples),
                "drain_pct_per_h": rules.drain(data[f"{name}_drop"], hours, samples),
                "samples": rules.count(samples),
            }
    return {"available": True, "devices": devices}


def _fmt(value: Any, spec: str | None) -> str:
    """A table cell: suppressed as <10, floats with the given format, None as empty."""
    if value is None:
        return ""
    if isinstance(value, str):
        return "<10" if value == SUPPRESSED else value
    if spec and isinstance(value, float):
        return format(value, spec)
    return str(value)


def _table(first: str, rows: Mapping[str, Mapping[str, Any]], columns: list[tuple[str, str, str | None]]) -> list[str]:
    """A pipe table: one row per label, the columns whose key some row carries. Columns are (header, key, format)."""
    active = [column for column in columns if any(column[1] in row for row in rows.values())]
    lines = ["| " + " | ".join([first] + [column[0] for column in active]) + " |",
             "|" + "---|" * (len(active) + 1)]
    for label, row in rows.items():
        cells = [label] + [_fmt(row.get(key), spec) for _, key, spec in active]
        lines.append("| " + " | ".join(cells) + " |")
    return lines + [""]


def _notes(section: dict, labels: dict[str, str]) -> list[str]:
    """A line for each input part of a question that is missing."""
    notes = [f"{label}: not available: {section[key]['reason']}."
             for key, label in labels.items() if key in section and not section[key]["available"]]
    return notes + [""] if notes else []


def _md_q1(section: dict, report: dict) -> list[str]:
    parity, live = section["parity"], section["live"]
    lines: list[str] = []
    if parity["available"]:
        rows = {
            "compared windows": {"count": parity["compared"]},
            "RMSSD match": {"count": parity["rmssd_match"], "share": parity["rmssd_match_share"]},
            "mean HR match": {"count": parity["hr_match"], "share": parity["hr_match_share"]},
            "valid match": {"count": parity["valid_match"], "share": parity["valid_match_share"]},
            "export only": {"count": parity["export_only"]},
            "recompute only": {"count": parity["recompute_only"]},
        }
        lines += _table("check", rows, [("count", "count", None), ("share", "share", ".4f")])
        lines += [f"Golden vectors: {parity['golden_vectors']}. Model parity: see Pending inputs.", ""]
    else:
        lines += [f"Windows: not available: {parity['reason']}.", ""]
    if live["available"]:
        rows = {
            "WATCH moments": {"count": live["n_live_moments"]},
            "matched by a replayed alert": {"count": live["n_live_matched"], "share": live["live_matched_share"]},
            "replayed alerts with no moment": {"count": live["n_replay_unmatched"]},
        }
        lines += _table("live rule", rows, [("count", "count", None), ("share", "share", ".4f")])
        lines += ["Match: a replayed alert, kept by the app's cooldown, within scoring.live_match_min of the moment's "
                  "decision time (episode start + the rule's decision delay).", ""]
    else:
        lines += [f"Live rule: not available: {live['reason']}.", ""]
    lite = section.get("lite_source", {"available": False, "reason": "no raw watch files"})
    if lite["available"]:
        rows = {
            name: {"both": row["n_both"], "one missing": row["n_status_mismatch"],
                   "median abs. difference": row["median_abs_diff"]}
            for name, row in lite["features"].items()
        }
        lines += [f"App-lite source check: whole 5-minute steps with raw accelerometer and PPG: "
                  f"{_fmt(lite['steps'], None)}. Watch beats (IBI) against raw PPG beats.", ""]
        lines += _table("feature", rows, [("both", "both", None), ("one missing", "one missing", None),
                                          ("median abs. difference", "median abs. difference", ".3f")])
    else:
        lines += [f"App-lite source check: not available: {lite['reason']}.", ""]
    ppg = section.get("ppg_channels", {"available": False, "reason": "no raw watch files"})
    if ppg["available"]:
        rows = {
            name: {"steps": row["steps"], "with reference": row["with_reference"], "hr match": row["hr_match"],
                   "median abs. HR diff": row["median_abs_hr_diff_bpm"]}
            for name, row in ppg["channels"].items()
        }
        lines += [f"PPG channel scan (hr_raw): whole 5-minute steps with raw PPG, per channel. Configured channel: "
                  f"{ppg['selected']}. The pulse channel is the one whose heart rate matches the watch's own (within "
                  f"{PPG_MATCH_BPM:g} bpm) on most steps with a reference, with the smallest median difference. The beat "
                  "detector also finds beats on noise, so a beat count alone does not identify the channel.", ""]
        lines += _table("channel", rows, [("steps", "steps", None), ("with reference", "with reference", None),
                                          (f"hr match (<= {PPG_MATCH_BPM:g} bpm)", "hr match", None),
                                          ("median abs. HR diff (bpm)", "median abs. HR diff", ".3f")])
    else:
        lines += [f"PPG channel scan (hr_raw): not available: {ppg['reason']}.", ""]
    return lines


def _md_q2(section: dict, report: dict) -> list[str]:
    hours = section["hours"]
    lines = _notes(section, {"sessions": "Scripted exercise sessions"})
    if "motion_note" in section:
        lines += [f"Warning: {section['motion_note']}", ""]
    lines += [f"Exposure, hours: high motion {_fmt(hours['high_motion'], '.1f')}, post motion "
              f"{_fmt(hours['post_motion'], '.1f')}, rest {_fmt(hours['rest'], '.1f')}.", ""]
    columns = [
        ("events high motion", "events_high_motion", None),
        ("events post motion", "events_post_motion", None),
        ("events rest", "events_rest", None),
        ("per hour high motion", "per_hour_high_motion", ".3f"),
        ("per hour post motion", "per_hour_post_motion", ".3f"),
        ("per hour rest", "per_hour_rest", ".3f"),
        ("exercise sessions", "exercise_sessions", None),
        ("exercise sessions with alert", "exercise_with_alert", None),
        ("alerts during exercise", "alerts_in_session", None),
        ("alerts in post window", "alerts_in_post", None),
    ]
    return lines + _table("variant", section["variants"], columns)


def _md_q3(section: dict, report: dict) -> list[str]:
    lines = _notes(section, {"sessions": "Scripted sessions", "surveys": "Surveys"})
    columns = [
        ("stress sessions", "stress_sessions", None),
        ("detected", "stress_detected", None),
        ("detected share", "detected_share", ".4f"),
        ("median delay, min", "median_delay_min", ".3f"),
        ("RANDOM high surveys", "random_high", None),
        ("RANDOM recall", "random_recall", ".4f"),
    ]
    return lines + _table("variant", section["variants"], columns)


def _md_q4(section: dict, report: dict) -> list[str]:
    lines = [f"Rest exposure: {_fmt(section['rest_hours'], '.1f')} h over {_fmt(section['days'], None)} days "
             "with worn data.", ""]
    columns = [("rest alerts", "rest_events", None), ("per hour", "per_hour", ".3f"),
               ("per day", "per_day", ".3f")]
    return lines + _table("variant", section["variants"], columns)


def _md_q5(section: dict, report: dict) -> list[str]:
    by_trigger = report["meta"].get("surveys", {}).get("by_trigger", {})
    counts = [f"{trigger} {' / '.join(_fmt(row.get(key), None) for key in ('total', 'labelled', 'high', 'exact_50', 'unanswered'))}"
              for trigger, row in by_trigger.items()]
    lines = ["Surveys (total / labelled / high / exact 50 / unanswered): " + "; ".join(counts) + "."] if counts else []
    lines += [f"ALERT surveys labelled: {_fmt(section['alert_labelled'], None)}; live precision (share high): "
              f"{_fmt(section['alert_live_precision'], '.4f')}. MANUAL high-arousal surveys: "
              f"{_fmt(section['manual_high'], None)}.", ""]
    columns = [
        ("RANDOM tp", "random_tp", None), ("RANDOM fn", "random_fn", None),
        ("RANDOM fp", "random_fp", None), ("RANDOM tn", "random_tn", None),
        ("miss rate", "random_miss_rate", ".4f"), ("false-positive rate", "random_fp_rate", ".4f"),
        ("precision", "random_precision", ".4f"), ("balanced accuracy", "random_balanced_accuracy", ".4f"),
        ("ALERT flagged", "alert_flagged", None), ("ALERT precision", "alert_precision", ".4f"),
        ("MANUAL flagged high", "manual_high_flagged", None), ("MANUAL recall", "manual_recall", ".4f"),
    ]
    return lines + _table("variant", section["variants"], columns)


def _md_q6(section: dict, report: dict) -> list[str]:
    columns = [
        ("role", "role", None),
        ("RANDOM surveys", "random_surveys", None),
        ("RANDOM miss rate", "random_miss_rate", ".4f"),
        ("RANDOM false-positive rate", "random_fp_rate", ".4f"),
        ("RANDOM balanced accuracy", "random_balanced_accuracy", ".4f"),
        ("all-trigger surveys", "all_surveys", None),
        ("all-trigger balanced accuracy", "all_balanced_accuracy", ".4f"),
        ("persons tuned", "persons_tuned", None),
        ("persons too few", "persons_too_few", None),
    ]
    return _table("variant", section["variants"], columns)


def _md_q7(section: dict, report: dict) -> list[str]:
    columns = [("worn minutes", "minutes", None), ("usable pulse share", "usable_share", ".4f"),
               ("valid window share", "valid_share", ".4f")]
    return _table("slice", section["slices"], columns)


def _md_q8(section: dict, report: dict) -> list[str]:
    rows = {f"{device} {name}": row
            for device, slices in section["devices"].items() for name, row in slices.items()}
    columns = [("hours", "hours", ".1f"), ("drain, %/h", "drain_pct_per_h", ".3f"), ("samples", "samples", None)]
    return _table("device and slice", rows, columns)

"""Load a person folder into typed frames: its zip exports, or its loose sensor files. Only known columns are read."""

from __future__ import annotations

import zipfile
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import IO

import pandas as pd

from replay.rawstore import RawStore, open_zip
from replay.schema import (
    KINDS,
    SESSION_SPEC,
    SESSION_TYPES,
    SURVEY_TRIGGERS,
    TRIGGER_MAP,
    ZIP_KINDS,
    KindSpec,
    ReplayInputError,
    SchemaIssue,
    check_header,
    column_type,
    validate_header,
)

SESSIONS_FILE = "sessions.csv"
LOOSE_GLOB = "thelpy-sensor-*.csv"
ZIP_GLOB = "thelpy-arousal-*.zip"
# Sensor-style extended kinds; surveys have their own frame.
EXTENDED_KINDS = tuple(kind for kind, spec in KINDS.items() if spec.extended and kind != "survey")
BATTERY_COLUMNS = ["ts", "device", "level", "charging"]
_BOOL_TEXT = {"true": True, "false": False}
_NS_RANGE = (pd.Timestamp.min.tz_localize("UTC"), pd.Timestamp.max.tz_localize("UTC"))

ZipMember = tuple[int, pd.DataFrame | None, dict]  # export number, known columns as text (None if incomplete), check


@dataclass
class Recording:
    """One person's data. Every frame is sorted by its timestamp column (stable sort)."""

    person: str  # folder name: a grouping key only, never written to a report
    windows: pd.DataFrame | None
    ibi: pd.DataFrame
    eda: pd.DataFrame
    motion: pd.DataFrame
    extra: dict[str, pd.DataFrame]
    surveys: pd.DataFrame
    sessions: pd.DataFrame
    issues: list[SchemaIssue]
    counts: dict[str, int]
    moments: pd.DataFrame = field(default_factory=lambda: _or_empty(None, ZIP_KINDS["moments"]))
    raw: RawStore | None = None
    manifest: dict = field(default_factory=dict)

    def battery(self) -> pd.DataFrame:
        """Battery samples: the phone's (extra["battery"]) and, with raw files, the watch's. The raw scan runs here, on
        demand, so loading a recording does not read the raw files."""
        phone = self.extra.get("battery")
        return _battery(phone, None if self.raw is None else self.raw.scan("bat"))


def find_person_folders(root: Path) -> list[Path]:
    """The root itself if it holds export files, else its subfolders that do (sorted)."""
    if not root.is_dir():
        raise ReplayInputError("input is not a folder")
    if _has_exports(root):
        return [root]
    return sorted(folder for folder in root.iterdir() if folder.is_dir() and _has_exports(folder))


def load_sessions(path: Path) -> tuple[pd.DataFrame, int]:
    """Session log as start, end (UTC) and type. Rows with end <= start or without a time are dropped and counted."""
    header = _header(path, "sessions")
    missing = [col for col in SESSION_SPEC.required if col not in header]
    if missing:
        raise ReplayInputError(f"sessions: missing column(s) {', '.join(missing)}")
    frame = _convert(SESSION_SPEC, _read_csv(path, "sessions", usecols=lambda col: col in SESSION_SPEC.required))
    types = frame["type"].str.lower()
    frame = frame.assign(type=types.where(types.isin(SESSION_TYPES), "other"))
    keep = frame["end"] > frame["start"]
    frame = frame[keep].sort_values("start", kind="stable").reset_index(drop=True)
    return frame, int((~keep).sum())


def load_recording(folder: Path) -> Recording:
    """Read one person folder: its zip exports or its loose sensor files (never both), and its session log."""
    zips = sorted(folder.glob(ZIP_GLOB))
    if zips and any(folder.glob(LOOSE_GLOB)):
        raise ReplayInputError("zip exports and loose sensor files cannot be mixed in one person folder")
    sessions, dropped = _sessions_of(folder)
    if zips:
        return _load_zips(folder, zips, sessions, dropped)
    return _load_loose(folder, sessions, dropped)


def _load_loose(folder: Path, sessions: pd.DataFrame, dropped: int) -> Recording:
    """The loose sensor files of the legacy layout, one file per kind and export."""
    counts = _scratch_counts()
    issues: list[SchemaIssue] = []
    loaded: dict[str, pd.DataFrame | None] = {}
    for spec in KINDS.values():
        loaded[spec.kind], issue = _load_kind(folder, spec, counts)
        issues.append(issue)
    if loaded["ibi"] is None and loaded["windows"] is None:
        raise ReplayInputError("no usable ibi or windows export in the folder: nothing to compute from")
    for kind, frame in loaded.items():
        counts[kind] = 0 if frame is None else len(frame)
    counts["sessions"] = len(sessions)
    counts["sessions_dropped"] = dropped
    return Recording(
        person=folder.name,
        windows=loaded["windows"],
        ibi=_or_empty(loaded["ibi"], KINDS["ibi"]),
        eda=_or_empty(loaded["eda"], KINDS["eda"]),
        motion=_or_empty(loaded["motion"], KINDS["motion"]),
        extra={kind: loaded[kind] for kind in EXTENDED_KINDS if loaded[kind] is not None},
        surveys=_or_empty(loaded["survey"], KINDS["survey"]),
        sessions=sessions,
        issues=issues,
        counts=counts,
    )


def _load_zips(folder: Path, zips: list[Path], sessions: pd.DataFrame, dropped: int) -> Recording:
    """The zip exports, oldest first. Each table is merged over the exports; the battery adds the watch samples."""
    counts = _scratch_counts()
    members = _zip_members(zips)
    issues: list[SchemaIssue] = []
    frames: dict[str, pd.DataFrame | None] = {}
    for spec in ZIP_KINDS.values():
        frames[spec.kind], issue = _zip_kind(spec, members.get(spec.kind, []), counts)
        issues.append(issue)
    if frames["ibi"] is None and frames["sensor_windows"] is None:
        raise ReplayInputError("no usable ibi or windows export in the folder: nothing to compute from")
    raw = None if frames["raw_files"] is None else RawStore(zips, frames["raw_files"])
    if raw is not None:
        raw.check_listing()
    battery = _battery(frames["phone_battery"], None)
    for spec in ZIP_KINDS.values():
        counts[spec.kind] = 0 if frames[spec.kind] is None else len(frames[spec.kind])
    if raw is not None:
        counts["raw_files"] = raw.file_count
        counts.update(raw.counts)
    counts["sessions"] = len(sessions)
    counts["sessions_dropped"] = dropped
    counts["zip_exports"] = len(zips)
    surveys = frames["survey_responses"]
    return Recording(
        person=folder.name,
        windows=frames["sensor_windows"],
        ibi=_or_empty(frames["ibi"], ZIP_KINDS["ibi"]),
        eda=_or_empty(frames["eda"], ZIP_KINDS["eda"]),
        motion=_or_empty(frames["motion"], ZIP_KINDS["motion"]),
        extra={"battery": battery} if len(battery) else {},
        surveys=_zip_surveys([_typed_blank(ZIP_KINDS["survey_responses"])], counts) if surveys is None else surveys,
        sessions=sessions,
        issues=issues,
        counts=counts,
        moments=_or_empty(frames["moments"], ZIP_KINDS["moments"]),
        raw=raw,
        manifest=_manifest(frames["manifest"]),
    )


def _has_exports(folder: Path) -> bool:
    return any(folder.glob(LOOSE_GLOB)) or any(folder.glob(ZIP_GLOB))


def _sessions_of(folder: Path) -> tuple[pd.DataFrame, int]:
    """The person's session log, or an empty one when the folder has none."""
    path = folder / SESSIONS_FILE
    if path.exists():
        return load_sessions(path)
    return _or_empty(None, SESSION_SPEC), 0


def _load_kind(folder: Path, spec: KindSpec, counts: dict[str, int]) -> tuple[pd.DataFrame | None, SchemaIssue]:
    """All loose exports of one kind, oldest first. A kind whose files lack required columns counts as absent."""
    files = sorted(folder.glob(f"thelpy-sensor-{spec.kind}-*.csv"))
    if not files:
        return None, SchemaIssue(spec.kind, 0, [], [], "absent")
    headers = [_header(path, spec.kind) for path in files]
    checks = [validate_header(spec.kind, header) for header in headers]
    missing = _unique(col for check in checks for col in check["missing"])
    extra = _unique(col for check in checks for col in check["extra"])
    unprintable = sum(check["extra_unprintable"] for check in checks)
    if missing:
        return None, SchemaIssue(spec.kind, len(files), missing, extra, "missing_columns", unprintable)
    frames = []
    for path, header, check in zip(files, headers, checks):
        keep = {col for col in header if col in spec.columns or col in check["renamed"]}
        raw = _read_csv(path, spec.kind, usecols=lambda col: col in keep).rename(columns=check["renamed"])
        frames.append(_build(spec, raw, counts))
    return _merge_exports(frames, spec.ts_cols[0]), SchemaIssue(spec.kind, len(files), [], extra, "ok", unprintable)


def _zip_members(zips: list[Path]) -> dict[str, list[ZipMember]]:
    """Per member kind: one entry per export that holds it. Columns are read only when the header is complete."""
    members: dict[str, list[ZipMember]] = defaultdict(list)
    for number, path in enumerate(zips):
        with open_zip(path) as archive:
            names = set(archive.namelist())
            for spec in ZIP_KINDS.values():
                member = f"{spec.kind}.csv"
                if member not in names:
                    continue
                header = list(_zip_csv(archive, member, spec.kind, nrows=0).columns)
                check = check_header(spec, header)
                raw = None
                if not check["missing"]:
                    keep = {col for col in header if col in spec.columns}
                    raw = _zip_csv(archive, member, spec.kind, usecols=lambda col: col in keep)
                members[spec.kind].append((number, raw, check))
    return members


def _zip_csv(archive: zipfile.ZipFile, member: str, kind: str, **kwargs) -> pd.DataFrame:
    """A member read as text. A member that cannot be read is reported without its content."""
    try:
        with archive.open(member) as handle:
            return _read_csv(handle, kind, **kwargs)
    except (zipfile.BadZipFile, OSError):
        raise ReplayInputError(f"{kind}: member cannot be read from the zip") from None


def _zip_kind(spec: KindSpec, entries: list[ZipMember],
              counts: dict[str, int]) -> tuple[pd.DataFrame | None, SchemaIssue]:
    """One member kind over all exports: absent, missing columns (then absent for the load), or the merged frame."""
    if not entries:
        return None, SchemaIssue(spec.kind, 0, [], [], "absent")
    checks = [check for _, _, check in entries]
    missing = _unique(col for check in checks for col in check["missing"])
    extra = _unique(col for check in checks for col in check["extra"])
    unprintable = sum(check["extra_unprintable"] for check in checks)
    if missing:
        return None, SchemaIssue(spec.kind, len(entries), missing, extra, "missing_columns", unprintable)
    typed = [(number, _complete(spec, _convert(spec, raw))) for number, raw, _ in entries]
    return _merge_zip(spec, typed, counts), SchemaIssue(spec.kind, len(entries), [], extra, "ok", unprintable)


def _merge_zip(spec: KindSpec, typed: list[tuple[int, pd.DataFrame]], counts: dict[str, int]) -> pd.DataFrame:
    """One member kind merged over the exports, by the rule of docs/test-export-format.md."""
    kind = spec.kind
    if kind == "manifest":
        return typed[-1][1].iloc[-1:]
    if kind == "survey_responses":
        return _zip_surveys([frame for _, frame in typed], counts)
    frames = [_normalise(spec, frame, counts) for _, frame in typed]
    if kind in ("ibi", "eda", "motion"):
        return _merge_exports(frames, "ts")
    if kind == "raw_files":
        return pd.concat([frame.assign(zip_no=number) for (number, _), frame in zip(typed, frames)],
                         ignore_index=True)
    if kind == "sensor_windows":
        return _keep_latest(pd.concat(frames, ignore_index=True), "window_start")
    if kind == "moments":
        return _keep_latest(pd.concat(frames, ignore_index=True), "id", "started_at",
                            fallback=("source", "started_at"), counts=counts)
    return _keep_latest(pd.concat(frames, ignore_index=True), "ts").assign(device="phone")


def _zip_surveys(frames: list[pd.DataFrame], counts: dict[str, int]) -> pd.DataFrame:
    """Survey responses over the exports: a later row replaces an earlier one with the same id.

    ref_at is the moment the answer refers to: the moment's start for ALERT and MANUAL, the prompt for RANDOM
    (the planned time when there is no prompt). Rows without ref_at are dropped and counted.
    """
    survey = _survey_triggers(
        _keep_latest(pd.concat(frames, ignore_index=True), "id", fallback=("trigger", "scheduled_at", "prompted_at"),
                     counts=counts),
        counts,
    )
    by_moment = survey["trigger"].isin(["ALERT", "MANUAL"])
    ref = survey["scheduled_at"].where(by_moment, survey["prompted_at"].fillna(survey["scheduled_at"]))
    lost = ref.isna()
    counts["survey_no_time"] += int(lost.sum())
    return survey[~lost].assign(ref_at=ref[~lost]).sort_values("ref_at", kind="stable").reset_index(drop=True)


def _battery(phone: pd.DataFrame | None, watch: pd.DataFrame | None) -> pd.DataFrame:
    """Phone samples and watch samples as one battery frame, sorted by time. Watch charging is level 1."""
    parts = []
    if phone is not None:
        parts.append(phone[BATTERY_COLUMNS])
    if watch is not None:
        parts.append(pd.DataFrame({"ts": watch["ts"], "device": "watch", "level": watch["level"],
                                   "charging": watch["charging"] == 1}))
    if not parts:
        return pd.DataFrame({col: pd.Series(dtype=object) for col in BATTERY_COLUMNS})
    return pd.concat(parts, ignore_index=True).sort_values("ts", kind="stable").reset_index(drop=True)


def _manifest(frame: pd.DataFrame | None) -> dict:
    """The latest export's app version, raw retention and branch flag. No timestamps."""
    if frame is None or frame.empty:
        return {}
    row = frame.iloc[-1]
    version, days = row["app_version"], row["raw_retention_days"]
    return {
        "app_version": None if pd.isna(version) else str(version),
        "raw_retention_days": None if pd.isna(days) else int(days),
        "branch_flag": bool(row["branch_flag"]),
    }


def _keep_latest(
    frame: pd.DataFrame,
    key: str,
    sort_key: str | None = None,
    fallback: tuple[str, ...] | None = None,
    counts: dict[str, int] | None = None,
) -> pd.DataFrame:
    """A repeated key keeps its last row (the later export). Without `fallback`, rows without a key stay as they are.

    With `fallback` (the columns that identify such a row instead), each row without a key is kept once, its last copy,
    so one row exported twice counts once. Every row without a key is counted in counts["empty_id_rows"].
    """
    empty = frame[key].isna().to_numpy()
    keep = ~frame[key].duplicated(keep="last").to_numpy() | empty
    if fallback is not None:
        counts["empty_id_rows"] += int(empty.sum())
        keep[empty] = ~frame[empty].duplicated(list(fallback), keep="last").to_numpy()
    return frame[keep].sort_values(sort_key or key, kind="stable").reset_index(drop=True)


def _merge_exports(frames: list[pd.DataFrame], key: str) -> pd.DataFrame:
    """Overlapping exports: each later file replaces the earlier rows from its own first timestamp onwards."""
    merged = frames[0]
    for frame in frames[1:]:
        if frame.empty:
            continue
        kept = merged[merged[key] < frame[key].min()]
        merged = pd.concat([kept, frame], ignore_index=True) if not kept.empty else frame
    return merged.reset_index(drop=True)


def _build(spec: KindSpec, raw: pd.DataFrame, counts: dict[str, int]) -> pd.DataFrame:
    """Type, complete and normalise the rows of one loose export file."""
    return _normalise(spec, _complete(spec, _convert(spec, raw)), counts)


def _convert(spec: KindSpec, raw: pd.DataFrame) -> pd.DataFrame:
    """Type each loaded column. A non-empty cell that does not parse raises, with the count of such cells only."""
    columns = {}
    for col in raw.columns:
        cells = raw[col]
        kind = column_type(spec, col)
        if kind == "ts":
            parsed = _timestamps(cells)
            values = parsed
        elif kind == "bool":
            parsed = cells.str.strip().str.lower().map(_BOOL_TEXT)
            values = parsed.eq(True)  # empty cells are False
        elif kind == "text":
            parsed = values = cells.str.strip()
        else:
            parsed = values = pd.to_numeric(cells, errors="coerce").astype("float64")
        bad = int((cells.notna() & parsed.isna()).sum())
        if bad:
            raise ReplayInputError(f"{spec.kind}: column {col} has {bad} unreadable non-empty cell(s)")
        columns[col] = values
    return pd.DataFrame(columns)


def _timestamps(cells: pd.Series) -> pd.Series:
    """ISO-8601 cells as UTC nanosecond timestamps. A cell outside pandas' nanosecond range is NaT, so it is counted
    like an unreadable cell instead of raising with its value."""
    parsed = pd.to_datetime(cells, utc=True, format="ISO8601", errors="coerce")
    return parsed.where(parsed.between(*_NS_RANGE)).dt.as_unit("ns")


def _complete(spec: KindSpec, frame: pd.DataFrame) -> pd.DataFrame:
    """Add the optional columns a file does not have, and order the columns."""
    absent = {col: _absent_value(spec, col, frame) for col in spec.optional if col not in frame}
    return frame.assign(**absent)[list(spec.columns)]


def _absent_value(spec: KindSpec, col: str, frame: pd.DataFrame) -> pd.Series | bool | float:
    if col == "answered_at" and spec.kind == "survey":  # no answer column: answered at the prompt when arousal is given
        return frame["prompted_at"].where(frame["arousal"].notna())
    kind = column_type(spec, col)
    if kind == "bool":
        return False
    if kind == "ts":
        return pd.NaT
    return float("nan")


def _normalise(spec: KindSpec, frame: pd.DataFrame, counts: dict[str, int]) -> pd.DataFrame:
    """Drop rows without a time, apply the kind's own vocabulary, and sort by the timestamp column."""
    key = spec.ts_cols[0]
    if spec.kind == "survey":
        counts["survey_no_time"] += int(frame[key].isna().sum())
    frame = frame[frame[key].notna()]
    if spec.kind == "ibi":
        frame = frame.dropna(subset=["ibi_ms", "status"]).astype({"ibi_ms": "int64", "status": "int64"})
    elif spec.kind == "survey":
        frame = _survey_triggers(frame, counts)
        frame = frame.assign(ref_at=frame["prompted_at"])  # legacy surveys: the prompt is the reference
    elif spec.kind == "battery":
        frame = frame.assign(device=frame["device"].str.lower())
    return frame.sort_values(key, kind="stable")


def _survey_triggers(frame: pd.DataFrame, counts: dict[str, int]) -> pd.DataFrame:
    """Export trigger names mapped to ALERT, RANDOM, MANUAL; anything else becomes OTHER and is counted."""
    trigger = frame["trigger"].str.upper().replace(TRIGGER_MAP)
    other = ~trigger.isin(SURVEY_TRIGGERS)
    counts["survey_trigger_other"] += int(other.sum())
    return frame.assign(trigger=trigger.where(~other, "OTHER"))


def _or_empty(frame: pd.DataFrame | None, spec: KindSpec) -> pd.DataFrame:
    """The loaded frame, or an empty frame with the kind's typed columns."""
    if frame is not None:
        return frame
    return _build(spec, _blank_text(spec), _scratch_counts())


def _typed_blank(spec: KindSpec) -> pd.DataFrame:
    """An empty frame of a zip kind with its typed columns, ready for the merge."""
    return _complete(spec, _convert(spec, _blank_text(spec)))


def _blank_text(spec: KindSpec) -> pd.DataFrame:
    return pd.DataFrame({col: pd.Series(dtype=str) for col in spec.columns})


def _scratch_counts() -> dict[str, int]:
    """Counters that the normalisation fills in: trigger vocabulary, survey rows without a time, and survey or moment
    rows without an id (read from every export; the same row in two exports is counted twice)."""
    return {"survey_trigger_other": 0, "survey_no_time": 0, "empty_id_rows": 0}


def _header(path: Path, kind: str) -> list[str]:
    return list(_read_csv(path, kind, nrows=0).columns)


def _read_csv(source: Path | IO[bytes], kind: str, **kwargs) -> pd.DataFrame:
    """Every column read as text. A file that is not CSV is reported without its content."""
    try:
        return pd.read_csv(source, dtype=str, **kwargs)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()
    except (pd.errors.ParserError, UnicodeDecodeError):
        raise ReplayInputError(f"{kind}: file cannot be read as CSV") from None


def _unique(items) -> list[str]:
    return list(dict.fromkeys(items))

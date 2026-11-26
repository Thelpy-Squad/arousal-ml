"""Export file kinds: required and optional columns, aliases, survey and session vocabularies, zip members."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field

import pandas as pd

BOOL_COLUMNS = frozenset({"valid", "charging", "branch_flag"})
TEXT_COLUMNS = frozenset({"device", "trigger", "type"})
SURVEY_TRIGGERS = ("ALERT", "RANDOM", "MANUAL")
TRIGGER_MAP = {"WATCH": "ALERT", "SCHEDULED": "RANDOM", "SELF_TRIGGERED": "MANUAL"}
SESSION_TYPES = ("rest", "exercise", "stress", "other")
WINDOW_COLUMNS = ("window_start", "rmssd", "mean_hr", "eda_level", "motion", "valid")
# A header cell that may be shown in a report: a plain identifier. Anything else counts as unprintable.
_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,40}")


class ReplayInputError(ValueError):
    """An input cannot be used. The message names the kind, column and counts, never a cell value."""


@dataclass(frozen=True)
class KindSpec:
    """Columns of one export kind. `aliases` maps other header names onto canonical ones; `text` lists text columns."""

    kind: str
    required: tuple[str, ...]
    optional: tuple[str, ...] = ()
    aliases: Mapping[str, str] = field(default_factory=dict)
    ts_cols: tuple[str, ...] = ("ts",)
    extended: bool = False
    text: tuple[str, ...] = ()

    @property
    def columns(self) -> tuple[str, ...]:
        """The canonical columns the loader keeps, in frame order."""
        return self.required + self.optional


@dataclass
class SchemaIssue:
    """Header check result for one kind. Status is ok, missing_columns or absent. `extra` lists only the printable
    extra names; `extra_unprintable` counts the others (data cells read as names, or names that are not identifiers)."""

    kind: str
    file_count: int
    missing: list[str]
    extra: list[str]
    status: str
    extra_unprintable: int = 0


KINDS: dict[str, KindSpec] = {
    "windows": KindSpec("windows", WINDOW_COLUMNS, ts_cols=("window_start",)),
    "ibi": KindSpec("ibi", ("ts", "ibi_ms", "status")),
    "eda": KindSpec("eda", ("ts", "value")),
    "motion": KindSpec("motion", ("ts", "variance")),
    # PENDING docs/test-export-format.md: the extended kinds below are assumptions until that doc exists.
    # Edit this table only; the adapter lives here.
    "hr": KindSpec("hr", ("ts", "bpm"), ("status",), {"hr": "bpm"}, extended=True),
    "acc": KindSpec("acc", ("ts", "x", "y", "z"), extended=True),
    "gyro": KindSpec("gyro", ("ts", "x", "y", "z"), extended=True),
    "ppg": KindSpec("ppg", ("ts", "value"), ("status",), {"green": "value"}, extended=True),
    "pressure": KindSpec("pressure", ("ts", "value"), aliases={"hpa": "value"}, extended=True),
    "light": KindSpec("light", ("ts", "value"), aliases={"lux": "value"}, extended=True),
    "steps": KindSpec("steps", ("ts", "steps"), aliases={"count": "steps"}, extended=True),
    "battery": KindSpec("battery", ("ts", "device", "level"), ("charging",),
                        {"pct": "level", "level_pct": "level"}, extended=True),
    "survey": KindSpec("survey", ("prompted_at", "trigger", "arousal", "valence"), ("answered_at",),
                       {"ts": "prompted_at", "source": "trigger"}, ts_cols=("prompted_at", "answered_at"),
                       extended=True),
}

# Our own session log (sessions.csv in a person folder); extra columns are never loaded.
SESSION_SPEC = KindSpec("sessions", ("start", "end", "type"), ts_cols=("start", "end"))

# Members of a zip export (docs/test-export-format.md). The member name without ".csv" is the schema issue kind.
ZIP_KINDS: dict[str, KindSpec] = {
    "manifest": KindSpec("manifest", ("app_version", "branch_flag", "raw_retention_days"), ts_cols=(),
                         text=("app_version",)),
    "sensor_windows": KindSpec("sensor_windows", WINDOW_COLUMNS, ts_cols=("window_start",)),
    "ibi": KINDS["ibi"],
    "eda": KINDS["eda"],
    "motion": KINDS["motion"],
    "moments": KindSpec("moments", ("id", "started_at", "source", "status"), ("detector_version",),
                        ts_cols=("started_at",), text=("id", "source", "status", "detector_version")),
    "survey_responses": KindSpec("survey_responses", ("id", "trigger", "arousal", "valence"),
                                 ("moment_id", "scheduled_at", "prompted_at", "answered_at", "updated_at"),
                                 ts_cols=("scheduled_at", "prompted_at", "answered_at", "updated_at"),
                                 text=("id", "moment_id")),
    "phone_battery": KindSpec("phone_battery", ("ts", "level"), ("charging",)),
    "raw_files": KindSpec("raw_files", ("file_id", "window_start", "path"), ts_cols=("window_start",),
                          text=("file_id", "path")),
}


def check_header(spec: KindSpec, header: list[str]) -> dict:
    """Compare a file header with its kind: missing required columns, extra columns (never loaded), aliases in use.

    A header with no required column but with a number or a timestamp in it has no names at all: the first data row
    was read as the header. Then the required columns are missing and no header cell is listed.
    """
    renamed = {alias: canon for alias, canon in spec.aliases.items() if alias in header and canon not in header}
    available = {renamed.get(col, col) for col in header}
    known = set(spec.columns)
    unknown = [col for col in header if col not in known and col not in renamed]
    if not any(col in available for col in spec.required) and any(_numeric_or_time(col) for col in header):
        return {"kind": spec.kind, "missing": list(spec.required), "extra": [], "extra_unprintable": len(unknown),
                "renamed": {}}
    extra = [col for col in unknown if _showable(col)]
    return {
        "kind": spec.kind,
        "missing": [col for col in spec.required if col not in available],
        "extra": extra,
        "extra_unprintable": len(unknown) - len(extra),
        "renamed": renamed,
    }


def _showable(cell: str) -> bool:
    """A header cell that may be shown: an identifier that is neither a number nor a timestamp."""
    return _NAME.fullmatch(cell) is not None and not _numeric_or_time(cell)


def _numeric_or_time(cell: str) -> bool:
    """Whether a cell parses as a number or as an ISO-8601 timestamp."""
    try:
        float(cell)
        return True
    except ValueError:
        pass
    try:
        return not pd.isna(pd.to_datetime(cell, utc=True, format="ISO8601", errors="coerce"))
    except (ValueError, OverflowError):  # a time outside pandas' range: hidden as if it were one
        return True


def validate_header(kind: str, header: list[str]) -> dict:
    """check_header for a loose-file kind."""
    return check_header(KINDS[kind], header)


def column_type(spec: KindSpec, col: str) -> str:
    """How a loaded column is parsed: ts, bool, text or num."""
    if col in spec.ts_cols:
        return "ts"
    if col in BOOL_COLUMNS:
        return "bool"
    if col in TEXT_COLUMNS or col in spec.text:
        return "text"
    return "num"

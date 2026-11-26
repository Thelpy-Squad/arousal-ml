"""Raw watch samples of the zip exports: one gzip CSV per watch minute, read only for the time range asked for.

Rows are `stream,ts,v0..v15` with `ts` in epoch ms. A file holds the samples that arrived during its minute, so some
samples fall before the file's window_start. STREAMS names the value columns of each stream (v0 is the first).
Values are float64, NaN where a cell is empty. Files listed in several exports are read from the newest export
that holds them; a file no export holds is counted as missing.
"""

from __future__ import annotations

import gzip
import zipfile
import zlib
from collections.abc import Iterable, Sequence
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import pandas as pd

from replay.schema import ReplayInputError

STREAMS: dict[str, tuple[str, ...]] = {
    "acc": ("x", "y", "z"),
    "gyr": ("x", "y", "z"),
    "grav": ("x", "y", "z"),
    "acc_s": ("x", "y", "z"),
    "prs": ("hpa",),
    "lux": ("lux",),
    "stp": ("steps",),
    "hra": ("bpm", "accuracy"),
    "ppgr": tuple(f"v{i}" for i in range(16)),
    "hr": ("bpm", "status"),
    "ibi": ("ibi_ms", "status"),
    "eda": ("value", "status"),
    "ppg": ("green", "status"),
    "bat": ("level", "charging"),
}
DEFAULT_MARGIN_S = 300.0
SCAN_CHUNK_FILES = 500
WINDOW_NS = 60 * 1_000_000_000
NS_PER_SECOND = 1_000_000_000
_EPOCH_MS_LIMIT = 9_000_000_000_000  # about 2255: every value inside it converts to nanoseconds without overflow


class _Unreadable(Exception):
    """A raw file that is not a gzip CSV with the stream and ts columns. It is counted, never shown."""


def open_zip(path: Path) -> zipfile.ZipFile:
    """An export zip opened for reading. A file that is not a zip raises ReplayInputError without its name."""
    try:
        return zipfile.ZipFile(path)
    except (OSError, zipfile.BadZipFile):
        raise ReplayInputError("export zip cannot be read as a zip file") from None


class RawStore:
    """The raw files of one person. Only the files of a requested range or a scan are read."""

    def __init__(self, zips: Sequence[Path], index: pd.DataFrame) -> None:
        """`index` has one row per listing: file_id, window_start (UTC), zip_no (position in `zips`) and path."""
        self._zips = list(zips)
        self._listings: dict[str, list[tuple[int, str]]] = {}
        starts: dict[str, int] = {}
        ordered = index.sort_values("zip_no", kind="stable")
        for file_id, start, zip_no, path in zip(ordered["file_id"], ordered["window_start"], ordered["zip_no"],
                                                ordered["path"]):
            self._listings.setdefault(file_id, []).append((int(zip_no), str(path)))
            starts.setdefault(file_id, _ns(start))
        self._ids: list[str] = sorted(starts, key=starts.__getitem__)
        self._starts = np.array([starts[file_id] for file_id in self._ids], dtype=np.int64)
        self._missing: set[str] = set()
        self._other: dict[str, int] = {}

    @property
    def file_count(self) -> int:
        """Distinct raw files listed by the exports."""
        return len(self._ids)

    @property
    def counts(self) -> dict[str, int]:
        """Files found missing and rows of unknown streams, over every read so far (each file counted once)."""
        return {"raw_files_missing": len(self._missing), "raw_stream_other": sum(self._other.values())}

    def span(self) -> tuple[pd.Timestamp, pd.Timestamp] | None:
        """First and last window_start of the files, or None without files."""
        if not self._ids:
            return None
        return _stamp(self._starts[0]), _stamp(self._starts[-1])

    def minutes(self) -> np.ndarray:
        """Window start (epoch ns, sorted) of every listed file that no export has marked missing (see check_listing)."""
        return np.array([start for file_id, start in zip(self._ids, self._starts.tolist())
                         if file_id not in self._missing], dtype=np.int64)

    def check_listing(self) -> None:
        """Marks the listed files that no export holds, from the zip listings alone (no member is read)."""
        names: dict[int, set[str]] = {}
        for file_id in self._ids:
            found = False
            for zip_no, path in reversed(self._listings[file_id]):
                if zip_no not in names:
                    with open_zip(self._zips[zip_no]) as archive:
                        names[zip_no] = set(archive.namelist())
                found = path in names[zip_no]
                if found:
                    break
            if not found:
                self._missing.add(file_id)

    def load(self, streams: Iterable[str], start: pd.Timestamp, end: pd.Timestamp,
             margin_s: float = DEFAULT_MARGIN_S) -> dict[str, pd.DataFrame]:
        """Per stream, the samples with start <= ts < end, from the files whose window_start is in
        [start - 60 s, end + margin_s)."""
        names = _known(streams)
        lo, hi = _utc(start), _utc(end)
        ids = self._between(lo.value - WINDOW_NS, hi.value + round(margin_s * NS_PER_SECOND))
        pieces = self._read(ids, names)
        out: dict[str, pd.DataFrame] = {}
        for name in names:
            frame = _finish(pieces[name], STREAMS[name])
            out[name] = frame[(frame["ts"] >= lo) & (frame["ts"] < hi)].reset_index(drop=True)
        return out

    def scan(self, stream: str, chunk_files: int = SCAN_CHUNK_FILES) -> pd.DataFrame:
        """Every sample of one stream in the recording, read chunk_files files at a time, sorted by ts."""
        if chunk_files < 1:
            raise ValueError("chunk_files must be at least 1")
        (name,) = _known([stream])
        pieces: list[pd.DataFrame] = []
        for first in range(0, len(self._ids), chunk_files):
            pieces += self._read(self._ids[first:first + chunk_files], (name,))[name]
        return _finish(pieces, STREAMS[name])

    def _between(self, lo: int, hi: int) -> list[str]:
        """File ids with window_start in [lo, hi) in epoch ns."""
        first = int(np.searchsorted(self._starts, lo, side="left"))
        last = int(np.searchsorted(self._starts, hi, side="left"))
        return self._ids[first:last]

    def _read(self, file_ids: Sequence[str], names: tuple[str, ...]) -> dict[str, list[pd.DataFrame]]:
        """The rows of the given streams from each listed file. Missing files and unknown rows are counted."""
        pieces: dict[str, list[pd.DataFrame]] = {name: [] for name in names}
        unreadable = 0
        with ExitStack() as stack:
            archives: dict[int, tuple[zipfile.ZipFile, set[str]]] = {}
            for file_id in file_ids:
                found = self._locate(file_id, stack, archives)
                if found is None:
                    self._missing.add(file_id)
                    continue
                archive, path = found
                try:
                    frames, other = _file_rows(archive, path, names)
                except _Unreadable:
                    unreadable += 1
                    continue
                self._other[file_id] = other
                for name, frame in frames.items():
                    if len(frame):
                        pieces[name].append(frame)
        if unreadable:
            raise ReplayInputError(f"raw: {unreadable} file(s) cannot be read as gzip CSV")
        return pieces

    def _locate(self, file_id: str, stack: ExitStack,
                archives: dict[int, tuple[zipfile.ZipFile, set[str]]]) -> tuple[zipfile.ZipFile, str] | None:
        """The newest export that holds the file, with the member path; None when no export holds it."""
        for zip_no, path in reversed(self._listings[file_id]):
            if zip_no not in archives:
                archive = stack.enter_context(open_zip(self._zips[zip_no]))
                archives[zip_no] = (archive, set(archive.namelist()))
            archive, members = archives[zip_no]
            if path in members:
                return archive, path
        return None


def _known(streams: Iterable[str]) -> tuple[str, ...]:
    """The requested stream names, without repeats. An unknown name is a caller error."""
    names = tuple(dict.fromkeys(streams))
    unknown = [name for name in names if name not in STREAMS]
    if unknown:
        raise ValueError(f"unknown raw stream(s): {', '.join(unknown)}")
    return names


def _file_rows(archive: zipfile.ZipFile, path: str,
               names: tuple[str, ...]) -> tuple[dict[str, pd.DataFrame], int]:
    """The rows of the requested streams in one file, and the number of rows of unknown streams."""
    wanted = {"stream", "ts"} | {f"v{i}" for name in names for i in range(len(STREAMS[name]))}
    try:
        with archive.open(path) as raw, gzip.open(raw, "rt", encoding="utf-8", newline="") as text:
            frame = pd.read_csv(text, dtype=str, usecols=lambda col: col in wanted)
    except pd.errors.EmptyDataError:
        return {}, 0
    except (OSError, EOFError, zlib.error, UnicodeDecodeError, pd.errors.ParserError):
        raise _Unreadable from None
    if not {"stream", "ts"} <= set(frame.columns):
        raise _Unreadable
    frame = frame.reindex(columns=sorted(wanted))
    stream = frame["stream"]
    other = int((stream.notna() & ~stream.isin(list(STREAMS))).sum())
    out: dict[str, pd.DataFrame] = {}
    for name in names:
        rows = frame[stream == name]
        values = {col: _numbers(rows[f"v{i}"], name, col) for i, col in enumerate(STREAMS[name])}
        out[name] = pd.DataFrame({"ts": _epoch_ms(rows["ts"], name), **values})
    return out, other


def _epoch_ms(cells: pd.Series, stream: str) -> pd.DatetimeIndex:
    """Epoch ms cells as UTC timestamps. Every row needs a time, within pandas' nanosecond range (about 1677 to 2262)."""
    values = pd.to_numeric(cells, errors="coerce").to_numpy(dtype=float)
    bad = int(np.isnan(values).sum())
    if bad:
        raise ReplayInputError(f"raw {stream}: column ts has {bad} unparseable cell(s)")
    far = int((np.abs(values) > _EPOCH_MS_LIMIT).sum())
    if far:
        raise ReplayInputError(f"raw {stream}: column ts has {far} cell(s) outside the supported time range")
    return pd.DatetimeIndex(pd.to_datetime(values.astype("int64"), unit="ms", utc=True)).as_unit("ns")


def _numbers(cells: pd.Series, stream: str, col: str) -> np.ndarray:
    """Numeric cells as float64. A non-empty cell that does not parse raises, with the count only."""
    values = pd.to_numeric(cells, errors="coerce")
    bad = int((cells.notna() & values.isna()).sum())
    if bad:
        raise ReplayInputError(f"raw {stream}: column {col} has {bad} unparseable non-empty cell(s)")
    return values.to_numpy(dtype=float)


def _finish(pieces: list[pd.DataFrame], names: tuple[str, ...]) -> pd.DataFrame:
    """One stream's pieces as one frame: sorted by ts (stable), exact duplicate rows dropped."""
    if not pieces:
        return _empty(names)
    frame = pd.concat(pieces, ignore_index=True)
    return frame.sort_values("ts", kind="stable").drop_duplicates().reset_index(drop=True)


def _empty(names: tuple[str, ...]) -> pd.DataFrame:
    """An empty frame with the ts column and the stream's value columns."""
    values = {col: np.array([], dtype=float) for col in names}
    return pd.DataFrame({"ts": pd.DatetimeIndex([], tz="UTC").as_unit("ns"), **values})


def _utc(value) -> pd.Timestamp:
    """A timestamp in UTC; a naive one is taken as UTC."""
    stamp = pd.Timestamp(value)
    return stamp.tz_localize("UTC") if stamp.tz is None else stamp.tz_convert("UTC")


def _ns(value) -> int:
    """UTC epoch nanoseconds of a timestamp."""
    return _utc(value).value


def _stamp(ns: np.int64) -> pd.Timestamp:
    """A UTC timestamp from epoch nanoseconds."""
    return pd.Timestamp(int(ns), unit="ns", tz="UTC")

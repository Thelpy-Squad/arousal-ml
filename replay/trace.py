"""Per-step trace of one watch recording: what each model scores, and what the default filter chain makes of it.

The input is a folder of loose watch minute files (`*.csv.gz`, docs/test-export-format.md, raw/*.csv.gz). A file's minute
is taken from its rows: the median sample time, floored to the minute. For every 30 s step t from --from to --to (both
inclusive, on the replay's step grid), the model's inputs are the app-full features of the 150 s window [t - 150 s, t).
They are causal: raw_features.app_full_table reads through a RawStore over the folder. Baseline inputs (*_pdev) stay NaN,
so the model imputes them as the replay does. model_spec.logits and the sigmoid give prob; fires is prob >= the model's
threshold. A step is worn when a raw minute started in the 90 s before it, as in stream.build_stream. An unworn step has
no prob and never fires (LogRegDetector does the same), and the summary shares leave it out. motion is the value the
activity mute reads (stream._raw_motion); active is motion above the mute threshold. The filters are filters.py's, in the
order of the default variant: activity mute, persistence, then cooldown on the alerts.

This module computes and returns only. The command line (replay/cli.py, subcommand `trace`) writes the CSV and prints the
summary lines. The CSV has TRACE_COLUMNS, one row per step and model: fires, active and alert are 0/1, and prob is empty
on an unworn step. Steps before --from are not scored, so the mute, persistence and cooldown start cold at --from.

    uv run python -m replay trace --raw-dir DIR --model M.json [--model M2.json] --out trace.csv
        [--from "2026-11-26 18:41"] [--to "2026-11-26 19:10"] [--ppg-source ppg]
"""

from __future__ import annotations

import gzip
import zlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from replay.config import ReplayConfig, ReplayConfigError
from replay.detectors import sigmoid
from replay.filters import ActivityMute, Cooldown, Persistence, events_from_fire
from replay.model_spec import PDEV_SUFFIX, ModelSpec, logits, unit_notes
from replay.raw_features import app_full_table, known_names
from replay.rawstore import RawStore
from replay.schema import ReplayInputError
from replay.stream import RAW_LOOKBACK_NS, STEP_NS, WARSAW, _present, _raw_motion, to_ns

MINUTE_NS = 60 * 1_000_000_000
MINUTE_FILES = "*.csv.gz"
TRACE_COLUMNS = ("t_local", "model", "prob", "fires", "motion", "active", "alert", "n_inputs_missing")
TOP_MISSING = 5


class _Folder:
    """The minute files of one folder, opened by name as RawStore opens the members of a zip export."""

    def __init__(self, root: Path) -> None:
        self.root = root

    def open(self, name: str):
        return (self.root / name).open("rb")


class LooseRawStore(RawStore):
    """RawStore over loose minute files. Rows are read, selected and cleaned as for a zip export; a file's window_start
    is its minute, taken from its rows (see _minute_index)."""

    def __init__(self, folder: Path) -> None:
        names, minutes = _minute_index(folder)
        index = pd.DataFrame({
            "file_id": names,
            "window_start": pd.to_datetime(minutes, unit="ns", utc=True),
            "zip_no": 0,
            "path": names,
        })
        super().__init__([], index)
        self._folder = _Folder(folder)

    def _locate(self, file_id: str, stack, archives) -> tuple[_Folder, str]:
        """The folder and the file name. A loose file is its own member, so no export holds it or misses it."""
        return self._folder, file_id


def _minute_index(folder: Path) -> tuple[list[str], list[int]]:
    """File names and their minutes (epoch ns, UTC), sorted by name. The minute is the median sample time floored to
    the minute: samples arrive during their minute, so the median lies in it. Files without rows are skipped."""
    names: list[str] = []
    minutes: list[int] = []
    unreadable = 0
    for path in sorted(folder.glob(MINUTE_FILES)):
        try:
            with gzip.open(path, "rt", encoding="utf-8", newline="") as text:
                ts = pd.read_csv(text, dtype=str, usecols=["ts"])["ts"]
        except pd.errors.EmptyDataError:
            continue
        except (OSError, EOFError, zlib.error, UnicodeDecodeError, ValueError):
            unreadable += 1
            continue
        ms = pd.to_numeric(ts, errors="coerce").dropna()
        if ms.empty:
            continue
        names.append(path.name)
        minutes.append(int(np.floor(ms.median() / 60_000)) * MINUTE_NS)
    if unreadable:
        raise ReplayInputError(f"raw: {unreadable} file(s) cannot be read as gzip CSV")
    if not names:
        raise ReplayInputError("raw: no minute file (*.csv.gz) with rows in the raw folder")
    return names, minutes


def step_grid(start: pd.Timestamp, end: pd.Timestamp) -> np.ndarray:
    """Epoch ns of every step of the replay's 30 s grid from start to end, both inclusive (empty when there is none)."""
    first = -(-start.value // STEP_NS) * STEP_NS
    last = end.value // STEP_NS * STEP_NS
    return np.arange(first, last + 1, STEP_NS, dtype=np.int64)


def local_time(text: str) -> pd.Timestamp:
    """A Europe/Warsaw time. A naive text is taken as Warsaw local time; ValueError when the text is not a time."""
    stamp = pd.Timestamp(text)
    return stamp.tz_localize(WARSAW) if stamp.tz is None else stamp.tz_convert(WARSAW)


@dataclass
class ModelRun:
    """One model's trace. rows holds one row per step: the step time t (UTC), worn, and TRACE_COLUMNS. ranked_missing
    lists the non-baseline inputs with the share of worn steps where each is missing, most often first. baseline_inputs
    counts the *_pdev inputs, which the model imputes on every step. notes are the unit notes against the raw settings."""

    spec: ModelSpec
    rows: pd.DataFrame
    ranked_missing: list[tuple[str, float]]
    baseline_inputs: int
    notes: list[str]


def run_trace(folder: Path, models: list[ModelSpec], cfg: ReplayConfig, start: pd.Timestamp | None = None,
              end: pd.Timestamp | None = None) -> list[ModelRun]:
    """One ModelRun per model over the steps from start to end, both inclusive. Without them the range is the span of
    the files: the first minute's start to the last minute's end."""
    names = [spec.name for spec in models]
    repeated = sorted({name for name in names if names.count(name) > 1})
    if repeated:
        raise ReplayConfigError(f"model name(s) used twice: {', '.join(repeated)}")
    store = LooseRawStore(folder)
    first, last = store.span()
    grid = step_grid(first if start is None else start,
                     last + pd.Timedelta(minutes=1) if end is None else end)
    if grid.size == 0:
        raise ReplayInputError("no 30 s step between the start and the end")
    known = known_names(cfg.raw)
    base = sorted({f for spec in models for f in spec.base_features})
    unknown = [f for f in base if f not in known]
    if unknown:
        raise ReplayConfigError(f"model input(s) are not raw features (replay/raw_features.py): {', '.join(unknown)}")
    grid_index = pd.DatetimeIndex(pd.to_datetime(grid, unit="ns", utc=True), name="t")
    features = app_full_table(store, grid_index, base, cfg.raw)
    worn = _present(store.minutes(), grid, RAW_LOOKBACK_NS)
    motion = _raw_motion(store, grid, cfg.windows.motion_percentile)
    stream = pd.DataFrame({"motion": motion}, index=grid_index)
    return [_run_model(spec, features, stream, worn, grid, cfg) for spec in models]


def _run_model(spec: ModelSpec, features: pd.DataFrame, stream: pd.DataFrame, worn: np.ndarray, grid: np.ndarray,
               cfg: ReplayConfig) -> ModelRun:
    """The rows of one model: score, fires, motion, the default filter chain and the alerts."""
    X = features.reindex(columns=spec.input_features)  # baseline inputs are absent: NaN, imputed by the model
    missing = X.isna()
    prob = np.where(worn, sigmoid(logits(spec, X)), np.nan)
    fires = prob >= spec.threshold  # NaN (unworn) compares False: an unworn step never fires
    steps = pd.DataFrame({"score": prob, "fire": fires}, index=stream.index)
    for step_filter in (ActivityMute(cfg.mute), Persistence(cfg.persistence)):
        steps = step_filter.apply(steps, stream)
    kept = Cooldown(cfg.cooldown).apply(events_from_fire(steps))
    alert = np.isin(grid, to_ns(kept["t"])) if len(kept) else np.zeros(len(grid), dtype=bool)
    motion = stream["motion"].to_numpy(dtype=float)
    active = motion > cfg.mute.motion_threshold  # NaN is not active, as in the activity mute
    base = [f for f in spec.input_features if not f.endswith(PDEV_SUFFIX)]
    ranked = sorted(zip(base, missing.loc[worn, base].mean().tolist()), key=lambda item: item[1], reverse=True)
    rows = pd.DataFrame({
        "t": stream.index,
        "t_local": stream.index.tz_convert(WARSAW).strftime("%Y-%m-%d %H:%M:%S"),
        "model": spec.name,
        "worn": worn,
        "prob": np.round(prob, 6),
        "fires": fires.astype(int),
        "motion": np.round(motion, 4),
        "active": active.astype(int),
        "alert": alert.astype(int),
        "n_inputs_missing": missing.sum(axis=1).to_numpy(),
    })
    return ModelRun(
        spec=spec,
        rows=rows,
        ranked_missing=ranked if worn.any() else [],
        baseline_inputs=len(spec.input_features) - len(base),
        notes=unit_notes(spec, cfg.raw),
    )


def trace_frame(runs: list[ModelRun]) -> pd.DataFrame:
    """The per-step rows of all models, with TRACE_COLUMNS only, in model order."""
    return pd.concat([run.rows for run in runs], ignore_index=True)[list(TRACE_COLUMNS)]


def _share(fires: np.ndarray, mask: np.ndarray) -> str:
    """The share of fires among the masked steps, with their count; n/a without steps."""
    count = int(mask.sum())
    if count == 0:
        return f"n/a ({count} steps)"
    return f"{100 * fires[mask].mean():.1f}% ({count} steps)"


def summary_lines(run: ModelRun) -> list[str]:
    """The summary of one model: counts and percentages, never a sample value. Percentiles and shares use the worn steps
    only; the unworn ones are counted, not scored."""
    rows = run.rows
    worn = rows["worn"].to_numpy(dtype=bool)
    scored = int(worn.sum())
    prob = rows["prob"].to_numpy(dtype=float)[worn]
    fires = rows["fires"].to_numpy(dtype=bool)[worn]
    active = rows["active"].to_numpy(dtype=bool)[worn]
    imputed = rows["n_inputs_missing"].to_numpy()[worn]
    if scored:
        p10, p50, p90 = np.percentile(prob, [10, 50, 90])
        spread = f"prob p10 {p10:.3f}  median {p50:.3f}  p90 {p90:.3f}"
        mean_imputed = f"{imputed.mean():.2f}"
    else:
        spread = "prob: no worn step"
        mean_imputed = "n/a"
    top = [f"{name} {100 * share:.0f}%" for name, share in run.ranked_missing[:TOP_MISSING] if share > 0]
    lines = [
        f"model {run.spec.name} (threshold {run.spec.threshold:g})",
        f"  steps scored: {scored}",
        f"  unworn steps skipped: {len(worn) - scored} (no probability, left out of the shares)",
        f"  {spread}",
        f"  fires: overall {_share(fires, np.ones(scored, dtype=bool))}  active {_share(fires, active)}"
        f"  calm {_share(fires, ~active)}",
        f"  alerts after filters: {int(rows['alert'].sum())}",
        f"  inputs imputed per step: {mean_imputed} of {len(run.spec.input_features)}"
        f" (baseline inputs imputed: {run.baseline_inputs} on every step)",
        f"  most often missing (not baseline): {', '.join(top) if top else 'none'}",
    ]
    lines += [f"  note: {note}" for note in run.notes]
    return lines

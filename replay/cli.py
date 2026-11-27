"""Command line of the replay: `run`, `check`, `config` and `trace`. The only module that prints.

Output is fixed status lines (counts and output paths) on stdout, and `error: <message>` on stderr. Messages name
file kinds, columns and counts, never person folders, timestamps or cell values.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from dataclasses import replace
from pathlib import Path

import pandas as pd

from replay import lite_check, ppg_scan, privacy, trace
from replay.app_rule import compute_windows
from replay.config import RawCfg, ReplayConfig, ReplayConfigError
from replay.detectors import Detector
from replay.loader import Recording, ReplayInputError, find_person_folders, load_recording
from replay.model_spec import ModelSpec, load_model, unit_notes
from replay.personal import PersonalizedDetector
from replay.report import build_report, write_report
from replay.schema import KINDS
from replay.scoring import PersonInput, score_all
from replay.stream import build_stream, pipeline_params
from replay.variants import build_variants

PACKAGE_DOCS = Path(__file__).resolve().parent.parent / "docs"
DEFAULT_OUT = Path("reports/replay")


def run_replay(input_dir: Path, model_paths: list[Path], cfg: ReplayConfig) -> tuple[dict, dict]:
    """Replays every person folder under input_dir. Returns the pooled raw counts and the report metadata."""
    models = _load_models(model_paths)
    try:
        variants = build_variants(cfg, models)
    except ValueError as exc:  # unknown model names and the like: the message names settings only
        raise ReplayConfigError(str(exc)) from None
    persons = [_replay_person(folder, variants, cfg) for folder in _person_folders(input_dir)]
    raw = score_all(persons, [variant.name for variant in variants], cfg)
    meta = {
        "n_persons": len(persons),
        "n_days": raw["n_days"],
        "schema": _schema([person.rec for person in persons]),
        "config": cfg.to_dict(),
        "models": list(models),
        "variants": [variant.name for variant in variants],
        "surveys": raw["surveys"],
        "pending": _pending(models, cfg.raw),
    }
    return raw, meta


def main(argv: list[str] | None = None) -> int:
    """Runs one subcommand. Returns 0 on success, 2 when the input or the settings cannot be used.

    Only the messages of ReplayInputError and ReplayConfigError are shown: they name kinds, columns, counts and
    settings. Any other failure may quote a cell value (pandas does), so only its type is shown.
    """
    args = _parser().parse_args(argv)
    try:
        if args.command == "config":
            print(json.dumps(ReplayConfig().to_dict(), indent=2))
            return 0
        if args.command == "check":
            return _check(args.input, args.battery)
        if args.command == "trace":
            return _trace(args)
        return _run(args)
    except (ReplayInputError, ReplayConfigError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:  # any other failure: its details may hold data, so only the type is printed
        print(f"error: {type(exc).__name__} (details withheld: they may contain data)", file=sys.stderr)
        return 2


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m replay", description="Replay the app rule and our models.")
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="replay every person folder and write the report")
    run.add_argument("--input", type=Path, required=True, help="folder with one sub-folder per person")
    run.add_argument("--model", type=Path, nargs="+", action="extend", default=[], metavar="PATH",
                     help="model JSON file(s)")
    run.add_argument("--config", type=Path, help="config JSON (a partial file is fine); defaults if omitted")
    run.add_argument("--out", type=Path, default=DEFAULT_OUT, help="output folder (default reports/replay)")
    check = commands.add_parser("check", help="schema check and row counts only")
    check.add_argument("--input", type=Path, required=True, help="folder with one sub-folder per person")
    check.add_argument("--battery", action="store_true",
                       help="also read every raw file (slow): unknown raw stream rows and watch battery rows")
    commands.add_parser("config", help="print the default config as JSON")
    tracer = commands.add_parser("trace", help="per-step trace of one watch recording: scores, worn steps, alerts")
    tracer.add_argument("--raw-dir", type=Path, required=True, help="folder of loose watch minute files (*.csv.gz)")
    tracer.add_argument("--model", type=Path, required=True, action="append", metavar="PATH",
                        help="model JSON file (repeat for more)")
    tracer.add_argument("--out", type=Path, required=True, help="CSV with one row per step and model")
    tracer.add_argument("--from", dest="start", type=_local_time, metavar="TIME",
                        help='first step, Europe/Warsaw local, e.g. "2026-11-26 18:41"')
    tracer.add_argument("--to", dest="end", type=_local_time, metavar="TIME",
                        help="last step, inclusive, Europe/Warsaw local")
    tracer.add_argument("--ppg-source", default="ppg", help='raw PPG stream: "ppg" (SDK green) or "ppgr:v<k>"')
    return parser


def _run(args: argparse.Namespace) -> int:
    cfg = ReplayConfig.load(args.config) if args.config is not None else ReplayConfig()
    raw, meta = run_replay(args.input, args.model, cfg)
    json_path, md_path = write_report(build_report(raw, meta), args.out)
    print(f"persons: {meta['n_persons']}")
    print(f"variants: {len(meta['variants'])}")
    print(f"json: {json_path}")
    print(f"markdown: {md_path}")
    return 0


def _check(input_dir: Path, battery: bool) -> int:
    """Per kind: status counts over persons, total rows (k-suppressed), missing and extra column names. With
    battery, every raw file is read too: the unknown-stream rows and the watch battery rows."""
    recs = [load_recording(folder) for folder in _person_folders(input_dir)]
    print(f"persons: {len(recs)}")
    for kind, row in _schema(recs).items():
        rows = sum(rec.counts.get(kind, 0) for rec in recs)
        status = ", ".join(f"{name} {count}" for name, count in row["status"].items())
        print(f"{kind}: {status}; rows {privacy.count_k(rows)}; "
              f"missing {_names(row['missing'])}; extra {_names(row['extra'])}; "
              f"extra_unprintable {row['extra_unprintable']}")
    raw_recs = [rec for rec in recs if rec.raw is not None]
    if raw_recs:
        missing = sum(rec.counts.get("raw_files_missing", 0) for rec in raw_recs)
        print(f"raw files missing {privacy.count_k(missing)}")
    if battery and raw_recs:
        watch = sum(int((rec.battery()["device"] == "watch").sum()) for rec in raw_recs)
        other = sum(rec.raw.counts["raw_stream_other"] for rec in raw_recs)
        print(f"rows of unknown raw streams {privacy.count_k(other)}; watch battery rows {privacy.count_k(watch)}")
    return 0


def _trace(args: argparse.Namespace) -> int:
    """One watch recording's per-step trace: the CSV at --out, then each model's summary (replay/trace.py)."""
    cfg = ReplayConfig()
    cfg = replace(cfg, raw=replace(cfg.raw, ppg_source=args.ppg_source))
    models = list(_load_models(args.model).values())
    runs = trace.run_trace(args.raw_dir, models, cfg, args.start, args.end)
    trace.trace_frame(runs).to_csv(args.out, index=False)
    for run in runs:
        for line in trace.summary_lines(run):
            print(line)
    return 0


def _local_time(text: str) -> pd.Timestamp:
    """An argparse type: a Europe/Warsaw time. The message names the expected form, never the text given."""
    try:
        return trace.local_time(text)
    except ValueError:
        raise argparse.ArgumentTypeError('expected a local time such as "2026-11-26 18:41"') from None


def _replay_person(folder: Path, variants: list[Detector], cfg: ReplayConfig) -> PersonInput:
    """One person's events per variant, their personal fit times, and the two window sets for the parity check."""
    rec = load_recording(folder)
    stream = build_stream(rec, cfg)
    recomputed = None if rec.ibi.empty else compute_windows(rec.ibi, rec.eda, rec.motion, pipeline_params(cfg))
    events: dict[str, pd.DataFrame] = {}
    fit_times: dict[str, pd.Timestamp | None] = {}
    for variant in variants:
        events[variant.name] = variant.events(rec, stream)
        personal = _personal_of(variant)
        if personal is not None:
            fit_times[variant.name] = personal.fit_time.get(rec.person)
    lite = None if rec.raw is None else lite_check.lite_source_pairs(rec, stream.index, cfg)
    scan = None if rec.raw is None else ppg_scan.ppg_channel_pairs(rec, stream.index, cfg)
    return PersonInput(rec, stream, events, fit_times, rec.windows, recomputed, lite, scan)


def _personal_of(detector: object) -> PersonalizedDetector | None:
    """The personalised detector in a variant's chain (the filters wrap it), or None."""
    node = detector
    while node is not None:
        if isinstance(node, PersonalizedDetector):
            return node
        node = getattr(node, "base", None)
    return None


def _person_folders(input_dir: Path) -> list[Path]:
    folders = find_person_folders(input_dir)
    if not folders:
        raise ReplayInputError("no person folder with sensor exports (zip or thelpy-sensor files) found")
    return folders


def _load_models(paths: list[Path]) -> dict[str, ModelSpec]:
    """Model JSON files by model name. Two files with one name are an error."""
    models: dict[str, ModelSpec] = {}
    for path in paths:
        try:
            model = load_model(path)
        except OSError:
            raise ReplayConfigError("model file cannot be read") from None
        except UnicodeDecodeError:  # its message quotes the bytes
            raise ReplayConfigError("model file is not UTF-8 text") from None
        except ValueError as exc:  # a model file's own problems: feature names, lengths, keys (never data)
            raise ReplayConfigError(str(exc)) from None
        if model.name in models:
            raise ReplayConfigError(f"duplicate model name '{model.name}'")
        models[model.name] = model
    return models


def _schema(recs: list[Recording]) -> dict[str, dict]:
    """Per kind, pooled over persons: status counts, missing and extra column names (printable ones only), the count of
    unprintable names, and the file count."""
    pooled: dict[str, dict] = {}
    for rec in recs:
        for issue in rec.issues:
            row = pooled.setdefault(issue.kind, {"status": Counter(), "missing": set(), "extra": set(), "files": 0,
                                                 "extra_unprintable": 0})
            row["status"][issue.status] += 1
            row["missing"].update(issue.missing)
            row["extra"].update(issue.extra)
            row["files"] += issue.file_count
            row["extra_unprintable"] += issue.extra_unprintable
    return {
        kind: {
            "status": dict(sorted(row["status"].items())),
            "missing": sorted(row["missing"]),
            "extra": sorted(row["extra"]),
            "extra_unprintable": row["extra_unprintable"],
            "files": row["files"],
        }
        for kind, row in pooled.items()
    }


def _pending(models: dict[str, ModelSpec], raw: RawCfg) -> list[str]:
    """Inputs the report still waits for. The docs are checked on disk, so this list shrinks as they arrive. The raw
    mapping lines are the unit notes of the loaded models (deduplicated), so none appear without a model."""
    pending = []
    if not (PACKAGE_DOCS / "2026-11-25-sensor-probe.md").exists():
        pending.append("docs/2026-11-25-sensor-probe.md missing: raw stream units follow the export draft only")
    if not models:
        pending.append("no model JSON given: only the app rule was replayed")
    pending.append("model parity on the device (Q1) needs the app's logged probability per window in the export")
    notes = [note for model in models.values() for note in unit_notes(model, raw)]
    pending.extend(dict.fromkeys(notes))
    return pending


def _names(names: list[str]) -> str:
    return ", ".join(names) or "none"

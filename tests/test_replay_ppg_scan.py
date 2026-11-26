"""Q1 PPG channel scan: which vendor hr_raw channel carries the pulse. Synthetic data only, written at run time.

The synthetic zip exports carry the SDK ppg stream only, so the CLI tests add the vendor ppgr stream and the watch's
hra heart rate to their raw minutes. Channel 3 holds a clean 75 bpm pulse, the others are noise or constants."""

from __future__ import annotations

import gzip
import json
import sys
import zipfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

import replay_synth  # noqa: E402
from replay import cli, ppg_scan  # noqa: E402
from replay.config import ReplayConfig  # noqa: E402
from test_replay_raw import ISO_STAMP, PERSON, _rows, _store  # noqa: E402

CFG = ReplayConfig()  # the hand-built streams carry the Android heart rate (hra), the default reference

PULSE_CHANNEL = 3
PULSE_BPM = 75.0
GRID = pd.date_range("2026-12-01T06:30:00Z", "2026-12-01T07:30:00Z", freq="30s")  # the step grid, every 30 s
WHOLE_STEPS = int(((GRID.minute % 5 == 0) & (GRID.second == 0)).sum())  # 13: the whole 5-minute steps of GRID
HOUR_START = pd.Timestamp("2026-12-01T06:25:00Z")  # 150 s before the first step: its window holds samples
HOUR_END = pd.Timestamp("2026-12-01T07:30:00Z")


def _pulse(seconds: np.ndarray, rng: np.random.Generator, bpm: float = PULSE_BPM) -> np.ndarray:
    """A sharp peak 0.15 s into every beat of a bpm sequence, on an ADC offset, with a little noise."""
    phase = np.mod(seconds, 60.0 / bpm)
    return 2e5 + 800 * np.exp(-0.5 * ((phase - 0.15) / 0.05) ** 2) + rng.normal(0, 20, seconds.size)


def _channels(seconds: np.ndarray, rng: np.random.Generator, *, sentinel: bool = False) -> list[np.ndarray]:
    """The 16 ppgr columns: v3 the pulse, v0 a constant ADC value, v5 a constant 1234567 with sentinel, the rest
    noise around 2e5."""
    columns = []
    for channel in range(16):
        if channel == PULSE_CHANNEL:
            columns.append(_pulse(seconds, rng))
        elif channel == 0:
            columns.append(np.full(seconds.size, 2_100_000.0))
        elif sentinel and channel == 5:
            columns.append(np.full(seconds.size, 1234567.0))
        else:
            columns.append(rng.normal(2e5, 300, seconds.size))
    return columns


def _rows_between(start: pd.Timestamp, end: pd.Timestamp, seed: int) -> list[tuple]:
    """ppgr at 25 Hz and hra at 1 Hz (75 bpm, accuracy 3) from start up to end."""
    rng = np.random.default_rng(seed)
    stamps = pd.date_range(start, end, freq="40ms", inclusive="left")
    seconds = stamps.as_unit("ns").asi8 / 1e9
    beats = pd.date_range(start, end, freq="1s", inclusive="left")
    return (_rows("ppgr", stamps, *_channels(seconds, rng))
            + _rows("hra", beats, np.full(len(beats), PULSE_BPM), np.full(len(beats), 3.0)))


def _ms(stamp: pd.Timestamp) -> int:
    return int(pd.Timestamp(stamp).value // 1_000_000)


def _scan(tmp_path: Path, rows: list[tuple], grid: pd.DatetimeIndex = GRID) -> dict:
    scan = ppg_scan.ppg_channel_pairs(SimpleNamespace(raw=_store(tmp_path, rows)), grid, CFG)
    assert scan is not None
    return scan


# 1. the scan on hand-built raw streams ---------------------------------------------------------------------------


def _matches(row: dict) -> int:
    """Steps whose channel heart rate lies within PPG_MATCH_BPM of the watch's own."""
    both = np.isfinite(row["hr"]) & np.isfinite(row["ref_hr"])
    return int((np.abs(row["hr"][both] - row["ref_hr"][both]) <= ppg_scan.PPG_MATCH_BPM).sum())


def test_the_pulse_channel_matches_the_watch_heart_rate_on_nearly_every_step(tmp_path):
    scan = _scan(tmp_path, _rows_between(HOUR_START, HOUR_END, seed=1))
    assert set(scan) == set(ppg_scan.PPG_CHANNELS)
    for row in scan.values():
        assert row["hr"].shape == row["n_beats"].shape == row["ref_hr"].shape == (WHOLE_STEPS,)
    pulse = scan[f"v{PULSE_CHANNEL}"]
    assert np.allclose(pulse["ref_hr"], PULSE_BPM)
    assert _matches(pulse) >= WHOLE_STEPS - 1
    both = np.isfinite(pulse["hr"]) & np.isfinite(pulse["ref_hr"])
    assert np.max(np.abs(pulse["hr"][both] - pulse["ref_hr"][both])) < 3.0


def test_noise_and_constant_channels_do_not_match_the_watch_heart_rate(tmp_path):
    # the beat detector finds beats on noise and on a constant too (heart rate about 125 to 135 bpm): no match
    scan = _scan(tmp_path, _rows_between(HOUR_START, HOUR_END, seed=2))
    for name, row in scan.items():
        if name != f"v{PULSE_CHANNEL}":
            assert _matches(row) <= 1, name


def test_a_step_whose_window_holds_no_ppgr_sample_is_skipped(tmp_path):
    scan = _scan(tmp_path, _rows_between(pd.Timestamp("2026-12-01T06:40:00Z"), HOUR_END, seed=3))
    # the 06:30, 06:35 and 06:40 windows look back to 06:27:30, 06:32:30 and 06:37:30: no sample there
    assert scan[f"v{PULSE_CHANNEL}"]["hr"].size == WHOLE_STEPS - 3


def _altered_from(rows: list[tuple], t: pd.Timestamp) -> list[tuple]:
    """The rows from t on with other values: ppgr channels +5000, hra at 120 bpm. Rows before t are kept."""
    out = []
    for stream, ms, *values in rows:
        if ms < _ms(t):
            out.append((stream, ms, *values))
        elif stream == "hra":
            out.append((stream, ms, 120.0, 3.0))
        else:
            out.append((stream, ms, *(v + 5000.0 for v in values)))
    return out


def test_samples_at_or_after_t_do_not_change_the_scan_at_t(tmp_path):
    t = pd.Timestamp("2026-12-01T06:30:00Z")
    short_grid = pd.DatetimeIndex([t, t + pd.Timedelta(minutes=5)])
    rows = _rows_between(pd.Timestamp("2026-12-01T06:25:00Z"), pd.Timestamp("2026-12-01T06:40:00Z"), seed=4)
    original = _scan(tmp_path / "a", rows, short_grid)
    altered = _scan(tmp_path / "b", _altered_from(rows, t), short_grid)
    for name in ppg_scan.PPG_CHANNELS:
        for key in ("hr", "n_beats", "ref_hr"):
            np.testing.assert_array_equal(original[name][key][0], altered[name][key][0])
    assert not np.array_equal(original[f"v{PULSE_CHANNEL}"]["ref_hr"][1], altered[f"v{PULSE_CHANNEL}"]["ref_hr"][1])


def test_a_recording_without_raw_gives_none():
    assert ppg_scan.ppg_channel_pairs(SimpleNamespace(raw=None), GRID, CFG) is None


# 2. the report on synthetic exports ------------------------------------------------------------------------------


def _add_ppg_channels(folder: Path, *, sentinel: bool = False) -> None:
    """Adds the ppgr stream and the hra heart rate to the raw minutes of a synthetic zip export. Channel 3 carries
    the 75 bpm pulse; with sentinel, channel 5 is a constant 1234567 and hra reads 77.77 bpm."""
    (zip_path,) = folder.glob("*.zip")
    with zipfile.ZipFile(zip_path) as archive:
        members = {name: archive.read(name) for name in archive.namelist()}
    rng = np.random.default_rng(21)
    for name in list(members):
        if not name.startswith("raw/"):
            continue
        start_ms = int(name.split("/", 1)[1].split("_", 1)[0])
        ms = start_ms + np.arange(1500) * 40  # 25 Hz for the minute
        columns = _channels(ms / 1000.0, rng, sentinel=sentinel)
        ppgr = pd.DataFrame({"stream": "ppgr", "ts": ms, **{f"v{i}": col for i, col in enumerate(columns)}})
        beats = start_ms + np.arange(60) * 1000  # 1 Hz for the minute
        bpm = 77.77 if sentinel else PULSE_BPM
        hra = pd.DataFrame({"stream": "hra", "ts": beats, "v0": bpm, "v1": 3.0})
        extra = pd.concat([ppgr, hra]).to_csv(index=False, header=False, na_rep="")
        text = gzip.decompress(members[name]).decode("utf-8")
        members[name] = gzip.compress((text + extra).encode("utf-8"), mtime=0)
    zip_path.unlink()
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, data in members.items():
            archive.writestr(name, data)


def _run(root: Path, tmp_path: Path) -> tuple[dict, str]:
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"raw": {"hrm_source": "hra"}}), encoding="utf-8")  # reference: hra
    out = tmp_path / "out"
    assert cli.main(["run", "--input", str(root), "--config", str(config), "--out", str(out)]) == 0
    report = json.loads((out / "replay_report.json").read_text(encoding="utf-8"))
    return report, (out / "replay_report.md").read_text(encoding="utf-8")


def test_small_counts_are_suppressed_and_the_table_renders(tmp_path):
    root = tmp_path / "field"
    replay_synth.write_zip_export(root / PERSON, seed=7, n_exports=1, minutes_raw=40)
    _add_ppg_channels(root / PERSON)
    report, markdown = _run(root, tmp_path)
    section = report["Q1"]["ppg_channels"]
    assert section["available"] is True and section["selected"] == "ppgr:v1"
    assert set(section["channels"]) == set(ppg_scan.PPG_CHANNELS)
    # 40 raw minutes give 7 whole 5-minute steps with raw PPG: counts of 1 to 9 are suppressed, zero is shown
    for row in section["channels"].values():
        assert row["steps"] == "suppressed" and row["hr_match"] in ("suppressed", 0)
        assert row["with_reference"] == "suppressed" and row["median_abs_hr_diff_bpm"] == "suppressed"
    assert section["channels"][f"v{PULSE_CHANNEL}"]["hr_match"] == "suppressed"  # 7 matches, below k
    assert "PPG channel scan (hr_raw)" in markdown
    assert "Configured channel: ppgr:v1" in markdown
    assert "| channel | steps | with reference | hr match (<= 5 bpm) | median abs. HR diff (bpm) |" in markdown


def test_the_pulse_channel_is_shown_with_enough_steps(tmp_path):
    root = tmp_path / "field"
    replay_synth.write_zip_export(root / PERSON, seed=8, n_exports=1, minutes_raw=60)
    _add_ppg_channels(root / PERSON)
    report, markdown = _run(root, tmp_path)
    channels = report["Q1"]["ppg_channels"]["channels"]
    pulse = channels[f"v{PULSE_CHANNEL}"]
    assert pulse["steps"] == 12 and pulse["with_reference"] == 12 and pulse["hr_match"] == 12
    assert pulse["median_abs_hr_diff_bpm"] < 3.0
    assert channels["v0"]["hr_match"] == 0  # the constant ADC channel does not match the watch
    assert "| v3 | 12 | 12 | 12 |" in markdown


def test_the_ppg_scan_report_leaks_no_sentinel_values(tmp_path, capsys):
    root = tmp_path / "field"
    replay_synth.write_zip_export(root / PERSON, seed=5, n_exports=1, sentinel=True, minutes_raw=40)
    _add_ppg_channels(root / PERSON, sentinel=True)
    report, markdown = _run(root, tmp_path)
    assert report["Q1"]["ppg_channels"]["available"] is True
    report_text = json.dumps(report)
    captured = capsys.readouterr()
    for text in (report_text, markdown, captured.out, captured.err):
        assert not ISO_STAMP.search(text)
        for forbidden in ("1234567", "77.77", "3.14159", "SENTINEL", PERSON):
            assert forbidden not in text
    assert '"abs_diff"' not in report_text

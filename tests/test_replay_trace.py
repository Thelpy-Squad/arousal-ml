"""replay/trace.py on synthetic watch minutes: the step count, the probability range, the running bout as the active steps,
the activity mute, causality (a changed last minute leaves the earlier steps alone), and a stdout with no sample values.
Every file is written under tmp_path and the models are fitted on synthetic numbers; nothing is read from data/."""

from __future__ import annotations

import json
import sys
import uuid
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

import safe_ml  # noqa: E402
from replay import cli, trace  # noqa: E402
from replay.config import ReplayConfig  # noqa: E402
from replay.model_spec import load_model  # noqa: E402

T0 = pd.Timestamp("2026-11-26 16:00:00", tz="UTC")  # 17:00 Warsaw
MINUTES = 10
BOUT = (4, 5, 6)  # running: high motion and a raised heart rate in minutes 4 to 6
RAISED = (1, 2, 3)  # heart rate raised without motion
FEATURES = ["motion_linmag_p90_pre", "hrm_v1_mean_pre", "hrm_v1_mean_pre_pdev"]
SENTINEL = "41234.5678"  # one PPG value; it must never reach stdout
COLUMNS = ["stream", "ts", *(f"v{i}" for i in range(16))]
START = T0 + pd.Timedelta(seconds=150)  # 17:02:30 Warsaw: the first step with a full window
END = T0 + pd.Timedelta(seconds=600)  # 17:10:00 Warsaw, the last sample of the last minute
TOTAL_STEPS = 16  # (600 - 150) / 30 + 1


def _frame(stream: str, ts_ms: np.ndarray, *values: np.ndarray) -> pd.DataFrame:
    """Rows of one stream: v0, v1, ... from the arrays given, the other value cells empty."""
    frame = pd.DataFrame({"stream": stream, "ts": ts_ms.astype(np.int64),
                          **{f"v{i}": value for i, value in enumerate(values)}})
    return frame.reindex(columns=COLUMNS)


def _minute(minute: int, variant: bool) -> pd.DataFrame:
    """One watch minute: ACC, GRAV and GYR at 50 Hz, PPG green at 25 Hz, hra and hr at 1 Hz, pressure, light, steps and
    the battery. The variant changes minute 9 only: a second running bout."""
    last_changed = variant and minute == MINUTES - 1
    running = minute in BOUT or last_changed
    rng = np.random.default_rng(100 + minute + (1000 if last_changed else 0))
    start_ms = (T0 + pd.Timedelta(minutes=minute)).value // 1_000_000
    sec50 = np.arange(3000) / 50.0
    ts50 = start_ms + np.round(sec50 * 1000).astype(np.int64)
    wobble = 8.0 * np.sin(2 * np.pi * 2.5 * sec50) if running else np.zeros(3000)
    zeros = np.zeros(3000)
    acc_z = 9.8067 + wobble + 0.02 * rng.normal(size=3000)
    ppg_green = 50000 + 1500 * np.sin(2 * np.pi * 1.2 * np.arange(1500) / 25.0) + 5 * rng.normal(size=1500)
    if minute == 2:
        ppg_green[0] = float(SENTINEL)
    sec1 = np.arange(60)
    ts1 = start_ms + sec1 * 1000
    bpm = (150.0 if running else 105.0 if minute in RAISED else 66.0) + rng.normal(size=60)
    parts = [
        _frame("acc", ts50, 0.02 * rng.normal(size=3000), 0.02 * rng.normal(size=3000), acc_z),
        _frame("grav", ts50, zeros, zeros, np.full(3000, 9.8067)),
        _frame("gyr", ts50, 0.01 * rng.normal(size=3000), 0.01 * rng.normal(size=3000), zeros),
        _frame("ppg", start_ms + np.round(np.arange(1500) * 40.0).astype(np.int64), ppg_green, np.ones(1500)),
        _frame("hra", ts1, bpm, np.full(60, 3.0)),
        _frame("hr", ts1, bpm, np.ones(60)),
        _frame("prs", ts1, 1013.2 + 0.01 * rng.normal(size=60)),
        _frame("lux", start_ms + np.arange(12) * 5000, 120 + 2 * rng.normal(size=12)),
        _frame("stp", start_ms + np.arange(6) * 10000, minute * 100.0 + np.arange(6)),
        _frame("bat", np.array([start_ms + 59_000]), np.array([80.0]), np.array([0.0])),
    ]
    return pd.concat(parts, ignore_index=True)


def _write_recording(folder: Path, variant: bool = False) -> Path:
    """Ten minute files with fixed names (the watch's file ids are UUIDs), so the variant differs in minute 9 only."""
    folder.mkdir(parents=True, exist_ok=True)
    for minute in range(MINUTES):
        name = f"{uuid.UUID(int=minute + 1)}.csv.gz"
        _minute(minute, variant).to_csv(folder / name, index=False, float_format="%.4f", compression="gzip")
    return folder


def _write_models(folder: Path) -> list[Path]:
    """Two models fitted on synthetic rows: high arousal is a raised heart rate, or high motion with a raised heart rate
    (exertion). They differ only in the threshold."""
    rng = np.random.default_rng(7)
    n = 600
    y = rng.integers(0, 2, n)
    exertion = (y == 1) & (rng.random(n) < 0.5)
    motion = np.where(exertion, rng.normal(8.0, 2.0, n), rng.normal(0.05, 0.03, n))
    hr = np.where(exertion, rng.normal(150.0, 5.0, n), np.where(y == 1, rng.normal(105.0, 6.0, n), rng.normal(66.0, 4.0, n)))
    X = pd.DataFrame({"motion_linmag_p90_pre": motion, "hrm_v1_mean_pre": hr, "hrm_v1_mean_pre_pdev": hr - 66.0})
    pipe = safe_ml._make_pipe(LogisticRegression(l1_ratio=0.0, C=1.0, class_weight="balanced", max_iter=5000,
                                                 random_state=0), FEATURES)
    pipe.fit(X, y)
    fitted = {"pipe": pipe, "features": FEATURES, "n_train_rows": n, "n_train_people": 30}
    paths = []
    for name, threshold in (("tiny", 0.5), ("tiny_strict", 0.9)):
        spec = safe_ml.app_model_spec(fitted, threshold=threshold, name=name, version="test")
        path = folder / f"{name}.json"
        path.write_text(json.dumps(spec, indent=2), encoding="utf-8")
        paths.append(path)
    return paths


@pytest.fixture(scope="module")
def traced(tmp_path_factory):
    """The trace of the plain recording and of the variant, for both models."""
    base = tmp_path_factory.mktemp("trace")
    models = [load_model(path) for path in _write_models(base)]
    plain = trace.run_trace(_write_recording(base / "plain"), models, ReplayConfig(), START, END)
    changed = trace.run_trace(_write_recording(base / "changed", variant=True), models, ReplayConfig(), START, END)
    return {"plain": plain, "changed": changed, "base": base}


def _offset_s(frame: pd.DataFrame) -> np.ndarray:
    """Seconds from T0 of every step."""
    return (frame["t"] - T0).dt.total_seconds().to_numpy()


def test_one_row_per_step_and_probabilities_in_range(traced):
    runs = traced["plain"]
    assert [run.spec.name for run in runs] == ["tiny", "tiny_strict"]
    for run in runs:
        assert len(run.rows) == TOTAL_STEPS
        assert set(trace.TRACE_COLUMNS) <= set(run.rows.columns)
        assert run.rows["prob"].between(0, 1).all()
        assert run.rows["prob"].notna().all()


def test_active_steps_are_the_running_bout(traced):
    frame = traced["plain"][0].rows
    t = _offset_s(frame)
    active = frame["active"].to_numpy(dtype=bool)
    bout_start, bout_end = 4 * 60, 7 * 60
    whole_window_in_bout = (t - 60 >= bout_start) & (t <= bout_end)
    assert whole_window_in_bout.any()
    assert active[whole_window_in_bout].all()
    assert ((t > bout_start) & (t - 60 < bout_end))[active].all()
    assert active.any()


def test_mute_suppresses_alerts_after_high_motion(traced):
    span = pd.Timedelta(minutes=ReplayConfig().mute.minutes)
    for run in traced["plain"]:
        frame = run.rows
        high = frame.loc[frame["active"] == 1, "t"]
        for t in frame.loc[frame["alert"] == 1, "t"]:
            assert not ((high <= t) & (high > t - span)).any(), f"{run.spec.name}: alert inside a mute span"
    frame = traced["plain"][0].rows
    assert ((frame["active"] == 1) & (frame["fires"] == 1)).any(), "the model must fire in the bout for the mute to act"
    assert frame["alert"].sum() > 0, "the calm raised-heart-rate minutes should give alerts the mute does not touch"


def test_causal_a_changed_last_minute_leaves_earlier_steps_alone(traced):
    for before, after in zip(traced["plain"], traced["changed"]):
        earlier = _offset_s(before.rows) < 8.5 * 60  # a step at t reads only the samples before t: minute 9 starts at 9 min
        left = before.rows[earlier].reset_index(drop=True)
        right = after.rows[earlier].reset_index(drop=True)
        assert len(left) > 0
        pd.testing.assert_frame_equal(left, right, check_exact=False, rtol=0, atol=1e-9)
        later = ~earlier
        assert (before.rows.loc[later, "motion"].to_numpy() != after.rows.loc[later, "motion"].to_numpy()).any()


def test_cli_writes_the_trace_and_prints_no_sample_values(traced, capsys, tmp_path):
    raw = _write_recording(tmp_path / "raw")
    models = _write_models(tmp_path)
    out = tmp_path / "trace.csv"
    args = ["--raw-dir", str(raw), "--out", str(out), "--from", "2026-11-26 17:02:30", "--to", "2026-11-26 17:10:00"]
    for path in models:
        args += ["--model", str(path)]
    assert cli.main(["trace", *args]) == 0
    written = pd.read_csv(out)
    assert list(written.columns) == list(trace.TRACE_COLUMNS)
    assert len(written) == 2 * TOTAL_STEPS
    stdout = capsys.readouterr().out
    assert stdout.count(f"steps scored: {TOTAL_STEPS}") == 2
    assert stdout.count("unworn steps skipped: 0") == 2
    assert "baseline inputs imputed" in stdout
    for leak in (SENTINEL, "2026-11-26", str(uuid.UUID(int=1))):
        assert leak not in stdout


def test_unworn_steps_have_no_probability_and_are_skipped(tmp_path, capsys):
    raw = _write_recording(tmp_path / "raw")
    for minute in (7, 8):  # no minute starts in the 90 s before the steps at 8:00, 8:30 and 9:00 (offsets 480 to 540 s)
        (raw / f"{uuid.UUID(int=minute + 1)}.csv.gz").unlink()
    models = _write_models(tmp_path)
    runs = trace.run_trace(raw, [load_model(path) for path in models], ReplayConfig(), START, END)
    for run in runs:
        rows = run.rows
        unworn = ~rows["worn"]
        assert len(rows) == TOTAL_STEPS
        np.testing.assert_array_equal(_offset_s(rows[unworn]), [480, 510, 540])
        assert rows.loc[unworn, "prob"].isna().all()
        assert (rows.loc[unworn, "fires"] == 0).all() and (rows.loc[unworn, "alert"] == 0).all()
        assert rows.loc[~unworn, "prob"].between(0, 1).all()
    out = tmp_path / "trace.csv"
    args = ["--raw-dir", str(raw), "--out", str(out), "--from", "2026-11-26 17:02:30", "--to", "2026-11-26 17:10:00"]
    for path in models:
        args += ["--model", str(path)]
    assert cli.main(["trace", *args]) == 0
    written = pd.read_csv(out)
    assert written["prob"].isna().sum() == 3 * len(models)
    stdout = capsys.readouterr().out
    assert stdout.count("steps scored: 13") == len(models)
    assert stdout.count("unworn steps skipped: 3") == len(models)


def test_empty_folder_exits_2(tmp_path, capsys):
    empty = tmp_path / "empty"
    empty.mkdir()
    model = _write_models(tmp_path)[0]
    code = cli.main(["trace", "--raw-dir", str(empty), "--model", str(model), "--out", str(tmp_path / "trace.csv")])
    assert code == 2
    assert "no minute file" in capsys.readouterr().err

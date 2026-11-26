"""Step 7 (SYNTHETIC only): the app models, the causal and app-lite tables, the per-person tuning and the reports.

Claude may run this file; it never touches data/. The synthetic people reuse the Step 4 generator of test_safe_ml.
The notebook twin cell is checked from the scratchpad copy, and skipped when that copy is not there.
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator
from sklearn.linear_model import LogisticRegression

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
sys.path.insert(0, str(HERE))
import safe_ml as sm  # noqa: E402
import sensor_features as sf  # noqa: E402
import test_no_row_output as tnr  # noqa: E402
from test_safe_ml import FEATURE_PEOPLE, _feature_tree, _leak_strings, _person_id, _step4_frame  # noqa: E402

STEP7_PEOPLE = 12
STEP7_ROWS = 40
TWIN_CELL = Path("/tmp/claude-1000/-home-orion-Work/5ee652c4-637d-45f6-870c-b190acc53ad7/scratchpad/step7_cell.py")
UNITS_CELL = Path("/tmp/claude-1000/-home-orion-Work/5ee652c4-637d-45f6-870c-b190acc53ad7/scratchpad/step7_units_cell.py")
VERDICT_FILE = Path("/tmp/claude-1000/-home-orion-Work/5ee652c4-637d-45f6-870c-b190acc53ad7/scratchpad/step7_verdict.md")
OOF_COLUMNS = ["group_id", "emotion_ts", "event_idx", "fold", "y", "cut", "proba"]


# ---------------------------------------------------------------------------
# Synthetic inputs
# ---------------------------------------------------------------------------
def _raw(n_people=STEP7_PEOPLE, rows=STEP7_ROWS, seed=0) -> pd.DataFrame:
    """A Step 4 feature table with the Step 7 pre-window features (no person baselines yet)."""
    frame = _step4_frame(n_people=n_people, rows=rows, seed=seed)
    rng = np.random.default_rng(seed + 7)
    n = len(frame)
    motion = frame["motion_active_frac_pre"].to_numpy(dtype=float)
    frame["hrm_v1_mean_pre"] = frame["hrm_v1_mean_pre"] + 25 * motion  # exertion raises the heart rate
    frame["ppg_hr_mean_pre"] = frame["hrm_v1_mean_pre"] + rng.normal(0, 3, n)
    frame["ppg_rmssd_pre"] = rng.normal(40, 8, n)
    frame["motion_linmag_mean_pre"] = motion + rng.normal(0, 0.05, n)
    frame["motion_linmag_mean_early"] = motion + rng.normal(0, 0.05, n)
    frame["motion_gyro_mean_pre"] = rng.normal(0.2, 0.05, n)
    frame["pressure_v1_slope_pre"] = rng.normal(0, 1, n)
    return frame


def _raw7(raw: pd.DataFrame, seed=0) -> pd.DataFrame:
    """The causal pre-window features (slightly different values) and every app-lite column, on the same event_idx.
    The injected effect: lite_hr_mean_pre is higher when arousal is above 50."""
    rng = np.random.default_rng(seed + 11)
    n = len(raw)
    arousal = raw["arousal"].to_numpy(dtype=float)
    motion = raw["motion_active_frac_pre"].to_numpy(dtype=float)
    raw7 = pd.DataFrame({"event_idx": raw["event_idx"].to_numpy()})
    for c in raw.columns:
        if sf.PRE_ONLY.search(c) and c not in sm._ROW_COLUMNS:
            raw7[c] = raw[c].to_numpy(dtype=float) + rng.normal(0, 0.1, n)
    for key in sf.APP_LITE_KEYS:
        if key == "lite_check_acc_mag_median_pre":
            values = 9.8 + rng.normal(0, 0.2, n)
        elif key == "lite_err":
            values = np.zeros(n)
        elif key == "lite_hr_mean_pre":
            values = 70 + 12 * (arousal > 50) + rng.normal(0, 8, n)
        elif key.startswith("lite_mv_active_frac"):
            values = np.clip(motion + rng.normal(0, 0.1, n), 0, 1)
        else:
            values = rng.normal(0, 1, n) + (motion if key.startswith("lite_mv") else 0)
        values = np.asarray(values, dtype=float)
        values[rng.random(n) < 0.03] = np.nan
        raw7[key] = values
    return raw7


def _oof(n_people=20, rows=60, bias_sd=1.5, seed=0) -> pd.DataFrame:
    """Out-of-fold rows of synthetic people. The general probability sees the signal (1.2 x) but not the person's own
    intercept (drawn with bias_sd); the outcome follows both."""
    rng = np.random.default_rng(seed)
    frames = []
    for p in range(n_people):
        bias = rng.normal(0, bias_sd)
        x = rng.normal(0, 1, rows)
        y = (rng.random(rows) < 1 / (1 + np.exp(-(1.2 * x + bias)))).astype(int)
        ts = pd.Timestamp("2026-02-01") + pd.to_timedelta(np.arange(rows) * 3 + p, unit="h")
        frames.append(pd.DataFrame({
            "group_id": _person_id(p), "emotion_ts": ts, "event_idx": p * 1000 + np.arange(rows), "fold": p % 5,
            "y": y, "cut": True, "proba": np.clip(1 / (1 + np.exp(-1.2 * x)), 0.001, 0.999)}))
    return pd.concat(frames, ignore_index=True)


@pytest.fixture(scope="module")
def step7_inputs():
    raw = _raw()
    raw7 = _raw7(raw)
    split = sm.make_split(sm.prepare_step4(raw)[0])
    return raw, raw7, split


@pytest.fixture(scope="module")
def built_tables(step7_inputs):
    raw, raw7, split = step7_inputs
    return sm.step7_tables(raw, raw7, split)


# ---------------------------------------------------------------------------
# Brief item 1: model_features and person_baseline_columns leave the lite_ columns out
# ---------------------------------------------------------------------------
def test_model_features_and_person_baseline_leave_out_the_app_lite_columns():
    columns = ["event_idx", "group_id", "hrm_v1_mean_pre", "motion_active_frac_pre", "lite_hr_mean_pre",
               "lite_mv_active_frac_pre", "cov_ACC_pre", "ppg_hr_mean_pre"]
    assert sm.model_features(columns, "pre") == ["hrm_v1_mean_pre", "motion_active_frac_pre", "cov_ACC_pre",
                                                 "ppg_hr_mean_pre"]
    assert not [c for c in sm.model_features(columns, "all") if c.startswith("lite_")]
    assert not [c for c in sm.person_baseline_columns(columns) if c.startswith("lite_")]


# ---------------------------------------------------------------------------
# Brief item 2: sensor of each feature, and the app-full restriction
# ---------------------------------------------------------------------------
def test_feature_sensor_maps_every_pre_d3_feature_and_app_full_drops_the_gyro(built_tables):
    tables, _ = built_tables
    features = sm.feature_set(tables["orig_retro"].columns, "pre_d3")["features"]
    assert {sm.feature_sensor(c) for c in features} <= set(sm.STEP7_SENSORS)
    assert sm.feature_sensor("hrm_v1_mean_pre_excess") == "HRM"
    assert sm.feature_sensor("ppg_hr_mean_pre_pdev") == "HRM_RAW"
    assert sm.feature_sensor("cov_HRM_RAW_pre") == "HRM_RAW"
    assert sm.feature_sensor("gapmax_ACC_pre_s") == "ACC"
    assert sm.feature_sensor("motion_wrist_z_mean_pre") == "GRAV"
    assert sm.feature_sensor("ped_steps_gain_pre") == "PEDOMETER"
    with pytest.raises(ValueError):
        sm.feature_sensor("unknown_signal_pre")
    features = sm.feature_set(tables["causal_causal"].columns, "pre_d3")["features"]
    no_gyro = [s for s in sm.STEP7_SENSORS if s != "GYR"]
    kept = sm.app_full_features(features, no_gyro)
    assert not [c for c in kept if c.startswith("motion_gyro_")] and "cov_GYR_pre" not in kept
    assert kept == [c for c in features if sm.feature_sensor(c) != "GYR"]  # the gyro coverage goes too
    assert sm.app_full_features(features) == features  # every sensor: nothing dropped
    with pytest.raises(ValueError):
        sm.app_full_features(features, ["NOT_A_SENSOR"])


def test_app_full_features_drops_the_unavailable_pedometer_names():
    kept = sm.app_full_features(["ped_walking_steps_pre", "ped_steps_gain_pre", "ped_steps_gain_pre_pdev",
                                 "ped_distance_pre_pdev", "ped_calories_pre"])
    assert kept == ["ped_steps_gain_pre", "ped_steps_gain_pre_pdev"]


# ---------------------------------------------------------------------------
# Brief item 3: the merge of raw7 into raw
# ---------------------------------------------------------------------------
def test_with_step7_adds_lite_columns_replaces_causal_pre_columns_and_counts_missing_rows(step7_inputs):
    raw, raw7, _ = step7_inputs
    raw7 = raw7.assign(cov_ACC=-1.0)  # a whole-window column in raw7: must never replace the raw one
    short = raw7.iloc[12:].reset_index(drop=True)  # the first 12 raw events have no raw7 row
    out, counts = sm.with_step7(raw, short, causal=True)
    assert counts["n_unmatched"] == 12 and counts["n_matched"] == len(raw) - 12
    assert counts["n_lite_columns"] == len(sf.APP_LITE_KEYS) and counts["n_replaced_columns"] > 0
    assert out.index.equals(raw.index) and out["event_idx"].equals(raw["event_idx"])
    assert all(c in out.columns for c in sf.APP_LITE_KEYS)
    expected = short.set_index("event_idx")["hrm_v1_mean_pre"].reindex(raw["event_idx"]).to_numpy()
    np.testing.assert_array_equal(out["hrm_v1_mean_pre"].to_numpy(), expected)  # NaN for the unmatched rows
    assert np.isnan(out["hrm_v1_mean_pre"].to_numpy()[:12]).all()
    pd.testing.assert_series_equal(out["cov_ACC"], raw["cov_ACC"])
    for causal in (False, True):
        merged, _ = sm.with_step7(raw, raw7, causal)
        np.testing.assert_array_equal(merged["fpref_motion_active_frac"].to_numpy(),
                                      raw["motion_active_frac_pre"].to_numpy())
    original, original_counts = sm.with_step7(raw, raw7, causal=False)
    pd.testing.assert_series_equal(original["hrm_v1_mean_pre"], raw["hrm_v1_mean_pre"])
    assert original_counts["n_replaced_columns"] == 0
    with pytest.raises(ValueError):
        sm.with_step7(raw, pd.concat([raw7, raw7.iloc[:1]]), causal=False)


# ---------------------------------------------------------------------------
# Brief item 4: the running person baseline
# ---------------------------------------------------------------------------
def _hand_people(values_a, values_b) -> pd.DataFrame:
    """Two people, rows given shuffled. Each person's event_idx follows time, so sorting by event_idx gives time order."""
    rows = []
    for person, values, first in ((1, values_a, 0), (2, values_b, 100)):
        for i, v in enumerate(values):
            rows.append({"group_id": person, "emotion_ts": pd.Timestamp("2026-01-01") + pd.Timedelta(hours=i),
                         "event_idx": first + i, "x": v})
    return pd.DataFrame(rows).sample(frac=1.0, random_state=3)


def test_add_person_baseline_causal_uses_only_earlier_finite_values():
    df = _hand_people(range(1, 8), range(101, 108))
    out, names = sm.add_person_baseline_causal(df, ["x"], min_prior=3)
    assert names == ["x_pdev"] and out.index.equals(df.index)
    ordered = out.sort_values("event_idx")
    expected = [np.nan, np.nan, np.nan, 2.0, 2.5, 3.0, 3.5]  # the 4th value: 4 minus the median of 1, 2, 3
    np.testing.assert_allclose(ordered.loc[ordered["group_id"] == 1, "x_pdev"], expected)
    np.testing.assert_allclose(ordered.loc[ordered["group_id"] == 2, "x_pdev"], expected)  # two people are independent

    with_gap = _hand_people([1, np.nan, 3, 4, 5, 6, 7], range(101, 108))  # the second value is missing
    gap = sm.add_person_baseline_causal(with_gap, ["x"], min_prior=3)[0].sort_values("event_idx")
    np.testing.assert_allclose(gap.loc[gap["group_id"] == 1, "x_pdev"], [np.nan, np.nan, np.nan, np.nan, 2.0, 2.5, 3.0])

    later = _hand_people([1, 2, 3, 4, 5, 6, 100], range(101, 108))  # only the last value changes
    moved = sm.add_person_baseline_causal(later, ["x"], min_prior=3)[0].sort_values("event_idx")
    np.testing.assert_allclose(moved.loc[moved["group_id"] == 1, "x_pdev"].iloc[:6], expected[:6])


# ---------------------------------------------------------------------------
# Brief item 5: step7_cv agrees with cv_evaluate, and its out-of-fold frame holds fold rows only
# ---------------------------------------------------------------------------
def test_step7_cv_matches_cv_evaluate_and_its_oof_holds_only_fold_rows(built_tables, step7_inputs):
    _, _, split = step7_inputs
    table = built_tables[0]["orig_retro"]
    features = sm.feature_set(table.columns, "pre_d3")["features"]
    hr, motion = sm._excess_columns(features, True)
    model = LogisticRegression(class_weight="balanced", max_iter=2000)
    res, oof = sm.step7_cv(table, split, features, model, hr, motion, high_motion_col="motion_active_frac_pre",
                           n_jobs=1)
    ref = sm.cv_evaluate(table, split, features, {"m": model}, train_cut="cut_square", n_jobs=1,
                         high_motion_col="motion_active_frac_pre", hr_excess=True, hr_cols=hr,
                         motion_cols=motion)["models"]["m"]
    assert res["threshold"] == ref["threshold"]
    assert res["balanced_accuracy"]["mean"] == ref["balanced_accuracy"]["mean"]
    assert res["false_positive_rate_high_motion"] == ref["false_positive_rate_high_motion"]
    assert res["false_positive_rate_low_motion"] == ref["false_positive_rate_low_motion"]
    fold_people = set(split.loc[split["part"].str.startswith("fold"), "group_id"])
    labelled_fold = table["group_id"].isin(fold_people) & table["label_high"].notna()
    assert list(oof.columns) == OOF_COLUMNS
    assert len(oof) == int(labelled_fold.sum())
    assert set(oof["group_id"]) <= fold_people


def test_step7_cv_post_motion_rate_matches_a_direct_count(built_tables, step7_inputs):
    _, _, split = step7_inputs
    table = built_tables[0]["orig_retro"]
    features = sm.feature_set(table.columns, "pre_d3")["features"]
    hr, motion = sm._excess_columns(features, True)
    res, _ = sm.step7_cv(table, split, features, LogisticRegression(max_iter=2000), hr, motion, n_jobs=1)
    early, last60 = table["lite_mv_active_frac_early"], table["lite_mv_active_frac_last60"]
    part = table["group_id"].map(split.set_index("group_id")["part"])
    folds = sorted(p for p in split["part"].unique() if p.startswith("fold"))
    labelled_cut = table["label_high"].notna() & table["cut_square"].astype(bool)
    expected = 0
    for name in folds:
        train = part.isin([f for f in folds if f != name]) & labelled_cut
        valid = (part == name) & labelled_cut
        expected += int((valid & (table["label_high"] == 0) & (early >= early[train].quantile(0.75))
                         & (last60 < last60[train].quantile(0.75))).sum())
    assert res["n_post_motion_rows"] == sm._count(expected)
    assert res["n_features"] == len(features) + len(hr)


def test_step7_cv_post_motion_low_is_at_or_below_the_floor_when_most_last60_are_zero(built_tables, step7_inputs):
    _, _, split = step7_inputs
    table = built_tables[0]["orig_retro"].copy()
    rng = np.random.default_rng(3)
    table.loc[rng.random(len(table)) < 0.8, "lite_mv_active_frac_last60"] = 0.0  # most windows: no motion in the last 60 s
    features = sm.feature_set(table.columns, "pre_d3")["features"]
    hr, motion = sm._excess_columns(features, True)
    res, _ = sm.step7_cv(table, split, features, LogisticRegression(max_iter=2000), hr, motion, n_jobs=1)
    early, last60 = table["lite_mv_active_frac_early"], table["lite_mv_active_frac_last60"]
    part = table["group_id"].map(split.set_index("group_id")["part"])
    folds = sorted(p for p in split["part"].unique() if p.startswith("fold"))
    labelled_cut = table["label_high"].notna() & table["cut_square"].astype(bool)
    counted = {"at_or_below": 0, "below": 0}
    for name in folds:
        train = part.isin([f for f in folds if f != name]) & labelled_cut
        valid = (part == name) & labelled_cut
        p75 = last60[train].quantile(0.75)
        assert p75 == last60[train].min()  # the floor: the training 75th percentile is 0
        rows = valid & (table["label_high"] == 0) & (early >= early[train].quantile(0.75))
        counted["at_or_below"] += int((rows & (last60 <= p75)).sum())
        counted["below"] += int((rows & (last60 < p75)).sum())
    assert counted["below"] == 0 and counted["at_or_below"] >= sm.K  # "below" alone would count nothing here
    assert res["post_motion_rule"] == "le_p75_at_floor"
    assert res["n_post_motion_rows"] == sm._count(counted["at_or_below"])


def _post_job(last60, p75l: float, at_floor: bool) -> dict:
    """A fold job for _post_motion_rates: 12 class-0 cut rows with early motion high, the given last-60-s values."""
    n = len(last60)
    return {"post": {"early": np.full(n, 0.9), "last60": np.asarray(last60, dtype=float), "p75e": 0.5,
                     "p75l": p75l, "at_floor": at_floor},
            "meta": pd.DataFrame({"y": np.zeros(n, dtype=int), "cut": np.ones(n, dtype=bool)})}


def test_post_motion_rule_is_mixed_when_the_folds_disagree_about_the_floor():
    last60 = [0.0] * 6 + [0.5] * 6
    fit = {"proba": np.full(12, 0.9)}  # every row fires at the threshold 0.5
    mixed = sm._post_motion_rates([_post_job(last60, 0.0, True), _post_job(last60, 0.5, False)], [fit, fit], 0.5)
    assert mixed["post_motion_rule"] == "mixed"
    assert mixed["n_post_motion_rows"] == 12  # 6 at the floor (<= 0) and 6 below 0.5 (< 0.5)
    at_floor = sm._post_motion_rates([_post_job(last60, 0.0, True), _post_job(last60, 0.0, True)], [fit, fit], 0.5)
    assert at_floor["post_motion_rule"] == "le_p75_at_floor" and at_floor["n_post_motion_rows"] == 12
    below = sm._post_motion_rates([_post_job(last60, 0.5, False), _post_job(last60, 0.5, False)], [fit, fit], 0.5)
    assert below["post_motion_rule"] == "lt_p75" and below["n_post_motion_rows"] == 12


def test_count_gap_hides_a_count_whose_gap_to_the_total_is_one_to_k_minus_one():
    assert sm._count_gap(12, 3) == "suppressed" and sm._count_gap(12, 9) == "suppressed"
    assert sm._count_gap(12, 0) == 12 and sm._count_gap(12, 10) == 12
    assert sm._count_gap(0, 0) == 0


def _without_timing(obj):
    """The report without its wall-clock keys (fit_seconds, latency_ms_per_sample), which differ from run to run."""
    if isinstance(obj, dict):
        return {k: _without_timing(v) for k, v in obj.items() if k not in ("fit_seconds", "latency_ms_per_sample")}
    if isinstance(obj, list):
        return [_without_timing(v) for v in obj]
    return obj


class _Boom(BaseEstimator):
    """Fails in fit, with a message that must never reach a report."""

    def fit(self, X, y):
        raise ValueError("secret detail")


def test_step7_cv_records_a_failure_by_class_and_stage_only(built_tables, step7_inputs):
    _, _, split = step7_inputs
    table = built_tables[0]["orig_retro"]
    features = sm.feature_set(table.columns, "pre_d3")["features"]
    res, oof = sm.step7_cv(table, split, features, _Boom(), n_jobs=1)
    assert res == {"error": "ValueError", "stage": "fit"}
    assert len(oof) == 0 and list(oof.columns) == OOF_COLUMNS


# ---------------------------------------------------------------------------
# Brief item 6: per-person tuning
# ---------------------------------------------------------------------------
def test_personal_offset_gain_is_positive_when_people_carry_their_own_bias():
    res = sm.personal_tuning(_oof(bias_sd=1.5), 0.5, ns=(30,), n_boot=200, seed=42)
    offset = res["by_n"]["30"]["variants"]["offset"]
    assert offset["gain_vs_general"]["mean"] > 0
    assert offset["bootstrap_gain"]["p50"] > 0


def test_personal_offset_gain_is_small_without_a_person_bias():
    res = sm.personal_tuning(_oof(bias_sd=0.0), 0.5, ns=(30,), n_boot=200, seed=42)
    assert abs(res["by_n"]["30"]["variants"]["offset"]["gain_vs_general"]["mean"]) < 0.03


def test_personal_tuning_suppresses_the_pooled_values_of_a_tiny_oof():
    res = sm.personal_tuning(_oof(n_people=2, rows=14), 0.5, ns=(10,), min_later=1, n_boot=20)
    block = res["by_n"]["10"]
    assert block["n_people"] == "suppressed" and block["n_later_rows_main"] == "suppressed"
    assert block["variants"]["general"]["main"]["balanced_accuracy"] == sm._suppressed()
    assert block["variants"]["offset"]["bootstrap_gain"] == sm._suppressed()


def test_personal_tuning_hides_n_people_when_the_people_left_out_are_one_to_k_minus_one():
    oof = _oof(n_people=15, rows=40)
    short = oof["group_id"].isin([_person_id(p) for p in range(3)])  # three people keep 5 rows: left out at N = 10
    position = oof.groupby("group_id").cumcount()
    block = sm.personal_tuning(oof[~(short & (position >= 5))], 0.5, ns=(10,), n_boot=20)["by_n"]["10"]
    assert block["n_people"] == "suppressed"  # 12 kept, 3 left out
    full = sm.personal_tuning(_oof(n_people=15, rows=40), 0.5, ns=(10,), n_boot=20)["by_n"]["10"]
    assert full["n_people"] == 15


def test_personal_tuning_hides_the_one_class_count_when_the_other_side_is_one_to_k_minus_one():
    oof = _oof(n_people=15, rows=40)
    people = [_person_id(p) for p in range(15)]
    position = oof.groupby("group_id").cumcount().to_numpy()
    first = position < 10  # the calibration rows of N = 10
    oof.loc[oof["group_id"].isin(people[:12]).to_numpy() & first, "y"] = 1  # 12 people: one class in calibration
    both = oof["group_id"].isin(people[12:]).to_numpy() & first  # 3 people: both classes in calibration
    oof.loc[both, "y"] = position[both] % 2
    block = sm.personal_tuning(oof, 0.5, ns=(10,), n_boot=20)["by_n"]["10"]
    assert block["n_people_one_class_cal"] == "suppressed"  # 12 one-class, 3 with both: the 3 would reveal the 12


def test_bootstrap_gain_needs_k_kept_people():
    rng = np.random.default_rng(0)
    person = np.repeat(np.arange(10), 27)
    y, pred, pred_general = (rng.integers(0, 2, person.size) for _ in range(3))
    assert sm._bootstrap_gain(person, y, pred, pred_general, 9, 50, 42) == sm._suppressed()
    assert sm._bootstrap_gain(person, y, pred, pred_general, 10, 50, 42) != sm._suppressed()


def test_personal_tuning_output_holds_no_person_id_and_no_timestamp():
    oof = _oof(bias_sd=1.5)
    dumped = json.dumps(sm.personal_tuning(oof, 0.5, ns=(10, 30), n_boot=50))
    for p in range(20):
        assert not re.search(rf"(?<![\d.]){_person_id(p)}(?![\d.])", dumped)
    assert "2026" not in dumped


# ---------------------------------------------------------------------------
# Brief item 7: the test people are never used
# ---------------------------------------------------------------------------
def test_run_step7_is_unchanged_when_the_test_people_hold_garbage(step7_inputs, monkeypatch, tmp_path):
    raw, raw7, split = step7_inputs
    monkeypatch.setattr(sm, "REPORTS", tmp_path)  # no model_comparison.json: the context is None in both runs
    kw = {"ns": (10, 20), "n_boot": 50, "c_sensitivity": (1.0,), "n_jobs": 1}
    test_people = split.loc[split["part"] == "test", "group_id"]
    raw_g, raw7_g = raw.copy(), raw7.copy()
    in_test = raw_g["group_id"].isin(test_people)
    raw_g.loc[in_test, "arousal"] = 100 - raw_g.loc[in_test, "arousal"]  # flipped label
    numeric = [c for c in raw_g.select_dtypes("number").columns
               if c not in ("event_idx", "group_id", "i_group", "folder_key", "arousal")]
    raw_g.loc[in_test, numeric] = 1e6
    in_test7 = raw7_g["event_idx"].isin(raw.loc[in_test, "event_idx"])
    raw7_g.loc[in_test7, [c for c in raw7_g.columns if c != "event_idx"]] = 1e6
    base = _without_timing(sm.run_step7(raw, raw7, split, **kw))
    garbage = _without_timing(sm.run_step7(raw_g, raw7_g, split, **kw))
    assert json.dumps(base, sort_keys=True, default=str) == json.dumps(garbage, sort_keys=True, default=str)


def test_step7_tables_drop_the_test_people_and_refuse_a_person_listed_twice(step7_inputs, built_tables):
    raw, raw7, split = step7_inputs
    tables, counts = built_tables
    test_people = set(split.loc[split["part"] == "test", "group_id"])
    fold_people = set(split.loc[split["part"].str.startswith("fold"), "group_id"])
    assert all(set(t["group_id"]) <= fold_people and not set(t["group_id"]) & test_people for t in tables.values())
    same_rows = sorted(tables["orig_retro"]["event_idx"])
    assert all(sorted(t["event_idx"]) == same_rows for t in tables.values())
    assert counts["people_test_dropped"] == sm._count(len(test_people & set(raw["group_id"])))
    assert counts["people_not_in_split"] == 0
    with pytest.raises(ValueError):
        sm.step7_tables(raw, raw7, pd.concat([split, split.iloc[:1]]))


# ---------------------------------------------------------------------------
# Variants, causal differences and the unit check
# ---------------------------------------------------------------------------
def test_step7_variants_keep_their_order_tables_and_estimators(built_tables):
    tables, _ = built_tables
    variants = sm.step7_variants(tables, ["ACC", "HRM", "HRM_RAW", "PRESSURE", "LIGHT", "GRAV", "PEDOMETER"],
                                 (0.03, 1.0), 42)
    assert list(variants) == ["final_pre_d3", "full_causal_retro", "app_full", "app_field", "lite_raw", "lite_retro",
                              "app_lite", "app_lite_l1_C0.03", "app_lite_l1_C1"]
    assert variants["final_pre_d3"]["table"] == "orig_retro" and variants["full_causal_retro"]["table"] == "causal_retro"
    assert variants["app_full"]["table"] == "causal_causal" and variants["app_lite"]["table"] == "orig_causal"
    assert variants["lite_raw"]["hr"] is None and variants["lite_raw"]["motion"] is None
    assert variants["lite_retro"]["hr"] == list(sf.APP_LITE_HR)
    assert variants["lite_retro"]["motion"] == list(sf.APP_LITE_MOTION)
    assert f"{sf.APP_LITE_FEATURES[0]}_pdev" in variants["app_lite"]["features"]
    assert not [c for c in variants["app_full"]["features"] if c.startswith("lite_")]
    assert variants["app_full"]["note"].endswith("(sensors: ACC, HRM, HRM_RAW, PRESSURE, LIGHT, GRAV, PEDOMETER)")
    assert variants["final_pre_d3"]["estimator"].get_params()["C"] == 0.1
    assert variants["app_lite_l1_C0.03"]["estimator"].get_params()["C"] == 0.03
    no_gyro = sm.step7_variants(tables, [s for s in sm.STEP7_SENSORS if s != "GYR"], (), 42)
    assert not [c for c in no_gyro["app_full"]["features"] if c.startswith("motion_gyro_")]


def test_causal_diff_report_compares_only_changed_non_pdev_features(step7_inputs):
    raw, _, _ = step7_inputs
    orig = sm.prepare_step4(raw)[0]
    causal = orig.copy()
    causal["hrm_v1_mean_pre"] = causal["hrm_v1_mean_pre"] * 2  # the same order, a different spread
    rep = sm.causal_diff_report(orig, causal, ["hrm_v1_mean_pre", "light_mean_pre", "hrm_v1_mean_pre_pdev"])
    assert set(rep["features"]) == {"hrm_v1_mean_pre"}
    entry = rep["features"]["hrm_v1_mean_pre"]
    assert entry["spearman"] == 1.0 and entry["matters"] is True
    assert rep["n_compared"] == 1 and rep["n_matters"] == 1


def test_causal_diff_report_hides_n_when_a_few_rows_are_left_out(step7_inputs):
    raw, _, _ = step7_inputs
    orig = sm.prepare_step4(raw)[0]
    assert orig["hrm_v1_mean_pre"].notna().all()  # the rows blanked below are the only missing values
    full = orig.copy()
    full["hrm_v1_mean_pre"] = full["hrm_v1_mean_pre"] * 2
    assert sm.causal_diff_report(orig, full, ["hrm_v1_mean_pre"])["features"]["hrm_v1_mean_pre"]["n"] == len(orig)
    blanked = full.copy()
    blanked.loc[blanked.index[:3], "hrm_v1_mean_pre"] = np.nan  # 3 rows left out: N - n = 3, in 1..K-1
    entry = sm.causal_diff_report(orig, blanked, ["hrm_v1_mean_pre"])["features"]["hrm_v1_mean_pre"]
    assert entry["n"] == sm._suppressed()
    assert entry["spearman"] == 1.0 and entry["matters"] is True  # the other statistics stay


def test_lite_quality_suppresses_a_nan_share_that_rests_on_three_rows():
    n = 60
    table = pd.DataFrame({c: np.ones(n) for c in sf.APP_LITE_FEATURES})
    table["group_id"] = [_person_id(i % 20) for i in range(n)]
    table["lite_err"] = 0
    table.loc[:2, "lite_hr_mean_pre"] = np.nan  # 3 NaN rows: suppressed
    quality = sm.lite_quality(table)
    assert quality["nan_frac"]["lite_hr_mean_pre"] == sm._suppressed()
    assert quality["nan_frac"]["lite_mv_mean_pre"] == 0.0  # no NaN: a rate of 0 is shown


def test_lite_quality_reports_nan_shares_error_rows_and_the_unit_check(built_tables):
    tables, _ = built_tables
    quality = sm.lite_quality(tables["orig_retro"])
    assert set(quality["nan_frac"]) == set(sf.APP_LITE_FEATURES)
    assert all(share == sm._suppressed() or 0 <= share <= 1 for share in quality["nan_frac"].values())
    assert quality["lite_err_rows"] == 0
    assert 9 < quality["acc_magnitude_median_pre"]["p50"] < 10.5
    assert quality["acc_unit_check"].startswith("m/s²")


# ---------------------------------------------------------------------------
# Brief item 8: the report writer leaks no row values and keeps the verdict placeholder
# ---------------------------------------------------------------------------
def test_write_step7_report_holds_no_row_value_and_keeps_the_verdict_placeholder(step7_inputs, monkeypatch, tmp_path):
    raw, raw7, split = step7_inputs
    raw = raw.copy()
    raw.loc[raw.index[3], "hrm_v1_mean_pre"] = 4321.987  # one distinctive value in one row
    monkeypatch.setattr(sm, "REPORTS", tmp_path)
    rep = sm.run_step7(raw, raw7, split, ns=(10,), n_boot=50, c_sensitivity=(1.0,), n_jobs=1)
    json_path, md_path = sm.write_step7_report(rep, "step7_test")
    assert json.loads(json_path.read_text())["experiment"].startswith("step7 app models")
    ids = {int(_person_id(p)) for p in range(STEP7_PEOPLE)}
    for path in (json_path, md_path):
        body = path.read_text()
        tokens = {int(t) for t in re.findall(r"(?<![\d.])\d+(?![\d.])", body)}  # integer tokens only
        assert not ids & tokens, path.name
        assert "4321.987" not in body and "secret" not in body and "2026" not in body
    assert sm._STEP7_VERDICT_TODO in md_path.read_text()
    _, md_path = sm.write_step7_report(rep, "step7_test", verdict=["Line one.", "Line two."])
    assert "Line two." in md_path.read_text() and sm._STEP7_VERDICT_TODO not in md_path.read_text()
    assert list(sm.step7_table(rep).columns) == list(sm._STEP7_COLUMNS)
    assert len(sm.step7_table(rep)) == 8
    assert len(sm.step7_tuning_table(rep)) == 4 * 1 * 4  # four tuned models (app_field included), one N, four variants


# ---------------------------------------------------------------------------
# Brief item 9: the notebook twin shows no rows
# ---------------------------------------------------------------------------
def test_step7_notebook_twin_cell_shows_no_rows():
    if not TWIN_CELL.exists():
        pytest.skip("the step 7 twin cell is not in the scratchpad")
    assert tnr.nt.row_output_problems(TWIN_CELL.read_text(encoding="utf-8")) == []


def test_step7_units_notebook_twin_cell_shows_no_rows():
    if not UNITS_CELL.exists():
        pytest.skip("the step 7 units twin cell is not in the scratchpad")
    assert tnr.nt.row_output_problems(UNITS_CELL.read_text(encoding="utf-8")) == []


# ---------------------------------------------------------------------------
# app_field: the Galaxy Watch 8 set (probe 2026-11-25): no HRM feature, the total step gain, one pressure column
# ---------------------------------------------------------------------------
_FIELD_NAMES = ["hrm_v1_mean_pre", "hrm_v1_mean_pre_pdev", "cov_HRM_pre", "cov_HRM_pre_pdev", "gapmax_HRM_pre_s",
                "gapmax_HRM_pre_s_pdev", "cov_HRM_RAW_pre", "gapmax_HRM_RAW_pre_s", "ppg_hr_mean_pre", "ppg_rmssd_pre",
                "ppg_rmssd_pre_pdev", "ped_steps_gain_pre", "ped_steps_gain_pre_pdev", "ped_walking_steps_gain_pre",
                "ped_running_steps_gain_pre", "ped_distance_gain_pre", "ped_calories_gain_pre", "pressure_v1_slope_pre",
                "pressure_v1_slope_pre_pdev", "pressure_v2_slope_pre", "pressure_v2_range_all", "cov_PRESSURE_pre",
                "gapmax_PRESSURE_pre_s", "motion_linmag_mean_pre", "motion_gyro_mean_pre", "light_mean_pre", "cov_ACC_pre"]
_FIELD_NO_PRESSURE = ["cov_HRM_RAW_pre", "gapmax_HRM_RAW_pre_s", "ppg_hr_mean_pre", "ppg_rmssd_pre", "ppg_rmssd_pre_pdev",
                      "ped_steps_gain_pre", "ped_steps_gain_pre_pdev", "cov_PRESSURE_pre", "gapmax_PRESSURE_pre_s",
                      "motion_linmag_mean_pre", "motion_gyro_mean_pre", "light_mean_pre", "cov_ACC_pre"]


def test_app_field_features_drops_hrm_and_all_but_one_pressure_column():
    assert sm.app_field_features(_FIELD_NAMES, None) == _FIELD_NO_PRESSURE
    with_v1 = [c for c in _FIELD_NAMES if c in _FIELD_NO_PRESSURE or c.startswith("pressure_v1_")]
    assert sm.app_field_features(_FIELD_NAMES, "v1") == with_v1
    assert not [c for c in sm.app_field_features(_FIELD_NAMES, "v1") if c.startswith("pressure_v2")]


def test_step7_variants_hold_app_field_after_app_full_with_the_ppg_heart_rate(built_tables):
    tables, _ = built_tables
    variants = sm.step7_variants(tables, None, (), 42, pressure_col="v1")
    names = list(variants)
    assert names[names.index("app_full") + 1] == "app_field"
    field = variants["app_field"]
    assert field["table"] == "causal_causal" and field["estimator"].get_params()["C"] == 0.1
    assert not [c for c in field["features"] if c.startswith(("hrm_", "cov_HRM_pre", "gapmax_HRM_pre_s"))]
    assert set(field["features"]) <= set(variants["app_full"]["features"])
    pressure = [c for c in field["features"] if c.startswith("pressure_")]
    assert pressure and all(c.startswith("pressure_v1_") for c in pressure)
    assert field["hr"] == ["ppg_hr_mean_pre", "ppg_rmssd_pre"]
    assert field["motion"] == [c for c in field["features"] if sm._is_motion(c)] and field["motion"]
    assert "no HRM" in field["note"] and field["note"].endswith("pressure column v1")
    no_pressure = sm.step7_variants(tables, None, (), 42, pressure_col=None)["app_field"]
    assert not [c for c in no_pressure["features"] if c.startswith("pressure_")]
    assert no_pressure["note"].endswith("pressure column none")


def test_run_step7_fits_app_field_and_tunes_it_with_the_pressure_column_passed_through(step7_inputs, monkeypatch,
                                                                                     tmp_path):
    raw, raw7, split = step7_inputs
    monkeypatch.setattr(sm, "REPORTS", tmp_path)  # no model_comparison.json: the context is None
    rep = sm.run_step7(raw, raw7, split, ns=(10,), n_boot=50, c_sensitivity=(1.0,), n_jobs=1, pressure_col="v1")
    field = rep["variants"]["app_field"]
    assert "error" not in field
    assert rep["app_field_pressure_col"] == "v1" and rep["app_field_excluded"] == list(sm.APP_FIELD_EXCLUDE)
    pressure = [c for c in field["features"] if c.startswith("pressure_")]
    assert pressure and all(c.startswith("pressure_v1_") for c in pressure)
    assert "by_n" in rep["personal_tuning"]["app_field"]


# ---------------------------------------------------------------------------
# sensor_level_report: the unit check (aggregates only; the synthetic tree has 10 people, K = 10)
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def level_tree(tmp_path_factory):
    root = tmp_path_factory.mktemp("sensor_levels") / "root"
    _feature_tree(root)
    return root


def test_sensor_level_report_holds_the_unit_medians_and_no_person_path_or_row(level_tree):
    rep = sm.sensor_level_report(level_tree)
    assert rep["n_sampled"] == 59  # 60 events; the tiny pickle is not a candidate
    assert sorted(rep["pressure"]) == ["v1", "v2", "v3", "v4"]
    v1 = rep["pressure"]["v1"]
    assert set(v1) == {"n_windows", "p05", "p25", "p50", "p75", "p95", "iqr"}
    # 57 windows of 59 sampled (the corrupt pickle and the bad ACC window are errors): the gap of 2 hides the count
    assert v1["n_windows"] == "suppressed"
    assert 1014.0 <= v1["p05"] and v1["p95"] <= 1015.0 and abs(v1["p50"] - 1014.5) < 0.05
    assert 0 <= v1["iqr"] < 0.05  # the quantiles run over windows: each window's median is nearly the same
    assert rep["gyr_mag_median"]["n_windows"] == "suppressed" and rep["gyr_mag_median"]["p50"] < 0.1
    assert 9.5 < rep["acc_mag_median"]["p50"] < 10.1 and 9.5 < rep["grav_mag_median"]["p50"] < 10.1
    assert rep["light_median"]["n_windows"] == "suppressed"  # 56 windows: one has no LIGHT, a gap of 3
    assert 95 < rep["light_median"]["p50"] < 105
    assert rep["n_errors"] == {"total": "suppressed"}  # two errors: below K, so only the total
    dumped = json.dumps(rep)
    assert not [s for s in _leak_strings() if s in dumped]
    assert str(level_tree) not in dumped and "data.pkl" not in dumped


def test_sensor_level_report_suppresses_every_block_below_k_people(tmp_path):
    root = tmp_path / "root"
    _feature_tree(root, people=FEATURE_PEOPLE[:5])  # five people: below K
    rep = sm.sensor_level_report(root)
    blocks = [rep["gyr_mag_median"], rep["acc_mag_median"], rep["grav_mag_median"], rep["light_median"],
              *rep["pressure"].values()]
    assert rep["pressure"] and all(block == sm._suppressed() for block in blocks)


def test_level_block_shows_n_windows_only_when_the_sampled_gap_is_zero_or_at_least_k():
    pairs = [(_person_id(i % 12), float(i)) for i in range(30)]  # 30 windows, 12 people
    assert sm._level_block(pairs, 30)["n_windows"] == 30
    assert sm._level_block(pairs, 35)["n_windows"] == "suppressed"  # 5 sampled windows without the statistic
    assert sm._level_block(pairs, 40)["n_windows"] == 30  # a gap of K is fine
    assert sm._level_block(pairs, 35)["p50"] == sm._level_block(pairs, 30)["p50"]  # the quantiles stay


# ---------------------------------------------------------------------------
# The Step 7 verdict constant: the verdict file, verbatim (one item per non-empty line)
# ---------------------------------------------------------------------------
def test_step7_verdict_constant_is_the_verdict_file_verbatim():
    assert isinstance(sm.STEP7_VERDICT, list) and all(isinstance(line, str) for line in sm.STEP7_VERDICT)
    if not VERDICT_FILE.exists():
        pytest.skip("the step 7 verdict file is not in the scratchpad")
    lines = [line for line in VERDICT_FILE.read_text(encoding="utf-8").split("\n") if line.strip()]
    assert sm.STEP7_VERDICT == lines

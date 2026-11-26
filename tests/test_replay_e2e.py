"""End to end: two synthetic persons as zip exports with raw watch minutes, replayed with the app rule, the app_field model,
its filters and the per-person tuning. Synthetic data only, written at run time into pytest folders."""

from __future__ import annotations

import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

import replay_e2e_synth as e2e  # noqa: E402
import safe_ml  # noqa: E402  (the layout and the unit notes of the app model files)
from replay import cli, scoring  # noqa: E402
from replay.config import ReplayConfig  # noqa: E402
from replay.loader import load_recording  # noqa: E402
from replay.model_spec import from_dict  # noqa: E402
from replay.stream import build_stream, to_ns  # noqa: E402
from replay.variants import build_variants  # noqa: E402

PERSON_A, PERSON_B = "person-A", "person-B"
ISO_STAMP = re.compile(r"\d{4}-\d{2}-\d{2}T")
GRACE = pd.Timedelta(minutes=3)  # an alert up to 3 min after a planted span still counts for it
TAIL_END = pd.Timestamp("2026-12-01 10:06", tz="Europe/Warsaw")
PERSONAL = "app_field+mute+persist+cooldown+personal"
GENERAL = "app_field+mute+persist+cooldown"

# The replay settings of the test: the three that another worker changes (gyro_scale, ppg_source, fit_threshold) are
# set here explicitly, so the test does not depend on their defaults. The rule baseline needs 30 valid windows (the
# 08:00-09:00 rest gives about 60) and has no learning period (the synthetic recording starts at its first window).
E2E_CONFIG = {
    "rule": {"learning_days": 0, "refresh_hours": 1, "min_baseline_windows": 30},
    "windows": {"source": "recompute"},
    # every_steps 2: a full run of both persons takes over 4 minutes here; the steps between hold the last values
    "raw": {"hrm_source": "hra", "ppg_source": "ppgr:v1", "gyro_scale": 57.2958, "every_steps": 2},
    "personal": {"n_surveys": 6, "fit_offset": True, "fit_threshold": False},
}

# The 39 app_field base features (docs/model-feature-spec.md, appendix A.2) and their 25 _pdev deviations.
BASE_FEATURES = [
    "motion_linmag_mean_pre", "motion_linmag_std_pre", "motion_linmag_p90_pre",
    "motion_linmag_mean_early", "motion_linmag_std_early", "motion_linmag_p90_early",
    "motion_active_frac_pre", "motion_active_frac_early",
    "motion_gyro_mean_pre", "motion_gyro_std_pre", "motion_gyro_mean_early", "motion_gyro_std_early",
    "motion_wrist_z_mean_pre", "motion_wrist_z_std_pre", "motion_wrist_z_mean_early", "motion_wrist_z_std_early",
    "ppg_hr_mean_pre", "ppg_hr_std_pre", "ppg_sdnn_pre", "ppg_rmssd_pre", "ppg_pnn50_pre",
    "ppg_valid_ibi_frac_pre", "ppg_n_beats_pre",
    "pressure_v1_slope_pre", "light_mean_pre", "light_std_pre", "ped_steps_gain_pre",
    "cov_ACC_pre", "cov_GYR_pre", "cov_GRAV_pre", "cov_HRM_RAW_pre", "cov_PRESSURE_pre", "cov_LIGHT_pre",
    "gapmax_ACC_pre_s", "gapmax_GYR_pre_s", "gapmax_GRAV_pre_s", "gapmax_HRM_RAW_pre_s", "gapmax_PRESSURE_pre_s",
    "gapmax_LIGHT_pre_s",
]
PDEV_BASES = [f for f in BASE_FEATURES if f.startswith(("motion_", "ppg_", "pressure_", "ped_"))]
MOTION_BASES = [f for f in BASE_FEATURES if f.startswith("motion_")]
HR_COLS = ["ppg_hr_mean_pre", "ppg_rmssd_pre"]
# Rest medians of the 16 motion features, measured on the synthetic rest of person B (08:10-08:45): the imputation.
REST_MOTION = {
    "motion_active_frac_early": 0.0, "motion_active_frac_pre": 0.0,
    "motion_gyro_mean_early": 0.913, "motion_gyro_mean_pre": 0.9128,
    "motion_gyro_std_early": 0.3865, "motion_gyro_std_pre": 0.3857,
    "motion_linmag_mean_early": 0.0805, "motion_linmag_mean_pre": 0.0803,
    "motion_linmag_p90_early": 0.126, "motion_linmag_p90_pre": 0.1257,
    "motion_linmag_std_early": 0.034, "motion_linmag_std_pre": 0.0338,
    "motion_wrist_z_mean_early": 1.0, "motion_wrist_z_mean_pre": 1.0,
    "motion_wrist_z_std_early": 0.0, "motion_wrist_z_std_pre": 0.0,
}
# The HR-excess regression. Measured on the synthetic windows: at steady exercise motion_linmag_mean_pre is 5.74 m/s^2
# and the pulse-derived HR 140 bpm; at rest it is 0.08 and the HR 72 bpm. So coef = (140 - 72) / (5.74 - 0.08) = 12.0
# puts the predicted HR of steady exercise on the measured one, and the excess of a rest or exercise step is about 0.
# The rest pulse RMSSD is about 50 ms, the intercept of its regression. Its coefficients are 0: the exercise
# already lowers the RMSSD, so a weight on it would push the exercise towards an alert.
HR_SLOPE = 12.0
HR_INTERCEPT = 72.0
RMSSD_INTERCEPT = 50.0
HR_EXCESS_SCALE = 10.0  # bpm per unit of z
INTERCEPT = -3.5  # rest (excess 0): logit -3.5, p 0.03; a stress window (+25 bpm excess): logit +5.25, p 0.99
HR_EXCESS_WEIGHT = 3.5  # per unit of z, so 0.35 per bpm of excess


@dataclass
class Run:
    """One person's replay: the recording, the decision grid and the alerts of every variant."""

    rec: object
    stream: pd.DataFrame
    variants: dict
    events: dict


def app_field_model(name: str = "app_field") -> dict:
    """An app_field model file in the layout of safe_ml.app_model_spec. Only the pulse HR excess carries weight; every
    other input has coefficient 0, a plain scaler and the imputation of its scaler mean."""
    inputs = [*BASE_FEATURES, *(f"{f}_pdev" for f in PDEV_BASES)]
    order = [*inputs, *(f"{h}_excess" for h in HR_COLS)]
    coef = np.zeros(len(order))
    coef[order.index("ppg_hr_mean_pre_excess")] = HR_EXCESS_WEIGHT
    scale = np.ones(len(order))
    scale[-len(HR_COLS):] = HR_EXCESS_SCALE
    return {
        "format": "thelpy-arousal-logreg", "format_version": 1, "model": name, "version": "e2e",
        "input_features": inputs, "feature_order": order, "input_units": safe_ml._app_input_units(inputs),
        "impute_median": np.zeros(len(order)).tolist(), "scaler_mean": np.zeros(len(order)).tolist(),
        "scaler_scale": scale.tolist(), "coef": coef.tolist(), "intercept": INTERCEPT, "threshold": 0.5,
        "hr_excess": {
            "hr_cols": HR_COLS, "motion_cols": MOTION_BASES,
            "motion_impute": {m: REST_MOTION[m] for m in MOTION_BASES},
            "regressions": {
                "ppg_hr_mean_pre": {"intercept": HR_INTERCEPT,
                                    "coef": {m: (HR_SLOPE if m == "motion_linmag_mean_pre" else 0.0)
                                             for m in MOTION_BASES}},
                "ppg_rmssd_pre": {"intercept": RMSSD_INTERCEPT, "coef": {m: 0.0 for m in MOTION_BASES}},
            },
        },
        "person_baseline": {"suffix": "_pdev", "method": safe_ml._APP_BASELINE_METHOD, "min_prior": 5,
                            "columns": PDEV_BASES},
    }


@pytest.fixture(scope="module")
def e2e_root(tmp_path_factory):
    """Person A (typical) and person B (high resting heart rate) as zip exports under one input folder."""
    root = tmp_path_factory.mktemp("e2e") / "field"
    truth = {
        PERSON_A: e2e.write_e2e_person(root / PERSON_A, "typical", seed=101),
        PERSON_B: e2e.write_e2e_person(root / PERSON_B, "high_rest", seed=202),
    }
    return root, truth


@pytest.fixture(scope="module")
def replayed(e2e_root):
    """Every variant's alerts for both persons, computed once."""
    root, truth = e2e_root
    cfg = ReplayConfig.from_dict(E2E_CONFIG)
    variants = build_variants(cfg, {"app_field": from_dict(app_field_model())})
    runs = {}
    for person in (PERSON_A, PERSON_B):
        rec = load_recording(root / person)
        stream = build_stream(rec, cfg)
        runs[person] = Run(rec, stream, {v.name: v for v in variants},
                           {v.name: v.events(rec, stream) for v in variants})
    return cfg, runs, truth


def _at(hhmm: str) -> pd.Timestamp:
    return pd.Timestamp(f"2026-12-01 {hhmm}", tz="Europe/Warsaw").tz_convert("UTC")


def _alerts(run: Run, variant: str) -> pd.DatetimeIndex:
    return pd.DatetimeIndex(run.events[variant]["t"])


def _in(times: pd.DatetimeIndex, start: pd.Timestamp, end: pd.Timestamp) -> np.ndarray:
    return np.asarray((times >= start) & (times < end))


def _per_span(times: pd.DatetimeIndex, spans) -> list[int]:
    """Alerts in [start, end + GRACE) of each planted span."""
    return [int(_in(times, start, end + GRACE).sum()) for start, end in spans]


# 1-5. person A -------------------------------------------------------------------------------------------------------


def test_rule_fires_in_each_stress_and_the_tail_but_not_in_the_exercise(replayed):
    _, runs, truth = replayed
    times = _alerts(runs[PERSON_A], "rule")
    for start, end in truth[PERSON_A].stress:
        assert _in(times, start, end + GRACE).any(), f"no rule alert in the stress {start} - {end}"
    tail_start, tail_end = _at("09:55"), _at("10:06")
    assert _in(times, tail_start, tail_end).any(), "the rule does not fire in the post-exercise tail"
    assert not _in(times, _at("09:40"), _at("09:55")).any(), "the rule alerts during the exercise"


def test_app_field_fires_in_each_stress_and_the_tail_but_not_in_the_exercise(replayed):
    _, runs, truth = replayed
    times = _alerts(runs[PERSON_A], "app_field")
    counts = _per_span(times, truth[PERSON_A].stress)
    assert all(count >= 1 for count in counts), f"stress episodes without an alert: {counts}"
    assert not _in(times, _at("09:40"), _at("09:55")).any(), "app_field alerts during the exercise"
    assert _in(times, _at("09:55"), TAIL_END).any(), "no post-exercise false alarm (the failure the plan warns about)"
    planted = [*truth[PERSON_A].stress, (_at("09:40"), _at("09:55")), (_at("09:55"), TAIL_END)]
    outside = [t for t in times if not any(start <= t < end + GRACE for start, end in planted)]
    assert outside == [], f"alerts outside the planted spans: {len(outside)}"


def test_app_field_with_mute_has_no_tail_alert_and_keeps_every_stress(replayed):
    _, runs, truth = replayed
    times = _alerts(runs[PERSON_A], "app_field+mute")
    assert not _in(times, _at("09:55"), TAIL_END).any(), "the mute did not hold the tail"
    assert all(count >= 1 for count in _per_span(times, truth[PERSON_A].stress))


def test_persistence_and_cooldown_leave_one_alert_per_stress_and_fewer_in_total(replayed):
    _, runs, truth = replayed
    filtered = _alerts(runs[PERSON_A], GENERAL)
    assert _per_span(filtered, truth[PERSON_A].stress) == [1, 1, 1]
    assert len(filtered) < len(_alerts(runs[PERSON_A], "app_field"))


def test_the_rule_fires_in_the_tail_where_the_muted_model_does_not(replayed):
    _, runs, _ = replayed
    rule = _alerts(runs[PERSON_A], "rule")
    muted = _alerts(runs[PERSON_A], "app_field+mute")
    assert _in(rule, _at("09:55"), TAIL_END).any()
    assert not _in(muted, _at("09:55"), TAIL_END).any()


# 6-7. person B: the biased resting heart rate and its personal tuning ------------------------------------------------


def _hits(times: pd.DatetimeIndex, refs: pd.Series) -> np.ndarray:
    """The survey rule of the tool: an alert from hit_before_min before ref_at to hit_after_min after it."""
    events = np.sort(to_ns(times))
    before = pd.Timedelta(minutes=10).value
    after = pd.Timedelta(minutes=3).value
    return scoring._flagged(events, to_ns(refs), before, after)


def test_personal_tuning_removes_most_rest_false_alarms_of_a_biased_person(replayed):
    _, runs, _ = replayed
    run = runs[PERSON_B]
    personal = run.variants[PERSONAL]
    fit_time = personal.base.fit_time[PERSON_B]
    assert fit_time is not None, "person B was not tuned"
    surveys = scoring.label_surveys(run.rec.surveys)
    after = surveys[(surveys["trigger"] == "RANDOM") & (surveys["ref_at"] - pd.Timedelta(minutes=10) > fit_time)]
    rest = after[after["arousal"] < 50]
    stress = after[after["arousal"] > 50]
    general = _hits(_alerts(run, GENERAL), rest["ref_at"])
    tuned = _hits(_alerts(run, PERSONAL), rest["ref_at"])
    assert general.sum() >= 3, f"the biased person has only {general.sum()} rest false alarms without tuning"
    assert tuned.sum() < general.sum(), "the personal tuning did not reduce the rest false alarms"
    assert _hits(_alerts(run, PERSONAL), stress["ref_at"]).all(), "a stress survey after tuning is missed"


def test_personal_and_general_variants_agree_before_the_tuning_point(replayed):
    _, runs, _ = replayed
    run = runs[PERSON_B]
    fit_time = run.variants[PERSONAL].base.fit_time[PERSON_B]
    general = run.variants[GENERAL].run(run.rec, run.stream)
    tuned = run.variants[PERSONAL].run(run.rec, run.stream)
    early = general.index <= fit_time
    assert early.any()
    np.testing.assert_array_equal(general.loc[early, "fire"].to_numpy(), tuned.loc[early, "fire"].to_numpy())


def test_the_fitted_offset_of_person_b_is_negative_and_the_threshold_is_the_model_one(replayed):
    _, runs, _ = replayed
    base = runs[PERSON_B].variants[PERSONAL].base
    fitted = base.fitted[PERSON_B]
    assert fitted["offset"] < 0
    assert fitted["threshold"] == pytest.approx(base.model_threshold)


# 8. the command line -------------------------------------------------------------------------------------------------


def _max_list_length(node) -> int:
    if isinstance(node, dict):
        return max([_max_list_length(value) for value in node.values()] + [0])
    if isinstance(node, list):
        return max([len(node)] + [_max_list_length(item) for item in node])
    return 0


def test_the_cli_runs_the_whole_chain_and_leaks_nothing(e2e_root, tmp_path, capsys):
    root, _ = e2e_root
    model_path = tmp_path / "app_field.json"
    model_path.write_text(json.dumps(app_field_model()), encoding="utf-8")
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(E2E_CONFIG), encoding="utf-8")
    out = tmp_path / "out"
    code = cli.main(["run", "--input", str(root), "--model", str(model_path), "--config", str(config_path),
                     "--out", str(out)])
    captured = capsys.readouterr()
    assert code == 0, captured.err
    report = json.loads((out / "replay_report.json").read_text(encoding="utf-8"))
    markdown = (out / "replay_report.md").read_text(encoding="utf-8")
    for question in ("Q1", "Q2", "Q3", "Q4", "Q5", "Q6", "Q7", "Q8"):
        assert question in report, f"{question} is missing from the report"
    assert _max_list_length(report) <= 20
    for text in (json.dumps(report), markdown, captured.out, captured.err):
        assert not ISO_STAMP.search(text), "an ISO timestamp leaked"
        assert PERSON_A not in text and PERSON_B not in text, "a person folder name leaked"

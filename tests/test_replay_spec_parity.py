"""Model files from the training code (safe_ml.app_model_spec) against the replay scorer and the reference scorer
(safe_ml.score_from_spec): the feature lists of docs/model-feature-spec.md appendix A, the layout of the written
file, and the unit notes. Models are fitted on synthetic numbers only; nothing is read from data/."""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

import safe_ml  # noqa: E402
import sensor_features as sf  # noqa: E402
from replay import features  # noqa: E402
from replay.config import RawCfg, ReplayConfig  # noqa: E402
from replay.model_spec import from_dict, load_model, logits, unit_notes  # noqa: E402
from replay.raw_features import known_names  # noqa: E402

SEGMENTS = ("pre", "early")
SENSORS_6 = ("ACC", "GYR", "GRAV", "HRM_RAW", "PRESSURE", "LIGHT")
PPG_STATS = ("hr_mean", "hr_std", "sdnn", "rmssd", "pnn50", "valid_ibi_frac", "n_beats")
PDEV_PREFIXES = ("motion_", "ppg_", "pressure_", "ped_")

# A.2 app_field: the Galaxy Watch 8 reproducible set (39 base features).
APP_FIELD_BASE = [
    *(f"motion_linmag_{stat}_{seg}" for stat in ("mean", "std", "p90") for seg in SEGMENTS),
    *(f"motion_active_frac_{seg}" for seg in SEGMENTS),
    *(f"motion_gyro_{stat}_{seg}" for stat in ("mean", "std") for seg in SEGMENTS),
    *(f"motion_wrist_z_{stat}_{seg}" for stat in ("mean", "std") for seg in SEGMENTS),
    *(f"ppg_{stat}_pre" for stat in PPG_STATS),
    "pressure_v1_slope_pre",
    "light_mean_pre", "light_std_pre",
    "ped_steps_gain_pre",
    *(f"cov_{sensor}_pre" for sensor in SENSORS_6),
    *(f"gapmax_{sensor}_pre_s" for sensor in SENSORS_6),
]
# A.3 app_full: app_field plus the Samsung HR and the other pressure columns (46 base features).
APP_FULL_BASE = [
    *APP_FIELD_BASE,
    "hrm_v1_mean_pre", "hrm_v1_std_pre", "cov_HRM_pre", "gapmax_HRM_pre_s",
    "pressure_v2_slope_pre", "pressure_v3_slope_pre", "pressure_v4_slope_pre",
]
# A.4 app_lite: the 20 model inputs of sensor_features (9 motion, 11 beats).
APP_LITE_BASE = list(sf.APP_LITE_FEATURES)
MOTION_BASE = [c for c in APP_FIELD_BASE if c.startswith("motion_")]  # 16
LITE_MOTION = [c for c in APP_LITE_BASE if c.startswith("lite_mv_") and c != "lite_mv_cov_pre"]  # 8

APP_FIELD_PDEV = [f"{c}_pdev" for c in APP_FIELD_BASE if c.startswith(PDEV_PREFIXES)]  # 25
APP_FULL_PDEV = [f"{c}_pdev" for c in APP_FULL_BASE if c.startswith((*PDEV_PREFIXES, "hrm_v1_"))]  # 30
APP_LITE_PDEV = [f"{c}_pdev" for c in APP_LITE_BASE]  # 20

# Per model: its base and _pdev inputs, the HR columns of the excess step and the motion columns that explain them.
MODELS = {
    "app_field": {"base": APP_FIELD_BASE, "pdev": APP_FIELD_PDEV,
                  "hr": ["ppg_hr_mean_pre", "ppg_rmssd_pre"], "motion": MOTION_BASE},
    "app_full": {"base": APP_FULL_BASE, "pdev": APP_FULL_PDEV,
                 "hr": ["hrm_v1_mean_pre", "ppg_hr_mean_pre", "ppg_rmssd_pre"], "motion": MOTION_BASE},
    "app_lite": {"base": APP_LITE_BASE, "pdev": APP_LITE_PDEV,
                 "hr": ["lite_hr_mean_pre", "lite_rmssd_pre"], "motion": LITE_MOTION},
}


# 1. feature lists -----------------------------------------------------------------------------------------------------


def test_feature_lists_have_the_documented_counts():
    assert (len(APP_FIELD_BASE), len(APP_FIELD_PDEV)) == (39, 25)
    assert (len(APP_FULL_BASE), len(APP_FULL_PDEV)) == (46, 30)
    assert (len(APP_LITE_BASE), len(APP_LITE_PDEV)) == (20, 20)
    assert len(MOTION_BASE) == 16 and len(LITE_MOTION) == 8


def test_base_lists_agree_with_the_training_helpers():
    assert safe_ml.app_full_features(APP_FULL_BASE) == APP_FULL_BASE
    assert safe_ml.app_field_features(APP_FULL_BASE) == APP_FIELD_BASE


def test_every_base_feature_is_known_to_the_replay_tool():
    known = set(known_names(ReplayConfig().raw))
    for name in {*APP_FULL_BASE, *APP_LITE_BASE}:
        assert name in features.REGISTRY or name in known, name


# 2. synthetic rows and fitted models ----------------------------------------------------------------------------------


def _rows(names: list[str], seed: int, hr: list[str], motion: list[str], n: int = 600):
    """Synthetic feature rows. Each column has its own mean in [-5, 80) and spread in [0.1, 20); both come from a fixed
    design seed, so training and test rows share them. The label is a logistic of the first three columns plus noise.
    About 10 % of every column is missing, and a few rows have every motion input or every heart-rate input missing."""
    design = np.random.default_rng(12345)
    means = design.uniform(-5, 80, len(names))
    spreads = design.uniform(0.1, 20, len(names))
    rng = np.random.default_rng(seed)
    values = means + spreads * rng.normal(size=(n, len(names)))
    z = (values - means) / spreads
    logit = 1.5 * (z[:, 0] - 0.7 * z[:, 1] + 0.5 * z[:, 2]) + rng.normal(size=n)
    y = (rng.random(n) < 1.0 / (1.0 + np.exp(-logit))).astype(int)
    values[rng.random(values.shape) < 0.10] = np.nan
    column = {name: i for i, name in enumerate(names)}
    values[:5, [column[c] for c in motion]] = np.nan
    values[5:10, [column[c] for c in hr]] = np.nan
    return pd.DataFrame(values, columns=names), y


def _fit_and_export(name: str, tmp_path: Path) -> dict:
    """Fits the app layout on synthetic rows, exports it with app_model_spec, writes the file under tmp_path and
    reads it back as both the JSON dict and a ModelSpec."""
    setup = MODELS[name]
    names = [*setup["base"], *setup["pdev"]]
    X, y = _rows(names, seed=1, hr=setup["hr"], motion=setup["motion"])
    # L2, not the L1 of the real models: L1 zeroes most weights on these rows (the HR-excess ones included), and a zero
    # weight would hide a mistake in that term. The exported layout is the same.
    estimator = LogisticRegression(l1_ratio=0.0, C=1.0, class_weight="balanced", max_iter=5000, random_state=0)
    pipe = safe_ml._make_pipe(estimator, names, setup["hr"], setup["motion"])
    pipe.fit(X, y)
    fitted = {"pipe": pipe, "features": names, "hr": setup["hr"], "motion": setup["motion"],
              "n_train_rows": len(X), "n_train_people": 30}
    spec = safe_ml.app_model_spec(fitted, threshold=0.51, name=name, version="test")
    path = tmp_path / f"{name}.json"
    path.write_text(json.dumps(spec, indent=2), encoding="utf-8")
    return {"pipe": pipe, "features": names, "hr": setup["hr"], "motion": setup["motion"],
            "spec": json.loads(path.read_text(encoding="utf-8")), "model": load_model(path)}


@pytest.fixture(scope="module")
def fitted(tmp_path_factory):
    return {name: _fit_and_export(name, tmp_path_factory.mktemp(name)) for name in MODELS}


# 3. parity ------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", list(MODELS))
def test_replay_scorer_matches_the_reference_and_the_pipeline(name, fitted):
    entry = fitted[name]
    coef = np.asarray(entry["spec"]["coef"])
    assert np.all(coef != 0), f"{name}: every weight must be non-zero, so every term is compared"
    assert entry["spec"]["hr_excess"] is not None and len(entry["hr"]) >= 2
    X, _ = _rows(entry["features"], seed=2, hr=entry["hr"], motion=entry["motion"])
    replay_p = 1.0 / (1.0 + np.exp(-logits(entry["model"], X)))
    reference_p = safe_ml.score_from_spec(entry["spec"], X)
    pipe_p = entry["pipe"].predict_proba(X)[:, 1]
    diff_reference = float(np.max(np.abs(replay_p - reference_p)))
    diff_pipe = float(np.max(np.abs(replay_p - pipe_p)))
    print(f"{name}: max abs diff replay vs score_from_spec {diff_reference:.3e}, "
          f"replay vs pipeline predict_proba {diff_pipe:.3e}")
    assert diff_reference <= 1e-9, f"{name}: max abs diff vs score_from_spec {diff_reference:.3e}"
    assert diff_pipe <= 1e-9, f"{name}: max abs diff vs pipeline predict_proba {diff_pipe:.3e}"
    threshold = entry["spec"]["threshold"]
    decisions = replay_p >= threshold
    assert decisions.any() and not decisions.all(), name  # the parity covers both decisions
    assert np.array_equal(decisions, pipe_p >= threshold), name
    assert np.array_equal(decisions, reference_p >= threshold), name


@pytest.mark.parametrize("name", list(MODELS))
def test_exported_file_holds_the_layout_the_replay_reads(name, fitted):
    entry = fitted[name]
    model, hr = entry["model"], entry["hr"]
    assert model.version == "test"
    assert model.input_units and model.input_units == entry["spec"]["input_units"]
    bases = [c[: -len("_pdev")] for c in entry["features"] if c.endswith("_pdev")]
    assert model.person_baseline["columns"] == bases
    assert model.feature_order == [*entry["features"], *(f"{h}_excess" for h in hr)]
    assert model.feature_order[-len(hr):] == [f"{h}_excess" for h in hr]


# 4. unit notes --------------------------------------------------------------------------------------------------


def test_app_field_has_no_ppg_note_with_the_decided_sources(fitted):
    assert unit_notes(fitted["app_field"]["model"], RawCfg()) == []
    assert unit_notes(fitted["app_field"]["model"], RawCfg(ppg_source="ppgr:v5")) == []


def test_app_field_notes_a_ppg_source_other_than_the_decided_ones(fitted):
    notes = unit_notes(fitted["app_field"]["model"], RawCfg(ppg_source="ppgr:v1"))
    assert len(notes) == 1 and "raw.ppg_source = ppgr:v1" in notes[0] and "ppgr:v5 as the fallback" in notes[0]


def test_app_field_adds_the_gyroscope_note_when_the_gyro_is_not_in_degrees(fitted):
    notes = unit_notes(fitted["app_field"]["model"], RawCfg(gyro_scale=1.0))
    assert len(notes) == 1 and "gyroscope features are in deg/s but raw.gyro_scale is 1 (" in notes[0]
    notes = unit_notes(fitted["app_field"]["model"], RawCfg(gyro_scale=1.0, ppg_source="ppgr:v1"))
    assert len(notes) == 2
    assert "gyroscope features are in deg/s but raw.gyro_scale is 1 (" in notes[0]
    assert "raw.ppg_source" in notes[1]


def test_app_lite_has_no_unit_notes(fitted):
    assert unit_notes(fitted["app_lite"]["model"], RawCfg()) == []
    assert unit_notes(fitted["app_lite"]["model"], RawCfg(gyro_scale=1.0)) == []


def test_app_full_adds_the_hrm_note(fitted):
    notes = unit_notes(fitted["app_full"]["model"], RawCfg())
    assert len(notes) == 1 and "hrm_ features have no Watch 8 equivalent" in notes[0]
    notes = unit_notes(fitted["app_full"]["model"], RawCfg(ppg_source="ppgr:v1"))
    assert len(notes) == 2 and "hrm_ features have no Watch 8 equivalent" in notes[1]


def test_pressure_note_needs_a_column_other_than_v1(fitted):
    assert not any("pressure_v1" in n for n in unit_notes(fitted["app_full"]["model"], RawCfg()))
    notes = unit_notes(fitted["app_full"]["model"], RawCfg(pressure_column="v2"))
    assert any("pressure_v1 is hPa but raw.pressure_column is v2" in n for n in notes)


def test_bad_person_baseline_suffix_and_input_units_name_their_key(fitted):
    spec = copy.deepcopy(fitted["app_lite"]["spec"])
    spec["person_baseline"]["suffix"] = "_dev"
    with pytest.raises(ValueError, match="person_baseline.suffix"):
        from_dict(spec)
    spec["person_baseline"]["suffix"] = "_pdev"
    assert from_dict(spec).person_baseline["columns"] == fitted["app_lite"]["model"].person_baseline["columns"]
    spec = copy.deepcopy(fitted["app_lite"]["spec"])
    spec["input_units"] = ["lite_mv_"]
    with pytest.raises(ValueError, match="input_units"):
        from_dict(spec)
    spec = copy.deepcopy(fitted["app_lite"]["spec"])
    spec["version"] = 3
    with pytest.raises(ValueError, match="version"):
        from_dict(spec)

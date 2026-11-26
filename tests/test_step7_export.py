"""Step 7 export (SYNTHETIC only): the app-model specs, the numpy reference scoring, the fit on the fold people, the writer
under data/ and the export end to end.

Claude may run this file; it never touches data/. The synthetic inputs are the Step 7 generators of test_step7. The
notebook twin cell is checked from the scratchpad copy, and skipped when that copy is not there.
"""
import inspect
import json
import re
import sys
from pathlib import Path

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
sys.path.insert(0, str(HERE))
import safe_ml as sm  # noqa: E402
import test_no_row_output as tnr  # noqa: E402
from test_safe_ml import _person_id  # noqa: E402
from test_step7 import STEP7_PEOPLE, _raw, _raw7  # noqa: E402

TWIN_CELL = Path("/tmp/claude-1000/-home-orion-Work/5ee652c4-637d-45f6-870c-b190acc53ad7/scratchpad/step7_export_cell.py")


# ---------------------------------------------------------------------------
# Synthetic inputs
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def export_inputs():
    raw = _raw()
    raw7 = _raw7(raw)
    split = sm.make_split(sm.prepare_step4(raw)[0])
    return raw, raw7, split


@pytest.fixture(scope="module")
def tables(export_inputs):
    raw, raw7, split = export_inputs
    return sm.step7_tables(raw, raw7, split)[0]


@pytest.fixture(scope="module")
def step7_report(export_inputs, tmp_path_factory):
    """run_step7 on the synthetic inputs, saved as reports/step7_app_models.json in a temporary folder."""
    raw, raw7, split = export_inputs
    root = tmp_path_factory.mktemp("step7_export")
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(sm, "REPORTS", root / "reports")
        rep = sm.run_step7(raw, raw7, split, ns=(10, 20), n_boot=50, c_sensitivity=(1.0,), n_jobs=1)
        sm.save_report(rep, "step7_app_models")
    return root


# ---------------------------------------------------------------------------
# Brief test 1: the numpy reference equals the pipeline, with and without the HrExcess step
# ---------------------------------------------------------------------------
def test_score_from_spec_matches_the_pipeline_with_and_without_hr_excess(export_inputs, tables):
    _, _, split = export_inputs
    variants = sm.step7_variants(tables, None, (), 42)
    rng = np.random.default_rng(5)
    for name, with_hr in (("app_lite", True), ("lite_raw", False)):
        variant = variants[name]
        table = tables[variant["table"]].copy()
        for c in [*(variant["hr"] or []), *(variant["motion"] or []), variant["features"][0]]:
            table.loc[rng.random(len(table)) < 0.1, c] = np.nan  # NaN in heart rate, motion and another feature
        fitted = sm.fit_app_model(table, split, variant["features"], variant["estimator"], variant["hr"],
                                  variant["motion"])
        spec = sm.app_model_spec(fitted, 0.5, name, "test")
        assert (spec["hr_excess"] is not None) == with_hr
        X = table[variant["features"]]
        assert X.isna().any().any()
        p_ref = sm.score_from_spec(spec, X)
        p_pipe = fitted["pipe"].predict_proba(X)[:, 1]
        assert np.max(np.abs(p_ref - p_pipe)) < 1e-9


# ---------------------------------------------------------------------------
# Brief test 2: the spec is plain JSON, its arrays follow feature_order, the person baseline is listed
# ---------------------------------------------------------------------------
def test_app_model_spec_is_json_ready_and_keeps_the_feature_order(export_inputs, tables):
    _, _, split = export_inputs
    variants = sm.step7_variants(tables, None, (), 42)
    variant = variants["app_lite"]
    fitted = sm.fit_app_model(tables[variant["table"]], split, variant["features"], variant["estimator"],
                              variant["hr"], variant["motion"])
    spec = sm.app_model_spec(fitted, 0.5, "app_lite", "test", extra={"cv": {"roc_auc": 0.6}})
    text = json.dumps(spec, allow_nan=False)
    assert json.loads(text) == spec
    assert (spec["format"], spec["format_version"], spec["model"], spec["version"]) == (
        "thelpy-arousal-logreg", 1, "app_lite", "test")
    assert spec["input_features"] == variant["features"]
    excess = [f"{h}_excess" for h in spec["hr_excess"]["hr_cols"]]
    assert spec["feature_order"] == spec["input_features"] + excess
    for key in ("impute_median", "scaler_mean", "scaler_scale", "coef"):
        assert len(spec[key]) == len(spec["feature_order"]), key
    assert len(spec["hr_excess"]["regressions"]) == len(spec["hr_excess"]["hr_cols"])
    assert set(spec["hr_excess"]["motion_impute"]) == set(spec["hr_excess"]["motion_cols"])
    assert spec["person_baseline"]["columns"] == [c[:-5] for c in spec["input_features"] if c.endswith("_pdev")]
    default = inspect.signature(sm.add_person_baseline_causal).parameters["min_prior"].default
    assert spec["person_baseline"]["min_prior"] == default == 5
    assert type(spec["intercept"]) is float and type(spec["threshold"]) is float
    assert type(spec["coef"][0]) is float and type(spec["impute_median"][0]) is float
    assert spec["training"]["n_rows"] == sm._count(fitted["n_train_rows"])
    assert spec["cv"] == {"roc_auc": 0.6}
    plain_variant = variants["lite_raw"]
    plain = sm.app_model_spec(sm.fit_app_model(tables[plain_variant["table"]], split, plain_variant["features"],
                                               plain_variant["estimator"]), 0.5, "lite_raw", "test")
    assert plain["hr_excess"] is None and plain["person_baseline"] is None
    assert plain["feature_order"] == plain["input_features"]


# ---------------------------------------------------------------------------
# Input units: one note per input family (longest prefix), keyed by prefix, only the families the model has
# ---------------------------------------------------------------------------
def test_app_model_spec_lists_the_unit_note_of_each_input_family_it_has(export_inputs, tables):
    _, _, split = export_inputs
    variants = sm.step7_variants(tables, None, (), 42)
    variant = variants["app_lite"]
    fitted = sm.fit_app_model(tables[variant["table"]], split, variant["features"], variant["estimator"],
                              variant["hr"], variant["motion"])
    spec = sm.app_model_spec(fitted, 0.5, "app_lite", "test")
    units = spec["input_units"]
    assert units and all(units[p] == sm._APP_INPUT_UNITS[p] for p in units)
    for c in spec["input_features"]:  # every input family the model has is listed under its longest prefix
        name = c[:-5] if c.endswith("_pdev") else c
        matches = [p for p in sm._APP_INPUT_UNITS if name.startswith(p)]
        assert not matches or max(matches, key=len) in units, c
    listed = {p for p in units if any((c[:-5] if c.endswith("_pdev") else c).startswith(p)
                                      for c in spec["input_features"])}
    assert listed == set(units)  # and nothing else is listed
    assert json.loads(json.dumps(spec, allow_nan=False))["input_units"] == units


def test_app_input_units_picks_the_longest_prefix_and_strips_pdev():
    features = ["lite_hr_mean_pre", "lite_rmssd_pre", "motion_gyro_mean_pre_pdev", "pressure_v1_slope_pre",
                "pressure_v2_slope_pre", "hour"]
    units = sm._app_input_units(features)
    expected = ["lite_hr_", "lite_", "motion_gyro_", "pressure_v1_", "pressure_"]
    assert set(units) == set(expected)
    assert units == {p: sm._APP_INPUT_UNITS[p] for p in expected}
    assert "pressure_v1_" in units and "ppg_" not in units  # no input of the family, no entry
    assert sm._app_input_units(["pressure_v2_slope_pre"]) == {"pressure_": sm._APP_INPUT_UNITS["pressure_"]}
    assert sm._app_input_units(["hour", "weekday"]) == {}


# ---------------------------------------------------------------------------
# Brief test 3: the fit never reads the test people
# ---------------------------------------------------------------------------
def test_fit_app_model_never_reads_the_test_people(export_inputs):
    raw, _, split = export_inputs
    with_baseline = sm.add_person_baseline(raw, sm.person_baseline_columns(raw.columns))[0]
    full = sm.prepare_step4(with_baseline)[0]  # every person, the test people included
    features = sm.feature_set(full.columns, "pre_d3")["features"]
    hr, motion = sm._excess_columns(features, True)
    estimator = LogisticRegression(max_iter=2000)
    test_people = split.loc[split["part"] == "test", "group_id"]
    base = sm.fit_app_model(full, split, features, estimator, hr, motion)
    poisoned = full.copy()
    in_test = poisoned["group_id"].isin(test_people)
    assert in_test.any()
    poisoned.loc[in_test, features] = 1e6
    poisoned.loc[in_test, "label_high"] = 1 - poisoned.loc[in_test, "label_high"]
    poisoned.loc[in_test, "cut_square"] = True
    other = sm.fit_app_model(poisoned, split, features, estimator, hr, motion)
    assert base["n_train_rows"] == other["n_train_rows"]
    spec_base = sm.app_model_spec(base, 0.5, "pre_d3", "test")
    spec_other = sm.app_model_spec(other, 0.5, "pre_d3", "test")
    assert json.dumps(spec_base, sort_keys=True) == json.dumps(spec_other, sort_keys=True)


# ---------------------------------------------------------------------------
# Brief test 4: the writer refuses reports/ and paths outside data_dir, and leaves no temp file
# ---------------------------------------------------------------------------
def test_write_model_spec_refuses_reports_and_outside_paths_and_leaves_no_temp_file(tmp_path, monkeypatch):
    reports, data = tmp_path / "reports", tmp_path / "data"
    monkeypatch.setattr(sm, "REPORTS", reports)
    spec = {"format": "thelpy-arousal-logreg", "format_version": 1, "threshold": 0.5}
    with pytest.raises(ValueError):
        sm.write_model_spec(spec, reports / "app_lite.json", tmp_path)
    with pytest.raises(ValueError):
        sm.write_model_spec(spec, tmp_path / "app_lite.json", data)
    assert not reports.exists() and not (tmp_path / "app_lite.json").exists()
    models = data / "models"
    size = sm.write_model_spec(spec, models / "app_lite.json", data)
    assert size["size_kb"] > 0
    assert json.loads((models / "app_lite.json").read_text(encoding="utf-8")) == spec
    sm.write_model_spec({**spec, "threshold": 0.6}, models / "app_lite.json", data)  # replaces the file whole
    assert json.loads((models / "app_lite.json").read_text(encoding="utf-8"))["threshold"] == 0.6
    with pytest.raises(ValueError):
        sm.write_model_spec({**spec, "threshold": float("nan")}, models / "app_full.json", data)
    assert sorted(p.name for p in models.iterdir()) == ["app_lite.json"]


# ---------------------------------------------------------------------------
# Brief test 5: export end to end on synthetic data: parity, the three files, no person id
# ---------------------------------------------------------------------------
def test_export_app_models_writes_the_three_specs_with_parity_and_no_person_id(export_inputs, step7_report, monkeypatch):
    raw, raw7, split = export_inputs
    monkeypatch.setattr(sm, "REPORTS", step7_report / "reports")
    monkeypatch.setattr(sm, "DATA_DIR", step7_report / "data")
    models = step7_report / "data" / "models"
    out = sm.export_app_models(raw, raw7, split, models)
    assert list(out) == ["app_field", "app_full", "app_lite"]
    assert inspect.signature(sm.export_app_models).parameters["names"].default == ("app_field", "app_full", "app_lite")
    for name, res in out.items():
        assert res["parity_max_abs_diff"] < 1e-9
        assert res["decision_agreement"] == 1.0
        assert res["path"] == f"data/models/{name}.json"  # relative to the project root (REPORTS' parent)
        spec = json.loads((models / f"{name}.json").read_text(encoding="utf-8"))
        assert spec["model"] == name and spec["threshold"] == res["threshold"]
        assert spec["cv"]["balanced_accuracy"] is not None
        assert spec["feature_spec"] == "docs/model-feature-spec.md"
    assert not list(models.glob(".*.tmp"))
    dumped = json.dumps(out) + "".join(p.read_text(encoding="utf-8") for p in models.glob("*.json"))
    for p in range(STEP7_PEOPLE):
        assert not re.search(rf"(?<![\d.]){_person_id(p)}(?![\d.])", dumped)


# ---------------------------------------------------------------------------
# The export refuses a report that does not match the data or the code, and a failed variant
# ---------------------------------------------------------------------------
def test_export_app_models_refuses_a_report_that_no_longer_matches(export_inputs, step7_report, tmp_path,
                                                                   monkeypatch):
    raw, raw7, split = export_inputs
    rep = json.loads((step7_report / "reports" / "step7_app_models.json").read_text(encoding="utf-8"))
    reports = tmp_path / "reports"
    reports.mkdir()
    monkeypatch.setattr(sm, "REPORTS", reports)
    monkeypatch.setattr(sm, "DATA_DIR", tmp_path / "data")
    rep["variants"]["app_lite"]["features"] = rep["variants"]["app_lite"]["features"][:-1]
    (reports / "step7_app_models.json").write_text(json.dumps(rep), encoding="utf-8")
    with pytest.raises(ValueError, match="differ from the report"):
        sm.export_app_models(raw, raw7, split, tmp_path / "data" / "models")
    assert not (tmp_path / "data").exists()
    rep["variants"]["app_lite"] = {"error": "ValueError", "stage": "fit"}
    (reports / "step7_app_models.json").write_text(json.dumps(rep), encoding="utf-8")
    with pytest.raises(ValueError, match="missing or failed"):
        sm.export_app_models(raw, raw7, split, tmp_path / "data" / "models")
    assert not (tmp_path / "data").exists()


# ---------------------------------------------------------------------------
# The spec paths are relative to the project root, or only the file name when outside it (no home directory)
# ---------------------------------------------------------------------------
def test_project_path_is_relative_to_the_project_root_or_only_the_file_name(tmp_path, monkeypatch):
    monkeypatch.setattr(sm, "REPORTS", tmp_path / "project" / "reports")
    assert sm._project_path(tmp_path / "project" / "data" / "models" / "app_field.json") == "data/models/app_field.json"
    assert sm._project_path(tmp_path / "elsewhere" / "app_field.json") == "app_field.json"


# ---------------------------------------------------------------------------
# The notebook twin cell shows no rows
# ---------------------------------------------------------------------------
def test_step7_export_notebook_twin_cell_shows_no_rows():
    if not TWIN_CELL.exists():
        pytest.skip("the step 7 export twin cell is not in the scratchpad")
    assert tnr.nt.row_output_problems(TWIN_CELL.read_text(encoding="utf-8")) == []

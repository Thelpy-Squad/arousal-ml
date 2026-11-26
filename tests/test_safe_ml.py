"""Runs the whole pipeline on SYNTHETIC data. Claude may run this; it never
touches data/. Also checks that no row value leaks into the reports."""
import enum
import hashlib
import json
import os
import pickle
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import safe_ml as sm  # noqa: E402
import sensor_features as sf  # noqa: E402


def synthetic(n=600, seed=0):
    rng = np.random.default_rng(seed)
    person = rng.integers(0, 30, n)
    hr = rng.normal(75, 12, n)
    steps = rng.poisson(40, n).astype(float)
    acc = rng.normal(0, 1, n)
    hr[rng.random(n) < 0.05] = np.nan
    activity = np.where(hr + 10 * acc > 85, "run", np.where(steps > 42, "walk", "rest"))
    return pd.DataFrame({
        "user_id": person,
        "email": [f"secret{i}@x.pl" for i in range(n)],
        "timestamp": pd.date_range("2026-01-01", periods=n, freq="min"),
        "heart_rate": hr,
        "steps": steps,
        "acc_mag": acc,
        "device": rng.choice(["watch_a", "watch_b", "rare_model"], n, p=[0.6, 0.39, 0.01]),
        "activity": activity,
    })


def test_pipeline_and_no_leaks(tmp_path, monkeypatch):
    monkeypatch.setattr(sm, "REPORTS", tmp_path)
    df = synthetic()
    prof = sm.profile_report(df, target="activity")
    text = json.dumps(prof, default=str)

    # identifiers and rare categories never appear
    assert "secret" not in text
    assert "rare_model" not in text
    assert prof["profile"]["email"]["values"] == "never reported"
    # no exact min / max of a numeric column
    assert str(round(df["heart_rate"].max(), 4)) not in text

    train, val, test = sm.split_data(df, "activity", group_col="user_id")
    rep = sm.split_report(train, val, test, "activity", group_col="user_id")
    assert rep["group_overlap_train_test"] == 0

    num, cat = sm.feature_columns(prof["schema"], "activity", drop=["user_id", "timestamp"])
    assert "email" not in num + cat
    results, fitted = sm.compare_models(train, val, "activity", num, cat)
    best = max(results["val_results"], key=lambda k: results["val_results"][k]["f1_macro"])
    assert results["val_results"][best]["f1_macro"] > 0.5
    final = sm.final_test(fitted[best], test, "activity", num, cat)
    sm.save_report({"profile": prof, "split": rep, "results": results, "final": final}, "smoke")
    assert (tmp_path / "smoke.json").exists()


def test_regression_and_time_split():
    df = synthetic()
    train, val, test = sm.split_data(df, "heart_rate", time_col="timestamp")
    assert train["timestamp"].max() < test["timestamp"].min()
    prof = sm.profile_report(df, target="heart_rate")
    num, cat = sm.feature_columns(prof["schema"], "heart_rate", drop=["user_id", "timestamp"])
    results, _ = sm.compare_models(train, val, "heart_rate", num, cat)
    assert results["task"] == "regression"


def test_event_structure_report_no_leaks(tmp_path, monkeypatch):
    monkeypatch.setattr(sm, "REPORTS", tmp_path)
    root = tmp_path / "i01"
    person_a = "deadbeefcafebabe0123456789abcdef"
    person_b = "0123456789abcdef0123456789abcdef"
    iso = [f"2026-01-01T10-00-0{i}.123Z" for i in range(6)]
    numeric = [str(1767261600000 + i) for i in range(6)]
    rng = np.random.default_rng(0)

    def big_pkl():
        idx = pd.date_range("2026-01-01", periods=500, freq="20ms")
        x = rng.normal(0, 1, 500)
        x[0] = 987654.321
        acc = pd.DataFrame({"x": x, "y": rng.normal(0, 1, 500), "z": rng.normal(0, 1, 500)}, index=idx)
        return {"acc": acc, "hr": rng.normal(75, 5, 100), "meta": {"user": "secretuser"}}

    def write_event(person, name, pkl_obj, with_json=True):
        d = root / person / name
        d.mkdir(parents=True)
        if with_json:
            (d / f"{name}.json").write_text(json.dumps(
                {"valence": 12.345678, "arousal": 77.12345, "note": "secretnote", "ts": "2026-01-01T10:00:00"}))
        with open(d / "data.pkl", "wb") as f:
            pickle.dump(pkl_obj, f)

    for name in iso[:5]:
        write_event(person_a, name, big_pkl())
    write_event(person_a, iso[5], {})  # pkl under 1 KB
    for name in numeric[:5]:
        write_event(person_b, name, big_pkl())
    write_event(person_b, numeric[5], big_pkl(), with_json=False)  # pkl only

    rep = sm.event_structure_report(root, n_sample=50, seed=42)
    assert rep["n_event_dirs"] == 12
    assert rep["n_with_json"] == 11
    assert rep["n_with_pkl"] == 12
    assert rep["n_with_both"] == 11
    assert rep["n_pkl_small"] == 1
    assert rep["n_multiple_json"] == 0
    assert rep["n_sampled"] == 10
    assert rep["n_load_errors_json"] == {} and rep["n_load_errors_pkl"] == {}
    assert rep["json_paths"]["json.valence"]["types"] == {"float": 10}

    acc = rep["pkl_paths"]["pkl.acc"]
    assert "DataFrame" in acc["types"]
    assert all(acc["columns"][c]["present_frac"] == 1.0 for c in ("x", "y", "z"))
    assert abs(acc["step_s"]["median"] - 0.02) < 1e-6
    assert rep["pkl_paths"]["pkl.hr"]["shape"]["dim0"]["median"] == 100.0

    text = json.dumps(rep)
    for leak in ["secretnote", "secretuser", "987654", "12.3456", "77.123", "deadbeef",
                 "2026-01-01", *iso, *numeric]:
        assert leak not in text, leak

    sm.save_report(rep, "event_structure")
    assert json.loads((tmp_path / "event_structure.json").read_text()) == rep


class Mood(enum.Enum):
    HAPPY = "happy"


class Rec:
    def __init__(self):
        self.note = "secretnote"


EVENT_JSON = {"valence": 12.345678, "arousal": 77.12345, "note": "secretnote", "ts": "2026-01-01T10:00:00"}


def _write_events(root, pkl_objs, bom=False):
    """One event folder per pkl object, with a JSON next to it. Names are synthetic."""
    for i, pkl_obj in enumerate(pkl_objs):
        name = str(1767261600000 + i)
        d = root / f"p{i % 3}" / name
        d.mkdir(parents=True)
        (d / f"{name}.json").write_bytes((b"\xef\xbb\xbf" if bom else b"") + json.dumps(EVENT_JSON).encode())
        with open(d / "data.pkl", "wb") as f:
            pickle.dump(pkl_obj, f)


def test_mask_key_rules():
    cases = {
        pd.Timestamp("2026-03-14 09:26:53"): "<Timestamp>", 37.5: "<float>", 12: "<int>", ("a", 1): "<tuple>",
        "jan.kowalski@uw.pl": "<masked>", "Anna Nowak": "<masked>", "37.5": "<masked>",
        "+48600123123": "<masked>", "2026-03-14": "<masked>", "a1b2c3d": "<hash>",
        "deadbeefcafebabe0123456789abcdef": "<hash>", "accelerometer_x1": "accelerometer_x<1d>",
        "valence_rating_1": "valence_rating_<1d>", "SM-R870": "SM-R<3d>", "p07": "p<2d>",
        "valence": "valence", "x" * 41: "<long key len=41>",
    }
    for key, want in cases.items():
        assert sm.mask_key(key) == want, key


def test_no_recursion_into_enums_classes_or_modules():
    recs = []
    for obj in (Mood.HAPPY, Mood, sm, sm.mask_key, pd.Index(["secretA"])):
        sm._describe(obj, "pkl", 0, 6, recs)
    text = json.dumps(recs)
    assert recs[0] == ("pkl", {"type": "Enum:Mood"})
    assert [p for p, _ in recs] == ["pkl"] * 5
    assert "happy" not in text and "secretA" not in text and "REPORTS" not in text
    user = []
    sm._describe(Rec(), "pkl", 0, 6, user)  # user objects are still described
    assert user == [("pkl", {"type": "Rec"}), ("pkl.note", {"type": "str", "len": 10})]


def test_dtype_strings_tz_and_structured():
    recs = []
    tz_idx = pd.date_range("2026-03-14 09:26", periods=3, freq="1s", tz="Europe/Warsaw")
    sm._describe(pd.Series([1, 2, 3], index=tz_idx), "pkl", 0, 6, recs)
    sm._describe(np.zeros(3, dtype=[("jan_kowalski", "f8"), ("hr", "i4")]), "pkl", 0, 6, recs)
    assert "tz-aware" in recs[0][1]["index_dtype"]
    assert recs[1][1]["dtype"] == "structured"
    assert recs[1][1]["fields"]["hr"] == {"dtype": "int32"}
    assert "Warsaw" not in json.dumps(recs)


def test_time_steps_sorted_unsorted_and_epoch():
    recs = []
    sorted_idx = pd.date_range("2026-01-01", periods=6, freq="2s")
    sm._describe(pd.Series(range(6), index=sorted_idx[[3, 0, 5, 1, 4, 2]]), "pkl", 0, 6, recs)
    info = recs[0][1]
    assert info["monotonic"] is False and info["step_s"] == 2.0 and info["span_s"] == 10.0
    sm._describe(pd.DataFrame({"timestamp": 1767261600000 + 20 * np.arange(5),
                               "ts_s": 1767261600 + np.arange(5)}), "pkl", 0, 6, recs)
    cols = recs[1][1]["columns"]
    assert cols["timestamp"]["epoch_unit"] == "ms" and abs(cols["timestamp"]["step_s"] - 0.02) < 1e-9
    assert cols["ts_s"]["epoch_unit"] == "s" and abs(cols["ts_s"]["step_s"] - 1.0) < 1e-9


def test_k_suppression_units():
    assert sm._summary([1.0] * 9) == {"suppressed": "fewer than 10 values"}
    assert sm._summary([1.0] * 10)["median"] == 1.0
    recs, rare = [], []
    sm._describe({"a": 1}, "json", 0, 6, recs)
    sm._describe({"a": 1, "once": 2}, "json", 0, 6, rare)
    assert sm._aggregate_paths([recs] * 5)["paths"] == {"too_few_files": 5}
    agg = sm._aggregate_paths([recs] * 9 + [rare])
    assert agg["n_rare_paths"] == 1 and "json.once" not in agg["paths"]
    assert agg["paths"]["json.a"]["present_frac"] == 1.0


def test_load_json_bom_and_bad_bytes(tmp_path):
    good = tmp_path / "good.json"
    good.write_bytes(b"\xef\xbb\xbf" + b'{"a": 1}')
    assert sm._load_json(good) == {"a": 1}
    bad = tmp_path / "bad.json"
    bad.write_bytes(b'{"a": "x\xffy"}')
    assert sm._load_json(bad) == {"a": "x�y"}


def _round2_pkl(i, rng):
    tz_idx = pd.date_range("2026-03-14 09:26", periods=300, freq="1s", tz="Europe/Warsaw")
    acc = pd.DataFrame({"x": rng.normal(0, 1, 300), "y": rng.normal(0, 1, 300),
                        "z": rng.normal(0, 1, 300), "ts": 1767261600000 + 20 * np.arange(300)},
                       index=tz_idx)
    if i == 1:  # one frame only: must be suppressed
        acc["rare_col"] = 0.0
    gyro = pd.Series(np.arange(5.0), index=pd.DatetimeIndex(
        ["2026-01-01 00:00:03", "2026-01-01 00:00:00", "2026-01-01 00:00:04",
         "2026-01-01 00:00:01", "2026-01-01 00:00:02"]))
    obj = {"acc": acc, "gyro": gyro, "hr": rng.normal(75, 5, 100),
           "by_time": {pd.Timestamp("2026-03-14 09:26:53"): 1, "jan.kowalski@uw.pl": 2,
                       "Anna Nowak": 3, 37.5: 4, "a1b2c3d": 5},
           "mood": Mood.HAPPY, "rec": Rec(), "meta": {"user": "secretuser"}}
    if i == 0:  # present in one file only: must be suppressed
        obj["once"] = "rare value"
        obj["arr"] = np.zeros(3, dtype=[("jan_kowalski", "f8"), ("hr", "i4")])
    return obj


def test_round2_pipeline_no_leaks_and_steps(tmp_path, monkeypatch):
    monkeypatch.setattr(sm, "REPORTS", tmp_path)
    rng = np.random.default_rng(1)
    _write_events(tmp_path / "i02", [_round2_pkl(i, rng) for i in range(12)], bom=True)
    rep = sm.event_structure_report(tmp_path / "i02")
    assert rep["n_sampled"] == 12 and rep["n_load_errors_pkl"] == {} and rep["describe_errors_pkl"] == {}
    assert rep["n_rare_paths"]["pkl"] == 2  # "once" and "arr"
    assert "pkl.once" not in rep["pkl_paths"] and "pkl.arr" not in rep["pkl_paths"]
    assert rep["json_paths"]["json.valence"]["types"] == {"float": 12}
    acc = rep["pkl_paths"]["pkl.acc"]
    assert acc["n_rare_columns"] == 1 and "rare_col" not in acc["columns"]
    assert acc["columns"]["ts"]["epoch_unit"] == "ms"
    assert abs(acc["columns"]["ts"]["step_s"]["median"] - 0.02) < 1e-6
    assert abs(acc["step_s"]["median"] - 1.0) < 1e-6 and acc["monotonic_frac"] == 1.0
    assert any("tz-aware" in k for k in acc["index_dtypes"])
    gyro = rep["pkl_paths"]["pkl.gyro"]
    assert gyro["monotonic_frac"] == 0.0 and abs(gyro["step_s"]["median"] - 1.0) < 1e-6
    for key in ("<Timestamp>", "<masked>", "<float>", "<hash>"):
        assert f"pkl.by_time.{key}" in rep["pkl_paths"]
    assert rep["pkl_paths"]["pkl.mood"]["types"] == {"Enum:Mood": 12}
    assert rep["pkl_paths"]["pkl.hr"]["shape"]["dim0"]["median"] == 100.0
    text = json.dumps(rep)
    for leak in ["happy", "kowalski", "Anna", "Nowak", "37.5", "a1b2c3d", "Warsaw", "2026",
                 "secretnote", "secretuser", "rare value", "1767261600"]:
        assert leak not in text, leak
    sm.save_report(rep, "event_structure")
    assert json.loads((tmp_path / "event_structure.json").read_text()) == rep


def test_column_cap_duplicates_and_bookkeeping(tmp_path, monkeypatch):
    monkeypatch.setattr(sm, "REPORTS", tmp_path)
    cols = [f"axis_{chr(97 + i // 26)}{chr(97 + i % 26)}" for i in range(250)]
    wide = pd.DataFrame(np.ones((4, 250)), columns=cols)
    dup = pd.DataFrame([[1, 2]], columns=["a", "a"])
    _write_events(tmp_path / "i03", [{"wide": wide, "dup": dup} for _ in range(12)])
    rep = sm.event_structure_report(tmp_path / "i03")
    w = rep["pkl_paths"]["pkl.wide"]
    assert len(w["columns"]) == 200 and w["n_columns_not_listed"] == 50 and w["n_rare_columns"] == 0
    assert w["n_columns"]["median"] == 250.0 and w["n_masked_unique"]["median"] == 250.0
    d = rep["pkl_paths"]["pkl.dup"]
    assert d["n_columns"]["median"] == 2.0 and d["n_masked_unique"]["median"] == 1.0


def test_robustness_describe_error_is_counted(tmp_path, monkeypatch):
    monkeypatch.setattr(sm, "REPORTS", tmp_path)
    pkls = [{"v": np.arange(200.0)} for _ in range(14)]
    for obj in pkls[:3]:
        obj["boom"] = True
    _write_events(tmp_path / "i04", pkls)
    real = sm._describe

    def flaky(obj, path, depth, max_depth, out):
        if depth == 0 and isinstance(obj, dict) and obj.get("boom"):
            raise ValueError("boom")
        return real(obj, path, depth, max_depth, out)

    monkeypatch.setattr(sm, "_describe", flaky)
    rep = sm.event_structure_report(tmp_path / "i04")
    assert rep["describe_errors_pkl"] == {"ValueError": 3} and rep["describe_errors_json"] == {}
    assert rep["pkl_paths"]["pkl.v"]["present_frac"] == 1.0  # 11 files described
    assert "pkl.boom" not in rep["pkl_paths"]


def test_record_cap_and_huge_pkl(tmp_path, monkeypatch):
    monkeypatch.setattr(sm, "REPORTS", tmp_path)
    _write_events(tmp_path / "i05", [{"v": np.arange(200.0)} for _ in range(12)])
    monkeypatch.setattr(sm, "_MAX_RECORDS", 1)
    rep = sm.event_structure_report(tmp_path / "i05")
    assert rep["n_files_record_capped"] == {"json": 12, "pkl": 12}
    monkeypatch.setattr(sm, "_MAX_RECORDS", 2000)
    rep = sm.event_structure_report(tmp_path / "i05", max_pkl_bytes=100)
    assert rep["n_pkl_huge"] == 12 and rep["n_sampled"] == 0
    assert rep["pkl_paths"] == {"too_few_files": 0}


# ---------------------------------------------------------------------------
# Section 8: labels and timing
# ---------------------------------------------------------------------------
def _label_tree(root, events_per_person, window_shift_s=0.0, seed=0):
    """Synthetic event tree in the real layout root/<group>/<person>/<event>/.

    Person p goes to group i{p % 2 + 1:02d} and has events_per_person[p] events. The HRM window
    ends at emotionTimestamp + window_shift_s. Person 0 holds the one arousal 99 and the one
    intenseEmotion 'rarefeel'.
    """
    rng = np.random.default_rng(seed)
    acc = pd.DataFrame(rng.normal(size=(15001, 3)), columns=["x", "y", "z"])  # 50 Hz, 300 s
    for p, n_events in enumerate(events_per_person):
        person = hashlib.md5(f"person-{p}".encode()).hexdigest()
        for j in range(n_events):
            emotion = pd.Timestamp("2026-01-01T10:00:00") + pd.Timedelta(days=(p + j) % 5, minutes=j)
            started = emotion + pd.Timedelta(seconds=30)
            filled = started + pd.Timedelta(seconds=60)
            created = emotion + pd.Timedelta(seconds=5)
            arousal = int(np.clip(np.round(rng.normal(50, 2)), 0, 98))
            valence = int(np.clip(np.round(rng.normal(10, 15)), -50, 50))
            intense = str(rng.choice(["no", "anger", "joy"], p=[0.4, 0.3, 0.3]))
            if p == 0 and j == 0:
                arousal = 99
            if p == 0 and j == 1:
                intense = "rarefeel"
            payload = {
                "participant": f"partid-{p}", "sessionName": f"secretsession-{p}-{j}",
                "source": "watch", "status": "done", "type": "emotion", "version": 1,
                "emotionTimestamp": emotion.strftime("%Y-%m-%dT%H:%M:%S.000"),
                "createdTimestamp": created.strftime("%Y-%m-%dT%H:%M:%S.000"),
                "startedTimestamp": started.strftime("%Y-%m-%dT%H:%M:%S.000"),
                "filledTimestamp": filled.strftime("%Y-%m-%dT%H:%M:%S.000"),
                "response": {"arousal": arousal, "valence": valence, "intenseEmotion": intense,
                             "comments": "" if j % 5 == 0 else f"secretcomment-{p}-{j}"},
                "binaryModelOutput": ({"predictionWithEmotion": {"highArousalProbability": 0.123456},
                                       "emotionThreshold": 0.5} if j % 2 == 0 else None),
            }
            hrm_index = pd.date_range(end=emotion + pd.Timedelta(seconds=window_shift_s),
                                      periods=3751, freq="80ms")  # 12.5 Hz, 300 s
            hrm = pd.DataFrame(rng.normal(size=(3751, 4)), index=hrm_index,
                               columns=["v0", "v1", "v2", "v3"])
            name = emotion.strftime("%Y-%m-%dT%H-%M-%S.123Z")
            d = root / f"i{p % 2 + 1:02d}" / person / name
            d.mkdir(parents=True)
            (d / f"{name}.json").write_text(json.dumps(payload))
            with open(d / "data.pkl", "wb") as f:
                pickle.dump({"HRM": hrm, "ACC": acc}, f)


def test_label_report_no_leaks_and_counts(tmp_path, monkeypatch):
    monkeypatch.setattr(sm, "REPORTS", tmp_path)
    root = tmp_path / "root"
    _label_tree(root, [15, 15, 15, 15])
    rep = sm.label_report(root)
    text = json.dumps(rep)

    hex_names = [hashlib.md5(f"person-{p}".encode()).hexdigest() for p in range(4)]
    for leak in ["secretcomment", "partid", "secretsession", "rarefeel", "0.1234", "2026-01",
                 "i01", "i02", '"99"', *hex_names]:
        assert leak not in text, leak

    c = rep["counts"]
    assert (c["n_events"], c["n_persons"], c["n_groups"]) == (60, 4, 2)
    assert c["n_json_outside_event_level"] == 0 and c["n_parse_errors"] == {}
    # K counts persons: each group has 2 persons, and no person-level summary has 10 persons
    assert c["events_per_group"] == {"group_1": "suppressed", "group_2": "suppressed"}
    assert c["persons_per_group"] == {"group_1": "suppressed", "group_2": "suppressed"}
    assert (rep["per_person"]["n_persons_used"], rep["per_person"]["n_persons_excluded"]) == (4, 0)

    arousal = rep["arousal"]
    assert arousal["n"] == 60 and arousal["missing_frac"] == 0.0 and arousal["dtype_kind"] == "int"
    assert "n_unique" not in arousal
    assert arousal["types"] == {"int": 60, "float": 0, "str": 0, "bool": 0, "none": 0, "other": 0}
    assert arousal["histogram"] == {"suppressed": "fewer than 10 values"}  # 4 persons: nothing shows

    emotion = rep["categories"]["intenseEmotion"]
    assert emotion["counts"] == {} and emotion["n_unique"] == "suppressed"
    assert "mean_by_category" not in emotion  # every row is in a suppressed category
    assert rep["categories"]["version"]["counts"] == {}
    assert abs(rep["comments"]["empty_or_missing_frac"] - 0.2) < 1e-9
    assert rep["binary_model_output"]["present_frac"] == round(32 / 60, 4)
    assert rep["binary_model_output"]["high_arousal_probability_frac_among_present"] == 1.0

    timing = rep["timing"]
    assert timing["parse_ok_frac"] == {"emotion": 1.0, "created": 1.0, "started": 1.0, "filled": 1.0}
    assert timing["tz_aware_frac"]["emotion"] == 0.0
    assert timing["epoch_unit"] == {"emotion": None, "created": None, "started": None, "filled": None}
    assert timing["types"]["emotion"] == {"int": 0, "float": 0, "str": 60, "bool": 0, "none": 0, "other": 0}
    assert timing["delta_s"]["created_minus_emotion"]["median"] == 5.0
    assert timing["delta_s"]["started_minus_emotion"]["median"] == 30.0
    assert timing["delta_s"]["filled_minus_started"]["median"] == 60.0
    assert timing["span_days_p01_p99"] == {"suppressed": "fewer than 10 values"}  # 4 persons
    assert timing["emotion_hour_counts"]["10"] == "suppressed"
    assert timing["emotion_hour_counts"]["9"] == 0
    assert timing["emotion_hour_counts"]["11"] == 0
    assert rep["arousal"]["share_at_scale_midpoint_candidates"]["eq_0"] == 0.0

    win = rep["window_offset"]
    assert win["n_candidates"] == 60 and win["n_used"] == 60 and win["n_errors"] == {}
    assert abs(win["start_minus_emotion_s"]["median"] + 300) < 1  # robust bound: -299.68
    assert abs(win["end_minus_emotion_s"]["median"]) < 1  # robust bound: -0.32
    assert abs(win["median_offset_mod_3600_s"]) < 1
    assert abs(win["window_duration_s"]["median"] - 299.36) < 0.01  # 3742 steps of 80 ms

    sm.save_report(rep, "label_report")
    assert json.loads((tmp_path / "label_report.json").read_text()) == rep


def test_label_report_persons_and_participants(tmp_path, monkeypatch):
    monkeypatch.setattr(sm, "REPORTS", tmp_path)
    root = tmp_path / "root"
    _label_tree(root, [12] * 11 + [3])  # the last person is below K events
    rep = sm.label_report(root)
    assert rep["counts"]["n_persons"] == 12 and rep["counts"]["n_events"] == 135
    pc = rep["participant_consistency"]
    assert pc["n_participant_values"] == 12
    assert pc["frac_persons_with_one_participant"] == 1.0
    assert pc["frac_participants_with_one_person"] == 1.0
    pp = rep["per_person"]
    assert (pp["n_persons_used"], pp["n_persons_excluded"]) == (11, 1)
    assert abs(pp["arousal_person_median"]["median"] - 50) < 2
    assert pp["valence_person_median"]["p05"] < pp["valence_person_median"]["p95"]
    assert isinstance(pp["arousal_between_person_var_share"], float)
    assert 0 <= pp["arousal_between_person_var_share"] < 1
    emotion = rep["categories"]["intenseEmotion"]
    assert "rarefeel" not in json.dumps(rep)  # one row, one person: hidden
    assert len(emotion["counts"]) == 3 and list(emotion["counts"].values()).count("suppressed") == 1
    assert set(emotion["mean_by_category"]) == {k for k, v in emotion["counts"].items() if v != "suppressed"}
    assert rep["timing"]["emotion_hour_counts"]["10"] == 135  # 12 persons: shown
    assert rep["timing"]["span_days_p01_p99"] == 4


def test_window_offset_flags_whole_hour_shift(tmp_path, monkeypatch):
    monkeypatch.setattr(sm, "REPORTS", tmp_path)
    _label_tree(tmp_path / "root", [15] * 4, window_shift_s=3600)
    win = sm.label_report(tmp_path / "root")["window_offset"]
    assert abs(win["end_minus_emotion_s"]["median"] - 3600) < 1
    assert abs(win["start_minus_emotion_s"]["median"] - 3300) < 1
    assert abs(win["median_offset_mod_3600_s"]) < 1


def test_label_report_parse_errors_missing_keys_and_empty_root(tmp_path, monkeypatch):
    monkeypatch.setattr(sm, "REPORTS", tmp_path)
    empty = sm.label_report(tmp_path / "missing")
    assert empty["counts"]["n_events"] == 0 and empty["arousal"]["n"] == 0
    assert empty["arousal"]["dtype_kind"] == "none"
    assert empty["timing"]["span_days_p01_p99"] == {"suppressed": "fewer than 10 values"}
    json.dumps(empty)

    root = tmp_path / "root"
    for k in range(10):  # invalid JSON, ten times
        d = root / "i01" / f"p{k}" / f"e{k}"
        d.mkdir(parents=True)
        (d / f"e{k}.json").write_text("{bad json")
    d = root / "i01" / "p0" / "partial"
    d.mkdir()
    (d / "partial.json").write_text(json.dumps({"response": {}}))  # every label missing
    d = root / "i01" / "p1" / "list"
    d.mkdir(parents=True)
    (d / "list.json").write_text("[1, 2]")  # not an object
    rep = sm.label_report(root)
    assert rep["counts"]["n_parse_errors"] == {"total": 11}  # the TypeError class is below K
    assert rep["counts"]["n_events"] == 1
    assert rep["arousal"]["n"] == 0 and rep["arousal"]["dtype_kind"] == "none"
    assert rep["arousal"]["histogram"] == {"suppressed": "fewer than 10 values"}


def test_timestamp_parsing_and_wide_histogram():
    raw = pd.Series(["2026-01-01T10:00:00+01:00", "2026-01-01T10:00:00", None, "junk"], dtype=object)
    parsed, aware = sm._parse_utc_naive(raw)  # mixed offsets: parsed one by one
    assert parsed.iloc[0] == pd.Timestamp("2026-01-01T09:00:00")
    assert parsed.iloc[1] == pd.Timestamp("2026-01-01T10:00:00")
    assert parsed.iloc[2:].isna().all()
    assert aware.tolist() == [True, False, False, False]
    uniform, flag = sm._parse_utc_naive(pd.Series(["2026-01-01T10:00:00+01:00", None], dtype=object))
    assert uniform.iloc[0] == pd.Timestamp("2026-01-01T09:00:00") and uniform.iloc[1] is pd.NaT
    assert flag.tolist() == [True, False]

    tz_frame = pd.DataFrame({"v": [1.0, 2.0]}, index=pd.DatetimeIndex(
        ["2026-01-01T10:00:00+01:00", "2026-01-01T10:00:01+01:00"]))
    assert sm._window_bounds({"HRM": tz_frame}) == (pd.Timestamp("2026-01-01T09:00:00"),
                                                    pd.Timestamp("2026-01-01T09:00:01"))
    acc = pd.DataFrame({"x": [1.0]}, index=pd.DatetimeIndex(["2026-01-01T10:00:00"]))
    assert sm._window_bounds({"HRM": [1, 2], "ACC": acc}) == (acc.index[0], acc.index[0])  # fallback
    with pytest.raises(sm._NoWindowIndex):
        sm._window_bounds({"HRM": pd.DataFrame({"v": [1.0]})})

    samples = pd.DatetimeIndex(pd.date_range("2026-01-01", periods=500, freq="1s"))
    assert sm._robust_bounds(samples) == (samples[0], samples[-1])  # under 1000: min and max
    people = pd.Series(np.arange(1000) % 50)  # 50 persons
    wide = sm._value_block(pd.Series(np.linspace(0, 100, 1000)), people, float_seen=True)
    hist = wide["histogram"]
    assert wide["dtype_kind"] == "float" and "n_unique" not in wide and hist["mode"] == "bins"
    assert len(hist["counts"]) <= 22 and sum(hist["counts"].values()) == 1000
    small = sm._value_block(pd.Series([1.0] * 9), pd.Series(np.arange(9)), float_seen=False)
    assert small["median"] == {"suppressed": "fewer than 10 values"}


def test_value_parsing_helpers():
    assert sm._num("50") == 50.0 and sm._num(" 7.5 ") == 7.5 and sm._num(50) == 50
    assert sm._num("nan") is None and sm._num("abc") is None and sm._num(None) is None
    assert sm._num(True) is None
    assert [sm._type_name(v) for v in (None, True, 1, 1.0, "1", [1])] == [
        "none", "bool", "int", "float", "str", "other"]
    assert sm._epoch_value(1767225600000) == 1767225600000 and sm._epoch_value("1767225600000") is None
    assert sm._ts_text(1767225600000) is None


def test_guard_and_error_totals():
    counts = {"a": 50, "b": 20, "c": 3, "d": 0}
    assert sm._guard(counts, {"a": True, "b": True, "c": False, "d": True}) == {
        "a": 50, "b": "suppressed", "c": "suppressed", "d": 0}  # next-smallest shown goes too
    assert sm._guard(counts, {k: True for k in counts}) == counts
    assert sm._error_counts({"A": 10, "B": 10}) == {"A": 10, "B": 10}
    assert sm._error_counts({"A": 10, "B": 1}) == {"total": 11}
    assert sm._error_counts({"A": 1}) == {"total": "suppressed"}
    assert sm._error_counts({}) == {}


def test_joint_grid_rows_are_arousal_and_category_cap():
    rng = np.random.default_rng(3)
    arousal = np.concatenate([rng.uniform(0, 20, 2500), rng.uniform(80, 100, 2500)])
    valence = rng.uniform(-50, 40, 5000)
    persons = (np.arange(5000) % 50).astype(str)
    df = pd.DataFrame({"arousal": arousal, "valence": valence, "person": persons})
    grid = sm._joint(df)["counts_arousal_by_valence"]
    assert sum(v for row in grid for v in row) == 5000  # clipping keeps every row
    assert all(v == 0 for row in grid[2:8] for v in row)  # no arousal between the two groups
    assert all(v is not None for row in grid[:2] + grid[8:] for v in row)

    common = pd.Series([f"c{i:02d}" for i in range(35) for _ in range(10)])
    cats = sm._categories(common, pd.Series(np.arange(350) % 20))  # 10 persons per category
    assert len(cats["counts"]) == 30 and cats["n_common_not_shown"] == 5
    assert cats["n_rare_categories"] == 0 and cats["rows_in_rare"] == 0
    many = pd.Series([f"x{i}" for i in range(60)])
    assert sm._categories(many, pd.Series(np.arange(60)))["n_unique"] == 60
    assert "counts" not in sm._categories(many, pd.Series(np.arange(60)))


def _emotion_frame(intense, arousal, person):
    """A minimal label frame for the category and mean checks."""
    n = len(intense)
    return pd.DataFrame({"intense": intense, "arousal": arousal, "valence": np.zeros(n),
                         "person": person, "status": "done", "type": "emotion",
                         "source": "watch", "version": "1"})


def test_category_owned_by_one_person_is_hidden():
    df = pd.DataFrame({
        "person": ["p1"] * 120 + [f"p{i % 10}" for i in range(40)],
        "source": ["SM-R850-ab12cd"] * 120 + ["Watch"] * 40,
        "intense": "no", "status": "done", "type": "emotion", "version": "1",
        "arousal": 50.0, "valence": 0.0,
    })
    out = sm._categories_block(df)
    assert "SM-R850" not in json.dumps(out)  # attack: the value and its 120 rows must not show
    assert out["source"]["counts"] == {"Watch": "suppressed"}  # the next-smallest shown goes too
    assert out["source"]["n_unique"] == "suppressed"
    solo = sm._categories_block(df.iloc[:120])["source"]
    assert solo["counts"] == {} and "SM-R850" not in json.dumps(solo)


def test_histogram_complement_cannot_recover_once_seen_value():
    values = np.repeat(np.arange(101), 20).astype(float)  # 0..100, 20 rows each
    persons = np.arange(values.size) % 12  # every value comes from 12 persons
    integer_keys = {str(i) for i in range(101)}

    keep = values != 37  # attack: 37 seen once, by person 0
    v_once, p_once = np.append(values[keep], 37.0), np.append(persons[keep], 0)
    hist = sm._value_block(pd.Series(v_once), pd.Series(p_once), float_seen=False)["histogram"]
    assert hist["mode"] == "bins" and not integer_keys & set(hist["counts"])
    assert sum(hist["counts"].values()) == v_once.size  # no hidden rows, so nothing to subtract

    p_one = persons.copy()  # 37 seen 20 times, all from person 0: still one person
    p_one[values == 37] = 0
    hist = sm._value_block(pd.Series(values), pd.Series(p_one), float_seen=False)["histogram"]
    assert hist["mode"] == "bins" and not integer_keys & set(hist["counts"])

    # control: every value from 12 persons, so exact counts are shown
    hist = sm._value_block(pd.Series(values), pd.Series(persons), float_seen=False)["histogram"]
    assert hist["mode"] == "values" and set(hist["counts"]) == integer_keys
    assert "suppressed_rows" not in hist and "suppressed_values" not in hist


def test_mean_by_category_cannot_recover_a_rare_row():
    person = [f"p{i % 12}" for i in range(40)]
    # attack: a and b are shown, the rare row is one person's; the residual must not give it
    df = _emotion_frame(["a"] * 20 + ["b"] * 20 + ["rare"], [50.0] * 40 + [97.0], person + ["solo"])
    emo = sm._categories_block(df)["intenseEmotion"]
    assert '"rare"' not in json.dumps(emo) and "97" not in json.dumps(emo)
    assert sorted(str(v) for v in emo["counts"].values()) == ["20", "suppressed"]
    shown = [c for c, v in emo["counts"].items() if v != "suppressed"]
    assert list(emo["mean_by_category"]) == shown  # the suppressed rows plus the rare row are >= K

    # a missing category with one row: that residual row would be recoverable, so no means at all
    df = _emotion_frame(["a"] * 20 + ["b"] * 20 + [None], [50.0] * 40 + [97.0], person + ["solo"])
    emo = sm._categories_block(df)["intenseEmotion"]
    assert emo["counts"] == {"a": 20, "b": 20} and "mean_by_category" not in emo


def test_grid_cell_owned_by_one_person_is_hidden():
    rng = np.random.default_rng(3)
    arousal = np.concatenate([rng.uniform(0, 20, 2500), rng.uniform(80, 100, 2500)])
    valence = rng.uniform(-50, 40, 5000)
    persons = np.arange(5000) % 50
    persons[(arousal < 20) & (valence < -40)] = 999  # the lowest cell comes from one person
    df = pd.DataFrame({"arousal": arousal, "valence": valence, "person": persons.astype(str)})
    grid = sm._joint(df)["counts_arousal_by_valence"]
    assert grid[0][0] is None  # >= K rows, one person
    assert sum(v is None for row in grid for v in row) >= 2  # the next-smallest shown cell too


def _json_event(root, person: int, idx: int, payload: dict):
    d = root / "i01" / f"p{person}" / f"e{idx}"
    d.mkdir(parents=True)
    (d / f"e{idx}.json").write_text(json.dumps(payload))


def test_numeric_strings_types_and_epoch_timestamps(tmp_path, monkeypatch):
    monkeypatch.setattr(sm, "REPORTS", tmp_path)
    base_ms = 1767225600000  # 2026-01-01T00:00:00Z
    for i in range(24):  # 24 persons, one event each
        _json_event(tmp_path / "root", i, 0, {
            "response": {"arousal": 50 if i % 2 == 0 else "51", "valence": 1.5},
            "emotionTimestamp": base_ms + i * 86_400_000,  # epoch ms, one day apart
            "startedTimestamp": "2026-01-01T10:00:00.000"})
    rep = sm.label_report(tmp_path / "root")
    assert rep["arousal"]["types"] == {"int": 12, "float": 0, "str": 12, "bool": 0, "none": 0, "other": 0}
    assert rep["arousal"]["n"] == 24 and rep["arousal"]["dtype_kind"] == "float"
    assert rep["arousal"]["mean"] == 50.5
    assert rep["valence"]["types"]["float"] == 24
    timing = rep["timing"]
    assert timing["epoch_unit"] == {"emotion": "ms", "created": None, "started": None, "filled": None}
    assert timing["types"]["emotion"]["int"] == 24 and timing["parse_ok_frac"]["emotion"] == 1.0
    assert timing["span_days_p01_p99"] == 22  # p01..p99 of 0..23 days is 22.54 days
    assert timing["emotion_hour_counts"]["0"] == 24


def test_only_event_level_folders_are_events(tmp_path, monkeypatch):
    monkeypatch.setattr(sm, "REPORTS", tmp_path)
    _label_tree(tmp_path / "root", [12, 12])
    (tmp_path / "root" / "stray.json").write_text(json.dumps({"response": {"arousal": 99}}))
    for k in range(10):  # ten loose JSON files at group level
        (tmp_path / "root" / "i01" / f"loose{k}.json").write_text("{}")
    rep = sm.label_report(tmp_path / "root")
    assert rep["counts"]["n_events"] == 24  # the strays are not events
    assert rep["counts"]["n_json_outside_event_level"] == 11
    assert rep["arousal"]["n"] == 24


def test_progress_lines_are_count_only(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(sm, "REPORTS", tmp_path)
    monkeypatch.setattr(sm, "_PROGRESS_JSON", 5)
    monkeypatch.setattr(sm, "_PROGRESS_PKL", 4)
    _label_tree(tmp_path / "root", [12])  # 12 events of one person
    sm.label_report(tmp_path / "root")
    assert capsys.readouterr().out.splitlines() == [
        "label_report: 5/12 json", "label_report: 10/12 json",
        "label_report: 4/12 pkl", "label_report: 8/12 pkl", "label_report: 12/12 pkl"]


def test_window_offset_counts_pkl_without_time_index(tmp_path, monkeypatch):
    monkeypatch.setattr(sm, "REPORTS", tmp_path)
    for k in range(10):
        d = tmp_path / "root" / "i01" / f"p{k}" / f"e{k}"
        d.mkdir(parents=True)
        (d / f"e{k}.json").write_text(json.dumps(
            {"response": {"arousal": 50}, "emotionTimestamp": "2026-01-01T10:00:00"}))
        with open(d / "data.pkl", "wb") as f:
            pickle.dump({"HRM": pd.DataFrame(np.zeros((400, 4)))}, f)  # RangeIndex: no time
    win = sm.label_report(tmp_path / "root")["window_offset"]
    assert (win["n_candidates"], win["n_used"]) == (10, 0)
    assert win["n_errors"] == {"_NoWindowIndex": 10}
    assert win["start_minus_emotion_s"] == {"suppressed": "fewer than 10 values"}
    assert win["median_offset_mod_3600_s"] == {"suppressed": "fewer than 10 values"}


# ---------------------------------------------------------------------------
# Section 9: display helpers (they only reshape the report; no data is read)
# ---------------------------------------------------------------------------
TABLE_NAMES = ["Counts", "Arousal and valence", "Arousal histogram", "Valence histogram",
               "Joint valence × arousal", "Per person", "intenseEmotion",
               "status/type/source/version", "Timing", "Window offset"]
TIMING_FIELDS = ("emotion", "created", "started", "filled")
OFFSET_KEYS = tuple(f"{edge}_minus_{anchor}_s" for anchor in ("emotion", "started", "filled")
                    for edge in ("start", "end"))


def _all_suppressed_report() -> dict:
    """A hand-made report in which every summary, count and grid is suppressed."""
    s = sm._suppressed()
    axis = {"n": 3, "missing_frac": s,
            "types": {"int": "suppressed", "float": 0, "str": 0, "bool": 0, "none": 0, "other": 0},
            "mean": s, "std": s, **{q: s for q in ("p01", "p05", "p25", "median", "p75", "p95", "p99")},
            "histogram": s, "share_at_scale_midpoint_candidates": {"eq_0": s, "eq_50": s}}
    cats = {"n_unique": "suppressed", "counts": {"a": "suppressed"}, "n_common_not_shown": 0,
            "n_rare_categories": "suppressed", "rows_in_rare": "suppressed"}
    return {
        "counts": {"n_events": 3, "n_persons": "suppressed", "n_groups": 1,
                   "n_json_outside_event_level": "suppressed", "n_parse_errors": {"total": "suppressed"},
                   "events_per_group": {"group_1": "suppressed"},
                   "persons_per_group": {"group_1": "suppressed"}},
        "arousal": axis,
        "valence": axis,
        "joint": {"n_pairs": 3, "counts_arousal_by_valence": s, "arousal_edges": s, "valence_edges": s},
        "per_person": {"n_persons_used": 0, "n_persons_excluded": 3,
                       **{f"{a}_{k}": s for a in ("arousal", "valence")
                          for k in ("person_median", "person_std", "between_person_var_share")}},
        "categories": {name: cats for name in ("intenseEmotion", "status", "type", "source", "version")},
        "timing": {"parse_ok_frac": {f: s for f in TIMING_FIELDS},
                   "tz_aware_frac": {f: s for f in TIMING_FIELDS},
                   "delta_s": {k: s for k in ("created_minus_emotion", "started_minus_emotion",
                                              "filled_minus_emotion", "filled_minus_started")},
                   "span_days_p01_p99": s},
        "window_offset": {"n_used": 0, "n_errors": {"_NoWindowIndex": "suppressed"},
                          **{k: s for k in OFFSET_KEYS}, "window_duration_s": s},
    }


def test_display_tables_and_figures(tmp_path, monkeypatch):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.figure import Figure

    monkeypatch.setattr(sm, "REPORTS", tmp_path)
    _label_tree(tmp_path / "root", [12] * 11 + [3])  # 12 persons: histograms and some grid cells show
    rep = sm.label_report(tmp_path / "root")
    tables = sm.label_report_tables(rep)
    assert list(tables) == TABLE_NAMES
    assert all(not df.empty for df in tables.values())

    text = "\n".join(df.to_string() for df in tables.values())
    hex_names = [hashlib.md5(f"person-{p}".encode()).hexdigest() for p in range(12)]
    for leak in ["secretcomment", "partid", "secretsession", "rarefeel", "i01", "i02", *hex_names]:
        assert leak not in text, leak

    counts = tables["Counts"]["value"]
    assert counts["events"] == 135 and counts["persons"] == 12 and counts["groups"] == 2
    assert counts["parse errors"] == 0 and counts["JSON files outside event level"] == 0
    assert counts["persons used for per-person stats"] == 11
    assert counts["persons excluded (< 10 events)"] == 1
    assert counts["persons in group_1"] == sm.SUPPRESSED_TEXT  # 6 persons: hidden

    axes = tables["Arousal and valence"]
    assert list(axes.index) == ["arousal", "valence"]
    assert axes.loc["arousal", "n"] == 135 and axes.loc["arousal", "types"].startswith("int 135")
    assert abs(axes.loc["arousal", "median"] - 50) < 2
    assert axes.loc["arousal", "share_eq_0"] == 0.0

    for name in ("Arousal histogram", "Valence histogram"):
        hist = tables[name]
        assert hist["count"].sum() == 135  # every row is in some shown value or bin
        assert not any(".." in str(label) for label in hist.index)  # bins read as 'a–b'

    joint = tables["Joint valence × arousal"]
    assert joint.shape == (10, 10) and joint.index.name == "arousal"
    grid, ea = rep["joint"]["counts_arousal_by_valence"], rep["joint"]["arousal_edges"]
    assert joint.index[0] == f"{ea[9]:g}–{ea[10]:g}" and joint.index[-1] == f"{ea[0]:g}–{ea[1]:g}"
    for i in range(10):  # rows are arousal bins from high to low; None reads as NaN
        for j in range(10):
            want, got = grid[9 - i][j], joint.iloc[i, j]
            assert (want is None and pd.isna(got)) or got == want

    pp = tables["Per person"]
    assert list(pp.index) == ["arousal", "valence"]
    assert abs(pp.loc["arousal", "person_median_median"] - 50) < 2
    assert pp.loc["arousal", "person_median_p05"] < pp.loc["arousal", "person_median_p95"]

    intense = tables["intenseEmotion"]
    assert len(intense) == 3 and (intense["count"] == sm.SUPPRESSED_TEXT).sum() == 1  # 'rarefeel' hidden
    shown = intense[intense["count"] != sm.SUPPRESSED_TEXT]
    assert abs(shown["arousal_mean"].astype(float) - 50).max() < 2

    fields = tables["status/type/source/version"]
    assert list(fields.index.get_level_values(0).unique()) == ["status", "type", "source", "version"]
    assert fields.loc[("status", "done"), "count"] == 135
    assert fields.loc[("source", "watch"), "count"] == 135
    assert fields.loc[("version", "1"), "count"] == 135

    timing = tables["Timing"]
    assert timing.loc["parse_ok_frac emotion", "value"] == 1.0
    assert timing.loc["created - emotion (s)", "value"] == 5.0
    assert timing.loc["started - emotion (s)", "value"] == 30.0
    assert timing.loc["filled - started (s)", "value"] == 60.0
    assert timing.loc["span_days_p01_p99", "value"] == 4

    win = tables["Window offset"]
    assert win.loc["n_used", "value"] == 135 and win.loc["errors", "value"] == 0
    assert abs(win.loc["start - emotion (s)", "value"] + 300) < 1
    assert abs(win.loc["end - emotion (s)", "value"]) < 1
    assert abs(win.loc["window duration (s)", "value"] - 299.36) < 0.01

    figs = sm.plot_label_report(rep)
    assert len(figs) == 4 and all(isinstance(f, Figure) for f in figs)
    for fig in figs:
        fig.canvas.draw()
    plt.close("all")

    sm.save_report(rep, "label_report")  # the same tables come out of the saved JSON
    loaded = json.loads((tmp_path / "label_report.json").read_text())
    for name, df in sm.label_report_tables(loaded).items():
        pd.testing.assert_frame_equal(df, tables[name])
    assert len(sm.plot_label_report(loaded)) == 4
    plt.close("all")


def test_display_skips_suppressed_figures_and_survives_missing(tmp_path, monkeypatch):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    monkeypatch.setattr(sm, "REPORTS", tmp_path)
    _label_tree(tmp_path / "root", [15] * 4)  # 4 persons: histograms hidden, grid mostly hidden
    rep = sm.label_report(tmp_path / "root")
    figs = sm.plot_label_report(rep)
    assert len(figs) == 2  # the joint grid (grey cells) and the window offsets only
    for fig in figs:
        fig.canvas.draw()
    plt.close("all")

    empty = sm.label_report(tmp_path / "missing")  # no events: every summary is suppressed
    for r in (empty, _all_suppressed_report(), {}):
        assert list(sm.label_report_tables(r)) == TABLE_NAMES
        assert sm.plot_label_report(r) == []
    hidden = sm.label_report_tables(_all_suppressed_report())
    assert hidden["Arousal histogram"].iloc[0, 0] == sm.SUPPRESSED_TEXT
    assert hidden["Joint valence × arousal"].iloc[0, 0] == sm.SUPPRESSED_TEXT
    assert hidden["Timing"].loc["span_days_p01_p99", "value"] == sm.SUPPRESSED_TEXT
    assert hidden["Window offset"].loc["errors (_NoWindowIndex)", "value"] == sm.SUPPRESSED_TEXT
    assert pd.isna(sm.label_report_tables({})["Counts"].loc["events", "value"])


def test_joint_heatmap_is_log_scaled_and_hidden_cells_stay_grey():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm

    grid = [[0] * 10 for _ in range(10)]  # zeros are shown cells
    grid[5][5] = 3300  # one dominant cell, as in a dense centre
    grid[2][3], grid[4][4], grid[6][1] = 12, 40, 25
    hidden = [(0, 0), (9, 9), (1, 8)]
    for i, j in hidden:
        grid[i][j] = None
    edges = {"arousal_edges": [10.0 * k for k in range(11)],
             "valence_edges": [-50.0 + 10.0 * k for k in range(11)]}
    fig = sm._plot_joint({"joint": {"counts_arousal_by_valence": grid, **edges}})
    im = fig.axes[0].images[0]
    assert isinstance(im.norm, LogNorm)
    assert im.norm.vmin == 1.0 and im.norm.vmax == 3300.0  # smallest shown count (a zero), clipped to 1
    assert int(np.ma.getmaskarray(im.get_array()).sum()) == len(hidden)  # only hidden cells are masked
    assert fig.axes[1].get_ylabel() == "rows (events, log scale)"
    fig.canvas.draw()
    plt.close("all")

    no_zero = [[10 if v == 0 else v for v in row] for row in grid]  # None == 0 is False: hidden stays hidden
    fig = sm._plot_joint({"joint": {"counts_arousal_by_valence": no_zero, **edges}})
    assert fig.axes[0].images[0].norm.vmin == 10.0  # no zero cell: the smallest shown count
    fig.canvas.draw()
    plt.close("all")


# ---------------------------------------------------------------------------
# Step 3: feature table (section 10) and its quality report (section 11). SYNTHETIC events only.
# ---------------------------------------------------------------------------
from test_sensor_features import EMOTION, synthetic_window  # noqa: E402

# (person, i-group, participant): p0 and p4 share a participant, p9 has none
FEATURE_PEOPLE = [("p0", "i01", "partA"), ("p1", "i01", "partB"), ("p2", "i02", "partC"),
                  ("p3", "i02", "partD"), ("p4", "i01", "partA"), ("p5", "i02", "partE"),
                  ("p6", "i01", "partF"), ("p7", "i02", "partG"), ("p8", "i01", "partH"),
                  ("p9", "i02", None)]
AROUSAL = [80, 20, 50, 58, 75, 25]  # per event index j: above 50, below, 50, middle square, above, below
VALENCE = [70, 30, 50, 45, 50, 90]  # (50, 50) and (58, 45) are in the middle square, (75, 50) is not
SPECIAL = {("p3", 5): "corrupt", ("p2", 3): "acc", ("p1", 4): "light", ("p9", 5): "tiny"}


def _person_hash(name: str) -> str:
    return hashlib.md5(f"person-{name}".encode()).hexdigest()


def _leak_strings() -> list:
    return ["secretcomment", "secretsession",
            *(p for _, _, p in FEATURE_PEOPLE if p is not None),
            *(_person_hash(name) for name, _, _ in FEATURE_PEOPLE)]


def _feature_tree(root: Path, people=FEATURE_PEOPLE) -> None:
    """Persons with six events each, in the real layout root/<i-group>/<person>/<event>/.

    Injected effect: PPG at 1.5 Hz (90 bpm) when arousal is above 50, 1.0 Hz (60 bpm) below, 1.25 Hz
    at 50. SPECIAL events: a corrupt pickle, an ACC with wrong columns, a LIGHT None, a tiny pickle
    (not a candidate). Person p1 also has a folder without JSON.
    """
    for name, ig, participant in people:
        person_dir = root / ig / _person_hash(name)
        for j in range(len(AROUSAL)):
            arousal, valence = AROUSAL[j], VALENCE[j]
            event = person_dir / f"e{j:02d}"
            event.mkdir(parents=True)
            payload = {"source": ["SCHEDULED", "ML_MODEL", "SELF_TRIGGERED"][j % 3],
                       "status": "FILLED", "type": "EMOTION", "version": 7,
                       "emotionTimestamp": (EMOTION + pd.Timedelta(days=int(name[1:]), hours=j)).strftime(
                           "%Y-%m-%dT%H:%M:%S.000"),
                       "sessionName": f"secretsession-{name}-{j}",
                       "response": {"arousal": arousal, "valence": valence,
                                    "intenseEmotion": ["YES", "NO", "DONT_KNOW"][j % 3],
                                    "comments": f"secretcomment-{name}-{j}"},
                       "binaryModelOutput": None}
            if participant is not None:
                payload["participant"] = participant
            (event / f"e{j:02d}.json").write_text(json.dumps(payload))
            special = SPECIAL.get((name, j))
            if special == "corrupt":  # counted as an error, not raised
                (event / "data.pkl").write_bytes(b"not a pickle " * 200)
                continue
            hz = 1.5 if arousal > 50 else 1.25 if arousal == 50 else 1.0
            window = synthetic_window(hz=hz, seed=int(name[1:]) * 10 + j)
            if special == "acc":  # ACC with wrong columns: err_ACC = 1
                window["ACC"] = window["ACC"].rename(columns={"x": "a"})
            if special == "light":  # no LIGHT: light_missing = 1
                window["LIGHT"] = None
            if special == "tiny":  # not a candidate event
                window = {}
            with open(event / "data.pkl", "wb") as f:
                pickle.dump(window, f)
    if any(name == "p1" for name, _, _ in people):
        no_json = root / "i01" / _person_hash("p1") / "no_json"
        no_json.mkdir(parents=True)
        with open(no_json / "data.pkl", "wb") as f:
            pickle.dump({}, f)


class _CrashOnLoad:
    """Pickles to a call of os._exit: loading it in a worker ends that worker."""

    def __reduce__(self):
        return (os._exit, (7,))


def _write_plain_pkl(path: Path, kind: str = "ok") -> None:
    if kind == "corrupt":
        path.write_bytes(b"not a pickle " * 200)
    elif kind == "crash":
        with open(path, "wb") as f:
            pickle.dump(_CrashOnLoad(), f)
    else:
        with open(path, "wb") as f:
            pickle.dump({}, f)


def _plain_tree(root: Path, persons: int, events: int, kinds: dict | None = None) -> None:
    """Cheap events: every window is an empty dict (NaN features, one row each). kinds maps
    (person index, event index) to "corrupt" or "crash"."""
    kinds = kinds or {}
    for p in range(persons):
        person_dir = root / ("i01" if p % 2 == 0 else "i02") / _person_hash(f"plain{p}")
        for j in range(events):
            event = person_dir / f"e{j:02d}"
            event.mkdir(parents=True)
            (event / f"e{j:02d}.json").write_text(json.dumps({
                "participant": f"plain{p}", "response": {"arousal": 60, "valence": 40},
                "emotionTimestamp": (EMOTION + pd.Timedelta(hours=j)).strftime("%Y-%m-%dT%H:%M:%S.000")}))
            _write_plain_pkl(event / "data.pkl", kinds.get((p, j), "ok"))


@pytest.fixture(scope="module")
def feature_tree(tmp_path_factory):
    root = tmp_path_factory.mktemp("feature_tree") / "root"
    _feature_tree(root)
    return root


def test_build_features_gives_the_same_table_for_one_and_two_workers(feature_tree, tmp_path):
    one = sm.build_features(feature_tree, tmp_path / "one" / "features.parquet", n_jobs=1, chunk_size=20)
    two = sm.build_features(feature_tree, tmp_path / "two" / "features.parquet", n_jobs=2, chunk_size=20)
    pd.testing.assert_frame_equal(pd.read_parquet(one["out_path"]), pd.read_parquet(two["out_path"]))
    assert one["n_candidates"] == 59 and one["n_written"] == 58  # the tiny pickle is not a candidate
    assert one["n_errors"] == {"total": "suppressed"}  # the corrupt pickle is counted, not raised
    assert one["n_groups"] == 9 and one["n_folders"] == 10  # p0 and p4 share a participant
    assert one["n_chunks_recorded"] == 3 and one["n_chunks_retry_pending"] == 0


def test_resume_after_a_partial_run_gives_the_same_table(feature_tree, tmp_path):
    out = tmp_path / "resume" / "features.parquet"
    parts = tmp_path / "resume" / "features_parts"
    partial = sm.build_features(feature_tree, out, n_jobs=1, chunk_size=20, limit=25)  # chunks 0-19, 20-24
    assert partial["n_processed"] == 25
    first_mtime = (parts / "part_00000.parquet").stat().st_mtime_ns
    full = sm.build_features(feature_tree, out, n_jobs=1, chunk_size=20)
    assert (parts / "part_00000.parquet").stat().st_mtime_ns == first_mtime  # finished chunks are reused
    fresh = sm.build_features(feature_tree, tmp_path / "fresh" / "features.parquet", n_jobs=1, chunk_size=20)
    resumed = pd.read_parquet(out)
    pd.testing.assert_frame_equal(resumed, pd.read_parquet(fresh["out_path"]))
    assert resumed["event_idx"].is_unique and len(resumed) == full["n_written"] == 58


def test_table_and_manifest_hold_no_hash_participant_comment_or_session(feature_tree, tmp_path):
    res = sm.build_features(feature_tree, tmp_path / "leak" / "features.parquet", n_jobs=1, chunk_size=20)
    out = Path(res["out_path"])
    df = pd.read_parquet(out)
    manifest = (out.parent / "features_parts" / "manifest.json").read_text()
    text = "\n".join([*df.columns, *df["intense_emotion"].dropna().unique(),
                      *df["source"].dropna().unique(), json.dumps(res), manifest])
    raw = out.read_bytes()
    for leak in _leak_strings():
        assert leak not in text, leak
        assert leak.encode() not in raw, leak


def test_make_labels_cut_and_the_equal_rule():
    df = pd.DataFrame({"arousal": [49.0, 50.0, 51.0, np.nan, 50.0, 70.0],
                       "valence": [50.0, 50.0, 50.0, 50.0, 10.0, 45.0]})
    out = sm.make_labels(df)
    np.testing.assert_array_equal(out["label_high"].to_numpy(), [0.0, np.nan, 1.0, np.nan, np.nan, 1.0])
    assert out["in_middle"].tolist() == [True, True, True, False, False, False]  # both axes in [40, 60]
    assert "in_middle" not in df.columns  # the input is not changed
    loose = sm.make_labels(df, drop_equal=False)
    np.testing.assert_array_equal(loose["label_high"].to_numpy(), [0.0, 0.0, 1.0, np.nan, 0.0, 1.0])


def test_groups_labels_and_flags_are_right(feature_tree, tmp_path):
    res = sm.build_features(feature_tree, tmp_path / "groups" / "features.parquet", n_jobs=1, chunk_size=20)
    df = pd.read_parquet(res["out_path"])
    paths = sorted(str(feature_tree / ig / _person_hash(name)) for name, ig, _ in FEATURE_PEOPLE)
    key = {path: i for i, path in enumerate(paths)}  # folder_key: position of the folder in sorted order
    group = {name: set(df.loc[df["folder_key"] == key[str(feature_tree / ig / _person_hash(name))], "group_id"])
             for name, ig, _ in FEATURE_PEOPLE}
    assert all(len(g) == 1 for g in group.values())  # one group per folder
    assert group["p0"] == group["p4"]  # the shared participant joins them
    singles = ("p1", "p2", "p3", "p5", "p6", "p7", "p8", "p9")
    assert len({next(iter(group[n])) for n in ("p0", *singles)}) == 9
    assert "in_middle" not in df.columns and "label_high" not in df.columns  # made at load time
    labelled = sm.make_labels(df)
    a, v = labelled["arousal"], labelled["valence"]
    assert (labelled.loc[a > 50, "label_high"] == 1).all() and (labelled.loc[a < 50, "label_high"] == 0).all()
    assert labelled.loc[a == 50, "label_high"].isna().all()
    assert (labelled["in_middle"] == (a.between(40, 60) & v.between(40, 60))).all()
    assert labelled["in_middle"].sum() > 0
    assert set(df["i_group"]) == {1, 2} and df["hour"].between(0, 23).all()
    assert df["err_ACC"].sum() == 1 and df["err_GRAV"].sum() == 0 and df["err_motion"].sum() == 1
    assert df["err_ppg"].sum() == 0
    assert df["light_missing"].sum() == 1 and df["ped_missing"].sum() == 0


def test_feature_sets_and_the_pre_only_set(feature_tree, tmp_path):
    res = sm.build_features(feature_tree, tmp_path / "sets" / "features.parquet", n_jobs=1, chunk_size=20)
    cols = list(pd.read_parquet(res["out_path"]).columns)
    sets = sm.feature_sets(cols)
    assert not set(sets["all"]) & set(sm.NON_FEATURES)
    assert "hour" not in sets["all"] and "err_ACC" in sets["all"]
    pre = sets["pre_only"]
    for name in ("light_mean_pre", "cov_HRM_RAW_pre", "gapmax_HRM_RAW_pre_s", "motion_active_frac_early",
                 "hrm_v1_mean_pre"):
        assert name in pre, name
    assert all(c.endswith(("_pre", "_early", "_pre_s", "_early_s")) for c in pre)
    assert not any(c.startswith(("missing_", "err_")) or "post" in c for c in pre)
    assert sm.feature_sets(["a_pre", "b", "hour", "in_middle"]) == {"all": ["a_pre", "b"], "pre_only": ["a_pre"]}


def test_step7_table_has_the_causal_and_app_lite_columns_and_no_leaks(feature_tree, tmp_path):
    window = sm.build_features(feature_tree, tmp_path / "window" / "features.parquet", n_jobs=1, chunk_size=20)
    res = sm.build_features(feature_tree, tmp_path / "step7" / "features.parquet", n_jobs=1, chunk_size=20,
                            kind="step7")
    out = Path(res["out_path"])
    df = pd.read_parquet(out)
    assert sorted(df["event_idx"]) == sorted(pd.read_parquet(window["out_path"])["event_idx"])
    cols = set(df.columns)
    assert set(sf.APP_LITE_KEYS) <= cols
    assert set(sf.step7_features(None, None)) <= cols  # the causal pre columns, under their original names
    assert not [c for c in cols if c.endswith(("_all", "_post"))]
    assert df["lite_hr_mean_pre"].notna().any()
    assert res["n_written"] == window["n_written"] and res["n_errors"] == window["n_errors"]
    text = repr(res)
    for leak in _leak_strings():
        assert leak not in text and leak.encode() not in out.read_bytes(), leak


def test_a_bad_feature_kind_raises_before_any_io(feature_tree, tmp_path):
    with pytest.raises(ValueError):
        sm.build_features(feature_tree, tmp_path / "bad" / "features.parquet", n_jobs=1, kind="shallow")
    assert not (tmp_path / "bad").exists()


def test_cached_parts_are_reused_and_a_code_change_redoes_them(tmp_path, monkeypatch):
    root = tmp_path / "root"
    _plain_tree(root, persons=2, events=10)
    out = tmp_path / "code" / "features.parquet"
    calls = []
    real = sm._event_row
    monkeypatch.setattr(sm, "_event_row", lambda job: (calls.append(job[0]), real(job))[1])
    kw = dict(n_jobs=1, chunk_size=10, small_pkl_bytes=0)
    sm.build_features(root, out, **kw)
    assert len(calls) == 20
    calls.clear()
    sm.build_features(root, out, **kw)
    assert calls == []  # same code: every chunk is reused
    monkeypatch.setattr(sm, "_code_hash", lambda: "edited source")
    again = sm.build_features(root, out, **kw)
    assert len(calls) == 20 and again["n_written"] == 20  # a code edit invalidates the parts
    manifest = json.loads((tmp_path / "code" / "features_parts" / "manifest.json").read_text())
    assert manifest["code_hash"] == "edited source"


def test_io_failure_is_not_recorded_and_a_clean_rerun_fills_it(tmp_path, monkeypatch):
    root = tmp_path / "root"
    _plain_tree(root, persons=4, events=10)
    out = tmp_path / "io" / "features.parquet"
    real_load = pickle.load

    def flaky(f, *args, **kwargs):  # events e00, e01 and e02 of every person fail to read
        if f.name.endswith(("e00/data.pkl", "e01/data.pkl", "e02/data.pkl")):
            raise FileNotFoundError(2, "injected fault", f.name)
        return real_load(f, *args, **kwargs)

    monkeypatch.setattr(pickle, "load", flaky)
    kw = dict(n_jobs=1, chunk_size=10, small_pkl_bytes=0)
    faulty = sm.build_features(root, out, **kw)
    assert faulty["n_chunks_retry_pending"] == 4 and faulty["n_chunks_recorded"] == 0
    assert faulty["n_written"] == 0 and faulty["n_errors"] == {"FileNotFoundError": 12}
    assert not list((tmp_path / "io" / "features_parts").glob("part_*.parquet"))
    manifest = json.loads((tmp_path / "io" / "features_parts" / "manifest.json").read_text())
    assert manifest["chunks"] == {}
    monkeypatch.undo()
    clean = sm.build_features(root, out, **kw)
    assert clean["n_chunks_retry_pending"] == 0 and clean["n_written"] == 40
    fresh = sm.build_features(root, tmp_path / "fresh" / "features.parquet", **kw)
    pd.testing.assert_frame_equal(pd.read_parquet(out), pd.read_parquet(fresh["out_path"]))


def test_a_chunk_with_more_than_five_percent_bad_events_is_redone(tmp_path):
    root = tmp_path / "root"
    _plain_tree(root, persons=1, events=20, kinds={(0, 3): "corrupt", (0, 7): "corrupt"})
    out = tmp_path / "bad" / "features.parquet"
    kw = dict(n_jobs=1, chunk_size=20, small_pkl_bytes=0)
    two = sm.build_features(root, out, **kw)  # 2 of 20 = 10%: not recorded
    assert two["n_chunks_retry_pending"] == 1 and two["n_written"] == 0
    _write_plain_pkl(root / "i01" / _person_hash("plain0") / "e03" / "data.pkl")  # repaired
    one = sm.build_features(root, out, **kw)  # 1 of 20 = 5%: recorded
    assert one["n_chunks_retry_pending"] == 0 and one["n_written"] == 19
    manifest = json.loads((tmp_path / "bad" / "features_parts" / "manifest.json").read_text())
    assert manifest["chunks"]["0"]["errors"] == {"UnpicklingError": 1}


def test_a_worker_crash_is_one_error_and_the_chunk_completes(tmp_path):
    root = tmp_path / "root"
    _plain_tree(root, persons=1, events=40, kinds={(0, 11): "crash"})
    out = tmp_path / "crash" / "features.parquet"
    res = sm.build_features(root, out, n_jobs=2, chunk_size=41, small_pkl_bytes=0)
    assert res["n_written"] == 39 and res["n_chunks_retry_pending"] == 0
    assert res["n_errors"] == {"total": "suppressed"}
    manifest = json.loads((tmp_path / "crash" / "features_parts" / "manifest.json").read_text())
    assert manifest["chunks"]["0"]["errors"] == {"WorkerCrashed": 1}


def test_keyboard_interrupt_is_reraised_after_a_count_line(tmp_path, monkeypatch, capsys):
    root = tmp_path / "root"
    _plain_tree(root, persons=1, events=10)
    real = sm._event_row
    calls = {"n": 0}

    def interrupted(job):
        calls["n"] += 1
        if calls["n"] == 3:
            raise KeyboardInterrupt
        return real(job)

    monkeypatch.setattr(sm, "_event_row", interrupted)
    with pytest.raises(KeyboardInterrupt):
        sm.build_features(root, tmp_path / "ki" / "features.parquet", n_jobs=1, chunk_size=4,
                          small_pkl_bytes=0)
    assert "build_features: interrupted after 0/10 events, 0 chunks kept" in capsys.readouterr().out


def test_progress_lines_count_only(feature_tree, tmp_path, capsys):
    sm.build_features(feature_tree, tmp_path / "progress" / "features.parquet", n_jobs=1, chunk_size=25)
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 3  # 59 events in chunks of 25
    assert lines[0].startswith("build_features: 25/59 events, ") and lines[0].endswith(" errors")
    assert lines[-1] == "build_features: 59/59 events, 1 errors"


def test_quality_report_is_aggregates_and_shows_the_injected_effect(feature_tree, tmp_path, monkeypatch):
    monkeypatch.setattr(sm, "REPORTS", tmp_path / "reports")
    res = sm.build_features(feature_tree, tmp_path / "quality" / "features.parquet", n_jobs=1, chunk_size=20)
    rep = sm.feature_quality_report(res["out_path"])
    text = json.dumps(rep)  # JSON-serialisable: no NaN, no numpy types
    for leak in _leak_strings():
        assert leak not in text, leak
    assert rep["features"]["ppg_hr_mean_all"]["auc_label_high"] > 0.7
    assert "ppg_hr_mean_all" in [t["feature"] for t in rep["top_auc"]["all"]]
    assert isinstance(rep["top_auc"]["pre_only"], list) and rep["top_auc"]["pre_only"]
    top10 = [t["feature"] for t in rep["top_auc"]["all"][:10]]
    assert list(rep["auc_by_source"]) == top10
    assert set(rep["auc_by_source"]["ppg_hr_mean_all"]) == {"ML_MODEL", "SCHEDULED", "SELF_TRIGGERED"}
    assert rep["counts"]["n_folder_key"] == 10 and rep["counts"]["rows_in_middle"] > 0
    assert set(rep["hrm_columns"]) == {"v1", "v2", "v3", "v4"}
    assert set(rep["pressure_columns"]) == {"v1", "v2", "v3", "v4"}
    assert rep["coverage"]["HRM_RAW"]["share_cov_below_0_8"] == 0.0
    assert set(rep["exertion"]["spearman_motion_vs_heart_rate"]) == {"motion_active_frac_all",
                                                                    "motion_active_frac_pre"}
    sm.save_report(rep, "feature_quality")
    assert json.loads((tmp_path / "reports" / "feature_quality.json").read_text()) == rep


def test_quality_gates_on_persons_not_only_rows(tmp_path, monkeypatch):
    monkeypatch.setattr(sm, "REPORTS", tmp_path)
    root = tmp_path / "root"
    _feature_tree(root, people=FEATURE_PEOPLE[:3])  # three persons: under K, although the rows are many
    res = sm.build_features(root, tmp_path / "few" / "features.parquet", n_jobs=1, chunk_size=20)
    rep = sm.feature_quality_report(res["out_path"])
    assert rep["counts"]["rows"] > 10 and rep["counts"]["n_folder_key"] == 3
    assert rep["features"]["ppg_hr_mean_all"]["auc_label_high"] == {"suppressed": "fewer than 10 values"}
    assert rep["features"]["ppg_hr_mean_all"]["p50"] == {"suppressed": "fewer than 10 values"}
    assert rep["top_auc"]["all"] == []


def test_empty_feature_table_gives_suppressed_report(tmp_path, monkeypatch):
    monkeypatch.setattr(sm, "REPORTS", tmp_path)
    res = sm.build_features(tmp_path / "missing_root", tmp_path / "empty" / "features.parquet", n_jobs=1)
    assert res["n_candidates"] == 0 and res["n_written"] == 0 and res["n_errors"] == {}
    assert res["n_chunks_retry_pending"] == 0
    rep = sm.feature_quality_report(res["out_path"])
    json.dumps(rep)
    assert rep["counts"]["rows"] == 0
    assert rep["features"]["ppg_hr_mean_all"]["p50"] == {"suppressed": "fewer than 10 values"}


# ---------------------------------------------------------------------------
# Step 4 (SYNTHETIC only): person split, cross-validated pipeline check, comparison report
# ---------------------------------------------------------------------------
STEP4_PEOPLE = 120  # about 17 people in the test part and 21 per fold: every count is at least K
STEP4_NO_CUT = (0, 1)  # people whose windows all sit in the middle: no cut rows, never in the test
STEP4_METRICS = ("f1_class1", "balanced_accuracy", "f1_macro", "accuracy", "pr_auc", "roc_auc")
SUPPRESSED = {"suppressed": "fewer than 10 values"}
STEP4_SENSORS = ("ACC", "GYR", "GRAV", "HRM", "HRM_RAW", "PRESSURE", "LIGHT")


def _person_id(p):
    """Person ids are >= 1000 and spread out, so no count in a report can equal one."""
    return 5000 + 37 * p


def _step4_frame(n_people=STEP4_PEOPLE, rows=30, seed=0, arousal_mean=56.0, effect=12.0) -> pd.DataFrame:
    """A feature table in the shape of build_features, on synthetic values. The injected effect:
    hrm_v1_mean_pre rises with arousal. The people in STEP4_NO_CUT sit in the middle for every window."""
    rng = np.random.default_rng(seed)
    n = n_people * rows
    person = np.repeat(np.arange(n_people), rows)
    arousal = np.clip(np.round(rng.normal(arousal_mean, 22, n)), 0, 100)
    valence = np.clip(np.round(rng.normal(57, 20, n)), 0, 100)
    arousal[rng.random(n) < 0.08] = 50  # exact 50: no label (D5)
    valence[rng.random(n) < 0.08] = 50
    middle = np.isin(person, STEP4_NO_CUT)
    arousal[middle] = 55
    valence[middle] = 45
    ts = pd.Timestamp("2026-01-05") + pd.to_timedelta(np.arange(n), unit="h")
    frame = pd.DataFrame({
        "event_idx": np.arange(n), "folder_key": 2000 + person, "group_id": _person_id(person),
        "i_group": 1 + person % 2, "emotion_ts": ts, "hour": ts.hour, "weekday": ts.day_of_week,
        "source": rng.choice(["SCHEDULED", "ML_MODEL", "SELF_TRIGGERED"], n, p=[0.6, 0.3, 0.1]),
        "intense_emotion": rng.choice(["YES", "NO", "DONT_KNOW"], n),
        "arousal": arousal, "valence": valence,
        "in_middle": False, "label_high": np.nan,  # placeholders: prepare_step4 recomputes both
    })
    for s in STEP4_SENSORS:
        frame[f"cov_{s}"] = rng.uniform(0.9, 1.0, n)  # whole window: the filter
        frame[f"missing_{s}"] = 0.0
        frame[f"cov_{s}_pre"] = rng.uniform(0.85, 1.0, n)  # pre window: a feature, never a filter
    frame.loc[rng.random(n) < 0.05, "cov_ACC_pre"] = 0.7997  # pre just under 0.8, whole window fine
    frame.loc[rng.random(n) < 0.03, "cov_ACC"] = 0.5  # poor: ACC is strict
    frame.loc[rng.random(n) < 0.02, "cov_HRM"] = np.nan  # no value: poor, HRM is strict
    absent = rng.random(n) < 0.03  # the sensor is absent: not counted, GRAV and LIGHT are lenient
    frame.loc[absent, "cov_LIGHT"] = 0.0
    frame.loc[absent, "missing_LIGHT"] = 1.0
    frame.loc[rng.random(n) < 0.03, "cov_GRAV"] = 0.0
    frame.loc[frame["cov_GRAV"] == 0.0, "missing_GRAV"] = 1.0
    frame["hrm_v1_mean_pre"] = 70 + effect * (arousal > 50) + rng.normal(0, 8, n)
    frame["hrm_v2_mean_pre"] = rng.normal(0.5, 0.1, n)
    frame["hrm_v3_mean_pre"] = rng.normal(10, 1, n)
    frame["hrm_v4_mean_all"] = rng.normal(20, 1, n)
    frame["motion_active_frac_pre"] = rng.uniform(0, 1, n)
    frame["motion_x_all"] = rng.normal(0, 1, n)
    frame["light_mean_pre"] = rng.normal(100, 5, n)
    return frame


@pytest.fixture(scope="module")
def step4_data():
    """(prepared frame, prepare counts, split) on the synthetic table, built once for the module."""
    prepared, counts = sm.prepare_step4(_step4_frame())
    return prepared, counts, sm.make_split(prepared)


def _cv_models() -> dict:
    from sklearn.dummy import DummyClassifier
    from sklearn.linear_model import LogisticRegression

    return {"dummy": DummyClassifier(strategy="most_frequent"),
            "logistic": LogisticRegression(class_weight="balanced", max_iter=2000)}


def _expected_fails(frame: pd.DataFrame) -> dict:
    """Per sensor, the rows that fail the coverage rule. Written out again here, not shared with the code."""
    fails = {}
    for s in STEP4_SENSORS:
        cov = frame[f"cov_{s}"]
        missing = cov.isna() | (frame[f"missing_{s}"] == 1)
        if s in ("ACC", "GYR", "HRM", "HRM_RAW"):  # a missing sensor is poor coverage
            fails[s] = ~(cov >= 0.8) | missing
        else:  # GRAV, PRESSURE, LIGHT: a missing sensor is not counted
            fails[s] = ~missing & ~(cov >= 0.8)
    return fails


def test_prepare_step4_drops_unlabelled_and_poor_coverage_and_counts_add_up(step4_data):
    prepared, counts, _ = step4_data
    frame = _step4_frame()
    labelled = frame["arousal"] != 50
    fails = _expected_fails(frame)
    poor = pd.concat(fails.values(), axis=1).any(axis=1)
    assert list(counts) == ["rows_in", "dropped_label_nan", "dropped_coverage",
                            "dropped_coverage_by_sensor", "rows_out", "n_groups"]
    assert all(type(counts[k]) is int for k in ("rows_in", "dropped_label_nan", "dropped_coverage",
                                                  "rows_out", "n_groups"))
    assert counts["rows_in"] == len(frame)
    assert counts["dropped_label_nan"] == int((~labelled).sum()) > 0
    assert counts["dropped_coverage"] == int((labelled & poor).sum()) > 0
    assert counts["rows_in"] == counts["dropped_label_nan"] + counts["dropped_coverage"] + counts["rows_out"]
    expected_by_sensor = {}
    for s, f in fails.items():
        n = int((labelled & f).sum())
        expected_by_sensor[s] = n if n == 0 or n >= sm.K else "suppressed"
    assert counts["dropped_coverage_by_sensor"] == expected_by_sensor
    assert len(prepared) == counts["rows_out"]
    assert counts["n_groups"] == prepared["group_id"].nunique()
    assert prepared["label_high"].notna().all()
    assert prepared.index.equals(pd.RangeIndex(len(prepared)))
    assert (prepared["cov_ACC_pre"] < 0.8).any()  # a pre-window value under 0.8 is kept


def _coverage_cases() -> pd.DataFrame:
    """Hand-made rows for the coverage rule. Every sensor is good unless the case says otherwise."""
    frame = pd.DataFrame({"row_id": np.arange(14), "group_id": 5000, "arousal": 70.0, "valence": 30.0})
    for s in STEP4_SENSORS:
        frame[f"cov_{s}"] = 1.0
        frame[f"missing_{s}"] = 0.0
        frame[f"cov_{s}_pre"] = 1.0
    cases = {
        1: {"cov_ACC_pre": 0.7997, "cov_ACC": 0.95},  # pre just under 0.8, whole window fine: kept
        2: {"cov_ACC": 0.5},  # poor
        3: {"cov_ACC": 0.0, "missing_ACC": 1.0},  # ACC missing: poor
        4: {"cov_HRM": np.nan, "missing_HRM": np.nan},  # no value for HRM: poor
        5: {"cov_HRM_RAW": 0.0, "missing_HRM_RAW": 1.0},  # HRM_RAW missing: poor
        6: {"cov_GYR": 0.0, "missing_GYR": 1.0},  # GYR missing: poor
        7: {"cov_GRAV": 0.0, "missing_GRAV": 1.0},  # GRAV missing: not counted, kept
        8: {"cov_PRESSURE": 0.0, "missing_PRESSURE": 1.0},  # PRESSURE missing: not counted, kept
        9: {"cov_LIGHT": 0.0, "missing_LIGHT": 1.0},  # LIGHT missing: not counted, kept
        10: {"cov_PRESSURE": 0.5},  # present and low: poor
        11: {"cov_LIGHT": np.nan, "missing_LIGHT": np.nan},  # no value for LIGHT: not counted, kept
        12: {"cov_ACC": 0.8},  # exactly 0.8 is enough
        13: {"arousal": 50.0, "cov_ACC": 0.1},  # no label: dropped as unlabelled, not as coverage
    }
    for row, values in cases.items():
        for col, value in values.items():
            frame.loc[row, col] = value
    return frame


def test_prepare_step4_coverage_rule_row_by_row():
    prepared, counts = sm.prepare_step4(_coverage_cases())
    assert prepared["row_id"].tolist() == [0, 1, 7, 8, 9, 11, 12]
    assert counts["rows_in"] == 14 and counts["dropped_label_nan"] == 1
    assert counts["dropped_coverage"] == 6 and counts["rows_out"] == 7
    assert counts["dropped_coverage_by_sensor"] == {
        "ACC": "suppressed", "GYR": "suppressed", "GRAV": 0, "HRM": "suppressed",
        "HRM_RAW": "suppressed", "PRESSURE": "suppressed", "LIGHT": 0}


def test_prepare_step4_recomputes_labels_and_cut_flags_without_touching_the_input():
    frame = _step4_frame()
    before = frame.copy()
    prepared, _ = sm.prepare_step4(frame)
    a, v = prepared["arousal"], prepared["valence"]
    assert (prepared["label_high"] == (a > 50).astype(float)).all()
    assert (prepared["cut_square"] == ~(a.between(40, 60) & v.between(40, 60))).all()
    assert (prepared["cut_arousal"] == ~a.between(40, 60)).all()
    assert prepared["cut_square"].dtype == bool and prepared["cut_arousal"].dtype == bool
    pd.testing.assert_frame_equal(frame, before)


def test_model_features_pre_and_all_drop_hrm_v2_to_v4_and_the_cut_flags(step4_data):
    prepared, _, _ = step4_data
    cols = list(prepared.columns)
    pre, every = sm.model_features(cols, "pre"), sm.model_features(cols, "all")
    assert {"hrm_v1_mean_pre", "motion_active_frac_pre", "cov_ACC_pre", "light_mean_pre"} <= set(pre)
    assert "motion_x_all" in every and "motion_x_all" not in pre
    assert set(pre) <= set(every)
    for names in (pre, every):
        assert not [c for c in names if c.startswith(("hrm_v2_", "hrm_v3_", "hrm_v4_"))]
        assert not set(names) & {*sm.NON_FEATURES, "cut_square", "cut_arousal"}
    assert every == [c for c in cols if c in set(every)]  # input order kept


def test_model_features_on_plain_names_and_a_bad_segment():
    cols = ["a_pre", "b_all", "hrm_v2_mean_pre", "hrm_v1_mean_pre", "cut_square", "cut_arousal", "hour"]
    assert sm.model_features(cols, "pre") == ["a_pre", "hrm_v1_mean_pre"]
    assert sm.model_features(cols) == ["a_pre", "hrm_v1_mean_pre"]  # pre is the default
    assert sm.model_features(cols, "all") == ["a_pre", "b_all", "hrm_v1_mean_pre"]
    with pytest.raises(ValueError):
        sm.model_features(cols, "post")


def test_make_split_gives_each_person_one_part_and_about_15_percent_to_test(step4_data):
    prepared, _, split = step4_data
    people = prepared["group_id"].nunique()
    assert split["group_id"].is_unique and set(split["group_id"]) == set(prepared["group_id"])
    assert set(split["part"]) == {"test", "fold0", "fold1", "fold2", "fold3", "fold4"}
    n_test = int((split["part"] == "test").sum())
    assert abs(n_test - 0.15 * people) <= 0.85 * people / 5  # within one fold of 15%


def test_make_split_is_deterministic_and_keeps_people_without_cut_rows_out_of_test(step4_data):
    prepared, _, split = step4_data
    pd.testing.assert_frame_equal(sm.make_split(prepared), split)
    parts = split.set_index("group_id")["part"]
    first, second = _person_id(STEP4_NO_CUT[0]), _person_id(STEP4_NO_CUT[1])
    assert parts[first] == "fold0" and parts[second] == "fold1"  # round-robin by sorted id


def test_make_split_needs_rows_in_the_cut():
    df = pd.DataFrame({"group_id": [1, 2], "label_high": [1.0, 0.0], "cut_square": [False, False]})
    with pytest.raises(ValueError):
        sm.make_split(df)


def test_group_split_report_counts_add_up_and_no_person_id_appears(step4_data):
    prepared, _, split = step4_data
    rep = sm.group_split_report(prepared, split)
    text = json.dumps(rep)  # plain JSON types only
    folds = [f"fold{k}" for k in range(5)]
    assert rep["cut_col"] == "cut_square" and rep["n_groups_total"] == prepared["group_id"].nunique()
    assert rep["groups_in_two_parts"] == 0 and rep["groups_unassigned"] == 0
    assert rep["test"]["n_groups"] + sum(rep[f]["n_groups"] for f in folds) == rep["n_groups_total"]
    assert rep["cv_total"]["n_groups"] == rep["n_groups_total"] - rep["test"]["n_groups"]
    assert rep["test"]["rows_all"] + rep["cv_total"]["rows_all"] == len(prepared)
    assert rep["cv_total"]["rows_after_cut"] == sum(rep[f]["rows_after_cut"] for f in folds)
    assert set(rep["test"]["share_by_source_after_cut"]) == {"ML_MODEL", "SCHEDULED", "SELF_TRIGGERED"}
    ids = {int(g) for g in prepared["group_id"].unique()}
    tokens = {int(t) for t in re.findall(r"(?<![\d.])\d+(?![\d.])", text)}  # integer tokens only
    assert not ids & tokens
    for leak in _leak_strings():
        assert leak not in text, leak


def test_group_split_report_flags_a_person_listed_twice_or_missing(step4_data):
    prepared, _, split = step4_data
    twice = pd.concat([split, split.iloc[[0]]], ignore_index=True)
    assert sm.group_split_report(prepared, twice)["groups_in_two_parts"] == 1
    missing = sm.group_split_report(prepared, split.iloc[1:])
    assert missing["groups_unassigned"] == 1 and missing["groups_in_two_parts"] == 0


def test_group_split_report_suppresses_counts_under_k():
    prepared, _ = sm.prepare_step4(_step4_frame(n_people=40))
    rep = sm.group_split_report(prepared, sm.make_split(prepared))
    assert rep["test"]["n_groups"] == "suppressed"  # about 6 people: below K
    assert isinstance(rep["cv_total"]["n_groups"], int)




def test_cv_evaluate_structure_threshold_and_logistic_beats_dummy(step4_data):
    prepared, _, split = step4_data
    features = sm.model_features(prepared.columns, "pre")
    res = sm.cv_evaluate(prepared, split, features, _cv_models(), n_jobs=1)
    json.dumps(res)  # plain JSON types only
    assert res["train_cut"] == "cut_square" and res["tune_metric"] == "balanced_accuracy"
    assert res["n_folds"] == 5 and res["n_features"] == len(features)
    assert set(res["scored_rows"]) == {"main", "realistic", "arousal_cut"}
    assert set(res["models"]) == {"dummy", "logistic"}
    scored_people = split.loc[split["part"] != "test", "group_id"]  # the test people are never scored
    class0_cut = int((prepared["cut_square"] & (prepared["label_high"] == 0)
                      & prepared["group_id"].isin(scored_people)).sum())
    for m in res["models"].values():
        assert {"threshold", "at_0_5", "confusion_matrix", "scheduled_only", "realistic", "arousal_cut_scores",
                "fit_seconds", "size_kb", "latency_ms_per_sample", "false_positive_rate_high_motion",
                "false_positive_rate_low_motion", "n_high_motion_rows", "n_low_motion_rows",
                "n_motion_nan_rows", "high_motion_rule", *STEP4_METRICS} <= set(m)
        assert 0.0 < m["threshold"] < 1.0  # the grid is 0.01 .. 0.99
        assert len(m["f1_class1"]["per_fold"]) == 5
        assert set(m["scheduled_only"]) == set(m["realistic"]) == set(m["arousal_cut_scores"]) == set(STEP4_METRICS)
        assert set(m["at_0_5"]) == {"f1_class1", "balanced_accuracy"}
        assert m["confusion_matrix"]["labels"] == ["0", "1"] and len(m["confusion_matrix"]["counts"]) == 2
        for rate in (m["false_positive_rate_high_motion"], m["false_positive_rate_low_motion"]):
            assert 0.0 <= rate <= 1.0
        for count in ("n_high_motion_rows", "n_low_motion_rows", "n_motion_nan_rows"):
            assert isinstance(m[count], int)
        assert m["high_motion_rule"] == "ge_p75"  # uniform motion: the 75th percentile is not the maximum
        # high, low and missing motion partition the class-0 cut rows
        assert m["n_high_motion_rows"] + m["n_low_motion_rows"] + m["n_motion_nan_rows"] == class0_cut
    logistic, dummy = res["models"]["logistic"], res["models"]["dummy"]
    assert logistic["f1_class1"]["mean"] > dummy["f1_class1"]["mean"]
    assert logistic["roc_auc"]["mean"] > 0.75


def test_cv_evaluate_never_reads_test_rows(step4_data):
    prepared, _, split = step4_data
    features = sm.model_features(prepared.columns, "pre")
    base = sm.cv_evaluate(prepared, split, features, _cv_models(), n_jobs=1)
    rows = prepared["group_id"].isin(split.loc[split["part"] == "test", "group_id"])
    changed = prepared.copy()  # the test people get random features and flipped labels
    changed.loc[rows, features] = np.random.default_rng(1).normal(0, 1000, (int(rows.sum()), len(features)))
    changed.loc[rows, "label_high"] = 1.0 - changed.loc[rows, "label_high"]
    other = sm.cv_evaluate(changed, split, features, _cv_models(), n_jobs=1)
    for name in base["models"]:
        for key in ("threshold", "confusion_matrix", "scheduled_only", "realistic", *STEP4_METRICS):
            assert other["models"][name][key] == base["models"][name][key], (name, key)


def test_cv_evaluate_records_a_failing_model_and_runs_the_others(step4_data):
    from sklearn.base import BaseEstimator, ClassifierMixin

    class BoomError(RuntimeError):
        pass

    class Boom(BaseEstimator, ClassifierMixin):
        def fit(self, X, y):
            raise BoomError(f"row {X.shape[0]} is not a number")

    prepared, _, split = step4_data
    features = sm.model_features(prepared.columns, "pre")
    res = sm.cv_evaluate(prepared, split, features, {"boom": Boom(), **_cv_models()}, n_jobs=1)
    assert res["models"]["boom"] == {"error": "BoomError", "stage": "fit"}  # class name only, never the message
    assert "is not a number" not in json.dumps(res)
    assert res["models"]["logistic"]["f1_class1"]["mean"] is not None
    assert res["models"]["dummy"]["f1_class1"]["mean"] is not None


def test_cv_evaluate_parallel_gives_the_same_numbers_as_one_job(step4_data):
    prepared, _, split = step4_data
    features = sm.model_features(prepared.columns, "pre")
    one = sm.cv_evaluate(prepared, split, features, _cv_models(), n_jobs=1)
    two = sm.cv_evaluate(prepared, split, features, _cv_models(), n_jobs=2)
    # timing differs run to run; size_kb can differ by a few bytes (pickle memo of a pipe that came back
    # from a worker), so only the numbers the decisions rest on are compared
    timing = {"fit_seconds", "latency_ms_per_sample", "size_kb"}
    for name in one["models"]:
        for key in set(one["models"][name]) - timing:
            assert two["models"][name][key] == one["models"][name][key], (name, key)




def test_cv_evaluate_without_the_motion_column_gives_no_motion_rates(step4_data):
    prepared, _, split = step4_data
    features = sm.model_features(prepared.columns, "pre")
    res = sm.cv_evaluate(prepared, split, features, _cv_models(), n_jobs=1, high_motion_col="no_such_column")
    dummy = res["models"]["dummy"]
    for key in ("false_positive_rate_high_motion", "false_positive_rate_low_motion", "n_high_motion_rows",
                "n_low_motion_rows", "n_motion_nan_rows", "high_motion_rule"):
        assert dummy[key] is None, key


def test_confusion_cells_under_k_hide_the_next_smallest_too():
    y = np.array([0] * 40 + [0] * 3 + [1] * 12 + [1] * 20)
    proba = np.array([0.1] * 40 + [0.9] * 3 + [0.1] * 12 + [0.9] * 20)
    assert sm._confusion(y, proba, 0.5) == {"labels": ["0", "1"], "counts": [[40, "suppressed"],
                                                                             ["suppressed", 20]]}


def test_rate_k_hides_a_small_count_of_firing_or_quiet_rows():
    assert sm._rate_k(3, 40) == SUPPRESSED  # 3 rows fired
    assert sm._rate_k(37, 40) == SUPPRESSED  # 3 rows did not fire
    assert sm._rate_k(9, 40) == SUPPRESSED and sm._rate_k(31, 40) == SUPPRESSED  # K - 1 on either side
    assert sm._rate_k(5, 9) == SUPPRESSED  # the denominator is under K
    assert sm._rate_k(0, 40) == 0.0  # no row fired: shown
    assert sm._rate_k(40, 40) == 1.0  # every row fired: shown
    assert sm._rate_k(10, 40) == 0.25 and sm._rate_k(30, 40) == 0.75  # K on either side: shown


@pytest.mark.parametrize("high_proba", [[0.9] * 3 + [0.1] * 37, [0.9] * 37 + [0.1] * 3],
                         ids=["three fired", "three quiet"])
def test_motion_rates_hide_a_small_count_on_either_side(high_proba):
    # 40 class-0 cut rows per motion group; in the high group 3 rows are on the other side of the rate
    v = pd.DataFrame({"fold": 0, "cut": True, "cut_arousal": True, "y": 0, "p75": 0.5, "ceiling": False,
                      "motion": [0.9] * 40 + [0.1] * 40, "proba": high_proba + [0.1] * 40})
    rates = sm._motion_rates(v, 0.6, True)
    assert rates["false_positive_rate_high_motion"] == SUPPRESSED
    assert rates["false_positive_rate_low_motion"] == 0.0  # no low-motion row fired: shown
    assert rates["n_high_motion_rows"] == 40 and rates["n_low_motion_rows"] == 40


def test_pooled_k_hides_the_whole_block_when_one_confusion_cell_is_small():
    y = np.array([0] * 39 + [0] + [1] * 40)  # 40 negatives, 40 positives
    proba = np.array([0.1] * 39 + [0.9] + [0.9] * 40)  # one negative fires: fp = 1, the other cells are large
    frame = pd.DataFrame({"y": y, "proba": proba})
    assert sm._pooled_k(frame, 0.5) == {name: SUPPRESSED for name in sm._METRICS}
    assert isinstance(sm._pooled(frame, 0.5)["balanced_accuracy"], float)  # the plain pooled block would show it


def test_pooled_k_shows_the_metrics_when_every_cell_is_zero_or_at_least_k():
    frame = pd.DataFrame({"y": [1] * 40 + [0] * 40, "proba": [0.9] * 40 + [0.1] * 40})  # tp 40, tn 40, fp = fn = 0
    assert sm._pooled_k(frame, 0.5) == sm._pooled(frame, 0.5)
    assert sm._pooled_k(frame, 0.5)["f1_class1"] == 1.0
    assert sm._pooled_k(frame.iloc[:5], 0.5) == {name: SUPPRESSED for name in sm._METRICS}  # under K rows



def _fake_results() -> dict:
    """A comparison result of the shape cv_evaluate returns (the numbers are invented)."""
    def block(mean):
        return {"mean": mean, "std": 0.02, "per_fold": [mean] * 5}

    def pooled(f1):
        return {name: (f1 if name == "f1_class1" else None) for name in STEP4_METRICS}

    def model(f1, bal, scheduled_f1, realistic_f1):
        return {"threshold": 0.37, "at_0_5": {"f1_class1": f1, "balanced_accuracy": 0.6},
                "f1_class1": block(f1), "balanced_accuracy": block(bal), "f1_macro": block(0.6),
                "accuracy": block(0.7), "pr_auc": block(0.8), "roc_auc": block(0.75),
                "confusion_matrix": {"labels": ["0", "1"], "counts": [[30, 12], [8, 50]]},
                "scheduled_only": pooled(scheduled_f1), "realistic": pooled(realistic_f1),
                "arousal_cut_scores": pooled(f1),
                "false_positive_rate_high_motion": 0.21, "false_positive_rate_low_motion": 0.1,
                "n_high_motion_rows": 400, "n_low_motion_rows": 900, "n_motion_nan_rows": 0,
                "fit_seconds": 1.5, "size_kb": 12.3, "latency_ms_per_sample": 0.05}

    return {"train_cut": "cut_square", "tune_metric": "balanced_accuracy", "n_features": 10, "n_folds": 5,
            "scored_rows": {"main": 900, "realistic": 1500, "arousal_cut": 1200},
            "models": {"logistic": model(0.70, 0.60, 0.72, 0.6),
                       "dummy": model(0.80, 0.50, SUPPRESSED, SUPPRESSED),
                       "svm_rbf": {"error": "MemoryError", "stage": "fit"}}}



def test_comparison_table_has_one_row_per_model_and_failed_models_last():
    table = sm.comparison_table(_fake_results())  # sorted by balanced accuracy, the default
    assert list(table["model"]) == ["logistic", "dummy", "svm_rbf"]
    assert list(table.columns)[0] == "model" and list(table.columns)[-1] == "error"
    assert table.loc[0, "f1_class1"] == "0.7000 ± 0.0200"
    assert table.loc[0, "threshold"] == 0.37
    assert table.loc[1, "realistic_f1_class1"] == sm.SUPPRESSED_TEXT
    assert table.loc[2, "error"] == "MemoryError" and pd.isna(table.loc[2, "f1_class1"])


def test_comparison_table_sort_key_is_chosen_and_checked():
    res = _fake_results()
    assert list(sm.comparison_table(res, sort_by="f1_class1")["model"]) == ["dummy", "logistic", "svm_rbf"]
    assert list(sm.comparison_table(res)["model"]) == ["logistic", "dummy", "svm_rbf"]
    with pytest.raises(ValueError):
        sm.comparison_table(res, sort_by="accuracy")


def test_write_comparison_writes_the_json_and_a_markdown_table(tmp_path, monkeypatch):
    monkeypatch.setattr(sm, "REPORTS", tmp_path)
    res = _fake_results()
    json_path, md_path = sm.write_comparison(res, "comparison_test")
    assert json_path == tmp_path / "comparison_test.json" and md_path == tmp_path / "comparison_test.md"
    assert json.loads(json_path.read_text()) == res
    text = md_path.read_text()
    rows = [line for line in text.splitlines() if line.startswith("|")]
    assert len(rows) == 2 + 3  # header, rule, one row per model
    assert rows[0].startswith("| model |") and "balanced_accuracy" in rows[0]
    assert "cut_square" in text and "n_folds: 5" in text and "0.7000 ± 0.0200" in text
    for leak in _leak_strings():
        assert leak not in text, leak


def test_tune_metric_changes_the_threshold_on_a_weak_signal():
    from sklearn.linear_model import LogisticRegression

    prepared, _ = sm.prepare_step4(_step4_frame(arousal_mean=62.0, effect=3.0))  # signal AUC about 0.6
    split = sm.make_split(prepared)
    features = sm.model_features(prepared.columns, "pre")
    share = prepared.loc[prepared["cut_square"], "label_high"].mean()
    assert 0.68 <= share <= 0.76  # about 72% class 1 after the cut
    models = {"logistic": LogisticRegression(class_weight="balanced", max_iter=2000)}
    by_f1 = sm.cv_evaluate(prepared, split, features, models, tune_metric="f1_class1", n_jobs=1)
    by_ba = sm.cv_evaluate(prepared, split, features, models, tune_metric="balanced_accuracy", n_jobs=1)
    assert by_f1["tune_metric"] == "f1_class1" and by_ba["tune_metric"] == "balanced_accuracy"
    # F1 of class 1 rewards predicting almost everything as 1: the threshold sits in the bottom tail.
    # On this data it is 0.26 (98.7% of rows predicted 1), not the 0.1 or less the brief hoped for: F1 only
    # gains about 0.0006 by dropping the lowest ~1% of probabilities.
    f1_model, ba_model = by_f1["models"]["logistic"], by_ba["models"]["logistic"]
    assert f1_model["threshold"] <= 0.3
    assert ba_model["threshold"] > f1_model["threshold"]
    assert ba_model["balanced_accuracy"]["mean"] > 0.55
    assert f1_model["balanced_accuracy"]["mean"] < ba_model["balanced_accuracy"]["mean"]
    assert ba_model["roc_auc"]["mean"] < 0.7  # weak on purpose


def test_bad_options_are_refused_before_any_fit(step4_data):
    prepared, _, split = step4_data
    features = sm.model_features(prepared.columns, "pre")
    with pytest.raises(ValueError):
        sm.cv_evaluate(prepared, split, features, _cv_models(), tune_metric="roc_auc")
    with pytest.raises(ValueError):
        sm.cv_evaluate(prepared, split, features, _cv_models(), train_cut="cut_other")
    with pytest.raises(ValueError):
        sm.comparison_table(_fake_results(), sort_by="accuracy")


def test_the_three_training_variants_score_the_same_rows(step4_data):
    prepared, _, split = step4_data
    features = sm.model_features(prepared.columns, "pre")
    runs = {variant: sm.cv_evaluate(prepared, split, features, _cv_models(), train_cut=variant, n_jobs=1)
            for variant in ("cut_square", "cut_arousal", None)}
    scored = [run["scored_rows"] for run in runs.values()]
    assert scored[0] == scored[1] == scored[2]
    assert scored[0]["main"] > 0 and scored[0]["main"] < scored[0]["realistic"]  # the middle is in realistic
    assert [run["train_cut"] for run in runs.values()] == ["cut_square", "cut_arousal", None]
    for run in runs.values():
        assert set(run["models"]["logistic"]["arousal_cut_scores"]) == set(STEP4_METRICS)


def test_people_missing_from_the_split_are_refused_by_count(step4_data):
    prepared, _, split = step4_data
    features = sm.model_features(prepared.columns, "pre")
    with pytest.raises(ValueError, match=r"^people missing from the split: 1$"):
        sm.cv_evaluate(prepared, split.iloc[1:], features, _cv_models(), n_jobs=1)


def test_group_id_of_another_kind_is_refused(step4_data):
    prepared, _, split = step4_data
    features = sm.model_features(prepared.columns, "pre")
    as_text = split.assign(group_id=split["group_id"].astype(str))
    with pytest.raises(ValueError, match="group_id"):
        sm.cv_evaluate(prepared, as_text, features, _cv_models(), n_jobs=1)


def test_a_model_with_nan_probabilities_is_an_error_and_the_others_still_run(step4_data):
    from sklearn.base import BaseEstimator, ClassifierMixin

    class NanProba(BaseEstimator, ClassifierMixin):
        def fit(self, X, y):
            self.classes_ = np.array([0, 1])  # a fitted model, so sklearn does not refuse it first
            return self

        def predict_proba(self, X):
            return np.full((len(X), 2), np.nan)

    prepared, _, split = step4_data
    features = sm.model_features(prepared.columns, "pre")
    seen, final = [], {}

    def done(name, result):
        seen.append(name)
        final[name] = result

    res = sm.cv_evaluate(prepared, split, features, {"nan_model": NanProba(), **_cv_models()}, n_jobs=1,
                         on_model_done=done)
    assert res["models"]["nan_model"] == {"error": "ValueError", "stage": "predict"}
    assert seen == ["nan_model", "dummy", "logistic"]  # called once per model, in order
    assert final == res["models"]
    assert res["models"]["logistic"]["f1_class1"]["mean"] is not None



def test_motion_at_a_saturated_75th_percentile_takes_the_rows_at_the_max_as_high(step4_data):
    prepared, _, split = step4_data
    saturated = prepared.copy()
    saturated.loc[np.random.default_rng(3).random(len(saturated)) < 0.4, "motion_active_frac_pre"] = 1.0
    features = sm.model_features(prepared.columns, "pre")
    dummy = sm.cv_evaluate(saturated, split, features, _cv_models(), n_jobs=1)["models"]["dummy"]
    # the 75th percentile of every training fold is the ceiling, so the high group is the rows at the max
    assert dummy["high_motion_rule"] == "at_max"
    scored = saturated["group_id"].isin(split.loc[split["part"] != "test", "group_id"])  # test is never scored
    at_max = scored & saturated["cut_square"] & (saturated["label_high"] == 0) & (saturated["motion_active_frac_pre"] == 1.0)
    assert dummy["n_high_motion_rows"] == int(at_max.sum()) and dummy["n_high_motion_rows"] >= sm.K
    assert dummy["n_low_motion_rows"] >= sm.K
    assert dummy["false_positive_rate_high_motion"] == 1.0  # the dummy predicts 1 for every row
    class0_cut = int((scored & saturated["cut_square"] & (saturated["label_high"] == 0)).sum())
    assert dummy["n_high_motion_rows"] + dummy["n_low_motion_rows"] + dummy["n_motion_nan_rows"] == class0_cut


def test_group_split_report_hides_a_share_when_its_count_is_hidden():
    # 40 people, 10 cut rows each: ML_MODEL has 5 rows (under K), SELF_TRIGGERED 95, SCHEDULED 300
    n = 400
    group = 5000 + 37 * (np.arange(n) // 10)
    source = np.array(["SCHEDULED"] * 300 + ["ML_MODEL"] * 5 + ["SELF_TRIGGERED"] * 95)
    label = np.zeros(n)
    label[:5] = 1.0  # only 5 high rows
    df = pd.DataFrame({"group_id": group, "source": source, "label_high": label, "cut_square": True})
    split = pd.DataFrame({"group_id": np.unique(group), "part": "test"})
    test = sm.group_split_report(df, split)["test"]
    assert test["rows_after_cut"] == 400
    assert test["share_high_after_cut"] == SUPPRESSED  # 5 high rows: the share would show the count
    by = test["share_by_source_after_cut"]
    assert by["ML_MODEL"] == {"rows": "suppressed", "share": SUPPRESSED}
    assert by["SELF_TRIGGERED"] == {"rows": "suppressed", "share": SUPPRESSED}  # next-smallest: total is known
    assert by["SCHEDULED"] == {"rows": 300, "share": 0.75}


def _split_block(people, rows_all, rows_after_cut, share_high, by_source) -> dict:
    """A group_split_report block with the keys split_report_table reads."""
    return {"n_groups": people, "rows_all": rows_all, "rows_after_cut": rows_after_cut,
            "share_high_after_cut": share_high, "share_by_source_after_cut": by_source}


def test_save_split_round_trip_keeps_people_parts_and_types(step4_data, tmp_path):
    split = step4_data[2]  # the module fixture: never changed here
    data = tmp_path / "data"
    path = data / "processed" / "split.parquet"  # the parent directory does not exist yet
    saved = sm.save_split(split, str(path), data_dir=data)
    assert saved == {"n_groups": int(split["group_id"].nunique()), "n_parts": int(split["part"].nunique())}
    assert all(type(v) is int for v in saved.values())
    assert path.exists()
    loaded = sm.load_split(str(path), data_dir=data)
    pd.testing.assert_frame_equal(loaded, split.reset_index(drop=True))
    assert loaded["group_id"].dtype == np.int64
    assert loaded["part"].map(type).eq(str).all()


@pytest.mark.parametrize("breaks", ["duplicate_group", "bad_part", "extra_column", "missing_column",
                                    "float_group", "missing_group", "no_people"])
def test_save_split_refuses_a_bad_table_and_writes_nothing(step4_data, tmp_path, breaks):
    split = step4_data[2]
    if breaks == "duplicate_group":
        split = pd.concat([split, split.iloc[:1]], ignore_index=True)
    elif breaks == "bad_part":
        split = split.assign(part=np.where(split.index == 0, "fold5", split["part"]))
    elif breaks == "extra_column":
        split = split.assign(rows=1)
    elif breaks == "missing_column":
        split = split[["group_id"]]
    elif breaks == "float_group":
        split = split.astype({"group_id": float})
    elif breaks == "missing_group":
        split = split.astype({"group_id": "Int64"})
        split.loc[0, "group_id"] = pd.NA
    else:
        split = split.iloc[:0]
    data = tmp_path / "data"
    with pytest.raises(ValueError):
        sm.save_split(split, data / "split.parquet", data_dir=data)
    assert not (data / "split.parquet").exists()


def test_save_split_refuses_reports_and_paths_outside_data(step4_data, tmp_path, monkeypatch):
    monkeypatch.setattr(sm, "REPORTS", tmp_path / "reports")
    split = step4_data[2]
    # under reports/ (also reached through ..): refused by the reports rule, even inside the data dir
    for bad in (tmp_path / "reports" / "split.parquet",
                tmp_path / "data" / ".." / "reports" / "split.parquet"):
        with pytest.raises(ValueError, match="reports"):
            sm.save_split(split, bad, data_dir=tmp_path)
    # outside the data dir
    with pytest.raises(ValueError):
        sm.save_split(split, tmp_path / "elsewhere" / "split.parquet", data_dir=tmp_path / "data")
    assert not (tmp_path / "reports").exists() and not (tmp_path / "elsewhere").exists()


def test_split_functions_default_to_the_project_data_dir():
    import inspect

    assert sm.DATA_DIR == Path(sm.__file__).resolve().parent.parent / "data"
    for fn in (sm.save_split, sm.load_split):
        assert inspect.signature(fn).parameters["data_dir"].default == sm.DATA_DIR


def test_load_split_casts_types_and_refuses_a_bad_file(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    pd.DataFrame({"group_id": np.array([7, 9], dtype=np.int32), "part": ["test", "fold0"]}).to_parquet(
        data / "ok.parquet", index=False)
    loaded = sm.load_split(data / "ok.parquet", data_dir=data)
    assert loaded["group_id"].dtype == np.int64 and list(loaded["group_id"]) == [7, 9]
    assert list(loaded["part"]) == ["test", "fold0"]
    pd.DataFrame({"group_id": [7, 7], "part": ["test", "fold0"]}).to_parquet(data / "dup.parquet", index=False)
    with pytest.raises(ValueError):
        sm.load_split(data / "dup.parquet", data_dir=data)
    pd.DataFrame({"group_id": [7], "part": ["fold9"]}).to_parquet(data / "part.parquet", index=False)
    with pytest.raises(ValueError):
        sm.load_split(data / "part.parquet", data_dir=data)


def test_load_split_refuses_a_file_under_reports(tmp_path, monkeypatch):
    monkeypatch.setattr(sm, "REPORTS", tmp_path / "reports")
    (tmp_path / "reports").mkdir()
    pd.DataFrame({"group_id": [7], "part": ["test"]}).to_parquet(
        tmp_path / "reports" / "split.parquet", index=False)
    with pytest.raises(ValueError, match="reports"):
        sm.load_split(tmp_path / "reports" / "split.parquet", data_dir=tmp_path)


def test_split_report_table_has_one_row_per_part_in_order(step4_data):
    prepared, _, split = step4_data
    rep = sm.group_split_report(prepared, split)
    table = sm.split_report_table(rep)
    assert isinstance(table, pd.DataFrame)
    assert list(table.index) == ["test", "fold0", "fold1", "fold2", "fold3", "fold4", "cv_total"]
    assert list(table.columns) == ["people", "rows (all)", "rows after cut", "high share after cut",
                                   "SCHEDULED share", "ML_MODEL share", "SELF_TRIGGERED share"]
    assert table.loc["test", "people"] == rep["test"]["n_groups"]
    assert table.loc["cv_total", "rows after cut"] == rep["cv_total"]["rows_after_cut"]
    assert table.loc["fold2", "SCHEDULED share"] == rep["fold2"]["share_by_source_after_cut"]["SCHEDULED"]["share"]


def test_split_report_table_reads_suppressed_as_lt_10_and_missing_as_nan():
    hidden = {"suppressed": "fewer than 10 values"}
    by_test = {"SCHEDULED": {"rows": 25, "share": 0.8333},
               "ML_MODEL": {"rows": "suppressed", "share": hidden},
               "SELF_TRIGGERED": {"rows": 0, "share": 0.0}}
    rep = {  # the folds are given out of order and fold0 has nothing shown
        "cv_total": _split_block(20, 200, 150, 0.7, {"SCHEDULED": {"rows": 120, "share": 0.8}}),
        "fold1": _split_block(5, 90, 70, 0.6, {"SCHEDULED": {"rows": 60, "share": 0.5714}}),
        "fold0": _split_block("suppressed", "suppressed", "suppressed", hidden, {}),
        "test": _split_block("suppressed", 40, 30, hidden, by_test),
    }
    table = sm.split_report_table(rep)
    assert table.shape == (4, 7)
    assert list(table.index) == ["test", "fold0", "fold1", "cv_total"]
    test = table.loc["test"]
    assert test["people"] == "<10" and test["rows (all)"] == 40 and test["rows after cut"] == 30
    assert test["high share after cut"] == "<10"
    assert test["SCHEDULED share"] == 0.8333
    assert test["ML_MODEL share"] == "<10"
    assert test["SELF_TRIGGERED share"] == 0.0  # a shown zero stays a number
    fold0 = table.loc["fold0"]
    assert fold0[["people", "rows (all)", "rows after cut", "high share after cut"]].eq("<10").all()
    assert fold0[["SCHEDULED share", "ML_MODEL share", "SELF_TRIGGERED share"]].isna().all()
    fold1 = table.loc["fold1"]
    assert fold1["people"] == 5 and fold1["SCHEDULED share"] == 0.5714
    assert pd.isna(fold1["ML_MODEL share"]) and pd.isna(fold1["SELF_TRIGGERED share"])
    assert table.loc["cv_total", "people"] == 20


# ---------------------------------------------------------------------------
# Step 4b: per-person baseline, heart rate in excess of motion, feature sets, the eight models, the grid
# ---------------------------------------------------------------------------
class _FailsToFit(BaseEstimator):
    """Its fit raises: cv_evaluate records the class name and runs the other models."""

    def fit(self, X, y=None):
        raise RuntimeError("on purpose")


class _Interrupts(BaseEstimator):
    """Its fit is interrupted: not an Exception, so it stops the run (a crash, as far as the grid can tell)."""

    def fit(self, X, y=None):
        raise KeyboardInterrupt


def _d3_table(n_people=STEP4_PEOPLE, rows=30):
    """The step-4 synthetic table with heart rate driven by motion, and the ppg, motion_*_early columns
    the D3 sets need. Returns (prepared table with the _pdev columns, split)."""
    frame = _step4_frame(n_people=n_people, rows=rows)
    rng = np.random.default_rng(1)
    n = len(frame)
    motion = frame["motion_active_frac_pre"].to_numpy()
    frame["hrm_v1_mean_pre"] = frame["hrm_v1_mean_pre"] + 30 * motion  # exertion raises the heart rate
    frame["ppg_hr_mean_pre"] = frame["hrm_v1_mean_pre"] + rng.normal(0, 3, n)
    frame["ppg_rmssd_pre"] = rng.normal(40, 8, n)
    frame["motion_linmag_mean_pre"] = motion + rng.normal(0, 0.05, n)
    frame["motion_linmag_mean_early"] = motion + rng.normal(0, 0.05, n)
    frame, _ = sm.add_person_baseline(frame, sm.person_baseline_columns(frame.columns))  # before prepare_step4
    prepared, _ = sm.prepare_step4(frame)
    return prepared, sm.make_split(prepared)


@pytest.fixture(scope="module")
def d3_data():
    return _d3_table(n_people=60, rows=20)  # small: the all-models run must stay under a minute


def _exertion_frame(n=2000, seed=0) -> pd.DataFrame:
    """hr = 2 * motion + noise + signal, with signal independent of motion."""
    rng = np.random.default_rng(seed)
    motion = rng.uniform(0, 10, n)
    signal = rng.integers(0, 2, n).astype(float)
    hr = 2 * motion + rng.normal(0, 0.5, n) + signal
    return pd.DataFrame({"hr": hr, "motion": motion, "signal": signal})


def test_add_person_baseline_subtracts_each_persons_median_and_keeps_nan():
    df = pd.DataFrame({"group_id": [1, 1, 1, 2, 2, 3], "x": [10.0, 20.0, np.nan, 5.0, 7.0, np.nan]})
    before = df.copy()
    out, names = sm.add_person_baseline(df, ["x", "not_a_column"])
    assert names == ["x_pdev"]
    # person 1: the median of 10 and 20 is 15 (the NaN is skipped); person 3 has no value, so NaN
    np.testing.assert_allclose(out["x_pdev"].to_numpy(), [-5.0, 5.0, np.nan, -1.0, 1.0, np.nan])
    pd.testing.assert_frame_equal(df, before)  # the input is not changed


def test_add_person_baseline_reads_no_label_columns():
    df = pd.DataFrame({"group_id": [1, 1, 2, 2], "hrm_v1_mean_pre": [60.0, 80.0, 90.0, 70.0]})
    labelled = df.assign(arousal=[10, 90, 50, 60], valence=[20, 80, 40, 30], label_high=[0, 1, 0, 1])
    plain, names = sm.add_person_baseline(df, ["hrm_v1_mean_pre"])
    with_labels, names_labelled = sm.add_person_baseline(labelled, ["hrm_v1_mean_pre"])
    assert names == names_labelled == ["hrm_v1_mean_pre_pdev"]
    assert list(plain.columns) == ["group_id", "hrm_v1_mean_pre", "hrm_v1_mean_pre_pdev"]
    pd.testing.assert_series_equal(plain["hrm_v1_mean_pre_pdev"], with_labels["hrm_v1_mean_pre_pdev"])


def test_person_baseline_columns_are_the_pre_sensor_features_only(d3_data):
    prepared, _ = d3_data
    names = sm.person_baseline_columns(prepared.columns)
    assert {"hrm_v1_mean_pre", "ppg_hr_mean_pre", "motion_linmag_mean_pre"} <= set(names)
    assert names == [c for c in sm.model_features(prepared.columns, "pre")
                     if c.startswith(("hrm_v1_", "ppg_", "motion_", "pressure_", "ped_"))]
    small = ["hrm_v1_mean_pre", "cov_ACC_pre", "gapmax_ACC_pre_s", "light_mean_pre", "ppg_rmssd_pre",
             "ped_steps_gain_pre", "pressure_v1_slope_pre", "motion_x_all", "hrm_v2_mean_pre"]
    assert sm.person_baseline_columns(small) == ["hrm_v1_mean_pre", "ppg_rmssd_pre", "ped_steps_gain_pre",
                                                 "pressure_v1_slope_pre"]


def test_hr_excess_takes_out_the_motion_part_and_keeps_the_signal():
    df = _exertion_frame()
    h = sm.HrExcess(["hr"], ["motion"]).fit(df)
    assert h.regressions_["hr"].coef_[0] == pytest.approx(2.0, abs=0.05)
    excess = h.transform(df)["hr_excess"].to_numpy()
    corr_hr = np.corrcoef(df["hr"], df["signal"])[0, 1]
    corr_excess = np.corrcoef(excess, df["signal"])[0, 1]
    assert corr_excess > 0.6 and abs(corr_hr) < 0.2
    assert abs(corr_excess) > 3 * abs(corr_hr)  # far more than the raw heart rate


def test_hr_excess_is_fitted_on_the_training_rows_only():
    train, other = _exertion_frame(seed=0), _exertion_frame(seed=1)
    other["hr"] = 5 * other["motion"] - 40  # another relation: it must not move the fit
    h = sm.HrExcess(["hr"], ["motion"]).fit(train)
    coef = h.regressions_["hr"].coef_.copy()
    intercept = float(h.regressions_["hr"].intercept_)
    out = h.transform(other)
    assert np.array_equal(h.regressions_["hr"].coef_, coef)
    np.testing.assert_allclose(out["hr_excess"], other["hr"] - (intercept + coef[0] * other["motion"]))


def test_hr_excess_defaults_missing_values_clone_and_refused_input():
    from sklearn.base import clone
    from sklearn.exceptions import NotFittedError

    rng = np.random.default_rng(2)
    n = 60
    motion = rng.uniform(0, 1, n)
    df = pd.DataFrame({"hrm_v1_mean_pre": 60 + 20 * motion + rng.normal(0, 1, n),
                       "ppg_hr_mean_pre": 60 + 20 * motion + rng.normal(0, 1, n),
                       "motion_active_frac_pre": motion, "motion_gyro_mean_early": rng.normal(0, 1, n),
                       "other": 1.0})
    df.loc[3, "hrm_v1_mean_pre"] = np.nan  # no heart rate: no excess
    df.loc[5, "motion_active_frac_pre"] = np.nan  # no motion: imputed
    h = sm.HrExcess().fit(df)
    assert h.hr_cols_ == ["hrm_v1_mean_pre", "ppg_hr_mean_pre"]  # hrm_v1_mean_early is not in the table
    assert h.motion_cols_ == ["motion_active_frac_pre", "motion_gyro_mean_early"]
    out = h.transform(df)
    assert list(out.columns) == [*df.columns, "hrm_v1_mean_pre_excess", "ppg_hr_mean_pre_excess"]
    assert np.isnan(out.loc[3, "hrm_v1_mean_pre_excess"]) and np.isfinite(out.loc[3, "ppg_hr_mean_pre_excess"])
    assert np.isfinite(out.loc[5, "hrm_v1_mean_pre_excess"])
    assert "hrm_v1_mean_pre_excess" not in df.columns  # the input is not changed
    assert clone(h).get_params() == h.get_params()
    with pytest.raises(TypeError):
        h.transform(df.to_numpy())
    with pytest.raises(NotFittedError):
        sm.HrExcess(["hr"], ["motion"]).transform(df)
    with pytest.raises(ValueError):
        sm.HrExcess(["hrm_v1_mean_pre"], []).fit(df)


def test_feature_set_names_pdev_columns_and_the_excess_flag(d3_data):
    prepared, _ = d3_data
    cols = list(prepared.columns)
    pdev = [f"{c}_pdev" for c in sm.person_baseline_columns(cols)]
    assert pdev and all(c in cols for c in pdev)
    pre, every = sm.feature_set(cols, "pre"), sm.feature_set(cols, "all")
    assert pre == {"features": sm.model_features(cols, "pre"), "hr_excess": False}
    assert every == {"features": [c for c in sm.model_features(cols, "all") if not c.endswith("_pdev")],
                     "hr_excess": False}  # the _pdev columns are never part of pre or all
    assert sm.feature_set(cols, "pre_d3") == {"features": [*pre["features"], *pdev], "hr_excess": True}
    assert sm.feature_set(cols, "all_d3") == {"features": [*every["features"], *pdev], "hr_excess": True}
    with pytest.raises(ValueError, match="feature set"):
        sm.feature_set(cols, "pre_d4")


def test_feature_set_d3_refuses_a_table_without_the_pdev_columns(d3_data):
    prepared, _ = d3_data
    raw = [c for c in prepared.columns if not c.endswith("_pdev")]
    n = len(sm.person_baseline_columns(raw))
    with pytest.raises(ValueError, match=f"{n} _pdev columns"):
        sm.feature_set(raw, "pre_d3")
    assert sm.feature_set(raw, "pre")["hr_excess"] is False  # the plain sets need no _pdev


def test_excess_columns_defaults_and_refusals(d3_data):
    prepared, split = d3_data
    features = sm.feature_set(prepared.columns, "pre")["features"]
    hr, motion = sm._excess_columns(features, True)
    assert hr == ["hrm_v1_mean_pre", "ppg_hr_mean_pre", "ppg_rmssd_pre"]
    assert motion == [c for c in features if c.startswith("motion_") and c.endswith(("_pre", "_early"))]
    assert sm._excess_columns(features, False) == (None, None)
    with pytest.raises(ValueError, match="need hr_excess"):
        sm._excess_columns(features, False, hr_cols=["hrm_v1_mean_pre"])
    with pytest.raises(ValueError, match="at least one"):
        sm.cv_evaluate(prepared, split, ["motion_active_frac_pre"], _cv_models(), n_jobs=1, hr_excess=True)
    with pytest.raises(ValueError, match="not features"):
        sm.cv_evaluate(prepared, split, features, _cv_models(), n_jobs=1, hr_excess=True,
                       hr_cols=["hrm_v9_mean_pre"])


def test_step4_models_are_the_eight_and_each_has_predict_proba():
    from sklearn.base import clone

    models = sm.step4_models()
    assert list(models) == ["baseline_majority", "logistic_regression", "decision_tree_d6", "random_forest",
                            "hist_gradient_boosting", "small_mlp", "linear_svm", "rbf_svm"]
    rng = np.random.default_rng(3)
    X = rng.normal(size=(120, 4))
    y = (X[:, 0] + rng.normal(0, 1, 120) > 0).astype(int)
    for name, model in models.items():
        proba = clone(model).fit(X, y).predict_proba(X)
        assert proba.shape == (120, 2) and np.isfinite(proba).all(), name


def test_cv_evaluate_with_hr_excess_runs_all_eight_and_counts_the_excess_columns(d3_data):
    prepared, split = d3_data
    fs = sm.feature_set(prepared.columns, "pre_d3")
    res = sm.cv_evaluate(prepared, split, fs["features"], sm.step4_models(), n_jobs=1, hr_excess=True)
    json.dumps(res)  # plain JSON types only
    assert res["hr_excess"] is True
    assert res["n_features"] == len(fs["features"]) + 3  # hrm_v1_mean_pre, ppg_hr_mean_pre, ppg_rmssd_pre
    assert set(res["models"]) == set(sm.step4_models())
    failed = {name: m["error"] for name, m in res["models"].items() if "error" in m}
    assert not failed, failed
    for m in res["models"].values():
        assert 0.0 <= m["balanced_accuracy"]["mean"] <= 1.0


def _grid_results() -> list:
    """Two configs of the shape run_grid returns, built on the invented numbers of _fake_results."""
    first = {**_fake_results(), "config_label": "pre", "feature_set": "pre"}
    second = {**_fake_results(), "config_label": "pre_d3", "feature_set": "pre_d3", "n_features": 13,
              "train_cut": None}
    second["models"]["dummy"]["scheduled_only"]["balanced_accuracy"] = SUPPRESSED
    return [first, second]


def test_grid_table_has_one_row_per_config_and_model_sorted_by_balanced_accuracy():
    table = sm.grid_table(_grid_results())
    assert list(table.columns) == ["config", "model", "features", "train_cut", "balanced_accuracy", "f1_class1",
                                   "roc_auc", "pr_auc", "threshold", "scheduled bal. acc", "realistic bal. acc",
                                   "arousal-cut bal. acc", "FP high motion", "FP low motion", "size_kb",
                                   "fit_seconds", "latency_ms", "error"]
    assert list(zip(table["config"], table["model"])) == [
        ("pre", "logistic"), ("pre_d3", "logistic"), ("pre", "dummy"), ("pre_d3", "dummy"),
        ("pre", "svm_rbf"), ("pre_d3", "svm_rbf")]  # failed models last, ties keep the config order
    assert list(table.loc[4:5, "error"]) == ["MemoryError (fit)", "MemoryError (fit)"]
    assert table.loc[0, "balanced_accuracy"] == "0.6000 ± 0.0200"
    assert table.loc[0, "features"] == 10 and table.loc[1, "features"] == 13
    assert table.loc[0, "train_cut"] == "cut_square" and table.loc[1, "train_cut"] == "all labelled rows"
    assert table.loc[3, "scheduled bal. acc"] == sm.SUPPRESSED_TEXT  # pre_d3, dummy: its scheduled count is hidden
    assert table.loc[0, "FP high motion"] == 0.21


def test_write_grid_comparison_writes_one_markdown_table_and_nothing_else(tmp_path, monkeypatch):
    monkeypatch.setattr(sm, "REPORTS", tmp_path)
    path = sm.write_grid_comparison(_grid_results(), "grid_md")
    assert path == tmp_path / "grid_md.md"
    text = path.read_text()
    rows = [line for line in text.splitlines() if line.startswith("|")]
    assert len(rows) == 2 + 6  # header, rule, one row per config and model
    assert rows[0].startswith("| config | model | features |")
    assert list(tmp_path.iterdir()) == [path]
    for leak in _leak_strings():
        assert leak not in text, leak


def test_run_grid_saves_after_every_model_and_a_failed_model_does_not_stop_the_grid(d3_data, tmp_path,
                                                                                    monkeypatch):
    from sklearn.dummy import DummyClassifier
    from sklearn.linear_model import LogisticRegression

    monkeypatch.setattr(sm, "REPORTS", tmp_path)
    prepared, split = d3_data
    saved = []
    real_save = sm.save_report

    def spy(obj, name):  # records how many models each save holds
        saved.append(sum(len(cfg["models"]) for cfg in obj))
        return real_save(obj, name)

    monkeypatch.setattr(sm, "save_report", spy)
    configs = [
        {"label": "pre, square cut", "feature_set": "pre", "train_cut": "cut_square",
         "models": {"dummy": DummyClassifier(strategy="most_frequent"), "broken": _FailsToFit()}},
        {"label": "pre_d3, arousal cut", "feature_set": "pre_d3", "train_cut": "cut_arousal",
         "models": {"logistic": LogisticRegression(class_weight="balanced", max_iter=2000),
                    "broken": _FailsToFit()}},
    ]
    results = sm.run_grid(prepared, split, configs, "grid_test", n_jobs=1)
    assert saved == [1, 2, 2, 3, 4, 4]  # after each model, and again after each config
    saved_json = json.loads((tmp_path / "grid_test.json").read_text())
    assert [cfg["config_label"] for cfg in saved_json] == ["pre, square cut", "pre_d3, arousal cut"]
    assert [cfg["feature_set"] for cfg in results] == ["pre", "pre_d3"]
    assert results[1]["hr_excess"] is True and results[1]["partial"] is False
    assert results[1]["n_features"] == len(sm.feature_set(prepared.columns, "pre_d3")["features"]) + 3
    assert saved_json[0]["models"]["broken"] == {"error": "RuntimeError", "stage": "fit"}
    assert "balanced_accuracy" in saved_json[1]["models"]["logistic"]
    rows = [line for line in (tmp_path / "grid_test.md").read_text().splitlines() if line.startswith("|")]
    assert len(rows) == 2 + 4 and rows[0].startswith("| config |")
    json.dumps(results)


def test_a_crash_keeps_the_models_that_finished(d3_data, tmp_path, monkeypatch):
    from sklearn.dummy import DummyClassifier

    monkeypatch.setattr(sm, "REPORTS", tmp_path)
    prepared, split = d3_data
    configs = [{"label": "pre", "feature_set": "pre", "train_cut": "cut_square",
                "models": {"dummy": DummyClassifier(strategy="most_frequent"), "interrupted": _Interrupts()}}]
    with pytest.raises(KeyboardInterrupt):
        sm.run_grid(prepared, split, configs, "grid_crash", n_jobs=1)
    saved = json.loads((tmp_path / "grid_crash.json").read_text())
    assert list(saved[0]["models"]) == ["dummy"] and saved[0]["partial"] is True
    assert "balanced_accuracy" in saved[0]["models"]["dummy"]
    assert (tmp_path / "grid_crash.md").exists()


def test_load_grid_gives_pick_final_the_same_pick_as_the_live_results(d3_data, tmp_path, monkeypatch):
    from sklearn.dummy import DummyClassifier
    from sklearn.linear_model import LogisticRegression

    monkeypatch.setattr(sm, "REPORTS", tmp_path)
    prepared, split = d3_data
    configs = [{"label": "pre", "feature_set": "pre", "train_cut": "cut_square",
                "models": {"dummy": DummyClassifier(strategy="most_frequent"),
                           "logistic": LogisticRegression(class_weight="balanced", max_iter=2000)}},
               {"label": "pre_d3", "feature_set": "pre_d3", "train_cut": None,
                "models": {"logistic": LogisticRegression(class_weight="balanced", max_iter=2000),
                           "broken": _FailsToFit()}}]
    results = sm.run_grid(prepared, split, configs, "grid_resume", n_jobs=1)
    loaded = sm.load_grid("grid_resume")
    assert loaded == json.loads(json.dumps(results))
    assert sm.pick_final(loaded) == sm.pick_final(results)


def test_load_grid_skips_the_config_that_was_running_at_a_crash(d3_data, tmp_path, monkeypatch):
    from sklearn.dummy import DummyClassifier

    monkeypatch.setattr(sm, "REPORTS", tmp_path)
    prepared, split = d3_data
    configs = [{"label": "pre", "feature_set": "pre", "train_cut": "cut_square",
                "models": {"dummy": DummyClassifier(strategy="most_frequent")}},
               {"label": "pre_d3", "feature_set": "pre_d3", "train_cut": "cut_square",
                "models": {"dummy": DummyClassifier(strategy="most_frequent"), "interrupted": _Interrupts()}}]
    with pytest.raises(KeyboardInterrupt):
        sm.run_grid(prepared, split, configs, "grid_partial", n_jobs=1)
    saved = json.loads((tmp_path / "grid_partial.json").read_text())
    assert [cfg["partial"] for cfg in saved] == [False, True]  # the running config is in the save
    loaded = sm.load_grid("grid_partial")
    assert [cfg["config_label"] for cfg in loaded] == ["pre"]
    assert list(sm.pick_final(loaded)["family_best"]) == ["pre"]


def test_load_grid_refuses_a_save_with_no_finished_config(d3_data, tmp_path, monkeypatch):
    from sklearn.dummy import DummyClassifier

    monkeypatch.setattr(sm, "REPORTS", tmp_path)
    prepared, split = d3_data
    configs = [{"label": "pre", "feature_set": "pre", "train_cut": "cut_square",
                "models": {"dummy": DummyClassifier(strategy="most_frequent"), "interrupted": _Interrupts()}}]
    with pytest.raises(KeyboardInterrupt):
        sm.run_grid(prepared, split, configs, "grid_none", n_jobs=1)
    with pytest.raises(ValueError, match="no finished config"):
        sm.load_grid("grid_none")


def test_run_grid_refuses_bad_configs_before_any_fit(d3_data, tmp_path, monkeypatch):
    from sklearn.dummy import DummyClassifier

    monkeypatch.setattr(sm, "REPORTS", tmp_path)
    prepared, split = d3_data
    model = {"dummy": DummyClassifier(strategy="most_frequent")}
    twice = [{"label": "a", "feature_set": "pre", "train_cut": "cut_square", "models": model}] * 2
    with pytest.raises(ValueError, match="unique"):
        sm.run_grid(prepared, split, twice, "grid_bad", n_jobs=1)
    bad_set = [{"label": "a", "feature_set": "all_d4", "train_cut": "cut_square", "models": model}]
    with pytest.raises(ValueError, match="feature set"):
        sm.run_grid(prepared, split, bad_set, "grid_bad", n_jobs=1)
    assert list(tmp_path.iterdir()) == []  # nothing saved


@pytest.mark.parametrize("kind", ["missing_key", "unknown_set", "no_pdev", "bad_cut", "no_models"])
def test_run_grid_checks_every_config_before_any_fit(d3_data, tmp_path, monkeypatch, kind):
    from sklearn.dummy import DummyClassifier

    monkeypatch.setattr(sm, "REPORTS", tmp_path)
    prepared, split = d3_data
    table, fitted = prepared, []
    monkeypatch.setattr(sm, "cv_evaluate", lambda *a, **k: fitted.append(1))

    def config(label, feature_set="pre"):
        return {"label": label, "feature_set": feature_set, "train_cut": "cut_square",
                "models": {"dummy": DummyClassifier(strategy="most_frequent")}}

    bad = config("bad", "pre_d3" if kind == "no_pdev" else "pre")
    if kind == "missing_key":
        del bad["train_cut"]
    elif kind == "unknown_set":
        bad["feature_set"] = "all_d4"
    elif kind == "no_pdev":  # the table without its _pdev columns: the pre_d3 set cannot be built
        table = prepared[[c for c in prepared.columns if not c.endswith("_pdev")]]
    elif kind == "bad_cut":
        bad["train_cut"] = "cut_everything"
    else:
        bad["models"] = {}
    with pytest.raises(ValueError, match="config 2"):
        sm.run_grid(table, split, [config("a"), config("b"), bad], "grid_check", n_jobs=1)
    assert fitted == []  # the two good configs were not fitted either
    assert list(tmp_path.iterdir()) == []  # and nothing was written


def test_a_failed_write_keeps_the_old_file_and_leaves_no_temp_file(tmp_path, monkeypatch):
    monkeypatch.setattr(sm, "REPORTS", tmp_path)
    json_path = sm.save_report({"a": 1}, "atomic")
    md_path = sm.write_grid_comparison(_grid_results(), "atomic_grid")
    old_md = md_path.read_text()

    def disk_full(src, dst):
        raise OSError("disk full")

    monkeypatch.setattr(sm.os, "replace", disk_full)
    with pytest.raises(OSError):
        sm.save_report({"a": 2}, "atomic")
    with pytest.raises(OSError):
        sm.write_grid_comparison(_grid_results()[:1], "atomic_grid")
    assert json.loads(json_path.read_text()) == {"a": 1}
    assert md_path.read_text() == old_md
    assert sorted(p.name for p in tmp_path.iterdir()) == ["atomic.json", "atomic_grid.md"]  # no temp file


def test_a_failed_save_does_not_stop_the_fitting_and_prints_nothing(d3_data, tmp_path, monkeypatch, capsys):
    from sklearn.dummy import DummyClassifier
    from sklearn.linear_model import LogisticRegression

    monkeypatch.setattr(sm, "REPORTS", tmp_path)
    prepared, split = d3_data
    real_save, calls = sm.save_report, []

    def flaky(obj, name):  # the first two saves fail, the third works
        calls.append(name)
        if len(calls) <= 2:
            raise OSError("disk full")
        return real_save(obj, name)

    monkeypatch.setattr(sm, "save_report", flaky)
    configs = [{"label": "pre", "feature_set": "pre", "train_cut": "cut_square",
                "models": {"dummy": DummyClassifier(strategy="most_frequent"),
                           "logistic": LogisticRegression(class_weight="balanced", max_iter=2000)}}]
    results = sm.run_grid(prepared, split, configs, "grid_flaky", n_jobs=1)
    assert set(results[0]["models"]) == {"dummy", "logistic"}  # the fitting went on
    assert "balanced_accuracy" in results[0]["models"]["logistic"]
    saved = json.loads((tmp_path / "grid_flaky.json").read_text())
    assert set(saved[0]["models"]) == {"dummy", "logistic"}
    captured = capsys.readouterr()
    assert captured.out == "" and captured.err == ""


def test_rbf_svm_is_calibrated_without_a_future_warning():
    import warnings

    from sklearn.base import clone
    from sklearn.calibration import CalibratedClassifierCV

    model = sm.step4_models()["rbf_svm"]
    assert isinstance(model, CalibratedClassifierCV) and model.ensemble is False
    assert model.estimator.kernel == "rbf" and model.estimator.class_weight == "balanced"
    rng = np.random.default_rng(4)
    X = rng.normal(size=(120, 4))
    y = (X[:, 0] + rng.normal(0, 1, 120) > 0).astype(int)
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        proba = clone(model).fit(X, y).predict_proba(X)
    assert proba.shape == (120, 2)
    assert not [w for w in seen if issubclass(w.category, FutureWarning)]


@pytest.mark.parametrize("target, stage", [("_model_result", "score"), ("_deploy_cost", "cost")])
def test_a_failure_at_each_stage_is_recorded_with_its_stage_and_no_message(step4_data, monkeypatch, target, stage):
    prepared, _, split = step4_data
    features = sm.model_features(prepared.columns, "pre")

    def boom(*args, **kwargs):
        raise ArithmeticError("secret detail in the message")

    monkeypatch.setattr(sm, target, boom)
    res = sm.cv_evaluate(prepared, split, features, {"dummy": _cv_models()["dummy"]}, n_jobs=1)
    assert res["models"]["dummy"] == {"error": "ArithmeticError", "stage": stage}
    assert "secret detail" not in json.dumps(res)


def test_a_fit_failure_in_a_worker_process_keeps_its_stage(step4_data):
    prepared, _, split = step4_data
    features = sm.model_features(prepared.columns, "pre")
    res = sm.cv_evaluate(prepared, split, features, {"broken": _FailsToFit(), **_cv_models()}, n_jobs=2)
    assert res["models"]["broken"] == {"error": "RuntimeError", "stage": "fit"}
    assert res["models"]["logistic"]["f1_class1"]["mean"] is not None


def test_partial_and_finished_entries_have_the_same_keys(d3_data, tmp_path, monkeypatch):
    from sklearn.dummy import DummyClassifier
    from sklearn.linear_model import LogisticRegression

    monkeypatch.setattr(sm, "REPORTS", tmp_path)
    prepared, split = d3_data
    snapshots = []
    real_save = sm.save_report

    def spy(obj, name):
        snapshots.append(json.loads(json.dumps(obj, default=str)))  # what this save wrote, not a live reference
        return real_save(obj, name)

    monkeypatch.setattr(sm, "save_report", spy)
    configs = [{"label": "pre", "feature_set": "pre", "train_cut": "cut_square",
                "models": {"dummy": DummyClassifier(strategy="most_frequent"),
                           "logistic": LogisticRegression(class_weight="balanced", max_iter=2000)}},
               {"label": "pre_d3", "feature_set": "pre_d3", "train_cut": None,
                "models": {"dummy": DummyClassifier(strategy="most_frequent")}}]
    results = sm.run_grid(prepared, split, configs, "grid_keys", n_jobs=1)
    finished_keys = set(results[0])
    assert all(set(entry) == finished_keys for obj in snapshots for entry in obj)
    partial = snapshots[0][0]  # the first save: one model of the first config is done
    assert partial["partial"] is True and partial["scored_rows"] is None and partial["n_folds"] == 5
    assert list(partial["models"]) == ["dummy"]
    assert results[0]["partial"] is False and results[0]["scored_rows"] is not None


# Step 4c: tuning, the pick, the refit, the saved model and the one test. SYNTHETIC data only.
def _lr(**kwargs):
    from sklearn.linear_model import LogisticRegression

    return LogisticRegression(class_weight="balanced", max_iter=2000, **kwargs)


def test_tuning_spaces_has_the_83_settings_in_five_families():
    spaces = sm.tuning_spaces()
    assert {family: len(c) for family, c in spaces.items()} == {
        "logistic_regression": 14, "rbf_svm": 12, "random_forest": 18, "hist_gradient_boosting": 24,
        "small_mlp": 15}
    assert sum(len(c) for c in spaces.values()) == 83
    for family, cands in spaces.items():
        assert len(set(cands)) == len(cands) and not any("|" in label for label in cands), family
    assert list(sm.tuning_spaces()) == list(spaces)  # the same families in the same order on every call
    assert "l2 C=0.001" in spaces["logistic_regression"] and "l1 C=0.1" in spaces["logistic_regression"]
    assert "C=1 gamma=0.01" in spaces["rbf_svm"]
    assert "depth=12 leaf=20 feat=sqrt" in spaces["random_forest"]
    assert "depth=none leaf=50 feat=0.3" in spaces["random_forest"]
    assert "lr=0.03 leaves=15 leaf=20 l2=0" in spaces["hist_gradient_boosting"]
    assert "h=64-32 alpha=0.001" in spaces["small_mlp"]


def test_each_setting_carries_the_grid_values_it_is_labelled_with():
    spaces = sm.tuning_spaces()
    lr = spaces["logistic_regression"]
    assert sorted({m.C for k, m in lr.items() if k.startswith("l2")}) == [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1, 3, 10]
    assert sorted({m.C for k, m in lr.items() if k.startswith("l1")}) == [0.01, 0.03, 0.1, 0.3, 1]
    assert lr["l2 C=0.01"].l1_ratio == 0.0 and lr["l2 C=0.01"].class_weight == "balanced"
    assert lr["l1 C=0.1"].l1_ratio == 1.0 and lr["l1 C=0.1"].solver == "saga" and lr["l1 C=0.1"].random_state == 42
    rf = spaces["random_forest"]["depth=none leaf=50 feat=0.3"]
    assert rf.max_depth is None and rf.min_samples_leaf == 50 and rf.max_features == 0.3
    assert rf.n_estimators == 300 and rf.class_weight == "balanced" and rf.random_state == 42
    hgb = spaces["hist_gradient_boosting"]["lr=0.03 leaves=15 leaf=20 l2=0"]
    assert (hgb.learning_rate, hgb.max_leaf_nodes, hgb.min_samples_leaf, hgb.l2_regularization) == (0.03, 15, 20, 0.0)
    assert hgb.max_iter == 200 and hgb.early_stopping is False and hgb.class_weight == "balanced"
    mlp = spaces["small_mlp"]["h=64-32 alpha=0.001"]
    assert mlp.hidden_layer_sizes == (64, 32) and mlp.alpha == 0.001 and mlp.early_stopping is True
    rbf = spaces["rbf_svm"]["C=1 gamma=0.01"]
    assert rbf.ensemble is False and rbf.method == "sigmoid" and rbf.cv == 3
    assert rbf.estimator.kernel == "rbf" and rbf.estimator.C == 1 and rbf.estimator.gamma == 0.01
    assert rbf.estimator.class_weight == "balanced"


def test_first_and_last_setting_of_each_family_fit_and_predict_proba():
    from sklearn.base import clone

    rng = np.random.default_rng(5)
    X = rng.normal(size=(80, 4))
    y = (X[:, 0] + rng.normal(0, 1, 80) > 0).astype(int)
    for family, cands in sm.tuning_spaces().items():
        for label in (list(cands)[0], list(cands)[-1]):
            proba = clone(cands[label]).fit(X, y).predict_proba(X)
            assert proba.shape == (80, 2) and np.isfinite(proba).all(), (family, label)


def test_tuning_spaces_and_a_logistic_fit_emit_no_future_or_deprecation_warning():
    import warnings

    from sklearn.base import clone

    rng = np.random.default_rng(6)
    X = rng.normal(size=(80, 4))
    y = (X[:, 0] + rng.normal(0, 1, 80) > 0).astype(int)
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        warnings.simplefilter("error", DeprecationWarning)
        spaces = sm.tuning_spaces()
        l1 = clone(spaces["logistic_regression"]["l1 C=0.1"]).fit(X, y)
        l2 = clone(spaces["logistic_regression"]["l2 C=0.1"]).fit(X, y)
    assert l1.l1_ratio == 1.0 and l2.l1_ratio == 0.0


def test_tuning_configs_have_rbf_svm_last_and_pass_the_grid_check(d3_data):
    prepared, split = d3_data
    configs = sm.tuning_configs()
    assert [c["label"] for c in configs] == ["logistic_regression", "random_forest", "hist_gradient_boosting",
                                             "small_mlp", "rbf_svm"]
    assert all(c["feature_set"] == "pre_d3" and c["train_cut"] == "cut_square" for c in configs)
    assert sum(len(c["models"]) for c in configs) == 83
    checked = sm._check_grid(prepared, split, configs)
    n_pre_d3 = len(sm.feature_set(prepared.columns, "pre_d3")["features"]) + 3  # the three default HR columns
    assert [c["n_features"] for c in checked] == [n_pre_d3] * 5


def test_tuned_estimator_returns_a_fresh_setting_and_names_only_the_key_on_error():
    est = sm.tuned_estimator("small_mlp", "h=64-32 alpha=0.001")
    assert est.hidden_layer_sizes == (64, 32) and est.alpha == 0.001
    assert sm.tuned_estimator("small_mlp", "h=64-32 alpha=0.001") is not est
    with pytest.raises(KeyError, match="unknown candidate 'nope'"):
        sm.tuned_estimator("small_mlp", "nope")
    with pytest.raises(KeyError, match="unknown family 'nope'"):
        sm.tuned_estimator("nope", "x")


def test_make_pipe_has_the_hr_step_only_when_asked_and_clones_the_model():
    model = _lr()
    plain = sm._make_pipe(model, ["a", "b"])
    assert list(plain.named_steps) == ["prep", "model"] and plain.named_steps["model"] is not model
    with_hr = sm._make_pipe(model, ["a", "b"], ["hr"], ["motion"])
    assert list(with_hr.named_steps) == ["hr_excess", "prep", "model"]
    assert with_hr.named_steps["hr_excess"].hr_cols == ["hr"]


def test_confusion_of_no_rows_is_four_zero_cells():
    assert sm._confusion(np.array([]), np.array([]), 0.5) == {"labels": ["0", "1"], "counts": [[0, 0], [0, 0]]}


def _tuned(bal_mean, size_kb=10.0, bal_std=0.02, threshold=0.4, error=None):
    """One run_grid model result of the shape cv_evaluate returns (invented numbers), or a failed one."""
    if error is not None:
        return {"error": error, "stage": "fit"}

    def block(mean, std):
        return {"mean": mean, "std": std, "per_fold": [mean] * 5}

    def pooled(bal):
        return {"f1_class1": 0.7, "balanced_accuracy": bal, "f1_macro": 0.6, "accuracy": 0.7, "pr_auc": 0.8,
                "roc_auc": 0.75}

    return {"threshold": threshold, "balanced_accuracy": block(bal_mean, bal_std), "f1_class1": block(0.7, 0.01),
            "roc_auc": block(0.75, 0.01), "pr_auc": block(0.8, 0.01), "scheduled_only": pooled(bal_mean),
            "realistic": pooled(bal_mean), "false_positive_rate_high_motion": 0.2,
            "false_positive_rate_low_motion": 0.1, "size_kb": size_kb, "latency_ms_per_sample": 0.05}


def _family(name, models, n_folds=5):
    """One run_grid entry for a family (pick_final reads these keys)."""
    return {"config_label": name, "feature_set": "pre_d3", "train_cut": "cut_square", "n_folds": n_folds,
            "models": models}


def _tuning_grid() -> list:
    """A valid best (logistic, 0.62, std 0.02 -> se 0.0089), a smaller family within the se (small MLP, 0.615), a
    smaller family outside it (0.58), and a family with only errors."""
    return [_family("logistic_regression", {"l2 C=0.1": _tuned(0.60), "l2 C=1": _tuned(0.62, size_kb=50)}),
            _family("small_mlp", {"h=32 alpha=0.001": _tuned(0.615, size_kb=5)}),
            _family("hist_gradient_boosting", {"lr=0.1 leaves=7 leaf=20 l2=0": _tuned(0.58, size_kb=1)}),
            _family("rbf_svm", {"C=1 gamma=0.01": _tuned(0, error="MemoryError")})]


def test_pick_takes_the_best_candidate_per_family_and_the_best_family_overall():
    pick = sm.pick_final(_tuning_grid())
    assert pick["best"] == {"family": "logistic_regression", "candidate": "l2 C=1"}
    assert pick["family_best"]["logistic_regression"]["candidate"] == "l2 C=1"
    assert pick["family_best"]["small_mlp"]["candidate"] == "h=32 alpha=0.001"
    assert pick["family_best"]["rbf_svm"] == {"error": "no valid candidate"}
    assert pick["se"] == pytest.approx(0.02 / np.sqrt(5))


def test_a_family_within_one_standard_error_of_the_best_is_chosen_when_smaller():
    pick = sm.pick_final(_tuning_grid())
    assert pick["family_best"]["small_mlp"]["eligible"] is True
    assert pick["family_best"]["logistic_regression"]["eligible"] is True
    assert pick["family_best"]["hist_gradient_boosting"]["eligible"] is False  # 0.58 is below 0.6111
    assert pick["chosen"] == {"family": "small_mlp", "candidate": "h=32 alpha=0.001", "threshold": 0.4,
                              "balanced_accuracy": 0.615, "size_kb": 5}


def test_a_family_just_outside_the_standard_error_is_not_eligible_even_when_smaller():
    grid = [_family("logistic_regression", {"l2 C=1": _tuned(0.62, size_kb=50)}),
            _family("small_mlp", {"h=32 alpha=0.001": _tuned(0.6105, size_kb=5)})]  # the limit is 0.61106
    pick = sm.pick_final(grid)
    assert pick["family_best"]["small_mlp"]["eligible"] is False
    assert pick["chosen"]["family"] == "logistic_regression"


def test_errored_candidates_are_skipped_and_a_family_with_only_errors_is_never_chosen():
    grid = [_family("random_forest", {"depth=none leaf=5 feat=sqrt": _tuned(0.9, size_kb=1, error="MemoryError"),
                                      "depth=6 leaf=5 feat=sqrt": _tuned(0.6, size_kb=20)}),
            _family("rbf_svm", {"C=1 gamma=0.01": _tuned(0, error="MemoryError")})]
    pick = sm.pick_final(grid)
    assert pick["family_best"]["random_forest"]["candidate"] == "depth=6 leaf=5 feat=sqrt"
    assert pick["family_best"]["rbf_svm"] == {"error": "no valid candidate"}
    assert pick["chosen"]["family"] == "random_forest"


def test_no_valid_candidate_at_all_is_a_value_error():
    with pytest.raises(ValueError, match="valid candidate"):
        sm.pick_final([_family("rbf_svm", {"C=1 gamma=0.01": _tuned(0, error="MemoryError")})])
    with pytest.raises(ValueError):
        sm.pick_final([])


def test_ties_go_to_the_first_candidate_then_to_the_higher_mean_at_equal_size():
    same = [_family("logistic_regression", {"l2 C=0.1": _tuned(0.6), "l2 C=0.3": _tuned(0.6)})]
    assert sm.pick_final(same)["family_best"]["logistic_regression"]["candidate"] == "l2 C=0.1"
    equal = [_family("small_mlp", {"h=32 alpha=0.01": _tuned(0.6, size_kb=10)}),
             _family("random_forest", {"depth=6 leaf=5 feat=sqrt": _tuned(0.6, size_kb=10)})]
    assert sm.pick_final(equal)["chosen"]["family"] == "small_mlp"
    higher = [_family("small_mlp", {"h=32 alpha=0.01": _tuned(0.605, size_kb=10)}),
              _family("random_forest", {"depth=6 leaf=5 feat=sqrt": _tuned(0.61, size_kb=10)})]
    assert sm.pick_final(higher)["chosen"]["family"] == "random_forest"


def test_standard_error_is_zero_without_a_fold_std():
    grid = [_family("logistic_regression", {"l2 C=1": _tuned(0.62, size_kb=50, bal_std=None)}),
            _family("small_mlp", {"h=32 alpha=0.001": _tuned(0.619, size_kb=5)})]
    pick = sm.pick_final(grid)
    assert pick["se"] == 0.0
    assert pick["chosen"]["family"] == "logistic_regression"  # 0.619 is below 0.62 with no margin


def test_standard_error_divides_by_the_folds_that_have_a_score():
    tuned = _tuned(0.62, bal_std=0.02)
    tuned["balanced_accuracy"]["per_fold"] = [0.62, 0.62, 0.62, None, None]  # three folds scored
    pick = sm.pick_final([_family("logistic_regression", {"l2 C=1": tuned})])
    assert pick["se"] == pytest.approx(0.02 / np.sqrt(3))


def test_standard_error_uses_the_config_folds_without_per_fold_and_is_zero_with_one_score():
    tuned = _tuned(0.62, bal_std=0.02)
    del tuned["balanced_accuracy"]["per_fold"]
    pick = sm.pick_final([_family("logistic_regression", {"l2 C=1": tuned}, n_folds=4)])
    assert pick["se"] == pytest.approx(0.02 / np.sqrt(4))
    one = _tuned(0.62, bal_std=0.02)
    one["balanced_accuracy"]["per_fold"] = [0.62, None, None, None, None]
    assert sm.pick_final([_family("logistic_regression", {"l2 C=1": one})])["se"] == 0.0


def test_the_pick_is_the_same_after_a_json_round_trip_with_a_none_std():
    grid = [_family("logistic_regression", {"l2 C=1": _tuned(0.62, size_kb=50, bal_std=None)}),
            _family("small_mlp", {"h=32 alpha=0.001": _tuned(0.615, size_kb=5)})]
    assert sm.pick_final(json.loads(json.dumps(grid))) == sm.pick_final(grid)


def test_the_pick_is_plain_json_with_a_one_sentence_rule():
    pick = sm.pick_final(_tuning_grid())
    json.loads(json.dumps(pick))
    assert pick["rule"].endswith(".") and ". " not in pick["rule"]
    assert set(pick["chosen"]) == {"family", "candidate", "threshold", "balanced_accuracy", "size_kb"}
    assert set(pick["family_best"]["small_mlp"]) == {
        "candidate", "balanced_accuracy", "f1_class1", "roc_auc", "threshold", "size_kb", "latency_ms",
        "fp_high_motion", "fp_low_motion", "scheduled_balanced_accuracy", "realistic_balanced_accuracy", "eligible"}


def test_comparison_table_has_one_row_per_family_sorted_with_one_chosen_flag():
    grid = _tuning_grid()
    table = sm.model_comparison_table(grid, sm.pick_final(grid))
    assert list(table.columns) == ["family", "candidate", "balanced_accuracy", "f1_class1", "roc_auc", "threshold",
                                   "scheduled bal. acc", "realistic bal. acc", "FP high motion", "FP low motion",
                                   "size_kb", "latency_ms", "within noise", "chosen"]
    assert list(table["family"]) == ["logistic_regression", "small_mlp", "hist_gradient_boosting", "rbf_svm"]
    assert table["chosen"].sum() == 1 and table.loc[table["chosen"], "family"].item() == "small_mlp"
    assert table.loc[0, "balanced_accuracy"] == "0.6200 ± 0.0200"
    assert list(table["within noise"]) == [True, True, False, False]
    assert table.loc[3, "candidate"] == "no valid candidate"


def test_comparison_table_refuses_a_pick_made_from_other_results():
    pick = sm.pick_final(_tuning_grid())
    with pytest.raises(ValueError, match="does not come from these grid results"):
        sm.model_comparison_table([_family("small_mlp", {"h=32 alpha=0.001": _tuned(0.5)})], pick)


def test_write_model_comparison_writes_two_files_with_no_row_values(tmp_path, monkeypatch):
    monkeypatch.setattr(sm, "REPORTS", tmp_path)
    grid = _tuning_grid()
    pick = sm.pick_final(grid)
    json_path, md_path = sm.write_model_comparison(grid, pick, "cmp_test")
    assert (json_path, md_path) == (tmp_path / "cmp_test.json", tmp_path / "cmp_test.md")
    assert json.loads(json_path.read_text()) == json.loads(json.dumps(pick))
    text = md_path.read_text()
    assert pick["rule"] in text and "| family | candidate |" in text
    assert sorted(p.name for p in tmp_path.iterdir()) == ["cmp_test.json", "cmp_test.md"]
    for leak in _leak_strings():
        assert leak not in text and leak not in json_path.read_text(), leak


def test_write_model_comparison_writes_nothing_for_a_pick_from_other_results(tmp_path, monkeypatch):
    monkeypatch.setattr(sm, "REPORTS", tmp_path)
    pick = sm.pick_final(_tuning_grid())
    with pytest.raises(ValueError):
        sm.write_model_comparison([_family("small_mlp", {"h=32 alpha=0.001": _tuned(0.5)})], pick, "cmp_bad")
    assert list(tmp_path.iterdir()) == []


def test_a_failed_comparison_write_keeps_the_old_files(tmp_path, monkeypatch):
    monkeypatch.setattr(sm, "REPORTS", tmp_path)
    grid = _tuning_grid()
    pick = sm.pick_final(grid)
    json_path, md_path = sm.write_model_comparison(grid, pick, "cmp_atomic")
    old = (json_path.read_text(), md_path.read_text())

    def disk_full(src, dst):
        raise OSError("disk full")

    monkeypatch.setattr(sm.os, "replace", disk_full)
    with pytest.raises(OSError):
        sm.write_model_comparison(grid, pick, "cmp_atomic")
    assert (json_path.read_text(), md_path.read_text()) == old
    assert sorted(p.name for p in tmp_path.iterdir()) == ["cmp_atomic.json", "cmp_atomic.md"]


def test_pick_works_on_real_run_grid_output(d3_data, tmp_path, monkeypatch):
    monkeypatch.setattr(sm, "REPORTS", tmp_path)
    prepared, split = d3_data
    configs = [{"label": "logistic_regression", "feature_set": "pre_d3", "train_cut": "cut_square",
                "models": {"l2 C=0.1": _lr(l1_ratio=0.0, C=0.1),
                           "l1 C=0.1": _lr(l1_ratio=1.0, solver="saga", C=0.1)}},
               {"label": "rbf_svm", "feature_set": "pre_d3", "train_cut": "cut_square",
                "models": {"broken": _FailsToFit()}}]
    results = sm.run_grid(prepared, split, configs, "grid_pick", n_jobs=1)
    pick = sm.pick_final(results)
    assert pick["family_best"]["rbf_svm"] == {"error": "no valid candidate"}
    assert pick["chosen"]["family"] == "logistic_regression"
    assert pick["chosen"]["candidate"] in {"l2 C=0.1", "l1 C=0.1"}
    table = sm.model_comparison_table(results, pick)
    assert len(table) == 2 and table["chosen"].sum() == 1
    sm.write_model_comparison(results, pick, "pick_real")
    assert (tmp_path / "pick_real.md").exists()


def test_fit_final_never_reads_the_test_rows(step4_data):
    prepared, _, split = step4_data
    features = sm.feature_set(prepared.columns, "pre")["features"]
    test_rows = prepared["group_id"].isin(split.loc[split["part"] == "test", "group_id"])
    garbage = prepared.copy()
    rng = np.random.default_rng(7)
    n_test = int(test_rows.sum())
    garbage.loc[test_rows, features] = rng.normal(0, 1e6, (n_test, len(features)))
    garbage.loc[test_rows, "label_high"] = np.nan
    garbage.loc[test_rows, "cut_square"] = rng.random(n_test) < 0.5
    garbage.loc[test_rows, "cut_arousal"] = rng.random(n_test) < 0.5
    with_garbage = sm.fit_final(garbage, split, "pre", _lr(), 0.5)
    without = sm.fit_final(prepared.loc[~test_rows], split, "pre", _lr(), 0.5)
    for key in ("features", "feature_set", "threshold", "hr_excess", "n_train_rows", "n_train_people",
                "train_groups", "motion_col", "motion_p75", "motion_ceiling"):
        assert with_garbage[key] == without[key], key
    rest = prepared.loc[~test_rows, features]
    np.testing.assert_array_equal(with_garbage["pipe"].predict_proba(rest), without["pipe"].predict_proba(rest))


def test_fit_final_trains_on_the_labelled_cut_rows_of_the_fold_people(step4_data):
    prepared, _, split = step4_data
    fold_people = split.loc[split["part"] != "test", "group_id"]
    in_folds = prepared["group_id"].isin(fold_people)
    cut = prepared["cut_square"] & prepared["label_high"].notna()
    final = sm.fit_final(prepared, split, "pre", _lr(), 0.5)
    assert final["n_train_rows"] == int((cut & in_folds).sum())
    assert final["n_train_people"] == int(prepared.loc[cut & in_folds, "group_id"].nunique())
    # the people with no cut rows (STEP4_NO_CUT) are in the folds but add no training rows
    assert final["n_train_people"] == fold_people.nunique() - len(STEP4_NO_CUT)
    every = sm.fit_final(prepared, split, "pre", _lr(), 0.5, train_cut=None)
    assert every["n_train_rows"] == int((prepared["label_high"].notna() & in_folds).sum())


def test_fit_final_counts_every_fold_person_when_each_has_cut_rows(step4_data):
    prepared, _, _ = step4_data
    with_cut = prepared.loc[prepared["cut_square"] & prepared["label_high"].notna(), "group_id"].unique()
    table = prepared[prepared["group_id"].isin(with_cut)]  # the people with no cut rows are left out
    split = sm.make_split(table)
    fold_people = split.loc[split["part"] != "test", "group_id"]
    final = sm.fit_final(table, split, "pre", _lr(), 0.5)
    assert final["n_train_people"] == len(fold_people) == fold_people.nunique()


def test_fit_final_refuses_a_bad_threshold_a_bad_cut_and_a_split_that_misses_people(step4_data):
    prepared, _, split = step4_data
    for bad in (0.0, 1.0, -0.1, 1.5, float("nan")):
        with pytest.raises(ValueError, match="threshold"):
            sm.fit_final(prepared, split, "pre", _lr(), bad)
    with pytest.raises(ValueError, match="train_cut"):
        sm.fit_final(prepared, split, "pre", _lr(), 0.5, train_cut="cut_everything")
    with pytest.raises(ValueError, match=r"^people missing from the split: 1$"):
        sm.fit_final(prepared, split.iloc[1:], "pre", _lr(), 0.5)


def test_fit_final_turns_the_hr_step_on_for_pre_d3_only(d3_data):
    prepared, split = d3_data
    d3 = sm.fit_final(prepared, split, "pre_d3", _lr(), 0.5)
    plain = sm.fit_final(prepared, split, "pre", _lr(), 0.5)
    assert d3["hr_excess"] is True and plain["hr_excess"] is False
    assert list(d3["pipe"].named_steps)[0] == "hr_excess" and "hr_excess" not in plain["pipe"].named_steps
    assert d3["features"] == sm.feature_set(prepared.columns, "pre_d3")["features"] and d3["feature_set"] == "pre_d3"


def test_fit_final_motion_stats_are_over_the_training_rows(step4_data):
    prepared, _, split = step4_data
    fold_people = split.loc[split["part"] != "test", "group_id"]
    train = prepared["group_id"].isin(fold_people) & prepared["cut_square"] & prepared["label_high"].notna()
    final = sm.fit_final(prepared, split, "pre", _lr(), 0.5)
    assert final["motion_col"] == "motion_active_frac_pre"
    assert final["motion_p75"] == pytest.approx(prepared.loc[train, "motion_active_frac_pre"].quantile(0.75))
    assert final["motion_ceiling"] is False
    none = sm.fit_final(prepared, split, "pre", _lr(), 0.5, high_motion_col="no_such_column")
    assert none["motion_col"] is None and np.isnan(none["motion_p75"]) and none["motion_ceiling"] is False


def test_save_final_round_trips_in_a_temp_data_dir(step4_data, tmp_path):
    prepared, _, split = step4_data
    final = sm.fit_final(prepared, split, "pre", _lr(), 0.5)
    data = tmp_path / "data"
    path = data / "models" / "m.joblib"
    saved = sm.save_final(final, path, data_dir=data)
    assert isinstance(saved["size_kb"], float) and saved["size_kb"] > 0 and set(saved) == {"size_kb"}
    loaded = sm.load_final(path, data_dir=data)
    assert loaded["features"] == final["features"] and loaded["threshold"] == final["threshold"]
    X = prepared[final["features"]]
    np.testing.assert_array_equal(loaded["pipe"].predict_proba(X), final["pipe"].predict_proba(X))
    assert [p.name for p in (data / "models").iterdir()] == ["m.joblib"]  # no temp file left behind


def test_save_and_load_final_refuse_reports_paths_and_paths_outside_data(step4_data, tmp_path, monkeypatch):
    monkeypatch.setattr(sm, "REPORTS", tmp_path / "reports")
    prepared, _, split = step4_data
    final = sm.fit_final(prepared, split, "pre", _lr(), 0.5)
    data = tmp_path / "data"
    for bad in (tmp_path / "reports" / "m.joblib", data / ".." / "reports" / "m.joblib"):
        with pytest.raises(ValueError, match="reports"):
            sm.save_final(final, bad, data_dir=data)
    with pytest.raises(ValueError, match="data directory"):
        sm.save_final(final, tmp_path / "elsewhere" / "m.joblib", data_dir=data)
    with pytest.raises(ValueError, match="reports"):
        sm.load_final(tmp_path / "reports" / "m.joblib", data_dir=data)
    assert not (tmp_path / "reports").exists() and not (tmp_path / "elsewhere").exists() and not data.exists()


def test_a_failed_model_save_keeps_the_old_file_and_refuses_a_non_final(step4_data, tmp_path, monkeypatch):
    prepared, _, split = step4_data
    final = sm.fit_final(prepared, split, "pre", _lr(), 0.5)
    data = tmp_path / "data"
    path = data / "models" / "m.joblib"
    sm.save_final(final, path, data_dir=data)
    old = path.read_bytes()

    def disk_full(src, dst):
        raise OSError("disk full")

    monkeypatch.setattr(sm.os, "replace", disk_full)
    with pytest.raises(OSError):
        sm.save_final(dict(final, threshold=0.3), path, data_dir=data)
    assert path.read_bytes() == old
    assert [p.name for p in (data / "models").iterdir()] == ["m.joblib"]
    with pytest.raises(ValueError, match="fit_final"):
        sm.save_final({"pipe": 1}, data / "models" / "other.joblib", data_dir=data)


def test_test_evaluate_scores_the_test_part_once_and_writes_nothing(step4_data, tmp_path, monkeypatch, capsys):
    from sklearn.metrics import balanced_accuracy_score, f1_score

    monkeypatch.setattr(sm, "REPORTS", tmp_path)
    prepared, _, split = step4_data
    final = sm.fit_final(prepared, split, "pre", _lr(), 0.5)
    res = sm.test_evaluate(prepared, split, final)
    assert capsys.readouterr().out == "" and list(tmp_path.iterdir()) == []
    json.dumps(res)
    assert set(res) == {"n_people", "scored_rows", "main", "confusion_matrix", "scheduled_only", "realistic",
                        "arousal_cut_scores", "false_positive_rate_high_motion", "false_positive_rate_low_motion",
                        "n_high_motion_rows", "n_low_motion_rows", "n_motion_nan_rows", "high_motion_rule",
                        "baseline_always_high"}
    assert set(res["scored_rows"]) == {"main", "realistic", "arousal_cut"}
    test_people = split.loc[split["part"] == "test", "group_id"]
    test_rows = prepared["group_id"].isin(test_people) & prepared["label_high"].notna()
    cut = test_rows & prepared["cut_square"]
    assert res["n_people"] == test_people.nunique()
    assert res["scored_rows"]["main"] == int(cut.sum()) >= sm.K
    assert res["scored_rows"]["realistic"] == int(test_rows.sum())
    proba = final["pipe"].predict_proba(prepared.loc[cut, final["features"]])[:, 1]
    y = prepared.loc[cut, "label_high"].astype(int).to_numpy()
    assert res["main"]["balanced_accuracy"] == pytest.approx(balanced_accuracy_score(y, (proba >= 0.5).astype(int)),
                                                             abs=1e-4)
    assert res["main"]["f1_class1"] == pytest.approx(f1_score(y, (proba >= 0.5).astype(int), zero_division=0),
                                                     abs=1e-4)
    assert res["baseline_always_high"]["balanced_accuracy"] == 0.5
    class0 = int((cut & (prepared["label_high"] == 0)).sum())
    assert res["n_high_motion_rows"] + res["n_low_motion_rows"] + res["n_motion_nan_rows"] == class0
    assert res["high_motion_rule"] == "ge_p75"
    table = sm.test_table(res)
    assert table.loc["main (cut rows)", "balanced accuracy"] == res["main"]["balanced_accuracy"]
    assert table.loc["baseline (always high)", "balanced accuracy"] == 0.5


def test_test_evaluate_refuses_a_second_run_unless_forced(step4_data, tmp_path, monkeypatch):
    monkeypatch.setattr(sm, "REPORTS", tmp_path)
    prepared, _, split = step4_data
    final = sm.fit_final(prepared, split, "pre", _lr(), 0.5)
    first = sm.test_evaluate(prepared, split, final)
    sm.save_report(first, "step5_test")
    with pytest.raises(RuntimeError, match="the test set was already evaluated"):
        sm.test_evaluate(prepared, split, final)
    again = sm.test_evaluate(prepared, split, final, force=True)
    assert again["scored_rows"] == first["scored_rows"]
    assert sm.test_evaluate(prepared, split, final, report_name="step5_other")["scored_rows"] == first["scored_rows"]


def test_test_evaluate_suppresses_every_scope_under_k_rows(step4_data, tmp_path, monkeypatch):
    monkeypatch.setattr(sm, "REPORTS", tmp_path)
    prepared, _, split = step4_data
    final = sm.fit_final(prepared, split, "pre", _lr(), 0.5)
    test_people = split.loc[split["part"] == "test", "group_id"]
    person = prepared.loc[prepared["group_id"].isin(test_people) & prepared["cut_square"], "group_id"].iloc[0]
    rows = prepared.loc[prepared["group_id"] == person].iloc[:6]
    assert 0 < int((rows["cut_square"] & rows["label_high"].notna()).sum()) < sm.K
    res = sm.test_evaluate(rows, split, final)
    assert res["scored_rows"]["main"] == "suppressed" and res["n_people"] == "suppressed"
    assert all(value == SUPPRESSED for value in res["main"].values())
    assert all(c in (0, "suppressed") for row in res["confusion_matrix"]["counts"] for c in row)
    assert sm.test_table(res).loc["main (cut rows)", "balanced accuracy"] == "<10"


class _NanPipe:
    """Stands in for a fitted pipe whose predict_proba gives NaN: test_evaluate must refuse it."""

    def predict_proba(self, X):
        return np.full((len(X), 2), np.nan)


def _labelled_test_rows(prepared: pd.DataFrame, split: pd.DataFrame) -> pd.Series:
    return prepared["group_id"].isin(split.loc[split["part"] == "test", "group_id"]) & prepared["label_high"].notna()


def test_fit_final_keeps_the_training_person_ids_and_final_summary_leaves_them_out(step4_data):
    prepared, _, split = step4_data
    fold_people = split.loc[split["part"] != "test", "group_id"]
    cut = prepared["cut_square"] & prepared["label_high"].notna() & prepared["group_id"].isin(fold_people)
    final = sm.fit_final(prepared, split, "pre", _lr(), 0.5)
    assert final["train_groups"] == sorted(int(g) for g in prepared.loc[cut, "group_id"].unique())
    assert all(type(g) is int for g in final["train_groups"])
    sm._check_final(final)
    without = {k: v for k, v in final.items() if k != "train_groups"}
    with pytest.raises(ValueError, match="fit_final"):
        sm._check_final(without)
    summary = sm.final_summary(final, sm.pick_final(_tuning_grid()))
    assert "train_groups" not in summary and "train_groups" not in json.dumps(summary)


@pytest.mark.parametrize("small_class", [0, 1], ids=["five negatives", "five positives"])
def test_test_evaluate_hides_the_always_high_f1_and_the_main_block_when_a_class_is_small(
        step4_data, tmp_path, monkeypatch, small_class):
    monkeypatch.setattr(sm, "REPORTS", tmp_path)
    prepared, _, split = step4_data
    final = sm.fit_final(prepared, split, "pre", _lr(), 0.5)
    base = sm.test_evaluate(prepared, split, final)
    assert isinstance(base["baseline_always_high"]["f1_class1"], float)  # both classes big: shown
    main_test = _labelled_test_rows(prepared, split) & prepared["cut_square"]
    relabelled = prepared.copy()
    rows = relabelled.index[main_test]
    relabelled.loc[rows, "label_high"] = float(1 - small_class)
    relabelled.loc[rows[:5], "label_high"] = float(small_class)  # five rows of one class: under K
    res = sm.test_evaluate(relabelled, split, final)
    assert res["baseline_always_high"] == {"balanced_accuracy": 0.5, "f1_class1": SUPPRESSED}
    assert res["main"] == {name: SUPPRESSED for name in STEP4_METRICS}  # a cell under K hides the block


def test_test_evaluate_refuses_a_model_trained_on_a_test_person(step4_data, tmp_path, monkeypatch):
    monkeypatch.setattr(sm, "REPORTS", tmp_path)
    prepared, _, split = step4_data
    final = sm.fit_final(prepared, split, "pre", _lr(), 0.5)
    test_person = int(split.loc[split["part"] == "test", "group_id"].iloc[0])
    leaked = dict(final, train_groups=sorted([*final["train_groups"], test_person]))
    with pytest.raises(ValueError, match=r"^test people overlap the model's training people: 1$"):
        sm.test_evaluate(prepared, split, leaked)
    assert list(tmp_path.iterdir()) == []


def test_test_evaluate_checks_come_before_the_already_evaluated_refusal(step4_data, tmp_path, monkeypatch):
    monkeypatch.setattr(sm, "REPORTS", tmp_path)
    prepared, _, split = step4_data
    final = sm.fit_final(prepared, split, "pre", _lr(), 0.5)
    sm.save_report({}, "step5_test")
    leaked = dict(final, train_groups=[int(split.loc[split["part"] == "test", "group_id"].iloc[0])])
    with pytest.raises(ValueError, match="overlap"):
        sm.test_evaluate(prepared, split, leaked)
    with pytest.raises(RuntimeError, match="already evaluated"):
        sm.test_evaluate(prepared, split, final)


def test_test_evaluate_refuses_a_test_part_with_no_labelled_rows_and_a_non_final(step4_data, tmp_path, monkeypatch):
    monkeypatch.setattr(sm, "REPORTS", tmp_path)
    prepared, _, split = step4_data
    final = sm.fit_final(prepared, split, "pre", _lr(), 0.5)
    unlabelled = prepared.copy()
    unlabelled.loc[unlabelled["group_id"].isin(split.loc[split["part"] == "test", "group_id"]), "label_high"] = np.nan
    with pytest.raises(ValueError, match="^no labelled test rows$"):
        sm.test_evaluate(unlabelled, split, final)
    with pytest.raises(ValueError, match="fit_final"):
        sm.test_evaluate(prepared, split, {"pipe": 1})
    assert list(tmp_path.iterdir()) == []


def test_test_evaluate_refuses_non_finite_probabilities_by_count(step4_data, tmp_path, monkeypatch):
    monkeypatch.setattr(sm, "REPORTS", tmp_path)
    prepared, _, split = step4_data
    final = sm.fit_final(prepared, split, "pre", _lr(), 0.5)
    n_test = int(_labelled_test_rows(prepared, split).sum())
    with pytest.raises(ValueError, match=rf"^the model gave non-finite probabilities: {n_test} rows$"):
        sm.test_evaluate(prepared, split, dict(final, pipe=_NanPipe()))
    assert list(tmp_path.iterdir()) == []


def test_final_summary_names_counts_and_carries_no_motion_value(step4_data, d3_data):
    prepared, _, split = step4_data
    pick = sm.pick_final(_tuning_grid())
    final = sm.fit_final(prepared, split, "pre", _lr(), 0.5)
    summary = sm.final_summary(final, pick)
    assert set(summary) == {"family", "candidate", "feature_set", "n_features", "hr_excess", "threshold",
                            "n_train_rows", "n_train_people", "size_kb"}
    assert summary["family"] == "small_mlp" and summary["candidate"] == "h=32 alpha=0.001"
    assert summary["n_features"] == len(final["features"]) and summary["hr_excess"] is False
    assert summary["n_train_rows"] == final["n_train_rows"] and summary["size_kb"] > 0
    assert "motion" not in json.dumps(summary)
    json.dumps(summary)
    prepared3, split3 = d3_data
    final3 = sm.fit_final(prepared3, split3, "pre_d3", _lr(), 0.5)
    assert sm.final_summary(final3, pick)["n_features"] == len(final3["features"]) + 3
    assert sm.final_summary(final3, pick)["hr_excess"] is True


def test_export_model_bundle_drops_train_groups_and_writes_card(tmp_path, monkeypatch):
    import io
    import zipfile

    import joblib
    import sklearn
    from sklearn.linear_model import LogisticRegression

    monkeypatch.setattr(sm, "REPORTS", tmp_path / "reports")
    data = tmp_path / "data" / "models"
    data.mkdir(parents=True)
    (tmp_path / "reports").mkdir()
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(60, 3)), columns=["a", "b", "c"])
    y = (X["a"] > 0).astype(int).to_numpy()
    final = {"pipe": LogisticRegression(max_iter=200).fit(X, y), "features": ["a", "b", "c"], "feature_set": "pre",
             "threshold": 0.52, "hr_excess": False, "n_train_rows": 60, "n_train_people": 12,
             "train_groups": list(range(1000, 1012)), "motion_col": None, "motion_p75": 0.4321,
             "motion_ceiling": False}
    model = data / "step4_final.joblib"
    joblib.dump(final, model)
    report = tmp_path / "reports" / "results_report.md"
    report.write_text("# Report\n\nsynthetic\n")
    out = tmp_path / "Downloads" / "bundle.zip"

    line = sm.export_model_bundle(model, report, out, data_dir=data)

    with zipfile.ZipFile(out) as zf:
        assert sorted(zf.namelist()) == ["MODEL_CARD.md", "model/step4_final.joblib", "results_report.md"]
        bundle = joblib.load(io.BytesIO(zf.read("model/step4_final.joblib")))
        card = zf.read("MODEL_CARD.md").decode()
        assert zf.read("results_report.md") == report.read_bytes()
    assert set(bundle) == set(sm.EXPORT_KEYS)
    assert not any("group" in k for k in bundle) and "motion_p75" not in bundle
    assert bundle["threshold"] == 0.52 and bundle["features"] == ["a", "b", "c"]
    assert type(bundle["pipe"]) is LogisticRegression
    assert str(out) in line and "train_groups" not in line
    assert "joblib.load" in card and "threshold 0.52" in card and "train_groups" in card
    assert f"scikit-learn {sklearn.__version__}" in card and f"numpy {np.__version__}" in card
    assert f"joblib {joblib.__version__}" in card and "1000" not in card and "1011" not in card
    assert list(out.parent.glob(".*.tmp")) == []
    with pytest.raises(ValueError, match="never written under data/ or reports/"):
        sm.export_model_bundle(model, report, data / "bundle.zip", data_dir=data)


# ---------------------------------------------------------------------------
# Step 6: deviation detector (side experiment, CV only)
# ---------------------------------------------------------------------------
STEP6_PEOPLE = 60


def _step6_raw(n_people=STEP6_PEOPLE, rows=24, seed=3):
    """A raw D3 table (person baselines added, nothing dropped) with a TWO-SIDED effect: heart rate follows arousal
    in both directions around 50, on top of a per-person level and exertion. Returns (raw, split)."""
    frame = _step4_frame(n_people=n_people, rows=rows, seed=seed)
    rng = np.random.default_rng(seed + 1)
    n = len(frame)
    a = frame["arousal"].to_numpy(dtype=float)
    motion = frame["motion_active_frac_pre"].to_numpy()
    level = rng.normal(0, 8, n_people)[np.repeat(np.arange(n_people), rows)]
    frame["hrm_v1_mean_pre"] = 70 + level + 0.8 * (a - 50) + 20 * motion + rng.normal(0, 4, n)
    frame["ppg_hr_mean_pre"] = frame["hrm_v1_mean_pre"] + rng.normal(0, 3, n)
    frame["ppg_rmssd_pre"] = rng.normal(40, 8, n)
    frame["motion_linmag_mean_pre"] = motion + rng.normal(0, 0.05, n)
    frame["motion_linmag_mean_early"] = motion + rng.normal(0, 0.05, n)
    frame["pressure_v1_slope_pre"] = rng.normal(0, 1, n)  # centred by D3, but neither heart rate nor motion
    frame, _ = sm.add_person_baseline(frame, sm.person_baseline_columns(frame.columns))
    prepared, _ = sm.prepare_step4(frame)
    return frame, sm.make_split(prepared)


@pytest.fixture(scope="module")
def step6_data():
    raw, split = _step6_raw()
    return raw, split, sm.run_step6(raw, split, n_jobs=1)


def test_prepare_step6_labels_both_variants_and_drops_poor_coverage_without_reading_valence():
    df = pd.DataFrame({"group_id": [1] * 9,
                       "arousal": [20, 39, 40, 50, 60, 61, 80, np.nan, 90],
                       "cov_ACC": [1.0] * 8 + [0.5]})  # the last row has poor coverage; no valence column at all
    a, counts_a = sm.prepare_step6(df, keep_50=False)
    b, counts_b = sm.prepare_step6(df, keep_50=True)
    assert a["label_dev"].tolist() == [1, 1, 0, 0, 1, 1]
    assert a["dev_tail"].tolist() == ["low", "low", "neutral", "neutral", "high", "high"]
    assert b["label_dev"].tolist() == [1, 1, 0, 0, 0, 1, 1]
    assert b["is_50"].tolist() == [False, False, False, True, False, False, False]
    assert counts_b["dropped_coverage"] == "suppressed" and isinstance(counts_a["rows_in"], str)  # all under K
    assert "label_high" not in a.columns  # make_labels is not used


def test_abs_deviation_adds_absolute_values_and_the_training_fold_excess():
    from sklearn.exceptions import NotFittedError

    rng = np.random.default_rng(0)
    m = rng.normal(0, 1, 400)
    noise = rng.normal(0, 0.1, 400)
    X = pd.DataFrame({"h_pdev": 2 * m + noise, "m_pdev": m, "x_pdev": rng.normal(0, 1, 400)})
    step = sm.AbsDeviation(["x_pdev", "h_pdev"], ["h_pdev"], ["m_pdev"])
    with pytest.raises(NotFittedError):
        step.transform(X)
    out = step.fit(X.iloc[:300]).transform(X.iloc[300:])
    assert sm.AbsDeviation.new_names(["x_pdev", "h_pdev"], ["h_pdev"]) == ["x_pdev_abs", "h_pdev_abs",
                                                                             "h_pdev_excess_abs"]
    np.testing.assert_allclose(out["x_pdev_abs"], X["x_pdev"].iloc[300:].abs())
    np.testing.assert_allclose(out["h_pdev_excess_abs"], np.abs(noise[300:]), atol=0.05)
    assert list(out.columns[:3]) == list(X.columns)  # the input columns are kept
    with pytest.raises(ValueError):
        sm.AbsDeviation([], [], []).fit(X)


def test_step6_columns_take_heart_rate_and_motion_pdev_only(step6_data):
    raw, _, _ = step6_data
    features = sm.feature_set(raw.columns, "pre_d3")["features"]
    cols = sm.step6_columns(features)
    assert "hrm_v1_mean_pre_pdev" in cols["abs_cols"] and "motion_linmag_mean_early_pdev" in cols["abs_cols"]
    assert "pressure_v1_slope_pre_pdev" not in cols["abs_cols"]
    assert set(cols["hr_pdev"]) == {"hrm_v1_mean_pre_pdev", "ppg_hr_mean_pre_pdev", "ppg_rmssd_pre_pdev"}
    assert all(c.endswith("_pdev") and c.startswith("motion_") for c in cols["motion_pdev"])
    with pytest.raises(ValueError):
        sm.step6_columns(sm.feature_set(raw.columns, "pre")["features"])


def test_run_step6_structure_and_the_abs_features_catch_both_tails(step6_data):
    raw, _, rep = step6_data
    json.dumps(rep)  # plain JSON types only
    assert set(rep["variants"]) == {"a_exclude_50", "b_50_as_neutral"}
    features = sm.feature_set(raw.columns, "pre_d3")["features"]
    assert not {"label_dev", "dev_tail", "is_50", "arousal", "valence", "label_high"} & set(features)
    assert rep["features"]["n_abs_added"] == len(rep["features"]["abs_columns"]) > 0
    for vname, var in rep["variants"].items():
        assert set(var["models"]) == {"lr_l1_C0.1", "lr_l1_C0.1_abs", "hgb_abs"}
        sh = var["class_shares"]
        assert abs(sh["share_low_tail"] + sh["share_high_tail"] + sh["share_neutral"] - 1) < 1e-3
        assert abs(sh["share_class1"] - sh["share_low_tail"] - sh["share_high_tail"]) < 1e-3
        assert var["baseline_always_class1"]["balanced_accuracy"]["mean"] == 0.5
        for name, m in var["models"].items():
            assert "error" not in m, (vname, name, m)
            assert 0.0 < m["threshold"] < 1.0 and len(m["balanced_accuracy"]["per_fold"]) == 5
            assert m["n_features"] == rep["features"]["n_pre_d3"] + (rep["features"]["n_abs_added"]
                                                                       if m["abs_features"] else 0)
            for key in ("recall_low_tail", "recall_high_tail", "false_positive_rate_neutral"):
                assert set(m[key]) == {"rate", "n_rows"}
            assert m["high_motion_rule"] == "ge_p75"
        plain, with_abs = var["models"]["lr_l1_C0.1"], var["models"]["lr_l1_C0.1_abs"]
        assert with_abs["roc_auc"]["mean"] > plain["roc_auc"]["mean"] + 0.1  # a linear model needs |deviation|
        assert with_abs["recall_low_tail"]["rate"] > 0.5 and with_abs["recall_high_tail"]["rate"] > 0.5
    a, b = rep["variants"]["a_exclude_50"], rep["variants"]["b_50_as_neutral"]
    assert a["class_shares"]["share_exact_50"] == 0.0 and b["class_shares"]["share_exact_50"] > 0
    assert a["models"]["hgb_abs"]["false_positive_rate_exact_50"] is None
    assert set(b["models"]["hgb_abs"]["false_positive_rate_exact_50"]) == {"rate", "n_rows"}
    assert rep["people_not_in_split"] == 0


def test_run_step6_never_uses_the_test_people(step6_data):
    raw, split, base = step6_data
    test_rows = raw["group_id"].isin(split.loc[split["part"] == "test", "group_id"])
    changed = raw.copy()  # the test people get random features and other answers
    num = [c for c in sm.feature_set(raw.columns, "pre_d3")["features"]]
    changed.loc[test_rows, num] = np.random.default_rng(5).normal(0, 1000, (int(test_rows.sum()), len(num)))
    changed.loc[test_rows, "arousal"] = 100 - changed.loc[test_rows, "arousal"]
    extra = raw.loc[raw["group_id"] == raw["group_id"].iloc[0]].assign(group_id=99991)  # a person the split lacks
    other = sm.run_step6(pd.concat([changed, extra], ignore_index=True), split, n_jobs=1)
    assert other["people_not_in_split"] == "suppressed"  # one person: counted, under K
    for vname, var in base["variants"].items():
        assert other["variants"][vname]["class_shares"] == var["class_shares"]
        for name, m in var["models"].items():
            for key in ("threshold", "confusion_matrix", "recall_low_tail", "recall_high_tail", *STEP4_METRICS):
                assert other["variants"][vname]["models"][name][key] == m[key], (vname, name, key)


def test_write_step6_report_has_no_row_values_and_reads_the_main_model_back(step6_data, tmp_path, monkeypatch):
    raw, _, rep = step6_data
    monkeypatch.setattr(sm, "REPORTS", tmp_path)
    assert sm.main_model_context() is None
    (tmp_path / "model_comparison.json").write_text(json.dumps({
        "chosen": {"family": "logistic_regression", "candidate": "l1 C=0.1"},
        "family_best": {"logistic_regression": {"balanced_accuracy": {"mean": 0.6115, "std": 0.0249},
                                                "roc_auc": 0.6499, "f1_class1": 0.6793, "threshold": 0.52,
                                                "fp_high_motion": 0.7082, "fp_low_motion": 0.2891}}}))
    ctx = sm.main_model_context()
    assert ctx["balanced_accuracy"]["mean"] == 0.6115 and ctx["candidate"] == "l1 C=0.1"
    rep = {**rep, "main_model_cv": ctx}
    json_path, md_path = sm.write_step6_report(rep, "step6_test")
    text = md_path.read_text()
    assert "0.6115 ± 0.0249" in text and sm._DEV_VERDICT_TODO in text
    assert "always class 1" in text and "a_exclude_50" in text and "b_50_as_neutral" in text
    table = sm.step6_table(rep)
    assert len(table) == 2 * (3 + 1) and list(table.columns) == list(sm._DEV_COLUMNS)
    _, md_path = sm.write_step6_report(rep, "step6_test", verdict=["Line one.", "Line two."])
    assert "Line two." in md_path.read_text() and sm._DEV_VERDICT_TODO not in md_path.read_text()
    ids = {int(g) for g in raw["group_id"].unique()}
    for path in (json_path, md_path):
        body = path.read_text()
        tokens = {int(t) for t in re.findall(r"(?<![\d.])\d+(?![\d.])", body)}  # integer tokens only
        assert not ids & tokens, path.name
        for leak in _leak_strings():
            assert leak not in body, leak
        for value in raw["hrm_v1_mean_pre"].round(4).astype(str).tolist()[:200]:  # no feature value is copied
            assert value not in body

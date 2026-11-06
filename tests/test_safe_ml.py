"""Runs the whole pipeline on SYNTHETIC data. Claude may run this; it never
touches data/. Also checks that no row value leaks into the reports."""
import enum
import hashlib
import json
import os
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import safe_ml as sm  # noqa: E402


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

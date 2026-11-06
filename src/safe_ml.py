"""Privacy-safe helpers for the university ML project.

THE RULE: no function here prints, returns for display, or writes to reports/
any individual data row. Everything that leaves this module for reports/ is an
aggregate over at least K rows (k-anonymity style suppression).

Why it matters: Claude (and any other LLM tool) reads only reports/*.json.
If a report held raw values, the model would "see" rows.

What counts as leaking a row (and is avoided below):
  - df.head(), df.sample(), printing a DataFrame or a Series of values
  - min / max of a column (that is one row's exact value) -> we use p05..p95
  - value counts of rare categories (count < K)          -> suppressed
  - values of ID-like or free-text columns               -> never listed
  - exact dates                                           -> only the time span
"""
from __future__ import annotations

import builtins
import datetime
import enum
import hashlib
import inspect
import json
import multiprocessing
import os
import pickle
import random
import re
import sys
import time
import types
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path

import numpy as np
import pandas as pd

import sensor_features as sf

K = 10  # minimum group size before any aggregate is reported

ID_NAME_HINT = re.compile(
    r"(^id$|_id$|^id_|uuid|name|imie|nazwisko|email|mail|phone|telefon|pesel|address|adres|ip$)",
    re.IGNORECASE,
)

REPORTS = Path(__file__).resolve().parent.parent / "reports"


# ---------------------------------------------------------------------------
# 1. Loading (stays inside the Python kernel; nothing is displayed)
# ---------------------------------------------------------------------------
def load_data(path: str | Path) -> pd.DataFrame:
    """Read CSV / TSV / Parquet / Excel / JSON into a DataFrame. Prints nothing."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path)
    if suffix == ".tsv":
        return pd.read_csv(path, sep="\t")
    if suffix == ".parquet":
        return pd.read_parquet(path)
    if suffix in (".xlsx", ".xls"):
        return pd.read_excel(path)
    if suffix in (".json", ".jsonl"):
        return pd.read_json(path, lines=suffix == ".jsonl")
    raise ValueError(f"Unsupported file type: {suffix}")


# ---------------------------------------------------------------------------
# 2. Safe reports (the only thing Claude reads)
# ---------------------------------------------------------------------------
def _column_kind(s: pd.Series, n_rows: int) -> str:
    """Classify a column without exposing its values."""
    if pd.api.types.is_bool_dtype(s):
        return "categorical"
    if pd.api.types.is_datetime64_any_dtype(s):
        return "datetime"
    nunique = s.nunique(dropna=True)
    uniq_ratio = nunique / max(n_rows, 1)
    mostly_unique = uniq_ratio > 0.9 and n_rows >= 50
    if ID_NAME_HINT.search(str(s.name)):
        return "identifier"
    if pd.api.types.is_numeric_dtype(s):
        if mostly_unique and pd.api.types.is_integer_dtype(s):
            return "identifier"
        return "numeric" if nunique > 15 else "numeric_low_cardinality"
    # object / string: datetime first, then free text, ID-like, categorical
    sample = s.dropna().astype(str)
    if len(sample) and not sample.head(200).str.fullmatch(r"-?\d+(\.\d+)?").all():
        if pd.to_datetime(sample.head(200), errors="coerce", format="mixed").notna().mean() > 0.9:
            return "datetime_string"
    if len(sample) and sample.str.len().mean() > 40:
        return "free_text"
    if mostly_unique:
        return "identifier"
    return "categorical"


def schema_report(df: pd.DataFrame) -> dict:
    """Column names, types and missingness. No values at all."""
    n = len(df)
    cols = []
    for c in df.columns:
        s = df[c]
        cols.append({
            "name": str(c),
            "dtype": str(s.dtype),
            "kind": _column_kind(s, n),
            "missing_frac": round(float(s.isna().mean()), 4),
            "n_unique": int(s.nunique(dropna=True)),
        })
    return {"n_rows": n, "n_cols": df.shape[1], "duplicate_rows": int(df.duplicated().sum()),
            "columns": cols}


def _numeric_profile(s: pd.Series) -> dict:
    s = s.dropna()
    if len(s) < K:
        return {"suppressed": f"fewer than {K} non-missing values"}
    q = s.quantile([0.05, 0.25, 0.5, 0.75, 0.95])
    return {
        "p05": float(q[0.05]), "p25": float(q[0.25]), "median": float(q[0.5]),
        "p75": float(q[0.75]), "p95": float(q[0.95]),
        "mean": float(s.mean()), "std": float(s.std()),
        "skew": float(s.skew()), "zero_frac": round(float((s == 0).mean()), 4),
        "outlier_frac_iqr": round(float(((s < q[0.25] - 1.5 * (q[0.75] - q[0.25])) |
                                         (s > q[0.75] + 1.5 * (q[0.75] - q[0.25]))).mean()), 4),
    }


def _categorical_profile(s: pd.Series, top: int = 15) -> dict:
    vc = s.value_counts(dropna=True)
    shown = vc[vc >= K].head(top)
    return {
        "n_categories": int(len(vc)),
        "top_categories": {str(k): int(v) for k, v in shown.items()},
        "n_rare_categories_suppressed": int((vc < K).sum()),
        "rows_in_rare_categories": int(vc[vc < K].sum()),
    }


def profile_report(df: pd.DataFrame, target: str | None = None) -> dict:
    """Aggregate statistics per column, with small groups suppressed."""
    schema = schema_report(df)
    profile = {}
    for col in schema["columns"]:
        name, kind = col["name"], col["kind"]
        s = df[name]
        if kind in ("identifier", "free_text"):
            profile[name] = {"kind": kind, "values": "never reported"}
        elif kind == "numeric":
            profile[name] = {"kind": kind, **_numeric_profile(s)}
        elif kind in ("categorical", "numeric_low_cardinality"):
            profile[name] = {"kind": kind, **_categorical_profile(s)}
        elif kind in ("datetime", "datetime_string"):
            t = pd.to_datetime(s, errors="coerce", format="mixed").dropna()
            span = (t.max() - t.min()).days if len(t) >= K else None
            profile[name] = {"kind": kind, "span_days": span,
                             "parse_ok_frac": round(len(t) / max(len(s), 1), 4)}
    out = {"schema": schema, "profile": profile}
    if target is not None and target in df.columns:
        out["target"] = target_report(df, target)
    return out


def target_report(df: pd.DataFrame, target: str) -> dict:
    y = df[target]
    task = infer_task(y)
    rep = {"task": task, "missing": int(y.isna().sum())}
    if task == "classification":
        rep.update(_categorical_profile(y))
        vc = y.value_counts()
        rep["imbalance_ratio_max_over_min"] = round(float(vc.max() / vc.min()), 2)
    else:
        rep.update(_numeric_profile(y))
    # association of each numeric feature with the target (aggregate only)
    num = df.select_dtypes("number").drop(columns=[target], errors="ignore")
    if task == "regression" and not num.empty:
        corr = num.corrwith(y, method="spearman").dropna().sort_values(key=abs, ascending=False)
        rep["spearman_with_target_top"] = {k: round(float(v), 3) for k, v in corr.head(20).items()}
    return rep


def save_report(obj: dict, name: str) -> Path:
    """Write an aggregate report to reports/<name>.json (the folder Claude may read)."""
    REPORTS.mkdir(exist_ok=True)
    path = REPORTS / f"{name}.json"
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=str))
    return path


# ---------------------------------------------------------------------------
# 3. Task type and data split
# ---------------------------------------------------------------------------
def infer_task(y: pd.Series) -> str:
    if pd.api.types.is_numeric_dtype(y) and y.nunique() > 15:
        return "regression"
    return "classification"


def split_data(df: pd.DataFrame, target: str, group_col: str | None = None,
               time_col: str | None = None, val_size: float = 0.15,
               test_size: float = 0.15, seed: int = 42):
    """Return (train, val, test) DataFrames. Picks the split by data structure.

    - time_col given  -> chronological split (past trains, future tests).
    - group_col given -> group split: all rows of one person/session/device
                         land in ONE part (no leakage between parts).
    - otherwise       -> random split, stratified by target for classification.
    The test set is touched once, at the very end.
    """
    from sklearn.model_selection import GroupShuffleSplit, train_test_split

    df = df.dropna(subset=[target])
    if time_col:
        df = df.sort_values(time_col)
        n = len(df)
        a, b = int(n * (1 - val_size - test_size)), int(n * (1 - test_size))
        return df.iloc[:a], df.iloc[a:b], df.iloc[b:]

    if group_col:
        gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
        trval_idx, test_idx = next(gss.split(df, groups=df[group_col]))
        trval, test = df.iloc[trval_idx], df.iloc[test_idx]
        gss = GroupShuffleSplit(n_splits=1, test_size=val_size / (1 - test_size), random_state=seed)
        tr_idx, val_idx = next(gss.split(trval, groups=trval[group_col]))
        return trval.iloc[tr_idx], trval.iloc[val_idx], test

    strat = df[target] if infer_task(df[target]) == "classification" else None
    trval, test = train_test_split(df, test_size=test_size, random_state=seed, stratify=strat)
    strat = trval[target] if strat is not None else None
    train, val = train_test_split(trval, test_size=val_size / (1 - test_size),
                                  random_state=seed, stratify=strat)
    return train, val, test


def split_report(train, val, test, target: str, group_col: str | None = None) -> dict:
    rep = {}
    for name, part in (("train", train), ("val", val), ("test", test)):
        r = {"n_rows": len(part)}
        if group_col:
            r["n_groups"] = int(part[group_col].nunique())
        if infer_task(train[target]) == "classification":
            r["class_share"] = {str(k): round(float(v), 4)
                                for k, v in part[target].value_counts(normalize=True).items()
                                if (part[target] == k).sum() >= K}
        rep[name] = r
    if group_col:
        rep["group_overlap_train_test"] = len(set(train[group_col]) & set(test[group_col]))
    return rep


# ---------------------------------------------------------------------------
# 4. Preprocessing (fitted on train only -> no leakage)
# ---------------------------------------------------------------------------
def feature_columns(schema: dict, target: str, drop: list[str] = ()):
    """Pick numeric and categorical features from the schema report."""
    skip = {target, *drop}
    num, cat = [], []
    for c in schema["columns"]:
        if c["name"] in skip or c["missing_frac"] > 0.6:
            continue
        if c["kind"] in ("numeric", "numeric_low_cardinality"):
            num.append(c["name"])
        elif c["kind"] == "categorical" and c["n_unique"] <= 50:
            cat.append(c["name"])
    return num, cat


def build_preprocessor(num_cols, cat_cols):
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    numeric = Pipeline([("impute", SimpleImputer(strategy="median")),
                        ("scale", StandardScaler())])
    categorical = Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                            ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                                     min_frequency=K, sparse_output=False))])
    return ColumnTransformer([("num", numeric, list(num_cols)),
                              ("cat", categorical, list(cat_cols))])


# ---------------------------------------------------------------------------
# 5. Candidate models (small ones first: the app may run on a watch)
# ---------------------------------------------------------------------------
def candidate_models(task: str, seed: int = 42) -> dict:
    from sklearn.dummy import DummyClassifier, DummyRegressor
    from sklearn.ensemble import (HistGradientBoostingClassifier, HistGradientBoostingRegressor,
                                  RandomForestClassifier, RandomForestRegressor)
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.neural_network import MLPClassifier, MLPRegressor
    from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

    if task == "classification":
        return {
            "baseline_majority": DummyClassifier(strategy="most_frequent"),
            "logistic_regression": LogisticRegression(max_iter=2000, class_weight="balanced"),
            "decision_tree_d6": DecisionTreeClassifier(max_depth=6, class_weight="balanced", random_state=seed),
            "random_forest": RandomForestClassifier(n_estimators=200, max_depth=12, n_jobs=-1,
                                                    class_weight="balanced", random_state=seed),
            "hist_gradient_boosting": HistGradientBoostingClassifier(random_state=seed),
            "small_mlp": MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=500,
                                       early_stopping=True, random_state=seed),
        }
    return {
        "baseline_mean": DummyRegressor(),
        "ridge": Ridge(),
        "decision_tree_d6": DecisionTreeRegressor(max_depth=6, random_state=seed),
        "random_forest": RandomForestRegressor(n_estimators=200, max_depth=12, n_jobs=-1, random_state=seed),
        "hist_gradient_boosting": HistGradientBoostingRegressor(random_state=seed),
        "small_mlp": MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=500,
                                  early_stopping=True, random_state=seed),
    }


# ---------------------------------------------------------------------------
# 6. Training and evaluation (only metrics leave the kernel)
# ---------------------------------------------------------------------------
def _metrics(task, y_true, y_pred, y_proba=None) -> dict:
    from sklearn import metrics as m
    if task == "classification":
        out = {"accuracy": m.accuracy_score(y_true, y_pred),
               "balanced_accuracy": m.balanced_accuracy_score(y_true, y_pred),
               "f1_macro": m.f1_score(y_true, y_pred, average="macro")}
        if y_proba is not None and y_proba.shape[1] == 2:
            out["roc_auc"] = m.roc_auc_score(y_true, y_proba[:, 1])
    else:
        out = {"mae": m.mean_absolute_error(y_true, y_pred),
               "rmse": float(np.sqrt(m.mean_squared_error(y_true, y_pred))),
               "r2": m.r2_score(y_true, y_pred)}
    return {k: round(float(v), 4) for k, v in out.items()}


def _deploy_cost(pipe, X) -> dict:
    """Model size and per-sample latency: what matters on a Wear OS watch."""
    size_kb = len(pickle.dumps(pipe)) / 1024
    one = X.iloc[[0]]
    t0 = time.perf_counter()
    for _ in range(50):
        pipe.predict(one)
    return {"size_kb": round(size_kb, 1),
            "latency_ms_per_sample": round((time.perf_counter() - t0) / 50 * 1000, 3)}


def compare_models(train, val, target, num_cols, cat_cols, models: dict | None = None) -> dict:
    """Fit each candidate on train, score on val. Returns metrics only."""
    from sklearn.pipeline import Pipeline

    task = infer_task(train[target])
    models = models or candidate_models(task)
    X_tr, y_tr = train[num_cols + cat_cols], train[target]
    X_va, y_va = val[num_cols + cat_cols], val[target]
    results, fitted = {}, {}
    for name, model in models.items():
        pipe = Pipeline([("prep", build_preprocessor(num_cols, cat_cols)), ("model", model)])
        t0 = time.perf_counter()
        pipe.fit(X_tr, y_tr)
        fit_s = time.perf_counter() - t0
        proba = pipe.predict_proba(X_va) if hasattr(pipe, "predict_proba") and task == "classification" else None
        results[name] = {**_metrics(task, y_va, pipe.predict(X_va), proba),
                         "fit_seconds": round(fit_s, 2), **_deploy_cost(pipe, X_va)}
        fitted[name] = pipe
    return {"task": task, "n_features_in": len(num_cols + cat_cols), "val_results": results}, fitted


def final_test(pipe, test, target, num_cols, cat_cols) -> dict:
    """Score the chosen model once on the untouched test set."""
    from sklearn.metrics import confusion_matrix

    task = infer_task(test[target])
    X, y = test[num_cols + cat_cols], test[target]
    pred = pipe.predict(X)
    proba = pipe.predict_proba(X) if task == "classification" and hasattr(pipe, "predict_proba") else None
    out = {"test_metrics": _metrics(task, y, pred, proba)}
    if task == "classification":
        labels = sorted(y.unique().tolist())
        out["confusion_matrix"] = {"labels": [str(l) for l in labels],
                                   "counts": confusion_matrix(y, pred, labels=labels).tolist()}
    return out


# ---------------------------------------------------------------------------
# 7. Structure of raw event folders (keys/types/shapes only)
# ---------------------------------------------------------------------------
# Scalars, numpy scalars and datetimes: only the type name is ever recorded.
_SCALAR_TYPES = (bool, int, float, complex, type(None), np.generic, datetime.date, datetime.timedelta)
# Objects from these packages are never recursed into: their __dict__ holds internals and constants.
_NO_RECURSE_PACKAGES = {"builtins", "pandas", "numpy", "enum", "sklearn", "datetime",
                        "collections", "typing"}
_NEVER_RECURSED = (type, types.ModuleType, types.FunctionType, types.BuiltinFunctionType,
                   types.MethodType, types.MappingProxyType, enum.Enum)
_MAX_RECORDS = 2000  # per file: describing stops there, the file is kept and counted
_MAX_LISTED = 200  # columns (or structured fields) listed per path
_MASKED_KEY = re.compile(r"[@ :/\\]|\d{2,4}[-./]\d{1,2}")
_HEX_KEY = re.compile(r"[0-9a-fA-F]{6,}")
_ALNUM_KEY = re.compile(r"[A-Za-z0-9]{16,}")
_DIGIT_RUN = re.compile(r"[0-9]+")
_TZ_DTYPE = re.compile(r"^(datetime64\[[^,\]]+), [^\]]*\]$")
_EPOCH_NAME = re.compile(r"(?i)(time|ts|stamp|epoch)")


class _RecordCap(Exception):
    """Raised when one file yields more than _MAX_RECORDS records."""


def _is_float(s: str) -> bool:
    try:
        float(s)
    except ValueError:
        return False
    return True


def mask_key(k) -> str:
    """A dict key as structure only: non-str keys give their type name, values and IDs are masked."""
    if not isinstance(k, str):
        return f"<{type(k).__name__}>"
    s = str(k)
    if len(s) > 40:
        return f"<long key len={len(s)}>"
    if _MASKED_KEY.search(s) or _is_float(s):
        return "<masked>"
    if _HEX_KEY.fullmatch(s) and _DIGIT_RUN.search(s):
        return "<hash>"
    if _ALNUM_KEY.fullmatch(s) and re.search(r"[A-Za-z]", s) and _DIGIT_RUN.search(s):
        return "<hash>"
    return _DIGIT_RUN.sub(lambda m: f"<{len(m.group(0))}d>", s)


def _dtype_str(dtype) -> str:
    """dtype as text, with the timezone name replaced by tz-aware."""
    return _TZ_DTYPE.sub(r"\1, tz-aware]", str(dtype))


def _time_steps(values) -> dict:
    """monotonic (as stored), span_s and step_s in seconds. Values are sorted before the diff."""
    t = pd.Series(values).dropna()
    if len(t) < 2:
        return {}
    out = {"monotonic": bool(t.is_monotonic_increasing)}
    t = t.sort_values()
    out["span_s"] = float((t.iloc[-1] - t.iloc[0]).total_seconds())
    gaps = t.diff().dt.total_seconds().dropna()
    gaps = gaps[gaps > 0]
    if len(gaps):
        out["step_s"] = float(gaps.median())
    return out


def _epoch_steps(values) -> dict:
    """Steps of an int/float column that holds epoch ms or s. The values themselves are never kept."""
    v = pd.Series(values).dropna()
    if v.empty:
        return {}
    median = float(v.median())
    if 1e12 <= median < 1e13:
        unit = "ms"
    elif 1e9 <= median < 1e10:
        unit = "s"
    else:
        return {}
    out = _time_steps(pd.to_datetime(v, unit=unit))
    if out:
        out["epoch_unit"] = unit
    return out


def _may_recurse(obj) -> bool:
    """Only user objects: no classes, modules, functions, enums or library internals."""
    if isinstance(obj, _NEVER_RECURSED) or not hasattr(obj, "__dict__"):
        return False
    module = str(getattr(type(obj), "__module__", "") or "")
    return module.split(".")[0] not in _NO_RECURSE_PACKAGES


def _describe_children(mapping, path: str, depth: int, max_depth: int, out: list) -> None:
    if len(mapping) <= 100:
        for k, v in mapping.items():
            _describe(v, f"{path}.{mask_key(k)}", depth + 1, max_depth, out)
    else:  # large mapping: first 20 values only, keys are not listed
        for v in list(mapping.values())[:20]:
            _describe(v, f"{path}.{{*}}", depth + 1, max_depth, out)


def _describe(obj, path: str, depth: int, max_depth: int, out: list) -> None:
    """Append (path, info) for obj and its children. Records types, lengths and shapes, never values."""
    if len(out) >= _MAX_RECORDS:
        raise _RecordCap()
    kind = type(obj).__name__
    if depth > max_depth:
        out.append((path, {"type": kind, "truncated": True}))
    elif isinstance(obj, enum.Enum):  # never .value or .name
        out.append((path, {"type": f"Enum:{kind}"}))
    elif isinstance(obj, str):
        out.append((path, {"type": "str", "len": len(obj)}))
    elif isinstance(obj, _SCALAR_TYPES):
        out.append((path, {"type": kind}))
    elif isinstance(obj, pd.DataFrame):
        info = {"type": kind, "shape": list(obj.shape), "n_columns": obj.shape[1],
                "index_type": type(obj.index).__name__, "index_dtype": _dtype_str(obj.index.dtype),
                "columns": {}}
        if isinstance(obj.index, pd.DatetimeIndex):
            info.update(_time_steps(obj.index))
        for i, (name, dtype) in enumerate(obj.dtypes.items()):
            masked = mask_key(name)
            values = obj.iloc[:, i]
            col = {"dtype": _dtype_str(dtype)}
            if pd.api.types.is_datetime64_any_dtype(dtype):
                col.update(_time_steps(values))
            elif str(dtype) in ("int64", "float64") and _EPOCH_NAME.search(masked):
                col.update(_epoch_steps(values))
            info["columns"][masked] = col
        info["n_masked_unique"] = len(info["columns"])
        out.append((path, info))
    elif isinstance(obj, pd.Series):
        info = {"type": kind, "len": len(obj), "dtype": _dtype_str(obj.dtype),
                "index_type": type(obj.index).__name__, "index_dtype": _dtype_str(obj.index.dtype)}
        if isinstance(obj.index, pd.DatetimeIndex):
            info.update(_time_steps(obj.index))
        out.append((path, info))
    elif isinstance(obj, np.ndarray):
        info = {"type": kind, "shape": list(obj.shape)}
        if obj.dtype.names:  # structured: field names are masked, base dtypes kept
            info["dtype"] = "structured"
            info["fields"] = {}
            for name in obj.dtype.names:
                base = obj.dtype.fields[name][0]
                sub = base.subdtype[0] if base.subdtype else base
                info["fields"][mask_key(name)] = {"dtype": "structured" if sub.names else _dtype_str(sub)}
        else:
            info["dtype"] = _dtype_str(obj.dtype)
        out.append((path, info))
        if obj.dtype == object:
            for v in obj.reshape(-1)[:20]:
                _describe(v, f"{path}[]", depth + 1, max_depth, out)
    elif isinstance(obj, dict):
        out.append((path, {"type": kind, "n_keys": len(obj)}))
        _describe_children(obj, path, depth, max_depth, out)
    elif isinstance(obj, (list, tuple)):
        out.append((path, {"type": kind, "len": len(obj)}))
        for v in obj[:20]:
            _describe(v, f"{path}[]", depth + 1, max_depth, out)
    else:
        out.append((path, {"type": kind}))
        if _may_recurse(obj):
            _describe_children(vars(obj), path, depth, max_depth, out)


def _describe_file(obj, kind: str, max_depth: int, errors: Counter) -> tuple:
    """(records or None, capped). A describe error drops the file; only the class name is kept."""
    recs = []
    try:
        _describe(obj, kind, 0, max_depth, recs)
    except _RecordCap:
        return recs, True
    except Exception as e:  # only the exception class name is kept
        errors[type(e).__name__] += 1
        return None, False
    return recs, False


def _load_json(path):
    """UTF-8 with an optional BOM; undecodable bytes are replaced instead of failing the file."""
    try:
        with open(path, encoding="utf-8-sig") as f:
            return json.load(f)
    except UnicodeDecodeError:
        with open(path, encoding="utf-8-sig", errors="replace") as f:
            return json.load(f)


def _summary(values) -> dict:
    if len(values) < K:
        return {"suppressed": f"fewer than {K} values"}
    v = np.asarray(values, dtype=float)
    return {"median": round(float(np.median(v)), 4),
            "p05": round(float(np.percentile(v, 5)), 4),
            "p95": round(float(np.percentile(v, 95)), 4)}


def _new_member() -> dict:
    return {"n": 0, "dtypes": Counter(), "step_s": [], "span_s": [], "mono": [0, 0],
            "epoch_unit": Counter()}


def _new_members() -> dict:
    return {"frames": 0, "items": defaultdict(_new_member)}


def _new_path_stats() -> dict:
    return {"present": 0, "types": Counter(), "dtypes": Counter(), "index_types": Counter(),
            "index_dtypes": Counter(), "mono": [0, 0], "nums": defaultdict(list),
            "dims": defaultdict(list), "members": {"columns": _new_members(), "fields": _new_members()}}


def _collect(s: dict, info: dict) -> None:
    """Add one record (one occurrence of a path) to the running stats of that path."""
    s["types"][info["type"]] += 1
    for key in ("len", "n_keys", "n_columns", "n_masked_unique", "step_s", "span_s"):
        if key in info:
            s["nums"][key].append(info[key])
    for i, dim in enumerate(info.get("shape", [])):
        s["dims"][i].append(dim)
    if "dtype" in info:
        s["dtypes"][info["dtype"]] += 1
    if "index_type" in info:
        s["index_types"][info["index_type"]] += 1
        s["index_dtypes"][info["index_dtype"]] += 1
    if "monotonic" in info:
        s["mono"][0] += info["monotonic"]
        s["mono"][1] += 1
    for group in ("columns", "fields"):
        if group in info:
            members = s["members"][group]
            members["frames"] += 1
            for name, col in info[group].items():
                c = members["items"][name]
                c["n"] += 1
                c["dtypes"][col["dtype"]] += 1
                for key in ("step_s", "span_s"):
                    if key in col:
                        c[key].append(col[key])
                if "monotonic" in col:
                    c["mono"][0] += col["monotonic"]
                    c["mono"][1] += 1
                if "epoch_unit" in col:
                    c["epoch_unit"][col["epoch_unit"]] += 1


def _add_mono(agg: dict, mono: list) -> None:
    if mono[1] >= K:
        agg["monotonic_frac"] = round(mono[0] / mono[1], 4)


def _member_agg(items: dict, frames: int) -> tuple:
    """Drop columns (or fields) in fewer than K frames, then list at most _MAX_LISTED, most frequent first."""
    kept = {}
    for name, c in items.items():
        if c["n"] < K:
            continue
        m = {"present_frac": round(c["n"] / frames, 4), "dtypes": dict(c["dtypes"])}
        for key in ("step_s", "span_s"):
            if c[key]:
                m[key] = _summary(c[key])
        _add_mono(m, c["mono"])
        if c["epoch_unit"]:
            m["epoch_unit"] = c["epoch_unit"].most_common(1)[0][0]
        kept[name] = m
    order = sorted(kept, key=lambda k: (-kept[k]["present_frac"], k))
    listed = {k: kept[k] for k in order[:_MAX_LISTED]}
    return listed, len(items) - len(kept), len(kept) - len(listed)


def _path_agg(s: dict, n_files: int) -> dict:
    agg = {"present_frac": round(s["present"] / n_files, 4), "types": dict(s["types"])}
    for key, vals in s["nums"].items():
        agg[key] = _summary(vals)
    if s["dims"]:
        agg["shape"] = {f"dim{i}": _summary(v) for i, v in sorted(s["dims"].items())}
    if s["dtypes"]:
        agg["dtypes"] = dict(s["dtypes"])
    if s["index_types"]:
        agg["index_types"] = dict(s["index_types"])
        agg["index_dtypes"] = dict(s["index_dtypes"])
    _add_mono(agg, s["mono"])
    for group in ("columns", "fields"):
        members = s["members"][group]
        if members["items"]:
            listed, n_rare, n_cut = _member_agg(members["items"], members["frames"])
            agg[group] = listed
            agg[f"n_rare_{group}"] = n_rare
            if n_cut:
                agg[f"n_{group}_not_listed"] = n_cut
    return agg


def _aggregate_paths(files: list, max_paths: int = 300) -> dict:
    """Per-path aggregates over the loaded files of one kind, k-suppressed."""
    n_files = len(files)
    if n_files < K:
        return {"paths": {"too_few_files": n_files}, "n_rare_paths": 0, "n_paths_truncated": 0}
    stats = defaultdict(_new_path_stats)
    for recs in files:
        for path in {p for p, _ in recs}:
            stats[path]["present"] += 1
        for path, info in recs:
            _collect(stats[path], info)
    aggs = {p: _path_agg(s, n_files) for p, s in stats.items() if s["present"] >= K}
    keep = sorted(aggs, key=lambda p: (-aggs[p]["present_frac"], p))[:max_paths]
    return {"paths": {p: aggs[p] for p in sorted(keep)},
            "n_rare_paths": len(stats) - len(aggs),
            "n_paths_truncated": len(aggs) - len(keep)}


def event_structure_report(root, n_sample: int = 50, seed: int = 42,
                           small_pkl_bytes: int = 1024, max_depth: int = 6,
                           max_pkl_bytes: int = 200 * 2**20) -> dict:
    """Structure of raw event folders: keys, types, shapes, dtypes and sampling step.

    Counts event folders under root (a dir with data.pkl or a *.json), then describes a
    random sample of single-json folders with a data.pkl of normal size. Returns aggregates
    only: no value, path, folder name, ID or free text. Paths and columns in fewer than K
    files are dropped. WARNING: pickle.load can execute code. Use only on trusted data.
    """
    counts = {"n_event_dirs": 0, "n_with_json": 0, "n_with_pkl": 0, "n_with_both": 0,
              "n_pkl_small": 0, "n_multiple_json": 0, "n_pkl_huge": 0}
    candidates = []
    for dirpath, _, files in os.walk(root):
        jsons = sorted(f for f in files if f.endswith(".json"))
        has_pkl = "data.pkl" in files
        if not jsons and not has_pkl:
            continue
        counts["n_event_dirs"] += 1
        if jsons:
            counts["n_with_json"] += 1
        if has_pkl:
            counts["n_with_pkl"] += 1
        if jsons and has_pkl:
            counts["n_with_both"] += 1
        if len(jsons) > 1:
            counts["n_multiple_json"] += 1
        if not has_pkl:
            continue
        pkl_size = os.path.getsize(os.path.join(dirpath, "data.pkl"))
        if pkl_size > max_pkl_bytes:
            counts["n_pkl_huge"] += 1
        elif pkl_size < small_pkl_bytes:
            counts["n_pkl_small"] += 1
        elif len(jsons) == 1:
            candidates.append((dirpath, jsons[0]))

    candidates.sort()
    sample = random.Random(seed).sample(candidates, min(n_sample, len(candidates)))
    files = {"json": [], "pkl": []}
    load_errors = {"json": Counter(), "pkl": Counter()}
    describe_errors = {"json": Counter(), "pkl": Counter()}
    capped = {"json": 0, "pkl": 0}
    for dirpath, json_name in sample:
        for kind in ("json", "pkl"):
            try:
                if kind == "json":
                    obj = _load_json(os.path.join(dirpath, json_name))
                else:
                    with open(os.path.join(dirpath, "data.pkl"), "rb") as f:
                        obj = pickle.load(f)
            except Exception as e:  # only the exception class name is kept
                load_errors[kind][type(e).__name__] += 1
                continue
            recs, was_capped = _describe_file(obj, kind, max_depth, describe_errors[kind])
            if recs is not None:
                files[kind].append(recs)
            if was_capped:
                capped[kind] += 1

    agg = {kind: _aggregate_paths(files[kind]) for kind in ("json", "pkl")}
    rep = {**counts, "n_sampled": len(sample),
           "n_load_errors_json": dict(load_errors["json"]),
           "n_load_errors_pkl": dict(load_errors["pkl"]),
           "describe_errors_json": dict(describe_errors["json"]),
           "describe_errors_pkl": dict(describe_errors["pkl"]),
           "n_files_record_capped": capped,
           "n_rare_paths": {kind: agg[kind]["n_rare_paths"] for kind in agg},
           "json_paths": agg["json"]["paths"], "pkl_paths": agg["pkl"]["paths"]}
    cut = {kind: agg[kind]["n_paths_truncated"] for kind in agg if agg[kind]["n_paths_truncated"]}
    if cut:
        rep["n_paths_truncated"] = cut
    return rep


# ---------------------------------------------------------------------------
# 8. Labels and timing (aggregates only)
# ---------------------------------------------------------------------------
# One pass over the event folders (exactly one *.json, at root/<group>/<person>/<event>). Each event
# becomes one row, and every output is an aggregate over the rows. Folder names are group keys inside
# this section only. Suppression: a group of rows (category, histogram value or bin, hour, weekday,
# grid cell, group) is shown only with >= K rows AND >= K persons; zero is shown. A suppressed
# per-key count reads "suppressed", and the next-smallest shown count goes too (_guard); a summary
# or a derived number reads {"suppressed": "fewer than 10 values"}.
_QUANTILE_NAMES = ("p01", "p05", "p25", "median", "p75", "p95", "p99")
_QUANTILES = (1, 5, 25, 50, 75, 95, 99)
_TS_FIELDS = ("emotion", "created", "started", "filled")  # JSON keys are <field>Timestamp
_OFFSET_KEYS = tuple(f"{edge}_minus_{anchor}_s"
                     for anchor in ("emotion", "started", "filled") for edge in ("start", "end"))
_CATEGORY_FIELDS = (("intenseEmotion", "intense"), ("status", "status"), ("type", "type"),
                    ("source", "source"), ("version", "version"))
_LABEL_COLUMNS = ["person", "group", "participant", "arousal", "arousal_float", "arousal_type",
                  "valence", "valence_float", "valence_type", "intense", "status", "type", "source",
                  "version", "comment_empty", "bmo_present", "bmo_high", "pkl_path",
                  *(f"ts_{f}" for f in _TS_FIELDS), *(f"tsn_{f}" for f in _TS_FIELDS),
                  *(f"tstype_{f}" for f in _TS_FIELDS)]
_TYPE_CLASSES = ("int", "float", "str", "bool", "none", "other")
_PROGRESS_JSON = 2000  # count-only progress line every this many event JSON files
_PROGRESS_PKL = 50  # ... and every this many pickles


class _NoWindowIndex(Exception):
    """A pkl has no DataFrame with a DatetimeIndex, so there are no window bounds."""


def _suppressed() -> dict:
    return {"suppressed": f"fewer than {K} values"}


def _count(n: int):
    """A per-key count: shown from K up and zero (zero rows reveal nothing), else 'suppressed'."""
    return int(n) if n == 0 or n >= K else "suppressed"


def _safe_round(x):
    """A finite float rounded to 4 digits, otherwise None."""
    x = float(x)
    return round(x, 4) if np.isfinite(x) else None


def _ratio(num: int, den: int):
    """num / den, suppressed when the denominator is below K."""
    return _safe_round(num / den) if den >= K else _suppressed()


def _num(v):
    """A JSON number (int or finite float), or a numeric string as float. Anything else is missing."""
    if isinstance(v, bool):
        return None
    if isinstance(v, str):
        try:
            v = float(v.strip())
        except ValueError:
            return None
    if not isinstance(v, (int, float)):
        return None
    if isinstance(v, float) and not np.isfinite(v):
        return None
    return v


def _type_name(v) -> str:
    """The raw JSON type of a field, for the types counts."""
    if v is None:
        return "none"
    if isinstance(v, bool):
        return "bool"
    if isinstance(v, int):
        return "int"
    if isinstance(v, float):
        return "float"
    if isinstance(v, str):
        return "str"
    return "other"


def _epoch_value(v):
    """A numeric timestamp (epoch s or ms) as a number; strings are never epochs."""
    return None if isinstance(v, str) else _num(v)


def _text(v):
    """A short text field: null or blank is missing, anything else is kept as text."""
    if v is None or (isinstance(v, str) and not v.strip()):
        return None
    return str(v)


def _ts_text(v):
    """A timestamp field as text, or None when it is missing or not a string."""
    return v if isinstance(v, str) and v.strip() else None


def _dig(obj, *keys):
    """obj[k1][k2]... or None when a level is missing or is not a dict."""
    for k in keys:
        if not isinstance(obj, dict):
            return None
        obj = obj.get(k)
    return obj


def _scan(root) -> tuple[list, int]:
    """Event folders as (folder, json name, has data.pkl), and the number of *.json files outside
    the event level root/<group>/<person>/<event>. Only folders with exactly one *.json count."""
    events, outside = [], 0
    base = Path(root)
    for dirpath, _, files in os.walk(root):
        jsons = [f for f in files if f.endswith(".json")]
        if not jsons:
            continue
        if len(Path(dirpath).relative_to(base).parts) != 3:
            outside += len(jsons)
        elif len(jsons) == 1:
            events.append((dirpath, jsons[0], "data.pkl" in files))
    return events, outside


def _label_row(obj: dict, dirpath: str, pkl_path) -> dict:
    """One event: label, categories, comment and model-output flags, timestamps as text or epoch."""
    arousal_raw, valence_raw = _dig(obj, "response", "arousal"), _dig(obj, "response", "valence")
    arousal, valence = _num(arousal_raw), _num(valence_raw)
    row = {
        "person": os.path.dirname(dirpath),
        "group": os.path.basename(os.path.dirname(os.path.dirname(dirpath))),
        "participant": _text(obj.get("participant")),
        "arousal": arousal,
        "arousal_float": isinstance(arousal, float),
        "arousal_type": _type_name(arousal_raw),
        "valence": valence,
        "valence_float": isinstance(valence, float),
        "valence_type": _type_name(valence_raw),
        "intense": _text(_dig(obj, "response", "intenseEmotion")),
        "status": _text(obj.get("status")),
        "type": _text(obj.get("type")),
        "source": _text(obj.get("source")),
        "version": _text(obj.get("version")),
        "comment_empty": _text(_dig(obj, "response", "comments")) is None,
        "bmo_present": obj.get("binaryModelOutput") is not None,
        "bmo_high": _dig(obj, "binaryModelOutput", "predictionWithEmotion",
                         "highArousalProbability") is not None,
        "pkl_path": pkl_path,
    }
    for f in _TS_FIELDS:
        raw = obj.get(f"{f}Timestamp")
        row[f"ts_{f}"] = _ts_text(raw)
        row[f"tsn_{f}"] = _epoch_value(raw)
        row[f"tstype_{f}"] = _type_name(raw)
    return row


def _parse_one(x):
    """One timestamp string as (naive UTC Timestamp or NaT, carried an offset)."""
    if not isinstance(x, str):
        return pd.NaT, False
    t = pd.to_datetime(x, errors="coerce", format="mixed")
    if pd.isna(t):
        return pd.NaT, False
    if t.tzinfo is None:
        return t, False
    return t.tz_convert("UTC").tz_localize(None), True


def _parse_utc_naive(raw: pd.Series) -> tuple[pd.Series, pd.Series]:
    """ISO-like strings as naive UTC datetimes, and a flag for values that carried an offset.

    Tz-aware values are converted to UTC and the zone is dropped; naive values stay as they are.
    pandas refuses mixed offsets in one call, so in that case the values are parsed one by one.
    """
    try:
        parsed = pd.to_datetime(raw, errors="coerce", format="mixed", utc=False)
    except ValueError:  # mixed time zones
        pairs = [_parse_one(x) for x in raw]
        naive = pd.Series([p[0] for p in pairs], index=raw.index, dtype=object)
        flag = pd.Series([p[1] for p in pairs], index=raw.index, dtype=bool)
        return pd.to_datetime(naive, errors="coerce"), flag
    if isinstance(parsed.dtype, pd.DatetimeTZDtype):
        return parsed.dt.tz_convert("UTC").dt.tz_localize(None), parsed.notna()
    return parsed, pd.Series(False, index=raw.index, dtype=bool)


def _naive_utc(ts):
    """A timestamp as naive UTC (NaT and naive timestamps pass through)."""
    return ts.tz_convert("UTC").tz_localize(None) if ts.tzinfo is not None else ts


def _robust_bounds(index: pd.DatetimeIndex):
    """First and last sample time (naive UTC). From 1000 samples up these are the sorted positions
    at 0.1% and 99.9%, so one stray sample does not set the window; below that, min and max."""
    idx = index.dropna().sort_values()
    n = len(idx)
    if n >= 1000:
        first, last = idx[int(round(0.001 * (n - 1)))], idx[int(round(0.999 * (n - 1)))]
    else:
        first, last = idx[0], idx[-1]
    return _naive_utc(first), _naive_utc(last)


def _window_bounds(obj):
    """Window bounds of HRM, or of the first DataFrame with a DatetimeIndex (see _robust_bounds)."""
    frames = list(obj.values()) if isinstance(obj, dict) else [obj]
    if isinstance(obj, dict):
        frames.insert(0, obj.get("HRM"))
    for frame in frames:
        if (isinstance(frame, pd.DataFrame) and isinstance(frame.index, pd.DatetimeIndex)
                and frame.index.notna().any()):
            return _robust_bounds(frame.index)
    raise _NoWindowIndex("no DataFrame with a DatetimeIndex")


def _epoch_unit(num: pd.Series):
    """'ms' or 's' when the numeric timestamps of a field look like epochs (needs K values)."""
    v = num.dropna()
    if len(v) < K:
        return None
    median = float(v.median())
    if 1e12 <= median < 1e13:
        return "ms"
    if 1e9 <= median < 1e10:
        return "s"
    return None


def _label_frame(rows: list) -> tuple[pd.DataFrame, dict]:
    """One row per event with parsed timestamps (t_*, naive UTC), and the epoch unit per field."""
    df = pd.DataFrame(rows, columns=_LABEL_COLUMNS).astype(
        {"arousal": float, "valence": float, "arousal_float": bool, "valence_float": bool,
         "comment_empty": bool, "bmo_present": bool, "bmo_high": bool,
         **{f"tsn_{f}": float for f in _TS_FIELDS}})
    units = {}
    for f in _TS_FIELDS:
        parsed, aware = _parse_utc_naive(df[f"ts_{f}"])
        units[f] = _epoch_unit(df[f"tsn_{f}"])
        if units[f]:
            parsed = parsed.fillna(pd.to_datetime(df[f"tsn_{f}"], unit=units[f], errors="coerce"))
        df[f"t_{f}"], df[f"tz_{f}"] = parsed, aware
    return df, units


def _value_key(x: float) -> str:
    return str(int(x)) if float(x).is_integer() else str(round(float(x), 4))


def _histogram(v: np.ndarray, codes: np.ndarray, uniq: np.ndarray, cnts: np.ndarray) -> dict:
    """Exact counts per value, only when every value has >= K rows and >= K persons.

    Otherwise bins between p01 and p99 (21 groups with both tails), merged left to right until each
    group has >= K rows and >= K persons. Nothing is dropped, so no missing key can point at a
    once-seen value, and the bin labels only give ranges.
    """
    per_value = pd.DataFrame({"v": v, "p": codes}).groupby("v")["p"].nunique()
    if (len(uniq) <= 201 and bool((cnts >= K).all())
            and bool((per_value.to_numpy() >= K).all())):
        return {"mode": "values", "counts": {_value_key(x): int(c) for x, c in zip(uniq, cnts)}}
    lo, hi = np.percentile(v, [1, 99])
    if not hi > lo:
        return _suppressed()
    edges = np.linspace(lo, hi, 21)
    inside = np.clip(np.searchsorted(edges, v, side="right") - 1, 0, 19) + 1
    gid = np.where(v < lo, 0, np.where(v > hi, 21, inside))  # 0 under p01, 1..20 bins, 21 over p99
    groups, members, rows, persons = [], [], 0, set()
    for g in range(22):
        mask = gid == g
        members.append(g)
        rows += int(mask.sum())
        persons |= set(np.unique(codes[mask]).tolist())
        if rows >= K and len(persons) >= K:
            groups.append((members, rows, persons))
            members, rows, persons = [], 0, set()
    if not groups:
        return _suppressed()
    if members:  # the tail that did not reach K joins the last merged group
        last_members, last_rows, last_persons = groups.pop()
        groups.append((last_members + members, last_rows + rows, last_persons | persons))
    counts = {}
    for mem, n_rows, _ in groups:
        left = None if mem[0] == 0 else float(edges[mem[0] - 1])
        right = None if mem[-1] == 21 else float(edges[mem[-1]])
        lo_s = "-inf" if left is None else str(_safe_round(left))
        hi_s = "inf" if right is None else str(_safe_round(right))
        counts[f"{lo_s}..{hi_s}"] = n_rows
    return {"mode": "bins", "counts": counts}


def _share(v: np.ndarray, codes: np.ndarray, target: float):
    """Share of rows equal to target: 0 is shown (no row), otherwise >= K rows and >= K persons."""
    hit = v == target
    c = int(hit.sum())
    if c == 0:
        return 0.0
    if c >= K and len(np.unique(codes[hit])) >= K:
        return _safe_round(c / len(v))
    return _suppressed()


def _value_block(raw: pd.Series, person: pd.Series, float_seen: bool) -> dict:
    """One numeric label: n, missing, dtype kind, moments, quantiles (no min or max), histogram,
    scale midpoints. Moments and quantiles are over all rows; the person gate is on the parts."""
    keep = raw.notna().to_numpy()
    v = raw.to_numpy(dtype=float)[keep]
    codes = pd.factorize(person.to_numpy()[keep])[0]
    n = len(v)
    out = {"n": n, "missing_frac": _ratio(len(raw) - n, len(raw)),
           "dtype_kind": ("float" if float_seen else "int") if n else "none"}
    if n < K:
        out.update({k: _suppressed() for k in ("mean", "std", *_QUANTILE_NAMES, "histogram",
                                               "share_at_scale_midpoint_candidates")})
        return out
    uniq, cnts = np.unique(v, return_counts=True)
    out["mean"] = _safe_round(v.mean())
    out["std"] = _safe_round(v.std(ddof=1))
    out.update({name: _safe_round(q) for name, q in zip(_QUANTILE_NAMES, np.percentile(v, _QUANTILES))})
    out["histogram"] = _histogram(v, codes, uniq, cnts)
    out["share_at_scale_midpoint_candidates"] = {f"eq_{t}": _share(v, codes, t) for t in (0, 50)}
    return out


def _grid_edges(values: pd.Series):
    """11 equal-width edges between p01 and p99 of one axis, or None without a usable range."""
    v = values.dropna().to_numpy(dtype=float)
    if len(v) < K:
        return None
    lo, hi = np.percentile(v, [1, 99])
    return np.linspace(lo, hi, 11) if hi > lo else None


def _joint(df: pd.DataFrame) -> dict:
    """Spearman arousal-valence, and a 10 x 10 count grid (rows: arousal, columns: valence).

    A cell shows its count with >= K rows and >= K persons (0 is shown); see _guard for the rest.
    """
    both = df.dropna(subset=["arousal", "valence"])
    out = {"n_pairs": len(both), "spearman_arousal_valence": _suppressed(),
           "counts_arousal_by_valence": _suppressed(), "arousal_edges": _suppressed(),
           "valence_edges": _suppressed()}
    ea, ev = _grid_edges(df["arousal"]), _grid_edges(df["valence"])
    if len(both) < K or ea is None or ev is None:
        return out
    a = np.clip(both["arousal"].to_numpy(dtype=float), ea[0], ea[-1])
    v = np.clip(both["valence"].to_numpy(dtype=float), ev[0], ev[-1])
    hist, _, _ = np.histogram2d(a, v, bins=[ea, ev])
    ia = np.clip(np.searchsorted(ea, a, side="right") - 1, 0, 9)
    iv = np.clip(np.searchsorted(ev, v, side="right") - 1, 0, 9)
    codes = pd.factorize(both["person"].to_numpy())[0]
    persons = pd.DataFrame({"i": ia, "j": iv, "p": codes}).groupby(["i", "j"])["p"].nunique()
    counts = {(i, j): int(hist[i, j]) for i in range(10) for j in range(10)}
    ok = {(i, j): c == 0 or (c >= K and int(persons.get((i, j), 0)) >= K)
          for (i, j), c in counts.items()}
    guarded = _guard(counts, ok)
    out["spearman_arousal_valence"] = _safe_round(both["arousal"].corr(both["valence"], method="spearman"))
    out["counts_arousal_by_valence"] = [
        [None if guarded[(i, j)] == "suppressed" else guarded[(i, j)] for j in range(10)]
        for i in range(10)]
    out["arousal_edges"] = [round(float(e), 2) for e in ea]
    out["valence_edges"] = [round(float(e), 2) for e in ev]
    return out


def _var_share(person_means: pd.Series, values: pd.Series):
    """Variance of the person means over the pooled variance (a one-way ICC-like share)."""
    if len(person_means) < K or len(values) < K:
        return _suppressed()
    total = float(np.var(values.to_numpy(dtype=float)))
    if not total > 0:
        return _suppressed()
    return _safe_round(np.var(person_means.to_numpy(dtype=float)) / total)


def _per_person(df: pd.DataFrame) -> dict:
    """Spread across the persons with at least K events; the rest are counted, not described."""
    sizes = df.groupby("person").size()
    used = df[df["person"].isin(sizes.index[sizes >= K])]
    grouped = used.groupby("person")
    out = {"n_persons_used": int((sizes >= K).sum()), "n_persons_excluded": int((sizes < K).sum())}
    for f in ("arousal", "valence"):
        out[f"{f}_person_median"] = _summary(grouped[f].median().dropna().to_numpy())
        out[f"{f}_person_std"] = _summary(grouped[f].std().dropna().to_numpy())
        out[f"{f}_between_person_var_share"] = _var_share(grouped[f].mean().dropna(), used[f].dropna())
    return out


def _participant_consistency(df: pd.DataFrame) -> dict:
    known = df.dropna(subset=["participant"])
    per_person = known.groupby("person")["participant"].nunique()
    per_participant = known.groupby("participant")["person"].nunique()
    return {
        "n_participant_values": int(known["participant"].nunique()),
        "frac_persons_with_one_participant": _ratio(int((per_person == 1).sum()),
                                                    int(df["person"].nunique())),
        "frac_participants_with_one_person": _ratio(int((per_participant == 1).sum()),
                                                    len(per_participant)),
    }


def _guard(counts: dict, ok: dict) -> dict:
    """Counts shown where ok, 'suppressed' elsewhere. When any count is suppressed, the next-smallest
    shown count is suppressed too: the total is known, so a single hidden count would otherwise be
    the total minus the shown ones."""
    out = {k: (int(c) if ok[k] else "suppressed") for k, c in counts.items()}
    if not all(ok.values()):
        shown = [k for k in counts if ok[k] and counts[k] > 0]
        if shown:
            out[min(shown, key=lambda k: counts[k])] = "suppressed"
    return out


def _error_counts(errors: Counter) -> dict:
    """Per exception class, or only the total when any class is below K."""
    if all(c >= K for c in errors.values()):
        return dict(errors)
    total = sum(errors.values())
    return {"total": total if total >= K else "suppressed"}


def _type_counts(col: pd.Series) -> dict:
    """Raw JSON types of one field: int, float, str, bool, none, other."""
    vc = col.value_counts()
    counts = {c: int(vc.get(c, 0)) for c in _TYPE_CLASSES}
    return _guard(counts, {c: n == 0 or n >= K for c, n in counts.items()})


def _bucket_counts(keys: pd.Series, person: pd.Series, domain) -> dict:
    """Rows per bucket (hour or weekday), shown with >= K rows and >= K persons."""
    rows = keys.value_counts()
    codes = pd.factorize(person.to_numpy())[0]
    persons = pd.DataFrame({"k": keys.to_numpy(), "p": codes}).groupby("k")["p"].nunique()
    counts = {d: int(rows.get(d, 0)) for d in domain}
    ok = {d: c == 0 or (c >= K and int(persons.get(d, 0)) >= K) for d, c in counts.items()}
    return {str(d): c for d, c in _guard(counts, ok).items()}


def _categories(col: pd.Series, person: pd.Series, top: int = 30) -> dict:
    """Values shown with >= K rows and >= K persons (top 30). A hidden value is never named.

    Its rows fold into one aggregate, shown only with >= K rows from >= K persons. When that
    aggregate is suppressed, the next-smallest shown value is suppressed too (see _guard).
    """
    keep = col.notna().to_numpy()
    vals = col.to_numpy()[keep]
    codes = pd.factorize(person.to_numpy()[keep])[0]
    n_unique = int(pd.Series(vals).nunique())
    if n_unique > 50:
        return {"n_unique": n_unique}
    rows = pd.Series(vals).value_counts()
    persons = pd.DataFrame({"v": vals, "p": codes}).groupby("v")["p"].nunique()
    ok = {k: bool(c >= K and persons[k] >= K) for k, c in rows.items()}
    shown = [k for k in rows.index if ok[k]]
    hidden = [k for k in rows.index if not ok[k]]
    counts = {str(k): int(rows[k]) for k in shown[:top]}
    out = {"n_unique": n_unique, "counts": counts, "n_common_not_shown": max(len(shown) - top, 0)}
    if not hidden:
        return {**out, "n_rare_categories": 0, "rows_in_rare": 0}
    hidden_rows = pd.Series(vals).isin(hidden).to_numpy()
    if int(hidden_rows.sum()) >= K and len(np.unique(codes[hidden_rows])) >= K:
        return {**out, "n_rare_categories": len(hidden), "rows_in_rare": int(hidden_rows.sum())}
    out.update(n_unique="suppressed", n_rare_categories="suppressed", rows_in_rare="suppressed")
    if counts:
        counts[min(counts, key=counts.get)] = "suppressed"
    return out


def _mean_if_enough(df: pd.DataFrame, category: str, axis: str):
    """Mean of one axis within a category: >= K non-missing rows from >= K persons."""
    sub = df.loc[(df["intense"] == category) & df[axis].notna(), [axis, "person"]]
    if len(sub) >= K and sub["person"].nunique() >= K:
        return _safe_round(sub[axis].mean())
    return _suppressed()


def _categories_block(df: pd.DataFrame) -> dict:
    out = {name: _categories(df[col], df["person"]) for name, col in _CATEGORY_FIELDS}
    emotion = out["intenseEmotion"]
    if "counts" in emotion:
        shown = [c for c, n in emotion["counts"].items() if n != "suppressed"]
        in_shown = df["intense"].isin(shown).to_numpy()
        codes = pd.factorize(df["person"])[0]
        # Rows with a value outside the shown categories must be none, or >= K rows from >= K
        # persons; otherwise the residual of the total against the shown means reveals them (L3).
        leftover_ok = True
        for axis in ("arousal", "valence"):
            left = df[axis].notna().to_numpy() & ~in_shown
            if left.any() and not (int(left.sum()) >= K and len(np.unique(codes[left])) >= K):
                leftover_ok = False
        if leftover_ok:
            emotion["mean_by_category"] = {
                c: {"arousal_mean": _mean_if_enough(df, c, "arousal"),
                    "valence_mean": _mean_if_enough(df, c, "valence")}
                for c in shown}
    return out


def _timing(df: pd.DataFrame, units: dict) -> dict:
    """Parsing, types and epoch units of the timestamps; deltas in seconds; hour and weekday of the
    emotion (naive values as stored, offsets converted to UTC); span of the emotion times."""
    n = len(df)
    out = {"parse_ok_frac": {}, "tz_aware_frac": {}, "epoch_unit": dict(units), "types": {}}
    for f in _TS_FIELDS:
        given = df[f"ts_{f}"].notna()
        out["parse_ok_frac"][f] = _ratio(int(df[f"t_{f}"].notna().sum()), n)
        out["tz_aware_frac"][f] = _ratio(int((df[f"tz_{f}"] & given).sum()), int(given.sum()))
        out["types"][f] = _type_counts(df[f"tstype_{f}"])

    def delta(a: str, b: str) -> dict:
        return _summary((df[f"t_{a}"] - df[f"t_{b}"]).dt.total_seconds().dropna().to_numpy())

    out["delta_s"] = {"created_minus_emotion": delta("created", "emotion"),
                      "started_minus_emotion": delta("started", "emotion"),
                      "filled_minus_emotion": delta("filled", "emotion"),
                      "filled_minus_started": delta("filled", "started")}
    emotion = df.loc[df["t_emotion"].notna()]
    t = emotion["t_emotion"]
    out["emotion_hour_counts"] = _bucket_counts(t.dt.hour, emotion["person"], range(24))
    out["emotion_weekday_counts"] = _bucket_counts(t.dt.day_of_week, emotion["person"], range(7))
    if len(t) >= K and emotion["person"].nunique() >= K:
        secs = (t - t.min()).dt.total_seconds().to_numpy()
        out["span_days_p01_p99"] = int((np.percentile(secs, 99) - np.percentile(secs, 1)) // 86400)
    else:
        out["span_days_p01_p99"] = _suppressed()
    return out


def _window_offsets(df: pd.DataFrame, n_sample: int, seed: int) -> dict:
    """Window bounds against the emotion, started and filled timestamps, for a seeded sample of
    events with a real pkl. Only summaries leave this function. WARNING: pickle.load."""
    candidates = df[df["pkl_path"].notna()].sort_values("pkl_path").index.tolist()
    picked = random.Random(seed).sample(candidates, min(n_sample, len(candidates)))
    offsets = {key: [] for key in _OFFSET_KEYS}
    durations, errors, n_used = [], Counter(), 0
    for k, i in enumerate(picked, 1):
        if k % _PROGRESS_PKL == 0:
            print(f"label_report: {k}/{len(picked)} pkl", flush=True)
        try:
            with open(df.at[i, "pkl_path"], "rb") as f:
                first, last = _window_bounds(pickle.load(f))
        except Exception as e:  # only the exception class name is kept
            errors[type(e).__name__] += 1
            continue
        n_used += 1
        durations.append((last - first).total_seconds())
        for anchor in ("emotion", "started", "filled"):
            t = df.at[i, f"t_{anchor}"]
            if pd.isna(t):
                continue
            for edge, bound in (("start", first), ("end", last)):
                offsets[f"{edge}_minus_{anchor}_s"].append((bound - t).total_seconds())
    end = np.asarray(offsets["end_minus_emotion_s"], dtype=float)
    wrapped = ((end + 1800) % 3600) - 1800  # signed: a whole-hour shift reads as about 0
    out = {"n_candidates": len(candidates), "n_sampled": len(picked), "n_used": n_used,
           "n_errors": _error_counts(errors)}
    out.update({key: _summary(vals) for key, vals in offsets.items()})
    out["window_duration_s"] = _summary(durations)
    out["median_offset_mod_3600_s"] = _safe_round(np.median(wrapped)) if len(wrapped) >= K else _suppressed()
    return out


def label_report(root, n_offset_sample: int = 300, seed: int = 42,
                 small_pkl_bytes: int = 1024) -> dict:
    """Aggregates of the self-report labels under root (layout root/<group>/<person>/<event>/).

    An event is a folder exactly three levels below root (root/<group>/<person>/<event>) with
    exactly one *.json. Rows are the events whose JSON parsed; the failures are counted by
    exception class. Missing keys become NaN. Groups are reported as group_1..group_n.
    window_offset reads a sample of data.pkl files of at least small_pkl_bytes. Progress: one
    count-only line per _PROGRESS_JSON JSON files and per _PROGRESS_PKL pickles, nothing else.
    WARNING: pickle.load can execute code, so use it on trusted data only. Nothing per event,
    no IDs, no free text, no folder names and no absolute times is returned.
    """
    events, outside = _scan(root)
    rows, errors = [], Counter()
    for k, (dirpath, json_name, has_pkl) in enumerate(events, 1):
        if k % _PROGRESS_JSON == 0:
            print(f"label_report: {k}/{len(events)} json", flush=True)
        try:
            obj = _load_json(os.path.join(dirpath, json_name))
            if not isinstance(obj, dict):
                raise TypeError("top-level JSON value is not an object")
        except Exception as e:  # only the exception class name is kept
            errors[type(e).__name__] += 1
            continue
        pkl = os.path.join(dirpath, "data.pkl")
        big = has_pkl and os.path.getsize(pkl) >= small_pkl_bytes
        rows.append(_label_row(obj, dirpath, pkl if big else None))
    df, units = _label_frame(rows)

    events_per_group, persons_per_group = {}, {}
    rows_ok, persons_ok = {}, {}
    for k, group in enumerate(sorted(df["group"].unique()), 1):
        sub = df[df["group"] == group]
        n_persons = int(sub["person"].nunique())
        events_per_group[f"group_{k}"] = len(sub)
        rows_ok[f"group_{k}"] = len(sub) >= K and n_persons >= K
        persons_per_group[f"group_{k}"] = n_persons
        persons_ok[f"group_{k}"] = n_persons >= K
    n_bmo = int(df["bmo_present"].sum())
    return {
        "counts": {
            "n_events": len(df),
            "n_json_outside_event_level": _count(outside),
            "n_parse_errors": _error_counts(errors),
            "n_persons": int(df["person"].nunique()),
            "n_groups": int(df["group"].nunique()),
            "events_per_group": _guard(events_per_group, rows_ok),
            "persons_per_group": _guard(persons_per_group, persons_ok),
        },
        "participant_consistency": _participant_consistency(df),
        "arousal": {**_value_block(df["arousal"], df["person"], bool(df["arousal_float"].any())),
                    "types": _type_counts(df["arousal_type"])},
        "valence": {**_value_block(df["valence"], df["person"], bool(df["valence_float"].any())),
                    "types": _type_counts(df["valence_type"])},
        "joint": _joint(df),
        "per_person": _per_person(df),
        "categories": _categories_block(df),
        "comments": {"empty_or_missing_frac": _ratio(int(df["comment_empty"].sum()), len(df))},
        "binary_model_output": {
            "present_frac": _ratio(n_bmo, len(df)),
            "high_arousal_probability_frac_among_present": _ratio(
                int(df.loc[df["bmo_present"], "bmo_high"].sum()), n_bmo),
        },
        "timing": _timing(df, units),
        "window_offset": _window_offsets(df, n_offset_sample, seed),
    }


# ---------------------------------------------------------------------------
# 9. Display helpers for reports
# ---------------------------------------------------------------------------
# These helpers only reshape and plot what label_report returned. They read no data and no files. A
# suppressed entry shows as SUPPRESSED_TEXT, a missing one as NaN (or as a gap in a plot), and nothing
# is filled in.
SUPPRESSED_TEXT = f"suppressed (<{K})"
_TIMING_FIELDS = ("emotion", "created", "started", "filled")
_DELTAS = (("created - emotion (s)", "created_minus_emotion"),
           ("started - emotion (s)", "started_minus_emotion"),
           ("filled - emotion (s)", "filled_minus_emotion"),
           ("filled - started (s)", "filled_minus_started"))


def _is_suppressed(obj) -> bool:
    """True for a suppressed summary, {"suppressed": "fewer than 10 values"}."""
    return isinstance(obj, dict) and set(obj) == {"suppressed"} and isinstance(obj["suppressed"], str)


def _finite(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and bool(np.isfinite(x))


def _cell(v):
    """A report value as a table cell: a suppressed marker becomes the text, None becomes NaN."""
    if _is_suppressed(v) or (isinstance(v, str) and v == "suppressed"):
        return SUPPRESSED_TEXT
    return np.nan if v is None else v


def _get(obj, *keys):
    """obj[k1][k2]... as a cell: NaN when a level is missing, the text when a level is suppressed."""
    for k in keys:
        if _is_suppressed(obj):
            return SUPPRESSED_TEXT
        if not isinstance(obj, dict):
            return np.nan
        obj = obj.get(k)
    return _cell(obj)


def _pairs(obj) -> list:
    """(key, value) pairs of a mapping; nothing for a missing or a suppressed one."""
    return [] if not isinstance(obj, dict) or _is_suppressed(obj) else list(obj.items())


def _bin_labels(edges, n: int) -> list:
    """'a–b' labels of n bins from their edges, or bin numbers when the edges are missing."""
    if isinstance(edges, list) and len(edges) == n + 1 and all(_finite(e) for e in edges):
        return [f"{edges[i]:g}–{edges[i + 1]:g}" for i in range(n)]
    return [f"bin {i}" for i in range(n)]


def _frame(rows: dict, index_name: str, columns: tuple) -> pd.DataFrame:
    """A DataFrame from {label: tuple of cells}, one row per label."""
    return pd.DataFrame([list(v) for v in rows.values()], index=pd.Index(list(rows), name=index_name),
                        columns=list(columns))


def _summary_cells(rep: dict, *path) -> tuple:
    """(median, p05, p95) of the summary at path, each one a cell."""
    return tuple(_get(rep, *path, q) for q in ("median", "p05", "p95"))


def _error_rows(prefix: str, errors) -> dict:
    """One row per exception class, or one total row when the report gives only the total."""
    if isinstance(errors, dict) and errors and not _is_suppressed(errors):
        return {f"{prefix} ({name})": _cell(n) for name, n in errors.items()}
    return {prefix: 0 if errors == {} else _cell(errors)}


def _types_text(types) -> str:
    """The raw JSON types of one label, as 'int 135, float 0, ...'."""
    pairs = _pairs(types)
    return ", ".join(f"{k} {_cell(v)}" for k, v in pairs) if pairs else np.nan


def _counts_table(rep: dict) -> pd.DataFrame:
    """Events, persons and groups, parse errors, JSON files outside the event level, per-group counts."""
    rows = {"events": _get(rep, "counts", "n_events"),
            "persons": _get(rep, "counts", "n_persons"),
            "groups": _get(rep, "counts", "n_groups"),
            "JSON files outside event level": _get(rep, "counts", "n_json_outside_event_level")}
    rows.update(_error_rows("parse errors", _dig(rep, "counts", "n_parse_errors")))
    for name, n in _pairs(_dig(rep, "counts", "events_per_group")):
        rows[f"events in {name}"] = _cell(n)
    for name, n in _pairs(_dig(rep, "counts", "persons_per_group")):
        rows[f"persons in {name}"] = _cell(n)
    rows["persons used for per-person stats"] = _get(rep, "per_person", "n_persons_used")
    rows[f"persons excluded (< {K} events)"] = _get(rep, "per_person", "n_persons_excluded")
    return pd.DataFrame({"value": list(rows.values())}, index=pd.Index(list(rows), name="item"))


def _axis_table(rep: dict) -> pd.DataFrame:
    """One row per label: n, missing share, JSON types, moments, quantiles, shares at 0 and 50."""
    rows = {}
    for axis in ("arousal", "valence"):
        row = {"n": _get(rep, axis, "n"), "missing_frac": _get(rep, axis, "missing_frac"),
               "types": _types_text(_dig(rep, axis, "types"))}
        row.update({k: _get(rep, axis, k) for k in ("mean", "std", *_QUANTILE_NAMES)})
        row["share_eq_0"] = _get(rep, axis, "share_at_scale_midpoint_candidates", "eq_0")
        row["share_eq_50"] = _get(rep, axis, "share_at_scale_midpoint_candidates", "eq_50")
        rows[axis] = row
    return pd.DataFrame.from_dict(rows, orient="index")


def _histogram_table(rep: dict, axis: str) -> pd.DataFrame:
    """Exact count per value, or count per bin 'a–b', as label_report gives them."""
    hist = _dig(rep, axis, "histogram")
    counts = _pairs(_dig(hist, "counts"))
    if not counts:
        return pd.DataFrame({"count": [SUPPRESSED_TEXT if _is_suppressed(hist) else np.nan]},
                            index=pd.Index(["all"], name="bin"))
    if _dig(hist, "mode") == "values":
        labels, name = [str(k) for k, _ in counts], "value"
    else:
        labels, name = [str(k).replace("..", "–") for k, _ in counts], "bin"
    return pd.DataFrame({"count": [_cell(v) for _, v in counts]}, index=pd.Index(labels, name=name))


def _joint_table(rep: dict) -> pd.DataFrame:
    """The 10 x 10 count grid. Rows are arousal bins from high to low, columns are valence bins."""
    grid = _dig(rep, "joint", "counts_arousal_by_valence")
    if not isinstance(grid, list) or not grid:
        return pd.DataFrame({"count": [SUPPRESSED_TEXT if _is_suppressed(grid) else np.nan]},
                            index=pd.Index(["all"], name="arousal"))
    rows = [[_cell(v) for v in row] for row in grid][::-1]
    arousal = _bin_labels(_dig(rep, "joint", "arousal_edges"), len(grid))[::-1]
    valence = _bin_labels(_dig(rep, "joint", "valence_edges"), len(grid[0]))
    return pd.DataFrame(rows, index=pd.Index(arousal, name="arousal"),
                        columns=pd.Index(valence, name="valence"))


def _per_person_table(rep: dict) -> pd.DataFrame:
    """Per label: median, p05 and p95 of the person medians and of the person spreads, and the
    between-person variance share."""
    rows = {}
    for axis in ("arousal", "valence"):
        row = {f"{stat}_{q}": _get(rep, "per_person", f"{axis}_{stat}", q)
               for stat in ("person_median", "person_std") for q in ("p05", "median", "p95")}
        row["between_person_var_share"] = _get(rep, "per_person", f"{axis}_between_person_var_share")
        rows[axis] = row
    return pd.DataFrame.from_dict(rows, orient="index")


def _category_rows(block) -> dict:
    """Count per value of one categorical field. Above 50 values only the number of values is reported."""
    counts = _dig(block, "counts")
    if not isinstance(counts, dict):
        return {"(n_unique)": _get(block, "n_unique")}
    return {str(c): _cell(n) for c, n in counts.items()}


def _intense_table(rep: dict) -> pd.DataFrame:
    """intenseEmotion: count per category, plus mean arousal and valence where the report has them."""
    block = _dig(rep, "categories", "intenseEmotion")
    rows = _category_rows(block)
    df = pd.DataFrame({"count": list(rows.values())}, index=pd.Index(list(rows), name="intenseEmotion"))
    means = _dig(block, "mean_by_category")
    if isinstance(means, dict):
        for col in ("arousal_mean", "valence_mean"):
            df[col] = [_get(means, c, col) for c in rows]
    return df


def _fields_table(rep: dict) -> pd.DataFrame:
    """status, type, source and version: the count per value, one block per field."""
    rows = [(field, value, count) for field in ("status", "type", "source", "version")
            for value, count in _category_rows(_dig(rep, "categories", field)).items()]
    return pd.DataFrame(rows, columns=["field", "value", "count"]).set_index(["field", "value"])


def _timing_table(rep: dict) -> pd.DataFrame:
    """Parse and timezone fractions, deltas in seconds, and the span of the emotion times. The value
    column is the fraction, or the median of a delta; p05 and p95 are filled for the deltas only."""
    rows = {}
    for f in _TIMING_FIELDS:
        rows[f"parse_ok_frac {f}"] = (_get(rep, "timing", "parse_ok_frac", f), np.nan, np.nan)
    for f in _TIMING_FIELDS:
        rows[f"tz_aware_frac {f}"] = (_get(rep, "timing", "tz_aware_frac", f), np.nan, np.nan)
    for label, key in _DELTAS:
        rows[label] = _summary_cells(rep, "timing", "delta_s", key)
    rows["span_days_p01_p99"] = (_get(rep, "timing", "span_days_p01_p99"), np.nan, np.nan)
    return _frame(rows, "item", ("value", "p05", "p95"))


def _window_table(rep: dict) -> pd.DataFrame:
    """Sample size and errors, the window bounds against the emotion, started and filled times, and the
    window length. The value column is the median in seconds for the summaries."""
    rows = {"n_used": (_get(rep, "window_offset", "n_used"), np.nan, np.nan)}
    errors = _error_rows("errors", _dig(rep, "window_offset", "n_errors"))
    rows.update({label: (cell, np.nan, np.nan) for label, cell in errors.items()})
    for anchor in ("emotion", "started", "filled"):
        for edge in ("start", "end"):
            rows[f"{edge} - {anchor} (s)"] = _summary_cells(rep, "window_offset", f"{edge}_minus_{anchor}_s")
    rows["window duration (s)"] = _summary_cells(rep, "window_offset", "window_duration_s")
    return _frame(rows, "item", ("value", "p05", "p95"))


def label_report_tables(rep: dict) -> dict[str, pd.DataFrame]:
    """The label_report dict as readable tables, in report order. Suppressed values read
    'suppressed (<10)' and missing ones read NaN. Only what the report already holds is shown."""
    return {
        "Counts": _counts_table(rep),
        "Arousal and valence": _axis_table(rep),
        "Arousal histogram": _histogram_table(rep, "arousal"),
        "Valence histogram": _histogram_table(rep, "valence"),
        "Joint valence × arousal": _joint_table(rep),
        "Per person": _per_person_table(rep),
        "intenseEmotion": _intense_table(rep),
        "status/type/source/version": _fields_table(rep),
        "Timing": _timing_table(rep),
        "Window offset": _window_table(rep),
    }


def _plot_histogram(rep: dict, axis: str, title: str):
    """Bar chart of one label's histogram. None when every count is suppressed."""
    import matplotlib.pyplot as plt

    hist = _dig(rep, axis, "histogram")
    items = [(str(k), v) for k, v in _pairs(_dig(hist, "counts")) if _finite(v)]
    if not items:
        return None
    by_value = _dig(hist, "mode") == "values"
    labels = [k if by_value else k.replace("..", "–") for k, _ in items]
    fig, ax = plt.subplots()
    x = np.arange(len(items))
    ax.bar(x, [v for _, v in items], width=0.9)
    step = max(1, len(items) // 20)
    ax.set_xticks(x[::step])
    ax.set_xticklabels(labels[::step], rotation=45, ha="right")
    ax.set_xlabel("value" if by_value else "bin")
    ax.set_ylabel("rows (events)")
    ax.set_title(f"{title}\nbars with >= {K} rows and >= {K} people")
    fig.tight_layout()
    return fig


def _plot_joint(rep: dict):
    """Heatmap of the arousal x valence grid on a log scale: hidden cells grey, zero cells white.
    None when every cell is hidden."""
    import matplotlib
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm

    grid = _dig(rep, "joint", "counts_arousal_by_valence")
    if not isinstance(grid, list) or not any(_finite(v) for row in grid for v in row):
        return None
    values = np.array([[v if _finite(v) else np.nan for v in row] for row in grid], dtype=float)
    shown = values[np.isfinite(values)]
    vmin = max(1.0, float(shown.min()))  # from the smallest shown count, at least 1
    vmax = max(float(shown.max()), vmin + 1.0)
    plot = np.where(values == 0, vmin / 2, values)  # zeros sit below vmin: drawn in the 'under' colour
    n_rows, n_cols = plot.shape
    cmap = matplotlib.colormaps["viridis"].with_extremes(bad="lightgrey", under="white")
    fig, ax = plt.subplots()
    im = ax.imshow(np.ma.masked_invalid(plot), origin="lower", aspect="auto", cmap=cmap,
                   norm=LogNorm(vmin=vmin, vmax=vmax))
    fig.colorbar(im, ax=ax, label="rows (events, log scale)", extend="min")
    ax.set_xticks(range(n_cols))
    ax.set_xticklabels(_bin_labels(_dig(rep, "joint", "valence_edges"), n_cols), rotation=45, ha="right")
    ax.set_yticks(range(n_rows))
    ax.set_yticklabels(_bin_labels(_dig(rep, "joint", "arousal_edges"), n_rows))
    ax.set_xlabel("valence")
    ax.set_ylabel("arousal")
    ax.set_title(f"Joint valence × arousal\ncells < {K} rows or < {K} people hidden (grey), zero cells white")
    fig.tight_layout()
    return fig


def _plot_window(rep: dict):
    """Window start and end against the emotion time: bar p05 to p95, tick at the median."""
    import matplotlib.pyplot as plt

    bars = []
    for label, key in (("window start", "start_minus_emotion_s"), ("window end", "end_minus_emotion_s")):
        s = _dig(rep, "window_offset", key)
        if isinstance(s, dict) and all(_finite(s.get(q)) for q in ("p05", "median", "p95")):
            bars.append((label, s))
    if not bars:
        return None
    fig, ax = plt.subplots()
    for y, (_, s) in enumerate(bars):
        ax.barh(y, s["p95"] - s["p05"], left=s["p05"], height=0.4, alpha=0.5)
        ax.vlines(s["median"], y - 0.2, y + 0.2, colors="black")
    ax.axvline(0, color="red", linestyle="--", label="emotionTimestamp (self-report)")
    ax.set_yticks(range(len(bars)))
    ax.set_yticklabels([label for label, _ in bars])
    ax.set_xlabel("seconds relative to emotionTimestamp (0 = self-report)")
    ax.set_title("Sensor window vs. self-report time\nbar: p05 to p95, tick: median")
    ax.legend(loc="best")
    fig.tight_layout()
    return fig


def plot_label_report(rep: dict) -> list:
    """Figures for label_report: the two histograms, the joint grid and the window offsets. A figure
    whose data is fully suppressed is left out, so the list holds only the figures that were drawn."""
    figs = [_plot_histogram(rep, "arousal", "Arousal histogram"),
            _plot_histogram(rep, "valence", "Valence histogram"),
            _plot_joint(rep),
            _plot_window(rep)]
    return [f for f in figs if f is not None]

# ---------------------------------------------------------------------------
# 10. Feature extraction (step 3): one row per event, written as parquet
# ---------------------------------------------------------------------------
# An event is a folder exactly three levels below root, with exactly one *.json and a data.pkl of at
# least small_pkl_bytes. event_idx is the position of the event in the sorted list. A part holds the
# features and arousal and valence only; make_labels adds the labels at load time. A chunk is recorded
# in the manifest when no event failed on I/O and at most 5% failed. Otherwise its part is deleted and
# the chunk is redone on the next run. Only counts are returned or printed. Never written: hashes,
# participant strings, comments, session names, binaryModelOutput, folder names. The participant is
# read in memory only, to link folders (group_id).
NON_FEATURES = ["event_idx", "folder_key", "group_id", "i_group", "emotion_ts", "hour", "weekday",
                "arousal", "valence", "intense_emotion", "source", "in_middle", "label_high"]
_ROW_COLUMNS = ("event_idx", "folder_key", "group_id", "i_group", "emotion_ts", "hour", "weekday",
                "arousal", "valence", "intense_emotion", "source")
_INT_COLUMNS = ("event_idx", "folder_key", "group_id", "i_group", "hour", "weekday")
_MANIFEST = "manifest.json"
_PRE_ONLY = re.compile(r"_(pre|early)(_s)?$")
_CHUNK_ERROR_SHARE = 0.05
_WORKER_CRASHED = "WorkerCrashed"


def make_labels(df: pd.DataFrame, centre: float = 50, cut_lo: float = 40, cut_hi: float = 60,
                drop_equal: bool = True) -> pd.DataFrame:
    """A copy of df with the labels made from arousal and valence (at load time, not stored).

    in_middle: arousal and valence both in [cut_lo, cut_hi] (the square cut of CLAUDE.md).
    label_high: 1 when arousal > centre, 0 when arousal < centre. Arousal equal to centre is NaN
    (neither class) with drop_equal, and 0 without it. A missing arousal gives NaN.
    """
    out = df.copy()
    a = out["arousal"].astype(float)
    v = out["valence"].astype(float)
    out["in_middle"] = (a.between(cut_lo, cut_hi) & v.between(cut_lo, cut_hi)).astype(bool)
    label = np.full(len(out), np.nan)
    label[(a > centre).to_numpy()] = 1.0
    label[(a < centre).to_numpy()] = 0.0
    if not drop_equal:
        label[(a == centre).to_numpy()] = 0.0
    out["label_high"] = label
    return out


def feature_sets(columns) -> dict:
    """{"all": ..., "pre_only": ...} from column names. NON_FEATURES are left out of both.

    pre_only keeps the pre-segment columns (*_pre, *_early, cov_<s>_pre, gapmax_<s>_pre_s,
    light_mean_pre, ...). Window-level columns (missing_*, err_*, *_missing, the zero, nan and valid
    shares, ped_state_nonzero_frac, motion_pre_minus_post) are left out of pre_only, because they use
    samples after the pre segment. The post segment overlaps the notification / watch interaction and,
    for ML_MODEL events, the old model's trigger: post features measure the response, not only the
    emotion. Both sets are therefore reported side by side.
    """
    cols = [c for c in columns if c not in NON_FEATURES]
    return {"all": cols, "pre_only": [c for c in cols if _PRE_ONLY.search(c)]}


def _participant(json_path) -> str | None:
    """The participant value of one event JSON. None when the JSON does not parse. An I/O error
    propagates, so a failed pre-pass never gives wrong group ids."""
    try:
        obj = _load_json(json_path)
    except OSError:
        raise
    except Exception:  # unparseable JSON: no link; the worker counts the event if it is used
        return None
    return _text(obj.get("participant")) if isinstance(obj, dict) else None


def _group_ids(events: list, folder_key: dict) -> dict[int, int]:
    """group_id per person folder: connected components of folder and participant links.

    Union-find over folders and participant values. Every event JSON adds a link, also the events
    that are not used, so a participant shared by two folders always joins them. Components are
    numbered from 1 in folder order.
    """
    parent: dict = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for dirpath, json_name, _ in events:
        folder = find(("folder", folder_key[os.path.dirname(dirpath)]))
        participant = _participant(os.path.join(dirpath, json_name))
        if participant is not None:
            parent[folder] = find(("participant", participant))
    ids: dict = {}
    groups = {}
    for folder in sorted(folder_key.values()):
        root = find(("folder", folder))
        if root not in ids:
            ids[root] = len(ids) + 1
        groups[folder] = ids[root]
    return groups


def _float(v) -> float:
    return np.nan if v is None else float(v)


def _event_row(job) -> tuple[dict | None, str | None]:
    """One event as (row, None), or (None, exception class name). Top level, so workers can run it.

    The row holds arousal and valence (the labels come later, in make_labels) and the window features.
    """
    idx, json_path, pkl_path, folder, group, i_group = job
    try:
        obj = _load_json(json_path)
        if not isinstance(obj, dict):
            raise TypeError("top-level JSON value is not an object")
        emotion_ts = _parse_one(obj.get("emotionTimestamp"))[0]
        if pd.isna(emotion_ts):
            raise ValueError("emotionTimestamp missing or unreadable")
        arousal = _float(_num(_dig(obj, "response", "arousal")))
        valence = _float(_num(_dig(obj, "response", "valence")))
        with open(pkl_path, "rb") as f:
            window = pickle.load(f)
        features = sf.window_features(window, emotion_ts)
        del window
    except Exception as e:  # only the exception class name leaves the worker
        return None, type(e).__name__
    row = {"event_idx": idx, "folder_key": folder, "group_id": group, "i_group": i_group,
           "emotion_ts": emotion_ts, "hour": emotion_ts.hour, "weekday": emotion_ts.day_of_week,
           "arousal": arousal, "valence": valence,
           "intense_emotion": _text(_dig(obj, "response", "intenseEmotion")),
           "source": _text(obj.get("source"))}
    row.update(features)
    return row, None


def _window_names() -> list:
    """The feature names that every complete window has (no HRM or pressure names: they follow the
    columns)."""
    return list(sf.window_features(None, None))


def _rows_frame(rows: list, names: list | None = None) -> pd.DataFrame:
    """Rows as one typed frame: features are float, labels and IDs have fixed types."""
    if names is None:
        names = list(dict.fromkeys(k for r in rows for k in r if k not in _ROW_COLUMNS))
    df = pd.DataFrame(rows, columns=[*_ROW_COLUMNS, *names])
    df["emotion_ts"] = pd.to_datetime(df["emotion_ts"]).astype("datetime64[ns]")
    floats = ["arousal", "valence", *names]
    df[floats] = df[floats].astype("float64")
    df[list(_INT_COLUMNS)] = df[list(_INT_COLUMNS)].astype("int64")
    df[["intense_emotion", "source"]] = df[["intense_emotion", "source"]].astype("str")
    return df


_CODE_FUNCTIONS = (_event_row, _rows_frame, _participant, _group_ids, _float, _parse_one, _num,
                   _text, _dig, _load_json)


def _code_hash() -> str:
    """Hash of the source that decides what a part holds: sensor_features and the row functions.
    Stored in the manifest, so a code edit invalidates the parts of an earlier run."""
    text = inspect.getsource(sf) + "".join(inspect.getsource(f) for f in _CODE_FUNCTIONS)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _load_manifest(parts_dir: Path, chunk_size: int, n_candidates: int, code: str) -> dict:
    """The manifest of an earlier run, when it had the same chunking, events, features and code."""
    fresh = {"chunk_size": chunk_size, "n_candidates": n_candidates,
             "feature_version": sf.FEATURE_VERSION, "code_hash": code, "chunks": {}}
    path = parts_dir / _MANIFEST
    if not path.exists():
        return fresh
    try:
        old = json.loads(path.read_text())
    except ValueError:
        return fresh
    if all(old.get(k) == fresh[k] for k in ("chunk_size", "n_candidates", "feature_version", "code_hash")):
        return {**fresh, "chunks": old.get("chunks", {})}
    return fresh


def _save_manifest(parts_dir: Path, manifest: dict) -> None:
    tmp = parts_dir / f"{_MANIFEST}.tmp"
    tmp.write_text(json.dumps(manifest, indent=2))
    os.replace(tmp, parts_dir / _MANIFEST)


def _reusable(entry: dict | None, start: int, end: int, parts_dir: Path) -> bool:
    """A recorded chunk with the same event range, whose part file is still there."""
    if not entry or entry.get("start") != start or entry.get("end") != end:
        return False
    return entry.get("part") is None or (parts_dir / entry["part"]).exists()


def _is_io_error(name: str) -> bool:
    """True for OSError and its subclasses (FileNotFoundError, PermissionError, ...), by class name."""
    cls = getattr(builtins, name, None)
    return isinstance(cls, type) and issubclass(cls, OSError)


def _chunk_ok(errors: Counter, size: int) -> bool:
    """A chunk is recorded when no event failed on I/O and at most 5% of its events failed."""
    if any(_is_io_error(name) for name in errors):
        return False
    return sum(errors.values()) <= _CHUNK_ERROR_SHARE * size


def _init_worker(paths: list) -> None:
    """Workers take the parent's import path, so safe_ml and sensor_features import in them."""
    sys.path[:0] = [p for p in paths if p not in sys.path]


def _new_pool(n_workers: int) -> ProcessPoolExecutor:
    """A forkserver pool, so no process with threads (Jupyter, numpy) is forked."""
    return ProcessPoolExecutor(n_workers, mp_context=multiprocessing.get_context("forkserver"),
                               initializer=_init_worker, initargs=(list(sys.path),))


def _redo_serially(jobs: list) -> list:
    """The jobs one at a time, each in its own worker. The event that ends a worker is counted as one
    WorkerCrashed error; the others still complete."""
    results, pool = [], None
    try:
        for job in jobs:
            if pool is None:
                pool = _new_pool(1)
            try:
                results.append(pool.submit(_event_row, job).result())
            except BrokenProcessPool:
                results.append((None, _WORKER_CRASHED))
                pool.shutdown(wait=False, cancel_futures=True)
                pool = None
    finally:
        if pool is not None:
            pool.shutdown()
    return results


class _Workers:
    """Runs _event_row for a chunk: in this process (n_jobs == 1) or in a forkserver pool.

    A broken pool (a worker died) is replaced, and the chunk is redone one event at a time (_redo_serially).
    """

    def __init__(self, n_jobs: int):
        self.n_jobs = n_jobs
        self.pool = _new_pool(n_jobs) if n_jobs > 1 else None

    def run(self, jobs: list) -> list:
        if self.pool is None:
            return [_event_row(job) for job in jobs]
        try:
            return list(self.pool.map(_event_row, jobs, chunksize=max(1, len(jobs) // (4 * self.n_jobs))))
        except BrokenProcessPool:
            self.pool.shutdown(wait=False, cancel_futures=True)
            self.pool = _new_pool(self.n_jobs)
            return _redo_serially(jobs)

    def close(self, cancel: bool = False) -> None:
        if self.pool is not None:
            self.pool.shutdown(wait=not cancel, cancel_futures=cancel)
            self.pool = None


def _build_chunk(c: int, start: int, end: int, jobs: list, parts_dir: Path,
                 workers: _Workers) -> tuple[str | None, Counter]:
    """Rows of one chunk written to a part file (None when no row); the failed events counted by class."""
    rows, errors = [], Counter()
    for row, err in workers.run(jobs[start:end]):
        if row is None:
            errors[err] += 1
        else:
            rows.append(row)
    if not rows:
        return None, errors
    part = f"part_{c:05d}.parquet"
    _rows_frame(rows).to_parquet(parts_dir / part, index=False)
    return part, errors


def build_features(root, out_path, n_jobs: int = 4, chunk_size: int = 1000,
                   small_pkl_bytes: int = 1024, limit: int | None = None) -> dict:
    """Feature table with one row per usable event, written as parquet to out_path.

    Each event's data.pkl is loaded once and reduced by sensor_features.window_features; the raw
    window is dropped at once. limit keeps the first N events (a trial run). The output holds the
    recorded chunks only: a chunk with an I/O failure, or with more than 5% failed events, is counted
    in n_chunks_retry_pending and redone by the next run. Progress: one count-only line per chunk.
    Returns counts only.
    """
    started = time.time()
    out_path = Path(out_path)
    parts_dir = out_path.with_name(f"{out_path.stem}_parts")
    events, _ = _scan(root)
    events.sort()
    folders = sorted({os.path.dirname(d) for d, _, _ in events})
    folder_key = {f: i for i, f in enumerate(folders)}  # over every event folder, so runs agree
    i_names = sorted({os.path.basename(os.path.dirname(os.path.dirname(d))) for d, _, _ in events})
    i_group = {name: i for i, name in enumerate(i_names, 1)}
    groups = _group_ids(events, folder_key)
    cands = [(d, j) for d, j, has_pkl in events
             if has_pkl and os.path.getsize(os.path.join(d, "data.pkl")) >= small_pkl_bytes]
    run = cands if limit is None else cands[:limit]
    jobs = []
    for idx, (d, j) in enumerate(run):
        folder = os.path.dirname(d)
        fk = folder_key[folder]
        jobs.append((idx, os.path.join(d, j), os.path.join(d, "data.pkl"), fk, groups[fk],
                     i_group[os.path.basename(os.path.dirname(folder))]))

    parts_dir.mkdir(parents=True, exist_ok=True)
    manifest = _load_manifest(parts_dir, chunk_size, len(cands), _code_hash())
    workers = _Workers(n_jobs)
    recorded: dict[int, dict] = {}
    errors: Counter = Counter()
    pending, done = 0, 0
    try:
        for c, start in enumerate(range(0, len(jobs), chunk_size)):
            end = min(start + chunk_size, len(jobs))
            entry = manifest["chunks"].get(str(c))
            if _reusable(entry, start, end, parts_dir):
                recorded[c] = entry
                errors.update(entry["errors"])
            else:
                part, chunk_errors = _build_chunk(c, start, end, jobs, parts_dir, workers)
                errors.update(chunk_errors)
                if _chunk_ok(chunk_errors, end - start):
                    recorded[c] = {"start": start, "end": end, "part": part, "errors": dict(chunk_errors)}
                    manifest["chunks"][str(c)] = recorded[c]
                else:  # I/O failure or too many bad events: keep nothing, redo on the next run
                    if part is not None:
                        (parts_dir / part).unlink()
                    manifest["chunks"].pop(str(c), None)
                    pending += 1
                _save_manifest(parts_dir, manifest)
            done = end
            print(f"build_features: {end}/{len(jobs)} events, {sum(errors.values())} errors", flush=True)
    except BaseException as exc:
        workers.close(cancel=True)
        if isinstance(exc, KeyboardInterrupt):
            print(f"build_features: interrupted after {done}/{len(jobs)} events, "
                  f"{len(recorded)} chunks kept", flush=True)
        raise
    workers.close()

    used = [e["part"] for e in recorded.values() if e["part"]]
    frames = [pd.read_parquet(parts_dir / p) for p in used]
    df = pd.concat(frames, ignore_index=True) if frames else _rows_frame([], _window_names())
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path, index=False)
    manifest["chunks"] = {str(c): e for c, e in recorded.items()}
    _save_manifest(parts_dir, manifest)
    for stale in parts_dir.glob("part_*.parquet"):
        if stale.name not in used:
            stale.unlink()
    return {"n_candidates": len(cands), "n_processed": len(jobs), "n_written": len(df),
            "n_errors": _error_counts(errors), "n_chunks_recorded": len(recorded),
            "n_chunks_retry_pending": pending, "n_groups": int(df["group_id"].nunique()),
            "n_folders": int(df["folder_key"].nunique()), "out_path": str(out_path),
            "seconds": round(time.time() - started, 1)}


# ---------------------------------------------------------------------------
# 11. Feature quality report (step 3): aggregates over the feature table
# ---------------------------------------------------------------------------
# Reads the parquet from build_features, adds the labels with make_labels, and returns aggregates only:
# counts, quantiles, Spearman correlations and AUCs. No ID, timestamp, single row, min or max. A
# statistic over a feature needs K rows and K persons (a person = a person folder with a value); shares
# by source need K rows and K persons per class; a suppressed value reads {"suppressed": ...}.
_COVERAGE_SENSORS = ("ACC", "GYR", "GRAV", "HRM", "HRM_RAW", "PRESSURE", "LIGHT")
_EXERTION_MOTION = ("motion_active_frac_all", "motion_active_frac_pre")
_TOP_AUC = 30
_TOP_BY_SOURCE = 10


def _enough(ok: pd.Series, person: pd.Series) -> bool:
    """At least K rows and K persons where ok holds."""
    return int(ok.sum()) >= K and person[ok].nunique() >= K


def _quantiles(x: pd.Series, person: pd.Series, qs=(5, 50, 95)) -> dict:
    """p05 / p50 / p95 of the non-missing values; suppressed without K rows and K persons."""
    ok = x.notna()
    if not _enough(ok, person):
        return {f"p{q:02d}": _suppressed() for q in qs}
    v = x[ok].to_numpy(dtype=float)
    return {f"p{q:02d}": _safe_round(np.percentile(v, q)) for q in qs}


def _fraction(x: pd.Series, n: int):
    """Mean of a 0/1 series over n rows; suppressed below K rows."""
    return _safe_round(x.mean()) if n >= K else _suppressed()


def _spearman(x: pd.Series, y: pd.Series, person: pd.Series):
    """Spearman correlation where both are present; None when one of them is constant."""
    ok = x.notna() & y.notna()
    if not _enough(ok, person):
        return _suppressed()
    if x[ok].nunique() < 2 or y[ok].nunique() < 2:
        return None
    return _safe_round(x[ok].corr(y[ok], method="spearman"))


def _auc(x: pd.Series, y: pd.Series, person: pd.Series):
    """ROC AUC of x for the 0/1 label y. Suppressed without K rows and K persons; None when a class is
    missing."""
    from sklearn.metrics import roc_auc_score

    ok = x.notna() & y.notna()
    if not _enough(ok, person):
        return _suppressed()
    labels = y[ok].to_numpy(dtype=float)
    if np.unique(labels).size < 2:
        return None
    return _safe_round(roc_auc_score(labels, x[ok].to_numpy(dtype=float)))


def _counts_block(df: pd.DataFrame, cut: pd.Series) -> dict:
    lab = df["label_high"]
    n_cut = int(cut.sum())
    n_high = int((cut & (lab == 1)).sum())
    out = {"rows": len(df), "n_group_id": int(df["group_id"].nunique()),
           "n_folder_key": int(df["folder_key"].nunique()),
           "label_high_1": _count(int((lab == 1).sum())), "label_high_0": _count(int((lab == 0).sum())),
           "label_high_nan": int(lab.isna().sum()), "rows_in_middle": int(df["in_middle"].sum()),
           "rows_after_cut": _count(n_cut), "after_cut_label_high_1": _count(n_high),
           "after_cut_label_high_0": _count(int((cut & (lab == 0)).sum())),
           "share_label_high_1_after_cut": _ratio(n_high, n_cut)}
    by_source = df.loc[cut, "source"].value_counts()
    persons = df.loc[cut].groupby("source")["folder_key"].nunique()
    counts = {str(k): int(v) for k, v in by_source.items()}
    ok = {str(k): bool(v >= K and persons[k] >= K) for k, v in by_source.items()}
    shown = _guard(counts, ok)
    out["after_cut_rows_by_source"] = shown
    out["after_cut_share_by_source"] = {k: (_suppressed() if isinstance(v, str) else _ratio(v, n_cut))
                                        for k, v in shown.items()}
    return out


def _coverage_block(df: pd.DataFrame, person: pd.Series) -> dict:
    out = {}
    for s in _COVERAGE_SENSORS:
        if f"cov_{s}" not in df.columns:
            continue
        cov = df[f"cov_{s}"]
        out[s] = {"cov": _quantiles(cov, person),
                  "cov_pre": _quantiles(df[f"cov_{s}_pre"], person),
                  "share_cov_below_0_8": _fraction((cov < 0.8).astype(float), len(df)),
                  "share_missing": _fraction(df[f"missing_{s}"], len(df)),
                  "gapmax_s": _quantiles(df[f"gapmax_{s}_s"], person, (50, 95))}
    return out


def _hrm_block(df: pd.DataFrame, person: pd.Series) -> dict:
    out = {}
    for c in df.columns:
        m = re.fullmatch(r"hrm_(.+)_mean_all", c)
        if m and f"hrm_{m.group(1)}_std_all" in df.columns:
            col = m.group(1)
            out[col] = {"mean": _quantiles(df[c], person),
                        "std": _quantiles(df[f"hrm_{col}_std_all"], person),
                        "zero_frac_p50": _quantiles(df[f"hrm_{col}_zero_frac_all"], person, (50,))["p50"],
                        "valid_frac_p50": _quantiles(df[f"hrm_{col}_valid_frac"], person, (50,))["p50"]}
    return out


def _pressure_block(df: pd.DataFrame, person: pd.Series) -> dict:
    out = {}
    for c in df.columns:
        m = re.fullmatch(r"pressure_(.+)_slope_all", c)
        if m and f"pressure_{m.group(1)}_range_all" in df.columns:
            col = m.group(1)
            out[col] = {"slope": _quantiles(df[c], person),
                        "range": _quantiles(df[f"pressure_{col}_range_all"], person),
                        "std": _quantiles(df[f"pressure_{col}_std_all"], person)}
    return out


def _exertion_block(df: pd.DataFrame, cut: pd.Series, person: pd.Series) -> dict:
    """Is motion a shortcut? Spearman of motion with heart rate (PPG and HRM means), and the AUC of
    motion alone for label_high."""
    heart = [c for c in df.columns if c == "ppg_hr_mean_all" or re.fullmatch(r"hrm_.+_mean_all", c)]
    spearman = {m: {h: _spearman(df[m], df[h], person) for h in heart}
                for m in _EXERTION_MOTION if m in df.columns}
    auc = (_auc(df["motion_active_frac_all"][cut], df["label_high"][cut], person[cut])
           if "motion_active_frac_all" in df.columns else _suppressed())
    return {"spearman_motion_vs_heart_rate": spearman, "auc_motion_active_frac_all_label_high": auc}


def _top_auc(features: dict, names: list) -> list:
    """The features with the largest |AUC - 0.5| among names, ties by name."""
    scored = [(abs(features[f]["auc_label_high"] - 0.5), f, features[f]["auc_label_high"])
              for f in names if isinstance(features[f]["auc_label_high"], float)]
    ranked = sorted(scored, key=lambda t: (-t[0], t[1]))[:_TOP_AUC]
    return [{"feature": f, "auc": a} for _, f, a in ranked]


def _auc_by_source(df: pd.DataFrame, feature: str, cut: pd.Series) -> dict:
    """AUC of one feature for label_high within each source class (after the cut)."""
    out = {}
    for cls in sorted(df.loc[cut, "source"].dropna().unique()):
        m = cut & (df["source"] == cls)
        out[str(cls)] = _auc(df[feature][m], df["label_high"][m], df["folder_key"][m])
    return out


def feature_quality_report(features_path) -> dict:
    """Aggregates of a feature table from build_features (labels added by make_labels).

    counts, coverage, hrm_columns, pressure_columns; features (for every numeric feature outside
    NON_FEATURES: nan share, quantiles, Spearman with arousal outside the middle, AUC for label_high
    after the cut); top_auc for the all and pre_only sets; auc_by_source for the top features of the
    all set; exertion (motion against heart rate, and the AUC of motion alone).
    """
    df = make_labels(pd.read_parquet(features_path))
    in_middle = df["in_middle"]
    not_middle = ~in_middle & df["arousal"].notna()
    cut = ~in_middle & df["label_high"].notna()
    arousal, label, person = df["arousal"], df["label_high"], df["folder_key"]
    names = [c for c in df.columns if c not in NON_FEATURES and pd.api.types.is_numeric_dtype(df[c])
             and not pd.api.types.is_bool_dtype(df[c])]
    features = {}
    for f in names:
        x = df[f]
        features[f] = {"nan_frac": _fraction(x.isna().astype(float), len(df)),
                       **_quantiles(x, person),
                       "spearman_arousal": _spearman(x[not_middle], arousal[not_middle], person[not_middle]),
                       "auc_label_high": _auc(x[cut], label[cut], person[cut])}
    sets = feature_sets(names)
    top = {name: _top_auc(features, sets[name]) for name in ("all", "pre_only")}
    by_source = {t["feature"]: _auc_by_source(df, t["feature"], cut) for t in top["all"][:_TOP_BY_SOURCE]}
    return {"counts": _counts_block(df, cut), "coverage": _coverage_block(df, person),
            "hrm_columns": _hrm_block(df, person), "pressure_columns": _pressure_block(df, person),
            "features": features, "top_auc": top, "auc_by_source": by_source,
            "exertion": _exertion_block(df, cut, person)}

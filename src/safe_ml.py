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
import io
import json
import multiprocessing
import os
import pickle
import platform
import random
import re
import sys
import tempfile
import time
import types
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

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


def _write_atomic(path: Path, text: str) -> Path:
    """Write text to path through a temp file in the same folder, then os.replace. A failed or interrupted
    write leaves the old file whole and no temp file behind."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    return path


def save_report(obj: dict, name: str) -> Path:
    """Write an aggregate report to reports/<name>.json (the folder Claude may read). Atomic (_write_atomic)."""
    return _write_atomic(REPORTS / f"{name}.json", json.dumps(obj, indent=2, ensure_ascii=False, default=str))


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


def _count_gap(n: int, gap: int):
    """A count next to a gap to a total the reader knows (the rows left out, or the other side of a split): suppressed
    when the gap is in 1..K-1, since the two would reveal a small count. Otherwise _count(n)."""
    return "suppressed" if 0 < gap < K else _count(n)


def _safe_round(x):
    """A finite float rounded to 4 digits, otherwise None."""
    x = float(x)
    return round(x, 4) if np.isfinite(x) else None


def _ratio(num: int, den: int):
    """num / den, suppressed when the denominator is below K."""
    return _safe_round(num / den) if den >= K else _suppressed()


def _rate_k(num: int, den: int):
    """num / den for a rate that reveals counts: suppressed when den is below K, when num is in 1..K-1, or when
    den - num is in 1..K-1 (a small count of rows that fired, or of rows that did not). A rate of 0 or 1 is shown."""
    if den < K or 0 < num < K or 0 < den - num < K:
        return _suppressed()
    return _safe_round(num / den)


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
_FEATURE_KINDS = ("window", "step7")  # window: sf.window_features; step7: sf.step7_features (causal, app-lite)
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

    The row holds arousal and valence (the labels come later, in make_labels) and the features of the
    job's kind (see build_features).
    """
    idx, json_path, pkl_path, folder, group, i_group, kind = job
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
        extract = sf.step7_features if kind == "step7" else sf.window_features
        features = extract(window, emotion_ts)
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


def _window_names(kind: str = "window") -> list:
    """The feature names that every complete window has (no HRM or pressure names: they follow the
    columns). kind "step7" gives the names of sf.step7_features."""
    return list(sf.step7_features(None, None) if kind == "step7" else sf.window_features(None, None))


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


def _load_manifest(parts_dir: Path, chunk_size: int, n_candidates: int, code: str, kind: str) -> dict:
    """The manifest of an earlier run, when it had the same chunking, events, features, kind and code."""
    fresh = {"chunk_size": chunk_size, "n_candidates": n_candidates,
             "feature_version": sf.FEATURE_VERSION, "code_hash": code, "kind": kind, "chunks": {}}
    path = parts_dir / _MANIFEST
    if not path.exists():
        return fresh
    try:
        old = json.loads(path.read_text())
    except ValueError:
        return fresh
    if all(old.get(k) == fresh[k] for k in ("chunk_size", "n_candidates", "feature_version", "code_hash", "kind")):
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
                   small_pkl_bytes: int = 1024, limit: int | None = None, kind: str = "window") -> dict:
    """Feature table with one row per usable event, written as parquet to out_path.

    Each event's data.pkl is loaded once and reduced by sensor_features.window_features (kind "window",
    the full table) or step7_features (kind "step7": the causal pre features and the app-lite features);
    the raw window is dropped at once. Any other kind raises ValueError before any I/O. limit keeps the
    first N events (a trial run). The output holds the recorded chunks only: a chunk with an I/O failure,
    or with more than 5% failed events, is counted in n_chunks_retry_pending and redone by the next run.
    Progress: one count-only line per chunk. Returns counts only.
    """
    if kind not in _FEATURE_KINDS:
        raise ValueError(f"kind must be one of {list(_FEATURE_KINDS)}, not {kind!r}")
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
                     i_group[os.path.basename(os.path.dirname(folder))], kind))

    parts_dir.mkdir(parents=True, exist_ok=True)
    manifest = _load_manifest(parts_dir, chunk_size, len(cands), _code_hash(), kind)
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
    df = pd.concat(frames, ignore_index=True) if frames else _rows_frame([], _window_names(kind))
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


# ---------------------------------------------------------------------------
# 12. Step 4: person split and the cross-validated pipeline check
# ---------------------------------------------------------------------------
# The split table (group_id -> part) holds person ids: the caller keeps it under data/ and never puts
# it in reports/. Every other output is a count, a share or a metric over at least K rows, or a frame
# that stays in the kernel. Nothing prints. The test part is read by the caller once, at the end.
_CUT = (40, 60)  # the cut of make_labels: arousal and valence (square), or arousal alone
_HRM_DROPPED = ("hrm_v2_", "hrm_v3_", "hrm_v4_")  # v1 is heart rate; v3 repeats it; v2 and v4 are zero
_CUT_COLUMNS = ("cut_square", "cut_arousal")  # made from arousal and valence: never features
_STRICT_SENSORS = ("ACC", "GYR", "HRM", "HRM_RAW")  # a missing one is poor coverage; GRAV, PRESSURE
                                                     # and LIGHT are not counted when missing
_TEST = "test"
_SCHEDULED = "SCHEDULED"
_METRICS = ("f1_class1", "balanced_accuracy", "f1_macro", "accuracy", "pr_auc", "roc_auc")
_THRESHOLDS = np.round(np.arange(1, 100) / 100, 2)  # the D7 search grid: 0.01 .. 0.99, never 0 or 1
_TUNE_METRICS = ("balanced_accuracy", "f1_macro", "f1_class1")
_TRAIN_CUTS = ("cut_square", "cut_arousal", None)
_SORT_KEYS = ("balanced_accuracy", "f1_class1", "pr_auc", "roc_auc")
_TABLE_COLUMNS = ["model", "f1_class1", "balanced_accuracy", "pr_auc", "roc_auc", "threshold",
                  "scheduled_f1_class1", "realistic_f1_class1", "fp_rate_high_motion",
                  "size_kb", "fit_seconds", "latency_ms", "error"]
_GRID_COLUMNS = ["config", "model", "features", "train_cut", "balanced_accuracy", "f1_class1", "roc_auc",
                 "pr_auc", "threshold", "scheduled bal. acc", "realistic bal. acc", "arousal-cut bal. acc",
                 "FP high motion", "FP low motion", "size_kb", "fit_seconds", "latency_ms", "error"]
_FEATURE_SETS = {"pre": ("pre", False), "pre_d3": ("pre", True), "all": ("all", False), "all_d3": ("all", True)}
_HR_DEFAULTS = ("hrm_v1_mean_pre", "hrm_v1_mean_early", "ppg_hr_mean_pre", "ppg_rmssd_pre")  # present ones
_PERSON_BASELINE_PREFIXES = ("hrm_v1_", "ppg_", "motion_", "pressure_", "ped_")
_CONFIG_KEYS = ("label", "feature_set", "train_cut", "models")


def _coverage_fails(df: pd.DataFrame, coverage_min: float) -> dict:
    """Per sensor, a bool array of the rows that fail its whole-window coverage test (cov_<S>)."""
    fails = {}
    for s in _COVERAGE_SENSORS:
        if f"cov_{s}" not in df.columns:
            continue
        cov = df[f"cov_{s}"].astype(float)
        missing = cov.isna()
        if f"missing_{s}" in df.columns:
            missing = missing | (df[f"missing_{s}"].astype(float) == 1)
        low = ~(cov >= coverage_min)  # NaN is low
        fails[s] = ((low | missing) if s in _STRICT_SENSORS else (low & ~missing)).to_numpy()
    return fails


def prepare_step4(df: pd.DataFrame, coverage_min: float = 0.8) -> tuple[pd.DataFrame, dict]:
    """Labels, drops and cut flags for step 4. Returns the kept rows (index reset) and the counts.

    Rows without a label (arousal exactly 50, D5) go first. Then a row is dropped for poor coverage (D4)
    when a whole-window cov_<S> (S in _COVERAGE_SENSORS) is below coverage_min. A missing sensor (cov NaN
    or missing_<S> = 1) is poor coverage only for ACC, GYR, HRM and HRM_RAW; for GRAV, PRESSURE and LIGHT
    a missing sensor is not counted, and a present one is judged by its value. The pre-window coverage
    (cov_<S>_pre) is a feature, not a filter.
    dropped_coverage counts the labelled rows that fail. dropped_coverage_by_sensor counts, per sensor,
    the labelled rows that fail its test, so one row can count for several sensors. rows_in =
    dropped_label_nan + dropped_coverage + rows_out.
    cut_square is the square cut (~in_middle); cut_arousal drops arousal in [40, 60] whatever valence.
    """
    out = make_labels(df, cut_lo=_CUT[0], cut_hi=_CUT[1])
    labelled = out["label_high"].notna().to_numpy()
    fails = _coverage_fails(out, coverage_min)
    poor = np.zeros(len(out), dtype=bool)
    for f in fails.values():
        poor |= f
    keep = labelled & ~poor
    counts = {"rows_in": len(out), "dropped_label_nan": int((~labelled).sum()),
              "dropped_coverage": int((labelled & poor).sum()),
              "dropped_coverage_by_sensor": {s: _count(int((labelled & f).sum())) for s, f in fails.items()}}
    out = out.loc[keep].reset_index(drop=True)
    out["cut_square"] = ~out["in_middle"].astype(bool)
    out["cut_arousal"] = ~out["arousal"].astype(float).between(*_CUT)
    counts.update({"rows_out": len(out), "n_groups": int(out["group_id"].nunique())})
    return out, counts


def model_features(columns, segment: str = "pre") -> list[str]:
    """Feature names for a model: the pre-window set ("pre") or every window ("all").

    HRM columns v2 to v4 are dropped, and so are the cut flags of prepare_step4 (feature_sets does not
    know them) and the app-lite columns (lite_*: chosen explicitly in step 7). The input order is kept.
    """
    if segment not in ("pre", "all"):
        raise ValueError(f"segment must be 'pre' or 'all', not {segment!r}")
    names = feature_sets(columns)["pre_only" if segment == "pre" else "all"]
    return [c for c in names if not c.startswith(_HRM_DROPPED) and c not in _CUT_COLUMNS
            and not c.startswith("lite_")]


def _cut_rows(df: pd.DataFrame, cut_col: str) -> pd.Series:
    """Rows in the cut (cut_col True) that have a label."""
    return df[cut_col].astype(bool) & df["label_high"].notna()


def _part_of(df: pd.DataFrame, split: pd.DataFrame) -> pd.Series:
    """The part of each row of df; NaN for a person the split does not list."""
    return df["group_id"].map(split.drop_duplicates("group_id").set_index("group_id")["part"])


def _fold_parts(split: pd.DataFrame) -> list[str]:
    """The fold parts of a split, in order of their number."""
    return sorted({p for p in split["part"] if p.startswith("fold")}, key=lambda p: int(p[4:]))


def _fold_names(split: pd.DataFrame) -> list[str]:
    names = _fold_parts(split)
    if names != [f"fold{k}" for k in range(len(names))]:
        raise ValueError("the split must have the parts test, fold0 .. fold<n-1>")
    return names


def make_split(df: pd.DataFrame, test_frac: float = 0.15, n_folds: int = 5, seed: int = 42,
               cut_col: str = "cut_square") -> pd.DataFrame:
    """One row per person (group_id), with part "test" or "fold0" .. "fold<n-1>".

    Stratified on label_high of the cut rows and grouped by person (StratifiedGroupKFold). The test part
    is the first held-out part of round(1 / test_frac) splits. The folds split the other people. A
    person with no cut rows goes round-robin into the folds, by sorted group_id, never into the test.
    The split always uses cut_square, whatever cut the training of cv_evaluate uses.
    """
    from sklearn.model_selection import StratifiedGroupKFold

    cut = df.loc[_cut_rows(df, cut_col)]
    if cut.empty:
        raise ValueError("no rows in the cut: nothing to stratify the split on")

    def held_out(frame, n_splits: int) -> list:
        X = np.zeros((len(frame), 1))
        y = frame["label_high"].astype(int).to_numpy()
        g = frame["group_id"].to_numpy()
        cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        return [set(np.unique(g[test])) for _, test in cv.split(X, y, g)]

    test_people = held_out(cut, int(round(1 / test_frac)))[0]
    rest = cut.loc[~cut["group_id"].isin(test_people)]
    part = {}
    for k, people in enumerate(held_out(rest, n_folds)):
        part.update({g: f"fold{k}" for g in people})
    part.update({g: _TEST for g in test_people})
    groups = np.sort(df["group_id"].unique())
    for i, g in enumerate(p for p in groups if p not in part):  # no cut rows
        part[g] = f"fold{i % n_folds}"
    return pd.DataFrame({"group_id": groups, "part": [part[g] for g in groups]})


def group_split_report(df: pd.DataFrame, split: pd.DataFrame, cut_col: str = "cut_square") -> dict:
    """Sizes and class shares per part of a make_split table. Aggregates only, no person id.

    Top level: test, fold0 .. fold<n-1> and cv_total (all folds), each with n_groups, rows_all,
    rows_after_cut, share_high_after_cut and share_by_source_after_cut. Also n_groups_total,
    groups_in_two_parts (ids listed more than once; must be 0), groups_unassigned (people of df that the
    split lacks) and cut_col. A count under K reads "suppressed", and so does a share computed from it.
    Per source, a count is also hidden when the other counts would reveal it (_guard), and its share
    with it.
    """
    part = _part_of(df, split)
    cut = _cut_rows(df, cut_col)
    high_label = df["label_high"] == 1
    sources = sorted(df["source"].dropna().unique())
    folds = _fold_parts(split)

    def block(members: list) -> dict:
        rows = part.isin(members)
        n_cut = int((rows & cut).sum())
        counts = {str(src): int((rows & cut & (df["source"] == src)).sum()) for src in sources}
        shown = _guard(counts, {k: c == 0 or c >= K for k, c in counts.items()})
        by_source = {k: {"rows": shown[k],
                         "share": _suppressed() if isinstance(shown[k], str) else _ratio(counts[k], n_cut)}
                     for k in counts}
        n_high = int((rows & cut & high_label).sum())
        return {"n_groups": _count(int(split.loc[split["part"].isin(members), "group_id"].nunique())),
                "rows_all": _count(int(rows.sum())), "rows_after_cut": _count(n_cut),
                "share_high_after_cut": (_suppressed() if isinstance(_count(n_high), str)
                                         else _ratio(n_high, n_cut)),
                "share_by_source_after_cut": by_source}

    report = {name: block([name]) for name in (_TEST, *folds)}
    report["cv_total"] = block(folds)
    report["n_groups_total"] = int(df["group_id"].nunique())
    report["groups_in_two_parts"] = int((split["group_id"].value_counts() > 1).sum())
    report["groups_unassigned"] = len(set(df["group_id"]) - set(split["group_id"]))
    report["cut_col"] = cut_col
    return report


def _scores(y: np.ndarray, proba: np.ndarray, threshold: float) -> dict:
    """The six metrics at one threshold. roc_auc and pr_auc are None when y has one class."""
    from sklearn import metrics as m

    if len(y) == 0:
        return {name: None for name in _METRICS}
    pred = (proba >= threshold).astype(int)
    one_class = np.unique(y).size < 2
    return {"f1_class1": _safe_round(m.f1_score(y, pred, pos_label=1, zero_division=0)),
            "balanced_accuracy": _safe_round(m.balanced_accuracy_score(y, pred)),
            "f1_macro": _safe_round(m.f1_score(y, pred, average="macro", zero_division=0)),
            "accuracy": _safe_round(m.accuracy_score(y, pred)),
            "pr_auc": None if one_class else _safe_round(m.average_precision_score(y, proba)),
            "roc_auc": None if one_class else _safe_round(m.roc_auc_score(y, proba))}


def _tuned_threshold(y: np.ndarray, proba: np.ndarray, metric: str) -> float:
    """D7: the threshold on the grid (0.01 .. 0.99) that maximises the tune metric. A tie gives the lower
    threshold."""
    from sklearn import metrics as m

    if len(y) == 0:
        raise ValueError("no cut validation rows to tune the threshold on")
    scorers = {"balanced_accuracy": lambda p: m.balanced_accuracy_score(y, p),
               "f1_macro": lambda p: m.f1_score(y, p, average="macro", zero_division=0),
               "f1_class1": lambda p: m.f1_score(y, p, pos_label=1, zero_division=0)}
    values = [scorers[metric]((proba >= t).astype(int)) for t in _THRESHOLDS]
    return float(_THRESHOLDS[int(np.argmax(values))])


def _confusion(y: np.ndarray, proba: np.ndarray, threshold: float) -> dict:
    """[[tn, fp], [fn, tp]]. A cell under K is suppressed, and so is the next-smallest shown cell (_guard),
    so a hidden cell cannot be worked out from the total."""
    from sklearn.metrics import confusion_matrix

    if len(y) == 0:  # sklearn refuses empty input; no rows is four zero cells
        cells = np.zeros(4, dtype=int)
    else:
        cells = confusion_matrix(y, (proba >= threshold).astype(int), labels=[0, 1]).ravel()
    keys = [str(i) for i in range(4)]
    counts = {k: int(c) for k, c in zip(keys, cells)}
    shown = _guard(counts, {k: c == 0 or c >= K for k, c in counts.items()})
    return {"labels": ["0", "1"], "counts": [[shown["0"], shown["1"]], [shown["2"], shown["3"]]]}


def _pooled(frame: pd.DataFrame, threshold: float) -> dict:
    if len(frame) < K:
        return {name: _suppressed() for name in _METRICS}
    return _scores(frame["y"].to_numpy(), frame["proba"].to_numpy(), threshold)


def _pooled_k(frame: pd.DataFrame, threshold: float) -> dict:
    """_pooled, but every metric is suppressed when one confusion cell (tn, fp, fn, tp at threshold) is in 1..K-1:
    accuracy, balanced accuracy and F1 could otherwise be solved back to the cells."""
    from sklearn.metrics import confusion_matrix

    if len(frame) < K:
        return _pooled(frame, threshold)
    y, pred = frame["y"].to_numpy(), (frame["proba"].to_numpy() >= threshold).astype(int)
    cells = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    if any(0 < c < K for c in cells):
        return {name: _suppressed() for name in _METRICS}
    return _pooled(frame, threshold)


def _mean_std(values: list) -> dict:
    v = [x for x in values if x is not None]
    return {"mean": _safe_round(np.mean(v)) if v else None,
            "std": _safe_round(np.std(v, ddof=1)) if len(v) > 1 else None,
            "per_fold": values}



def _motion_rates(v: pd.DataFrame, threshold: float, has_motion: bool) -> dict:
    """Class-0 cut rows predicted 1, split by motion against the 75th percentile of each fold's training rows.

    High motion is motion >= p75. When p75 is the ceiling (the training maximum), that is the rows at the
    maximum, and high_motion_rule says "at_max"; otherwise it says "ge_p75". It reads "mixed" when the folds
    differ. Low motion is motion < p75. A row with no motion value is in neither. Pooled over the folds. Each rate
    goes through _rate_k, so a small count of firing or quiet rows hides it.
    """
    if not has_motion:
        return {"false_positive_rate_high_motion": None, "false_positive_rate_low_motion": None,
                "n_high_motion_rows": None, "n_low_motion_rows": None, "n_motion_nan_rows": None,
                "high_motion_rule": None}
    neg = v[v["cut"] & (v["y"] == 0)]
    fired = neg["proba"] >= threshold
    high = neg["motion"] >= neg["p75"]
    low = neg["motion"] < neg["p75"]
    at_ceiling = {bool(x) for x in v.groupby("fold")["ceiling"].first()}
    rule = "mixed" if len(at_ceiling) > 1 else ("at_max" if at_ceiling == {True} else "ge_p75")
    return {"false_positive_rate_high_motion": _rate_k(int((fired & high).sum()), int(high.sum())),
            "false_positive_rate_low_motion": _rate_k(int((fired & low).sum()), int(low.sum())),
            "n_high_motion_rows": _count(int(high.sum())), "n_low_motion_rows": _count(int(low.sum())),
            "n_motion_nan_rows": _count(int(neg["motion"].isna().sum())), "high_motion_rule": rule}


class _StageError(Exception):
    """A failed model at one stage: fit, predict, score or cost. It carries the class name only, never the
    message, so it pickles back from a worker unchanged."""

    def __init__(self, stage: str, name: str):
        super().__init__(stage, name)
        self.stage, self.name = stage, name


def _staged(stage: str, fn, *args):
    """fn(*args), with any failure re-raised as a _StageError for that stage."""
    try:
        return fn(*args)
    except Exception as exc:
        raise _StageError(stage, type(exc).__name__) from None


def _failure(exc: Exception) -> dict:
    """The entry recorded for a failed model: class name and stage. An error outside the staged calls (the
    parallel run itself) is counted as a fit failure."""
    if isinstance(exc, _StageError):
        return {"error": exc.name, "stage": exc.stage}
    return {"error": type(exc).__name__, "stage": "fit"}


def _fit_fold(model, features: list, job: dict, keep_pipe: bool, hr: list | None = None,
              motion: list | None = None) -> dict:
    """Fit one model on the training rows of one fold and predict its validation rows. With hr, the
    HrExcess step goes in front of the preprocessor, so it is fitted on this fold's training rows only."""
    pipe = _staged("fit", _make_pipe, model, features, hr, motion)
    t0 = time.perf_counter()
    _staged("fit", pipe.fit, job["X_tr"], job["y_tr"])
    fit_s = time.perf_counter() - t0
    proba = _staged("predict", lambda: pipe.predict_proba(job["X_va"])[:, 1])
    if not np.isfinite(proba).all():
        raise _StageError("predict", "ValueError")
    return {"proba": proba, "fit_seconds": fit_s, "pipe": pipe if keep_pipe else None}


def _model_result(fits: list, jobs: list, has_motion: bool, tune_metric: str) -> dict:
    v = pd.concat([job["meta"].assign(proba=fit["proba"], p75=job["p75"], ceiling=job["ceiling"])
                   for job, fit in zip(jobs, fits)], ignore_index=True)
    cutv = v[v["cut"]]
    y, proba = cutv["y"].to_numpy(), cutv["proba"].to_numpy()
    threshold = _tuned_threshold(y, proba, tune_metric)
    per_fold = {name: [] for name in _METRICS}
    for k in range(len(jobs)):
        f = cutv[cutv["fold"] == k]
        scores = _scores(f["y"].to_numpy(), f["proba"].to_numpy(), threshold)
        for name in _METRICS:
            per_fold[name].append(scores[name])
    at_half = _scores(y, proba, 0.5)
    return {"threshold": threshold,
            "at_0_5": {"f1_class1": at_half["f1_class1"], "balanced_accuracy": at_half["balanced_accuracy"]},
            **{name: _mean_std(per_fold[name]) for name in _METRICS},
            "confusion_matrix": _confusion(y, proba, threshold),
            "scheduled_only": _pooled(cutv[cutv["source"] == _SCHEDULED], threshold),
            "realistic": _pooled(v, threshold),
            "arousal_cut_scores": _pooled(v[v["cut_arousal"]], threshold),
            **_motion_rates(v, threshold, has_motion),
            "fit_seconds": _safe_round(np.mean([fit["fit_seconds"] for fit in fits]))}


def _check_people(df: pd.DataFrame, split: pd.DataFrame) -> None:
    """Refuses a split that does not match the table: group_id of another kind in one of them, a person listed
    twice, or people of df missing from the split (counted, never named)."""
    if pd.api.types.is_integer_dtype(df["group_id"]) != pd.api.types.is_integer_dtype(split["group_id"]):
        raise ValueError("group_id must be an integer column in both df and split")
    if split["group_id"].duplicated().any():
        raise ValueError("a person is listed more than once in the split")
    n_missing = int(df.loc[_part_of(df, split).isna(), "group_id"].nunique())
    if n_missing:
        raise ValueError(f"people missing from the split: {n_missing}")


def cv_evaluate(df: pd.DataFrame, split: pd.DataFrame, features: list, models: dict,
                train_cut: str | None = "cut_square", n_jobs: int = -1,
                high_motion_col: str = "motion_active_frac_pre", tune_metric: str = "balanced_accuracy",
                on_model_done=None, hr_excess: bool = False, hr_cols: list | None = None,
                motion_cols: list | None = None) -> dict:
    """Cross-validated check of each model over the folds of split. The test part is never read.

    train_cut picks the training rows: "cut_square", "cut_arousal", or None for every labelled row. The
    scoring does not change with it: the validation rows of each fold, the square cut as the main scores,
    every validation row as realistic, and the arousal cut as arousal_cut_scores. The threshold is tuned on
    the pooled out-of-fold cut rows for tune_metric (D7). A model that fails is recorded as
    {"error": <class name>, "stage": "fit" | "predict" | "score" | "cost"} (non-finite probabilities are
    "predict"); its message is never kept, and the other models still run. on_model_done(name, result), when
    given, is called after each model, so partial results can be saved; an exception from it is ignored and
    nothing is printed, so a failed save never stops the fitting. The split is always passed in: make_split
    uses cut_square.
    hr_excess puts a HrExcess step in front of each fold's preprocessor (see _excess_columns for the
    default columns); n_features then counts the <hr>_excess columns too.
    """
    from joblib import Parallel, delayed

    if tune_metric not in _TUNE_METRICS:
        raise ValueError(f"tune_metric must be one of {_TUNE_METRICS}")
    if train_cut not in _TRAIN_CUTS:
        raise ValueError(f"train_cut must be one of {_TRAIN_CUTS}")
    excess_hr, excess_motion = _excess_columns(features, hr_excess, hr_cols, motion_cols)
    _check_people(df, split)
    folds = _fold_names(split)
    part = _part_of(df, split)
    scored = _cut_rows(df, "cut_square")
    arousal_cut = _cut_rows(df, "cut_arousal")
    labelled = df["label_high"].notna()
    train_only = None if train_cut is None else _cut_rows(df, train_cut)
    has_motion = high_motion_col in df.columns
    label = df["label_high"]
    motion = df[high_motion_col] if has_motion else pd.Series(np.nan, index=df.index)
    jobs = []
    for k, name in enumerate(folds):
        train = part.isin([f for f in folds if f != name]) & labelled
        if train_only is not None:
            train = train & train_only
        valid = (part == name) & labelled
        p75 = motion[train].quantile(0.75) if has_motion else np.nan
        top = motion[train].max() if has_motion else np.nan
        jobs.append({"X_tr": df.loc[train, features], "y_tr": label[train].astype(int).to_numpy(),
                     "X_va": df.loc[valid, features], "p75": float(p75), "ceiling": bool(p75 == top),
                     "meta": pd.DataFrame({"fold": k, "y": label[valid].astype(int).to_numpy(),
                                           "cut": scored[valid].to_numpy(),
                                           "cut_arousal": arousal_cut[valid].to_numpy(),
                                           "source": df.loc[valid, "source"].to_numpy(),
                                           "motion": motion[valid].to_numpy(dtype=float)})})
    allmeta = pd.concat([job["meta"] for job in jobs], ignore_index=True)
    scored_rows = {"main": _count(int(allmeta["cut"].sum())), "realistic": _count(len(allmeta)),
                   "arousal_cut": _count(int(allmeta["cut_arousal"].sum()))}
    results = {}
    for name, model in models.items():
        try:
            fits = Parallel(n_jobs=n_jobs)(delayed(_fit_fold)(model, features, job, k == 0,
                                                              excess_hr, excess_motion)
                                           for k, job in enumerate(jobs))
            scores = _staged("score", _model_result, fits, jobs, has_motion, tune_metric)
            cost = _staged("cost", _deploy_cost, fits[0]["pipe"], jobs[0]["X_va"])
            results[name] = {**scores, **cost}
        except Exception as exc:  # the other models still run; only the class name and the stage are kept
            results[name] = _failure(exc)
        if on_model_done is not None:
            try:
                on_model_done(name, results[name])
            except Exception:  # a failed save must not stop the fitting; nothing is printed
                pass
    return {"train_cut": train_cut, "tune_metric": tune_metric,
            "n_features": len(features) + len(excess_hr or []), "hr_excess": excess_hr is not None,
            "n_folds": len(folds), "scored_rows": scored_rows, "models": results}


def _shown(value):
    """A table cell: a suppressed block reads SUPPRESSED_TEXT."""
    return SUPPRESSED_TEXT if isinstance(value, dict) else value


def _pm(block: dict):
    """'mean ± std' of one metric over the folds."""
    if block["mean"] is None:
        return None
    if block["std"] is None:
        return f"{block['mean']:.4f}"
    return f"{block['mean']:.4f} ± {block['std']:.4f}"


def comparison_table(results: dict, sort_by: str = "balanced_accuracy") -> pd.DataFrame:
    """One row per model, sorted by the mean of sort_by (failed models last). Aggregates only."""
    if sort_by not in _SORT_KEYS:
        raise ValueError(f"sort_by must be one of {_SORT_KEYS}")
    rows = []
    for name, res in results["models"].items():
        if "error" in res:
            rows.append({"model": name, "error": res["error"], "_sort": np.nan})
            continue
        f1 = res["f1_class1"]
        key = res[sort_by]["mean"]
        rows.append({"model": name, "f1_class1": _pm(f1), "balanced_accuracy": _pm(res["balanced_accuracy"]),
                     "pr_auc": res["pr_auc"]["mean"], "roc_auc": res["roc_auc"]["mean"],
                     "threshold": res["threshold"],
                     "scheduled_f1_class1": _shown(res["scheduled_only"]["f1_class1"]),
                     "realistic_f1_class1": _shown(res["realistic"]["f1_class1"]),
                     "fp_rate_high_motion": _shown(res["false_positive_rate_high_motion"]),
                     "size_kb": res["size_kb"], "fit_seconds": res["fit_seconds"],
                     "latency_ms": res["latency_ms_per_sample"], "error": None,
                     "_sort": np.nan if key is None else key})
    table = pd.DataFrame(rows, columns=[*_TABLE_COLUMNS, "_sort"])
    table = table.sort_values("_sort", ascending=False, na_position="last", kind="stable")
    return table[_TABLE_COLUMNS].reset_index(drop=True)


def _md_table(table: pd.DataFrame) -> list[str]:
    def cell(v) -> str:
        if v is None or (isinstance(v, float) and np.isnan(v)):
            return "n/a"
        text = str(round(v, 4)) if isinstance(v, float) else str(v)
        return text.replace("|", "\\|")

    head = "| " + " | ".join(table.columns) + " |"
    rule = "|" + "---|" * len(table.columns)
    body = ["| " + " | ".join(cell(v) for v in row) + " |" for row in table.itertuples(index=False)]
    return [head, rule, *body]


def write_comparison(results: dict, name: str, sort_by: str = "balanced_accuracy") -> tuple[Path, Path]:
    """reports/<name>.json (the results) and reports/<name>.md (the comparison table as Markdown)."""
    json_path = save_report(results, name)
    lines = [f"# Model comparison: {name}", "",
             f"- train_cut: {results['train_cut'] or 'all labelled rows'}",
             f"- tune_metric: {results['tune_metric']}", f"- sorted by: {sort_by}",
             f"- n_features: {results['n_features']}", f"- n_folds: {results['n_folds']}", "",
             *_md_table(comparison_table(results, sort_by))]
    md_path = REPORTS / f"{name}.md"
    md_path.write_text("\n".join(lines) + "\n")
    return json_path, md_path


# The split table is written once and read back by the pipeline. Its path must be under DATA_DIR and
# never under REPORTS; save_split and load_split run the same checks.
DATA_DIR = Path(__file__).resolve().parent.parent / "data"
_SPLIT_COLUMNS = ("group_id", "part")
_SPLIT_PARTS = (_TEST, *(f"fold{k}" for k in range(5)))
_SPLIT_SOURCES = (_SCHEDULED, "ML_MODEL", "SELF_TRIGGERED")
_SPLIT_TABLE_COLUMNS = ("people", "rows (all)", "rows after cut", "high share after cut",
                        "SCHEDULED share", "ML_MODEL share", "SELF_TRIGGERED share")


def _data_path(path, data_dir, what: str) -> Path:
    """The resolved path of a file that must be under data_dir and never under REPORTS. what names the file
    in the messages."""
    p = Path(path).resolve()
    if REPORTS.resolve() in p.parents:
        raise ValueError(f"{what} is never written under reports/")
    if Path(data_dir).resolve() not in p.parents:
        raise ValueError(f"{what} must be under the project's data directory")
    return p


def _split_path(path, data_dir) -> Path:
    """The resolved path of a split table. It must be under data_dir and never under REPORTS."""
    return _data_path(path, data_dir, "a split table")


def _check_split(split: pd.DataFrame) -> None:
    """Refuses a table that is not one row per person, with an integer group_id and a known part.
    Messages carry counts and names only, never a person id."""
    if set(split.columns) != set(_SPLIT_COLUMNS) or split.shape[1] != len(_SPLIT_COLUMNS):
        raise ValueError(f"a split table has exactly the columns {list(_SPLIT_COLUMNS)}")
    if split.empty:
        raise ValueError("the split table has no people")
    if not pd.api.types.is_integer_dtype(split["group_id"]) or split["group_id"].isna().any():
        raise ValueError("group_id must be an integer with no missing value")
    repeated = int(split["group_id"].duplicated().sum())
    if repeated:
        raise ValueError(f"each group_id must appear once: {repeated} repeated")
    if not split["part"].isin(_SPLIT_PARTS).all():
        raise ValueError(f"part must be one of {list(_SPLIT_PARTS)}")


def save_split(split: pd.DataFrame, path, data_dir=DATA_DIR) -> dict:
    """Writes a make_split table (group_id, part) as parquet to path, under data_dir (default: the
    project's data directory). The parent directory is created. Returns the size only."""
    p = _split_path(path, data_dir)
    _check_split(split)
    out = split[list(_SPLIT_COLUMNS)].astype({"group_id": "int64", "part": str})
    p.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(p, index=False)
    return {"n_groups": int(len(out)), "n_parts": int(out["part"].nunique())}


def load_split(path, data_dir=DATA_DIR) -> pd.DataFrame:
    """Reads a split table written by save_split, with the same checks. group_id is int64, part is str."""
    p = _split_path(path, data_dir)
    split = pd.read_parquet(p)
    _check_split(split)
    return split[list(_SPLIT_COLUMNS)].astype({"group_id": "int64", "part": str})


def _split_cell(value):
    """A group_split_report value as a table cell: a suppressed one reads "<K", a missing one NaN."""
    if value is None:
        return np.nan
    if _is_suppressed(value) or (isinstance(value, str) and value == "suppressed"):
        return f"<{K}"
    return value


def split_report_table(report: dict) -> pd.DataFrame:
    """One row per part of a group_split_report: test, the folds in order, then cv_total. Aggregates only.

    A source the report does not list reads NaN. The shares are shares of the rows after the cut.
    """
    folds = sorted((k for k in report if re.fullmatch(r"fold\d+", k)), key=lambda k: int(k[4:]))
    rows = {}
    for part in (_TEST, *folds, "cv_total"):
        block = report[part]
        by_source = block["share_by_source_after_cut"]
        shares = tuple(_split_cell(by_source.get(src, {}).get("share")) for src in _SPLIT_SOURCES)
        rows[part] = (_split_cell(block["n_groups"]), _split_cell(block["rows_all"]),
                      _split_cell(block["rows_after_cut"]), _split_cell(block["share_high_after_cut"]),
                      *shares)
    return _frame(rows, "part", _SPLIT_TABLE_COLUMNS)


# ---------------------------------------------------------------------------
# 12b. Step 4b: D3 features, the eight models and the all-models grid
# ---------------------------------------------------------------------------
# A label-free per-person baseline and heart rate in excess of motion (both from sensor features only), the
# step-4 model set, and run_grid: every config on the same split, saved after every model. Nothing prints.
def _is_motion(c: str) -> bool:
    return c.startswith("motion_") and c.endswith(("_pre", "_early"))


def add_person_baseline(df: pd.DataFrame, columns) -> tuple[pd.DataFrame, list[str]]:
    """A copy of df with c + "_pdev" for each column c of columns that df has: the value minus the person's
    median of c over all of that person's windows (group_id), past and future alike. NaN-safe: a missing
    value stays NaN, and a person whose median is NaN gets NaN. Returns the copy and the new names, in the
    order of columns.

    Label-free: no arousal, valence, label or source is read. Run it on the full feature table, before
    prepare_step4, so every window of a person counts, including those prepare_step4 later drops. It is a
    retrospective centring, not an on-line calculation: an app cannot take the median of future windows.
    """
    out = df.copy()
    names = []
    for c in columns:
        if c not in df.columns:
            continue
        values = df[c].astype(float)
        out[f"{c}_pdev"] = values - values.groupby(df["group_id"]).transform("median")
        names.append(f"{c}_pdev")
    return out, names


def person_baseline_columns(columns) -> list[str]:
    """The pre-window features that get a per-person baseline (D3): the hrm_v1_, ppg_, motion_, pressure_ and
    ped_ names of model_features(columns, "pre"). cov_, gapmax_ and light_ columns are left out."""
    return [c for c in model_features(columns, "pre") if c.startswith(_PERSON_BASELINE_PREFIXES)]


def feature_set(table_columns, name: str) -> dict:
    """{"features": [...], "hr_excess": bool} for one named set: "pre", "pre_d3", "all" or "all_d3".

    pre and all are model_features of the segment, with the _pdev columns left out. The _d3 sets add the _pdev
    columns of person_baseline_columns and turn on the HR-in-excess-of-motion step. Those _pdev columns must
    already be in the table (add_person_baseline), else ValueError with the number missing.
    """
    if name not in _FEATURE_SETS:
        raise ValueError(f"feature set must be one of {list(_FEATURE_SETS)}, not {name!r}")
    segment, d3 = _FEATURE_SETS[name]
    cols = list(table_columns)
    features = [c for c in model_features(cols, segment) if not c.endswith("_pdev")]
    if not d3:
        return {"features": features, "hr_excess": False}
    present = set(cols)
    pdev = [f"{c}_pdev" for c in person_baseline_columns(cols)]
    missing = sum(c not in present for c in pdev)
    if missing:
        raise ValueError(f"{missing} _pdev columns are missing from the table: run add_person_baseline first")
    return {"features": features + pdev, "hr_excess": True}


def _excess_columns(features: list, hr_excess: bool, hr_cols: list | None = None,
                    motion_cols: list | None = None) -> tuple[list | None, list | None]:
    """The heart-rate and motion columns of the HR-in-excess-of-motion step, or (None, None) without it.

    Defaults: the features among _HR_DEFAULTS, and every motion_*_pre and motion_*_early feature. Options
    without hr_excess, and columns that are not features, are refused before any fit.
    """
    if not hr_excess:
        if hr_cols is not None or motion_cols is not None:
            raise ValueError("hr_cols and motion_cols need hr_excess=True")
        return None, None
    hr = [c for c in _HR_DEFAULTS if c in features] if hr_cols is None else list(hr_cols)
    motion = [c for c in features if _is_motion(c)] if motion_cols is None else list(motion_cols)
    if not hr or not motion:
        raise ValueError("hr_excess needs at least one heart-rate and one motion feature")
    absent = sum(c not in features for c in [*hr, *motion])
    if absent:
        raise ValueError(f"{absent} heart-rate or motion columns are not features")
    return hr, motion


class HrExcess(BaseEstimator, TransformerMixin):
    """Heart rate in excess of what motion explains (D3): one linear regression per heart-rate column.

    fit regresses each heart-rate column on the motion columns, on the training rows where that heart rate is
    finite. Motion NaNs are imputed with the training medians (0 for a column with no training value), at fit
    and at transform. transform returns a copy of the frame with <hr>_excess = actual - predicted, NaN where the
    heart rate is NaN. Put it in front of the preprocessor, so each fold fits it on its training rows only.
    hr_cols=None and motion_cols=None take the defaults, resolved from the frame's columns at fit: the present
    names of _HR_DEFAULTS, and every motion_*_pre and motion_*_early column.
    """

    def __init__(self, hr_cols=None, motion_cols=None):
        self.hr_cols = hr_cols
        self.motion_cols = motion_cols

    def fit(self, X, y=None):
        from sklearn.linear_model import LinearRegression

        if not isinstance(X, pd.DataFrame):
            raise TypeError("HrExcess works on a pandas DataFrame: the columns are named")
        hr = list(self.hr_cols) if self.hr_cols is not None else [c for c in _HR_DEFAULTS if c in X.columns]
        motion = (list(self.motion_cols) if self.motion_cols is not None
                  else [c for c in X.columns if _is_motion(c)])
        if not hr or not motion:
            raise ValueError("HrExcess needs at least one heart-rate and one motion column")
        self.hr_cols_, self.motion_cols_ = hr, motion
        self.medians_ = {}
        for c in motion:
            median = float(X[c].astype(float).median())
            self.medians_[c] = median if np.isfinite(median) else 0.0
        design = self._design(X)
        self.regressions_ = {}
        for h in hr:
            actual = X[h].astype(float).to_numpy()
            ok = np.isfinite(actual)
            self.regressions_[h] = LinearRegression().fit(design[ok], actual[ok])
        return self

    def transform(self, X):
        from sklearn.exceptions import NotFittedError

        if not hasattr(self, "regressions_"):
            raise NotFittedError("this HrExcess is not fitted yet")
        if not isinstance(X, pd.DataFrame):
            raise TypeError("HrExcess works on a pandas DataFrame: the columns are named")
        out = X.copy()
        design = self._design(X)
        for h in self.hr_cols_:
            out[f"{h}_excess"] = X[h].astype(float).to_numpy() - self.regressions_[h].predict(design)
        return out

    def _design(self, X) -> np.ndarray:
        return np.column_stack([X[c].astype(float).fillna(self.medians_[c]).to_numpy() for c in self.motion_cols_])


def step4_models(seed: int = 42) -> dict:
    """The eight models of the all-models run (D6). candidate_models is unchanged. Each one has predict_proba.
    The RBF SVM is calibrated with a sigmoid (ensemble=False), not SVC(probability=True), which sklearn 1.9
    deprecates. The RBF SVM is the slowest model, so it comes last."""
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.dummy import DummyClassifier
    from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.neural_network import MLPClassifier
    from sklearn.svm import SVC, LinearSVC
    from sklearn.tree import DecisionTreeClassifier

    return {
        "baseline_majority": DummyClassifier(strategy="most_frequent"),
        "logistic_regression": LogisticRegression(max_iter=3000, class_weight="balanced"),
        "decision_tree_d6": DecisionTreeClassifier(max_depth=6, class_weight="balanced", random_state=seed),
        "random_forest": RandomForestClassifier(n_estimators=300, max_depth=12, min_samples_leaf=5,
                                                class_weight="balanced", n_jobs=2, random_state=seed),
        "hist_gradient_boosting": HistGradientBoostingClassifier(class_weight="balanced", random_state=seed),
        "small_mlp": MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=500, early_stopping=True,
                                   random_state=seed),
        "linear_svm": CalibratedClassifierCV(LinearSVC(class_weight="balanced", C=1.0, max_iter=5000),
                                             cv=3, method="sigmoid"),
        "rbf_svm": CalibratedClassifierCV(SVC(kernel="rbf", C=1.0, gamma="scale", class_weight="balanced",
                                              random_state=seed), cv=3, method="sigmoid", ensemble=False),
    }


def _grid_row(cfg: dict, name: str, res: dict) -> dict:
    row = {"config": cfg["config_label"], "model": name, "features": cfg["n_features"],
           "train_cut": cfg["train_cut"] or "all labelled rows"}
    if "error" in res:
        return {**row, "error": f"{res['error']} ({res['stage']})", "_sort": np.nan}
    key = res["balanced_accuracy"]["mean"]
    return {**row, "balanced_accuracy": _pm(res["balanced_accuracy"]), "f1_class1": _pm(res["f1_class1"]),
            "roc_auc": res["roc_auc"]["mean"], "pr_auc": res["pr_auc"]["mean"], "threshold": res["threshold"],
            "scheduled bal. acc": _shown(res["scheduled_only"]["balanced_accuracy"]),
            "realistic bal. acc": _shown(res["realistic"]["balanced_accuracy"]),
            "arousal-cut bal. acc": _shown(res["arousal_cut_scores"]["balanced_accuracy"]),
            "FP high motion": _shown(res["false_positive_rate_high_motion"]),
            "FP low motion": _shown(res["false_positive_rate_low_motion"]),
            "size_kb": res["size_kb"], "fit_seconds": res["fit_seconds"],
            "latency_ms": res["latency_ms_per_sample"], "error": None,
            "_sort": np.nan if key is None else key}


def grid_table(results_list: list) -> pd.DataFrame:
    """One row per config and model, sorted by the mean balanced accuracy (failed models last). Aggregates only."""
    rows = [_grid_row(cfg, name, res) for cfg in results_list for name, res in cfg["models"].items()]
    table = pd.DataFrame(rows, columns=[*_GRID_COLUMNS, "_sort"])
    table = table.sort_values("_sort", ascending=False, na_position="last", kind="stable")
    return table[_GRID_COLUMNS].reset_index(drop=True)


def write_grid_comparison(results_list: list, name: str) -> Path:
    """reports/<name>.md: grid_table as one Markdown table over all configs. Writes nothing else."""
    lines = [f"# Grid comparison: {name}", "", f"- configs: {len(results_list)}",
             "- sorted by: balanced_accuracy mean", "", *_md_table(grid_table(results_list))]
    md_path = REPORTS / f"{name}.md"
    return _write_atomic(md_path, "\n".join(lines) + "\n")


def _save_grid(results_list: list, name: str) -> None:
    """The results so far to reports/<name>.json, and the table to reports/<name>.md."""
    save_report(results_list, name)
    write_grid_comparison(results_list, name)


def _try_save(results_list: list, name: str) -> None:
    """_save_grid, but a failed write never stops the grid. Nothing is printed; the next save rewrites all."""
    try:
        _save_grid(results_list, name)
    except Exception:
        pass


def _model_saver(done: list, running: dict, name: str):
    """on_model_done for run_grid: records the finished model, then saves everything so far."""
    def on_model_done(model_name: str, result: dict) -> None:
        running["models"][model_name] = result
        _save_grid([*done, running], name)

    return on_model_done


def _check_grid(table: pd.DataFrame, split: pd.DataFrame, configs: list[dict]) -> list[dict]:
    """Every config checked before any fit or save: its keys, label, train cut and models, its feature set (with
    the _pdev columns it needs) and its HR excess columns; then the labels. Messages name the config by its
    position and never carry a value. Returns, per config, its feature set and its feature count."""
    if not configs:
        raise ValueError("the grid has no configs")
    labels, checked = [], []
    for k, cfg in enumerate(configs):
        keys = set(cfg) if isinstance(cfg, dict) else set()
        if not set(_CONFIG_KEYS) <= keys:
            raise ValueError(f"config {k} needs the keys {list(_CONFIG_KEYS)}; "
                             f"missing {sorted(set(_CONFIG_KEYS) - keys)}")
        if not isinstance(cfg["label"], str) or not cfg["label"]:
            raise ValueError(f"config {k}: label must be a non-empty string")
        if cfg["train_cut"] not in _TRAIN_CUTS:
            raise ValueError(f"config {k}: train_cut must be one of {_TRAIN_CUTS}")
        if not isinstance(cfg["models"], dict) or not cfg["models"]:
            raise ValueError(f"config {k}: models must be a non-empty dict")
        try:
            fs = feature_set(table.columns, cfg["feature_set"])
            hr, _ = _excess_columns(fs["features"], fs["hr_excess"])
        except ValueError as exc:
            raise ValueError(f"config {k}: {exc}") from None
        labels.append(cfg["label"])
        checked.append({"fs": fs, "n_features": len(fs["features"]) + len(hr or [])})
    if len(set(labels)) != len(labels):
        raise ValueError("config labels must be unique")
    return checked


def _running_entry(cfg: dict, info: dict, n_folds: int) -> dict:
    """The entry of the running config. It has the same keys as a finished one; values not known yet are None."""
    return {"config_label": cfg["label"], "feature_set": cfg["feature_set"], "train_cut": cfg["train_cut"],
            "tune_metric": "balanced_accuracy", "n_features": info["n_features"],
            "hr_excess": info["fs"]["hr_excess"], "n_folds": n_folds, "scored_rows": None,
            "models": {}, "partial": True}


def run_grid(table: pd.DataFrame, split: pd.DataFrame, configs: list[dict], name: str,
             n_jobs: int = 5) -> list[dict]:
    """cv_evaluate for each config; returns one result per config (the cv_evaluate result plus config_label,
    feature_set and partial).

    A config is {"label": str, "feature_set": one of pre, pre_d3, all, all_d3, "train_cut": "cut_square",
    "cut_arousal" or None, "models": dict}. All configs are checked (_check_grid) before any fit, so a bad one
    stops the grid with nothing fitted or saved. Every config is tuned on balanced accuracy (D7). After every
    model, the results so far (the finished configs and the models of the running one) go to
    reports/<name>.json and reports/<name>.md, so a crash keeps the models that finished. The md is written
    again after each config. A failed write never stops the grid. Labels must be unique.
    """
    checked = _check_grid(table, split, configs)
    n_folds = len(_fold_names(split))
    results = []
    for cfg, info in zip(configs, checked):
        running = _running_entry(cfg, info, n_folds)
        res = cv_evaluate(table, split, info["fs"]["features"], cfg["models"], train_cut=cfg["train_cut"],
                          n_jobs=n_jobs, tune_metric="balanced_accuracy", hr_excess=info["fs"]["hr_excess"],
                          on_model_done=_model_saver(results, running, name))
        results.append({**res, "config_label": cfg["label"], "feature_set": cfg["feature_set"], "partial": False})
        _try_save(results, name)
    return results


def load_grid(name: str) -> list[dict]:
    """The finished configs of a run_grid save, reports/<name>.json, as run_grid returned them (the entries with
    partial False). After a crash this gives the configs that finished, so pick_final can run without a re-fit. Reads
    the JSON only, from REPORTS. ValueError when no config has finished."""
    saved = json.loads((REPORTS / f"{name}.json").read_text(encoding="utf-8"))
    finished = [cfg for cfg in saved if cfg.get("partial") is False]
    if not finished:
        raise ValueError("no finished config in the saved grid")
    return finished


# ---------------------------------------------------------------------------
# 12c. Step 4c: tuning, the pick, the refit and the saved model, and the one test
# ---------------------------------------------------------------------------
# Five families tuned on pre_d3 (83 settings), one pick by the one-standard-error rule, the chosen setting refitted
# on every fold person and saved under data/ (never reports/), then the test part scored once. Everything that
# leaves this section is a metric, a count (k-suppressed) or a name. Nothing prints.
_TUNING_ORDER = ("logistic_regression", "random_forest", "hist_gradient_boosting", "small_mlp", "rbf_svm")
_PICK_RULE = ("Best candidate per family by mean balanced accuracy (errored candidates skipped, ties to the first); "
              "the family whose best is highest is the best, the families whose best lies within one standard error "
              "of it (its fold std over the square root of the number of scored folds) are eligible, and the eligible "
              "family with the smallest model (size_kb) is chosen, ties to the higher mean.")
_NO_VALID = "no valid candidate"
_MODEL_COLUMNS = ["family", "candidate", "balanced_accuracy", "f1_class1", "roc_auc", "threshold",
                  "scheduled bal. acc", "realistic bal. acc", "FP high motion", "FP low motion", "size_kb",
                  "latency_ms", "within noise", "chosen"]
_TEST_ROWS = (("main (cut rows)", "main"), ("scheduled only", "scheduled_only"),
              ("realistic (all labelled)", "realistic"), ("arousal cut", "arousal_cut_scores"))
_TEST_COLUMNS = ("balanced accuracy", "F1 class 1", "ROC-AUC", "PR-AUC", "FP high motion", "FP low motion")


def _make_pipe(model, features: list, hr: list | None = None, motion: list | None = None):
    """The pipeline of one fit: the HrExcess step when hr is given, then the preprocessor over the features (and
    the <hr>_excess columns), then a clone of model. _fit_fold builds its pipeline here."""
    from sklearn.base import clone
    from sklearn.pipeline import Pipeline

    steps, cols = [], list(features)
    if hr is not None:
        steps.append(("hr_excess", HrExcess(hr, motion)))
        cols += [f"{h}_excess" for h in hr]
    return Pipeline([*steps, ("prep", build_preprocessor(cols, [])), ("model", clone(model))])


def tuning_spaces(seed: int = 42) -> dict:
    """family -> {candidate label: unfitted estimator}: the 83 settings of the step 4c tuning, the same on every call.
    Labels are unique within a family and never hold "|". LogisticRegression takes l1_ratio, not penalty (penalty
    is deprecated since sklearn 1.8): 0 is the L2 penalty, 1 the L1 one, with the saga solver."""
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.neural_network import MLPClassifier
    from sklearn.svm import SVC

    logistic = {f"l2 C={c:g}": LogisticRegression(l1_ratio=0.0, C=c, class_weight="balanced", max_iter=5000,
                                                  random_state=seed)
                for c in (0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1, 3, 10)}
    logistic.update({f"l1 C={c:g}": LogisticRegression(l1_ratio=1.0, solver="saga", C=c, class_weight="balanced",
                                                       max_iter=5000, random_state=seed)
                     for c in (0.01, 0.03, 0.1, 0.3, 1)})
    rbf = {f"C={c:g} gamma={g:g}": CalibratedClassifierCV(
               SVC(C=c, gamma=g, kernel="rbf", class_weight="balanced", random_state=seed),
               cv=3, method="sigmoid", ensemble=False)
           for c in (0.3, 1, 3, 10) for g in (0.003, 0.01, 0.03)}
    forest = {}
    for depth in (6, 12, None):
        for leaf in (5, 20, 50):
            for feat in ("sqrt", 0.3):
                label = f"depth={'none' if depth is None else depth} leaf={leaf} feat={feat}"
                forest[label] = RandomForestClassifier(n_estimators=300, max_depth=depth, min_samples_leaf=leaf,
                                                       max_features=feat, class_weight="balanced", n_jobs=2,
                                                       random_state=seed)
    boosting = {}
    for lr in (0.03, 0.1):
        for leaves in (7, 15, 31):
            for leaf in (20, 100):
                for l2 in (0.0, 1.0):
                    label = f"lr={lr:g} leaves={leaves} leaf={leaf} l2={l2:g}"
                    boosting[label] = HistGradientBoostingClassifier(
                        learning_rate=lr, max_iter=200, max_leaf_nodes=leaves, min_samples_leaf=leaf,
                        l2_regularization=l2, early_stopping=False, class_weight="balanced", random_state=seed)
    mlp = {}
    for sizes in ((32,), (64, 32), (128, 64)):
        for alpha in (1e-4, 1e-3, 1e-2, 1e-1, 1.0):
            label = f"h={'-'.join(str(n) for n in sizes)} alpha={alpha:g}"
            mlp[label] = MLPClassifier(hidden_layer_sizes=sizes, alpha=alpha, max_iter=500, early_stopping=True,
                                       random_state=seed)
    return {"logistic_regression": logistic, "rbf_svm": rbf, "random_forest": forest,
            "hist_gradient_boosting": boosting, "small_mlp": mlp}


def tuning_configs(feature_set_name: str = "pre_d3", seed: int = 42) -> list[dict]:
    """One run_grid config per family, in _TUNING_ORDER: rbf_svm last, as the slowest."""
    spaces = tuning_spaces(seed)
    return [{"label": family, "feature_set": feature_set_name, "train_cut": "cut_square", "models": spaces[family]}
            for family in _TUNING_ORDER]


def tuned_estimator(family: str, candidate: str, seed: int = 42):
    """The unfitted estimator of one setting of tuning_spaces. KeyError names the family or the candidate only."""
    spaces = tuning_spaces(seed)
    if family not in spaces:
        raise KeyError(f"unknown family {family!r}")
    if candidate not in spaces[family]:
        raise KeyError(f"unknown candidate {candidate!r} in family {family!r}")
    return spaces[family][candidate]


def _scored(models: dict) -> list:
    """(label, result) of the candidates that scored, in order: no error and a balanced accuracy mean."""
    return [(name, res) for name, res in models.items()
            if "error" not in res and res["balanced_accuracy"]["mean"] is not None]


def _best_entry(label: str, res: dict, eligible: bool) -> dict:
    return {"candidate": label, "balanced_accuracy": res["balanced_accuracy"],
            "f1_class1": res["f1_class1"]["mean"], "roc_auc": res["roc_auc"]["mean"],
            "threshold": res["threshold"], "size_kb": res["size_kb"], "latency_ms": res["latency_ms_per_sample"],
            "fp_high_motion": res["false_positive_rate_high_motion"],
            "fp_low_motion": res["false_positive_rate_low_motion"],
            "scheduled_balanced_accuracy": res["scheduled_only"]["balanced_accuracy"],
            "realistic_balanced_accuracy": res["realistic"]["balanced_accuracy"], "eligible": eligible}


def pick_final(grid_results: list) -> dict:
    """The one-standard-error pick over the tuning grid (run_grid output of tuning_configs). Aggregates only.

    Per family: the candidate with the highest mean balanced accuracy (ties to the first, errors skipped). The best
    family is the one whose best is highest (ties to the first). se is its std over the square root of the folds
    that have a score (its per_fold; cfg n_folds when per_fold is absent), and 0 when the std is None or fewer than
    two folds have a score. Eligible: the family bests with a mean >= best mean - se. Chosen: the eligible family
    with the smallest size_kb, ties to the higher mean. A family with no valid candidate is listed as an error and
    never chosen. ValueError when no family has a valid candidate.
    """
    bests = {}
    for cfg in grid_results:
        scored = _scored(cfg["models"])
        if scored:
            label, res = max(scored, key=lambda item: item[1]["balanced_accuracy"]["mean"])
            bests[cfg["config_label"]] = (label, res, cfg["n_folds"])
    if not bests:
        raise ValueError("no family has a valid candidate")
    top_family = max(bests, key=lambda f: bests[f][1]["balanced_accuracy"]["mean"])
    top_label, top_res, n_folds = bests[top_family]
    top_mean, top_std = top_res["balanced_accuracy"]["mean"], top_res["balanced_accuracy"]["std"]
    per_fold = top_res["balanced_accuracy"].get("per_fold")
    n_scored = n_folds if per_fold is None else sum(x is not None for x in per_fold)
    se = float(top_std) / float(np.sqrt(n_scored)) if top_std is not None and n_scored >= 2 else 0.0
    eligible = {f: b[1]["balanced_accuracy"]["mean"] >= top_mean - se for f, b in bests.items()}
    chosen = min((f for f in bests if eligible[f]),
                 key=lambda f: (bests[f][1]["size_kb"], -bests[f][1]["balanced_accuracy"]["mean"]))
    family_best = {}
    for cfg in grid_results:
        family = cfg["config_label"]
        if family in bests:
            label, res, _ = bests[family]
            family_best[family] = _best_entry(label, res, eligible[family])
        else:
            family_best[family] = {"error": _NO_VALID}
    label, res, _ = bests[chosen]
    return {"rule": _PICK_RULE, "se": se,
            "best": {"family": top_family, "candidate": top_label},
            "chosen": {"family": chosen, "candidate": label, "threshold": res["threshold"],
                       "balanced_accuracy": res["balanced_accuracy"]["mean"], "size_kb": res["size_kb"]},
            "family_best": family_best}


def _check_pick(grid_results: list, pick: dict) -> None:
    """The pick must be the one pick_final makes of these results."""
    if pick != pick_final(grid_results):
        raise ValueError("the pick does not come from these grid results")


def model_comparison_table(grid_results: list, pick: dict) -> pd.DataFrame:
    """One row per family's best candidate, sorted by its mean balanced accuracy, families with no valid candidate
    last. within noise is the eligible flag; chosen marks the family pick_final chose. Aggregates only."""
    _check_pick(grid_results, pick)
    chosen = pick["chosen"]["family"]
    rows = []
    for family, best in pick["family_best"].items():
        if "error" in best:
            rows.append({"family": family, "candidate": _NO_VALID, "within noise": False, "chosen": False,
                         "_sort": np.nan})
            continue
        rows.append({"family": family, "candidate": best["candidate"],
                     "balanced_accuracy": _pm(best["balanced_accuracy"]), "f1_class1": best["f1_class1"],
                     "roc_auc": best["roc_auc"], "threshold": best["threshold"],
                     "scheduled bal. acc": _shown(best["scheduled_balanced_accuracy"]),
                     "realistic bal. acc": _shown(best["realistic_balanced_accuracy"]),
                     "FP high motion": _shown(best["fp_high_motion"]),
                     "FP low motion": _shown(best["fp_low_motion"]),
                     "size_kb": best["size_kb"], "latency_ms": best["latency_ms"],
                     "within noise": best["eligible"], "chosen": family == chosen,
                     "_sort": best["balanced_accuracy"]["mean"]})
    table = pd.DataFrame(rows, columns=[*_MODEL_COLUMNS, "_sort"])
    table = table.sort_values("_sort", ascending=False, na_position="last", kind="stable")
    return table[_MODEL_COLUMNS].reset_index(drop=True)


def write_model_comparison(grid_results: list, pick: dict, name: str = "model_comparison") -> tuple[Path, Path]:
    """reports/<name>.json (the pick, via save_report) and reports/<name>.md (the rule, the best and the chosen
    setting, and the comparison table). Both are atomic. The table is built first, so a pick that does not match
    the results writes nothing."""
    table = model_comparison_table(grid_results, pick)
    best, chosen = pick["best"], pick["chosen"]
    lines = [f"# Model comparison: {name}", "", pick["rule"], "",
             f"- standard error (se): {round(pick['se'], 4)}",
             f"- best: {best['family']} / {best['candidate']}",
             f"- chosen: {chosen['family']} / {chosen['candidate']} (balanced accuracy {chosen['balanced_accuracy']}, "
             f"size {chosen['size_kb']} KB, threshold {chosen['threshold']})", "", *_md_table(table)]
    json_path = save_report(pick, name)
    md_path = _write_atomic(REPORTS / f"{name}.md", "\n".join(lines) + "\n")
    return json_path, md_path


def fit_final(table: pd.DataFrame, split: pd.DataFrame, feature_set_name: str, estimator, threshold: float,
              train_cut: str | None = "cut_square", high_motion_col: str = "motion_active_frac_pre") -> dict:
    """The chosen setting refitted on every person of the fold parts, never the test part.

    Training rows: the labelled rows of the fold people, in train_cut (every labelled row when None). The test rows
    are dropped before any mask is built, so their features and labels are never read. threshold is the
    one chosen in CV; it must be in (0, 1). motion_p75 and motion_ceiling are over the training rows, as in
    _motion_rates. train_groups is the sorted list of the person ids of the training rows: test_evaluate refuses a
    test person among them. It lives in the saved file only; final_summary leaves it out. ValueError when the split
    does not match the table (_check_people) or the threshold is outside (0, 1).
    """
    if train_cut not in _TRAIN_CUTS:
        raise ValueError(f"train_cut must be one of {_TRAIN_CUTS}")
    if not 0 < threshold < 1:
        raise ValueError("threshold must be in (0, 1)")
    _check_people(table, split)
    fold_rows = table.loc[_part_of(table, split).isin(_fold_names(split))]  # the test rows are dropped here
    train_rows = fold_rows.loc[fold_rows["label_high"].notna() if train_cut is None
                               else _cut_rows(fold_rows, train_cut)]
    if train_rows.empty:
        raise ValueError("no training rows")
    fs = feature_set(table.columns, feature_set_name)
    features = fs["features"]
    hr, motion = _excess_columns(features, fs["hr_excess"])
    pipe = _make_pipe(estimator, features, hr, motion)
    pipe.fit(train_rows[features], train_rows["label_high"].astype(int).to_numpy())
    has_motion = high_motion_col in table.columns
    p75, ceiling = float("nan"), False
    if has_motion:
        motion_train = train_rows[high_motion_col].astype(float)
        p75 = float(motion_train.quantile(0.75))
        ceiling = bool(p75 == motion_train.max())
    return {"pipe": pipe, "features": list(features), "feature_set": feature_set_name, "threshold": float(threshold),
            "hr_excess": bool(fs["hr_excess"]), "n_train_rows": len(train_rows),
            "n_train_people": int(train_rows["group_id"].nunique()),
            "train_groups": sorted({int(g) for g in train_rows["group_id"]}),
            "motion_col": high_motion_col if has_motion else None, "motion_p75": p75, "motion_ceiling": ceiling}


def _check_final(final) -> None:
    if not isinstance(final, dict) or not {"pipe", "features", "threshold", "motion_col", "train_groups"} <= set(final):
        raise ValueError("final must be the result of fit_final")


def save_final(final: dict, path, data_dir=DATA_DIR) -> dict:
    """Writes a fit_final result with joblib to path, under data_dir and never under reports/. The parent folder is
    created. The file goes through a temp file in the same folder and then os.replace, so a failed write leaves the
    old file whole and no temp file behind. Returns the size only."""
    import joblib

    p = _data_path(path, data_dir, "a model file")
    _check_final(final)
    p.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=p.parent, prefix=f".{p.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as fh:
            joblib.dump(final, fh)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, p)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    return {"size_kb": round(p.stat().st_size / 1024, 1)}


def load_final(path, data_dir=DATA_DIR) -> dict:
    """Reads a model file written by save_final, with the same path checks."""
    import joblib

    final = joblib.load(_data_path(path, data_dir, "a model file"))
    _check_final(final)
    return final


def final_summary(final: dict, pick: dict) -> dict:
    """The saved model in names and counts: family and candidate (from pick), feature set, the feature count with
    the HR excess columns, the threshold, the training counts (k-suppressed) and the size of the fitted pipeline.
    No motion value (motion_p75 is one) and no parameters."""
    hr_cols = final["pipe"].named_steps["hr_excess"].hr_cols_ if final["hr_excess"] else []
    return {"family": pick["chosen"]["family"], "candidate": pick["chosen"]["candidate"],
            "feature_set": final["feature_set"], "n_features": len(final["features"]) + len(hr_cols),
            "hr_excess": final["hr_excess"], "threshold": final["threshold"],
            "n_train_rows": _count(final["n_train_rows"]), "n_train_people": _count(final["n_train_people"]),
            "size_kb": round(len(pickle.dumps(final["pipe"])) / 1024, 1)}


# The keys of a fit_final result that the export keeps: an allow-list, so a new key stays out until it is added here.
# train_groups (the training person ids) and motion_p75 (a quantile of the training motion, which final_summary leaves
# out too) are not in it.
EXPORT_KEYS = ("pipe", "features", "feature_set", "threshold", "hr_excess", "n_train_rows", "n_train_people",
               "motion_col", "motion_ceiling")
EXPORT_MODEL = "model/step4_final.joblib"


def _card_type_name(value) -> str:
    if isinstance(value, list):
        return f"list of {len(value)} {type(value[0]).__name__}" if value else "list"
    return type(value).__name__


def _model_card(kept: dict, versions: dict) -> str:
    """MODEL_CARD.md for the kept keys only: their types, the pipeline steps, how to load and score, the features in
    order, the threshold, the versions and the privacy note. It names no value of a dropped key."""
    steps = getattr(kept["pipe"], "steps", None)
    layout = (" -> ".join(f"{name} ({type(est).__name__})" for name, est in steps) if steps
              else type(kept["pipe"]).__name__)
    key_rows = "\n".join(f"| `{k}` | {_card_type_name(v)} |" for k, v in kept.items())
    version_rows = "\n".join(f"- {name} {v}" for name, v in versions.items())
    return f"""# Model card: step 4 final model

Predicts high vs low arousal from smartwatch features. Class 1 = high arousal (arousal > 50), class 0 = low arousal.
Tuning, scores and the exertion check: `results_report.md`.

## What the file holds

`{EXPORT_MODEL}` is a joblib file with a dict of these keys:

| key | type |
|---|---|
{key_rows}

Pipeline: {layout}.

## How to load

```python
import sys
sys.path.insert(0, "<project>/src")  # HrExcess (used when hr_excess is true) is defined in safe_ml.py
import joblib
bundle = joblib.load("{EXPORT_MODEL}")
```

## How to score

```python
proba = bundle["pipe"].predict_proba(X)[:, 1]  # X: pandas DataFrame with the columns in bundle["features"]
high = proba >= bundle["threshold"]             # threshold {kept["threshold"]:g} on the class-1 probability
```

The `*_excess` columns are made inside the pipeline. X holds only the features listed below.

## Features ({len(kept["features"])}, in order)

{", ".join(kept["features"])}

## Versions (project venv)

{version_rows}

## Privacy and limits

- `train_groups` (training participant IDs) and `motion_p75` (a quantile of training motion) were removed.
  The file holds fitted parameters only (medians, scaler means, regression weights) and counts. No rows, no IDs.
- The `*_pdev` features are deviations from each person's baseline. In this project that baseline uses the person's
  whole data (retrospective), so it cannot be computed live as it stands.
"""


def export_model_bundle(model_path, report_path, out_zip, data_dir=DATA_DIR) -> str:
    """The shareable bundle of the saved final model, written to out_zip: model/step4_final.joblib (only the EXPORT_KEYS
    of a fit_final result), results_report.md (a copy of the report, unchanged) and MODEL_CARD.md. The model file must
    be under data_dir and the report under reports/. out_zip must be neither under data_dir nor under reports/
    (ValueError otherwise). The zip goes through a temp file and then os.replace. Returns one line: the zip path and
    the kept key names. No value is returned."""
    import joblib
    import sklearn

    model = _data_path(model_path, data_dir, "a model file")
    report = Path(report_path).resolve()
    if REPORTS.resolve() not in report.parents:
        raise ValueError("the report to copy must be under reports/")
    out = Path(out_zip).resolve()
    if {Path(data_dir).resolve(), REPORTS.resolve()} & set(out.parents):
        raise ValueError("the bundle is never written under data/ or reports/")
    final = joblib.load(model)
    _check_final(final)
    missing = [k for k in EXPORT_KEYS if k not in final]
    if missing:
        raise ValueError(f"the model file lacks keys: {missing}")
    kept = {k: final[k] for k in EXPORT_KEYS}
    arrays = [k for k, v in kept.items() if isinstance(v, (np.ndarray, pd.DataFrame, pd.Series))]
    if arrays:
        raise ValueError(f"keys hold arrays, not values: {arrays}")
    versions = {"python": platform.python_version(), "scikit-learn": sklearn.__version__, "numpy": np.__version__,
                "pandas": pd.__version__, "joblib": joblib.__version__}
    buf = io.BytesIO()
    joblib.dump(kept, buf)
    card = _model_card(kept, versions)
    out.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=out.parent, prefix=f".{out.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as fh, zipfile.ZipFile(fh, "w", zipfile.ZIP_DEFLATED) as zf:
            zf.writestr(EXPORT_MODEL, buf.getvalue())
            zf.writestr("results_report.md", report.read_bytes())
            zf.writestr("MODEL_CARD.md", card)
        os.replace(tmp, out)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    return f"{out} | kept keys: {', '.join(kept)}"


def test_evaluate(table: pd.DataFrame, split: pd.DataFrame, final: dict, report_name: str = "step5_test",
                  force: bool = False) -> dict:
    """The one test: the saved model on the test part, labelled rows only. Nothing is written here; the caller saves
    the result. Refuses (RuntimeError) when reports/<report_name>.json exists, unless force.

    Checks first, all before the report refusal: final from fit_final, the split against the table (_check_people),
    no test person among final's train_groups (ValueError with the count), at least one labelled test row, and finite
    probabilities. main is the square cut (cut_square rows), scheduled_only the SCHEDULED ones of them, realistic
    every labelled test row and arousal_cut_scores the arousal cut. A scope under K rows, or with a confusion cell in
    1..K-1, is suppressed (_pooled_k). The motion rates use the motion_p75 and motion_ceiling of final, through
    _motion_rates. baseline_always_high is always-high: a balanced accuracy of 0.5, and its F1 of class 1 on the main
    rows only when both classes there have at least K rows.
    """
    _check_final(final)
    _check_people(table, split)
    part = _part_of(table, split)
    test = (part == _TEST) & table["label_high"].notna()
    if not test.any():
        raise ValueError("no labelled test rows")
    test_people = {int(g) for g in split.loc[split["part"] == _TEST, "group_id"]}
    n_overlap = len(test_people & set(final["train_groups"]))
    if n_overlap:
        raise ValueError(f"test people overlap the model's training people: {n_overlap}")
    frame = table.loc[test]
    proba = final["pipe"].predict_proba(frame[final["features"]])[:, 1]
    n_bad = int((~np.isfinite(proba)).sum())
    if n_bad:
        raise ValueError(f"the model gave non-finite probabilities: {n_bad} rows")
    if (REPORTS / f"{report_name}.json").exists() and not force:
        raise RuntimeError("the test set was already evaluated")
    has_motion = final["motion_col"] is not None
    v = pd.DataFrame({"y": frame["label_high"].astype(int).to_numpy(), "proba": proba,
                      "cut": _cut_rows(table, "cut_square")[test].to_numpy(),
                      "cut_arousal": _cut_rows(table, "cut_arousal")[test].to_numpy(),
                      "source": frame["source"].to_numpy(),
                      "motion": frame[final["motion_col"]].astype(float).to_numpy() if has_motion else np.nan,
                      "fold": 0, "p75": final["motion_p75"], "ceiling": final["motion_ceiling"]})
    threshold = final["threshold"]
    main = v[v["cut"]]
    arousal = v[v["cut_arousal"]]
    scheduled = main[main["source"] == _SCHEDULED]
    n_pos, n_neg = int((main["y"] == 1).sum()), int((main["y"] == 0).sum())
    always_high_f1 = (_pooled(main.assign(proba=1.0), 0.5)["f1_class1"] if min(n_pos, n_neg) >= K
                      else _suppressed())  # F1 of always-high is 2 * positives / (2 * positives + negatives)
    return {
        "n_people": _count(int(table.loc[part == _TEST, "group_id"].nunique())),
        "scored_rows": {"main": _count(len(main)), "realistic": _count(len(v)), "arousal_cut": _count(len(arousal))},
        "main": _pooled_k(main, threshold),
        "confusion_matrix": _confusion(main["y"].to_numpy(), main["proba"].to_numpy(), threshold),
        "scheduled_only": _pooled_k(scheduled, threshold),
        "realistic": _pooled_k(v, threshold),
        "arousal_cut_scores": _pooled_k(arousal, threshold),
        **_motion_rates(v, threshold, has_motion),
        "baseline_always_high": {"balanced_accuracy": 0.5, "f1_class1": always_high_f1},
    }


def test_table(test_scores: dict) -> pd.DataFrame:
    """The test result as a table: one row per scope of test_evaluate and the always-high baseline, with balanced
    accuracy, F1 of class 1, ROC-AUC and PR-AUC. The false-positive rates are for the main rows (cut class-0 rows),
    so only the main row holds them. A suppressed value reads "<10", as in split_report_table."""
    def cells(block: dict, *extra) -> tuple:
        return (tuple(_split_cell(block[m]) for m in ("balanced_accuracy", "f1_class1", "roc_auc", "pr_auc"))
                + tuple(_split_cell(x) for x in extra))

    fp_high, fp_low = test_scores["false_positive_rate_high_motion"], test_scores["false_positive_rate_low_motion"]
    rows = {label: cells(test_scores[key], *((fp_high, fp_low) if key == "main" else (None, None)))
            for label, key in _TEST_ROWS}
    base = test_scores["baseline_always_high"]
    rows["baseline (always high)"] = cells({"balanced_accuracy": base["balanced_accuracy"],
                                            "f1_class1": base["f1_class1"], "roc_auc": None, "pr_auc": None},
                                           None, None)
    return _frame(rows, "scope", _TEST_COLUMNS)


# ---------------------------------------------------------------------------
# 13. Step 6 (side experiment, cross-validation only): a deviation detector
# ---------------------------------------------------------------------------
# Class 1 = arousal outside the neutral band (< 40 or > 60), class 0 = arousal in [40, 60]. Valence is never read.
# Variant a leaves exact-50 answers out (D5); variant b keeps them as class 0. The test people are dropped before
# anything else, so nothing here is ever fitted or scored on them; the final Step 4 model is not touched. Features:
# pre_d3, and with "abs" also the absolute person-centred heart-rate and motion features (|x_pdev|) plus the absolute
# person-centred heart rate in excess of motion. Same retrospective-baseline caveat as D3. Nothing prints.
_DEV_BAND = (40, 60)
_DEV_VARIANTS = (("a_exclude_50", False), ("b_50_as_neutral", True))  # (name, keep exact 50 as class 0)
_DEV_ABS_PREFIXES = ("hrm_v1_", "ppg_", "motion_")  # the heart-rate and motion _pdev columns of D3
_DEV_TAILS = ("low", "high", "neutral")
_DEV_COLUMNS = ("variant", "model", "balanced accuracy", "ROC-AUC", "PR-AUC", "F1 class 1", "threshold",
                "recall low tail (<40)", "recall high tail (>60)", "FP neutral", "FP high motion", "FP low motion",
                "size_kb")
_DEV_VERDICT_TODO = "_To be written after the run, from the numbers above._"


def prepare_step6(df: pd.DataFrame, keep_50: bool, coverage_min: float = 0.8) -> tuple[pd.DataFrame, dict]:
    """The deviation label and the D4 coverage drop. Returns the kept rows (index reset) and the counts.

    label_dev: 1 when arousal < 40 or > 60, 0 when arousal is in [40, 60]. Arousal exactly 50 is NaN (dropped) unless
    keep_50, then 0. A missing arousal is dropped. dev_tail is "low" (< 40), "high" (> 60) or "neutral"; is_50 marks
    the exact-50 rows. Then a row is dropped for poor coverage, with the rule of prepare_step4. Valence is not read.
    """
    out = df.copy()
    a = out["arousal"].astype(float)
    low, high = (a < _DEV_BAND[0]).to_numpy(), (a > _DEV_BAND[1]).to_numpy()
    neutral = a.between(*_DEV_BAND).to_numpy()
    is_50 = (a == 50).to_numpy()
    label = np.full(len(out), np.nan)
    label[low | high] = 1.0
    label[neutral] = 0.0
    if not keep_50:
        label[is_50] = np.nan
    out["label_dev"] = label
    out["dev_tail"] = np.where(low, "low", np.where(high, "high", "neutral"))
    out["is_50"] = is_50
    labelled = out["label_dev"].notna().to_numpy()
    poor = np.zeros(len(out), dtype=bool)
    for f in _coverage_fails(out, coverage_min).values():
        poor |= f
    keep = labelled & ~poor
    counts = {"rows_in": _count(len(out)), "dropped_label_nan": _count(int((~labelled).sum())),
              "dropped_coverage": _count(int((labelled & poor).sum())), "rows_out": _count(int(keep.sum()))}
    return out.loc[keep].reset_index(drop=True), counts


class AbsDeviation(BaseEstimator, TransformerMixin):
    """Distance from the person's usual level, for a two-sided target.

    transform adds <c>_abs = |c| for each column of abs_cols (person-centred _pdev columns), and, for each column h of
    hr_cols, <h>_excess_abs = |h - predicted h|, where the prediction is a linear regression of h on motion_cols fitted
    in fit (an inner HrExcess, so on the training rows only). With person-centred h and motion this is the absolute
    person-centred heart rate in excess of motion. hr_cols may be empty (no excess columns then).
    """

    def __init__(self, abs_cols=(), hr_cols=(), motion_cols=()):
        self.abs_cols = abs_cols
        self.hr_cols = hr_cols
        self.motion_cols = motion_cols

    @staticmethod
    def new_names(abs_cols, hr_cols) -> list[str]:
        return [f"{c}_abs" for c in abs_cols] + [f"{h}_excess_abs" for h in hr_cols]

    def fit(self, X, y=None):
        if not isinstance(X, pd.DataFrame):
            raise TypeError("AbsDeviation works on a pandas DataFrame: the columns are named")
        if not list(self.abs_cols) and not list(self.hr_cols):
            raise ValueError("AbsDeviation needs at least one column")
        self.excess_ = (HrExcess(list(self.hr_cols), list(self.motion_cols)).fit(X) if list(self.hr_cols)
                        else None)
        return self

    def transform(self, X):
        from sklearn.exceptions import NotFittedError

        if not hasattr(self, "excess_"):
            raise NotFittedError("this AbsDeviation is not fitted yet")
        if not isinstance(X, pd.DataFrame):
            raise TypeError("AbsDeviation works on a pandas DataFrame: the columns are named")
        out = X.copy()
        for c in self.abs_cols:
            out[f"{c}_abs"] = X[c].astype(float).abs()
        if self.excess_ is not None:
            ex = self.excess_.transform(X)
            for h in self.hr_cols:
                out[f"{h}_excess_abs"] = ex[f"{h}_excess"].abs()
        return out


def step6_columns(features: list) -> dict:
    """The column lists of step 6 for a pre_d3 feature list: hr and motion (the HrExcess step of D3), abs_cols (the
    _pdev columns of the heart-rate and motion features), hr_pdev and motion_pdev (the person-centred columns of the
    excess-of-motion regression). ValueError when no heart-rate or motion _pdev column is there."""
    hr, motion = _excess_columns(features, True)
    present = set(features)
    abs_cols = [c for c in features if c.endswith("_pdev") and c.startswith(_DEV_ABS_PREFIXES)]
    hr_pdev = [f"{h}_pdev" for h in hr if f"{h}_pdev" in present]
    motion_pdev = [f"{m}_pdev" for m in motion if f"{m}_pdev" in present]
    if not abs_cols or not hr_pdev or not motion_pdev:
        raise ValueError("step 6 needs heart-rate and motion _pdev columns: run add_person_baseline first")
    return {"hr": hr, "motion": motion, "abs_cols": abs_cols, "hr_pdev": hr_pdev, "motion_pdev": motion_pdev}


def step6_models(seed: int = 42) -> dict:
    """name -> (unfitted estimator, uses the abs features). The final model's setting (logistic regression L1 C=0.1)
    with and without the abs features, and one default-ish gradient boosting with them."""
    from sklearn.ensemble import HistGradientBoostingClassifier

    lr = tuned_estimator("logistic_regression", "l1 C=0.1", seed)
    return {"lr_l1_C0.1": (lr, False),
            "lr_l1_C0.1_abs": (lr, True),
            "hgb_abs": (HistGradientBoostingClassifier(class_weight="balanced", random_state=seed), True)}


def _dev_pipe(model, cols: dict, features: list, use_abs: bool):
    """HrExcess (as in D3), then AbsDeviation when use_abs, then the preprocessor and a clone of model."""
    from sklearn.base import clone
    from sklearn.pipeline import Pipeline

    steps = [("hr_excess", HrExcess(cols["hr"], cols["motion"]))]
    names = list(features) + [f"{h}_excess" for h in cols["hr"]]
    if use_abs:
        steps.append(("abs_dev", AbsDeviation(cols["abs_cols"], cols["hr_pdev"], cols["motion_pdev"])))
        names += AbsDeviation.new_names(cols["abs_cols"], cols["hr_pdev"])
    return Pipeline([*steps, ("prep", build_preprocessor(names, [])), ("model", clone(model))])


def _fit_dev_fold(model, cols: dict, features: list, use_abs: bool, job: dict, keep_pipe: bool) -> dict:
    pipe = _staged("fit", _dev_pipe, model, cols, features, use_abs)
    t0 = time.perf_counter()
    _staged("fit", pipe.fit, job["X_tr"], job["y_tr"])
    fit_s = time.perf_counter() - t0
    proba = _staged("predict", lambda: pipe.predict_proba(job["X_va"])[:, 1])
    if not np.isfinite(proba).all():
        raise _StageError("predict", "ValueError")
    return {"proba": proba, "fit_seconds": fit_s, "pipe": pipe if keep_pipe else None}


def _dev_result(v: pd.DataFrame, n_folds: int, has_motion: bool) -> dict:
    """Scores of one model from its pooled out-of-fold rows v (fold, y, tail, is_50, motion, p75, ceiling, proba)."""
    y, proba = v["y"].to_numpy(), v["proba"].to_numpy()
    threshold = _tuned_threshold(y, proba, "balanced_accuracy")
    per_fold = {name: [] for name in _METRICS}
    for k in range(n_folds):
        f = v[v["fold"] == k]
        scores = _scores(f["y"].to_numpy(), f["proba"].to_numpy(), threshold)
        for name in _METRICS:
            per_fold[name].append(scores[name])
    fired = v["proba"] >= threshold
    neutral = v["y"] == 0

    def rate(rows) -> dict:
        return {"rate": _rate_k(int((fired & rows).sum()), int(rows.sum())), "n_rows": _count(int(rows.sum()))}

    return {"threshold": threshold,
            **{name: _mean_std(per_fold[name]) for name in _METRICS},
            "confusion_matrix": _confusion(y, proba, threshold),
            "recall_low_tail": rate(v["tail"] == "low"),
            "recall_high_tail": rate(v["tail"] == "high"),
            "false_positive_rate_neutral": rate(neutral),
            "false_positive_rate_exact_50": rate(neutral & v["is_50"]) if bool(v["is_50"].any()) else None,
            **_motion_rates(v.assign(cut=True), threshold, has_motion)}


def _dev_baseline(v: pd.DataFrame, n_folds: int) -> dict:
    """Always class 1, per fold: balanced accuracy 0.5, F1 of class 1 and PR-AUC (the class-1 share)."""
    per_fold = {"balanced_accuracy": [], "f1_class1": [], "pr_auc": []}
    for k in range(n_folds):
        f = v[v["fold"] == k]
        scores = _scores(f["y"].to_numpy(), np.ones(len(f)), 0.5)
        for name in per_fold:
            per_fold[name].append(scores[name])
    return {name: _mean_std(values) for name, values in per_fold.items()}


def _dev_shares(v: pd.DataFrame) -> dict:
    """Rows and class / tail shares of the scored CV rows. A count under K is suppressed, and its share with it."""
    n = len(v)

    def share(rows) -> object:
        c = int(rows.sum())
        return _suppressed() if isinstance(_count(c), str) else _ratio(c, n)

    return {"n_rows": _count(n), "n_people": _count(int(v["person"].nunique())),
            "share_class1": share(v["y"] == 1),
            **{f"share_{t}_tail" if t != "neutral" else "share_neutral": share(v["tail"] == t) for t in _DEV_TAILS},
            "share_exact_50": share(v["is_50"])}


def cv_deviation(table: pd.DataFrame, split: pd.DataFrame, features: list, cols: dict, models: dict,
                 n_jobs: int = 5, high_motion_col: str = "motion_active_frac_pre") -> dict:
    """Cross-validated deviation detector over the folds of split (a prepare_step6 table). The test part is never
    read: only fold rows are fitted and scored. Each fold trains on the labelled rows of the other folds and predicts
    its own; the threshold is tuned for balanced accuracy on the pooled out-of-fold rows (D7). A failing model is
    recorded as {"error": <class name>, "stage": ...}, as in cv_evaluate."""
    from joblib import Parallel, delayed

    _check_people(table, split)
    folds = _fold_names(split)
    part = _part_of(table, split)
    label = table["label_dev"]
    labelled = label.notna()
    has_motion = high_motion_col in table.columns
    motion = table[high_motion_col].astype(float) if has_motion else pd.Series(np.nan, index=table.index)
    needed = list(dict.fromkeys([*features, *cols["hr"], *cols["motion"], *cols["abs_cols"], *cols["hr_pdev"],
                                 *cols["motion_pdev"]]))
    jobs = []
    for k, name in enumerate(folds):
        train = part.isin([f for f in folds if f != name]) & labelled
        valid = (part == name) & labelled
        p75 = motion[train].quantile(0.75) if has_motion else np.nan
        top = motion[train].max() if has_motion else np.nan
        jobs.append({"X_tr": table.loc[train, needed], "y_tr": label[train].astype(int).to_numpy(),
                     "X_va": table.loc[valid, needed],
                     "meta": pd.DataFrame({"fold": k, "y": label[valid].astype(int).to_numpy(),
                                           "tail": table.loc[valid, "dev_tail"].to_numpy(),
                                           "is_50": table.loc[valid, "is_50"].astype(bool).to_numpy(),
                                           "person": table.loc[valid, "group_id"].to_numpy(),
                                           "motion": motion[valid].to_numpy(dtype=float),
                                           "p75": float(p75), "ceiling": bool(p75 == top)})})
    allmeta = pd.concat([job["meta"] for job in jobs], ignore_index=True)
    results = {}
    for name, (model, use_abs) in models.items():
        try:
            fits = Parallel(n_jobs=n_jobs)(delayed(_fit_dev_fold)(model, cols, features, use_abs, job, k == 0)
                                           for k, job in enumerate(jobs))
            v = allmeta.assign(proba=np.concatenate([fit["proba"] for fit in fits]))
            scores = _staged("score", _dev_result, v, len(folds), has_motion)
            cost = _staged("cost", _deploy_cost, fits[0]["pipe"], jobs[0]["X_va"])
            n_extra = len(AbsDeviation.new_names(cols["abs_cols"], cols["hr_pdev"])) if use_abs else 0
            results[name] = {**scores, **cost, "abs_features": use_abs,
                             "n_features": len(features) + len(cols["hr"]) + n_extra,
                             "fit_seconds": _safe_round(np.mean([fit["fit_seconds"] for fit in fits]))}
        except Exception as exc:
            results[name] = _failure(exc)
    return {"n_folds": len(folds), "class_shares": _dev_shares(allmeta),
            "baseline_always_class1": _dev_baseline(allmeta, len(folds)), "models": results}


def main_model_context(name: str = "model_comparison") -> dict | None:
    """The final Step 4 model's CV scores, read back from reports/<name>.json (never recomputed). None when absent."""
    path = REPORTS / f"{name}.json"
    if not path.exists():
        return None
    rep = json.loads(path.read_text(encoding="utf-8"))
    chosen = rep["chosen"]
    best = rep["family_best"][chosen["family"]]
    return {"source": f"reports/{name}.json (Step 4c, not recomputed)", "family": chosen["family"],
            "candidate": chosen["candidate"], "task": "high vs low arousal (square cut, exact 50 left out)",
            "balanced_accuracy": best["balanced_accuracy"], "roc_auc": best["roc_auc"], "f1_class1": best["f1_class1"],
            "threshold": best["threshold"], "fp_high_motion": best["fp_high_motion"],
            "fp_low_motion": best["fp_low_motion"]}


def run_step6(raw_d3: pd.DataFrame, split: pd.DataFrame, models: dict | None = None, n_jobs: int = 5,
              seed: int = 42) -> dict:
    """The whole side experiment. raw_d3 is the full feature table after add_person_baseline (before any label drop).
    The test people are removed first (and people the split does not list, counted in people_not_in_split); then each variant (a: exact 50 left out, b: exact 50 as class 0) is prepared
    (prepare_step6) and cross-validated (cv_deviation) with the step6_models. Returns the report (aggregates only)."""
    if split["group_id"].duplicated().any():
        raise ValueError("a person is listed more than once in the split")
    cv_people = split.loc[split["part"] != _TEST, "group_id"]
    # never the test people; people the split lacks (all their rows dropped in Step 4) are not used either
    n_not_in_split = int(raw_d3.loc[~raw_d3["group_id"].isin(split["group_id"]), "group_id"].nunique())
    cv_rows = raw_d3.loc[raw_d3["group_id"].isin(cv_people)].reset_index(drop=True)
    cv_split = split.loc[split["part"] != _TEST].reset_index(drop=True)
    fs = feature_set(cv_rows.columns, "pre_d3")
    features = fs["features"]
    cols = step6_columns(features)
    models = step6_models(seed) if models is None else models
    variants = {}
    for name, keep_50 in _DEV_VARIANTS:
        table, counts = prepare_step6(cv_rows, keep_50)
        variants[name] = {"keep_exact_50": keep_50, "prepare_counts": counts,
                          **cv_deviation(table, cv_split, features, cols, models, n_jobs=n_jobs)}
    return {"experiment": "step6 deviation detector (side experiment, CV only; test people never used)",
            "label": {"class1": f"arousal < {_DEV_BAND[0]} or > {_DEV_BAND[1]}",
                      "class0": f"arousal in [{_DEV_BAND[0]}, {_DEV_BAND[1]}]", "valence": "not used"},
            "tune_metric": "balanced_accuracy", "people_not_in_split": _count(n_not_in_split),
            "features": {"n_pre_d3": len(features) + len(cols["hr"]),
                         "n_abs_added": len(AbsDeviation.new_names(cols["abs_cols"], cols["hr_pdev"])),
                         "abs_columns": AbsDeviation.new_names(cols["abs_cols"], cols["hr_pdev"]),
                         "caveat": "per-person baselines use each person's whole data (retrospective), as in D3"},
            "variants": variants, "main_model_cv": main_model_context()}


def _dev_cell(block):
    """A rate block {"rate", "n_rows"} or a plain value as a table cell."""
    if isinstance(block, dict) and "rate" in block:
        block = block["rate"]
    return _split_cell(block)


def step6_table(report: dict) -> pd.DataFrame:
    """One row per variant and model, then the always-class-1 baseline of each variant. Aggregates only."""
    rows = []
    for vname, var in report["variants"].items():
        for mname, res in var["models"].items():
            if "error" in res:
                rows.append([vname, mname, f"error: {res['error']} ({res['stage']})", *[np.nan] * 10])
                continue
            rows.append([vname, mname, _pm(res["balanced_accuracy"]), res["roc_auc"]["mean"], res["pr_auc"]["mean"],
                         res["f1_class1"]["mean"], res["threshold"], _dev_cell(res["recall_low_tail"]),
                         _dev_cell(res["recall_high_tail"]), _dev_cell(res["false_positive_rate_neutral"]),
                         _dev_cell(res["false_positive_rate_high_motion"]),
                         _dev_cell(res["false_positive_rate_low_motion"]), res["size_kb"]])
        base = var["baseline_always_class1"]
        rows.append([vname, "always class 1", _pm(base["balanced_accuracy"]), 0.5, base["pr_auc"]["mean"],
                     base["f1_class1"]["mean"], np.nan, 1.0, 1.0, 1.0, 1.0, 1.0, np.nan])
    return pd.DataFrame(rows, columns=list(_DEV_COLUMNS))


def _dev_share_lines(report: dict) -> list[str]:
    keys = ("n_rows", "n_people", "share_class1", "share_low_tail", "share_high_tail", "share_neutral",
            "share_exact_50")
    lines = ["| variant | " + " | ".join(keys) + " |", "|" + "---|" * (len(keys) + 1)]
    for vname, var in report["variants"].items():
        sh = var["class_shares"]
        lines.append(f"| {vname} | " + " | ".join(str(_split_cell(sh[k])) for k in keys) + " |")
    return lines


def write_step6_report(report: dict, name: str = "step6_deviation", verdict: list[str] | None = None) -> tuple:
    """reports/<name>.json (the report) and reports/<name>.md (shares, the results table, the main model's CV
    scores for context, and the verdict lines, or a placeholder until they are written)."""
    json_path = save_report(report, name)
    ctx = report.get("main_model_cv")
    feats = report["features"]
    lines = [f"# Step 6: deviation detector ({name})", "",
             "Side experiment, cross-validation only (5 person folds of Step 4a; the test people are never used).",
             f"- Class 1: {report['label']['class1']}; class 0: {report['label']['class0']}; valence not used.",
             "- Variant a: exact-50 answers left out (D5). Variant b: exact-50 answers kept as class 0.",
             f"- Features: pre_d3 ({feats['n_pre_d3']}); the abs models add {feats['n_abs_added']} "
             "|person-centred| heart-rate, motion and HR-excess-over-motion features.",
             f"- Threshold tuned for {report['tune_metric']} on the pooled out-of-fold rows (D7).",
             f"- Caveat: {feats['caveat']}.", "",
             "## Class shares (CV rows)", "", *_dev_share_lines(report), "",
             "## Results", "",
             "Recall per tail = share of the tail's rows that fire. FP = share of neutral-band rows that fire; "
             "high / low motion split at the 75th percentile of motion_active_frac_pre on each fold's training rows "
             "(the Step 4 FP motion metric).", "",
             *_md_table(step6_table(report)), "",
             "## Context: the current main model (high vs low arousal)", ""]
    if ctx is None:
        lines.append("- reports/model_comparison.json not found.")
    else:
        lines += [f"- {ctx['family']} {ctx['candidate']}, {ctx['task']}: CV balanced accuracy "
                  f"{_pm(ctx['balanced_accuracy'])}, ROC-AUC {ctx['roc_auc']}, F1 class 1 {ctx['f1_class1']}, "
                  f"FP high motion {ctx['fp_high_motion']}, FP low motion {ctx['fp_low_motion']}.",
                  f"- Source: {ctx['source']}. A different task and row set: compare with care."]
    lines += ["", "## Verdict", "", *(verdict or [_DEV_VERDICT_TODO])]
    md_path = _write_atomic(REPORTS / f"{name}.md", "\n".join(lines) + "\n")
    return json_path, md_path


# ---------------------------------------------------------------------------
# 14. Step 7: app models (cross-validation only)
# ---------------------------------------------------------------------------
# The models an app can run live: app-lite (the beats and the per-second motion variance the watch sends) and the
# full model on causal window features, each with a running person baseline or a retrospective one. All are scored
# with the Step 4 protocol on the fold people only: the test people are removed first (step7_tables) and never
# fitted, scored or summarised. personal_tuning reads each person's out-of-fold rows in time order. Nothing prints.
# The out-of-fold frame of step7_cv is never saved and never part of run_step7's report.
STEP7_SENSORS = ("ACC", "GYR", "GRAV", "HRM", "HRM_RAW", "PRESSURE", "LIGHT", "PEDOMETER")
# The field-test watch records only Android's cumulative step counter (docs/test-export-format.md, stream stp), so of
# the pedometer only ped_steps_gain_* can be computed live.
APP_FULL_EXCLUDE = ("ped_walking_steps_", "ped_running_steps_", "ped_distance_", "ped_calories_")
# The Galaxy Watch 8 probe (docs/2026-11-25-sensor-probe.md) sends 1 Hz bpm, not the 12.5 Hz HRM stream with masked
# columns, and one pressure value (hPa), not four columns. So app_field drops every HRM feature. It keeps the PPG beat
# features: each ppg_*_pre is a beat timing (peaks with a prominence relative to the signal's own std), so it does not
# depend on the amplitude of the PPG, which differs between watches.
APP_FIELD_EXCLUDE = (*APP_FULL_EXCLUDE, "hrm_", "cov_HRM_pre", "gapmax_HRM_pre_s")
# The pressure column that is the watch's hPa value, as a column-name part. Decided from reports/step7_units.json
# (sensor_level_report, 400 windows): v1 and v4 are hPa (p50 1000.2, IQR 11.35, the same at every quantile), v2 looks like
# altitude in m and v3 like a temperature, so v1 is kept. None would drop every pressure_* feature.
APP_FIELD_PRESSURE_COL = "v1"
_PRESSURE_SUFFIXES = ("_slope_all", "_slope_pre", "_slope_post", "_range_all", "_std_all")  # sf.pressure_features
_SENSOR_PREFIXES =(("motion_linmag_", "ACC"), ("motion_active_frac_", "ACC"), ("motion_gyro_", "GYR"),
                    ("motion_wrist_z_", "GRAV"), ("hrm_", "HRM"), ("ppg_", "HRM_RAW"), ("pressure_", "PRESSURE"),
                    ("light_", "LIGHT"), ("ped_", "PEDOMETER"))
_COVERAGE_SENSOR = re.compile(r"^(?:cov|gapmax)_([A-Z_]+?)_pre(?:_s)?$")
_OOF_COLUMNS = ("group_id", "emotion_ts", "event_idx", "fold", "y", "cut", "proba")
_PERSONAL = ("general", "offset", "threshold", "offset_threshold")
_PERSONAL_PRED = {"general": "general", "offset": "offset_pred", "threshold": "threshold_pred",
                  "offset_threshold": "offset_threshold_pred"}
_STEP7_KEEP = ("final_pre_d3", "app_full", "app_field", "app_lite")  # out-of-fold rows kept for personal_tuning
_STEP7_PROTOCOL = ("Same 5 person folds and protocol as Step 4 (D5, D7). The test people are removed before anything "
                   "else. prepare_step4 drops exact-50 answers and poor whole-window coverage. Each fold trains on the "
                   "cut_square rows of the other folds and is scored on its own rows. The threshold is tuned for balanced "
                   "accuracy on the pooled out-of-fold cut rows. The model is logistic regression, L1, C=0.1 (the Step 4 "
                   "final model), unless a variant says otherwise. Retrospective person baselines (orig_retro, "
                   "causal_retro) use all of a person's windows; running ones (orig_causal, causal_causal) use only "
                   "the earlier windows.")
_STEP7_COLUMNS = ("variant", "n_features", "balanced accuracy", "ROC-AUC", "PR-AUC", "F1 class 1", "threshold",
                  "scheduled bal. acc", "realistic bal. acc", "FP high motion", "FP low motion", "FP post-motion",
                  "size_kb")
_TUNING_COLUMNS = ("model", "N", "tuning variant", "people", "later rows (main)", "bal. acc main",
                   "bal. acc realistic", "gain per fold (mean ± std)", "bootstrap gain p2.5", "bootstrap gain p50",
                   "bootstrap gain p97.5")
_STEP7_VERDICT_TODO = "_To be written after the run, from the numbers above._"
# The Step 7 verdict: one list item per line of the verdict file, verbatim (bullets included). It is passed as the
# verdict argument of write_step7_report; that function's default stays the placeholder.
STEP7_VERDICT = [
    "- Causal features cost nothing: the full model with causal filters and data cut at the moment scores 0.615 "
        "(Step 4 final 0.6115, reproduced exactly). The full feature set can be computed live.",
    "- The running person baseline costs a little for the full set (app_full 0.606) and a lot for app-lite (0.609"
        " with the retrospective baseline, 0.586 with the running one).",
    "- app_field, the set a Galaxy Watch 8 can reproduce (no HRM, total steps only, pressure v1 = hPa), keeps "
        "0.601 ± 0.017 with 66 features: about 0.01 below the final model, within one fold std. It is the recommended"
        " field model.",
    "- App-lite (what the current app sends) is not good enough: 0.586, and it fires on 95% of calm high-motion "
        "windows and 86% of post-motion windows (app_field 83% and 73%, final model 71% and 64%). Exertion false "
        "alarms stay the main weakness for every variant; the app's mute after activity is needed.",
    "- Per-person tuning: an intercept offset fitted on a person's first surveys helps: +0.02 to +0.03 balanced "
        "accuracy for app_field from N = 30 (bootstrap 95% interval just touches 0), +0.03 for the final model from N"
        " = 30 (interval above 0), +0.03 for app-lite from N = 10. A personal threshold hurts at almost every N: do "
        "not use it.",
    "- Limits: thresholds are tuned on pooled out-of-fold rows; the dataset's beats come from our PPG detector, "
        "not Samsung's IBIs; the PPG pulse channel of the Watch 8 is still unmapped; this is cross-validation on the "
        "study population, not a field result.",
]


def feature_sensor(name: str) -> str:
    """The sensor a feature comes from. One trailing _pdev or _excess is stripped first. ValueError for a name with no
    known sensor (the name is a column name, so it may appear in the message)."""
    base = name
    for suffix in ("_pdev", "_excess"):
        if base.endswith(suffix):
            base = base[: -len(suffix)]
            break
    for prefix, sensor in _SENSOR_PREFIXES:
        if base.startswith(prefix):
            return sensor
    match = _COVERAGE_SENSOR.match(base)
    if match and match.group(1) in STEP7_SENSORS:
        return match.group(1)
    raise ValueError(f"feature with no known sensor: {name}")


def app_full_features(features, sensors=None, exclude_prefixes=APP_FULL_EXCLUDE) -> list[str]:
    """The features whose sensor is in sensors (None: every STEP7 sensor) and whose name, without a trailing _pdev,
    starts with none of exclude_prefixes. The order is kept. ValueError for a sensor name that is not in STEP7_SENSORS."""
    if sensors is not None and any(s not in STEP7_SENSORS for s in sensors):
        raise ValueError(f"sensors must be among {list(STEP7_SENSORS)}")
    keep = set(STEP7_SENSORS if sensors is None else sensors)
    out = []
    for c in features:
        base = c[: -len("_pdev")] if c.endswith("_pdev") else c
        if feature_sensor(c) in keep and not base.startswith(tuple(exclude_prefixes)):
            out.append(c)
    return out


def _pressure_part(name: str) -> str | None:
    """The column part <x> of a pressure_<x>_<statistic> feature, with a trailing _pdev stripped; None for any other name.
    ValueError for a pressure_ name whose statistic sf.pressure_features does not make."""
    base = name[: -len("_pdev")] if name.endswith("_pdev") else name
    if not base.startswith("pressure_"):
        return None
    for suffix in _PRESSURE_SUFFIXES:
        if base.endswith(suffix):
            return base[len("pressure_"): -len(suffix)]
    raise ValueError(f"pressure feature with no known statistic: {name}")


def app_field_features(features, pressure_col=APP_FIELD_PRESSURE_COL) -> list[str]:
    """The app_field features: app_full_features over every sensor with APP_FIELD_EXCLUDE, then only the pressure features
    of pressure_col (a column-name part such as "v1", with their _pdev; None drops them all). The order is kept.
    cov_PRESSURE_pre and gapmax_PRESSURE_pre_s stay: they cover the one pressure stream the watch has."""
    out = []
    for c in app_full_features(features, None, APP_FIELD_EXCLUDE):
        part = _pressure_part(c)
        if part is None or (pressure_col is not None and part == pressure_col):
            out.append(c)
    return out


def with_step7(raw: pd.DataFrame, raw7: pd.DataFrame, causal: bool) -> tuple[pd.DataFrame, dict]:
    """A copy of raw (same index and row order) with the step-7 columns of raw7, matched on event_idx.

    fpref_motion_active_frac is raw's motion_active_frac_pre taken before any replacement: the reference motion of the
    FP rates (its name is never a model feature). Every column of sf.APP_LITE_KEYS that raw7 holds is added. With
    causal, each pre-only column that raw and raw7 share (and that is not a row column) takes raw7's causal value. A
    raw row with no raw7 row gets NaN. ValueError when event_idx is not unique in raw7.
    """
    if raw7["event_idx"].duplicated().any():
        raise ValueError("event_idx must be unique in raw7")
    out = raw.copy()
    by_idx = raw7.set_index("event_idx")

    def picked(c: str) -> np.ndarray:
        return by_idx[c].reindex(raw["event_idx"]).to_numpy()

    if "motion_active_frac_pre" in raw.columns:
        out["fpref_motion_active_frac"] = raw["motion_active_frac_pre"].to_numpy(dtype=float)
    else:
        out["fpref_motion_active_frac"] = np.full(len(raw), np.nan)
    lite = [c for c in sf.APP_LITE_KEYS if c in raw7.columns]
    for c in lite:
        out[c] = picked(c)
    replaced = []
    if causal:
        replaced = [c for c in raw.columns
                    if c in raw7.columns and sf.PRE_ONLY.search(c) and c not in _ROW_COLUMNS]
        for c in replaced:
            out[c] = picked(c)
    matched = int(raw["event_idx"].isin(raw7["event_idx"]).sum())
    counts = {"n_rows": _count(len(raw)), "n_matched": _count(matched), "n_unmatched": _count(len(raw) - matched),
              "n_replaced_columns": len(replaced), "n_lite_columns": len(lite)}
    return out, counts


def add_person_baseline_causal(df: pd.DataFrame, columns, min_prior: int = 5,
                               time_col: str = "emotion_ts") -> tuple[pd.DataFrame, list[str]]:
    """Like add_person_baseline, but live-computable: c + "_pdev" is the value minus the median of the person's (group_id)
    earlier non-NaN values of c, over the rows strictly before it in the order (time_col, event_idx). NaN when the value
    is NaN or fewer than min_prior earlier values exist. Returns the copy, aligned to df's index, and the new names in
    the order of columns.

    Label-free: no arousal, valence, label or source is read. Run it on the full feature table before prepare_step4,
    like add_person_baseline. It is the running median an app can keep: only the person's earlier windows count.
    """
    import bisect

    keys = {"group": df["group_id"].to_numpy(), "time": df[time_col].to_numpy()}
    if "event_idx" in df.columns:
        keys["event"] = df["event_idx"].to_numpy()
    order = pd.DataFrame(keys).assign(pos=np.arange(len(df))).sort_values(list(keys), kind="stable")
    groups = order["group"].to_numpy()
    blocks = np.split(order["pos"].to_numpy(), np.flatnonzero(groups[1:] != groups[:-1]) + 1)
    out = df.copy()
    names = []
    for c in columns:
        if c not in df.columns:
            continue
        values = df[c].astype(float).to_numpy()
        result = np.full(len(df), np.nan)
        for block in blocks:
            prior = []  # the finite values seen so far, sorted
            for p in block:
                v = values[p]
                m = len(prior)
                if np.isfinite(v):
                    if m and m >= min_prior:
                        result[p] = v - (prior[m // 2] if m % 2 else (prior[m // 2 - 1] + prior[m // 2]) / 2)
                    bisect.insort(prior, v)
        out[f"{c}_pdev"] = result
        names.append(f"{c}_pdev")
    return out, names


def step7_tables(raw: pd.DataFrame, raw7: pd.DataFrame, split: pd.DataFrame) -> tuple[dict[str, pd.DataFrame], dict]:
    """The four step-7 tables of the fold people, each prepared as in Step 4, and the counts. The test people are dropped
    first; people the split lacks are counted and dropped too. Keys: orig_retro (the Step 4 features, retrospective
    person baseline), orig_causal (the same features, running baseline), causal_retro (causal pre-window features,
    retrospective baseline), causal_causal (causal features, running baseline). ValueError when split lists a person
    twice or when the four tables do not hold the same rows."""
    if split["group_id"].duplicated().any():
        raise ValueError("a person is listed more than once in the split")
    folds = _fold_names(split)
    fold_people = split.loc[split["part"].isin(folds), "group_id"].tolist()
    test_people = split.loc[split["part"] == _TEST, "group_id"].tolist()
    raw_people = set(raw["group_id"].tolist())
    cv_raw = raw.loc[raw["group_id"].isin(fold_people)].reset_index(drop=True)
    orig, merge = with_step7(cv_raw, raw7, causal=False)
    caus, merge_causal = with_step7(cv_raw, raw7, causal=True)
    columns = [*person_baseline_columns(orig.columns), *(c for c in sf.APP_LITE_FEATURES if c in orig.columns)]
    tables, prepare = {}, {}
    for key, frame, running in (("orig_retro", orig, False), ("orig_causal", orig, True),
                                ("causal_retro", caus, False), ("causal_causal", caus, True)):
        with_baseline = (add_person_baseline_causal if running else add_person_baseline)(frame, columns)[0]
        tables[key], prepare[key] = prepare_step4(with_baseline)
    ref = np.sort(tables["orig_retro"]["event_idx"].to_numpy())
    if any(not np.array_equal(ref, np.sort(t["event_idx"].to_numpy())) for t in tables.values()):
        raise ValueError("the four step-7 tables must hold the same rows")
    counts = {"people_test_dropped": _count(len(raw_people & set(test_people))),
              "people_not_in_split": _count(len(raw_people - set(split["group_id"].tolist()))),
              "merge": merge, "merge_causal": merge_causal, "prepare": prepare["orig_retro"],
              "cv_people": _count(cv_raw["group_id"].nunique()), "rows": _count(len(cv_raw))}
    return tables, counts


def step7_variants(tables: dict, sensors=None, c_sensitivity=(0.03, 0.3, 1.0), seed: int = 42,
                   pressure_col=APP_FIELD_PRESSURE_COL) -> dict:
    """The step-7 variants: name -> {"table", "features", "hr", "motion", "estimator" (unfitted), "note"}, in the order of
    the report. Every estimator is the Step 4 logistic regression (L1, C=0.1), except the C sensitivity of app_lite,
    which keeps the L1 penalty at each C of c_sensitivity. app_field (app_field_features with pressure_col) comes right
    after app_full. ValueError (with a count) when a feature is not in its table."""
    from sklearn.linear_model import LogisticRegression

    final = tuned_estimator("logistic_regression", "l1 C=0.1", seed)
    sensor_text = "all" if sensors is None else ", ".join(sensors)

    def excess_spec(table: str, note: str, features: list) -> dict:
        hr, motion = _excess_columns(features, True)
        return {"table": table, "features": features, "hr": hr, "motion": motion, "estimator": final, "note": note}

    def lite_spec(table: str, note: str, estimator) -> dict:
        features = [*sf.APP_LITE_FEATURES, *(f"{c}_pdev" for c in sf.APP_LITE_FEATURES)]
        hr, motion = _excess_columns(features, True, list(sf.APP_LITE_HR), list(sf.APP_LITE_MOTION))
        return {"table": table, "features": features, "hr": hr, "motion": motion, "estimator": estimator, "note": note}

    full = app_full_features(feature_set(tables["causal_causal"].columns, "pre_d3")["features"], sensors)
    hr = [c for c in _HR_DEFAULTS if c in full]
    motion = [c for c in full if _is_motion(c)]
    if not hr or not motion:
        hr, motion = None, None
    field = app_field_features(feature_set(tables["causal_causal"].columns, "pre_d3")["features"], pressure_col)
    field_hr = [c for c in _HR_DEFAULTS if c in field]
    field_motion = [c for c in field if _is_motion(c)]
    if not field_hr or not field_motion:
        field_hr, field_motion = None, None
    pressure_text = "none" if pressure_col is None else pressure_col
    variants = {
        "final_pre_d3": excess_spec("orig_retro", "the Step 4 final model, recomputed (should reproduce CV 0.6115)",
                                    feature_set(tables["orig_retro"].columns, "pre_d3")["features"]),
        "full_causal_retro": excess_spec("causal_retro", "causal filters and data cut at the moment; retrospective "
                                         "person baseline", feature_set(tables["causal_retro"].columns, "pre_d3")["features"]),
        "app_full": {"table": "causal_causal", "features": full, "hr": hr, "motion": motion, "estimator": final,
                     "note": f"live-computable full model (sensors: {sensor_text})"},
        "app_field": {"table": "causal_causal", "features": field, "hr": field_hr, "motion": field_motion,
                      "estimator": final, "note": "Galaxy Watch 8 reproducible set (sensor probe): no HRM, total "
                      f"steps only, pressure column {pressure_text}"},
        "lite_raw": {"table": "orig_retro", "features": list(sf.APP_LITE_FEATURES), "hr": None, "motion": None,
                     "estimator": final, "note": "app-lite, no person baseline, no HR excess"},
        "lite_retro": lite_spec("orig_retro", "app-lite with a retrospective person baseline and HR in excess of "
                                "motion", final),
        "app_lite": lite_spec("orig_causal", "live-computable app-lite model", final),
    }
    for c in c_sensitivity:
        variants[f"app_lite_l1_C{c:g}"] = lite_spec(
            "orig_causal", f"app-lite, L1 penalty, C={c:g} (sensitivity)",
            LogisticRegression(l1_ratio=1.0, solver="saga", C=c, class_weight="balanced", max_iter=5000,
                               random_state=seed))
    for name, spec in variants.items():
        absent = sum(c not in tables[spec["table"]].columns for c in spec["features"])
        if absent:
            raise ValueError(f"{absent} features of {name} are missing from their table")
    return variants


def _post_motion_rates(jobs: list, fits: list, threshold: float) -> dict:
    """The false-positive rate after motion, pooled over the folds: validation cut rows of class 0 whose early motion is
    at or above the 75th percentile of that fold's training rows, and whose last-60-s motion is low. Low is below that
    75th percentile, or at or below it when the 75th percentile is the training minimum (a floor, e.g. 0: most windows
    sit there, so "below" would never be true). post_motion_rule says "lt_p75", "le_p75_at_floor" or "mixed" over the
    folds, as high_motion_rule does. Each rate goes through _rate_k."""
    fired, n = 0, 0
    floors = set()
    for job, fit in zip(jobs, fits):
        post, meta = job["post"], job["meta"]
        floors.add(post["at_floor"])
        low = post["last60"] <= post["p75l"] if post["at_floor"] else post["last60"] < post["p75l"]
        rows = (meta["cut"].to_numpy(dtype=bool) & (meta["y"].to_numpy() == 0)
                & (post["early"] >= post["p75e"]) & low)
        n += int(rows.sum())
        fired += int((rows & (fit["proba"] >= threshold)).sum())
    rule = "mixed" if len(floors) > 1 else ("le_p75_at_floor" if floors == {True} else "lt_p75")
    return {"false_positive_rate_post_motion": _rate_k(fired, n), "n_post_motion_rows": _count(n),
            "post_motion_rule": rule}


def step7_cv(table: pd.DataFrame, split: pd.DataFrame, features: list, estimator, hr: list | None = None,
             motion: list | None = None, high_motion_col: str = "fpref_motion_active_frac",
             n_jobs: int = 5) -> tuple[dict, pd.DataFrame]:
    """cv_evaluate for one model: train_cut cut_square, the threshold tuned for balanced accuracy on the pooled
    out-of-fold cut rows (D7), the same folds, masks and motion rates. hr and motion give the HrExcess step (defaults as
    in _excess_columns). The result adds n_features, features, hr_cols, motion_cols, and the false-positive rate after
    motion: validation cut rows of class 0 whose lite_mv_active_frac_early is at or above, and whose
    lite_mv_active_frac_last60 is low, the 75th percentile of the training rows; where that 75th percentile is the
    training minimum, low means at or below it (post_motion_rule, see _post_motion_rates). None without those columns.
    The second value is the out-of-fold frame, one row per labelled validation row: the caller keeps it private. A
    failure gives {"error", "stage"} and an empty frame."""
    from joblib import Parallel, delayed

    excess_hr, excess_motion = _excess_columns(features, hr is not None or motion is not None, hr, motion)
    _check_people(table, split)
    folds = _fold_names(split)
    part = _part_of(table, split)
    labelled = table["label_high"].notna()
    scored = _cut_rows(table, "cut_square")
    arousal_cut = _cut_rows(table, "cut_arousal")
    has_motion = high_motion_col in table.columns
    has_post = {"lite_mv_active_frac_early", "lite_mv_active_frac_last60"} <= set(table.columns)
    label = table["label_high"]
    motion_values = table[high_motion_col] if has_motion else pd.Series(np.nan, index=table.index)
    early = table["lite_mv_active_frac_early"].astype(float) if has_post else None
    last60 = table["lite_mv_active_frac_last60"].astype(float) if has_post else None
    jobs = []
    for k, name in enumerate(folds):
        train = part.isin([f for f in folds if f != name]) & labelled & scored
        valid = (part == name) & labelled
        p75 = motion_values[train].quantile(0.75) if has_motion else np.nan
        top = motion_values[train].max() if has_motion else np.nan
        job = {"X_tr": table.loc[train, features], "y_tr": label[train].astype(int).to_numpy(),
               "X_va": table.loc[valid, features], "p75": float(p75), "ceiling": bool(p75 == top),
               "meta": pd.DataFrame({"fold": k, "y": label[valid].astype(int).to_numpy(),
                                     "cut": scored[valid].to_numpy(), "cut_arousal": arousal_cut[valid].to_numpy(),
                                     "source": table.loc[valid, "source"].to_numpy(),
                                     "motion": motion_values[valid].to_numpy(dtype=float)}),
               "oof": table.loc[valid, ["group_id", "emotion_ts", "event_idx"]].reset_index(drop=True)}
        if has_post:
            p75l = float(last60[train].quantile(0.75))
            job["post"] = {"early": early[valid].to_numpy(), "last60": last60[valid].to_numpy(),
                           "p75e": float(early[train].quantile(0.75)), "p75l": p75l,
                           "at_floor": bool(p75l == float(last60[train].min()))}
        jobs.append(job)
    try:
        fits = Parallel(n_jobs=n_jobs)(delayed(_fit_fold)(estimator, features, job, k == 0, excess_hr, excess_motion)
                                       for k, job in enumerate(jobs))
        scores = _staged("score", _model_result, fits, jobs, has_motion, "balanced_accuracy")
        cost = _staged("cost", _deploy_cost, fits[0]["pipe"], jobs[0]["X_va"])
    except Exception as exc:  # as cv_evaluate: the class name and the stage only
        return _failure(exc), pd.DataFrame(columns=list(_OOF_COLUMNS))
    result = {**scores, **cost}
    if has_post:
        result.update(_post_motion_rates(jobs, fits, scores["threshold"]))
    else:
        result.update({"false_positive_rate_post_motion": None, "n_post_motion_rows": None, "post_motion_rule": None})
    result.update({"n_features": len(features) + len(excess_hr or []), "features": list(features),
                   "hr_cols": excess_hr, "motion_cols": excess_motion})
    oof = pd.concat([job["oof"].assign(fold=job["meta"]["fold"].to_numpy(), y=job["meta"]["y"].to_numpy(),
                                       cut=job["meta"]["cut"].to_numpy(), proba=fit["proba"])
                     for job, fit in zip(jobs, fits)], ignore_index=True)
    return result, oof[list(_OOF_COLUMNS)]


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def _logit(p):
    return np.log(p / (1.0 - p))


def _offset(y: np.ndarray, z: np.ndarray, prior_sd: float) -> float:
    """The intercept shift of one person: the delta in [-5, 5] that minimises the negative log-likelihood of y at
    z + delta, plus delta^2 / (2 prior_sd^2)."""
    from scipy.optimize import minimize_scalar

    def loss(delta: float) -> float:
        u = z + delta
        log_lik = y * -np.logaddexp(0.0, -u) + (1.0 - y) * -np.logaddexp(0.0, u)
        return float(-log_lik.sum() + delta * delta / (2.0 * prior_sd * prior_sd))

    return float(minimize_scalar(loss, bounds=(-5, 5), method="bounded").x)


def _personal_threshold(y: np.ndarray, q: np.ndarray, fallback: float) -> float:
    """The _THRESHOLDS value that maximises the balanced accuracy of q on y (both classes present). A tie goes to the
    value nearest to fallback, then to the lower one."""
    pos = y == 1
    fired = q[None, :] >= _THRESHOLDS[:, None]
    tpr = (fired & pos).sum(axis=1) / pos.sum()
    tnr = (~fired & ~pos).sum(axis=1) / (~pos).sum()
    bacc = np.round(0.5 * (tpr + tnr), 12)
    best = _THRESHOLDS[bacc == bacc.max()]
    return float(min(best, key=lambda t: (abs(t - fallback), t)))


def _pooled_pred(y: np.ndarray, pred: np.ndarray) -> dict:
    """Balanced accuracy and F1 of class 1 of the 0/1 predictions pred of y. Suppressed as _pooled_k: below K rows, or
    with a confusion cell in 1..K-1."""
    from sklearn.metrics import confusion_matrix

    if len(y) < K or any(0 < c < K for c in confusion_matrix(y, pred, labels=[0, 1]).ravel()):
        return {"balanced_accuracy": _suppressed(), "f1_class1": _suppressed()}
    scores = _scores(y, pred.astype(float), 0.5)
    return {"balanced_accuracy": scores["balanced_accuracy"], "f1_class1": scores["f1_class1"]}


def _roc_main(y: np.ndarray, score: np.ndarray):
    from sklearn.metrics import roc_auc_score

    if len(y) < K or np.unique(y).size < 2:
        return _suppressed()
    return _safe_round(roc_auc_score(y, score))


def _fold_bacc(y: np.ndarray, pred: np.ndarray, fold: np.ndarray, folds: list) -> list:
    """The balanced accuracy of the 0/1 predictions in each fold; None for a fold with fewer than K rows."""
    out = []
    for k in folds:
        m = fold == k
        out.append(_scores(y[m], pred[m].astype(float), 0.5)["balanced_accuracy"] if int(m.sum()) >= K else None)
    return out


def _person_counts(person: np.ndarray, y: np.ndarray, pred: np.ndarray, n_people: int) -> np.ndarray:
    """Per person, the confusion counts (tn, fp, fn, tp) of the 0/1 predictions, as an (n_people, 4) array."""
    return np.bincount(person * 4 + 2 * y + pred, minlength=n_people * 4).reshape(n_people, 4)


def _bacc_from_counts(c: np.ndarray) -> np.ndarray:
    """The balanced accuracy of each row of (B, 4) confusion counts (tn, fp, fn, tp). A class with no rows is left out
    of the mean; NaN when neither class has rows."""
    tn, fp, fn, tp = c.T.astype(float)
    pos_n, neg_n = tp + fn, tn + fp
    with np.errstate(divide="ignore", invalid="ignore"):
        sens, spec = tp / pos_n, tn / neg_n
    return np.where((pos_n > 0) & (neg_n > 0), 0.5 * (sens + spec),
                    np.where(pos_n > 0, sens, np.where(neg_n > 0, spec, np.nan)))


def _bootstrap_gain(person: np.ndarray, y: np.ndarray, pred: np.ndarray, pred_general: np.ndarray, n_people: int,
                    n_boot: int, seed: int) -> dict:
    """The 2.5, 50 and 97.5 percentiles of the pooled main balanced accuracy of a variant minus general, over n_boot
    resamples of the kept people (with replacement, np.random.default_rng(seed)). Each resample sums the per-person
    confusion counts. Suppressed when fewer than K people are kept, or when either pooled scope is suppressed."""
    if (n_people < K or _is_suppressed(_pooled_pred(y, pred)["balanced_accuracy"])
            or _is_suppressed(_pooled_pred(y, pred_general)["balanced_accuracy"])):
        return _suppressed()
    counts, counts_general = _person_counts(person, y, pred, n_people), _person_counts(person, y, pred_general, n_people)
    idx = np.random.default_rng(seed).integers(0, n_people, size=(n_boot, n_people))
    gain = _bacc_from_counts(counts[idx].sum(axis=1)) - _bacc_from_counts(counts_general[idx].sum(axis=1))
    gain = gain[np.isfinite(gain)]
    if gain.size == 0:
        return _suppressed()
    lo, mid, hi = np.percentile(gain, [2.5, 50, 97.5])
    return {"p2.5": _safe_round(lo), "p50": _safe_round(mid), "p97.5": _safe_round(hi)}


def personal_tuning(oof: pd.DataFrame, threshold: float, ns=(10, 20, 30, 50), min_later: int = 10,
                    prior_sd: float = 1.0, n_boot: int = 1000, seed: int = 42) -> dict:
    """Per-person tuning after the first N surveys: each person's intercept offset and threshold are fitted on their
    first N out-of-fold rows in time order, and their later rows are scored against the general model.

    Only the people with at least N + min_later rows are kept. offset: the intercept shift delta (prior N(0, prior_sd^2))
    added to the logit of the probability. threshold: the person's own threshold, the best balanced accuracy on the
    first N rows (the general threshold when a class is missing there). offset_threshold: both. Per N and variant:
    balanced accuracy and F1 of class 1 on the main (cut) and the realistic (all) later rows, suppressed as _pooled_k;
    roc_auc_main for general and offset; per_fold balanced accuracy on the main rows; gain_vs_general (the variant minus
    general, per fold); bootstrap_gain (percentiles of the pooled main gain over the resampled people). Aggregates only:
    no person id, timestamp or row value.
    """
    if n_boot < 1:
        raise ValueError("n_boot must be at least 1")
    ordered = oof.sort_values(["emotion_ts", "event_idx"], kind="stable")
    people = []  # (fold, y, p, cut) per person, in group_id order
    for _, frame in ordered.groupby("group_id", sort=True):
        p = np.clip(frame["proba"].to_numpy(dtype=float), 1e-6, 1 - 1e-6)
        people.append((int(frame["fold"].max()), frame["y"].to_numpy(dtype=float), p,
                       frame["cut"].to_numpy(dtype=bool)))
    folds = sorted({person[0] for person in people})
    by_n = {}
    for n in ns:
        kept = [person for person in people if len(person[1]) >= n + min_later]
        frames, one_class_cal = [], 0
        for pid, (fold, y, p, cut) in enumerate(kept):
            z = _logit(p)
            y_cal, p_cal, z_cal = y[:n], p[:n], z[:n]
            delta = _offset(y_cal, z_cal, prior_sd)
            off_cal = _sigmoid(z_cal + delta)
            p_later, off_later = p[n:], _sigmoid(z[n:] + delta)
            both = np.unique(y_cal).size == 2
            one_class_cal += int(not both)
            t_p = _personal_threshold(y_cal, p_cal, threshold) if both else threshold
            t_o = _personal_threshold(y_cal, off_cal, threshold) if both else threshold
            frames.append(pd.DataFrame({
                "person": pid, "fold": fold, "y": y[n:].astype(int), "cut": cut[n:], "proba": p_later,
                "offset": off_later, "general": (p_later >= threshold).astype(int),
                "offset_pred": (off_later >= threshold).astype(int),
                "threshold_pred": (p_later >= t_p).astype(int),
                "offset_threshold_pred": (off_later >= t_o).astype(int)}))
        later = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(
            {"person": [], "fold": [], "y": [], "cut": [], "proba": [], "offset": [], "general": [],
             "offset_pred": [], "threshold_pred": [], "offset_threshold_pred": []})
        main = later.loc[later["cut"].astype(bool)]
        main_y = main["y"].to_numpy(dtype=int)
        main_fold = main["fold"].to_numpy(dtype=int)
        main_person = main["person"].to_numpy(dtype=int)
        preds = {v: main[_PERSONAL_PRED[v]].to_numpy(dtype=int) for v in _PERSONAL}
        variants, general_fold_bacc = {}, None
        for v in _PERSONAL:
            entry = {"main": _pooled_pred(main_y, preds[v]),
                     "realistic": _pooled_pred(later["y"].to_numpy(dtype=int),
                                               later[_PERSONAL_PRED[v]].to_numpy(dtype=int))}
            if v in ("general", "offset"):
                entry["roc_auc_main"] = _roc_main(main_y, main["proba" if v == "general" else "offset"]
                                                  .to_numpy(dtype=float))
            fold_bacc = _fold_bacc(main_y, preds[v], main_fold, folds)
            entry["per_fold"] = _mean_std(fold_bacc)
            if v == "general":
                general_fold_bacc = fold_bacc
            else:
                gains = [None if a is None or b is None else _safe_round(a - b)
                         for a, b in zip(fold_bacc, general_fold_bacc)]
                entry["gain_vs_general"] = _mean_std(gains)
                entry["bootstrap_gain"] = _bootstrap_gain(main_person, main_y, preds[v], preds["general"],
                                                          len(kept), n_boot, seed)
            variants[v] = entry
        # the people left out (too few rows) and the other side of each split are counts too: a gap in 1..K-1 hides one
        by_n[str(n)] = {"n_people": _count_gap(len(kept), len(people) - len(kept)),
                        "n_later_rows_main": _count(len(main)), "n_later_rows_realistic": _count(len(later)),
                        "n_people_one_class_cal": _count_gap(one_class_cal, len(kept) - one_class_cal),
                        "variants": variants}
    return {"ns": [int(n) for n in ns], "min_later": int(min_later), "prior_sd": float(prior_sd),
            "threshold_global": float(threshold), "by_n": by_n}


def causal_diff_report(orig: pd.DataFrame, causal: pd.DataFrame, features: list) -> dict:
    """How far the causal pre-window features differ from the original ones, aligned on event_idx. A feature is compared
    when both tables hold it, its values differ somewhere, and it is not a _pdev or lite_ column. Per feature: n (rows
    where both values are finite; suppressed when the rows left out, N - n, are in 1..K-1, N being the rows of the
    original table), spearman, rel_mad (the median |causal - original| over the IQR of the original, None at IQR 0) and
    matters (Spearman below 0.95, or rel_mad above 0.1). Suppressed below K such rows or people. n_compared counts the
    features with a result, n_matters those that matter."""
    aligned = causal.set_index("event_idx")
    ref_idx = orig["event_idx"].to_numpy()
    person = orig["group_id"].to_numpy()
    results = {}
    for c in features:
        if c.endswith("_pdev") or c.startswith("lite_") or c not in orig.columns or c not in causal.columns:
            continue
        o = orig[c].astype(float).to_numpy()
        k = aligned[c].reindex(ref_idx).astype(float).to_numpy()
        if np.array_equal(o, k, equal_nan=True):
            continue
        ok = np.isfinite(o) & np.isfinite(k)
        n = int(ok.sum())
        if n < K or np.unique(person[ok]).size < K:
            results[c] = _suppressed()
            continue
        o_ok, k_ok = o[ok], k[ok]
        rho = _safe_round(pd.Series(k_ok).corr(pd.Series(o_ok), method="spearman"))
        q1, q3 = np.percentile(o_ok, [25, 75])
        rel = None if q3 == q1 else _safe_round(np.median(np.abs(k_ok - o_ok)) / (q3 - q1))
        matters = bool((rho is not None and rho < 0.95) or (rel is not None and rel > 0.1))
        results[c] = {"n": _suppressed() if 0 < len(o) - n < K else _count(n), "spearman": rho, "rel_mad": rel,
                      "matters": matters}
    compared = [r for r in results.values() if "matters" in r]
    return {"rule": "matters = Spearman < 0.95 or median |causal - original| > 0.1 × IQR",
            "n_compared": len(compared), "n_matters": sum(r["matters"] for r in compared), "features": results}


def lite_quality(table: pd.DataFrame) -> dict:
    """Coverage and unit checks of the app-lite columns, aggregates only: the NaN share of each app-lite feature (None
    when the table lacks it; through _rate_k, so 1..K-1 NaN rows or 1..K-1 present rows are suppressed), the per-window
    median accelerometer magnitude (p05, p50, p95), and the rows with the error flag. The accelerometer is in m/s^2: its
    median should sit near 9.8."""
    n = len(table)
    nan_frac = {}
    for c in sf.APP_LITE_FEATURES:
        nan_frac[c] = None if c not in table.columns else _rate_k(int(table[c].isna().sum()), n)
    acc = (_quantiles(table["lite_check_acc_mag_median_pre"], table["group_id"])
           if "lite_check_acc_mag_median_pre" in table.columns else None)
    err = int((table["lite_err"] == 1).sum()) if "lite_err" in table.columns else None
    return {"nan_frac": nan_frac, "acc_magnitude_median_pre": acc,
            "lite_err_rows": None if err is None else _count(err),
            "acc_unit_check": "m/s² expected: p50 near 9.8 (g units would give ~1)"}


def run_step7(raw: pd.DataFrame, raw7: pd.DataFrame, split: pd.DataFrame, sensors=None, ns=(10, 20, 30, 50),
              n_boot: int = 1000, c_sensitivity=(0.03, 0.3, 1.0), n_jobs: int = 5, seed: int = 42,
              pressure_col=APP_FIELD_PRESSURE_COL) -> dict:
    """The whole step-7 analysis, cross-validation only: the tables (step7_tables), the variants (step7_variants), one
    cross-validated model each (step7_cv), and the per-person tuning of the four app-relevant variants. Returns
    aggregates only: the out-of-fold frames stay in memory. A variant that fails is reported with its error and is left
    out of the tuning. pressure_col is the pressure column of app_field (None: no pressure feature)."""
    tables, counts = step7_tables(raw, raw7, split)
    variants = step7_variants(tables, sensors, c_sensitivity, seed, pressure_col)
    results, oofs = {}, {}
    for name, spec in variants.items():
        scores, oof = step7_cv(tables[spec["table"]], split, spec["features"], spec["estimator"], spec["hr"],
                               spec["motion"], n_jobs=n_jobs)
        results[name] = {"table": spec["table"], "note": spec["note"], **scores}
        if name in _STEP7_KEEP:
            oofs[name] = oof
    tuning = {name: personal_tuning(oofs[name], results[name]["threshold"], ns=ns, n_boot=n_boot, seed=seed)
              for name in _STEP7_KEEP if "error" not in results[name]}
    pre = feature_set(tables["orig_retro"].columns, "pre_d3")["features"]
    return {"experiment": "step7 app models (CV only; test people never used)",
            "protocol": _STEP7_PROTOCOL,
            "app_full_sensors": list(sensors) if sensors else "all (probe report not available: assumed every sensor exists)",
            "app_full_excluded": list(APP_FULL_EXCLUDE),
            "app_field_pressure_col": pressure_col, "app_field_excluded": list(APP_FIELD_EXCLUDE),
            "counts": counts, "lite_quality": lite_quality(tables["orig_retro"]),
            "causal_diff": causal_diff_report(tables["orig_retro"], tables["causal_retro"], pre),
            "variants": results, "personal_tuning": tuning, "main_model_cv": main_model_context()}


def step7_table(report: dict) -> pd.DataFrame:
    """One row per variant of the report. A failed variant reads "error: <class> (<stage>)". Aggregates only."""
    rows = []
    for name, res in report["variants"].items():
        if "error" in res:
            rows.append([name, np.nan, f"error: {res['error']} ({res['stage']})", *[np.nan] * 10])
            continue
        rows.append([name, res["n_features"], _pm(res["balanced_accuracy"]), res["roc_auc"]["mean"],
                     res["pr_auc"]["mean"], _pm(res["f1_class1"]), res["threshold"],
                     _shown(res["scheduled_only"]["balanced_accuracy"]), _shown(res["realistic"]["balanced_accuracy"]),
                     _shown(res["false_positive_rate_high_motion"]), _shown(res["false_positive_rate_low_motion"]),
                     _shown(res["false_positive_rate_post_motion"]), res["size_kb"]])
    return pd.DataFrame(rows, columns=list(_STEP7_COLUMNS))


def _boot_cell(boot, key: str):
    """One bootstrap percentile as a table cell: a suppressed block reads SUPPRESSED_TEXT, a missing value NaN."""
    if boot is None:
        return np.nan
    if _is_suppressed(boot):
        return SUPPRESSED_TEXT
    return np.nan if boot.get(key) is None else boot[key]


def step7_tuning_table(report: dict) -> pd.DataFrame:
    """One row per (model, N, tuning variant) of the per-person tuning. Aggregates only."""
    rows = []
    for model, tune in report["personal_tuning"].items():
        for n, block in tune["by_n"].items():
            for variant, res in block["variants"].items():
                gain = res.get("gain_vs_general")
                boot = res.get("bootstrap_gain")
                rows.append([model, int(n), variant, _split_cell(block["n_people"]),
                             _split_cell(block["n_later_rows_main"]), _shown(res["main"]["balanced_accuracy"]),
                             _shown(res["realistic"]["balanced_accuracy"]),
                             np.nan if gain is None else _pm(gain),
                             *(_boot_cell(boot, key) for key in ("p2.5", "p50", "p97.5"))])
    return pd.DataFrame(rows, columns=list(_TUNING_COLUMNS))


def _quantile_text(q) -> str:
    if q is None:
        return "n/a"
    if _is_suppressed(q):
        return SUPPRESSED_TEXT
    return " / ".join(str(q[key]) for key in ("p05", "p50", "p95"))


def write_step7_report(report: dict, name: str = "step7_app_models", verdict: list[str] | None = None) -> tuple:
    """reports/<name>.json (the report) and reports/<name>.md: the setup, the unit check and app-lite coverage, the causal
    differences, the results and per-person tables, the Step 4 model for context, and the verdict lines (or a
    placeholder until they are written)."""
    json_path = save_report(report, name)
    counts, lite, diff = report["counts"], report["lite_quality"], report["causal_diff"]
    sensors = report["app_full_sensors"]
    sensor_text = ", ".join(sensors) if isinstance(sensors, list) else sensors
    ctx = report.get("main_model_cv")
    nan_rows = [{"feature": c, "NaN share": _shown(share)} for c, share in lite["nan_frac"].items()]
    matters = [{"feature": c, "Spearman": r["spearman"], "rel. MAD": r["rel_mad"]}
               for c, r in diff["features"].items() if r.get("matters")]
    lines = [f"# Step 7: app models ({name})", "",
             "Cross-validation only (5 person folds of Step 4a; the test people are never used).",
             f"- Protocol: {report['protocol']}",
             f"- App-full sensors: {sensor_text}. Excluded pedometer names: {', '.join(report['app_full_excluded'])}.",
             "- App-field (Galaxy Watch 8 set, sensor probe): no HRM feature (hrm_*, cov_HRM_pre, gapmax_HRM_pre_s), "
             f"the pedometer as in app-full, the PPG beat features kept (amplitude-free timing), pressure column "
             f"{report['app_field_pressure_col'] or 'none'}. Gyroscope unit: training GYR is in °/s (motion_gyro_mean_pre "
             "p50 ≈ 24.5): convert Android rad/s × 57.2958.",
             f"- Counts: test people dropped {_cell(counts['people_test_dropped'])}, people not in the split "
             f"{_cell(counts['people_not_in_split'])}, cv people {_cell(counts['cv_people'])}, rows "
             f"{_cell(counts['rows'])}.",
             "- Caveats: the thresholds are tuned on the pooled out-of-fold rows (D7), so they are optimistic. The "
             "retrospective person baseline uses each person's future windows; the causal one only earlier windows.",
             "- In the dataset the beats come from our PPG peak detector, while the app gets Samsung's IBIs.", "",
             "## Unit check and app-lite coverage", "",
             f"- {lite['acc_unit_check']}",
             f"- Accelerometer magnitude per window, median (p05 / p50 / p95): {_quantile_text(lite['acc_magnitude_median_pre'])}.",
             f"- Rows with the error flag (lite_err): {lite['lite_err_rows']}.", "",
             "Share of NaN per app-lite feature:", "", *_md_table(pd.DataFrame(nan_rows)), "",
             "## Causal vs zero-phase features", "",
             f"- Rule: {diff['rule']}. Compared: {diff['n_compared']}; matters: {diff['n_matters']}.", ""]
    lines += [*_md_table(pd.DataFrame(matters)), ""] if matters else ["No feature matters.", ""]
    lines += ["## Results (CV, 5 person folds)", "",
              "Balanced accuracy and F1 of class 1: mean ± std over the folds. FP = share of class-0 cut rows that fire, "
              "split by motion at the 75th percentile of each fold's training rows. FP post-motion = early motion high "
              "and last-60-s motion low.", "",
              *_md_table(step7_table(report)), "",
              "## Per-person tuning", "",
              "Gain = the variant minus general, per fold (mean ± std). Bootstrap = the 2.5 / 50 / 97.5 percentiles of "
              "the pooled main gain over resampled people.", "",
              *_md_table(step7_tuning_table(report)), "",
              "## Context: the Step 4 final model", ""]
    if ctx is None:
        lines.append("- reports/model_comparison.json not found.")
    else:
        lines += [f"- {ctx['family']} {ctx['candidate']}, {ctx['task']}: CV balanced accuracy "
                  f"{_pm(ctx['balanced_accuracy'])}, ROC-AUC {ctx['roc_auc']}, F1 class 1 {ctx['f1_class1']}, "
                  f"FP high motion {ctx['fp_high_motion']}, FP low motion {ctx['fp_low_motion']}.",
                  f"- Source: {ctx['source']}. A different task and row set: compare with care."]
    lines += ["", "## Verdict", "", *(verdict or [_STEP7_VERDICT_TODO])]
    md_path = _write_atomic(REPORTS / f"{name}.md", "\n".join(lines) + "\n")
    return json_path, md_path


# Sensor levels for the unit check (the Step 7 units cell): per window the medians of the sensor levels, and the
# quantiles over a random sample of windows. The values are the units' evidence (gyroscope rad/s or deg/s, accelerometer
# m/s^2 or g, pressure hPa, light lux); no single window, person or path is ever reported.
_LEVEL_STATS = ("gyr_mag_median", "acc_mag_median", "grav_mag_median", "light_median")
_LEVEL_QUANTILES = (5, 25, 50, 75, 95)
_MIN_PKL_BYTES = 1024  # the candidate rule of build_features (small_pkl_bytes)


def _median_finite(values):
    """The median of the finite values, or None when there are none."""
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    return float(np.median(x)) if x.size else None


def _window_levels(window: dict) -> dict:
    """The levels of one window: the median of each PRESSURE column under "pressure:<name part>" (sf._clean, as the
    features name it), and the medians of the gyroscope, accelerometer and gravity magnitudes and of the light level. A
    sensor with no finite value gives no key. A missing column raises; the caller counts the class name."""
    out = {}
    pressure = window.get("PRESSURE")
    if pressure is not None and len(pressure):
        for i, col in enumerate(pressure.columns):
            out[f"pressure:{sf._clean(col)}"] = _median_finite(pd.to_numeric(pressure.iloc[:, i], errors="coerce"))
    for stat, sensor in (("gyr_mag_median", "GYR"), ("acc_mag_median", "ACC"), ("grav_mag_median", "GRAV")):
        df = window.get(sensor)
        if df is not None and len(df):
            xyz = df[["x", "y", "z"]].to_numpy(dtype=float)
            out[stat] = _median_finite(np.sqrt(np.sum(xyz * xyz, axis=1)))
    light = window.get("LIGHT")
    if light is not None and len(light):
        col = light["light_level"] if "light_level" in light.columns else light.iloc[:, 0]
        out["light_median"] = _median_finite(pd.to_numeric(col, errors="coerce"))
    return {k: v for k, v in out.items() if v is not None}


def _level_block(pairs: list, n_sampled: int) -> dict:
    """p05, p25, p50, p75, p95 and the IQR (p75 - p25) of the per-window values, from (person, value) pairs. Suppressed as
    a whole below K windows or K people. n_windows is suppressed when n_sampled - n_windows (the sampled windows without
    this statistic) is in 1..K-1. Never a min, a max or a single value."""
    if len(pairs) < K or len({person for person, _ in pairs}) < K:
        return _suppressed()
    values = np.asarray([v for _, v in pairs], dtype=float)
    q = dict(zip(_LEVEL_QUANTILES, np.percentile(values, _LEVEL_QUANTILES)))
    block = {"n_windows": _count_gap(len(values), n_sampled - len(values))}
    block.update({f"p{p:02d}": _safe_round(q[p]) for p in _LEVEL_QUANTILES})
    block["iqr"] = _safe_round(q[75] - q[25])
    return block


def sensor_level_report(root, n_sample: int = 400, seed: int = 42) -> dict:
    """Sensor levels of a random sample of event windows, for the unit check. Candidates are the events with a data.pkl of
    at least _MIN_PKL_BYTES (as build_features selects them); n_sample of them are drawn with random.Random(seed). Each pkl
    is loaded alone and dropped at once. Per statistic: the quantiles of the per-window values (_level_block), suppressed
    below K windows or K people (the folder of the event's person is used for that count only). Errors are counted by
    exception class name (_error_counts). Returns aggregates only: no path, person, folder name or single value. Nothing
    prints."""
    events, _ = _scan(root)
    cands = sorted((d, j) for d, j, has_pkl in events
                   if has_pkl and os.path.getsize(os.path.join(d, "data.pkl")) >= _MIN_PKL_BYTES)
    sample = random.Random(seed).sample(cands, min(n_sample, len(cands)))
    pairs = defaultdict(list)  # statistic -> [(person folder, value)]
    errors = Counter()
    for dirpath, _json_name in sample:
        person = os.path.basename(os.path.dirname(dirpath))
        try:
            with open(os.path.join(dirpath, "data.pkl"), "rb") as f:
                window = pickle.load(f)
            levels = _window_levels(window)
        except Exception as e:  # only the exception class name is kept
            errors[type(e).__name__] += 1
            continue
        del window
        for stat, value in levels.items():
            pairs[stat].append((person, value))
    pressure = sorted(key[len("pressure:"):] for key in pairs if key.startswith("pressure:"))
    rep = {"n_sampled": _count(len(sample)),
           "pressure": {name: _level_block(pairs[f"pressure:{name}"], len(sample)) for name in pressure}}
    rep.update({stat: _level_block(pairs[stat], len(sample)) for stat in _LEVEL_STATS})
    rep["n_errors"] = _error_counts(errors)
    return rep


# ---------------------------------------------------------------------------
# 15. Step 7 export: the app models as JSON (for the replay tool and a Kotlin port)
# ---------------------------------------------------------------------------
# fit_app_model refits one step-7 model on the fold people only (the test people are dropped first). app_model_spec
# writes what the app needs as plain numbers: the input order, the heart-rate-excess regressions, the imputer medians,
# the scaler, the coefficients, the threshold and the person-baseline rule. score_from_spec is the numpy reference that
# the replay tool and the Kotlin port copy. export_app_models checks it against the pipeline (1e-9, same decisions) and
# writes the specs under data/models/ (never reports/); only counts and checks come back. Nothing prints.
_APP_FORMAT = "thelpy-arousal-logreg"
_APP_FORMAT_VERSION = 1
_APP_SCORING = ("x = values in feature_order; missing -> impute_median; z = (x - scaler_mean) / scaler_scale; "
                "logit = intercept + coef·z; p = 1 / (1 + exp(-logit)); alert when p >= threshold")
_APP_BASELINE_METHOD = ("value minus the median of the same person's earlier windows (strictly earlier, non-missing "
                        "values); missing when fewer than min_prior earlier values")
_APP_TRAINING_ROWS = "cut_square rows of the 130 CV people; test people never used"
_APP_THRESHOLD_NOTE = "tuned on pooled out-of-fold rows of 4/5-people fits, applied to the full refit"
_APP_FEATURE_SPEC = "docs/model-feature-spec.md"
# The unit of each input family, by feature-name prefix (the longest matching prefix names the family). The app must
# send the sensor in the training unit; these notes say which.
_APP_INPUT_UNITS = {
    "motion_gyro_": "deg/s (training unit; Android TYPE_GYROSCOPE gives rad/s: multiply by 57.2958 before the "
                    "feature code)",
    "motion_linmag_": "m/s^2 (accelerometer incl. gravity before the gravity filter)",
    "motion_active_frac_": "m/s^2 (accelerometer incl. gravity before the gravity filter)",
    "motion_wrist_z_": "unitless (GRAV z / |GRAV|)",
    "ppg_": "beat timing from the PPG pulse channel; HR in bpm, IBI in ms",
    "hrm_v1_": "bpm (Samsung HR, dataset 12.5 Hz)",
    "pressure_v1_": "hPa per minute (Android TYPE_PRESSURE)",
    "pressure_": "dataset column of unknown unit (v2 altitude-like, v3 temperature-like, v4 = hPa duplicate)",
    "light_": "log1p(lux), from light resampled to 1 Hz (last value per second)",
    "ped_steps_": "steps (cumulative step counter gain)",
    "cov_": "share of nominal samples",
    "gapmax_": "seconds",
    "lite_mv_": "(m/s^2)^2 per-second variance of |a| at 25 Hz",
    "lite_hr_": "bpm / bpm per minute",
    "lite_": "ms or share (IBI-based)",
}


def fit_app_model(table: pd.DataFrame, split: pd.DataFrame, features: list, estimator, hr: list | None = None,
                  motion: list | None = None) -> dict:
    """fit_final for an explicit feature list. The rows of the test people are dropped before any mask is built, then the
    cut_square rows with a label train the pipeline (_make_pipe: the HrExcess step when hr is given). Returns the pipeline,
    the features, hr, motion and the training counts as ints (_count them when reported). ValueError when the split does
    not match the table (_check_people) or when no training row is left."""
    _check_people(table, split)
    fold_rows = table.loc[_part_of(table, split).isin(_fold_names(split))]  # the test rows are dropped here
    train_rows = fold_rows.loc[_cut_rows(fold_rows, "cut_square")]
    if train_rows.empty:
        raise ValueError("no training rows")
    features = list(features)
    hr = None if hr is None else list(hr)
    motion = None if motion is None else list(motion)
    pipe = _make_pipe(estimator, features, hr, motion)
    pipe.fit(train_rows[features], train_rows["label_high"].astype(int).to_numpy())
    return {"pipe": pipe, "features": features, "hr": hr, "motion": motion, "n_train_rows": len(train_rows),
            "n_train_people": int(train_rows["group_id"].nunique())}


def _app_baseline(features: list[str]) -> dict | None:
    """The person-baseline rule of an app model: None without an input ending in _pdev, else the suffix, the method, the
    min_prior default of add_person_baseline_causal and the base names of the _pdev inputs."""
    bases = [c[: -len("_pdev")] for c in features if c.endswith("_pdev")]
    if not bases:
        return None
    min_prior = inspect.signature(add_person_baseline_causal).parameters["min_prior"].default
    return {"suffix": "_pdev", "method": _APP_BASELINE_METHOD, "min_prior": int(min_prior), "columns": bases}


def _app_input_units(features: list[str]) -> dict:
    """The unit note of each input family, keyed by prefix. A feature (its _pdev suffix stripped) belongs to the longest
    _APP_INPUT_UNITS prefix it starts with; only the prefixes that match at least one input are listed."""
    used = set()
    for c in features:
        name = c[: -len("_pdev")] if c.endswith("_pdev") else c
        matches = [p for p in _APP_INPUT_UNITS if name.startswith(p)]
        if matches:
            used.add(max(matches, key=len))
    return {p: _APP_INPUT_UNITS[p] for p in _APP_INPUT_UNITS if p in used}


def app_model_spec(fitted: dict, threshold: float, name: str, version: str, extra: dict | None = None) -> dict:
    """The JSON-ready description of one fitted app model, read from its fitted pipeline (never recomputed). ValueError
    when the pipeline is not the app layout (a logistic regression; the numeric columns of the preprocessor are exactly
    feature_order; no categorical column), when a value is not finite, or when the threshold is outside (0, 1)."""
    import datetime
    import sklearn
    from sklearn.linear_model import LogisticRegression

    pipe, features = fitted["pipe"], [str(c) for c in fitted["features"]]
    model, prep = pipe.named_steps["model"], pipe.named_steps["prep"]
    if not isinstance(model, LogisticRegression):
        raise ValueError("an app model is a logistic regression")
    if not 0 < threshold < 1:
        raise ValueError("threshold must be in (0, 1)")
    hr_block, excess = None, []
    if "hr_excess" in pipe.named_steps:
        step = pipe.named_steps["hr_excess"]
        hr_cols, motion_cols = list(step.hr_cols_), list(step.motion_cols_)
        excess = [f"{h}_excess" for h in hr_cols]
        hr_block = {"hr_cols": hr_cols, "motion_cols": motion_cols,
                    "motion_impute": {c: float(step.medians_[c]) for c in motion_cols},
                    "regressions": {h: {"intercept": float(step.regressions_[h].intercept_),
                                        "coef": {c: float(v) for c, v in zip(motion_cols, step.regressions_[h].coef_)}}
                                    for h in hr_cols}}
    order = [*features, *excess]
    numeric = [list(cols) for name_, _, cols in prep.transformers_ if name_ == "num"]
    categorical = [list(cols) for name_, _, cols in prep.transformers_ if name_ == "cat"]
    if numeric != [order] or any(categorical):
        raise ValueError("the preprocessor is not the app layout: the numeric columns must be feature_order")
    num = prep.named_transformers_["num"]
    impute, scale = num.named_steps["impute"].statistics_, num.named_steps["scale"]
    if len(impute) != len(order) or len(scale.mean_) != len(order) or len(scale.scale_) != len(order):
        raise ValueError("the imputer and the scaler must hold one value per feature")
    spec = {"format": _APP_FORMAT, "format_version": _APP_FORMAT_VERSION, "model": name, "version": version,
            "created": datetime.date.today().isoformat(), "sklearn_version": sklearn.__version__,
            "input_features": features, "input_units": _app_input_units(features), "hr_excess": hr_block,
            "feature_order": order,
            "impute_median": np.asarray(impute, dtype=float).tolist(),
            "scaler_mean": np.asarray(scale.mean_, dtype=float).tolist(),
            "scaler_scale": np.asarray(scale.scale_, dtype=float).tolist(),
            "coef": np.asarray(model.coef_[0], dtype=float).tolist(), "intercept": float(model.intercept_[0]),
            "threshold": float(threshold), "person_baseline": _app_baseline(features), "scoring": _APP_SCORING,
            "training": {"n_rows": _count(fitted["n_train_rows"]), "n_people": _count(fitted["n_train_people"]),
                         "rows": _APP_TRAINING_ROWS},
            **(extra or {})}
    try:
        json.dumps(spec, allow_nan=False)
    except ValueError as exc:  # a NaN or an infinity somewhere in the spec
        raise ValueError("a value of the model spec is not finite") from exc
    return spec


def score_from_spec(spec: dict, X: pd.DataFrame) -> np.ndarray:
    """The class-1 probabilities of an app_model_spec, in numpy only: the reference the replay tool and the Kotlin port
    copy. X needs the input_features columns. Heart rate in excess of motion: motion NaN -> motion_impute, pred = intercept
    + sum of coef[m] * motion[m], excess = hr - pred (NaN when hr is NaN). Then feature_order, a missing value ->
    impute_median, z = (x - scaler_mean) / scaler_scale, p = 1 / (1 + exp(-(intercept + coef . z))). ValueError for
    another format or an order that does not match the spec."""
    if spec.get("format") != _APP_FORMAT or spec.get("format_version") != _APP_FORMAT_VERSION:
        raise ValueError(f"not a {_APP_FORMAT} spec, version {_APP_FORMAT_VERSION}")
    features = list(spec["input_features"])
    he = spec["hr_excess"]
    hr_cols = list(he["hr_cols"]) if he is not None else []
    if list(spec["feature_order"]) != [*features, *(f"{h}_excess" for h in hr_cols)]:
        raise ValueError("feature_order is not the input features followed by the excess columns")
    columns = [np.asarray(X[features], dtype=float)]
    if he is not None:
        motion_cols = list(he["motion_cols"])
        motion = np.asarray(X[motion_cols], dtype=float)
        fill = np.asarray([he["motion_impute"][c] for c in motion_cols], dtype=float)
        motion = np.where(np.isnan(motion), fill, motion)
        for h in hr_cols:
            reg = he["regressions"][h]
            coef = np.asarray([reg["coef"][c] for c in motion_cols], dtype=float)
            columns.append((np.asarray(X[h], dtype=float) - (reg["intercept"] + motion @ coef))[:, None])
    values = np.hstack(columns)
    values = np.where(np.isnan(values), np.asarray(spec["impute_median"], dtype=float), values)
    z = (values - np.asarray(spec["scaler_mean"], dtype=float)) / np.asarray(spec["scaler_scale"], dtype=float)
    logit = spec["intercept"] + z @ np.asarray(spec["coef"], dtype=float)
    with np.errstate(over="ignore"):
        return 1.0 / (1.0 + np.exp(-logit))


def write_model_spec(spec: dict, path, data_dir=DATA_DIR) -> dict:
    """Writes an app_model_spec as JSON to path, which must be under data_dir and never under reports/ (_data_path). The
    parent folders are created. The text goes through a temp file in the same folder and os.replace (_write_atomic), and
    json.dumps refuses a NaN or an infinity before any file is touched. Returns the size only."""
    p = _data_path(path, data_dir, "a model spec")
    _write_atomic(p, json.dumps(spec, indent=2, allow_nan=False))
    return {"size_kb": round(p.stat().st_size / 1024, 1)}


def _project_path(path) -> str:
    """The path relative to the project root (the parent of reports/) when it lies there, else only its file name, so no
    home directory is ever reported."""
    try:
        return Path(path).resolve().relative_to(REPORTS.resolve().parent).as_posix()
    except ValueError:
        return Path(path).name


def export_app_models(raw: pd.DataFrame, raw7: pd.DataFrame, split: pd.DataFrame, models_dir,
                      report_name: str = "step7_app_models", names=("app_field", "app_full", "app_lite"),
                      version: str = "step7-2026-11-25", sensors=None,
                      pressure_col=APP_FIELD_PRESSURE_COL) -> dict:
    """Refits the named step-7 models on the fold people (fit_app_model), writes each as a model spec under models_dir
    (data/models by the caller, never reports/), and checks it against its pipeline: score_from_spec must agree with
    predict_proba to 1e-9 and give the same decisions at the threshold. The variants come from reports/<report_name>.json
    (run_step7's report); the features are recomputed here, and a mismatch means the data or the code changed since the run
    (ValueError). A missing or failed variant is a ValueError too. pressure_col must match the run's app_field column.
    Returns the aggregates and the checks only; each path is relative to the project root (see _project_path)."""
    report_path = REPORTS / f"{report_name}.json"
    if not report_path.exists():
        raise ValueError(f"reports/{report_name}.json is missing: run run_step7 and save its report first")
    entries = json.loads(report_path.read_text(encoding="utf-8"))["variants"]
    for name in names:
        if name not in entries or "error" in entries[name]:
            raise ValueError(f"variant {name} is missing or failed in the report")
    tables, _ = step7_tables(raw, raw7, split)
    variants = step7_variants(tables, sensors, pressure_col=pressure_col)
    for name in names:  # every features check before any model is fitted or written
        variant, entry = variants[name], entries[name]
        same = (variant["table"] == entry["table"] and variant["features"] == entry["features"]
                and variant["hr"] == entry["hr_cols"] and variant["motion"] == entry["motion_cols"])
        if not same:
            raise ValueError(f"the features of {name} differ from the report: the data or the code changed since the run")
    out = {}
    for name in names:
        variant, entry = variants[name], entries[name]
        table, features = tables[variant["table"]], variant["features"]
        fitted = fit_app_model(table, split, features, variant["estimator"], variant["hr"], variant["motion"])
        threshold = float(entry["threshold"])
        spec = app_model_spec(fitted, threshold, name, version, extra={
            "cv": {"balanced_accuracy": entry["balanced_accuracy"]["mean"],
                   "balanced_accuracy_std": entry["balanced_accuracy"]["std"],
                   "roc_auc": entry["roc_auc"]["mean"], "threshold_note": _APP_THRESHOLD_NOTE},
            "feature_spec": _APP_FEATURE_SPEC})
        X = table[features]  # step7_tables holds the fold people only
        p_ref = score_from_spec(spec, X)
        p_pipe = fitted["pipe"].predict_proba(X)[:, 1]
        diff = float(np.max(np.abs(p_ref - p_pipe)))
        if not diff <= 1e-9:
            raise ValueError(f"{name}: the reference scoring differs from the pipeline")
        agree = float(np.mean((p_ref >= threshold) == (p_pipe >= threshold)))
        if agree != 1.0:
            raise ValueError(f"{name}: the decisions differ from the pipeline")
        path = Path(models_dir) / f"{name}.json"
        size = write_model_spec(spec, path, DATA_DIR)
        out[name] = {"path": _project_path(path), "n_input_features": len(features), "threshold": threshold,
                     "n_train_rows": _count(fitted["n_train_rows"]), "n_train_people": _count(fitted["n_train_people"]),
                     "parity_max_abs_diff": diff, "decision_agreement": agree, "size_kb": size["size_kb"]}
    return out

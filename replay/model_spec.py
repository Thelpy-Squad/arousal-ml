"""Model files: the v1 file of docs/model-feature-spec.md (format thelpy-arousal-logreg) and the interim v0 test format.

A ModelSpec holds the arrays in feature order. load_model reads and validates a file, from_dict does the same for a dict.
logits() scores a feature table as section 6 of the spec: HR excess, imputation, scaling, the linear part.

The v1 layout is the one safe_ml.app_model_spec writes. Keys: format, format_version (1), model (alias: name),
input_features (alias: features), feature_order (optional: must equal input_features followed by the <h>_excess names),
impute_median, scaler_mean and scaler_scale (alias: scaler {mean, scale}), coef, intercept, threshold, lookback_s
(optional), hr_excess (an object with hr_cols, motion_cols, motion_impute and regressions {h: {intercept, coef}}, or
null), person_baseline (an object with columns and min_prior, or null; suffix, if present, must be _pdev), version
(optional string: the label of the training run), input_units (optional object: feature prefix -> unit string).
Ignored: created, sklearn_version, scoring, training, cv, feature_spec and person_baseline.method.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from replay.config import RawCfg
from replay.features import REGISTRY, is_app_full

FORMAT_V1 = "thelpy-arousal-logreg"
FORMAT_V0 = "replay-logreg-v0"
PDEV_SUFFIX = "_pdev"
EXCESS_SUFFIX = "_excess"
DEFAULT_MIN_PRIOR = 5
DEG_PER_RAD = 57.2958  # the gyroscope factor of the training data (docs/model-feature-spec.md, appendix A.1)
_V0_KEYS = ("name", "features", "scaler", "coef", "intercept", "threshold")
_V1_KEYS = ("impute_median", "coef", "intercept", "threshold")
_HR_KEYS = ("hr_cols", "motion_cols", "motion_impute", "regressions")


@dataclass(eq=False)
class ModelSpec:
    """A logistic model: its inputs, the optional HR-excess and person-baseline steps, and the arrays in feature order."""

    name: str
    format: str
    input_features: list[str]  # the base features, then the *_pdev features
    feature_order: list[str]  # input_features, then the <h>_excess names of hr_excess
    impute_median: np.ndarray  # per feature_order; NaN (v0) keeps a missing value missing
    scaler_mean: np.ndarray
    scaler_scale: np.ndarray
    coef: np.ndarray
    intercept: float
    threshold: float
    lookback_s: float | None = None  # None: the config's look-back
    hr_excess: dict | None = None  # hr_cols, motion_cols, motion_impute, intercept, coef
    person_baseline: dict | None = None  # columns, min_prior
    version: str | None = None  # the training run's label (v1 only)
    input_units: dict[str, str] | None = None  # unit string by feature prefix (v1 only)

    @property
    def base_features(self) -> list[str]:
        """The inputs that are registry features (a *_pdev input is derived from its base feature)."""
        return [f for f in self.input_features if not f.endswith(PDEV_SUFFIX)]


def load_model(path: Path) -> ModelSpec:
    """A model file, validated. ValueError names the key or feature at fault, never a value."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        raise ValueError(f"{path.name}: not valid JSON") from None
    return from_dict(data)


def from_dict(data: object) -> ModelSpec:
    """A model from a dict in either format, validated."""
    if not isinstance(data, dict):
        raise ValueError("model must be a JSON object")
    if data.get("format") == FORMAT_V1:
        spec = _from_v1(data)
    elif data.get("format") == FORMAT_V0:
        spec = _from_v0(data)
    else:
        raise ValueError(f"model format must be {FORMAT_V1} or {FORMAT_V0}")
    _check(spec)
    return spec


def logits(spec: ModelSpec, X: pd.DataFrame) -> np.ndarray:
    """The logit of every row of X, which holds the input features (NaN allowed). Section 6 of the spec: the HR excess
    comes from the unimputed inputs, then missing values are imputed, scaled and combined linearly."""
    missing = [f for f in spec.input_features if f not in X.columns]
    if missing:
        raise ValueError(f"feature table lacks input(s): {', '.join(missing)}")
    x = X[spec.input_features].to_numpy(dtype=float)
    if spec.hr_excess is not None:
        x = np.column_stack([x, _hr_excess_values(spec.hr_excess, X)])
    x = np.where(np.isnan(x), spec.impute_median, x)
    z = (x - spec.scaler_mean) / spec.scaler_scale
    return spec.intercept + z @ spec.coef


def _hr_excess_values(step: dict, X: pd.DataFrame) -> np.ndarray:
    """Per heart-rate column: h minus its motion-explained part. A missing motion input takes its motion_impute value."""
    columns = []
    for m in step["motion_cols"]:
        value = X[m].to_numpy(dtype=float)
        columns.append(np.where(np.isnan(value), step["motion_impute"][m], value))
    motion = np.column_stack(columns)
    excess = []
    for h in step["hr_cols"]:
        slope = np.array([step["coef"][h][m] for m in step["motion_cols"]])
        excess.append(X[h].to_numpy(dtype=float) - (step["intercept"][h] + motion @ slope))
    return np.column_stack(excess)


def _from_v0(data: dict) -> ModelSpec:
    """The interim format: no imputation (a NaN feature keeps the score NaN), no HR excess, no person baseline."""
    _require(data, _V0_KEYS)
    features = _names(data["features"], "features")
    mean, scale = _scaler(data)
    n = len(features)
    return ModelSpec(
        name=_name(data["name"]),
        format=FORMAT_V0,
        input_features=features,
        feature_order=list(features),
        impute_median=np.full(n, np.nan),
        scaler_mean=_vector(mean, "scaler mean", n),
        scaler_scale=_vector(scale, "scaler scale", n),
        coef=_vector(data["coef"], "coef", n),
        intercept=_number(data["intercept"], "intercept"),
        threshold=_number(data["threshold"], "threshold"),
        lookback_s=_lookback(data.get("lookback_s")),
    )


def _from_v1(data: dict) -> ModelSpec:
    """The file format of docs/model-feature-spec.md section 6 (key names: see the module docstring)."""
    _require(data, _V1_KEYS)
    if data.get("format_version", 1) != 1:
        raise ValueError("format_version must be 1")
    inputs = _names(_pick(data, "input_features", "features"), "input_features")
    hr = _hr_excess(data.get("hr_excess"), inputs)
    baseline = _person_baseline(data.get("person_baseline"), inputs)
    order = [*inputs, *(f"{h}{EXCESS_SUFFIX}" for h in hr["hr_cols"])] if hr is not None else list(inputs)
    if "feature_order" in data and _names(data["feature_order"], "feature_order") != order:
        raise ValueError("feature_order must be input_features followed by the <hr_col>_excess names")
    mean, scale = _scaler(data)
    n = len(order)
    return ModelSpec(
        name=_name(_pick(data, "model", "name")),
        format=FORMAT_V1,
        input_features=inputs,
        feature_order=order,
        impute_median=_vector(data["impute_median"], "impute_median", n, allow_nan=True),
        scaler_mean=_vector(mean, "scaler_mean", n),
        scaler_scale=_vector(scale, "scaler_scale", n),
        coef=_vector(data["coef"], "coef", n),
        intercept=_number(data["intercept"], "intercept"),
        threshold=_number(data["threshold"], "threshold"),
        lookback_s=_lookback(data.get("lookback_s")),
        hr_excess=hr,
        person_baseline=baseline,
        version=_version(data),
        input_units=_input_units(data["input_units"]) if "input_units" in data else None,
    )


def unit_notes(spec: ModelSpec, raw: RawCfg) -> list[str]:
    """What the raw mapping must say for this model's inputs: one note per mismatch between a unit or channel the model
    was trained on and the raw settings. Messages name the model, feature prefixes and config values, never data."""
    bases = spec.base_features
    notes = []
    if any(f.startswith("motion_gyro_") and "deg/s" in (_unit(spec, f) or "") for f in bases):
        if abs(raw.gyro_scale - DEG_PER_RAD) > 1e-3:
            notes.append(f"model {spec.name}: gyroscope features are in deg/s but raw.gyro_scale is {raw.gyro_scale:g} "
                         f"(Android gives rad/s: use {DEG_PER_RAD})")
    if any(f.startswith("pressure_v1_") and "hPa" in (_unit(spec, f) or "") for f in bases):
        if raw.pressure_column != "v1":
            notes.append(f"model {spec.name}: pressure_v1 is hPa but raw.pressure_column is {raw.pressure_column}")
    if any(f.startswith("ppg_") for f in bases) and raw.ppg_source not in ("ppg", "ppgr:v5"):
        notes.append(f"model {spec.name}: PPG features read raw.ppg_source = {raw.ppg_source}; the decided pulse "
                     "source is ppg (SDK green), with ppgr:v5 as the fallback")
    if any(f.startswith("hrm_") for f in bases):
        notes.append(f"model {spec.name}: hrm_ features have no Watch 8 equivalent (12.5 Hz, 4 columns); scored on the "
                     "1 Hz bpm in raw.hrm_column")
    return notes


def _unit(spec: ModelSpec, prefix: str) -> str | None:
    """The unit string of the longest input_units key that prefix starts with; None without input_units or a match."""
    if spec.input_units is None:
        return None
    keys = [key for key in spec.input_units if prefix.startswith(key)]
    return spec.input_units[max(keys, key=len)] if keys else None


def _check(spec: ModelSpec) -> None:
    """Checks that need the registry or the whole model: feature names, the scale and the threshold. App-full names
    are accepted here; the raw adapter rejects the unknown ones when the features are computed."""
    baseline = spec.person_baseline["columns"] if spec.person_baseline is not None else []
    names = list(dict.fromkeys([*spec.base_features, *baseline]))
    unknown = [f for f in names if f not in REGISTRY and not is_app_full(f)]
    if unknown:
        raise ValueError(f"unknown feature(s): {', '.join(unknown)}; known: {', '.join(sorted(REGISTRY))}")
    if np.any(spec.scaler_scale <= 0):
        raise ValueError("scaler scale values must be > 0")
    if not 0 < spec.threshold < 1:
        raise ValueError("threshold must be in (0, 1)")


def _hr_excess(value: object, inputs: list[str]) -> dict | None:
    """The HR-excess step: the heart-rate columns, the motion columns that explain them, and a line per heart-rate column."""
    if value is None:
        return None
    if not isinstance(value, dict):
        raise ValueError("hr_excess must be an object or null")
    _require(value, _HR_KEYS, label="hr_excess")
    hr = _names(value["hr_cols"], "hr_excess.hr_cols")
    motion = _names(value["motion_cols"], "hr_excess.motion_cols")
    outside = [f for f in (*hr, *motion) if f not in inputs]
    if outside:
        raise ValueError(f"hr_excess feature(s) not in input_features: {', '.join(outside)}")
    clash = [f"{h}{EXCESS_SUFFIX}" for h in hr if f"{h}{EXCESS_SUFFIX}" in inputs]
    if clash:
        raise ValueError(f"input_features must not hold the HR-excess name(s): {', '.join(clash)}")
    lines = value["regressions"]
    if not isinstance(lines, dict) or set(lines) != set(hr):
        raise ValueError(f"hr_excess.regressions must hold exactly the names {', '.join(hr)}")
    for h in hr:
        if not isinstance(lines[h], dict) or "intercept" not in lines[h] or "coef" not in lines[h]:
            raise ValueError("hr_excess.regressions must hold an intercept and a coef per name")
    return {
        "hr_cols": hr,
        "motion_cols": motion,
        "motion_impute": _numbers_by_name(value["motion_impute"], "hr_excess.motion_impute", motion),
        "intercept": {h: _number(lines[h]["intercept"], "hr_excess.regressions.intercept") for h in hr},
        "coef": {h: _numbers_by_name(lines[h]["coef"], "hr_excess.regressions.coef", motion) for h in hr},
    }


def _person_baseline(value: object, inputs: list[str]) -> dict | None:
    """The person-baseline step: the base features to centre per person, and the minimum of earlier values."""
    stray = [f for f in inputs if f.endswith(PDEV_SUFFIX)]
    if value is None:
        if stray:
            raise ValueError(f"input_features hold *_pdev feature(s) without a person_baseline: {', '.join(stray)}")
        return None
    if not isinstance(value, dict):
        raise ValueError("person_baseline must be an object or null")
    _require(value, ("columns",), label="person_baseline")
    if "suffix" in value and value["suffix"] != PDEV_SUFFIX:
        raise ValueError("person_baseline.suffix must be _pdev")
    columns = _names(value["columns"], "person_baseline.columns")
    min_prior = value.get("min_prior", DEFAULT_MIN_PRIOR)
    if isinstance(min_prior, bool) or not isinstance(min_prior, int) or min_prior < 1:
        raise ValueError("person_baseline.min_prior must be an integer of at least 1")
    if any(c.endswith(PDEV_SUFFIX) for c in columns):
        raise ValueError("person_baseline.columns must be base features, not *_pdev names")
    expected = [f"{c}{PDEV_SUFFIX}" for c in columns]
    missing = [f for f in expected if f not in inputs]
    extra = [f for f in stray if f not in expected]
    if missing or extra:
        raise ValueError(f"input_features must hold the *_pdev features of person_baseline.columns exactly "
                         f"(missing: {', '.join(missing) or 'none'}; extra: {', '.join(extra) or 'none'})")
    return {"columns": columns, "min_prior": min_prior}


def _require(data: dict, keys: tuple[str, ...], label: str = "model") -> None:
    missing = [key for key in keys if key not in data]
    if missing:
        raise ValueError(f"{label} is missing key(s): {', '.join(missing)}")


def _pick(data: dict, key: str, alias: str) -> object:
    """The value of key, or of its alias when key is absent."""
    if key in data:
        return data[key]
    if alias in data:
        return data[alias]
    raise ValueError(f"model is missing key(s): {key}")


def _scaler(data: dict) -> tuple[object, object]:
    """The scaler mean and scale: the keys scaler_mean and scaler_scale, or the alias scaler {mean, scale}."""
    if "scaler" in data:
        scaler = data["scaler"]
        if not isinstance(scaler, dict) or "mean" not in scaler or "scale" not in scaler:
            raise ValueError("scaler must hold mean and scale")
        return scaler["mean"], scaler["scale"]
    _require(data, ("scaler_mean", "scaler_scale"))
    return data["scaler_mean"], data["scaler_scale"]


def _name(value: object) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError("model name must be a non-empty string")
    return value


def _version(data: dict) -> str | None:
    """The optional version label: a string when the key is present, else None."""
    if "version" in data and not isinstance(data["version"], str):
        raise ValueError("version must be a string")
    return data.get("version")


def _input_units(value: object) -> dict[str, str]:
    """The unit string of each feature prefix: a JSON object whose keys and values are strings."""
    if not isinstance(value, dict) or not all(isinstance(unit, str) for unit in value.values()):
        raise ValueError("input_units must map feature prefixes to unit strings")
    return dict(value)


def _names(value: object, label: str) -> list[str]:
    """A non-empty list of distinct feature names."""
    if (not isinstance(value, list) or not value or not all(isinstance(v, str) and v for v in value)
            or len(set(value)) != len(value)):
        raise ValueError(f"{label} must be a non-empty list of distinct feature names")
    return list(value)


def _numbers_by_name(value: object, label: str, names: list[str]) -> dict[str, float]:
    """One finite number per name, and no other key."""
    if not isinstance(value, dict) or set(value) != set(names):
        raise ValueError(f"{label} must hold exactly one number per name: {', '.join(names)}")
    return {name: _number(value[name], label) for name in names}


def _vector(value: object, label: str, count: int, allow_nan: bool = False) -> np.ndarray:
    """A list of count numbers, one per feature."""
    if not isinstance(value, list) or len(value) != count:
        raise ValueError(f"{label} must be a list of {count} numbers, one per feature")
    return np.array([_number(item, label, allow_nan) for item in value], dtype=float)


def _number(value: object, label: str, allow_nan: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a finite number")
    if allow_nan and math.isnan(value):
        return math.nan
    if not math.isfinite(value):
        raise ValueError(f"{label} must be a finite number")
    return float(value)


def _lookback(value: object) -> float | None:
    if value is None:
        return None
    seconds = _number(value, "lookback_s")
    if seconds <= 0:
        raise ValueError("lookback_s must be > 0")
    return seconds

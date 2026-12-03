"""Replay settings: dataclasses with defaults, read from and written to JSON."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field, is_dataclass
from pathlib import Path
from types import UnionType
from typing import Any, TypeVar, Union, get_args, get_origin, get_type_hints

_T = TypeVar("_T")
WINDOW_SOURCES = ("export", "recompute", "auto")
PDEV_MODES = ("survey_moments", "steps")
PDEV_RECORDS = ("on_wrist", "all")
HRM_SOURCES = ("hra", "hr")
FIELD_RATE_SENSORS = ("ACC", "GYR", "GRAV", "HRM", "HRM_RAW", "PRESSURE", "LIGHT")
_PPG_SOURCE = re.compile(r"ppg|ppgr:v(?:1[0-5]|[0-9])")


class ReplayConfigError(ValueError):
    """A setting, a config file or a model file cannot be used. Its message names settings and never holds data."""


@dataclass
class WindowsCfg:
    """Where the 60 s windows come from, and the app's pipeline parameters."""

    source: str = "auto"  # "export" | "recompute" | "auto" (export rows where present, else recompute from raw)
    min_ibi_ms: int = 300
    max_ibi_ms: int = 2000
    max_relative_change: float = 0.2
    max_consecutive_rejections: int = 5
    reference_timeout_s: float = 10.0
    min_accepted_ratio: float = 0.5
    motion_threshold: float = 10.0
    motion_percentile: float = 0.9

    def __post_init__(self) -> None:
        if self.source not in WINDOW_SOURCES:
            raise ReplayConfigError(f"windows.source must be one of {', '.join(WINDOW_SOURCES)}")


@dataclass
class RuleCfg:
    """The app's naive rule and its baseline schedule (BaselineWorker): nothing during the learning period, the first
    baseline from the learning period's windows, later ones from the rolling history, refreshed every refresh_hours
    from Warsaw midnight. A refresh with too little data keeps the previous baseline.

    learning_days is the app's learning period (DEFAULT_LEARNING_PERIOD_DAYS = 7). Set it to 0 when the test build
    used the debug baseline shortcut (BaselineShortcut), which has no learning period.
    """

    k: float = 1.5
    m: float = 1.5
    min_consecutive_windows: int = 2
    min_baseline_windows: int = 60
    mad_scale: float = 1.4826
    base_confidence: float = 0.6
    eda_rise_confidence: float = 0.8
    eda_rise_fraction: float = 0.1
    rolling_days: float = 14.0
    refresh_hours: float = 24.0
    learning_days: float = 7.0

    def __post_init__(self) -> None:
        if not (math.isfinite(self.learning_days) and self.learning_days >= 0):
            raise ReplayConfigError("rule.learning_days must be a number >= 0")


@dataclass
class MuteCfg:
    """Suppress alerts for a while after high motion."""

    minutes: float = 10.0
    motion_threshold: float = 10.0


@dataclass
class PersistenceCfg:
    """Fire only when k of the last m steps fired."""

    k: int = 3
    m: int = 4


@dataclass
class CooldownCfg:
    """Minimum gap between kept alerts, optional daily limit and quiet hours (Warsaw local time)."""

    minutes: float = 30.0
    daily_limit: int | None = None
    quiet_start: str | None = None
    quiet_end: str | None = None


@dataclass
class PersonalCfg:
    """Per-person offset and threshold, fitted on each person's first labelled surveys."""

    n_surveys: int = 20
    fit_offset: bool = True
    fit_threshold: bool = False  # Step 7: a per-person threshold hurts; only the offset is recommended (option kept)
    offset_l2: float = 1.0
    triggers: list[str] = field(default_factory=lambda: ["RANDOM", "ALERT", "MANUAL"])


@dataclass
class ScoringCfg:
    """How surveys are matched to alerts, and the motion and night definitions used in the report."""

    hit_before_min: float = 10.0
    hit_after_min: float = 3.0
    high_motion_threshold: float = 10.0
    post_motion_min: float = 10.0
    session_post_min: float = 10.0
    live_match_min: float = 3.0
    night_start: str = "22:00"
    night_end: str = "07:00"


@dataclass
class ModelCfg:
    """Person baselines of the model features (`<c>_pdev`): from the person's earlier survey moments, or every earlier
    on-wrist step (pdev_record)."""

    pdev_mode: str = "survey_moments"  # "survey_moments" | "steps"
    pdev_refresh_min: float = 60.0  # steps mode: how often the person median is refreshed
    pdev_record: str = "on_wrist"  # steps mode, which steps feed the person medians: "on_wrist" | "all" (the old rule)

    def __post_init__(self) -> None:
        if self.pdev_mode not in PDEV_MODES:
            raise ReplayConfigError(f"model.pdev_mode must be one of {', '.join(PDEV_MODES)}")
        if self.pdev_refresh_min <= 0:
            raise ReplayConfigError("model.pdev_refresh_min must be > 0")
        if self.pdev_record not in PDEV_RECORDS:
            raise ReplayConfigError(f"model.pdev_record must be one of {', '.join(PDEV_RECORDS)}")


@dataclass
class RawCfg:
    """How the watch's raw streams map onto the training sensors (raw_features.py). PENDING marks an open decision."""

    gyro_scale: float = 57.2958  # decided: the training gyroscope is deg/s and Android gives rad/s (spec appendix A.1)
    ppg_source: str = "ppg"  # decided 2026-11-26 from the on-wrist check: SDK green -> light_intensity (25 Hz)
    # "ppgr:v5" is an equivalent fallback when developer mode is off: the SDK stream needs Health Sensor developer mode,
    # the vendor stream does not. "ppgr:v<k>" picks any other vendor hr_raw channel k
    hrm_source: str = "hra"  # "hra" (Android bpm, accuracy <= 0 -> 0) or "hr" (SDK bpm, bpm <= 0 -> 0)
    hrm_columns: list[str] = field(default_factory=lambda: ["v1", "v2", "v3", "v4"])
    hrm_column: str = "v1"  # the column that holds bpm; the other three stay NaN
    pressure_columns: list[str] = field(default_factory=lambda: ["v1", "v2", "v3", "v4"])
    pressure_column: str = "v1"  # decided: v1 is hPa (spec appendix A.1)
    light_ffill_s: float = 300.0  # light is on change: one value per second, held for at most this long
    cov_rescale: bool = True  # cov_<S>_pre x (nominal rate / field rate): coverage = share of the expected samples
    field_rates: dict[str, float] = field(default_factory=lambda: {"HRM": 1.0})  # field sample rates (Hz) by sensor
    every_steps: int = 1  # compute every k-th grid step; the steps in between hold the last computed values

    def __post_init__(self) -> None:
        if not (math.isfinite(self.gyro_scale) and self.gyro_scale > 0):
            raise ReplayConfigError("raw.gyro_scale must be a number > 0")
        if not _PPG_SOURCE.fullmatch(self.ppg_source):
            raise ReplayConfigError("raw.ppg_source must be 'ppg' or 'ppgr:v0' to 'ppgr:v15'")
        if self.hrm_source not in HRM_SOURCES:
            raise ReplayConfigError(f"raw.hrm_source must be one of {', '.join(HRM_SOURCES)}")
        _four_columns(self.hrm_columns, self.hrm_column, "hrm")
        _four_columns(self.pressure_columns, self.pressure_column, "pressure")
        if not (math.isfinite(self.light_ffill_s) and self.light_ffill_s > 0):
            raise ReplayConfigError("raw.light_ffill_s must be a number > 0")
        if isinstance(self.every_steps, bool) or not isinstance(self.every_steps, int) or self.every_steps < 1:
            raise ReplayConfigError("raw.every_steps must be an integer >= 1")
        for sensor, rate in self.field_rates.items():
            if sensor not in FIELD_RATE_SENSORS:
                raise ReplayConfigError(
                    f"raw.field_rates: unknown sensor, must be one of {', '.join(FIELD_RATE_SENSORS)}")
            if not (math.isfinite(rate) and rate > 0):
                raise ReplayConfigError(f"raw.field_rates.{sensor} must be a number > 0")


def _four_columns(columns: list[str], column: str, label: str) -> None:
    """The four column names of a 4-column sensor table, and the one that holds the value."""
    if len(columns) != 4 or len(set(columns)) != 4 or column not in columns:
        raise ReplayConfigError(
            f"raw.{label}_columns must hold four distinct names, and raw.{label}_column one of them")


@dataclass
class VariantCfg:
    """One detector stack: the base detector and the filters or personalisation wrapped around it."""

    name: str
    detector: str  # "rule" or "model:<model-name>"
    mute: bool = False
    persistence: bool = False
    cooldown: bool = False
    personal: bool = False


@dataclass
class ReplayConfig:
    """All replay settings. `variants: None` means default_variants(model names)."""

    windows: WindowsCfg = field(default_factory=WindowsCfg)
    rule: RuleCfg = field(default_factory=RuleCfg)
    mute: MuteCfg = field(default_factory=MuteCfg)
    persistence: PersistenceCfg = field(default_factory=PersistenceCfg)
    cooldown: CooldownCfg = field(default_factory=CooldownCfg)
    personal: PersonalCfg = field(default_factory=PersonalCfg)
    scoring: ScoringCfg = field(default_factory=ScoringCfg)
    model: ModelCfg = field(default_factory=ModelCfg)
    raw: RawCfg = field(default_factory=RawCfg)
    variants: list[VariantCfg] | None = None
    lookback_s: float = 150.0

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ReplayConfig:
        """Settings from a dict. Missing keys keep their defaults; unknown keys raise ValueError."""
        return _build(cls, data, "config")

    @classmethod
    def load(cls, path: Path) -> ReplayConfig:
        """Settings from a JSON file (a partial file is fine)."""
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            raise ReplayConfigError("config file cannot be read as UTF-8 text") from None
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ReplayConfigError(f"config file is not valid JSON ({exc.msg}, line {exc.lineno})") from None
        return cls.from_dict(data)

    def to_dict(self) -> dict[str, Any]:
        """Plain JSON-serialisable dict of every setting."""
        return asdict(self)


def default_variants(model_names: list[str]) -> list[VariantCfg]:
    """The rule baselines, then five stacked variants per model."""
    variants = [
        VariantCfg("rule", "rule"),
        VariantCfg("rule+cooldown", "rule", cooldown=True),
        VariantCfg("rule+mute+persist+cooldown", "rule", mute=True, persistence=True, cooldown=True),
    ]
    for name in model_names:
        detector = f"model:{name}"
        variants += [
            VariantCfg(name, detector),
            VariantCfg(f"{name}+mute", detector, mute=True),
            VariantCfg(f"{name}+mute+persist", detector, mute=True, persistence=True),
            VariantCfg(f"{name}+mute+persist+cooldown", detector, mute=True, persistence=True, cooldown=True),
            VariantCfg(f"{name}+mute+persist+cooldown+personal", detector, mute=True, persistence=True,
                       cooldown=True, personal=True),
        ]
    return variants


def _build(cls: type[_T], data: Any, path: str) -> _T:
    """A dataclass from a mapping: nested sections are built recursively, unknown keys are named in the error."""
    if not isinstance(data, Mapping):
        raise ReplayConfigError(f"{path} must be an object")
    hints = get_type_hints(cls)
    unknown = [str(key) for key in data if key not in hints]
    if unknown:
        raise ReplayConfigError(f"unknown key(s) in {path}: {', '.join(unknown)}")
    kwargs = {key: _convert(hints[key], value, f"{path}.{key}") for key, value in data.items()}
    try:
        return cls(**kwargs)
    except TypeError as exc:  # a required field is missing
        raise ReplayConfigError(f"{path}: {exc}") from None


def _convert(hint: Any, value: Any, path: str) -> Any:
    """A section becomes its dataclass, a list of sections becomes a list of them; other values pass through."""
    if value is None:
        return None
    if is_dataclass(hint):
        return _build(hint, value, path)
    options = [hint]
    if get_origin(hint) in (Union, UnionType):
        options = [arg for arg in get_args(hint) if arg is not type(None)]
    if len(options) == 1 and get_origin(options[0]) is list:
        (item,) = get_args(options[0])
        if is_dataclass(item):
            if not isinstance(value, list):
                raise ReplayConfigError(f"{path} must be a list")
            return [_build(item, entry, f"{path}[{i}]") for i, entry in enumerate(value)]
    return value

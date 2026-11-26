"""Builds the detector variants of a run from the config: a base detector, then its personalisation and filters.

Variants that use the same base share one instance, so its output is computed once per recording.
"""

from __future__ import annotations

from replay.config import ReplayConfig, default_variants
from replay.detectors import Detector, LogRegDetector, RuleDetector
from replay.filters import ActivityMute, BaseDetector, Cooldown, FilteredDetector, Persistence, StepFilter
from replay.model_spec import ModelSpec
from replay.personal import PersonalizedDetector

MODEL_PREFIX = "model:"


def build_variants(cfg: ReplayConfig, models: dict[str, ModelSpec]) -> list[Detector]:
    """One detector per variant, named as the variant. Personal tuning wraps the unfiltered model; filters wrap that."""
    specs = cfg.variants if cfg.variants is not None else default_variants(list(models))
    names = [spec.name for spec in specs]
    duplicates = sorted({name for name in names if names.count(name) > 1})
    if duplicates:
        raise ValueError(f"variant name(s) used twice: {', '.join(duplicates)}")
    bases: dict[str, BaseDetector] = {}
    detectors: list[Detector] = []
    for spec in specs:
        base = _base(spec.detector, cfg, models, bases)
        if spec.personal:
            if not isinstance(base, LogRegDetector):
                raise ValueError(f"variant {spec.name}: personal tuning needs a model detector")
            detector: BaseDetector = PersonalizedDetector(base, cfg.personal, cfg.scoring, spec.name)
        else:
            detector = base
        step_filters: list[StepFilter] = []
        if spec.mute:
            step_filters.append(ActivityMute(cfg.mute))
        if spec.persistence:
            step_filters.append(Persistence(cfg.persistence))
        cooldown = Cooldown(cfg.cooldown) if spec.cooldown else None
        detectors.append(FilteredDetector(detector, step_filters, cooldown, spec.name))
    return detectors


def _base(detector: str, cfg: ReplayConfig, models: dict[str, ModelSpec], bases: dict[str, BaseDetector]) -> BaseDetector:
    """The shared unfiltered detector for a variant's detector setting ("rule" or "model:<name>")."""
    if detector in bases:
        return bases[detector]
    if detector == "rule":
        bases[detector] = RuleDetector(cfg)
    elif detector.startswith(MODEL_PREFIX):
        name = detector[len(MODEL_PREFIX):]
        if name not in models:
            raise ValueError(f"unknown model '{name}' in detector '{detector}'; loaded: {', '.join(models) or 'none'}")
        bases[detector] = LogRegDetector(models[name], cfg)
    else:
        raise ValueError(f"unknown detector '{detector}'; use 'rule' or 'model:<name>'")
    return bases[detector]

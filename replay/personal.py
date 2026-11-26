"""Per-person tuning of a model detector, fitted on that person's first labelled surveys. Strictly causal.

The fitted offset shifts the model's logit and the threshold is chosen for balanced accuracy on the same surveys.
Steps up to the tuning point are identical to the untuned model. The tuning point is the later of the last tuning
answer and the end of the last hit window the fit read (ref_at + hit_after_min), so no tuned step is one the fit read.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from replay.config import PersonalCfg, ScoringCfg
from replay.detectors import sigmoid
from replay.filters import BaseDetector
from replay.loader import Recording
from replay.stream import to_ns

_NS_PER_MINUTE = 60 * 1_000_000_000
_NEWTON_STEPS = 50
_THRESHOLDS = np.linspace(0.05, 0.95, 91)


class PersonalizedDetector(BaseDetector):
    """Wraps an unfiltered model detector; tunes offset and threshold per person from the first n_surveys labels."""

    def __init__(self, base: BaseDetector, cfg: PersonalCfg, scoring: ScoringCfg, name: str) -> None:
        model_threshold = getattr(base, "threshold", None)
        if model_threshold is None:
            raise ValueError("personal tuning needs a model detector with a threshold")
        self.base = base
        self.cfg = cfg
        self.scoring = scoring
        self.name = name
        self.model_threshold = float(model_threshold)
        self.fit_time: dict[str, pd.Timestamp | None] = {}
        self.fitted: dict[str, dict] = {}

    def run(self, rec: Recording, stream: pd.DataFrame) -> pd.DataFrame:
        base = self.base.run(rec, stream)
        labelled = _labelled_surveys(rec.surveys, self.cfg.triggers)
        if len(labelled) < self.cfg.n_surveys:
            self.fit_time[rec.person] = None
            return base
        used = labelled.iloc[: self.cfg.n_surveys]
        # The fit reads each used survey's hit window up to ref_at + hit_after_min, which can lie after the answer.
        read_until = used["ref_at"].max() + pd.Timedelta(minutes=self.scoring.hit_after_min)
        fit_time = max(used["answered_at"].iloc[-1], read_until)
        x, y = self._logits_at_surveys(base, used)
        offset = _fit_offset(x, y, self.cfg.offset_l2) if self.cfg.fit_offset else 0.0
        threshold = self._threshold(x, y, offset)
        self.fit_time[rec.person] = fit_time
        self.fitted[rec.person] = {"offset": offset, "threshold": threshold, "n_used": int(x.size)}
        return self._shifted(base, fit_time, offset, threshold)

    def _logits_at_surveys(self, base: pd.DataFrame, surveys: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Per survey: the highest base logit in its hit window, and its label. Surveys with no logit are skipped."""
        ns = to_ns(base.index)
        logit = base["logit"].to_numpy(dtype=float)
        refs = to_ns(surveys["ref_at"]).tolist()
        before = round(self.scoring.hit_before_min * _NS_PER_MINUTE)
        after = round(self.scoring.hit_after_min * _NS_PER_MINUTE)
        labels = (surveys["arousal"].to_numpy(dtype=float) > 50).astype(float)
        xs, ys = [], []
        for ref, label in zip(refs, labels.tolist()):
            lo = np.searchsorted(ns, ref - before, side="left")
            hi = np.searchsorted(ns, ref + after, side="right")
            values = logit[lo:hi]
            values = values[np.isfinite(values)]
            if values.size:
                xs.append(float(values.max()))
                ys.append(label)
        return np.asarray(xs, dtype=float), np.asarray(ys, dtype=float)

    def _threshold(self, x: np.ndarray, y: np.ndarray, offset: float) -> float:
        """Threshold with the best balanced accuracy when both classes are present; ties go to the model's threshold."""
        positive = y == 1
        negative = ~positive
        if not self.cfg.fit_threshold or not (positive.any() and negative.any()):
            return self.model_threshold
        pred = sigmoid(x + offset)[None, :] >= _THRESHOLDS[:, None]
        balanced = 0.5 * (
            (pred & positive).sum(axis=1) / positive.sum() + (~pred & negative).sum(axis=1) / negative.sum()
        )
        tied = _THRESHOLDS[np.isclose(balanced, balanced.max(), rtol=0.0, atol=1e-12)]
        return float(tied[np.argmin(np.abs(tied - self.model_threshold))])

    def _shifted(self, base: pd.DataFrame, fit_time: pd.Timestamp, offset: float, threshold: float) -> pd.DataFrame:
        """Base output up to fit_time; after it the logit is shifted and score and fire come from the new threshold."""
        after = to_ns(base.index) > to_ns(pd.DatetimeIndex([fit_time]))[0]
        logit = base["logit"].to_numpy(dtype=float) + np.where(after, offset, 0.0)
        score = np.where(after, sigmoid(logit), base["score"].to_numpy(dtype=float))
        fire = np.where(after, sigmoid(logit) >= threshold, base["fire"].to_numpy(dtype=bool))
        return pd.DataFrame({"score": score, "fire": fire, "logit": logit}, index=base.index)


def _labelled_surveys(surveys: pd.DataFrame, triggers: list[str]) -> pd.DataFrame:
    """Answered surveys of the given triggers with an arousal other than the neutral 50, in answer order."""
    keep = (
        surveys["answered_at"].notna()
        & surveys["arousal"].notna()
        & (surveys["arousal"] != 50)
        & surveys["trigger"].isin(triggers)
    )
    return surveys[keep].sort_values("answered_at", kind="stable")


def _fit_offset(x: np.ndarray, y: np.ndarray, l2: float) -> float:
    """argmin of the logistic loss of sigmoid(x + b) plus l2 * b**2, by Newton steps."""
    if x.size == 0:
        return 0.0
    b = 0.0
    for _ in range(_NEWTON_STEPS):
        p = sigmoid(x + b)
        gradient = np.sum(p - y) + 2.0 * l2 * b
        curvature = np.sum(p * (1.0 - p)) + 2.0 * l2
        if curvature <= 0:
            break
        step = gradient / curvature
        b -= step
        if abs(step) < 1e-9:
            break
    return float(b)

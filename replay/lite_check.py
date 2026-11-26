"""Q1 app-lite source check: the watch's own beats against the training beats from the raw PPG.

On every whole 5-minute step (UTC) whose raw window holds accelerometer and PPG samples, the training definition
(sensor_features.app_lite_features on the raw samples, via raw_features.app_lite_raw) is set next to the replay's
watch-source value (the registry's lite beat features, from the watch's IBIs). This is the known gap of
docs/model-feature-spec.md section 3.2. Only the pairs leave this module; scoring.py counts them.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from replay import raw_features
from replay.config import ReplayConfig
from replay.features import FeatureContext, compute_features
from replay.loader import Recording


def lite_source_pairs(rec: Recording, grid: pd.DatetimeIndex,
                      cfg: ReplayConfig) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Per app-lite beat feature: (watch-source values, raw-source values) on the checked steps, aligned. NaN marks a
    value that could not be computed. Empty arrays when no step qualifies. Needs rec.raw."""
    whole = grid[(grid.minute % 5 == 0) & (grid.second == 0)]
    raw = raw_features.app_lite_raw(rec.raw, whole, cfg.raw)
    keep = raw["has_raw"].to_numpy(dtype=bool)
    steps = whole[keep]
    watch = compute_features(list(raw_features.LITE_NAMES), FeatureContext(rec, steps, 150.0, cfg))
    return {name: (watch[name].to_numpy(dtype=float), raw[name].to_numpy(dtype=float)[keep])
            for name in raw_features.LITE_NAMES}

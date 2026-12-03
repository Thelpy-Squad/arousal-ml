"""On-wrist steps: the watch's rule for whether a step was worn on the body (ArousalRunner.onWrist, field-test spec 2.7).

A step t is on the wrist when the raw stream holds a valid SDK heart rate in [t - 60 s, t) and the watch is not
charging at t. A valid heart rate has bpm > 0 and a status that is empty or above 0 (ReadingMapper.isValidHeartRate).
Charging is the battery row with the latest ts at or before t, where charging == 1; without any such row the watch is
taken as not charging, because it reads an unknown battery as not charging.

Approximation: the watch reads its battery live at the step, while the raw bat row is written when each minute closes,
so the replay's charging state can lag the watch's by up to a minute.

The stream's worn flag (a raw minute in the 90 s before t) is not this signal: the charger counts as worn too.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from replay.rawstore import RawStore
from replay.stream import to_ns

HR_WINDOW_NS = 60 * 1_000_000_000
BATTERY_LOOKBACK_NS = 10 * 60 * 1_000_000_000


def on_wrist(store: RawStore | None, grid_ns: np.ndarray) -> np.ndarray:
    """Per grid step (epoch ns), True where the watch was on the wrist. All False without steps; the model refuses
    on_wrist without raw files before it gets here (detectors._with_person_baseline)."""
    grid_ns = np.asarray(grid_ns, dtype=np.int64)
    if store is None or grid_ns.size == 0:
        return np.zeros(grid_ns.size, dtype=bool)
    start = pd.Timestamp(int(grid_ns[0]) - BATTERY_LOOKBACK_NS, unit="ns", tz="UTC")
    end = pd.Timestamp(int(grid_ns[-1]) + 1, unit="ns", tz="UTC")
    loaded = store.load(("hr", "bat"), start, end)
    hr = loaded["hr"]
    bpm = hr["bpm"].to_numpy(dtype=float)
    status = hr["status"].to_numpy(dtype=float)
    valid = (bpm > 0) & (np.isnan(status) | (status > 0))
    beats = to_ns(hr["ts"])[valid]  # sorted: the store sorts each stream by ts
    heard = np.searchsorted(beats, grid_ns, side="left") > np.searchsorted(beats, grid_ns - HR_WINDOW_NS, side="left")
    bat = loaded["bat"]
    charging = np.zeros(grid_ns.size, dtype=bool)
    if len(bat):
        latest = np.searchsorted(to_ns(bat["ts"]), grid_ns, side="right") - 1  # last battery row at or before t
        flag = bat["charging"].to_numpy(dtype=float) == 1
        charging = (latest >= 0) & flag[np.maximum(latest, 0)]
    return heard & ~charging

"""Person baselines of model features (`<c>_pdev`): causal, from the person's own earlier values only.

c_pdev(t) = c(t) - median of the person's earlier finite values of c. As safe_ml.add_person_baseline_causal, a value is
NaN when c(t) is NaN or fewer than min_prior earlier finite values exist. Two modes (config ModelCfg.pdev_mode):

- survey_moments: the earlier values are the values of the person's survey moments, each read at its own value time
  (ref_at: the window ends there, as in training). A moment counts for a step only once the app holds it (its known
  time, see survey_moments): a step t uses the moments known strictly before t. The moments are the training windows,
  so the app can keep the same baseline.
- steps: the earlier values are all earlier on-wrist grid steps (every earlier step when no record is given, see
  ModelCfg.pdev_record). Off-wrist steps still get a deviation against the medians, but their values never feed one.
  The median is refreshed at every refresh instant (the first step plus k * refresh_ns) and a step uses the latest
  instant at or before it: cheaper, slightly stale.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from replay.config import PDEV_MODES
from replay.schema import SURVEY_TRIGGERS
from replay.stream import to_ns


def survey_moments(surveys: pd.DataFrame, alert_delay_ns: int) -> tuple[np.ndarray, np.ndarray]:
    """(value time, known time) in epoch ns of every survey moment the baseline may use, aligned row by row.

    The value time is ref_at, else prompted_at. The known time is when the app holds the moment: ref_at for RANDOM and
    MANUAL. An ALERT row is written only after its episode fired, so an ALERT is known at its prompted_at when it has
    one, else at ref_at + alert_delay_ns (the decision delay and one watch send interval). OTHER moments and rows
    without a time are left out. Which ALERT moments exist depends on the app's live rule, not on the replayed variant.
    """
    if surveys.empty:
        empty = np.zeros(0, dtype=np.int64)
        return empty, empty
    column = "ref_at" if "ref_at" in surveys.columns else "prompted_at"
    value = pd.to_datetime(surveys[column], utc=True)
    prompted = pd.to_datetime(surveys["prompted_at"], utc=True)
    alert = surveys["trigger"] == "ALERT"
    delayed = value.where(~alert, value + pd.Timedelta(nanoseconds=alert_delay_ns))
    known = prompted.where(alert & prompted.notna(), delayed)
    keep = (value.notna() & surveys["trigger"].isin(SURVEY_TRIGGERS)).to_numpy(dtype=bool)
    return to_ns(value[keep]), to_ns(known[keep])


def baseline(values: np.ndarray, grid_ns: np.ndarray, moments: tuple[np.ndarray, np.ndarray] | None,
             moment_values: np.ndarray | None, *, mode: str, min_prior: int, refresh_ns: int,
             record: np.ndarray | None = None) -> np.ndarray:
    """The causal person median for every grid step (NaN where it is not available). See the module docstring.

    In survey_moments mode, moments is (value time, known time) from survey_moments and moment_values holds the
    feature at each moment's value time, aligned with them. In steps mode the grid values are used instead; record
    (bool per grid step) says which of them feed the medians, and None means every step. survey_moments ignores record.
    """
    if mode == "survey_moments":
        return _survey_baseline(grid_ns, moments[1], moment_values, min_prior)
    if mode == "steps":
        return _step_baseline(values, grid_ns, min_prior, refresh_ns, record)
    raise ValueError(f"pdev mode must be one of {', '.join(PDEV_MODES)}")


def deviation(values: np.ndarray, grid_ns: np.ndarray, moments: tuple[np.ndarray, np.ndarray] | None,
              moment_values: np.ndarray | None, *, mode: str, min_prior: int, refresh_ns: int,
              record: np.ndarray | None = None) -> np.ndarray:
    """values minus their causal person median, NaN where either is missing. record: see baseline."""
    median = baseline(values, grid_ns, moments, moment_values, mode=mode, min_prior=min_prior, refresh_ns=refresh_ns,
                      record=record)
    return values - median


def _median_of(prior: np.ndarray, min_prior: int) -> float:
    """Median of the finite values of prior, NaN when there are fewer than min_prior of them."""
    finite = prior[np.isfinite(prior)]
    return float(np.median(finite)) if finite.size and finite.size >= min_prior else np.nan


def _survey_baseline(grid_ns: np.ndarray, known_ns: np.ndarray, moment_values: np.ndarray,
                     min_prior: int) -> np.ndarray:
    """The median of the moment values known before each step (known strictly before t), in known-time order."""
    order = np.argsort(known_ns, kind="stable")
    known = known_ns[order]
    prior = moment_values[order]
    before = np.searchsorted(known, grid_ns, side="left")  # moments known strictly before each step
    counts, inverse = np.unique(before, return_inverse=True)
    per_count = np.array([_median_of(prior[:m], min_prior) for m in counts.tolist()], dtype=float)
    return per_count[inverse]


def _step_baseline(values: np.ndarray, grid_ns: np.ndarray, min_prior: int, refresh_ns: int,
                   record: np.ndarray | None = None) -> np.ndarray:
    """The median of all earlier recorded steps, taken at each refresh instant and used until the next one.

    Steps that are not recorded (record False) never feed a median, so min_prior counts recorded finite values only.
    The refresh instants do not move: they are anchored at the first grid step, recorded or not.
    """
    if grid_ns.size == 0:
        return np.zeros(0)
    prior = values if record is None else np.where(record, values, np.nan)
    start = int(grid_ns[0])
    slot = (grid_ns - start) // refresh_ns  # the latest refresh instant at or before each step
    slots, inverse = np.unique(slot, return_inverse=True)
    per_slot = np.array(
        [_median_of(prior[:int(np.searchsorted(grid_ns, start + k * refresh_ns, side="left"))], min_prior)
         for k in slots.tolist()],
        dtype=float,
    )
    return per_slot[inverse]

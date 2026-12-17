"""Derive gripper modes from reviewed feedback events within valid segments."""
import numpy as np


def feedback_labels(arrays, events, *, excluded=False):
    """Return 0 for close/hold, 1 for open and NaN for unknown intent.

    Events are the reviewed records for one episode with inclusive grid bounds.
    The original experiment excluded wt_data_035 pending dense review.
    """
    state = arrays["observation_state"]
    labels = np.full(len(state), np.nan, dtype=np.float32)
    if excluded:
        return labels
    good = (arrays["numeric_valid"] & arrays["image_valid"].all(axis=1)
            & arrays["observation_valid"] & np.isfinite(state).all(axis=1))
    connected = good[:-1] & good[1:] & arrays["action_valid"][:len(state) - 1]
    starts = np.flatnonzero(good & ~np.r_[False, connected])
    stops = np.flatnonzero(good & ~np.r_[connected, False]) + 1
    modes = {"release": 1, "close": 0}
    changes = sorted((int(e["start_grid"]), int(e["end_grid"]), modes[e["kind"]])
                     for e in events)
    for start, stop in zip(starts, stops):
        if state[start, 9] >= 0.075:
            labels[start:stop] = 1
        for first, last, mode in changes:
            if start <= first <= last < stop:
                labels[first:stop] = mode
    return labels

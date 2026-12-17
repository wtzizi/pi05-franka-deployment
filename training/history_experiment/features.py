"""Pure past-only features. Original masks, Action and arrays are never changed."""
import numpy as np


def eligible(a, anchors):
    t = np.asarray(anchors, dtype=np.int64)
    previous = np.maximum(t - 1, 0)
    good = (t > 0) & a['action_valid'][previous] & a['observation_valid'][previous]
    good &= a['numeric_valid'][previous] & a['image_valid'][previous].all(axis=1)
    good &= np.isfinite(a['action'][previous]).all(axis=1)
    good &= np.isfinite(a['observation_state'][previous]).all(axis=1)
    good &= np.isfinite(a['observation_state'][t]).all(axis=1)
    return t[good]


def history7(a, anchors):
    t = np.asarray(anchors, dtype=np.int64)
    if not np.array_equal(eligible(a, t), t):
        raise ValueError('Invalid or missing previous transition')
    result = np.c_[
        a['action'][t - 1, :6],
        a['observation_state'][t, 9] - a['observation_state'][t - 1, 9]
    ].astype(np.float32)
    if not np.isfinite(result).all():
        raise ValueError('Nonfinite history')
    return result


def state17(a, anchors):
    return np.c_[a['observation_state'][anchors], history7(a, anchors)].astype(np.float32)

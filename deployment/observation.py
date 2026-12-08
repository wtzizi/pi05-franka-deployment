"""Physical inputs to the step-11400 policy, before training transforms."""
import numpy as np
from scipy.spatial.transform import Rotation


def rotation(state):
    x, y = state[3:6], state[6:9]
    matrix = np.column_stack((x, y, np.cross(x, y)))
    if not np.allclose(matrix.T @ matrix, np.eye(3), atol=1e-4):
        raise ValueError("invalid rotation columns")
    return Rotation.from_matrix(matrix)


def state17(previous, current):
    previous, current = np.asarray([previous, current], dtype=np.float64)
    if current.shape != (10,) or not np.isfinite([previous, current]).all():
        raise ValueError("two finite State10 measurements required")
    delta_rotation = rotation(current) * rotation(previous).inv()
    return np.r_[current, current[:3] - previous[:3], delta_rotation.as_rotvec(),
                 current[9] - previous[9]].astype(np.float32)

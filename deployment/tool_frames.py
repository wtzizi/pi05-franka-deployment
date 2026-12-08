"""Bridge the recorded Franka-Hand frame and the active 2F85 frame.

The training frame below is a deployment assumption pending historical
configuration confirmation. Tool inertial settings are independent of this map.
"""
import numpy as np
from scipy.spatial.transform import Rotation

def frame_transform(yaw, z):
    transform = np.eye(4)
    transform[:3, :3] = Rotation.from_euler("z", yaw).as_matrix()
    transform[2, 3] = z
    return transform

F_T_TRAINING = frame_transform(-np.pi / 4, .1034)
F_T_CURRENT = frame_transform(0, .174)

def pose_matrix(pose):
    pose = np.asarray(pose, dtype=float)
    if pose.shape != (7,) or not np.isfinite(pose).all():
        raise ValueError("finite xyz,wxyz pose required")
    q = pose[[4, 5, 6, 3]]
    if np.linalg.norm(q) < 1e-8:
        raise ValueError("zero quaternion")
    transform = np.eye(4)
    transform[:3, :3] = Rotation.from_quat(q).as_matrix()
    transform[:3, 3] = pose[:3]
    return transform

def matrix_pose(transform):
    q = Rotation.from_matrix(transform[:3, :3]).as_quat()
    return np.r_[transform[:3, 3], q[3], q[:3]]

def current_to_training(pose):
    return matrix_pose(pose_matrix(pose) @ np.linalg.inv(F_T_CURRENT) @ F_T_TRAINING)

def training_to_current(pose):
    return matrix_pose(pose_matrix(pose) @ np.linalg.inv(F_T_TRAINING) @ F_T_CURRENT)

def require_current_tool(transform):
    value = np.asarray(transform, dtype=float)
    if value.shape == (16,):
        value = value.reshape(4, 4).T
    if value.shape != (4, 4) or not np.allclose(value, F_T_CURRENT, atol=1e-6, rtol=0):
        raise ValueError("active TCP differs from the configured 2F85 frame")

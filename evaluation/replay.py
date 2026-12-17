"""Replay saved 16-step predictions through the deployment decoder on CPU."""
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from deployment.timed_actions import absolute_targets

DATA = Path(__file__).with_name("data") / "openloop.npz"
# Absolute starting poses were removed. Left increments preserve relative motion.
ORIGIN = np.r_[0, 0, 0, 1, 0, 0, 0, 1, 0, np.zeros(8)]


def decode(actions):
    targets = [absolute_targets(ORIGIN, chunk, 0.0) for chunk in actions]
    poses = np.array([[item.pose for item in row] for row in targets])
    modes = np.array([[item.gripper_open for item in row] for row in targets])
    rotations = Rotation.from_quat(poses[..., [4, 5, 6, 3]].reshape(-1, 4))
    return poses[..., :3], rotations, modes


def relative_motion(states):
    """Express a measured window relative to its first TCP in base-frame axes."""
    states = np.asarray(states, dtype=float)
    x, y = states[:, 3:6], states[:, 6:9]
    rotations = Rotation.from_matrix(np.stack([x, y, np.cross(x, y)], axis=-1))
    return states[1:, :3] - states[0, :3], (rotations[1:] * rotations[0].inv()).as_rotvec()


def replay(path=DATA):
    with np.load(path, allow_pickle=False) as data:
        predicted, expected = data["predicted"], data["expected"]
        positions, tasks = data["position"], data["task"]
        errors = window_errors(predicted, expected, positions, data["rotation"])
    switching = np.any(np.diff(expected[..., 6], axis=1) != 0, axis=1)
    groups = {"all": np.ones(len(tasks), dtype=bool), "pen": tasks == "pen",
              "tape": tasks == "tape", "switch": switching, "hold": ~switching}
    return {
        name: {"windows": int(mask.sum()), **{k: float(v[mask].mean()) for k, v in errors.items()}}
        for name, mask in groups.items() if mask.any()
    }


def window_errors(predicted, expected, positions, rotation_vectors):
    rotations = Rotation.from_rotvec(rotation_vectors.reshape(-1, 3))

    # Check the action convention against independently recorded state endpoints.
    gt_pos, gt_rot, _ = decode(expected)
    np.testing.assert_allclose(gt_pos, positions, atol=3e-6, rtol=0)
    np.testing.assert_allclose((gt_rot * rotations.inv()).magnitude(), 0, atol=3e-5)
    pos, rot, opened = decode(predicted)
    distance = 1000 * np.linalg.norm(pos - positions, axis=-1)
    rmse = np.sqrt(np.mean(distance**2, axis=1))
    angle = (rot * rotations.inv()).magnitude().reshape(distance.shape)
    labels = expected[..., 6]
    correct = opened == labels
    return dict(rmse_mm=rmse, final_mm=distance[:, -1], angle_rad=angle.mean(axis=1),
                accuracy=correct.mean(axis=1))


if __name__ == "__main__":
    print("Step 11400  |  Open-loop validation  |  16 steps per window")
    print("group      windows    RMSE/mm   final/mm   angle/rad    gripper")
    for group, row in replay().items():
        print(f"{group:9} {row['windows']:8} {row['rmse_mm']:10.3f} {row['final_mm']:10.3f}"
              f" {row['angle_rad']:11.5f} {row['accuracy']:10.3%}")

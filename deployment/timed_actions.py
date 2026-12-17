"""Timestamped sequential-delta scheduling. All outputs are absolute targets."""
from dataclasses import dataclass
import math
import numpy as np
from scipy.spatial.transform import Rotation
from .observation import rotation

FPS = 24.0

@dataclass
class TimedTarget:
    deadline: float
    pose: np.ndarray
    gripper_open: bool

def absolute_targets(state17, actions, observation_time):
    state = np.asarray(state17, dtype=float)
    actions = np.asarray(actions, dtype=float)
    if state.shape != (17,) or actions.shape != (16, 7):
        raise ValueError("State17 and H16 x 7 required")
    if not np.isfinite(state).all() or not np.isfinite(actions).all():
        raise ValueError("finite state and actions required")
    position = state[:3].copy()
    orientation = rotation(state[:10])
    targets = []
    for index, action in enumerate(actions):
        position = position + action[:3]
        orientation = Rotation.from_rotvec(action[3:6]) * orientation
        xyzw = orientation.as_quat()
        targets.append(TimedTarget(observation_time+(index+1)/FPS,
                                   np.r_[position, xyzw[3], xyzw[:3]],
                                   bool(action[6] >= .5)))
    return targets

def select_chunk(decoded, now, size, *, overlap):
    """Decode all deltas first. A later absolute goal still includes the skipped prefix."""
    start = 0
    if overlap:
        start = sum(item.deadline <= now + 1e-8 for item in decoded)
    if start == len(decoded):
        raise RuntimeError("prediction horizon expired; old actions discarded")
    return start, decoded[start:start + size]


class TimedActionQueue:
    def __init__(self, max_join_m=.005, max_join_rad=.05):
        self.targets = []
        self.last_observation_time = -math.inf
        self.max_join_m = max_join_m
        self.max_join_rad = max_join_rad

    def offer(self, state, actions, observation_time, now):
        if observation_time <= self.last_observation_time or now < observation_time:
            return dict(accepted=False, reason="out_of_order")
        decoded = absolute_targets(state, actions, observation_time)
        future = [t for t in decoded if t.deadline > now + 1e-8]
        if not future:
            return dict(accepted=False, reason="expired_horizon")
        old_future = [t for t in self.targets if t.deadline > now + 1e-8]
        result = dict(skipped=16-len(future))
        if old_future:
            old = min(old_future, key=lambda t: abs(t.deadline-future[0].deadline))
            translation = float(np.linalg.norm(old.pose[:3]-future[0].pose[:3]))
            old_r = Rotation.from_quat(old.pose[[4,5,6,3]])
            new_r = Rotation.from_quat(future[0].pose[[4,5,6,3]])
            angle = float((new_r*old_r.inv()).magnitude())
            result.update(join_m=translation, join_rad=angle)
            if translation > self.max_join_m or angle > self.max_join_rad:
                return dict(**result, accepted=False, reason="join_rejected")
        self.targets = future
        self.last_observation_time = observation_time
        return dict(**result, accepted=True, remaining=len(future))

    def due(self, now):
        due = [t for t in self.targets if t.deadline <= now + 1e-8]
        self.targets = [t for t in self.targets if t.deadline > now + 1e-8]
        # Missed wall-clock deadlines consume old slots without a command burst.
        return due[-1] if due else None


def controller_targets(state17, actions, observation_time):
    """Decode in the training frame, then map every absolute target to active TCP."""
    from .tool_frames import training_to_current
    return [TimedTarget(t.deadline, training_to_current(t.pose), t.gripper_open)
            for t in absolute_targets(state17, actions, observation_time)]

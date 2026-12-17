"""Simulate delayed inference on a known constant-velocity path."""
import json

import numpy as np

# Support both python -m deployment.<name> and direct script execution.
if not __package__:
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "deployment"

from .timed_actions import FPS, TimedActionQueue


def simulate(delay=0.32, ticks=120):
    queue = TimedActionQueue()
    actions = np.zeros((16, 7))
    actions[:, 0] = 0.001
    actions[:, 6] = 1
    speed = FPS * actions[0, 0]
    targets = missing = offers = 0
    next_observation = 0.0
    for tick in range(ticks):
        now = tick / FPS
        target = queue.due(now)
        if target:
            targets += 1
            np.testing.assert_allclose(target.pose[0], 0.35 + speed * target.deadline, atol=1e-9)
        elif targets:
            missing += 1
        if next_observation + delay <= now:
            x = 0.35 + speed * next_observation
            state = np.r_[x, 0, 0.5, 1, 0, 0, 0, 1, 0, 0.08, 0.001, np.zeros(6)]
            result = queue.offer(state, actions, next_observation, now)
            if not result["accepted"]:
                raise RuntimeError(result["reason"])
            offers += 1
            next_observation = offers * 8 / FPS
    return dict(delay_ms=delay * 1000, chunks=offers, targets_checked=targets,
                missing_ticks_after_start=missing, simulation=True, robot_commands_sent=0)


if __name__ == "__main__":
    print(json.dumps(simulate(), indent=2))

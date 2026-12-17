"""Capture one read-only pair of adjacent 24 Hz samples from the formal ROS topics."""
import argparse
import threading
import time
from pathlib import Path

import numpy as np
import rclpy
from rclpy.executors import MultiThreadedExecutor
from reactive_diffusion_policy.real_world.model_deployment.observation_node import (
    GRIPPER_TOPIC, TCP_TOPIC, PolicyObservationNode,
)
# Support both python -m deployment.<name> and direct script execution.
if not __package__:
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "deployment"

from .observation import state17
from .tool_frames import current_to_training
from reactive_diffusion_policy.real_world.model_deployment.observation import state10_from_pose_gripper


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--tool-frame", choices=["2f85", "training"], default="2f85")
    parser.add_argument("--duration", type=float, default=0)
    args = parser.parse_args()
    rclpy.init()
    node = PolicyObservationNode(prompt=args.prompt)
    executor = MultiThreadedExecutor(num_threads=3)
    executor.add_node(node)
    thread = threading.Thread(target=executor.spin)
    thread.start()
    try:
        previous = None
        deadline = float("inf") if args.duration < 0 else time.monotonic() + (args.duration or 15)
        count = 0
        previous_state = None
        while time.monotonic() < deadline:
            obs = node.wait_for_observation(after_id=previous.observation_id if previous else -1, timeout=1)
            if obs is None:
                previous = None
                previous_state = None
                continue
            current_state = obs.model_input["state"]
            if args.tool_frame == "2f85":
                training_pose = current_to_training(obs.measured_tcp_wxyz)
                current_state = state10_from_pose_gripper(training_pose, current_state[9])
            if previous and obs.observation_id == previous.observation_id + 1:
                gaps = [obs.source_timestamps[k] - previous.source_timestamps[k]
                        for k in (TCP_TOPIC, GRIPPER_TOPIC)]
                if all(0 < gap < 1.5 / 24 for gap in gaps):
                    d = obs.model_input
                    state = state17(previous_state, current_state)
                    temporary = Path(args.output).with_suffix(".tmp.npz")
                    np.savez(temporary, captured_monotonic=time.monotonic(), control_monotonic=obs.control_monotonic_ns / 1e9, observation_id=obs.observation_id, external=d["external"], wrist=d["wrist"],
                                        curr=current_state, prev=previous_state, state=state, controller_pose=obs.measured_tcp_wxyz, tool_frame=args.tool_frame,
                                        prompt=d["prompt"], gaps=gaps,
                                        topics=list(obs.source_timestamps),
                                        timestamps=list(obs.source_timestamps.values()),
                                        ages_ms=list(obs.source_ages_ms.values()))
                    temporary.replace(args.output)
                    count += 1
                    if not args.duration:
                        print("state17", state, "source gaps (s)", gaps)
                        return
            previous = obs
            previous_state = current_state
        if count == 0:
            raise RuntimeError("no adjacent valid observations")
        print("valid observations published", count, flush=True)
    finally:
        executor.shutdown()
        thread.join()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()

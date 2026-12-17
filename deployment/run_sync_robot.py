"""Synchronous H16 bridge. Read fresh observation, infer, consume first K actions."""
import argparse
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
import json
import signal
import threading
import time
from pathlib import Path
import numpy as np
import requests
# Support both python -m deployment.<name> and direct script execution.
if not __package__:
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "deployment"

from .observation import state17
from .timed_actions import FPS, absolute_targets, select_chunk
from .prediction import infer_next
from .tool_frames import training_to_current, require_current_tool
from scipy.spatial.transform import Rotation
from .pose_slew import PoseSlew, bounded_vector


def make_robot():
    from reactive_diffusion_policy.real_world.model_deployment.robot_client import ModelRobotClient
    return ModelRobotClient("192.0.2.10", 8092, timeout=0.2, lease_duration_s=0.5)


def healthy(robot):
    status = robot.status()
    if not status["backend_ready"] or not status["rt_state_fresh"] or status["rt_fault_latched"]:
        raise RuntimeError("RT feedback invalid")


def verify_current_tcp():
    import zmq
    from deoxys.proto.franka_interface.franka_robot_state_pb2 import FrankaRobotStateMessage
    context = zmq.Context()
    socket = context.socket(zmq.SUB)
    socket.subscribe(b"")
    socket.setsockopt(zmq.RCVTIMEO, 2000)
    socket.connect("tcp://192.0.2.11:5556")
    try:
        require_current_tool(FrankaRobotStateMessage.FromString(socket.recv()).F_T_EE)
    finally:
        socket.close(0)
        context.term()


def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("observation", type=Path)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--no-acceleration-smoothing", action="store_true")
    parser.add_argument("--gripper", action="store_true")
    parser.add_argument("--overlap-inference", action="store_true",
                        help="Prefetch one prediction during execution; discard elapsed action slots")
    parser.add_argument("--target-duration-s", type=float, default=.08)
    parser.add_argument("--response-gain", type=float, default=4.)
    parser.add_argument("--chunk-size", type=int, default=8)
    parser.add_argument("--duration", type=float, default=10)
    parser.add_argument("--training-tcp", choices=["legacy-hand", "2f85"], required=True)
    parser.add_argument("--speed-mm-s", type=float, default=20)
    parser.add_argument("--accel-mm-s2", type=float, default=40)
    parser.add_argument("--angular-speed-rad-s", type=float, default=.05)
    parser.add_argument("--angular-accel-rad-s2", type=float, default=.1)
    parser.add_argument("--log", type=Path, required=True)
    args = parser.parse_args(argv)
    if not 1 <= args.chunk_size <= 16:
        parser.error("K=1..16 required")
    if not (np.isfinite(args.duration) and args.duration >= 0
            and np.isfinite(args.speed_mm_s) and args.speed_mm_s > 0):
        parser.error("duration must be finite and >= 0 (0=until Ctrl+C); speed must be finite and > 0")
    if not (np.isfinite(args.accel_mm_s2) and 0 < args.accel_mm_s2 <= 40 and 0 < args.angular_speed_rad_s <= .05
            and 0 < args.angular_accel_rad_s2 <= .1):
        parser.error("acceleration/angular limits exceed configured engineering range")
    if not np.isfinite(args.target_duration_s) or not 1/60 <= args.target_duration_s <= .5:
        parser.error("target duration must be within [1/60, .5] seconds")
    if not np.isfinite(args.response_gain) or not 0 < args.response_gain <= 8:
        parser.error("response gain must be within (0, 8]")
    return args


def main(argv=None):
    args = parse_args(argv)
    stop = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.set())
    run(args, stop)


def run(args, stop):
    robot = make_robot()
    session = requests.Session()
    session.trust_env = False
    journal = []
    claimed = False
    heartbeat_thread = None
    heartbeat_errors = []
    gripper_mode = None
    pool = ThreadPoolExecutor(max_workers=1) if args.overlap_inference else None
    pending = None

    frame = "2f85" if args.training_tcp == "legacy-hand" else "training"

    def prefetch(after_time, after_id):
        with requests.Session() as peer:
            peer.trust_env = False
            return infer_next(peer, args.observation, after_time, after_id, frame,
                              stop, time.monotonic() + 1, timeout=1)

    def heartbeat():
        peer = make_robot()
        peer.control_token = robot.control_token
        try:
            while not stop.wait(0.1):
                healthy(peer)
                peer.heartbeat()
        except Exception as error:
            heartbeat_errors.append(str(error))
            stop.set()
        finally:
            peer.close()

    try:
        metadata = session.get("http://127.0.0.1:8011/healthz",timeout=2).json()
        if not metadata.get("warmed_up") or metadata.get("horizon") != 16 or metadata.get("state_dim") != 17:
            raise RuntimeError("policy contract mismatch")
        healthy(robot)
        verify_current_tcp()
        initial = np.asarray(robot.state()["leftRobotTCP"],dtype=float)
        follower = PoseSlew(initial)
        correction = np.zeros(3)
        if args.execute:
            robot.claim()
            claimed = True
            heartbeat_thread = threading.Thread(target=heartbeat)
            heartbeat_thread.start()
        previous_chunk_end = time.monotonic()
        deadline = previous_chunk_end + 15
        active = False
        previous_id = -1
        while not stop.is_set() and time.monotonic() < deadline:
            healthy(robot)
            if args.overlap_inference:
                if pending is None:
                    pending = pool.submit(prefetch, previous_chunk_end, previous_id)
                try:
                    packet = pending.result(timeout=.02)
                except FutureTimeout:
                    continue
                pending = None
            else:
                packet = infer_next(session, args.observation, previous_chunk_end, previous_id,
                                    frame, stop, deadline, timeout=10)
            if packet is None:
                break
            previous_id = sequence = packet.sequence
            captured = packet.captured
            healthy(robot)
            if time.monotonic() >= deadline:
                break
            if not active:
                active = True
                deadline = time.monotonic() + args.duration if args.duration else float("inf")
            if stop.is_set():
                break
            if time.monotonic()-captured > 1:
                raise RuntimeError("inference result exceeded one-second budget")
            state = state17(packet.previous, packet.current)
            decoded = absolute_targets(state, packet.actions, captured)
            chunk_start = time.monotonic()
            skipped, selected = select_chunk(decoded, chunk_start, args.chunk_size,
                                             overlap=args.overlap_inference)
            journal.append(dict(event="prediction",id=sequence,first_action=skipped,skipped_steps=skipped,
                                observation_age_ms=(chunk_start-captured)*1000,
                                latency_ms=packet.latency_ms,chunk_size=len(selected),
                                target_duration_s=args.target_duration_s,response_gain=args.response_gain,
                                overlap=args.overlap_inference,prompt=packet.prompt))
            if args.overlap_inference:
                pending = pool.submit(prefetch, chunk_start, previous_id)
            for local_index,item in enumerate(selected):
                index = skipped + local_index
                if stop.is_set() or time.monotonic() >= deadline:
                    break
                if stop.wait(max(0,chunk_start+local_index/FPS-time.monotonic())):
                    break
                healthy(robot)
                measured = np.asarray(robot.state()["leftRobotTCP"],dtype=float)
                if stop.is_set() or time.monotonic() >= deadline:
                    break
                goal = training_to_current(item.pose) if args.training_tcp == "legacy-hand" else item.pose
                # Speed/acceleration constraints are an explicit trial adaptation.
                if args.no_acceleration_smoothing:
                    reference = follower.velocity_step(goal,1/FPS,speed=args.speed_mm_s/1000,
                                                       angular_speed=args.angular_speed_rad_s)
                else:
                    reference = follower.step(goal,1/FPS,speed=args.speed_mm_s/1000,
                                              acceleration=args.accel_mm_s2/1000,
                                              angular_speed=args.angular_speed_rad_s,
                                              angular_acceleration=args.angular_accel_rad_s2,
                                              response_gain=args.response_gain)
                correction += bounded_vector(.8*(reference[:3]-measured[:3])/FPS,.0006/FPS)
                correction = bounded_vector(correction,.0015)
                command = reference.copy()
                command[:3] += correction
                if np.linalg.norm(command[:3]-measured[:3]) > .015:
                    raise RuntimeError("tracking gap exceeded 15 mm")
                current_rotation = Rotation.from_quat(measured[[4,5,6,3]])
                target_rotation = Rotation.from_quat(command[[4,5,6,3]])
                if (target_rotation*current_rotation.inv()).magnitude() > .05:
                    raise RuntimeError("rotation tracking gap exceeded .05 rad")
                if stop.is_set() or time.monotonic() >= deadline:
                    break
                if args.execute:
                    robot.move_tcp(command,target_duration_s=args.target_duration_s)
                    if args.gripper and not stop.is_set() and item.gripper_open != gripper_mode:
                        robot.move_gripper(.080 if item.gripper_open else 0.,velocity_m_s=.03)
                        gripper_mode = item.gripper_open
                        journal.append(dict(event="gripper",at=time.monotonic(),
                                            open=gripper_mode,width_m=.080 if gripper_mode else 0.,
                                            executed=True))
                journal.append(dict(event="target",at=time.monotonic(),id=sequence,index=index,
                                    raw_goal=goal.tolist(),reference=reference.tolist(),
                                    command=command.tolist(),measured=measured.tolist(),
                                    gripper_open=item.gripper_open,executed=args.execute))
            stop.wait(max(0,chunk_start+len(selected)/FPS-time.monotonic()))
            previous_chunk_end = time.monotonic()
        if not any(row["event"] == "target" for row in journal):
            raise RuntimeError("No synchronized targets produced")
        if heartbeat_errors:
            raise RuntimeError(heartbeat_errors[0])
    finally:
        stop.set()
        if heartbeat_thread:
            heartbeat_thread.join(timeout=1)
        try:
            if claimed:
                robot.release()
        finally:
            robot.close()
            session.close()
            if pool:
                pool.shutdown(wait=True, cancel_futures=True)
            args.log.parent.mkdir(parents=True,exist_ok=True)
            args.log.write_text(json.dumps(journal,indent=2))

if __name__ == "__main__":
    main()

"""Synchronous H16 bridge. Read fresh observation, infer, consume first K actions."""
import argparse
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
import io
import json
import signal
import sys
import threading
import time
from pathlib import Path
import numpy as np
import requests
from observation import state17
from timed_actions import absolute_targets
from tool_frames import training_to_current, require_current_tool
from scipy.spatial.transform import Rotation
from pose_slew import PoseSlew, bounded_vector

sys.path.insert(0, "/opt/robot-workspace/reactive_diffusion_policy")
from reactive_diffusion_policy.real_world.model_deployment.robot_client import ModelRobotClient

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


def main():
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
    args = parser.parse_args()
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
    stop = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.set())
    robot = ModelRobotClient("192.0.2.10", 8092, timeout=.2, lease_duration_s=.5)
    session = requests.Session()
    session.trust_env = False
    journal = []
    heartbeat_thread = None
    heartbeat_errors = []
    gripper_mode = None
    pool = ThreadPoolExecutor(max_workers=1) if args.overlap_inference else None
    pending = None

    def prefetch(after_time, after_id):
        # Only this worker touches its private HTTP session. No robot calls.
        expires = time.monotonic() + 1
        while not stop.is_set():
            if time.monotonic() >= expires:
                raise RuntimeError("fresh observation unavailable for prefetch")
            if not args.observation.exists():
                stop.wait(.005)
                continue
            with np.load(args.observation, allow_pickle=False) as saved:
                sample = {k: saved[k].copy() for k in saved.files}
            captured = float(sample["captured_monotonic"])
            if (captured <= after_time or int(sample["observation_id"]) <= after_id
                    or time.monotonic()-captured > .1):
                stop.wait(.005)
                continue
            with requests.Session() as peer:
                peer.trust_env = False
                payload = io.BytesIO()
                np.savez(payload, **sample)
                reply = peer.post("http://127.0.0.1:8011/infer",
                                  data=payload.getvalue(), timeout=1)
                reply.raise_for_status()
                return sample, reply.json()
        return None


    def healthy():
        status = robot.status()
        if not status["backend_ready"] or not status["rt_state_fresh"] or status["rt_fault_latched"]:
            raise RuntimeError("RT feedback invalid")

    def heartbeat():
        peer = ModelRobotClient("192.0.2.10",8092,timeout=.2,lease_duration_s=.5)
        peer.control_token = robot.control_token
        try:
            while not stop.wait(.1):
                status = peer.status()
                if not status["backend_ready"] or not status["rt_state_fresh"] or status["rt_fault_latched"]:
                    raise RuntimeError("heartbeat observed invalid RT feedback")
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
        healthy()
        verify_current_tcp()
        initial = np.asarray(robot.state()["leftRobotTCP"],dtype=float)
        follower = PoseSlew(initial)
        correction = np.zeros(3)
        if args.execute:
            robot.claim()
            heartbeat_thread = threading.Thread(target=heartbeat)
            heartbeat_thread.start()
        previous_chunk_end = time.monotonic()
        deadline = previous_chunk_end + 15
        active = False
        previous_id = -1
        while not stop.is_set() and time.monotonic() < deadline:
            healthy()
            if args.overlap_inference:
                if pending is None:
                    pending = pool.submit(prefetch, previous_chunk_end, previous_id)
                try:
                    packet = pending.result(timeout=.02)
                except FutureTimeout:
                    continue
                pending = None
                if packet is None:
                    break
                data, result = packet
                captured = float(data["captured_monotonic"])
                sequence = int(data["observation_id"])
                expected_frame = "2f85" if args.training_tcp == "legacy-hand" else "training"
                if str(data["tool_frame"]) != expected_frame or sequence <= previous_id:
                    raise RuntimeError("prefetch observation contract mismatch")
                previous_id = sequence
            else:
                if not args.observation.exists():
                    stop.wait(.01)
                    continue
                with np.load(args.observation,allow_pickle=False) as saved:
                    data = {k:saved[k].copy() for k in saved.files}
                captured = float(data["captured_monotonic"])
                sequence = int(data["observation_id"])
                if captured <= previous_chunk_end or sequence <= previous_id or time.monotonic()-captured > .1:
                    stop.wait(.005)
                    continue
                expected_frame = "2f85" if args.training_tcp == "legacy-hand" else "training"
                if str(data["tool_frame"]) != expected_frame:
                    raise RuntimeError("observation TCP contract mismatch")
                previous_id = sequence
                payload = io.BytesIO()
                np.savez(payload,**data)
                response = session.post("http://127.0.0.1:8011/infer",data=payload.getvalue(),timeout=10)
                response.raise_for_status()
                result = response.json()
            if result["observation_id"] != sequence:
                raise RuntimeError("prediction identity mismatch")
            healthy()
            if not active:
                active = True
                deadline = time.monotonic() + args.duration if args.duration else float("inf")
            if stop.is_set() or time.monotonic() >= deadline:
                break
            if time.monotonic()-captured > 1:
                raise RuntimeError("inference result exceeded one-second budget")
            decoded = absolute_targets(state17(data["prev"],data["curr"]),result["actions"],0)
            chunk_start = time.monotonic()
            # Action i describes observation_time + (i+1)/24. Never replay expired slots.
            skipped = int((chunk_start-captured)*24) if args.overlap_inference else 0
            if skipped >= len(decoded):
                raise RuntimeError("prediction horizon expired; old actions discarded")
            selected = decoded[skipped:skipped+args.chunk_size]
            journal.append(dict(event="prediction",id=sequence,first_action=skipped,skipped_steps=skipped,
                                observation_age_ms=(chunk_start-captured)*1000,
                                latency_ms=result["latency_ms"],chunk_size=len(selected),
                                target_duration_s=args.target_duration_s,response_gain=args.response_gain,
                                overlap=args.overlap_inference,prompt=str(data["prompt"])))
            if args.overlap_inference:
                pending = pool.submit(prefetch, chunk_start, previous_id)
            for local_index,item in enumerate(selected):
                index = skipped + local_index
                if stop.is_set() or time.monotonic() >= deadline:
                    break
                if stop.wait(max(0,chunk_start+local_index/24-time.monotonic())):
                    break
                healthy()
                measured = np.asarray(robot.state()["leftRobotTCP"],dtype=float)
                goal = training_to_current(item.pose) if args.training_tcp == "legacy-hand" else item.pose
                # Speed/acceleration constraints are an explicit trial adaptation.
                if args.no_acceleration_smoothing:
                    reference = follower.velocity_step(goal,1/24,speed=args.speed_mm_s/1000,
                                                       angular_speed=args.angular_speed_rad_s)
                else:
                    reference = follower.step(goal,1/24,speed=args.speed_mm_s/1000,
                                              acceleration=args.accel_mm_s2/1000,
                                              angular_speed=args.angular_speed_rad_s,
                                              angular_acceleration=args.angular_accel_rad_s2,
                                              response_gain=args.response_gain)
                correction += bounded_vector(.8*(reference[:3]-measured[:3])/24,.0006/24)
                correction = bounded_vector(correction,.0015)
                command = reference.copy()
                command[:3] += correction
                if np.linalg.norm(command[:3]-measured[:3]) > .015:
                    raise RuntimeError("tracking gap exceeded 15 mm")
                current_rotation = Rotation.from_quat(measured[[4,5,6,3]])
                target_rotation = Rotation.from_quat(command[[4,5,6,3]])
                if (target_rotation*current_rotation.inv()).magnitude() > .05:
                    raise RuntimeError("rotation tracking gap exceeded .05 rad")
                if args.execute:
                    robot.move_tcp(command,target_duration_s=args.target_duration_s)
                    if args.gripper and item.gripper_open != gripper_mode:
                        robot.move_gripper(.080 if item.gripper_open else 0.,velocity_m_s=.03)
                        gripper_mode = item.gripper_open
                        journal.append(dict(event="gripper",at=time.monotonic(),
                                            open=gripper_mode,width_m=.080 if gripper_mode else 0.,
                                            executed=True))
                journal.append(dict(event="target",at=time.monotonic(),id=sequence,index=index,
                                    raw_goal=goal.tolist(),reference=reference.tolist(),
                                    command=command.tolist(),measured=measured.tolist(),
                                    gripper_open=item.gripper_open,executed=args.execute))
            stop.wait(max(0,chunk_start+len(selected)/24-time.monotonic()))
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
            if args.execute:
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

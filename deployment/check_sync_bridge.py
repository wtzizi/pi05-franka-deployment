"""Hardware-free regression check of synchronous scheduling and lease release."""
import io
import json
import sys
import tempfile
import threading
import time
from pathlib import Path
import numpy as np
import run_sync_robot as bridge

calls = []
class Robot:
    control_token = None
    def __init__(self, *args, **kwargs): pass
    def status(self): return dict(backend_ready=True, rt_state_fresh=True, rt_fault_latched=False)
    def state(self): return {"leftRobotTCP": [.4, 0, .4, 1, 0, 0, 0]}
    def claim(self): self.control_token = "test"
    def heartbeat(self): pass
    def move_tcp(self, pose, **kwargs): calls.append("move")
    def move_gripper(self, *args, **kwargs): calls.append("gripper")
    def release(self): calls.append("release")
    def close(self): pass

class Reply:
    def __init__(self, data): self.data = data
    def json(self): return self.data
    def raise_for_status(self): pass

class Session:
    trust_env = False
    fail = False
    def get(self, *args, **kwargs):
        return Reply(dict(warmed_up=True,horizon=16,state_dim=17))
    def post(self, url, data, **kwargs):
        if Session.fail:
            raise RuntimeError("injected inference failure")
        with np.load(io.BytesIO(data)) as sample:
            actions = np.zeros((16,7))
            actions[:,6] = 1
            return Reply(dict(observation_id=int(sample["observation_id"]),
                              actions=actions.tolist(),latency_ms=20))
    def close(self): pass

bridge.verify_current_tcp = lambda: None
bridge.ModelRobotClient = Robot
bridge.requests.Session = Session
stop = threading.Event()
with tempfile.TemporaryDirectory(dir="/dev/shm") as temporary:
    root = Path(temporary)
    path = root/"observation.npz"
    def produce():
        sequence = 0
        while not stop.is_set():
            state = np.array([.4,0,.4,1,0,0,0,1,0,.08],dtype=np.float32)
            tmp = root/"frame.tmp.npz"
            np.savez(tmp,captured_monotonic=time.monotonic(),observation_id=sequence,
                     prev=state,curr=state,external=np.zeros((8,8,3),np.uint8),
                     wrist=np.zeros((8,8,3),np.uint8),prompt="test",tool_frame="training")
            tmp.replace(path)
            sequence += 1
            stop.wait(1/24)
    thread = threading.Thread(target=produce)
    thread.start()
    try:
        sys.argv = ["check",str(path),"--execute","--gripper","--training-tcp","2f85",
                    "--chunk-size","4","--duration",".7","--log",str(root/"normal.json")]
        bridge.main()
        rows = json.loads((root/"normal.json").read_text())
        predictions = [r for r in rows if r["event"]=="prediction"]
        assert len(predictions)>=2
        assert all(r["first_action"]==0 and r["skipped_steps"]==0 for r in predictions)
        ids = [r["id"] for r in predictions]
        assert all(b>a for a,b in zip(ids,ids[1:]))
        assert calls.count("gripper")==1 and calls[-1]=="release"
        Session.fail = True
        sys.argv[-1] = str(root/"failure.json")
        try: bridge.main()
        except RuntimeError as error:
            assert str(error)=="injected inference failure"
        else: raise AssertionError("inference failure was hidden")
        assert calls[-1]=="release"
        print("PASS: fresh synchronous chunks, zero skipped prefix, gripper edge, failure release")
    finally:
        stop.set()
        thread.join()

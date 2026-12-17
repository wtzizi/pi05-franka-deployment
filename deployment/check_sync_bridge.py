"""Exercise the real bridge loop with an in-memory robot and a fake HTTP peer."""
import io
import json
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np

if not __package__:
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "deployment"

from . import run_sync_robot as bridge


def publish(path, stop):
    state = np.array([0.4, 0, 0.4, 1, 0, 0, 0, 1, 0, 0.08], dtype=np.float32)
    temp = path.with_suffix(".tmp.npz")
    sequence = 0
    while not stop.is_set():
        np.savez(temp, captured_monotonic=time.monotonic(), observation_id=sequence,
                 prev=state, curr=state, prompt="test", tool_frame="training")
        temp.replace(path)
        sequence += 1
        stop.wait(1 / 24)


def infer(url, data, timeout):
    with np.load(io.BytesIO(data)) as sample:
        sequence = int(sample["observation_id"])
    actions = np.zeros((16, 7))
    actions[:, 6] = 1
    response = MagicMock()
    response.json.return_value = dict(observation_id=sequence, actions=actions.tolist(), latency_ms=20)
    return response


class BridgeTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        root = Path(folder.name)
        self.path = root / "observation.npz"
        self.log = root / "run.json"
        self.robot = MagicMock()
        self.robot.status.return_value = dict(backend_ready=True, rt_state_fresh=True,
                                              rt_fault_latched=False)
        self.robot.state.return_value = {"leftRobotTCP": [0.4, 0, 0.4, 1, 0, 0, 0]}
        self.session = MagicMock()
        self.session.__enter__.return_value = self.session
        self.session.get.return_value.json.return_value = dict(warmed_up=True, horizon=16, state_dim=17)
        self.session.post.side_effect = infer
        self.stop = threading.Event()

    def exercise(self, *flags):
        args = bridge.parse_args([str(self.path), "--gripper", "--training-tcp", "2f85",
                                  "--chunk-size", "4", "--duration", "0.7",
                                  "--log", str(self.log), *flags])
        thread = threading.Thread(target=publish, args=(self.path, self.stop))
        thread.start()
        try:
            with patch.object(bridge, "make_robot", return_value=self.robot), \
                 patch.object(bridge, "verify_current_tcp"), \
                 patch.object(bridge.requests, "Session", return_value=self.session):
                bridge.run(args, self.stop)
        finally:
            self.stop.set()
            thread.join()
        return json.loads(self.log.read_text())

    def test_synchronous_chunks(self):
        rows = self.exercise("--execute")
        predictions = [r for r in rows if r["event"] == "prediction"]
        ids = [r["id"] for r in predictions]
        self.assertGreaterEqual(len(ids), 2)
        self.assertEqual(ids, sorted(set(ids)))
        self.assertTrue(all(r["first_action"] == 0 for r in predictions))
        self.robot.move_gripper.assert_called_once()
        self.robot.release.assert_called_once()

    def test_prefetch_dry_run(self):
        rows = self.exercise("--overlap-inference")
        self.assertGreaterEqual(sum(r["event"] == "prediction" for r in rows), 2)
        self.robot.claim.assert_not_called()
        self.robot.move_tcp.assert_not_called()
        self.robot.move_gripper.assert_not_called()

    def test_release_on_inference_failure(self):
        self.session.post.side_effect = RuntimeError("injected inference failure")
        with self.assertRaisesRegex(RuntimeError, "injected inference failure"):
            self.exercise("--execute")
        self.robot.release.assert_called_once()
        self.robot.move_tcp.assert_not_called()


if __name__ == "__main__":
    unittest.main()

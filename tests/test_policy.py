import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from deployment.observation import state17
from deployment.timed_actions import TimedActionQueue, absolute_targets, select_chunk
from deployment.tool_frames import current_to_training, pose_matrix, training_to_current
from deployment.verify_scheduler import simulate
from evaluation.replay import replay
from training.data_adapter.core import physical_action_loss, valid_anchors
from training.history_experiment.features import state17 as training_state


class PolicyTest(unittest.TestCase):
    def setUp(self):
        self.state = np.r_[0.4, 0, 0.5, 1, 0, 0, 0, 1, 0, 0.08, np.zeros(7)]
        self.actions = np.zeros((16, 7))
        self.actions[:, 0] = 0.001

    def test_history_matches_training_with_noncommuting_rotations(self):
        first = Rotation.from_euler("x", 0.4)
        second = Rotation.from_euler("y", 0.3) * first
        prev = np.r_[0, 0, 0, first.as_matrix().T[:2].flatten(), 0.08]
        curr = np.r_[0.001, 0, 0, second.as_matrix().T[:2].flatten(), 0.07]
        flags = np.ones(2, dtype=bool)
        data = dict(action_valid=flags, observation_valid=flags, numeric_valid=flags,
                    image_valid=flags[:, None], observation_state=np.array([prev, curr]),
                    action=np.array([[0.001, 0, 0, 0, 0.3, 0, 1], np.zeros(7)]))
        np.testing.assert_allclose(state17(prev, curr), training_state(data, [1])[0], atol=1e-7)

    def test_tcp_round_trip_with_tilted_wrist(self):
        q = Rotation.from_euler("xyz", [0.5, 0.1, -0.2]).as_quat()
        pose = np.r_[0.4, 0, 0.3, q[3], q[:3]]
        restored = training_to_current(current_to_training(pose))
        np.testing.assert_allclose(pose_matrix(restored), pose_matrix(pose), atol=1e-12)

    def test_skip_only_after_integration(self):
        decoded = absolute_targets(self.state, self.actions, 0)
        start, targets = select_chunk(decoded, 0.32, 8, overlap=True)
        self.assertEqual(start, 7)
        self.assertAlmostEqual(targets[0].pose[0], 0.408)
        self.assertEqual(select_chunk(decoded, 0.32, 8, overlap=False)[0], 0)
        with self.assertRaisesRegex(RuntimeError, "expired"):
            select_chunk(decoded, 16 / 24, 8, overlap=True)

    def test_queue_rejects_bad_joins_and_drops_missed_ticks(self):
        queue = TimedActionQueue()
        self.assertTrue(queue.offer(self.state, self.actions, 0, 0)["accepted"])
        self.assertEqual(queue.offer(self.state, self.actions, 0, 0)["reason"], "out_of_order")
        self.assertEqual(queue.offer(self.state, self.actions, 1, 2)["reason"], "expired_horizon")
        self.state[0] += 0.1
        self.assertEqual(queue.offer(self.state, self.actions, 0.1, 0.1)["reason"], "join_rejected")
        self.assertAlmostEqual(queue.due(0.2).pose[0], 0.404)
        self.assertIsNone(queue.due(0.2))
        self.assertEqual(simulate()["missing_ticks_after_start"], 0)

    def test_gaps_exclude_entire_windows_including_endpoints(self):
        data = dict(grid_time_s=np.arange(35) / 24, action=np.zeros((35, 7)),
                    observation_state=np.zeros((35, 10)), image_valid=np.ones((35, 2), bool),
                    action_valid=np.ones(35, bool), numeric_valid=np.ones(35, bool))
        data["image_valid"][16, 1] = False
        np.testing.assert_array_equal(valid_anchors(data), [17, 18])
        data["action_valid"][17] = False
        np.testing.assert_array_equal(valid_anchors(data), [18])

    def test_padding_does_not_contribute_to_loss(self):
        loss = np.ones((2, 16, 32))
        loss[..., 7:] = 100
        self.assertEqual(physical_action_loss(loss), 1)

    def test_saved_predictions(self):
        result = replay()
        self.assertEqual(result["all"]["windows"], 186)
        self.assertAlmostEqual(result["all"]["rmse_mm"], 6.174248, places=5)
        self.assertAlmostEqual(result["all"]["angle_rad"], 0.01479154, places=6)
        self.assertEqual(result["switch"]["windows"], 8)
        self.assertEqual(result["switch"]["accuracy"], 0.78125)

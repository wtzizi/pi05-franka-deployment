import unittest

import numpy as np

from training.binary_training_v1.labels import feedback_labels


class LabelTest(unittest.TestCase):
    def test_segment_boundaries_reset_mode(self):
        valid = np.ones(10, dtype=bool)
        arrays = dict(numeric_valid=valid, image_valid=valid[:, None], observation_valid=valid,
                      action_valid=valid.copy(), observation_state=np.zeros((10, 10)))
        arrays["observation_state"][0, 9] = 0.08
        arrays["action_valid"][3] = False
        events = [dict(kind="close", start_grid=1, end_grid=2),
                  dict(kind="release", start_grid=3, end_grid=5),
                  dict(kind="release", start_grid=7, end_grid=9)]
        np.testing.assert_equal(feedback_labels(arrays, events),
                                [1, 0, 0, 0, np.nan, np.nan, np.nan, 1, 1, 1])
        self.assertTrue(np.isnan(feedback_labels(arrays, events, excluded=True)).all())

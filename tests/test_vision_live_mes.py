import unittest

import numpy as np

from mes.mqtt_status import parse_command_payload
from vision.live_mes import (
    crosses_counting_line,
    estimate_bbox_dimensions,
    update_class_history,
)


class LiveMesVisionHelpersTests(unittest.TestCase):
    def test_bbox_dimensions_use_existing_plane_transform(self):
        transform = np.asarray(
            [
                [0.5, 0.0, 0.0],
                [0.0, 0.5, 0.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )

        length, width = estimate_bbox_dimensions(
            (10, 20, 70, 60),
            transform,
        )

        self.assertAlmostEqual(length, 30.0)
        self.assertAlmostEqual(width, 20.0)

    def test_count_line_requires_crossing_in_configured_direction(self):
        self.assertTrue(crosses_counting_line(0.4, 0.6, 0.5, "positive"))
        self.assertFalse(crosses_counting_line(0.6, 0.4, 0.5, "positive"))
        self.assertTrue(crosses_counting_line(0.6, 0.4, 0.5, "negative"))
        self.assertFalse(crosses_counting_line(0.4, 0.6, 0.5, "negative"))

    def test_class_vote_rejects_one_frame_label_flicker(self):
        history = {}

        results = [
            update_class_history(history, 17, class_id)
            for class_id in (2, 2, 3, 2, 2)
        ]

        self.assertEqual(results, [None, None, None, 2, 2])

    def test_class_vote_requires_valid_threshold(self):
        with self.assertRaisesRegex(ValueError, "0 < votes <= window"):
            update_class_history({}, 17, 2, window_size=3, required_votes=4)

    def test_mandor_command_payload_maps_expected_status_and_pwm(self):
        self.assertEqual(
            parse_command_payload(b'{"status":"WARNING","pwm":220}'),
            ("WARNING", 220),
        )

    def test_mandor_command_payload_rejects_mismatched_pwm(self):
        with self.assertRaisesRegex(ValueError, "does not match"):
            parse_command_payload(b'{"status":"KRITIS","pwm":220}')


if __name__ == "__main__":
    unittest.main()

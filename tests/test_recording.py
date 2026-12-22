from unittest import TestCase

from selfshot import recording, segments


class InteractionMeasurements(TestCase):
    def measure(self, opening, height, arm):
        grip = {side: [1.0] * len(opening) for side in segments.ARMS}
        heights = {side: [0.0] * len(height) for side in segments.ARMS}
        grip[arm] = opening
        heights[arm] = height
        interactions = segments.interactions(grip, heights)
        self.assertEqual(len(interactions), 1)
        return recording.measure(interactions[0], grip, heights)

    def test_an_unreleased_grasp_uses_its_final_observation(self):
        for arm in segments.ARMS:
            with self.subTest(arm=arm):
                width, rise = self.measure([1.0, 1.0, 0.03, 0.09], [0.0, 0.0, 0.0, 0.1], arm)
                self.assertAlmostEqual(width, 0.06)
                self.assertAlmostEqual(rise, 0.1)

    def test_a_lift_after_reopening_is_not_a_held_lift(self):
        for arm in segments.ARMS:
            with self.subTest(arm=arm):
                width, rise = self.measure([1.0, 0.09, 0.09, 1.0], [0.0, 0.0, 0.01, 0.3], arm)
                self.assertAlmostEqual(width, 0.09)
                self.assertAlmostEqual(rise, 0.01)

    def test_a_single_closed_observation_has_no_rise(self):
        for arm in segments.ARMS:
            for opening, height in (([1.0, 0.09], [0.0, 0.1]), ([1.0, 0.09, 1.0], [0.0, 0.1, 0.4])):
                with self.subTest(arm=arm, opening=opening):
                    width, rise = self.measure(opening, height, arm)
                    self.assertAlmostEqual(width, 0.09)
                    self.assertAlmostEqual(rise, 0.0)

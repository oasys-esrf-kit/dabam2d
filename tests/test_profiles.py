import unittest

import numpy as np

from dabam2d.processing import sum_profiles


class SumProfilesTests(unittest.TestCase):
    def setUp(self):
        self.a = {
            "x": [0, 1, 2, 3],
            "y": [0, 4],
            "z": [[0, 1, 2, 3], [4, 5, 6, 7]],
            "meta": {"name": "a"},
        }
        self.b = {
            "x": [1, 3, 5],
            "y": [2, 4, 6],
            "z": [[10, 12, 14], [12, 14, 16], [14, 16, 18]],
        }

    def test_union_uses_finest_pitch_on_each_axis_and_zero_outside(self):
        result = sum_profiles([self.b, self.a], domain="union")
        np.testing.assert_array_equal(result["x"], [0, 1, 2, 3, 4, 5])
        np.testing.assert_array_equal(result["y"], [0, 2, 4, 6])
        np.testing.assert_array_equal(result["z"], [
            [0, 1, 2, 3, 0, 0],
            [2, 13, 15, 17, 13, 14],
            [4, 17, 19, 21, 15, 16],
            [0, 14, 15, 16, 17, 18],
        ])
        self.assertEqual(result["meta"], {})

    def test_intersection(self):
        result = sum_profiles([self.a, self.b], domain="intersection")
        np.testing.assert_array_equal(result["x"], [1, 2, 3])
        np.testing.assert_array_equal(result["y"], [2, 4])
        np.testing.assert_array_equal(result["z"], [[13, 15, 17], [17, 19, 21]])

    def test_shifted_bounds_keep_pitch(self):
        shifted = {"x": [0.3, 2.3, 4.3], "y": [0.2, 2.2, 4.2], "z": np.ones((3, 3))}
        union = sum_profiles([self.a, shifted], domain="union")
        overlap = sum_profiles([self.a, shifted], domain="intersection")
        np.testing.assert_allclose(union["x"], [0, 1, 2, 3, 4, 5])
        np.testing.assert_allclose(union["y"], [-1.8, 0.2, 2.2, 4.2])
        np.testing.assert_allclose(overlap["x"], [1, 2, 3])
        np.testing.assert_allclose(overlap["y"], [0.2, 2.2])
        np.testing.assert_array_equal(union["z"][0], 0)

    def test_disjoint_intersection(self):
        disjoint = {**self.b, "x": [10, 12, 14]}
        with self.assertRaisesRegex(ValueError, "no common coordinate range"):
            sum_profiles([self.a, disjoint], domain="intersection")

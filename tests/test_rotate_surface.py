import unittest

import numpy as np

from dabam2d.processing import rotate_surface


class RotateSurfaceTests(unittest.TestCase):
    def setUp(self):
        axis = np.arange(-2., 3.)
        heights = np.ones((5, 5))
        heights[2, 2] = 0.0
        heights[2, 3] = np.nan
        self.surface = {"x": axis, "y": axis, "z": heights}

    def test_interpolated_rotation_defaults_to_nan_fill(self):
        rotated = rotate_surface(self.surface, 30)
        heights = rotated["z"]
        row = np.flatnonzero(rotated["y"] == 0)[0]
        center = np.flatnonzero(rotated["x"] == 0)[0]
        right = np.flatnonzero(rotated["x"] == 1)[0]

        self.assertEqual(heights[row, center], 0.0)
        self.assertTrue(np.isnan(heights[row, right]))  # Needs a missing sample.
        self.assertTrue(np.isnan(heights[0, 0]))  # Outside the input footprint.
        self.assertTrue(np.any(heights > 0))
        np.testing.assert_array_equal(
            heights, rotate_surface(self.surface, 30, fill_value=np.nan)["z"]
        )
        np.testing.assert_array_equal(
            np.nan_to_num(heights), rotate_surface(self.surface, 30, fill_value=0.0)["z"]
        )

    def test_quarter_turn_preserves_zero_and_nan(self):
        heights = rotate_surface(self.surface, 90)["z"]
        np.testing.assert_array_equal(heights, np.rot90(self.surface["z"], -1))

    def test_infinite_fill_is_rejected(self):
        for fill_value in (np.inf, -np.inf):
            with self.subTest(fill_value=fill_value):
                with self.assertRaisesRegex(ValueError, "fill_value must be finite or NaN"):
                    rotate_surface(self.surface, 30, fill_value=fill_value)

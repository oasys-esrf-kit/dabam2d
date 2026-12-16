import unittest

import numpy as np

from dabam2d import processing, viz


class SliceGradientsTests(unittest.TestCase):
    def setUp(self):
        x, y = np.array([3., 6., 10.]), np.array([11., 13., 18.])
        self.surface = {
            "x": x, "y": y,
            "z": 2e-6 * x + 5e-6 * y[:, None],
        }

    def test_interpolated_cuts_use_the_matching_gradient_component(self):
        gradients = processing.surface_gradients(self.surface)
        for direction, position, slope in (("h", 12., 2e-6), ("v", 8., 5e-6)):
            with self.subTest(direction=direction):
                cut = processing.slice_gradients(gradients, direction, position)
                height_cut = processing.slice_surface(self.surface, direction, position)
                for key in ("axis", "profile", "position", "direction"):
                    np.testing.assert_array_equal(cut[key], height_cut[key])
                np.testing.assert_allclose(cut["slope"], slope, rtol=1e-12)

    def test_requires_both_gradient_keys(self):
        gradients = processing.surface_gradients(self.surface)
        for missing in ("dzdx", "dzdy"):
            incomplete = {key: value for key, value in gradients.items() if key != missing}
            with self.assertRaisesRegex(ValueError, "dzdx and dzdy"):
                processing.slice_gradients(incomplete, "h", 12.)

    def test_plot_uses_supplied_slope_values(self):
        from matplotlib import pyplot as plt

        cut = processing.slice_surface(self.surface, "h", 12.)
        cut["slope"] = np.array([1e-6, np.nan, -2e-6])
        fig, axis = viz.plot_slope_cut(cut)
        self.addCleanup(plt.close, fig)
        np.testing.assert_allclose(axis.lines[0].get_ydata(), [1., np.nan, -2.])
        self.assertIn("Slope", axis.get_ylabel())

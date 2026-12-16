import unittest

import numpy as np

from dabam2d.fitting import projection_mean


class ProjectionMeanTests(unittest.TestCase):
    def setUp(self):
        self.x = np.array([3.0, 1.0, -1.0, -3.0])
        self.y = np.array([-1.0, 0.0, 1.0])
        x = self.x[None, :]
        y = self.y[:, None]
        self.additive = 10 + 2 * x - 3 * y
        self.saddle = x * y
        self.surface = {"x": self.x, "y": self.y, "z": self.additive + self.saddle}

    def test_complete_rectangle(self):
        for axis, expected in (
            ("x", 10 + 2 * self.x[None, :]),
            ("y", 10 - 3 * self.y[:, None]),
            ("both", self.additive),
        ):
            with self.subTest(axis=axis):
                fit = projection_mean(self.surface, axis=axis)
                self.assertEqual(fit["meta"], {"average": f"projection_{axis}"})
                np.testing.assert_array_equal(fit["x"], self.x)
                np.testing.assert_array_equal(fit["y"], self.y)
                np.testing.assert_allclose(fit["z"], np.broadcast_to(expected, self.additive.shape))
        np.testing.assert_allclose(self.surface["z"] - projection_mean(self.surface)["z"], self.saddle)

    def test_masked_joint_fit_has_zero_residual_projection(self):
        z = self.surface["z"].copy()
        z[0, 0] = np.nan
        z[1, 2] = np.inf
        fit = projection_mean({**self.surface, "z": z})["z"]
        valid = np.isfinite(z)
        self.assertTrue(np.isnan(fit[~valid]).all())
        residual = np.where(valid, z, 0) - np.where(valid, fit, 0)
        np.testing.assert_allclose(residual.sum(axis=0), 0, atol=1e-10)
        np.testing.assert_allclose(residual.sum(axis=1), 0, atol=1e-10)

    def test_masked_single_axis_ignores_nonfinite_heights(self):
        z = self.additive.copy()
        z[:, 1] = np.nan
        z[0, 0] = np.inf
        fit = projection_mean({**self.surface, "z": z}, axis="x")["z"]
        self.assertTrue(np.isnan(fit[~np.isfinite(z)]).all())
        np.testing.assert_allclose(fit[1:, 0], np.mean(z[1:, 0]))

    def test_invalid_axis(self):
        with self.assertRaisesRegex(ValueError, "axis"):
            projection_mean(self.surface, axis="z")

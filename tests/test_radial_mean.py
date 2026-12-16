import unittest

import numpy as np

from dabam2d.fitting import radial_mean
from dabam2d.fitting.profiles import radial_mean_interpolated


class RadialMeanTests(unittest.TestCase):
    def setUp(self):
        self.x = np.linspace(10, 14, 17)
        self.y = np.linspace(5, 3, 5)
        self.dx = self.x[None, :] - 12
        self.dy = self.y[:, None] - 4
        self.radius = np.hypot(self.dx, self.dy)

    def test_removes_tilt_on_centered_circle_with_unequal_pitches(self):
        z = 7 + 2 * self.dx - 3 * self.dy
        surface = {"x": self.x, "y": self.y, "z": z}
        fit = radial_mean(surface)
        inside = self.radius <= 1

        self.assertEqual(set(fit), {"x", "y", "z", "meta"})
        self.assertEqual(fit["meta"], {"average": "radial"})
        np.testing.assert_array_equal(fit["x"], self.x)
        np.testing.assert_array_equal(fit["y"], self.y)
        np.testing.assert_allclose(fit["z"][inside], 7, atol=1e-12, rtol=0)
        self.assertTrue(np.isnan(fit["z"][~inside]).all())
        np.testing.assert_array_equal(surface["z"], 7 + 2 * self.dx - 3 * self.dy)

    def test_preserves_radial_curvature_within_interpolation_error(self):
        # Linear interpolation of a quadratic contributes at most h**2 / 4
        # along each axis and along the sampled radial profile.
        z = self.radius**2
        fit = radial_mean({"x": self.x, "y": self.y, "z": z}, r_max=0.75, nr=7, ntheta=128)
        inside = self.radius <= 0.75
        error_bound = (0.25**2 + 0.5**2 + 0.125**2) / 4
        np.testing.assert_allclose(fit["z"][inside], z[inside], atol=error_bound, rtol=0)
        self.assertTrue(np.isnan(fit["z"][~inside]).all())

    def test_incomplete_rings_remain_unsupported(self):
        z = np.full(self.radius.shape, 7.0)
        z[0, 8] = np.nan
        fit = radial_mean({"x": self.x, "y": self.y, "z": z}, nr=5)
        self.assertAlmostEqual(fit["z"][2, 8], 7)
        self.assertTrue(np.isnan(fit["z"][2, 12]))

    def test_rejects_invalid_sampling(self):
        surface = {"x": self.x, "y": self.y, "z": self.radius}
        for options in ({"r_max": 1.1}, {"r_max": 0}, {"nr": 1}, {"ntheta": 3}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                radial_mean(surface, **options)
        irregular_x = self.x.copy()
        irregular_x[1] += 0.03
        with self.assertRaisesRegex(ValueError, "regularly spaced"):
            radial_mean({**surface, "x": irregular_x})

    def test_legacy_pixel_api(self):
        mean, radius = radial_mean_interpolated(np.ones((5, 7)))
        np.testing.assert_allclose(mean, 1)
        np.testing.assert_array_equal(radius, [0, 1, 2])

import unittest

import numpy as np

from dabam2d.fitting import fit_fractal_surface
from dabam2d.spectral import psd_radial
from dabam2d.synthetic import fractal_surface


class FractalFitTests(unittest.TestCase):
    def test_recovers_resolved_knee_on_rectangular_surface(self):
        pitch, rms, slope, rolloff = 1e-5, 3e-9, -3, 10_000
        surface = fractal_surface(
            191 * pitch, 127 * pitch, pitch, rms=rms, psd_slope=slope, rolloff=rolloff, seed=7,
        )
        surface = {"x": surface["x"], "y": surface["y"], "z": surface["z"] + 2e-6}
        result = fit_fractal_surface(surface)

        np.testing.assert_allclose(result["rms"], rms, rtol=1e-12, atol=0)
        self.assertAlmostEqual(result["psd_slope"], slope, delta=0.03)
        self.assertAlmostEqual(result["rolloff"], rolloff, delta=150)

    def test_fit_band_above_knee_preserves_full_map_rms(self):
        pitch, rms = 1e-5, 3e-9
        surface = fractal_surface(
            127 * pitch, 127 * pitch, pitch, rms=rms, psd_slope=-3, rolloff=10_000, seed=7,
        )
        lower, upper = 15_000, 30_000
        result = fit_fractal_surface(surface, frequency_range=(lower, upper))
        radial = psd_radial(surface)
        first, last = np.searchsorted(radial["frequency"], [lower, upper])
        cumulative = radial["cumulative_rms"]
        expected_band_rms = np.sqrt(cumulative[last - 1]**2 - cumulative[first - 1]**2)

        self.assertEqual(result["frequency_range"], (radial["frequency"][first], radial["frequency"][last - 1]))
        np.testing.assert_allclose(result["band_rms"], expected_band_rms, rtol=1e-12, atol=0)
        np.testing.assert_allclose(result["rms"], rms, rtol=1e-12, atol=0)
        self.assertAlmostEqual(result["psd_slope"], -3, delta=0.03)
        self.assertIsNone(result["rolloff"])

    def test_rolloff_without_frequency_coverage_is_unresolved(self):
        pitch = 1e-5
        for rolloff in (0, 100, 30_000):
            with self.subTest(rolloff=rolloff):
                surface = fractal_surface(
                    127 * pitch, 127 * pitch, pitch, rms=3e-9, psd_slope=-3, rolloff=rolloff, seed=7,
                )
                self.assertIsNone(fit_fractal_surface(surface)["rolloff"])

    def test_rejects_invalid_or_uninformative_band(self):
        surface = {"x": np.arange(8), "y": np.arange(8), "z": np.eye(8)}
        with self.assertRaisesRegex(ValueError, "frequency_range"):
            fit_fractal_surface(surface, frequency_range=(0.3, 0.1))
        with self.assertRaisesRegex(ValueError, "at least three"):
            fit_fractal_surface(surface, frequency_range=(0.25, 0.30))
        with self.assertRaisesRegex(ValueError, "varying height map"):
            fit_fractal_surface({**surface, "z": np.full((8, 8), 3e-6)})

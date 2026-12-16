import unittest

import numpy as np

from dabam2d.processing import slice_surface
from dabam2d.spectral import psd_1d, psd_2d, psd_radial


class SpectralTests(unittest.TestCase):
    def test_slice_psd_preserves_power_for_odd_and_even_lengths(self):
        for size in (7, 8):
            with self.subTest(size=size):
                x = np.arange(size) * 0.001
                z = 2e-6 + 1e-6 * np.cos(2 * np.pi * np.arange(size) / size)
                if size % 2 == 0:
                    z += 0.5e-6 * (-1.0) ** np.arange(size)
                surface = {"x": x, "y": [0, 0.001], "z": np.tile(z, (2, 1))}
                profile = slice_surface(surface, "h", 0)
                spectrum = psd_1d(profile)
                frequency, power = spectrum["frequency"], spectrum["psd"]
                self.assertEqual(frequency[0], 0)
                self.assertAlmostEqual(frequency[np.argmax(power)], 1 / (size * 0.001))
                np.testing.assert_allclose(power.sum() * frequency[1], z.var(), atol=0)
                uncentered = psd_1d(profile, remove_mean=False)
                np.testing.assert_allclose(
                    uncentered["psd"][0] * frequency[1], z.mean() ** 2, atol=0,
                )
                for result in (spectrum, uncentered):
                    cumulative = result["cumulative_rms"]
                    self.assertEqual(cumulative[0], 0)
                    np.testing.assert_allclose(cumulative[1], 1e-6 / np.sqrt(2), atol=0)
                    np.testing.assert_allclose(cumulative[-1], z.std(), atol=0)
                    self.assertTrue(np.all(np.diff(cumulative) >= 0))

    def test_surface_psd_preserves_orientation_and_power(self):
        x = np.arange(12) * 0.001
        y = np.arange(9) * 0.002
        z = 3e-6 + 2e-6 * np.cos(2 * np.pi * (x[None, :] / 0.006 + y[:, None] / 0.018))
        spectrum = psd_2d({"x": x[::-1], "y": y, "z": z[:, ::-1]})
        fx, fy, power = (spectrum[key] for key in ("frequency_x", "frequency_y", "psd"))
        self.assertEqual(power.shape, (y.size, x.size))
        row, col = np.unravel_index(power.argmax(), power.shape)
        np.testing.assert_allclose([abs(fx[col]), abs(fy[row])], [1 / 0.006, 1 / 0.018])
        self.assertGreater(fx[col] * fy[row], 0)
        np.testing.assert_allclose(power.sum() * (fx[1] - fx[0]) * (fy[1] - fy[0]),
                                   z.var(), atol=0)

    def test_radial_origin_is_dc_on_even_rectangular_grid(self):
        x, y = np.arange(8) * 0.001, np.arange(6) * 0.002
        surface = {"x": x, "y": y, "z": np.full((y.size, x.size), 3e-6)}
        radial = psd_radial(surface, remove_mean=False)
        self.assertEqual(radial["frequency"][0], 0)
        self.assertAlmostEqual(radial["frequency"][-1], 2 / (y.size * 0.002))
        np.testing.assert_allclose(radial["psd"][0], (3e-6) ** 2 * 8 * 6 * 0.001 * 0.002,
                                   atol=0)
        np.testing.assert_allclose(psd_radial(surface)["psd"], 0, atol=1e-45)

    def test_radial_rms_excludes_dc_and_bins_outside_inscribed_circle(self):
        x, y = np.arange(8) * 0.001, np.arange(6) * 0.002
        inside = 2e-6 * np.cos(2 * np.pi * y[:, None] / 0.012)
        outside = 4e-6 * np.cos(2 * np.pi * x[None, :] / 0.004)
        surface = {"x": x, "y": y, "z": 3e-6 + inside + outside}
        radial = psd_radial(surface, remove_mean=False)
        self.assertEqual(radial["cumulative_rms"][0], 0)
        np.testing.assert_allclose(radial["cumulative_rms"][1:], inside.std(), atol=0)

    def test_rejects_nonuniform_axes_and_missing_heights(self):
        with self.assertRaisesRegex(ValueError, "regularly spaced"):
            psd_1d({"axis": [0, 1, 3], "profile": [0, 1, 2]})
        with self.assertRaisesRegex(ValueError, "finite heights"):
            psd_2d({"x": [0, 1], "y": [0, 1], "z": [[0, 0], [0, np.nan]]})

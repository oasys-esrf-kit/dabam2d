import unittest

import numpy as np

from dabam2d.processing import filter_surface
from dabam2d.spectral import psd_2d


class SurfaceFilterTests(unittest.TestCase):
    def setUp(self):
        nx, ny = 64, 48
        dx, dy = 0.625e-6, 1.25e-6
        self.x, self.y = np.arange(nx) * dx, np.arange(ny) * dy
        # Cosines on pixel centres satisfy the reflected boundary condition.
        self.tone_x = 3e-9 * np.cos(np.pi * 60 * (np.arange(nx) + 0.5) / nx)[None, :]
        self.tone_y = 5e-9 * np.cos(np.pi * 12 * (np.arange(ny) + 0.5) / ny)[:, None]
        self.z = 10e-9 + self.tone_x + self.tone_y
        self.periods = (2 * nx * dx / 60, 2 * ny * dy / 12)
        self.surface = {"x": self.x, "y": self.y, "z": self.z, "meta": {"name": "example"}}

    def test_anisotropic_half_amplitude_and_complement(self):
        low = filter_surface(self.surface, self.periods, mode="low-pass")
        high = filter_surface(self.surface, self.periods, mode="high")
        np.testing.assert_allclose(low["z"], 10e-9 + 0.5 * (self.tone_x + self.tone_y),
                                   atol=1e-22, rtol=0)
        np.testing.assert_allclose(low["z"] + high["z"], self.z, atol=1e-22, rtol=0)
        self.assertEqual(low["meta"]["filter"]["mode"], "lowpass")
        self.assertEqual(high["meta"]["filter"]["mode"], "highpass")
        np.testing.assert_allclose(low["meta"]["filter"]["cutoff_frequency_per_m"],
                                   1 / np.array(self.periods))
        self.assertEqual(low["meta"]["name"], "example")
        self.assertEqual(self.surface["meta"], {"name": "example"})

    def test_scalar_period_and_descending_axis(self):
        surface = {**self.surface, "x": self.x[::-1], "z": self.z[:, ::-1]}
        low = filter_surface(surface, self.periods[0])
        np.testing.assert_array_equal(low["x"], self.x)
        np.testing.assert_allclose(low["z"], filter_surface(self.surface, (self.periods[0],) * 2)["z"])
        self.assertEqual(low["meta"]["filter"]["cutoff_period_m"], (self.periods[0],) * 2)

    def test_equal_response_for_axial_and_diagonal_modes(self):
        n = 64
        positions = (np.arange(n) + 0.5) / n
        axis = np.arange(n) * 1e-6
        period = 2 * n * 1e-6 / 5
        for method in ("gaussian", "butterworth"):
            for kx, ky in ((5, 0), (3, 4), (0, 5)):
                with self.subTest(method=method, kx=kx, ky=ky):
                    z = np.cos(np.pi * kx * positions)[None, :] * np.cos(
                        np.pi * ky * positions
                    )[:, None]
                    result = filter_surface({"x": axis, "y": axis, "z": z}, period,
                                            method=method)
                    np.testing.assert_allclose(result["z"], 0.5 * z, atol=1e-14, rtol=0)

    def test_butterworth_rejects_an_octave_above_cutoff_more_strongly(self):
        n = 64
        axis = np.arange(n) * 1e-6
        z = np.tile(np.cos(10 * np.pi * (np.arange(n) + 0.5) / n), (n, 1))
        surface = {"x": axis, "y": axis, "z": z}
        period = 2 * n * 1e-6 / 5
        gaussian = filter_surface(surface, period)
        butterworth = filter_surface(surface, period, method="butterworth")
        high = filter_surface(surface, period, method="butterworth", mode="highpass")
        np.testing.assert_allclose(gaussian["z"], z / 16, atol=1e-14, rtol=0)
        np.testing.assert_allclose(butterworth["z"], z / 257, atol=1e-14, rtol=0)
        np.testing.assert_allclose(butterworth["z"] + high["z"], z, atol=1e-14, rtol=0)
        self.assertEqual(butterworth["meta"]["filter"]["order"], 4)

    def test_ideal_psd_matches_circular_or_elliptical_fft_mask(self):
        for shape in ((24, 30), (25, 31)):
            ny, nx = shape
            dx, dy = 1.0, 0.5
            z = 2 + np.random.default_rng(42).standard_normal(shape)
            surface = {"x": np.arange(nx) * dx, "y": np.arange(ny) * dy, "z": z}
            before = psd_2d(surface, remove_mean=False)
            kx, ky = np.meshgrid(before["frequency_x"], before["frequency_y"])
            for periods in (6.0, (6.0, 3.0)):
                with self.subTest(shape=shape, periods=periods):
                    px, py = (periods, periods) if np.isscalar(periods) else periods
                    radius = np.hypot(kx * px, ky * py)
                    keep = (radius < 1) | np.isclose(radius, 1, atol=1e-14, rtol=0)
                    low = filter_surface(surface, periods, method="ideal")
                    high = filter_surface(surface, periods, method="ideal", mode="highpass")
                    for result, mask in ((low, keep), (high, ~keep)):
                        after = psd_2d(result, remove_mean=False)
                        np.testing.assert_allclose(
                            after["psd"], before["psd"] * mask, atol=1e-26,
                        )
                    np.testing.assert_allclose(low["z"] + high["z"], z, atol=1e-14)
                    self.assertEqual(low["meta"]["filter"]["boundary"], "periodic")
                    self.assertEqual(low["meta"]["filter"]["cutoff_amplitude"], 1.0)

    def test_erf_transition_and_complement(self):
        n = 64
        axis = np.arange(n) * 1e-6
        xx, yy = np.meshgrid(np.arange(n) / n, np.arange(n) / n)
        tones = [
            np.cos(2 * np.pi * (kx * xx + ky * yy))
            for kx, ky in ((3, 0), (3, 4), (0, 5), (7, 0))
        ]
        z = 2 + sum(tones)
        surface = {"x": axis, "y": axis, "z": z}
        period = n * 1e-6 / 5
        low = filter_surface(surface, period, method="erf")
        high = filter_surface(surface, period, method="erf", mode="highpass", order=4)
        expected = 2 + sum(gain * tone for gain, tone in zip((0.9, 0.5, 0.5, 0.1), tones))
        np.testing.assert_allclose(low["z"], expected, atol=1e-14)
        np.testing.assert_allclose(low["z"] + high["z"], z, atol=1e-14)
        self.assertEqual(low["meta"]["filter"]["transition_bins"], 4)
        self.assertEqual(low["meta"]["filter"]["boundary"], "periodic")

    def test_highpass_preserves_small_gains_in_the_stop_band(self):
        from math import erfc

        n = 64
        axis = np.arange(n) * 1e-6
        reflected = np.cos(np.pi * (np.arange(n) + 0.5) / n)
        periodic = np.cos(2 * np.pi * np.arange(n) / n)
        cases = (
            ("gaussian", reflected, 1e-5, 4, np.log(2) * 1e-10),
            ("butterworth", reflected, 0.1, 6, 1e-12 / (1 + 1e-12)),
            ("erf", periodic, 1 / 6, 2, 0.5 * erfc(4.530969012184116)),
        )
        for method, tone, radius, order, expected in cases:
            with self.subTest(method=method):
                length = n * 1e-6
                period = radius * length * (1 if method == "erf" else 2)
                z = np.tile(1e8 + tone, (n, 1))
                high = filter_surface({"x": axis, "y": axis, "z": z}, period,
                                      method=method, mode="highpass", order=order)
                gain = np.dot(high["z"].mean(axis=0), tone) / np.dot(tone, tone)
                np.testing.assert_allclose(gain, expected, rtol=1e-7, atol=0)
                np.testing.assert_allclose(high["z"].mean(), 0, atol=1e-22)

    def test_rejects_invalid_input(self):
        with self.assertRaisesRegex(ValueError, "cutoff_period"):
            filter_surface(self.surface, (1e-6, 0))
        with self.assertRaisesRegex(ValueError, "mode"):
            filter_surface(self.surface, 1.25e-6, mode="bandpass")
        z = self.z.copy()
        z[0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "finite heights"):
            filter_surface({**self.surface, "z": z}, 1.25e-6)

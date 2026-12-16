import unittest

import numpy as np

from dabam2d.fitting import fit_polynomial, polynomial_modes
from dabam2d.spectral import psd_2d, psd_radial
from dabam2d.synthetic import fractal_surface, polynomial_surface


class PolynomialSurfaceTests(unittest.TestCase):
    def setUp(self):
        self.x = np.linspace(-2e-3, 2e-3, 41)
        self.y = np.linspace(1e-3, -1e-3, 21)

    def test_random_profiles_round_trip(self):
        for basis, modes, radius in [
            ("legendre", 10, None),
            ("chebyshev", [6, 1, 4], None),
            ("zernike_circular", [11, 5, 4], 0.8e-3),
        ]:
            with self.subTest(basis=basis):
                options = dict(basis=basis, modes=modes, radius=radius)
                profile = polynomial_surface(self.x, self.y, **options, rms=5e-9, seed=42)
                repeat = polynomial_surface(self.x, self.y, **options, rms=5e-9, seed=42)
                np.testing.assert_array_equal(profile["z"], repeat["z"])
                np.testing.assert_allclose(np.nanstd(profile["z"]), 5e-9, rtol=1e-13)
                if radius:
                    self.assertTrue(np.isnan(profile["z"][0, 0]))
                meta = profile["meta"]
                if 1 in meta["modes"]:
                    self.assertEqual(meta["coefficients"][meta["modes"].index(1)], 0)
                fit = fit_polynomial({k: profile[k] for k in ("x", "y", "z")}, **options)
                self.assertEqual(meta.keys(), fit["meta"].keys())
                for key in meta:
                    if key == "coefficients":
                        np.testing.assert_allclose(meta[key], fit["meta"][key], atol=1e-22)
                    else:
                        self.assertEqual(meta[key], fit["meta"][key])

    def test_exact_coefficients_include_piston(self):
        options = dict(basis="legendre", modes=[4, 1], coefficients=[2e-9, -3e-9])
        profile = polynomial_surface(self.x, self.y, **options)
        expected = polynomial_modes(self.x, self.y, **options)
        np.testing.assert_array_equal(profile["z"], expected["z"])
        np.testing.assert_array_equal(profile["meta"]["coefficients"], options["coefficients"])

    def test_zero_rms(self):
        profile = polynomial_surface(self.x, self.y, basis="legendre", modes=4, rms=0)
        np.testing.assert_array_equal(profile["z"], 0)
        np.testing.assert_array_equal(profile["meta"]["coefficients"], 0)

    def test_invalid_requests(self):
        for options in [{}, dict(rms=1, coefficients=[1, 2]), dict(rms=-1),
                        dict(rms=np.nan), dict(rms=np.inf), dict(rms=[1])]:
            with self.subTest(options=options), self.assertRaises(ValueError):
                polynomial_surface(self.x, self.y, basis="legendre", modes=2, **options)
        with self.assertRaises(ValueError):
            polynomial_surface(self.x, self.y, basis="legendre", modes=1, rms=1e-9)


class FractalSurfaceTests(unittest.TestCase):
    def test_square_power_law_and_plateau(self):
        for n, cutoff in [(65, 0), (64, 5000)]:
            with self.subTest(n=n):
                span = (n - 1) * 1e-5
                profile = fractal_surface(span, span, 1e-5, rms=3e-9, psd_slope=-3, rolloff=cutoff, seed=7)
                spectrum = psd_2d(profile)
                f = spectrum["frequency_x"]
                radius = np.hypot(f[:, None], f[None, :])
                mask = radius > 0
                expected = np.maximum(radius[mask], cutoff) ** -3
                power = spectrum["psd"][mask]
                np.testing.assert_allclose(power / power.max(), expected / expected.max(), rtol=1e-11)
                np.testing.assert_allclose(power.sum() * (f[1] - f[0])**2, (3e-9)**2, rtol=1e-12)

    def test_radial_slope(self):
        profile = fractal_surface(255e-6, 255e-6, 1e-6, rms=1e-9, psd_slope=-2.5, seed=12)
        radial = psd_radial(profile)
        band = slice(15, 100)
        slope = np.polyfit(np.log(radial["frequency"][band]), np.log(radial["psd"][band]), 1)[0]
        self.assertAlmostEqual(slope, -2.5, delta=0.01)

    def test_rectangles_are_normalised_central_crops(self):
        options = dict(pixel_size=1e-6, rms=2e-9, psd_slope=-3, seed=123)
        square = fractal_surface(50e-6, 50e-6, **options)["z"]
        for nx, ny in [(51, 24), (24, 51)]:
            profile = fractal_surface((nx - 1) * 1e-6, (ny - 1) * 1e-6, **options)
            for axis, count in [(profile["x"], nx), (profile["y"], ny)]:
                self.assertEqual(len(axis), count)
                self.assertEqual(axis[0], -axis[-1])
                np.testing.assert_allclose(np.diff(axis), 1e-6)
            i, j = (51 - nx) // 2, (51 - ny) // 2
            crop = square[j:j + ny, i:i + nx]
            expected = (crop - crop.mean()) * 2e-9 / crop.std()
            np.testing.assert_allclose(profile["z"], expected, atol=1e-22)

    def test_zero_and_invalid_inputs(self):
        options = dict(size_x=3, size_y=4, pixel_size=1, rms=0, psd_slope=-3)
        np.testing.assert_array_equal(fractal_surface(**options)["z"], 0)
        for key, value in [("size_x", 0), ("pixel_size", -1), ("pixel_size", (1, 2)),
                           ("rms", -1), ("psd_slope", np.nan), ("rolloff", -1), ("rolloff", 0.5)]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                fractal_surface(**{**options, key: value})

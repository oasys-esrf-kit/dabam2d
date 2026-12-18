import unittest

import numpy as np

from dabam2d.fitting import fit_polynomial, polynomial_modes
from dabam2d.fitting.polynomial import noll_to_zern


class LegendreFitTests(unittest.TestCase):
    def setUp(self):
        self.x = np.linspace(10e-3, 14e-3, 11)
        self.y = np.linspace(6e-3, 4e-3, 7)
        self.u = np.linspace(-1, 1, self.x.size)[None, :]
        self.v = np.linspace(1, -1, self.y.size)[:, None]

    def test_mode_order_and_original_axes(self):
        generated = polynomial_modes(self.x, self.y, basis="legendre", modes=6)
        np.testing.assert_array_equal(generated["x"], self.x)
        np.testing.assert_array_equal(generated["y"], self.y)
        self.assertEqual(generated["meta"]["modes"], [1, 2, 3, 4, 5, 6])
        self.assertEqual(
            generated["meta"]["degree_pairs"], [(0, 0), (1, 0), (0, 1), (2, 0), (1, 1), (0, 2)]
        )
        expected = [1, self.u, self.v, (3 * self.u**2 - 1) / 2, self.u * self.v, (3 * self.v**2 - 1) / 2]
        np.testing.assert_allclose(generated["z"], sum(expected), atol=1e-14)
        for number, analytic in enumerate(expected, start=1):
            mode = polynomial_modes(self.x, self.y, basis="legendre", modes=[number])
            self.assertEqual(mode["z"].shape, (self.y.size, self.x.size))
            np.testing.assert_allclose(mode["z"], np.broadcast_to(analytic, mode["z"].shape), atol=1e-14)

    def test_recovers_selected_coefficients_and_preserves_metadata(self):
        z = 2 * self.u * self.v - 3 + 0.75 * (3 * self.v**2 - 1) / 2
        z[0, 1] = np.nan
        z[3, 7] = np.nan
        source_meta = {"average": "radial", "INSTRUMENT": "xsvt"}
        surface = {"x": self.x, "y": self.y, "z": z, "meta": source_meta}

        fitted = fit_polynomial(surface, basis="legendre", modes=[5, 1, 6])
        np.testing.assert_allclose(fitted["z"], z, atol=1e-13)
        self.assertEqual(fitted["meta"]["modes"], [5, 1, 6])
        self.assertEqual(fitted["meta"]["basis"], "legendre")
        self.assertEqual(fitted["meta"]["average"], "radial")
        self.assertEqual(fitted["meta"]["INSTRUMENT"], "xsvt")
        np.testing.assert_allclose(fitted["meta"]["coefficients"], [2, -3, 0.75], atol=1e-13)
        self.assertEqual(source_meta, {"average": "radial", "INSTRUMENT": "xsvt"})

    def test_single_mode_leaves_piston_out_and_includes_zero_heights(self):
        original = np.broadcast_to(2 * self.u, (self.y.size, self.x.size)).copy()
        original[0, -1] = 0
        surface = {"x": self.x, "y": self.y, "z": original, "meta": None}
        fit = fit_polynomial(surface, basis="legendre", modes=[2])
        tilt = np.broadcast_to(self.u, original.shape)
        expected = np.sum(tilt * original) / np.sum(tilt**2)
        self.assertEqual(fit["meta"]["modes"], [2])
        np.testing.assert_allclose(fit["meta"]["coefficients"], [expected])
        np.testing.assert_allclose(fit["z"], expected * tilt, atol=1e-14)

    def test_rejects_unidentifiable_modes(self):
        z = np.full((self.y.size, self.x.size), np.nan)
        z[0, :] = 1
        surface = {"x": self.x, "y": self.y, "z": z}
        with self.assertRaisesRegex(ValueError, "rank deficient"):
            fit_polynomial(surface, basis="legendre", modes=[1, 3])

    def test_rejects_invalid_modes(self):
        for modes in (0, [], [0], [1, 1]):
            with self.subTest(modes=modes), self.assertRaises(ValueError):
                polynomial_modes(self.x, self.y, basis="legendre", modes=modes)

    def test_synthesizes_weighted_surface_and_refits_it(self):
        coefficients = [3.0, -2.0, 0.75]
        surface = polynomial_modes(
            self.x, self.y, basis="legendre", modes=[1, 4, 6], coefficients=coefficients,
        )
        expected = 3 - 2 * (3 * self.u**2 - 1) / 2 + 0.75 * (3 * self.v**2 - 1) / 2
        np.testing.assert_allclose(surface["z"], expected, atol=1e-14)
        np.testing.assert_array_equal(surface["meta"]["coefficients"], coefficients)
        fit = fit_polynomial(surface, basis="legendre", modes=[1, 4, 6])
        np.testing.assert_allclose(fit["meta"]["coefficients"], coefficients, atol=1e-13)
        np.testing.assert_allclose(fit["z"], surface["z"], atol=1e-13)

    def test_rejects_mismatched_or_nonfinite_coefficients(self):
        for coefficients in ([1], [1, np.nan], [[1, 2]]):
            with self.subTest(coefficients=coefficients), self.assertRaisesRegex(ValueError, "coefficients"):
                polynomial_modes(self.x, self.y, basis="legendre", modes=[1, 2], coefficients=coefficients)


class ChebyshevFitTests(unittest.TestCase):
    def setUp(self):
        self.x = np.linspace(-2, 2, 11)
        self.y = np.linspace(1, -1, 7)
        self.u = self.x[None, :] / 2
        self.v = self.y[:, None]

    def test_synthesis_and_fit_use_first_kind_polynomials(self):
        modes = [6, 1, 4]
        coefficients = [0.75, 3.0, -2.0]
        surface = polynomial_modes(
            self.x, self.y, basis="chebyshev", modes=modes, coefficients=coefficients,
        )
        expected = 0.75 * (2 * self.v**2 - 1) + 3 - 2 * (2 * self.u**2 - 1)
        np.testing.assert_allclose(surface["z"], expected, atol=1e-14)
        self.assertEqual(surface["meta"]["degree_pairs"], [(0, 2), (0, 0), (2, 0)])
        fitted = fit_polynomial(surface, basis="chebyshev", modes=modes)
        self.assertEqual(fitted["meta"]["basis"], "chebyshev")
        np.testing.assert_allclose(fitted["meta"]["coefficients"], coefficients, atol=1e-13)

    def test_complete_degree_four_matches_legendre_on_finite_samples(self):
        z = np.exp(self.u + self.v) + self.u**2 * self.v
        z[1, 3] = np.nan
        surface = {"x": self.x, "y": self.y, "z": z}
        legendre = fit_polynomial(surface, basis="legendre", modes=15)
        chebyshev = fit_polynomial(surface, basis="chebyshev", modes=15)
        np.testing.assert_allclose(chebyshev["z"], legendre["z"], atol=1e-13, rtol=0)


class CircularZernikeFitTests(unittest.TestCase):
    def test_noll_indices_start_at_one(self):
        for mode in (-1, 0):
            with self.subTest(mode=mode), self.assertRaisesRegex(ValueError, "Noll indices start at 1"):
                noll_to_zern(mode)

    def setUp(self):
        self.x = np.linspace(10, 14, 41)
        self.y = np.linspace(6, 4, 33)
        self.dx = self.x[None, :] - 12
        self.dy = self.y[:, None] - 5
        self.distance = np.hypot(self.dx, self.dy)

    def test_low_order_noll_modes_on_physical_disk(self):
        expected = (
            (1, (0, 0), np.ones_like(self.distance)),
            (2, (1, 1), 2 * self.dx),
            (3, (1, -1), 2 * self.dy),
            (4, (2, 0), np.sqrt(3) * (2 * self.distance**2 - 1)),
            (5, (2, -2), 2 * np.sqrt(6) * self.dx * self.dy),
            (6, (2, 2), np.sqrt(6) * (self.dx**2 - self.dy**2)),
        )
        inside = self.distance <= 1
        for number, pair, analytic in expected:
            with self.subTest(mode=number):
                mode = polynomial_modes(self.x, self.y, basis="zernike_circular", modes=[number])
                np.testing.assert_array_equal(mode["x"], self.x)
                np.testing.assert_array_equal(mode["y"], self.y)
                np.testing.assert_allclose(mode["z"], np.where(inside, analytic, np.nan), atol=1e-14)
                self.assertEqual(mode["meta"]["nm_pairs"], [pair])
                self.assertEqual(mode["meta"]["indexing"], "noll")
                self.assertEqual(mode["meta"]["normalization"], "unit_rms")
                self.assertEqual(mode["meta"]["radius"], 1)
                self.assertEqual(mode["meta"]["center"], (12, 5))

    def test_37_mode_fit_recovers_coefficients_and_ignores_outside_pupil(self):
        coefficients = np.random.default_rng(42).normal(size=37) * 1e-9
        radius = 0.8
        synthetic = polynomial_modes(
            self.x, self.y, basis="zernike_circular", modes=37,
            coefficients=coefficients, radius=radius,
        )
        self.assertEqual(synthetic["meta"]["nm_pairs"][36], (8, 0))
        outside = np.isnan(synthetic["z"])
        z = np.where(outside, 1.0, synthetic["z"])
        z[16, 20] = np.nan
        surface = {"x": self.x, "y": self.y, "z": z, "meta": {"average": "radial"}}
        fitted = fit_polynomial(surface, basis="zernike_circular", modes=37, radius=radius)
        np.testing.assert_allclose(fitted["meta"]["coefficients"], coefficients, atol=1e-21, rtol=0)
        np.testing.assert_allclose(fitted["z"], np.where(outside, np.nan, z), atol=1e-21, rtol=0)
        self.assertEqual(fitted["meta"]["average"], "radial")
        self.assertEqual(fitted["meta"]["radius"], radius)

    def test_rejects_bad_radii(self):
        for radius in (0, -1, np.inf, np.nan):
            with self.subTest(radius=radius), self.assertRaisesRegex(ValueError, "radius"):
                polynomial_modes(self.x, self.y, basis="zernike_circular", modes=1, radius=radius)
        with self.assertRaisesRegex(ValueError, "radius"):
            polynomial_modes(self.x, self.y, basis="legendre", modes=1, radius=1)

import unittest

import matplotlib
import numpy as np
from matplotlib.colors import to_hex
from matplotlib.figure import Figure

from dabam2d.fitting import fit_polynomial, polynomial_modes
from dabam2d.viz import plot_polynomial_coefficients

matplotlib.use("Agg")


class CoefficientPlotTests(unittest.TestCase):
    def setUp(self):
        self.x = np.linspace(-2, 2, 21)
        self.y = np.linspace(-1, 1, 17)

    def test_signed_circular_coefficients_order_colour_and_notation(self):
        modes = [6, 5, 4, 3]
        coefficients = np.array([3, -2, 1, -4]) * 1e-9
        surface = polynomial_modes(
            self.x, self.y, basis="zernike_circular", modes=modes, coefficients=coefficients,
        )
        fitted = fit_polynomial(surface, basis="zernike_circular", modes=modes)
        fig = Figure(figsize=(4, 3))
        ax = fig.subplots()
        result_fig, result_ax = plot_polynomial_coefficients(fitted, ax=ax)
        self.assertIs(result_fig, fig)
        self.assertIs(result_ax, ax)
        np.testing.assert_array_equal(fig.get_size_inches(), [4, 3])
        np.testing.assert_allclose([bar.get_height() for bar in ax.patches], [0, 0, -4, 1, -2, 3])
        self.assertEqual([tick.get_text() for tick in ax.get_xticklabels()], [
            "$Z_{1}$", r"$\cdot$", r"$\cdot$", r"$\cdot$", "$Z_{5}$", r"$\cdot$",
        ])
        np.testing.assert_array_equal(ax.get_xticks(), np.arange(1, 7))
        self.assertTrue(all(tick.get_ha() == "center" for tick in ax.get_xticklabels()))
        self.assertEqual([to_hex(bar.get_facecolor()) for bar in ax.patches[2:]], [
            "#64748b", "#ed7703", "#64748b", "#64748b",
        ])
        self.assertEqual(ax.get_xlabel(), "Mode")
        self.assertEqual(ax.get_title(loc="left"), "")
        self.assertIsNone(ax.get_legend())
        self.assertTrue(all(line.get_visible() for line in ax.get_xgridlines()))
        self.assertTrue(all(spine.get_visible() for spine in ax.spines.values()))

    def test_cartesian_pairs_and_unit_conversion(self):
        fig = Figure()
        ax = fig.subplots()
        fitted = polynomial_modes(
            self.x, self.y, basis="chebyshev", modes=[4, 5, 13],
            coefficients=[4e-6, -2e-6, 1e-6],
        )
        plot_polynomial_coefficients(fitted, height_unit="um", notation="pairs", ax=ax)
        np.testing.assert_array_equal(ax.get_xticks(), np.arange(1, 14))
        labels = [tick.get_text() for tick in ax.get_xticklabels()]
        self.assertEqual([labels[i] for i in [3, 4, 12]], ["$C_{2,0}$", "$C_{1,1}$", "$C_{2,2}$"])
        self.assertEqual(ax.get_xlabel(), "Mode (m,n)")
        self.assertEqual(ax.get_ylabel(), "(µm)")
        np.testing.assert_allclose([bar.get_height() for bar in ax.patches], [
            0, 0, 0, 4, -2, 0, 0, 0, 0, 0, 0, 0, 1,
        ])
        self.assertEqual([to_hex(ax.patches[i].get_facecolor()) for i in [3, 4, 12]], [
            "#ed7703", "#64748b", "#ed7703",
        ])

    def test_rejects_missing_fit_metadata(self):
        with self.assertRaisesRegex(ValueError, "polynomial fit metadata"):
            plot_polynomial_coefficients({"meta": {"average": "radial"}})

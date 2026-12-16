import unittest

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import LogNorm
from matplotlib.figure import Figure

from dabam2d.spectral import psd_1d, psd_2d, psd_radial
from dabam2d.viz import plot_psd_curve, plot_psd_map


class PSDPlotTests(unittest.TestCase):
    def setUp(self):
        x = np.arange(8) * 0.001
        y = np.arange(6) * 0.002
        self.surface = {
            "x": x, "y": y,
            "z": 1e-9 * np.tile(np.cos(2 * np.pi * np.arange(8) / 8), (6, 1)),
        }

    def test_curves_use_their_own_density_units(self):
        cut = {"axis": self.surface["x"], "profile": self.surface["z"][0]}
        for spectrum, factor, unit in (
            (psd_1d(cut), 1e21, "nm²·mm"),
            (psd_radial(self.surface), 1e24, "nm²·mm²"),
        ):
            with self.subTest(unit=unit):
                fig = Figure()
                ax = fig.subplots()
                self.assertEqual(plot_psd_curve(spectrum, ax=ax), (fig, ax))
                self.assertEqual((ax.get_xscale(), ax.get_yscale()), ("log", "log"))
                self.assertEqual(ax.get_ylabel(), f"Height PSD ({unit})")
                line = ax.lines[0]
                np.testing.assert_allclose(line.get_xdata(), spectrum["frequency"][1:] / 1000)
                power = spectrum["psd"][1:]
                np.testing.assert_array_equal(np.ma.getmaskarray(line.get_ydata()), power == 0)
                np.testing.assert_allclose(line.get_ydata().compressed(), power[power > 0] * factor)

    def test_stacked_psd_and_rms_share_frequency_and_overlay(self):
        spectrum = psd_radial(self.surface)
        fig, axes = plot_psd_curve(spectrum, show_cumulative=True, xmin=0.01, label="Before")
        self.addCleanup(plt.close, fig)
        psd_ax, rms_ax = axes
        self.assertTrue(psd_ax.get_shared_x_axes().joined(psd_ax, rms_ax))
        self.assertEqual((psd_ax.get_xscale(), rms_ax.get_xscale()), ("log", "log"))
        self.assertEqual((psd_ax.get_yscale(), rms_ax.get_yscale()), ("log", "linear"))
        self.assertEqual(rms_ax.get_xlim()[0], 0.01)
        self.assertEqual(rms_ax.get_xlabel(), "Radial spatial frequency (cycles/mm)")
        self.assertEqual(rms_ax.get_ylabel(), "Cumulative RMS (nm)")
        self.assertEqual(
            plot_psd_curve(spectrum, show_cumulative=True, ax=np.array(axes), label="After"),
            (fig, axes),
        )

        for psd_line, rms_line in zip(psd_ax.lines, rms_ax.lines):
            np.testing.assert_array_equal(psd_line.get_xdata(), rms_line.get_xdata())
            np.testing.assert_allclose(rms_line.get_ydata(), spectrum["cumulative_rms"][1:] * 1e9)
            self.assertEqual(psd_line.get_color(), rms_line.get_color())
            self.assertEqual(psd_line.get_label(), rms_line.get_label())
        self.assertEqual(len(rms_ax.lines), 2)
        FigureCanvasAgg(fig).draw()
        for axis in (psd_ax.xaxis, psd_ax.yaxis, rms_ax.xaxis, rms_ax.yaxis):
            major = axis.get_major_ticks()[0].gridline
            minor = axis.get_minor_ticks()[0].gridline
            self.assertTrue(major.get_visible())
            self.assertTrue(minor.get_visible())
            self.assertGreater(major.get_linewidth(), minor.get_linewidth())

    def test_map_preserves_signed_axes_and_uses_log_colour(self):
        spectrum = psd_2d(self.surface)
        fig = Figure()
        ax = fig.subplots()
        self.assertEqual(plot_psd_map(spectrum, ax=ax, vmin=1e-4, vmax=100), (fig, ax))
        self.assertEqual((ax.get_xscale(), ax.get_yscale()), ("linear", "linear"))
        self.assertLess(ax.get_xlim()[0], 0)
        self.assertGreater(ax.get_xlim()[1], 0)
        self.assertEqual(ax.get_aspect(), 1)
        mesh = ax.collections[0]
        self.assertIsInstance(mesh.norm, LogNorm)
        self.assertEqual(mesh.get_clim(), (1e-4, 100))
        self.assertEqual(fig.axes[1].get_ylabel(), "Height PSD (nm²·mm²)")
        power = spectrum["psd"]
        dc = (spectrum["frequency_y"][:, None] == 0) & (spectrum["frequency_x"][None, :] == 0)
        np.testing.assert_allclose(mesh.get_array().compressed(), power[(power > 0) & ~dc] * 1e24)

    def test_dc_is_blank_and_excluded_from_colour_scaling(self):
        spectrum = psd_2d({**self.surface, "z": self.surface["z"] + 1e-6}, remove_mean=False)
        fig = Figure()
        ax = fig.subplots()
        plot_psd_map(spectrum, ax=ax)

        fx, fy = spectrum["frequency_x"], spectrum["frequency_y"]
        dc = (fy[:, None] == 0) & (fx[None, :] == 0)
        power = spectrum["psd"]
        mesh = ax.collections[0]
        np.testing.assert_array_equal(np.ma.getmaskarray(mesh.get_array()).reshape(power.shape),
                                      dc | (power <= 0))
        self.assertAlmostEqual(mesh.norm.vmax, power[~dc].max() * 1e24)
        self.assertGreater(power[dc].item(), power[~dc].max())

    def test_zero_power_map_can_be_drawn(self):
        fig = Figure()
        ax = fig.subplots()
        surface = {**self.surface, "z": np.zeros_like(self.surface["z"])}
        plot_psd_map(psd_2d(surface), ax=ax)
        self.assertEqual(ax.collections[0].get_array().count(), 0)
        self.assertEqual(fig.axes, [ax])
        FigureCanvasAgg(fig).draw()

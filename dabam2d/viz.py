# SPDX-License-Identifier: CECILL-2.1
# Copyright (c) 2026 ESRF - the European Synchrotron

"""Plot metrology maps, line cuts, spectra, and polynomial coefficients."""

from __future__ import annotations

from collections.abc import Mapping
from math import floor, log10
from typing import TYPE_CHECKING, Literal

import numpy as np

from dabam2d.io import _order_surface, _real_array

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.colors import Colormap
    from matplotlib.figure import Figure

__all__ = [
    "plot_height_profile", "plot_slope_profile", "plot_height_cut", "plot_slope_cut",
    "plot_psd_curve", "plot_psd_map", "plot_polynomial_coefficients", "show",
]

_AXES_UNITS = {"m": (1.0, "m"), "mm": (1e3, "mm"), "um": (1e6, "µm")}
_HEIGHT_UNITS = {"um": (1e6, "µm"), "nm": (1e9, "nm"), "A": (1e10, "Å")}

_SLOPE_UNITS = {
    "rad": (1.0, "rad"), "mrad": (1e3, "mrad"), "urad": (1e6, "µrad"), "nrad": (1e9, "nrad"),
}
_SLOPE_LABELS = {"dzdx": "X slope", "dzdy": "Y slope"}


def plot_height_profile(
    surface: Mapping[str, np.ndarray],
    *,
    axes_unit: str = "mm",
    height_unit: str = "nm",
    data_key: str = "z",
    slope_unit: str = "urad",
    xmin: float | None = None,
    xmax: float | None = None,
    ymin: float | None = None,
    ymax: float | None = None,
    vmin: float | None = None,
    vmax: float | None = None,
    cmap: str | Colormap = "viridis",
    scale_bar: bool = False,
    aspect_ratio: bool = True,
    ax: Axes | None = None,
) -> tuple[Figure, Axes]:
    """Plot a surface height or slope map.

    Parameters
    ----------
    surface : mapping
        Axes x and y in metres and the selected two-dimensional data array.
    axes_unit : {"m", "mm", "um"}, optional
        Display unit for both coordinate axes.
    height_unit : {"um", "nm", "A"}, optional
        Display unit for heights supplied in metres.
    data_key : str, optional
        Data array to plot. Defaults to z. Use dzdx or dzdy for slopes in
        metres per metre.
    slope_unit : {"rad", "mrad", "urad", "nrad"}, optional
        Display unit for slopes.
    xmin, xmax, ymin, ymax : float, optional
        Plot bounds in axes_unit. Omitted bounds are automatic.
    vmin, vmax : float, optional
        Colour limits in the displayed height or slope unit. Automatic slope
        limits are symmetric when both are omitted.
    cmap : str or matplotlib.colors.Colormap, optional
        Colormap for the map.
    scale_bar : bool, optional
        Draw a lateral scale bar.
    aspect_ratio : bool, optional
        Preserve equal physical scaling on both axes. Enabled by default.
    ax : matplotlib.axes.Axes, optional
        Existing axes on which to plot.

    Returns
    -------
    fig : matplotlib.figure.Figure
        Figure containing the map.
    ax : matplotlib.axes.Axes
        Map axes. Missing values are left blank.
    """
    from matplotlib import pyplot as plt
    from mpl_toolkits.axes_grid1.anchored_artists import AnchoredSizeBar

    quantity = _SLOPE_LABELS.get(data_key, "Height")
    if data_key in _SLOPE_LABELS:
        axis_factor, axis_label = _axis_display_unit(axes_unit)
        if slope_unit not in _SLOPE_UNITS:
            raise ValueError("slope_unit must be 'rad', 'mrad', 'urad', or 'nrad'")
        value_factor, value_label = _SLOPE_UNITS[slope_unit]
    else:
        (axis_factor, axis_label), (value_factor, value_label) = _display_units(axes_unit, height_unit)
    _validate_limits(xmin, xmax, "x")
    _validate_limits(ymin, ymax, "y")
    _validate_limits(vmin, vmax, quantity.lower())

    x, y, values = _order_surface(*(_real_array(surface[key]) for key in ("x", "y", data_key)))
    values = values * value_factor
    if data_key in _SLOPE_LABELS and vmin is None and vmax is None:
        extent = np.max(np.abs(values[np.isfinite(values)]), initial=0.0) or 1.0
        vmin, vmax = -extent, extent
    if ax is None:
        fig, ax = plt.subplots(layout="constrained")
    else:
        fig = ax.get_figure()

    mesh = ax.pcolormesh(
        x * axis_factor,
        y * axis_factor,
        values,
        cmap=cmap,
        shading="nearest",
        vmin=vmin,
        vmax=vmax,
    )
    ax.set(
        xlabel=f"x ({axis_label})",
        ylabel=f"y ({axis_label})",
        aspect="equal" if aspect_ratio else "auto",
    )
    ax.set_xlim(left=xmin, right=xmax)
    ax.set_ylim(bottom=ymin, top=ymax)
    fig.colorbar(mesh, ax=ax, label=f"{quantity} ({value_label})")

    if scale_bar:
        left, right = ax.get_xlim()
        target = abs(right - left) / 4
        decade = 10.0 ** floor(log10(target))
        length = max(step for step in (1, 2, 5) if step <= target / decade) * decade
        bar = AnchoredSizeBar(
            ax.transData, length, f"{length:g} {axis_label}",
            loc="lower right", pad=0.4, sep=3, frameon=True,
        )
        ax.add_artist(bar)

    return fig, ax


def plot_slope_profile(
    surface: Mapping[str, np.ndarray],
    direction: str = "x",
    *,
    slope_unit: str = "urad",
    cmap: str | Colormap = "RdBu_r",
    **kwargs,
) -> tuple[Figure, Axes]:
    """Plot one component of the surface slope.

    Parameters
    ----------
    surface : mapping
        Height map with dzdx and dzdy from surface_gradients.
    direction : str, optional
        Use x, h, hor or horizontal for dzdx, or y, v, ver or vertical for
        dzdy. Matching ignores case.
    slope_unit : {"rad", "mrad", "urad", "nrad"}, optional
        Display unit for slopes and colour limits.
    cmap : str or matplotlib.colors.Colormap, optional
        Colormap for the slope map.
    **kwargs
        Additional options passed to plot_height_profile.

    Returns
    -------
    fig : matplotlib.figure.Figure
        Figure containing the map.
    ax : matplotlib.axes.Axes
        Slope map axes.
    """
    direction = direction.casefold()
    if direction in ("x", "h", "hor", "horizontal"):
        data_key = "dzdx"
    elif direction in ("y", "v", "ver", "vertical"):
        data_key = "dzdy"
    else:
        raise ValueError("direction must be x or horizontal, or y or vertical")
    return plot_height_profile(surface, data_key=data_key, slope_unit=slope_unit, cmap=cmap, **kwargs)


def plot_height_cut(
    cut: Mapping[str, np.ndarray | float | str],
    *,
    axes_unit: str = "mm",
    height_unit: str = "nm",
    data_key: str = "profile",
    slope_unit: str = "urad",
    xmin: float | None = None,
    xmax: float | None = None,
    ymin: float | None = None,
    ymax: float | None = None,
    color: str = "#21918c",
    ax: Axes | None = None,
) -> tuple[Figure, Axes]:
    """Plot a height or slope cut.

    Parameters
    ----------
    cut : mapping
        Output of slice_surface or slice_gradients, with coordinates in metres.
    axes_unit : {"m", "mm", "um"}, optional
        Display unit for the coordinate along the cut.
    height_unit : {"um", "nm", "A"}, optional
        Display unit for heights.
    data_key : {"profile", "slope"}, optional
        Plot heights or stored slope values.
    slope_unit : {"rad", "mrad", "urad", "nrad"}, optional
        Display unit when plotting slopes.
    xmin, xmax : float, optional
        Horizontal bounds in axes_unit.
    ymin, ymax : float, optional
        Vertical bounds in the displayed height or slope unit.
    color : str, optional
        Matplotlib line colour.
    ax : matplotlib.axes.Axes, optional
        Existing axes on which to plot.

    Returns
    -------
    fig : matplotlib.figure.Figure
        Figure containing the cut.
    ax : matplotlib.axes.Axes
        Cut axes, with gaps at missing samples.
    """
    from matplotlib import pyplot as plt

    if data_key == "slope":
        axis_factor, axis_label = _axis_display_unit(axes_unit)
        if slope_unit not in _SLOPE_UNITS:
            raise ValueError("slope_unit must be 'rad', 'mrad', 'urad', or 'nrad'")
        value_factor, value_label = _SLOPE_UNITS[slope_unit]
        quantity = "Slope"
    elif data_key == "profile":
        (axis_factor, axis_label), (value_factor, value_label) = _display_units(axes_unit, height_unit)
        quantity = "Height"
    else:
        raise ValueError("data_key must be 'profile' or 'slope'")

    _validate_limits(xmin, xmax, "position")
    _validate_limits(ymin, ymax, quantity.lower())
    axis, profile = (_real_array(cut[key]) for key in ("axis", data_key))
    if axis.ndim != 1 or axis.size == 0 or profile.shape != axis.shape:
        raise ValueError("expected a nonempty 1D axis and a profile of the same shape")

    if ax is None:
        fig, ax = plt.subplots(layout="constrained")
    else:
        fig = ax.get_figure()

    position = cut["position"] * axis_factor
    direction = cut.get("direction")
    if direction == "h":
        label, title = "x", f"Horizontal cut at y = {position:g} {axis_label}"
    elif direction == "v":
        label, title = "y", f"Vertical cut at x = {position:g} {axis_label}"
    else:
        label, title = "Position", f"Cut at {position:g} {axis_label}"

    ax.plot(axis * axis_factor, profile * value_factor, color=color, linewidth=1.5)
    ax.set(
        xlabel=f"{label} ({axis_label})",
        ylabel=f"{quantity} ({value_label})",
        title=title,
        xlim=(xmin, xmax),
        ylim=(ymin, ymax),
    )
    return fig, ax


def plot_slope_cut(
    cut: Mapping[str, np.ndarray | float | str],
    *,
    slope_unit: str = "urad",
    **kwargs,
) -> tuple[Figure, Axes]:
    """Plot the along-cut slope from slice_gradients.

    Parameters
    ----------
    cut : mapping
        Height and slope cut with coordinates in metres and slopes in metres
        per metre.
    slope_unit : {"rad", "mrad", "urad", "nrad"}, optional
        Display unit for slopes.
    **kwargs
        Additional options passed to plot_height_cut.

    Returns
    -------
    fig : matplotlib.figure.Figure
        Figure containing the cut.
    ax : matplotlib.axes.Axes
        Slope cut axes.
    """
    return plot_height_cut(cut, data_key="slope", slope_unit=slope_unit, **kwargs)


def plot_psd_curve(
    spectrum: Mapping[str, object],
    *,
    axes_unit: str = "mm",
    height_unit: str = "nm",
    xmin: float | None = None,
    xmax: float | None = None,
    ymin: float | None = None,
    ymax: float | None = None,
    color: str = "#21918c",
    label: str | None = None,
    show_cumulative: bool = False,
    ax: Axes | tuple[Axes, Axes] | np.ndarray | None = None,
) -> tuple[Figure, Axes | tuple[Axes, Axes]]:
    """Plot a slice or radial PSD on logarithmic axes.

    Parameters
    ----------
    spectrum : mapping
        Spectrum from psd_1d or psd_radial. The PSD kind determines the labels
        and units.
    axes_unit : {"m", "mm", "um"}, optional
        Length unit used for spatial frequency.
    height_unit : {"um", "nm", "A"}, optional
        Height unit used for PSD and cumulative RMS.
    xmin, xmax, ymin, ymax : float, optional
        PSD panel limits in displayed units.
    color : str, optional
        Matplotlib line colour.
    label : str, optional
        Label for the PSD and cumulative RMS curves.
    show_cumulative : bool, optional
        Add a linear RMS panel beneath the PSD, sharing the frequency axis.
    ax : matplotlib.axes.Axes, tuple of Axes or ndarray, optional
        Existing PSD axes, or a tuple or NumPy array of two axes in the same
        figure sharing X when showing both panels.

    Returns
    -------
    fig : matplotlib.figure.Figure
        Figure containing the plot.
    axes : matplotlib.axes.Axes or tuple of Axes
        PSD axes or the pair of PSD and cumulative RMS axes.

    Notes
    -----
    DC is omitted and nonpositive PSD values appear as gaps.
    """
    from matplotlib import pyplot as plt
    from matplotlib.ticker import AutoMinorLocator

    meta = spectrum.get("meta")
    kind = meta.get("psd_kind") if isinstance(meta, Mapping) else None
    if kind not in ("1d", "radial"):
        raise ValueError("expected a PSD curve tagged '1d' or 'radial' in meta.psd_kind")
    radial = kind == "radial"
    frequency_factor, frequency_unit, power_factor, power_unit = _psd_display_units(
        axes_unit, height_unit, dimensions=2 if radial else 1,
    )
    _validate_log_limits(xmin, xmax, "frequency")
    _validate_log_limits(ymin, ymax, "PSD")
    frequency, power = (_real_array(spectrum[key]) for key in ("frequency", "psd"))
    if frequency.ndim != 1 or frequency.size == 0 or power.shape != frequency.shape:
        raise ValueError("expected a nonempty 1D frequency axis and matching PSD")
    positive = np.isfinite(frequency) & (frequency > 0)

    rms_ax = None
    if show_cumulative:
        if "cumulative_rms" not in spectrum:
            raise ValueError("the spectrum must include cumulative_rms")
        rms = _real_array(spectrum["cumulative_rms"])
        if rms.shape != frequency.shape:
            raise ValueError("cumulative_rms must match the frequency axis")
        height_factor, height_label = _HEIGHT_UNITS[height_unit]

        if ax is None:
            fig, (psd_ax, rms_ax) = plt.subplots(
                2, 1, sharex=True, height_ratios=(2, 1), layout="constrained",
            )
        elif isinstance(ax, (tuple, np.ndarray)) and np.shape(ax) == (2,):
            psd_ax, rms_ax = ax
            fig = psd_ax.get_figure()
            if (
                rms_ax is psd_ax
                or rms_ax.get_figure() is not fig
                or not psd_ax.get_shared_x_axes().joined(psd_ax, rms_ax)
            ):
                raise ValueError("PSD and RMS axes must share x and belong to the same figure")
        else:
            raise ValueError("pass a pair of axes when show_cumulative=True")
    elif ax is None:
        fig, psd_ax = plt.subplots(layout="constrained")
    elif isinstance(ax, (tuple, np.ndarray)):
        raise ValueError("pass one axes when show_cumulative=False")
    else:
        psd_ax = ax
        fig = psd_ax.get_figure()

    displayed_frequency = frequency[positive] * frequency_factor
    (line,) = psd_ax.loglog(
        displayed_frequency,
        np.ma.masked_invalid(np.ma.masked_less_equal(power[positive], 0)) * power_factor,
        color=color, label=label, linewidth=1.5,
    )
    quantity = "Radial spatial frequency" if radial else "Spatial frequency"
    frequency_label = f"{quantity} ({frequency_unit})"
    psd_ax.set_ylabel(f"Height PSD ({power_unit})")
    _psd_curve_grid(psd_ax)
    if xmin is not None or xmax is not None:
        psd_ax.set_xlim(left=xmin, right=xmax)
    if ymin is not None or ymax is not None:
        psd_ax.set_ylim(bottom=ymin, top=ymax)

    if rms_ax is None:
        psd_ax.set_xlabel(frequency_label)
        return fig, psd_ax

    rms_ax.plot(
        displayed_frequency, rms[positive] * height_factor,
        color=line.get_color(), label=label, linewidth=1.5,
    )
    psd_ax.set_xlabel("")
    psd_ax.tick_params(labelbottom=False)
    rms_ax.set(xlabel=frequency_label, ylabel=f"Cumulative RMS ({height_label})", yscale="linear")
    rms_ax.yaxis.set_minor_locator(AutoMinorLocator())
    _psd_curve_grid(rms_ax)
    return fig, (psd_ax, rms_ax)


def plot_psd_map(
    spectrum: Mapping[str, object],
    *,
    axes_unit: str = "mm",
    height_unit: str = "nm",
    xmin: float | None = None,
    xmax: float | None = None,
    ymin: float | None = None,
    ymax: float | None = None,
    vmin: float | None = None,
    vmax: float | None = None,
    cmap: str | Colormap = "viridis",
    aspect_ratio: bool = True,
    ax: Axes | None = None,
) -> tuple[Figure, Axes]:
    """Plot a two-dimensional PSD with logarithmic colour scaling.

    Parameters
    ----------
    spectrum : mapping
        Spectrum from psd_2d with signed X and Y frequencies.
    axes_unit : {"m", "mm", "um"}, optional
        Length unit used for spatial frequency.
    height_unit : {"um", "nm", "A"}, optional
        Height unit used for the PSD colour scale.
    xmin, xmax, ymin, ymax : float, optional
        Frequency bounds in displayed units.
    vmin, vmax : float, optional
        Colour limits in displayed PSD units.
    cmap : str or matplotlib.colors.Colormap, optional
        Colormap for the PSD.
    aspect_ratio : bool, optional
        Preserve equal scaling on both frequency axes. Enabled by default.
    ax : matplotlib.axes.Axes, optional
        Existing axes on which to plot.

    Returns
    -------
    fig : matplotlib.figure.Figure
        Figure containing the PSD map.
    ax : matplotlib.axes.Axes
        PSD map axes. DC and nonpositive bins are blank.

    Notes
    -----
    A map with no positive power has a colour bar only when both colour limits
    are supplied.
    """
    from matplotlib import pyplot as plt
    from matplotlib.colors import LogNorm

    frequency_factor, frequency_unit, power_factor, power_unit = _psd_display_units(
        axes_unit, height_unit, dimensions=2,
    )
    _validate_limits(xmin, xmax, "x frequency")
    _validate_limits(ymin, ymax, "y frequency")
    _validate_log_limits(vmin, vmax, "PSD")
    fx, fy, power = _order_surface(
        *(_real_array(spectrum[key]) for key in ("frequency_x", "frequency_y", "psd"))
    )
    dc = (fy[:, None] == 0) & (fx[None, :] == 0)
    values = np.ma.masked_where(dc | (power <= 0) | ~np.isfinite(power), power) * power_factor

    if ax is None:
        fig, ax = plt.subplots(layout="constrained")
    else:
        fig = ax.get_figure()

    mesh = ax.pcolormesh(
        fx * frequency_factor, fy * frequency_factor, values,
        cmap=cmap, shading="nearest", norm=LogNorm(vmin=vmin, vmax=vmax),
    )
    ax.set(
        xlabel=f"x spatial frequency ({frequency_unit})",
        ylabel=f"y spatial frequency ({frequency_unit})",
        xscale="linear", yscale="linear", aspect="equal" if aspect_ratio else "auto",
    )
    ax.set_xlim(left=xmin, right=xmax)
    ax.set_ylim(bottom=ymin, top=ymax)
    if values.count() or (vmin is not None and vmax is not None):
        fig.colorbar(mesh, ax=ax, label=f"Height PSD ({power_unit})")
    return fig, ax


def plot_polynomial_coefficients(
    fitted: Mapping[str, object],
    *,
    height_unit: str = "nm",
    notation: Literal["index", "noll", "pairs"] = "index",
    ax: Axes | None = None,
) -> tuple[Figure, Axes]:
    """Plot signed coefficients from a polynomial surface fit.

    Parameters
    ----------
    fitted : mapping
        Fitted surface with coefficients in metres and polynomial mode
        metadata.
    height_unit : {"um", "nm", "A"}, optional
        Display unit for the coefficients.
    notation : {"index", "noll", "pairs"}, optional
        Display mode numbers or degree pairs. For circular Zernike, noll is an
        alias for index.
    ax : matplotlib.axes.Axes, optional
        Existing axes on which to plot.

    Returns
    -------
    fig : matplotlib.figure.Figure
        Figure containing the coefficient chart.
    ax : matplotlib.axes.Axes
        Coefficient axes. Omitted modes between 1 and the last fitted mode are
        plotted at zero.

    Notes
    -----
    Orange highlights radial Zernike modes and Cartesian modes even about both
    axes.
    """
    from matplotlib import pyplot as plt

    from dabam2d.fitting.polynomial import _cartesian_degrees, noll_to_zern

    _, (factor, unit) = _display_units("m", height_unit)
    meta = fitted.get("meta")
    if not isinstance(meta, Mapping) or not {"basis", "modes", "coefficients"} <= meta.keys():
        raise ValueError("expected polynomial fit metadata with basis, modes, and coefficients")

    basis = meta["basis"]
    symbols = {"legendre": "L", "chebyshev": "C", "zernike_circular": "Z"}
    if basis not in symbols:
        raise ValueError(f"unsupported polynomial basis: {basis!r}")
    symbol = symbols[basis]
    circular = basis == "zernike_circular"
    if notation not in ("index", "noll", "pairs") or (notation == "noll" and not circular):
        raise ValueError("use 'index' or 'pairs' notation, or 'noll' for circular Zernike")

    coefficients = _real_array(meta["coefficients"])
    modes = np.asarray(meta["modes"])
    if (coefficients.ndim != 1 or coefficients.size == 0
            or not np.isfinite(coefficients).all() or modes.shape != coefficients.shape
            or modes.dtype.kind not in "iu" or np.any(modes < 1)
            or np.unique(modes).size != modes.size):
        raise ValueError("expected distinct positive mode numbers and matching finite coefficients")

    count = int(modes.max())
    positions = np.arange(1, count + 1)
    heights = np.zeros(count)
    heights[modes - 1] = coefficients * factor

    mode_pair = noll_to_zern if circular else _cartesian_degrees
    first, second = np.array([mode_pair(mode) for mode in range(1, count + 1)]).T
    if circular:
        highlighted = second == 0
    else:
        highlighted = (first % 2 == 0) & (second % 2 == 0)

    if notation == "pairs":
        if circular:
            labels = [rf"$Z_{{{n}}}^{{{m}}}$" for n, m in zip(first, second)]
        else:
            labels = [rf"${symbol}_{{{m},{n}}}$" for m, n in zip(first, second)]
        mode_label = "Mode (m,n)"
    else:
        labels = [
            rf"${symbol}_{{{mode}}}$" if mode == 1 or mode % 5 == 0 else r"$\cdot$"
            for mode in positions
        ]
        mode_label = "Mode"

    if ax is None:
        width_per_mode = 0.30 if notation == "pairs" else 0.18
        width = max(7, 2 + width_per_mode * count)
        fig, ax = plt.subplots(figsize=(width, 2.5), layout="constrained")
    else:
        fig = ax.get_figure()

    ax.bar(positions, heights, color=np.where(highlighted, "#ED7703", "#64748B"), width=0.76)
    ax.axhline(0, color="#475569", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.grid(axis="both", color="#E2E8F0", linewidth=0.7)
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linestyle("-")
    ax.set_xticks(positions, labels, ha="center")
    ax.set(xlim=(0.35, count + 0.65), xlabel=mode_label, ylabel=f"({unit})")
    return fig, ax


def show(*, block: bool | None = None) -> None:
    """Display open Matplotlib figures.

    Parameters
    ----------
    block : bool, optional
        Wait for the figure windows to close. None uses Matplotlib's default
        behavior.
    """
    from matplotlib import pyplot as plt

    plt.show(block=block)


def _display_units(axes_unit, height_unit):
    axis_unit = _axis_display_unit(axes_unit)
    if height_unit not in _HEIGHT_UNITS:
        raise ValueError("height_unit must be 'um', 'nm', or 'A'")
    return axis_unit, _HEIGHT_UNITS[height_unit]


def _axis_display_unit(axes_unit):
    if axes_unit not in _AXES_UNITS:
        raise ValueError("axes_unit must be 'm', 'mm', or 'um'")
    return _AXES_UNITS[axes_unit]


def _validate_limits(lower, upper, label):
    for limit in (lower, upper):
        if limit is not None and not np.isfinite(limit):
            raise ValueError(f"{label} limits must be finite")
    if lower is not None and upper is not None and lower >= upper:
        raise ValueError(f"{label} minimum must be less than its maximum")


def _psd_curve_grid(ax):
    ax.set_axisbelow(True)
    ax.grid(which="major", color="#CBD5E1", linewidth=0.8)
    ax.grid(which="minor", color="#E2E8F0", linewidth=0.5)


def _psd_display_units(axes_unit, height_unit, *, dimensions):
    (axis_factor, axis_label), (height_factor, height_label) = _display_units(axes_unit, height_unit)
    length_unit = axis_label if dimensions == 1 else f"{axis_label}²"
    return 1 / axis_factor, f"cycles/{axis_label}", height_factor**2 * axis_factor**dimensions, (
        f"{height_label}²·{length_unit}"
    )


def _validate_log_limits(lower, upper, label):
    _validate_limits(lower, upper, label)
    if any(limit is not None and limit <= 0 for limit in (lower, upper)):
        raise ValueError(f"{label} limits must be positive on a logarithmic scale")

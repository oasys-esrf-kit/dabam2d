# SPDX-License-Identifier: CECILL-2.1
# Copyright (c) 2026 ESRF - the European Synchrotron

"""Plot metrology height maps and line cuts."""

from __future__ import annotations

from collections.abc import Mapping
from math import floor, log10
from typing import TYPE_CHECKING

import numpy as np

from .io import _order_surface, _real_array

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.colors import Colormap
    from matplotlib.figure import Figure

__all__ = ["plot_height_profile", "plot_slope_profile", "plot_height_cut", "show"]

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
    """Plot a surface dictionary whose x, y and z arrays are in metres.

    Use m, mm or um for both lateral axes, and um, nm or A for height.
    Supply x and y limits in axes_unit and colour limits in the displayed
    height or slope unit. Set data_key to select a different 2D array.
    The keys dzdx and dzdy represent slopes in m/m and use slope_unit
    (rad, mrad, urad or nrad). Their automatic colour limits are symmetric
    about zero when both limits are omitted.
    None uses the corresponding automatic limit. Set aspect_ratio=False
    to fill the plot area for long, narrow surfaces. By default the plot
    preserves the physical aspect ratio. NaN heights are left blank.
    Pass a Matplotlib colormap name or Colormap instance as cmap.

    Return the Matplotlib figure and map axes without showing the figure.
    Pass an existing ax to embed the plot in another figure.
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
    """Plot one slope component from processing.surface_gradients.

    Accept x, h, hor or horizontal for dzdx, and y, v, ver or vertical
    for dzdy, ignoring case. Additional plotting options are forwarded
    to plot_height_profile. Colour limits use slope_unit.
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
    xmin: float | None = None,
    xmax: float | None = None,
    ymin: float | None = None,
    ymax: float | None = None,
    color: str = "#21918c",
    ax: Axes | None = None,
) -> tuple[Figure, Axes]:
    """Plot a cut returned by processing.slice_surface, with values in metres.

    The horizontal limits use axes_unit. The vertical limits use height_unit.
    The cut direction identifies the plotted and fixed coordinates.
    Missing heights appear as gaps in the line. Pass an existing ax to embed
    the plot. Return the figure and axes without showing the figure.
    """
    from matplotlib import pyplot as plt

    (axis_factor, axis_label), (height_factor, height_label) = _display_units(axes_unit, height_unit)
    _validate_limits(xmin, xmax, "position")
    _validate_limits(ymin, ymax, "height")
    axis, profile = (_real_array(cut[key]) for key in ("axis", "profile"))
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

    ax.plot(axis * axis_factor, profile * height_factor, color=color, linewidth=1.5)
    ax.set(
        xlabel=f"{label} ({axis_label})",
        ylabel=f"Height ({height_label})",
        title=title,
        xlim=(xmin, xmax),
        ylim=(ymin, ymax),
    )
    return fig, ax


def show(*, block: bool | None = None) -> None:
    """Display open Matplotlib figures using the active backend.

    With block=None, Matplotlib chooses whether to wait for the windows to close.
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

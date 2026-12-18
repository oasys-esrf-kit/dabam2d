# SPDX-License-Identifier: CECILL-2.1
# Copyright (c) 2026 ESRF - the European Synchrotron

"""Processing operations for two-dimensional height maps."""

from collections.abc import Iterable, Mapping
from operator import index
from typing import Literal

import numpy as np

from dabam2d.io import _order_surface, _real_array

__all__ = [
    "fill_missing_heights",
    "subtract_minimum_height",
    "transpose_surface",
    "flip_surface",
    "rotate_surface",
    "slice_surface",
    "slice_gradients",
    "surface_gradients",
    "filter_surface",
    "sum_profiles",
]


def fill_missing_heights(
    surface: Mapping[str, np.ndarray], radius: int
) -> dict[str, np.ndarray]:
    """Fill missing heights with the median of nearby finite samples.

    Parameters
    ----------
    surface : mapping
        Height map with axes x and y and heights z[y, x].
    radius : int
        Positive radius of the circular neighborhood, in pixels.

    Returns
    -------
    dict
        Surface with the original axes and a new height array. A NaN stays
        missing if its neighborhood has no finite samples.

    Notes
    -----
    Neighborhoods use the original heights and are clipped at the map
    boundaries.
    """
    if isinstance(radius, (bool, np.bool_)):
        raise TypeError("radius must be an integer number of pixels")
    radius = index(radius)
    if radius < 1:
        raise ValueError("radius must be at least one pixel")

    x, y = np.asarray(surface["x"]), np.asarray(surface["y"])
    z = np.asarray(surface["z"])
    if x.ndim != 1 or y.ndim != 1 or z.shape != (y.size, x.size):
        raise ValueError("expected 1D x and y and a height array of shape (len(y), len(x))")
    if z.dtype.kind not in "fiu":
        raise ValueError("expected real numeric heights")

    filled = z.copy()
    ny, nx = z.shape
    radius_squared = radius**2
    for row, col in np.argwhere(np.isnan(z)):
        row, col = int(row), int(col)
        top, bottom = max(0, row - radius), min(ny, row + radius + 1)
        left, right = max(0, col - radius), min(nx, col + radius + 1)
        dy, dx = np.ogrid[top - row:bottom - row, left - col:right - col]
        local = z[top:bottom, left:right]
        neighbors = local[(dx**2 + dy**2 <= radius_squared) & np.isfinite(local)]
        if neighbors.size:
            filled[row, col] = np.median(neighbors)

    return {**surface, "z": filled}


def subtract_minimum_height(surface: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Shift the smallest finite height to zero.

    Parameters
    ----------
    surface : mapping
        Height map with axes x and y and heights z[y, x], in metres.

    Returns
    -------
    dict
        Surface with shifted heights and NaNs preserved.
    """
    x, y, z = _surface_arrays(surface)
    shifted = z.copy()
    finite = np.isfinite(z)
    if finite.any():
        shifted[finite] -= z[finite].min()
    return {**surface, "x": x, "y": y, "z": shifted}


def transpose_surface(surface: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Exchange the physical X and Y axes of a height map.

    Parameters
    ----------
    surface : mapping
        Height map with axes x and y and heights z[y, x].

    Returns
    -------
    dict
        Surface with swapped axes and transposed heights.
    """
    x, y, z = _surface_arrays(surface)
    return {**surface, "x": y, "y": x, "z": z.T.copy()}


def flip_surface(
    surface: Mapping[str, np.ndarray], axis: str
) -> dict[str, np.ndarray]:
    """Reflect a height map about the midpoint of the selected axis.

    Parameters
    ----------
    surface : mapping
        Height map with axes x and y and heights z[y, x].
    axis : {"x", "y"}
        Coordinate to reflect.

    Returns
    -------
    dict
        Reflected surface with increasing axes and heights reordered
        accordingly.
    """
    x, y, z = _surface_arrays(surface)
    if axis == "x":
        x, z = _reflect_axis(x), z[:, ::-1]
    elif axis == "y":
        y, z = _reflect_axis(y), z[::-1, :]
    else:
        raise ValueError("axis must be 'x' or 'y'")
    return {**surface, "x": x, "y": y, "z": z.copy()}


def rotate_surface(
    surface: Mapping[str, np.ndarray], angle_deg: float, *, fill_value: float = np.nan
) -> dict[str, np.ndarray]:
    """Rotate a height map about the midpoint of its coordinate extents.

    Parameters
    ----------
    surface : mapping
        Height map with axes x and y and heights z[y, x], in metres. Angles
        other than quarter turns require regular axes with at least two samples
        each.
    angle_deg : float
        Angle in degrees, positive counterclockwise in the physical X-Y plane.
    fill_value : float, optional
        Height in metres for points outside the input grid or requiring a
        missing height. Defaults to NaN.

    Returns
    -------
    dict
        Rotated surface. Quarter turns preserve samples and NaNs exactly. Other
        angles use bilinear interpolation on an expanded grid with the original
        X and Y pitches.
    """
    angle_deg, fill_value = float(angle_deg), float(fill_value)
    if not np.isfinite(angle_deg):
        raise ValueError("angle_deg must be finite")
    if np.isinf(fill_value):
        raise ValueError("fill_value must be finite or NaN")

    x, y, z = _surface_arrays(surface)
    angle_deg %= 360.0
    cx = (x[0] + x[-1]) / 2
    cy = (y[0] + y[-1]) / 2

    if angle_deg == 0:
        return {**surface, "x": x, "y": y, "z": z.copy()}
    if angle_deg == 90:
        return {**surface, "x": cx - (y[::-1] - cy), "y": cy + (x - cx),
                "z": np.rot90(z, -1).copy()}
    if angle_deg == 180:
        return {**surface, "x": _reflect_axis(x), "y": _reflect_axis(y),
                "z": z[::-1, ::-1].copy()}
    if angle_deg == 270:
        return {**surface, "x": cx + (y - cy), "y": cy - (x[::-1] - cx),
                "z": np.rot90(z).copy()}

    dx = _regular_pitch(x, "x", operation="arbitrary rotation")
    dy = _regular_pitch(y, "y", operation="arbitrary rotation")
    radians = np.deg2rad(angle_deg)
    cosine, sine = np.cos(radians), np.sin(radians)
    width, height = x[-1] - x[0], y[-1] - y[0]
    rotated_width = abs(cosine) * width + abs(sine) * height
    rotated_height = abs(sine) * width + abs(cosine) * height
    rx = _centered_grid(rotated_width, dx)
    ry = _centered_grid(rotated_height, dy)

    # Inverse rotation maps each output sample back into the original grid.
    source_x = cosine * rx[None, :] + sine * ry[:, None]
    source_y = -sine * rx[None, :] + cosine * ry[:, None]
    rotated = _sample_bilinear(x - cx, y - cy, z, source_x, source_y, fill_value)
    return {**surface, "x": rx + cx, "y": ry + cy, "z": rotated}


def slice_surface(
    surface: Mapping[str, np.ndarray], direction: str, position: float
) -> dict[str, np.ndarray | float | str]:
    """Extract a linearly interpolated height cut.

    Parameters
    ----------
    surface : mapping
        Height map with axes x and y and heights z[y, x].
    direction : {"h", "v"}
        Horizontal cut parallel to X or vertical cut parallel to Y.
    position : float
        Fixed coordinate in metres, within the inclusive range of the
        perpendicular axis.

    Returns
    -------
    dict
        The axis along the cut, interpolated heights in profile, and the
        direction and position. Exact coordinates use the measured cut. Between
        samples, missing bracketing heights yield NaN.
    """
    if direction not in ("h", "v"):
        raise ValueError("direction must be 'h' or 'v'")
    position = float(position)
    x, y, z = _surface_arrays(surface)
    if direction == "h":
        axis, perpendicular, cuts = x, y, z
    else:
        axis, perpendicular, cuts = y, x, z.T

    if not np.isfinite(position) or not perpendicular[0] <= position <= perpendicular[-1]:
        raise ValueError(
            f"position must be within [{perpendicular[0]}, {perpendicular[-1]}] m"
        )

    upper = np.searchsorted(perpendicular, position)
    if perpendicular[upper] == position:
        profile = cuts[upper].copy()
    else:
        lower = upper - 1
        weight = (position - perpendicular[lower]) / (perpendicular[upper] - perpendicular[lower])
        profile = (1 - weight) * cuts[lower] + weight * cuts[upper]

    return {"axis": axis.copy(), "profile": profile, "position": position, "direction": direction}


def slice_gradients(
    surface: Mapping[str, np.ndarray], direction: str, position: float
) -> dict[str, np.ndarray | float | str]:
    """Extract height and along-cut slope from a gradient map.

    Parameters
    ----------
    surface : mapping
        Height map with dzdx and dzdy from surface_gradients.
    direction : {"h", "v"}
        Horizontal cut using dzdx or vertical cut using dzdy.
    position : float
        Fixed coordinate in metres, as in slice_surface.

    Returns
    -------
    dict
        The height cut and interpolated slope in metres per metre.
    """
    if "dzdx" not in surface or "dzdy" not in surface:
        raise ValueError("surface gradients must include dzdx and dzdy")
    cut = slice_surface(surface, direction, position)
    component = "dzdx" if direction == "h" else "dzdy"
    slope_cut = slice_surface(
        {"x": surface["x"], "y": surface["y"], "z": surface[component]}, direction, position
    )
    return {
        "axis": cut["axis"], "profile": cut["profile"], "slope": slope_cut["profile"],
        "position": cut["position"], "direction": cut["direction"],
    }


def surface_gradients(surface: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Calculate the X and Y slopes of a height map.

    Parameters
    ----------
    surface : mapping
        Height map with at least two samples per axis. The axes may be
        nonuniform.

    Returns
    -------
    dict
        Surface with increasing axes and slope arrays dzdx and dzdy indexed
        like z[y, x], in metres per metre.

    Notes
    -----
    Boundary differences are one-sided. Missing heights propagate to slopes at
    those samples and wherever the difference uses them.
    """
    x, y, z = _surface_arrays(surface)
    if x.size < 2 or y.size < 2:
        raise ValueError("surface gradients require at least two samples along each axis")

    dzdy, dzdx = np.gradient(z, y, x)
    missing = np.isnan(z)
    dzdx[missing] = np.nan
    dzdy[missing] = np.nan
    return {**surface, "x": x, "y": y, "z": z, "dzdx": dzdx, "dzdy": dzdy}


def filter_surface(
    surface: Mapping[str, object],
    cutoff_period: float | tuple[float, float],
    *,
    mode: str = "lowpass",
    method: str = "gaussian",
    order: int = 4,
) -> dict[str, object]:
    """Apply a spatial filter to a height map.

    Parameters
    ----------
    surface : mapping
        Height map on a complete, regular grid with finite heights.
    cutoff_period : float or tuple of float
        Cutoff period in metres. Use one period for a circular response or an X
        and Y pair for an elliptical response.
    mode : {"lowpass", "highpass"}, optional
        Keep low frequencies or their complement, respectively. Hyphenated and
        short spellings are accepted.
    method : {"gaussian", "butterworth", "ideal", "erf"}, optional
        Filter response. Ideal gives a hard cutoff and erf a tapered cutoff.
    order : int, optional
        Butterworth order or full 90%-to-10% erf transition width, in coarser
        normalized frequency bins.

    Returns
    -------
    dict
        Filtered surface with increasing axes and filter settings in meta.

    Notes
    -----
    Gaussian, Butterworth and erf low-pass responses have half amplitude at the
    cutoff frequency. Gaussian and Butterworth use reflected boundaries. Ideal
    and erf use periodic boundaries.
    """
    from scipy.fft import dctn, fftfreq, idctn, irfft2, rfft2, rfftfreq
    from scipy.special import erfc, erfinv

    mode = mode.casefold()
    if mode in ("lowpass", "low-pass", "low"):
        mode = "lowpass"
    elif mode in ("highpass", "high-pass", "high"):
        mode = "highpass"
    else:
        raise ValueError("mode must be lowpass, low-pass, low, highpass, high-pass or high")

    if method not in ("gaussian", "butterworth", "ideal", "erf"):
        raise ValueError("method must be gaussian, butterworth, ideal or erf")
    if method in ("butterworth", "erf"):
        if isinstance(order, (bool, np.bool_)):
            raise ValueError("order must be a positive integer")
        order = index(order)
        if order < 1:
            raise ValueError("order must be a positive integer")

    periods = _real_array(cutoff_period)
    if periods.ndim == 0:
        periods = np.repeat(periods, 2)
    if periods.shape != (2,) or not np.isfinite(periods).all() or np.any(periods <= 0):
        raise ValueError("cutoff_period must be a positive finite period or (period_x, period_y)")
    period_x, period_y = periods

    x, y, z = _surface_arrays(surface)
    dx = _regular_pitch(x, "x", operation="surface filtering")
    dy = _regular_pitch(y, "y", operation="surface filtering")
    if not np.isfinite(z).all():
        raise ValueError("surface filtering requires finite heights; crop or fill missing samples first")

    periodic = method in ("ideal", "erf")
    if periodic:
        fx = rfftfreq(x.size, dx)
        fy = fftfreq(y.size, dy)
    else:
        # The DCT represents an even extension across the grid edges.
        fx = np.arange(x.size) * (0.5 / x.size / dx)
        fy = np.arange(y.size) * (0.5 / y.size / dy)

    rho_squared = (fx[None, :] * period_x) ** 2 + (fy[:, None] * period_y) ** 2
    low_pass = mode == "lowpass"
    if method == "ideal":
        # Include bins at the cutoff despite roundoff in the normalized radius.
        keep = rho_squared <= 1 + 8 * np.finfo(rho_squared.dtype).eps
        response = keep if low_pass else ~keep
    elif method == "erf":
        width = order * max(period_x / (x.size * dx), period_y / (y.size * dy))
        distance = (np.sqrt(rho_squared) - 1) / width
        argument = 2 * erfinv(0.8) * distance
        response = 0.5 * erfc(argument if low_pass else -argument)
        response[0, 0] = 1 if low_pass else 0
    elif method == "gaussian":
        exponent = -np.log(2) * rho_squared
        response = np.exp(exponent) if low_pass else -np.expm1(exponent)
    else:
        # A negative power evaluates the complement without cancellation.
        # Infinite denominators yield zero at DC or deep in the stop band.
        with np.errstate(divide="ignore", over="ignore"):
            response = 1 / (1 + rho_squared ** (order if low_pass else -order))

    if periodic:
        heights = irfft2(rfft2(z) * response, s=z.shape, axes=(-2, -1))
    else:
        heights = idctn(dctn(z, norm="ortho") * response, norm="ortho")

    meta = {
        **(surface.get("meta") or {}),
        "filter": {
            "method": method,
            "mode": mode,
            "cutoff_period_m": (float(period_x), float(period_y)),
            "cutoff_frequency_per_m": (1 / float(period_x), 1 / float(period_y)),
            "cutoff_amplitude": 1.0 if method == "ideal" else 0.5,
            "boundary": "periodic" if periodic else "reflect",
        },
    }
    if method == "butterworth":
        meta["filter"]["order"] = order
    elif method == "erf":
        meta["filter"]["transition_bins"] = order
        meta["filter"]["transition_width_normalized"] = float(width)
    return {**surface, "x": x, "y": y, "z": heights, "meta": meta}


def sum_profiles(
    profiles: Iterable[Mapping[str, object]],
    *,
    domain: Literal["union", "intersection"],
) -> dict[str, np.ndarray | dict]:
    """Sum registered height maps on a common grid.

    Parameters
    ----------
    profiles : iterable of mapping
        Height maps with consistent coordinate and height units.
    domain : {"union", "intersection"}
        Round union bounds outward and use zero outside each footprint, or
        round intersection bounds inward to the common region.

    Returns
    -------
    dict
        Common axes x and y, summed heights z[y, x], and empty meta.

    Raises
    ------
    ValueError
        If an intersection contains no common output sample.

    Notes
    -----
    Shared axes are retained. Otherwise use the finest input pitch, anchored to
    its first coordinate. An uneven axis contributes its shortest interval, and
    equal pitches favor the lower origin. Linear resampling preserves missing
    heights within each footprint.
    """
    if domain not in ("union", "intersection"):
        raise ValueError("domain must be 'union' or 'intersection'")

    grids = [_profile_arrays(profile) for profile in profiles]
    if not grids:
        raise ValueError("at least one profile is required")

    x = _output_axis([grid[0] for grid in grids], domain)
    y = _output_axis([grid[1] for grid in grids], domain)
    z = np.zeros((y.size, x.size))
    for source_x, source_y, heights in grids:
        # Resample only within this profile's footprint.
        columns, target_x = _covered_samples(x, source_x)
        rows, target_y = _covered_samples(y, source_y)
        if not (columns.size and rows.size):
            continue
        if not np.array_equal(target_x, source_x):
            heights = np.stack([np.interp(target_x, source_x, row) for row in heights])
        if not np.array_equal(target_y, source_y):
            heights = np.stack(
                [np.interp(target_y, source_y, column) for column in heights.T],
                axis=1,
            )
        z[np.ix_(rows, columns)] += heights

    return {"x": x.copy(), "y": y.copy(), "z": z, "meta": {}}


def _surface_arrays(surface):
    return _order_surface(*(_real_array(surface[key]) for key in ("x", "y", "z")))


def _reflect_axis(axis):
    return axis[0] + (axis[-1] - axis[::-1])


def _regular_pitch(axis: np.ndarray, name: str, *, operation: str | None = None) -> float:
    if axis.size < 2:
        if operation is not None:
            raise ValueError(f"{operation} requires at least two {name} samples")
        raise ValueError(f"{name} must have at least two samples")
    pitch = (axis[-1] - axis[0]) / (axis.size - 1)
    # Native HDF5 profiles can contain regularly sampled axes rounded to float32.
    if not np.allclose(np.diff(axis), pitch, rtol=1e-4, atol=0):
        if operation is not None:
            raise ValueError(f"{operation} requires a regularly spaced {name} axis")
        raise ValueError(f"{name} must be regularly spaced")
    return pitch


def _centered_grid(span, pitch):
    intervals = int(np.ceil(span / pitch))
    return (np.arange(intervals + 1) - intervals / 2) * pitch


def _sample_bilinear(x, y, z, source_x, source_y, fill_value):
    # The tolerance covers rounding at the footprint edge or at exact samples.
    x_tol = 8 * np.finfo(float).eps * (x[-1] - x[0])
    y_tol = 8 * np.finfo(float).eps * (y[-1] - y[0])
    inside = ((source_x >= x[0] - x_tol) & (source_x <= x[-1] + x_tol)
              & (source_y >= y[0] - y_tol) & (source_y <= y[-1] + y_tol))
    px = np.clip(source_x[inside], x[0], x[-1])
    py = np.clip(source_y[inside], y[0], y[-1])
    ix = np.clip(np.searchsorted(x, px, side="right") - 1, 0, x.size - 2)
    iy = np.clip(np.searchsorted(y, py, side="right") - 1, 0, y.size - 2)

    tx = (px - x[ix]) / (x[ix + 1] - x[ix])
    ty = (py - y[iy]) / (y[iy + 1] - y[iy])
    for fraction, offset, grid, indices, tolerance in (
        (tx, px, x, ix, x_tol), (ty, py, y, iy, y_tol)
    ):
        fraction[np.abs(offset - grid[indices]) <= tolerance] = 0.0
        fraction[np.abs(offset - grid[indices + 1]) <= tolerance] = 1.0

    values = np.zeros(px.size)
    supported = np.ones(px.size, dtype=bool)
    for row, col, weight in (
        (iy, ix, (1 - ty) * (1 - tx)),
        (iy, ix + 1, (1 - ty) * tx),
        (iy + 1, ix, ty * (1 - tx)),
        (iy + 1, ix + 1, ty * tx),
    ):
        sample = z[row, col]
        finite = np.isfinite(sample)
        supported &= finite | (weight == 0)
        values += np.where(finite, sample, 0.0) * weight

    rotated = np.full(source_x.shape, fill_value)
    rotated[inside] = np.where(supported, values, fill_value)
    return rotated


def _profile_arrays(profile):
    try:
        x, y, z = (_real_array(profile[key]) for key in ("x", "y", "z"))
    except KeyError as error:
        raise ValueError("each profile requires x, y, and z") from error
    if np.isinf(z).any():
        raise ValueError("height contains infinite values")
    return _order_surface(x, y, z)


def _output_axis(axes, domain):
    if all(np.array_equal(axes[0], axis) for axis in axes[1:]):
        return axes[0]

    if domain == "union":
        lower = min(axis[0] for axis in axes)
        upper = max(axis[-1] for axis in axes)
    else:
        lower = max(axis[0] for axis in axes)
        upper = min(axis[-1] for axis in axes)
        if upper < lower:
            raise ValueError("profiles have no common coordinate range")

    candidates = []
    for axis in axes:
        if axis.size > 1:
            intervals = np.diff(axis)
            mean_pitch = (axis[-1] - axis[0]) / (axis.size - 1)
            pitch = mean_pitch
            if not np.allclose(intervals, mean_pitch, rtol=1e-9, atol=0):
                pitch = intervals.min()
            candidates.append((pitch, axis[0]))
    if not candidates:
        return np.unique(np.concatenate(axes))

    pitch, origin = min(candidates)
    offsets = (np.array([lower, upper]) - origin) / pitch
    nearest = np.rint(offsets)
    # Keep roundoff at an aligned boundary from adding or dropping a pixel.
    tolerance = 8 * np.finfo(float).eps * np.maximum(1, np.abs(offsets))
    offsets = np.where(np.abs(offsets - nearest) <= tolerance, nearest, offsets)
    if domain == "union":
        first, last = np.floor(offsets[0]), np.ceil(offsets[1])
    else:
        first, last = np.ceil(offsets[0]), np.floor(offsets[1])
    if first > last:
        raise ValueError("intersection contains no sample on the output grid")
    return origin + pitch * np.arange(first, last + 1)


def _covered_samples(target, source):
    # Snap coincident samples so interpolation uses their exact values,
    # including when a neighboring sample is NaN.
    right = np.searchsorted(source, target).clip(0, source.size - 1)
    left = (right - 1).clip(0)
    closest = np.where(
        np.abs(target - source[left]) < np.abs(target - source[right]),
        source[left],
        source[right],
    )
    scale = max(abs(source[0]), abs(source[-1]), source[-1] - source[0])
    tolerance = 8 * np.finfo(float).eps * scale
    target = np.where(np.abs(target - closest) <= tolerance, closest, target)
    indices = np.flatnonzero((target >= source[0]) & (target <= source[-1]))
    return indices, target[indices]

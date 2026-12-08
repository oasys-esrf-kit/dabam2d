# SPDX-License-Identifier: CECILL-2.1
# Copyright (c) 2026 ESRF - the European Synchrotron

"""Radial and directional averages of sampled surfaces."""

from __future__ import annotations

from collections.abc import Mapping
from operator import index
from typing import Literal

import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import lsmr

from ..io import _order_surface, _real_array


def _pixel_axes(shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    ny, nx = shape
    x = np.arange(nx, dtype=float) - (nx // 2)
    y = np.arange(ny, dtype=float) - (ny // 2)
    return x, y



def radial_mean_interpolated(
    signal_2d: np.ndarray,
    *,
    r_max: float | None = None,
    nr: int | None = None,
    ntheta: int | None = None,
    fill_value: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Radial mean of a 2D signal via polar sampling + interpolation (high-definition).

    Parameters:
        signal_2d (np.ndarray):
            2D signal to radially average.
        r_max (float | None):
            Maximum radius in pixels. If None, uses the inscribed circle radius in pixels.
        nr (int | None):
            Number of radial samples. If None, uses floor(r_max) + 1.
        ntheta (int | None):
            Number of angular samples. If None, uses 0.5 degree sampling.
        fill_value (float):
            Value used outside interpolation bounds (default: 0.0).

    Returns:
        tuple[np.ndarray, np.ndarray]:
            - radial (np.ndarray): radially averaged values.
            - r (np.ndarray): radial distances (pixels).

    Raises:
        ValueError
    """
    z = np.asarray(signal_2d, dtype=float)
    if z.ndim != 2:
        raise ValueError("signal_2d must be a 2D array.")
    if not np.isfinite(z).all():
        raise ValueError("signal_2d contains non-finite values.")

    ny, nx = z.shape
    x, y = _pixel_axes((ny, nx))

    if r_max is None:
        r_max = min(float(-x[0]), float(x[-1]), float(-y[0]), float(y[-1]))
    if r_max <= 0:
        raise ValueError("r_max must be > 0 (or leave it as None with valid shape).")

    if nr is None:
        nr = int(np.floor(r_max)) + 1
    if ntheta is None:
        ntheta = 2 * 360

    if nr <= 1:
        raise ValueError("nr must be > 1.")
    if ntheta <= 3:
        raise ValueError("ntheta must be > 3.")

    r = np.linspace(0.0, r_max, nr)
    theta = np.linspace(0.0, 2.0 * np.pi, ntheta, endpoint=False)

    R_grid, THETA_grid = np.meshgrid(r, theta, indexing="ij")
    X_grid = R_grid * np.cos(THETA_grid)
    Y_grid = R_grid * np.sin(THETA_grid)

    interp = RegularGridInterpolator((y, x), z, bounds_error=False, fill_value=fill_value)

    points = np.column_stack([Y_grid.ravel(), X_grid.ravel()])
    values = interp(points).reshape(R_grid.shape)

    radial = np.mean(values, axis=1)
    return radial, r


def radial_mean(
    surface: Mapping[str, np.ndarray | Mapping[str, object] | None],
    *,
    r_max: float | None = None,
    nr: int | None = None,
    ntheta: int = 720,
) -> dict[str, np.ndarray | dict[str, object]]:
    """Reconstruct the azimuthal mean on the original surface grid.

    Parameters
    ----------
    surface : mapping
        One-dimensional, regular, monotonic axes `x` and `y` in the same
        physical units and a real array `z` of shape (len(y), len(x)).
        The axes may have different spacings and spans. The averaging center
        is the midpoint of the two axes.
    r_max : float, optional
        Positive outer radius in the units of the axes. Defaults to half
        the shorter axis span and cannot exceed that value.
    nr : int, optional
        Number of radial samples, including zero and r_max. By default the
        radial spacing is at most the finer of the two grid spacings.
    ntheta : int, optional
        Number of equally spaced angles per ring. Must be at least four.

    Returns
    -------
    dict
        The original axes and the fitted `z` in the input height units.
        Rings with any non-finite angular samples have no estimate. The
        reconstruction has NaN outside r_max and across unsupported rings.
        Metadata is copied with `average` set to "radial".
    """
    input_x, input_y, z = (_real_array(surface[key]) for key in ("x", "y", "z"))
    x, y, z = _order_surface(input_x, input_y, z)
    pitches = []
    for name, axis in (("x", x), ("y", y)):
        if axis.size < 2:
            raise ValueError(f"{name} must have at least two samples")
        pitch = (axis[-1] - axis[0]) / (axis.size - 1)
        if not np.allclose(np.diff(axis), pitch, rtol=1e-4, atol=0):
            raise ValueError(f"{name} must be regularly spaced")
        pitches.append(pitch)

    half_x = (x[-1] - x[0]) / 2
    half_y = (y[-1] - y[0]) / 2
    x_centered = (x - x[0]) - half_x
    y_centered = (y - y[0]) - half_y
    inscribed_radius = min(half_x, half_y)
    if r_max is None:
        r_max = inscribed_radius
    if not 0 < r_max <= inscribed_radius:
        raise ValueError("r_max must be positive and within the centered inscribed circle")

    nr = int(np.ceil(r_max / min(pitches))) + 1 if nr is None else index(nr)
    ntheta = index(ntheta)
    if nr < 2 or ntheta < 4:
        raise ValueError("nr must be at least 2 and ntheta at least 4")

    radii = np.linspace(0, r_max, nr)
    theta = np.linspace(0, 2 * np.pi, ntheta, endpoint=False)
    sample_x = radii[:, None] * np.cos(theta)
    sample_y = radii[:, None] * np.sin(theta)
    interpolator = RegularGridInterpolator((y_centered, x_centered), z)

    np.clip(sample_x, -half_x, half_x, out=sample_x)
    np.clip(sample_y, -half_y, half_y, out=sample_y)
    samples = interpolator((sample_y, sample_x))
    valid_rings = np.isfinite(samples).all(axis=1)
    means = np.full(nr, np.nan)
    means[valid_rings] = samples[valid_rings].mean(axis=1)

    pixel_radii = np.hypot(
        ((input_x - x[0]) - half_x)[None, :],
        ((input_y - y[0]) - half_y)[:, None],
    )
    fit = np.interp(pixel_radii, radii, means, left=np.nan, right=np.nan)
    meta = {**(surface.get("meta") or {}), "average": "radial"}
    return {"x": input_x, "y": input_y, "z": fit, "meta": meta}


def projection_mean(
    surface: Mapping[str, np.ndarray | Mapping[str, object] | None],
    *,
    axis: Literal["x", "y", "both"] = "both",
) -> dict[str, np.ndarray | dict[str, object]]:
    """Fit directional means on a rectangular surface grid.

    Parameters
    ----------
    surface : mapping
        Monotonic one-dimensional axes `x` and `y`, and a real array
        `z` with shape (len(y), len(x)).
    axis : {"x", "y", "both"}, optional
        "x" averages over rows and "y" averages over columns. "both"
        fits the sum of an x profile and a y profile by unweighted least
        squares over the finite samples.

    Returns
    -------
    dict
        The original axes and fitted `z` in the input height units.
        Pixels with non-finite input heights have NaN fitted values.
        Metadata is copied with `average` set to "projection_x",
        "projection_y", or "projection_both".
    """
    if axis not in ("x", "y", "both"):
        raise ValueError("axis must be 'x', 'y', or 'both'")
    x, y, z = (_real_array(surface[key]) for key in ("x", "y", "z"))
    _order_surface(x, y, z)
    meta = {**(surface.get("meta") or {}), "average": f"projection_{axis}"}
    valid = np.isfinite(z)
    if not valid.any():
        return {"x": x, "y": y, "z": np.full(z.shape, np.nan), "meta": meta}

    if axis == "both":
        if valid.all():
            fit = z.mean(axis=0)[None, :] + (z.mean(axis=1) - z.mean())[:, None]
        else:
            fit = _fit_masked_projections(z, valid)
    else:
        reduction_axis = 0 if axis == "x" else 1
        counts = valid.sum(axis=reduction_axis, keepdims=True)
        totals = np.sum(z, axis=reduction_axis, where=valid, keepdims=True)
        fit = np.divide(totals, counts, out=np.full_like(totals, np.nan), where=counts > 0)

    return {"x": x, "y": y, "z": np.where(valid, fit, np.nan), "meta": meta}


def _fit_masked_projections(z: np.ndarray, valid: np.ndarray) -> np.ndarray:
    ny, nx = z.shape
    rows, columns = np.nonzero(valid)
    samples = np.arange(rows.size)
    # Each observation depends on one x coefficient and one y coefficient.
    design = coo_matrix(
        (np.ones(2 * rows.size), (np.tile(samples, 2), np.concatenate((columns, nx + rows)))),
        shape=(rows.size, nx + ny),
    ).tocsr()
    values = z[rows, columns]
    offset = values.mean()
    coefficients, status, *_ = lsmr(
        design, values - offset, atol=1e-12, btol=1e-12, maxiter=4 * (nx + ny),
    )
    if status not in (0, 1, 2, 4, 5):
        raise RuntimeError("joint projection mean fit did not converge")

    fit = np.full(z.shape, np.nan)
    fit[rows, columns] = offset + (coefficients[columns] + coefficients[nx + rows])
    return fit

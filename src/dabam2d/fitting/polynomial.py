#!/usr/bin/python
# coding: utf-8

###################################################################################
# barc4RefractiveOptics
# Authors/Contributors: Rafael Celestre, Manuel Sanchez del Rio
# Rafael.Celestre@esrf.eu
# creation: 24.06.2019
# last update: 21.11.2022
#
# Check documentation:
# Celestre, R. et al. (2020). Recent developments in x-ray lenses modelling with SRW.
# Proc. SPIE 11493, Advances in Computational Methods for X-Ray Optics V, 11493-17.
# arXiv:2007.15461 [physics.optics] - https://arxiv.org/abs/2007.15461
#
# Copyright (c) 2019-2023 European Synchrotron Radiation Facility
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
# THE SOFTWARE.
#
#############################################################################*/

"""Polynomial modes for surface fitting and synthesis.

The Noll index conversion comes from libtim-py (uti_optics.py, Tim van
Werkhoven), via adaptations by Manuel Sanchez del Rio and Rafael Celestre.

References
----------
V. N. Mahajan, Appl. Opt. 33, 8121–8124 (1994), circular Zernike modes.
A. J. E. M. Janssen, JEOS:RP 6, 11059 (2011), Zernike–Jacobi relation.
V. N. Mahajan, Appl. Opt. 49, 6924–6929 (2010), rectangular Legendre modes.
J. Ye et al., J. Opt. Soc. Am. A 31, 2304–2311 (2014), tensor-product modes.
"""

from collections.abc import Sequence
from math import isqrt
from operator import index

import numpy as np
from scipy.special import eval_chebyt, eval_jacobi, eval_legendre

from ..io import _ordered_axis, _real_array


def noll_to_zern(j):
    """
    Convert linear Noll index to tuple of Zernike indices.

    j is the linear Noll coordinate, n is the radial Zernike index and m is the azimuthal Zernike index.

    @param [in] j Zernike mode Noll index
    @return (n, m) tuple of Zernike indices
    @see <https://oeis.org/A176988>.
    """
    if (j == 0):
        raise ValueError("Noll indices start at 1, 0 is invalid.")

    n = 0
    j1 = j-1
    while (j1 > n):
        n += 1
        j1 -= n

    m = (-1)**j * ((n % 2) + 2 * int((j1+((n+1)%2)) / 2.0 ))
    return (n, m)



def polynomial_modes(
    x: np.ndarray,
    y: np.ndarray,
    *,
    basis: str,
    modes: int | Sequence[int],
    coefficients: Sequence[float] | np.ndarray | None = None,
    radius: float | None = None,
) -> dict[str, np.ndarray | dict[str, object]]:
    """Generate a surface by summing weighted polynomial modes.

    Parameters
    ----------
    x, y : array_like
        Finite, strictly monotonic 1D axes with at least two samples each.
    basis : str
        "legendre" or "chebyshev" (first kind). Each axis is independently
        mapped onto [-1, 1]. Both families use unit endpoint normalization
        and form 2D modes as products of the two 1D polynomials.
        "zernike_circular" uses a centered physical disk and unit RMS
        normalization over the disk.
    modes : int or sequence of int
        A positive integer selects modes 1 through that integer. A sequence
        selects exactly the supplied positive, distinct mode numbers in order.
        Degree pairs (x_degree, y_degree) are ordered by increasing
        total degree, with descending x degree within each total degree.
        Circular Zernike uses 1-based Noll indices.
    coefficients : array_like, optional
        One finite real weight per selected mode, in the same order as modes.
        Defaults to one for each mode.
    radius : float, optional
        Circular Zernike pupil radius in the units of x and y. Defaults to
        half the shorter axis span. The pupil is centered at the grid midpoint.

    Returns
    -------
    dict
        Original axes, a 2D `z` array of shape (len(y), len(x)), and `meta`
        containing the basis, ordered modes, their degree or (n, m) pairs,
        and coefficients. Circular Zernike values outside the pupil are NaN.
        To generate an individual mode, select it with a one-element list.
    """
    x, y, values, meta = _evaluate_modes(x, y, basis=basis, modes=modes, radius=radius)
    count = values.shape[0]
    weights = np.ones(count) if coefficients is None else _real_array(coefficients)
    if weights.shape != (count,) or not np.isfinite(weights).all():
        raise ValueError("coefficients must contain one finite weight per selected mode")

    z = np.tensordot(weights, values, axes=(0, 0))
    return {"x": x, "y": y, "z": z, "meta": {**meta, "coefficients": weights}}


def _evaluate_modes(
    x: np.ndarray,
    y: np.ndarray,
    *,
    basis: str,
    modes: int | Sequence[int],
    radius: float | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, object]]:
    mode_numbers = _mode_numbers(modes)
    x, y = _real_array(x), _real_array(y)
    if basis == "zernike_circular":
        values, meta = _circular_modes(x, y, mode_numbers, radius)
        return x, y, values, {"basis": basis, "modes": mode_numbers, **meta}

    if radius is not None:
        raise ValueError("radius is only supported for the zernike_circular basis")
    if basis == "legendre":
        evaluate = eval_legendre
    elif basis == "chebyshev":
        evaluate = eval_chebyt
    else:
        raise ValueError(
            f"unsupported polynomial basis: {basis!r}; expected 'legendre', 'chebyshev', or 'zernike_circular'"
        )

    x_normalized = _normalize_axis(x, "x")
    y_normalized = _normalize_axis(y, "y")
    degree_pairs = [_cartesian_degrees(mode) for mode in mode_numbers]

    values = np.stack([
        evaluate(y_degree, y_normalized)[:, None]
        * evaluate(x_degree, x_normalized)[None, :]
        for x_degree, y_degree in degree_pairs
    ])
    meta = {"basis": basis, "modes": mode_numbers, "degree_pairs": degree_pairs}
    return x, y, values, meta


def _mode_numbers(modes: int | Sequence[int]) -> list[int]:
    try:
        count = index(modes)
    except TypeError:
        numbers = [index(mode) for mode in modes]
    else:
        numbers = list(range(1, count + 1))
    if not numbers or min(numbers) < 1:
        raise ValueError("modes must select positive mode numbers")
    if len(set(numbers)) != len(numbers):
        raise ValueError("mode numbers must be distinct")
    return numbers


def _normalize_axis(axis: np.ndarray, name: str) -> np.ndarray:
    low, high = _axis_bounds(axis, name)
    return 2 * ((axis - low) / (high - low)) - 1


def _axis_bounds(axis: np.ndarray, name: str) -> tuple[float, float]:
    if axis.ndim != 1 or axis.size < 2:
        raise ValueError(f"{name} must be a one-dimensional axis with at least two samples")
    ordered, _ = _ordered_axis(axis)
    return float(ordered[0]), float(ordered[-1])


def _cartesian_degrees(mode: int) -> tuple[int, int]:
    # Each total-degree group starts at a triangular number (zero-based).
    offset = mode - 1
    total_degree = (isqrt(8 * offset + 1) - 1) // 2
    y_degree = offset - total_degree * (total_degree + 1) // 2
    return total_degree - y_degree, y_degree



def _circular_modes(
    x: np.ndarray, y: np.ndarray, modes: list[int], radius: float | None,
) -> tuple[np.ndarray, dict[str, object]]:
    x_min, x_max = _axis_bounds(x, "x")
    y_min, y_max = _axis_bounds(y, "y")
    half_x = (x_max - x_min) / 2
    half_y = (y_max - y_min) / 2
    radius = min(half_x, half_y) if radius is None else float(radius)
    if not np.isfinite(radius) or radius <= 0:
        raise ValueError("radius must be finite and positive")

    dx = ((x - x_min) - half_x)[None, :]
    dy = ((y - y_min) - half_y)[:, None]
    distance = np.hypot(dx, dy)
    # Allow rounding at the pupil boundary, keeping rho in the unit disk.
    inside = distance <= radius + 8 * np.finfo(float).eps * radius
    rho = np.minimum(distance[inside] / radius, 1)
    theta = np.arctan2(dy, dx)[inside]

    nm_pairs = [noll_to_zern(mode) for mode in modes]
    values = np.full((len(modes), y.size, x.size), np.nan)
    for mode_values, (n, m) in zip(values, nm_pairs):
        mode_values[inside] = _eval_zernike(n, m, rho, theta)

    meta = {
        "indexing": "noll",
        "nm_pairs": nm_pairs,
        "normalization": "unit_rms",
        "center": (x_min + half_x, y_min + half_y),
        "radius": radius,
    }
    return values, meta


def _eval_zernike(n: int, m: int, rho: np.ndarray, theta: np.ndarray) -> np.ndarray:
    """Evaluate a real Zernike mode with Noll normalization and angular signs."""
    order = abs(m)
    # R_n^order(rho) = rho**order * P_k^(0, order)(2*rho**2 - 1).
    radial = rho**order * eval_jacobi((n - order) // 2, 0, order, 2 * rho**2 - 1)
    if m == 0:
        return np.sqrt(n + 1) * radial
    angular = np.cos(m * theta) if m > 0 else np.sin(order * theta)
    return np.sqrt(2 * (n + 1)) * radial * angular

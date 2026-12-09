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

"""Least-squares fits of polynomial surface modes."""

from collections.abc import Mapping, Sequence

import numpy as np

from ..io import _real_array
from .polynomial import _evaluate_modes


def fit_polynomial(
    surface: Mapping[str, np.ndarray | Mapping[str, object] | None],
    *,
    basis: str,
    modes: int | Sequence[int],
    radius: float | None = None,
) -> dict[str, np.ndarray | dict[str, object]]:
    """Fit the selected polynomial modes jointly to finite surface heights.

    Parameters
    ----------
    surface : mapping
        Axes `x` and `y`, a real height array `z` of shape (len(y), len(x)),
        and optional `meta` to carry into the fit.
    basis : str
        Polynomial family. "legendre", "chebyshev", or "zernike_circular".
    modes : int or sequence of int
        A positive integer selects modes 1 through that integer. A sequence
        selects only the listed modes, in order. Circular Zernike uses Noll indices.
    radius : float, optional
        Circular Zernike pupil radius in the units of x and y. Defaults to half
        the shorter axis span. The pupil is centered at the grid midpoint.

    Returns
    -------
    dict
        The original axes and the fitted `z`, the sum of the selected modes
        scaled by their least-squares coefficients. Heights excluded from
        the fit are NaN in the result. Metadata records the basis, ordered
        mode numbers, degree or (n, m) pairs, and coefficients in input height units.

    Raises
    ------
    ValueError
        If the selected modes cannot be independently fitted from the data.
    """
    x, y, values, mode_meta = _evaluate_modes(
        surface["x"], surface["y"], basis=basis, modes=modes, radius=radius,
    )
    z = _real_array(surface["z"])
    if z.shape != values.shape[1:]:
        raise ValueError("expected a height array of shape (len(y), len(x))")

    # All evaluated modes share the same aperture.
    valid = np.isfinite(z) & np.isfinite(values[0])
    if np.count_nonzero(valid) < values.shape[0]:
        raise ValueError("too few finite heights in the aperture for the selected polynomial modes")

    design = values[:, valid].T
    coefficients, _, rank, _ = np.linalg.lstsq(design, z[valid], rcond=None)
    if rank < values.shape[0]:
        raise ValueError("selected polynomial modes are rank deficient on the finite heights")

    fitted = np.full(z.shape, np.nan)
    fitted[valid] = design @ coefficients
    meta = {
        **(surface.get("meta") or {}),
        **mode_meta,
        "coefficients": coefficients,
    }
    return {"x": x, "y": y, "z": fitted, "meta": meta}

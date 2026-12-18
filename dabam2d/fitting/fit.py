# SPDX-License-Identifier: CECILL-2.1
# Copyright (c) 2026 ESRF - the European Synchrotron

"""Least-squares fits of polynomial surface modes."""

from collections.abc import Mapping, Sequence

import numpy as np

from dabam2d.io import _real_array
from dabam2d.fitting.polynomial import _evaluate_modes


def fit_polynomial(
    surface: Mapping[str, np.ndarray | Mapping[str, object] | None],
    *,
    basis: str,
    modes: int | Sequence[int],
    radius: float | None = None,
) -> dict[str, np.ndarray | dict[str, object]]:
    """Fit polynomial modes jointly to the finite heights of a surface.

    Parameters
    ----------
    surface : mapping
        Axes x and y, heights z[y, x], and optional meta.
    basis : {"legendre", "chebyshev", "zernike_circular"}
        Polynomial family.
    modes : int or sequence of int
        Select the first modes or an ordered list of mode numbers. Circular
        Zernike uses Noll indices.
    radius : float, optional
        Radius of the centred circular Zernike pupil, in axis units. Defaults
        to half the shorter span.

    Returns
    -------
    dict
        Original axes, fitted heights with NaN where samples were excluded, and
        metadata with the basis, mode numbers, degree or (n, m) pairs, and
        coefficients in input height units.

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

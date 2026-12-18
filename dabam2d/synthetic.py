# SPDX-License-Identifier: CECILL-2.1
# Copyright (c) 2026 ESRF - the European Synchrotron

"""Synthetic metrology profiles."""

from collections.abc import Sequence

import numpy as np
from scipy import fft

from dabam2d.fitting import polynomial_modes
from dabam2d.fitting.polynomial import _mode_numbers
from dabam2d.io import _real_array

__all__ = ["fractal_surface", "polynomial_surface"]


def polynomial_surface(
    x: np.ndarray,
    y: np.ndarray,
    *,
    basis: str,
    modes: int | Sequence[int],
    rms: float | None = None,
    coefficients: Sequence[float] | np.ndarray | None = None,
    radius: float | None = None,
    seed: int | None = None,
) -> dict[str, np.ndarray | dict[str, object]]:
    """Generate a polynomial surface from coefficients or a target RMS.

    Parameters
    ----------
    x, y : array_like
        One-dimensional coordinate axes.
    basis : {"legendre", "chebyshev", "zernike_circular"}
        Polynomial family.
    modes : int or sequence of int
        Select the first modes or an ordered list of mode numbers, as in
        polynomial_modes.
    rms : float, optional
        Target population standard deviation in metres. Supply either rms or
        coefficients.
    coefficients : array_like, optional
        One real coefficient per selected mode.
    radius : float, optional
        Circular Zernike pupil radius in the units of the axes. Defaults to
        half the shorter span.
    seed : int, optional
        Seed for the Gaussian coefficient draws. The piston coefficient is set
        to zero.

    Returns
    -------
    dict
        Generated surface and polynomial mode metadata.
    """
    if (rms is None) == (coefficients is None):
        raise ValueError("provide exactly one of rms or coefficients")
    if coefficients is not None:
        return polynomial_modes(x, y, basis=basis, modes=modes, coefficients=coefficients, radius=radius)

    target = _real_array(rms)
    if target.ndim != 0 or not np.isfinite(target) or target < 0:
        raise ValueError("rms must be a finite nonnegative scalar")

    numbers = _mode_numbers(modes)
    weights = np.random.default_rng(seed).standard_normal(len(numbers))
    if 1 in numbers:
        weights[numbers.index(1)] = 0.0
    profile = polynomial_modes(x, y, basis=basis, modes=numbers, coefficients=weights, radius=radius)

    # Scale both arrays together so the recorded coefficients reproduce the map.
    heights = profile["z"]
    valid = heights[np.isfinite(heights)]
    if not valid.size:
        raise ValueError("no finite heights in the aperture")
    scale = 0.0
    if target > 0:
        if np.ptp(valid) == 0:
            raise ValueError("positive rms requires a varying surface on the sampled aperture")
        scale = float(target) / np.std(valid)
    heights *= scale
    profile["meta"]["coefficients"] *= scale
    return profile


def fractal_surface(
    size_x: float,
    size_y: float,
    pixel_size: float,
    *,
    rms: float,
    psd_slope: float,
    rolloff: float = 0.0,
    seed: int | None = None,
) -> dict[str, np.ndarray | dict[str, object]]:
    """Generate a periodic surface with a radial power-law PSD.

    Parameters
    ----------
    size_x, size_y : float
        Coordinate spans in metres, rounded to the nearest whole pixel
        interval.
    pixel_size : float
        Common sampling pitch in metres.
    rms : float
        Target RMS height in metres.
    psd_slope : float
        Signed exponent of the radial 2D PSD.
    rolloff : float, optional
        Frequency in cycles/m below which the spectrum is flat. Zero disables
        roll-off.
    seed : int, optional
        Seed for the random phases.

    Returns
    -------
    dict
        Centred axes, heights on the requested grid, and the synthesis settings
        in meta.
    """
    for name, value in (
        ("size_x", size_x), ("size_y", size_y), ("pixel_size", pixel_size),
        ("rms", rms), ("psd_slope", psd_slope), ("rolloff", rolloff),
    ):
        if _real_array(value).ndim != 0 or not np.isfinite(value):
            raise ValueError(f"{name} must be a finite real scalar")
    if pixel_size <= 0 or min(size_x, size_y) < pixel_size:
        raise ValueError("pixel_size must be positive and each span must cover at least one pixel interval")
    if rms < 0:
        raise ValueError("rms must be nonnegative")
    if not 0 <= rolloff < 0.5 / pixel_size:
        raise ValueError("rolloff must be nonnegative and below the Nyquist frequency")

    nx = round(float(size_x / pixel_size)) + 1
    ny = round(float(size_y / pixel_size)) + 1
    x = (np.arange(nx) - (nx - 1) / 2) * pixel_size
    y = (np.arange(ny) - (ny - 1) / 2) * pixel_size
    # Real white noise supplies uniform random phases with Hermitian symmetry.
    rng = np.random.default_rng(seed)
    spectrum = fft.rfft2(rng.standard_normal((ny, nx)))
    magnitude = np.abs(spectrum)
    np.divide(spectrum, magnitude, out=spectrum, where=magnitude > 0)
    del magnitude

    fx = fft.rfftfreq(nx, pixel_size)
    fy = fft.fftfreq(ny, pixel_size)
    amplitude = np.hypot(fy[:, None], fx[None, :])
    # Reference the power law to the first nonzero bin or the plateau.
    floor = max(rolloff, min(fx[1], abs(fy[1])))
    np.maximum(amplitude, floor, out=amplitude)
    amplitude /= floor if psd_slope <= 0 else amplitude.max()
    amplitude **= psd_slope / 2
    spectrum *= amplitude
    spectrum[0, 0] = 0
    del amplitude

    z = fft.irfft2(spectrum, s=(ny, nx), overwrite_x=True)
    del spectrum
    z -= z.mean()
    spread = z.std()
    if not np.isfinite(spread) or spread == 0:
        raise ValueError("the sampled spectrum has no finite variation on the requested grid")
    z *= rms / spread
    meta = {"psd_slope": psd_slope, "rolloff": rolloff, "rms": rms, "seed": seed}
    return {"x": x, "y": y, "z": z, "meta": meta}

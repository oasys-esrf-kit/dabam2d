# SPDX-License-Identifier: CECILL-2.1
# Copyright (c) 2026 ESRF - the European Synchrotron

"""Fits of isotropic surface power spectral densities."""

from collections.abc import Mapping

import numpy as np
from scipy.optimize import minimize_scalar

from dabam2d.io import _real_array
from dabam2d.spectral import psd_radial

__all__ = ["fit_fractal_surface"]


def fit_fractal_surface(
    surface: Mapping[str, object],
    *,
    frequency_range: tuple[float, float] | None = None,
) -> dict[str, float | tuple[float, float] | None]:
    """Estimate fractal synthesis parameters from a measured height map.

    Parameters
    ----------
    surface : mapping
        Regular axes x and y and finite heights z[y, x], all in metres.
        Use a roughness residual if nominal form is present.
    frequency_range : tuple of float, optional
        Inclusive lower and upper fit bounds in cycles/m. By default, use
        the fully sampled radial band, starting at the coarser of the two
        fundamental frequencies. User bounds can narrow this band.

    Returns
    -------
    dict
        ``rms`` is the full-map height standard deviation in metres.
        ``psd_slope`` is the signed exponent of the azimuthally averaged 2D
        PSD. ``rolloff`` is in cycles/m, or None if the break is unresolved.
        In that case the slope describes a single power law over the fit band.
        ``frequency_range`` gives the first and last fitted radial samples.
        ``band_rms`` is the RMS in the radial annuli covered by those samples,
        in metres. ``log_psd_rmse`` measures the fit error in natural-log PSD.

    Raises
    ------
    ValueError
        If the input or frequency bounds are invalid, the height map is
        constant, or the band contains fewer than three positive PSD samples.

    Notes
    -----
    The fit compares a power law with a continuous flat plateau joined to a
    power law, weighting the radial samples by their log-frequency spacing.
    A resolved break needs at least three radial samples and a factor of two
    in frequency on each side, as well as a clear improvement in fit error.
    """
    if frequency_range is not None:
        bounds = _real_array(frequency_range)
        if (
            bounds.shape != (2,)
            or not np.isfinite(bounds).all()
            or not 0 <= bounds[0] < bounds[1]
        ):
            raise ValueError("frequency_range must contain two finite increasing, nonnegative bounds")

    spectrum = psd_radial(surface)
    heights = _real_array(surface["z"])
    if np.ptp(heights) == 0:
        raise ValueError("fractal fitting requires a varying height map")
    frequency = spectrum["frequency"]
    power = spectrum["psd"]
    x, y = (_real_array(surface[key]) for key in ("x", "y"))
    # Finer radial samples can be interpolated even when one axis does not
    # resolve those frequencies. Use the coarser FFT spacing as the floor.
    resolution = max((axis.size - 1) / (axis.size * abs(axis[-1] - axis[0])) for axis in (x, y))
    valid = (frequency >= resolution) & np.isfinite(power) & (power > 0)
    if frequency_range is not None:
        valid &= (frequency >= bounds[0]) & (frequency <= bounds[1])
    indices = np.flatnonzero(valid)
    if indices.size < 3:
        raise ValueError("fractal fitting requires at least three positive radial PSD samples in the fit band")

    fitted_frequency = frequency[indices]
    slope, rolloff, error = _fit_radial_psd(fitted_frequency, power[indices], resolution)
    first, last = indices[0], indices[-1]
    cumulative = spectrum["cumulative_rms"]
    band_variance = cumulative[last] ** 2 - cumulative[first - 1] ** 2
    return {
        "rms": float(heights.std()),
        "psd_slope": slope,
        "rolloff": rolloff,
        "frequency_range": (float(frequency[first]), float(frequency[last])),
        "band_rms": float(np.sqrt(band_variance)),
        "log_psd_rmse": error,
    }


def _fit_radial_psd(frequency, power, resolution):
    log_frequency = np.log(frequency / frequency[0])
    log_power = np.log(power)
    # Trapezoidal weights give equal influence to equal log-frequency spans.
    weights = np.gradient(log_frequency)
    weights[[0, -1]] *= 0.5
    weights /= weights.sum()
    centered_power = log_power - weights @ log_power

    def fit_line(log_model_frequency):
        centered_frequency = log_model_frequency - weights @ log_model_frequency
        slope = (weights @ (centered_frequency * centered_power)) / (weights @ centered_frequency**2)
        residual = centered_power - slope * centered_frequency
        return slope, weights @ residual**2

    slope, error = fit_line(log_frequency)
    rolloff = None
    lower = max(log_frequency[2], np.log(2))
    upper = min(log_frequency[-3], log_frequency[-1] - np.log(2))
    if lower < upper and error > 0:
        def loss(knee):
            return fit_line(np.maximum(log_frequency, knee))[1]

        # Search beyond the acceptance band so a break close to its edge
        # cannot be mistaken for a better-resolved break inside the band.
        candidates = np.linspace(log_frequency[0], log_frequency[-2], 48)
        best = int(np.argmin([loss(knee) for knee in candidates]))
        knee = candidates[best]
        left, right = max(0, best - 1), min(best + 1, candidates.size - 1)
        refined = minimize_scalar(loss, method="bounded", bounds=(candidates[left], candidates[right]))
        if refined.success and refined.fun < loss(knee):
            knee = refined.x
        knee_slope, knee_error = fit_line(np.maximum(log_frequency, knee))

        # Use the coarser FFT spacing to avoid counting interpolated rings as
        # independent observations in this model comparison.
        count = min(frequency.size, 1 + (frequency[-1] - frequency[0]) / resolution)
        # Require an approximate BIC improvement of six for the added break.
        if lower < knee < upper and knee_error < error * np.exp(-(np.log(count) + 6) / count):
            slope, error = knee_slope, knee_error
            rolloff = float(frequency[0] * np.exp(knee))

    return float(slope), rolloff, float(np.sqrt(error))

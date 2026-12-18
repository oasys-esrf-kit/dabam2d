# SPDX-License-Identifier: CECILL-2.1
# Copyright (c) 2026 ESRF - the European Synchrotron

"""Spatial power spectral densities of sampled height profiles and surfaces."""

from collections.abc import Mapping

import numpy as np
from scipy.interpolate import RegularGridInterpolator

from dabam2d.io import _order_surface, _ordered_axis, _real_array
from dabam2d.processing import _regular_pitch

__all__ = ["psd_1d", "psd_2d", "psd_radial"]


def _prepare_heights(heights: np.ndarray, remove_mean: bool) -> np.ndarray:
    if not np.isfinite(heights).all():
        raise ValueError("PSD requires finite heights; crop or fill missing samples first")
    return heights - heights.mean() if remove_mean else heights


def psd_1d(
    profile: Mapping[str, object], *, remove_mean: bool = True
) -> dict[str, np.ndarray | dict[str, str]]:
    """Calculate the one-sided height PSD of a cut.

    Parameters
    ----------
    profile : mapping
        Regular coordinate axis and corresponding finite profile heights, both
        in metres.
    remove_mean : bool, optional
        Subtract the mean height before transforming. Enabled by default.

    Returns
    -------
    dict
        Frequency in cycles/m, psd in cubic metres, cumulative_rms in metres
        excluding DC, and a meta.psd_kind tag for plotting.

    Notes
    -----
    DC and an even-length Nyquist bin are counted once. Summing the PSD times
    the bin spacing gives the mean-square height after optional mean removal.
    """
    axis = _real_array(profile["axis"])
    heights = _real_array(profile["profile"])
    if axis.ndim != 1 or heights.shape != axis.shape:
        raise ValueError("expected a 1D axis and profile with matching lengths")
    axis, reverse = _ordered_axis(axis)
    if reverse:
        heights = heights[::-1]
    dx = _regular_pitch(axis, "axis")
    heights = _prepare_heights(heights, remove_mean)

    n = heights.size
    frequency = np.fft.rfftfreq(n, dx)
    psd = (dx / n) * np.abs(np.fft.rfft(heights)) ** 2
    # Fold in negative frequencies, excluding DC and any unpaired Nyquist bin.
    psd[1:(n + 1) // 2] *= 2
    cumulative_rms = np.zeros_like(psd)
    cumulative_rms[1:] = np.sqrt(np.cumsum(psd[1:]) / (n * dx))
    return {
        "frequency": frequency,
        "psd": psd,
        "cumulative_rms": cumulative_rms,
        "meta": {"psd_kind": "1d"},
    }


def psd_2d(
    surface: Mapping[str, object], *, remove_mean: bool = True
) -> dict[str, np.ndarray | dict[str, str]]:
    """Calculate the two-sided height PSD of a surface.

    Parameters
    ----------
    surface : mapping
        Regular axes x and y and finite heights z[y, x], all in metres.
    remove_mean : bool, optional
        Subtract the mean height before transforming. Enabled by default.

    Returns
    -------
    dict
        Increasing frequency_x and frequency_y axes in cycles/m, psd in metres
        to the fourth power indexed by Y then X frequency, and a meta.psd_kind
        tag.

    Notes
    -----
    Summing the PSD times the frequency-bin area gives the mean-square height
    after optional mean removal.
    """
    x, y, z = _order_surface(*(_real_array(surface[key]) for key in ("x", "y", "z")))
    dx = _regular_pitch(x, "x")
    dy = _regular_pitch(y, "y")
    z = _prepare_heights(z, remove_mean)

    frequency_x = np.fft.fftshift(np.fft.fftfreq(x.size, dx))
    frequency_y = np.fft.fftshift(np.fft.fftfreq(y.size, dy))
    power = (dx * dy / z.size) * np.abs(np.fft.fft2(z)) ** 2
    return {
        "frequency_x": frequency_x,
        "frequency_y": frequency_y,
        "psd": np.fft.fftshift(power),
        "meta": {"psd_kind": "2d"},
    }


def psd_radial(
    surface: Mapping[str, object], *, remove_mean: bool = True
) -> dict[str, np.ndarray | dict[str, str]]:
    """Calculate the azimuthal mean of the two-dimensional height PSD.

    Parameters
    ----------
    surface : mapping
        Regular axes x and y and finite heights z[y, x], all in metres.
    remove_mean : bool, optional
        Subtract the mean height before transforming. Enabled by default.

    Returns
    -------
    dict
        Radial frequency in cycles/m, azimuthal psd in metres to the fourth
        power, cumulative_rms in metres, and a meta.psd_kind tag.

    Notes
    -----
    Rings are interpolated up to the largest fully sampled radius. If no
    positive radius fits, only DC is returned. Cumulative RMS sums 2D bin power
    inside each radius, excluding DC.
    """
    spectrum = psd_2d(surface, remove_mean=remove_mean)
    fx, fy = spectrum["frequency_x"], spectrum["frequency_y"]
    r_max = min(-fx[0], fx[-1], -fy[0], fy[-1])
    dfx, dfy = fx[1] - fx[0], fy[1] - fy[0]
    pitch = min(dfx, dfy)
    frequency = np.linspace(0, r_max, int(np.ceil(r_max / pitch)) + 1)

    theta = np.linspace(0, 2 * np.pi, 720, endpoint=False)
    sample_x = frequency[:, None] * np.cos(theta)
    sample_y = frequency[:, None] * np.sin(theta)
    interpolate = RegularGridInterpolator((fy, fx), spectrum["psd"])
    psd = interpolate((sample_y, sample_x)).mean(axis=1)

    bin_radii = np.hypot(fx[None, :], fy[:, None])
    # Each bin first contributes at the smallest sampled radius that contains it.
    rings = np.searchsorted(frequency, bin_radii)
    ring_power = np.bincount(
        rings.ravel(), weights=spectrum["psd"].ravel(), minlength=frequency.size + 1,
    )
    # The first bucket is DC and the last is beyond the sampled circle.
    ring_power[0] = 0
    cumulative_rms = np.sqrt(np.cumsum(ring_power[:-1]) * dfx * dfy)
    return {
        "frequency": frequency,
        "psd": psd,
        "cumulative_rms": cumulative_rms,
        "meta": {"psd_kind": "radial"},
    }

# SPDX-License-Identifier: CECILL-2.1
# Copyright (c) 2026 ESRF - the European Synchrotron

"""Spatial power spectral densities of sampled height profiles and surfaces."""

from collections.abc import Mapping

import numpy as np
from scipy.interpolate import RegularGridInterpolator

from .io import _order_surface, _ordered_axis, _real_array

__all__ = ["psd_1d", "psd_2d", "psd_radial"]


def _regular_pitch(axis: np.ndarray, name: str) -> float:
    if axis.size < 2:
        raise ValueError(f"{name} must have at least two samples")
    pitch = (axis[-1] - axis[0]) / (axis.size - 1)
    # Native HDF5 coordinates can be rounded to float32.
    if not np.allclose(np.diff(axis), pitch, rtol=1e-4, atol=0):
        raise ValueError(f"{name} must be regularly spaced")
    return pitch


def _prepare_heights(heights: np.ndarray, remove_mean: bool) -> np.ndarray:
    if not np.isfinite(heights).all():
        raise ValueError("PSD requires finite heights; crop or fill missing samples first")
    return heights - heights.mean() if remove_mean else heights


def psd_1d(
    profile: Mapping[str, object], *, remove_mean: bool = True
) -> dict[str, np.ndarray | dict[str, str]]:
    """Return a one-sided height PSD from a slice dictionary.

    The input has a regular coordinate `axis` and corresponding `profile`
    heights, both in metres. The output contains `frequency` in cycles/m
    and `psd` in m³. DC and the even-length Nyquist bin are counted once.
    Summing the PSD times the frequency spacing gives the mean-square
    height after optional mean removal (enabled by default).
    The result includes `cumulative_rms` in metres at each frequency,
    summing one-sided bin power from low to high and excluding DC.
    The result includes a `meta.psd_kind` tag for plotting.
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
    """Return the two-sided height PSD of a DABAM2D surface.

    The input has regular axes `x` and `y` and heights `z[y, x]` in metres.
    The output contains increasing axes `frequency_x` and `frequency_y`
    in cycles/m and `psd` in m⁴, indexed by y frequency then x frequency.
    Summing the PSD times the frequency-bin area gives the mean-square
    height after optional mean removal (enabled by default).
    The result includes a `meta.psd_kind` tag for plotting.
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
    """Return the azimuthal mean of the 2D PSD as a frequency curve.

    Frequencies are radial distances from DC in cycles/m. The PSD retains
    its areal units (m⁴). Sample linearly interpolated values on rings
    inside the frequency grid, ending at the largest fully covered ring.
    If no positive radius fits, return just the DC sample.
    The result includes `cumulative_rms` in metres, from 2D FFT bins
    with centre frequencies within each radius, excluding DC. Bins
    beyond the final radius do not contribute. The result includes a
    `meta.psd_kind` tag for plotting.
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

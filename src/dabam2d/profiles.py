# SPDX-License-Identifier: CECILL-2.1
# Copyright (c) 2026 ESRF - the European Synchrotron

"""Operations on two-dimensional metrology height profiles."""

from collections.abc import Iterable, Mapping
from typing import Literal

import numpy as np

from .io import _order_surface, _real_array

__all__ = ["sum_profiles"]


def sum_profiles(
    profiles: Iterable[Mapping[str, object]],
    *,
    domain: Literal["union", "intersection"],
) -> dict[str, np.ndarray | dict]:
    """Sum registered height maps and return x, y, z[y, x], and empty meta.

    Input coordinates and heights must use common units. Each output axis
    retains a shared input axis when possible. Otherwise it uses the finest
    input pitch, anchored at that input's first sample. For an unevenly
    spaced axis, its smallest interval defines its pitch. Equal pitches
    favor the lower origin.

    Union rounds the bounds outward to grid points and uses zero outside
    each input footprint. Intersection rounds inward and raises ValueError
    when there is no common grid point. Within each footprint, resampling
    is linear along each axis and preserves missing heights as NaN.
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

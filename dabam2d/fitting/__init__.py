# SPDX-License-Identifier: CECILL-2.1
# Copyright (c) 2026 ESRF - the European Synchrotron

"""Surface fitting and profile tools."""

from dabam2d.fitting.fit import fit_polynomial
from dabam2d.fitting.polynomial import polynomial_modes
from dabam2d.fitting.profiles import projection_mean, radial_mean
from dabam2d.fitting.psd import fit_fractal_surface

__all__ = [
    "fit_fractal_surface",
    "fit_polynomial",
    "polynomial_modes",
    "projection_mean",
    "radial_mean",
]

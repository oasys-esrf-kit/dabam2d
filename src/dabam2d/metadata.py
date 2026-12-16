# SPDX-License-Identifier: CECILL-2.1
# Copyright (c) 2026 ESRF - the European Synchrotron

"""Contributor metadata for DABAM2D profiles."""

from dataclasses import dataclass
from datetime import date
from math import isfinite
from numbers import Real
import re

__all__ = ["DabamMetadata", "OPTICS", "SURFACE_SHAPES"]

OPTICS = ("mirror", "lens", "CRL", "grating", "free-form")
SURFACE_SHAPES = (
    "plane", "sphere", "ellipsoid", "hyperboloid", "paraboloid", "toroid",
    "conic", "free-form", "unknown",
)


@dataclass(frozen=True, slots=True)
class DabamMetadata:
    """Contributor-supplied facts for one profile.

    OPTIC identifies the optic type. SURFACE_SHAPE describes the nominal
    shape. RM and RS are nominal meridional and sagittal radii in metres
    (vertical and horizontal in the bounce-up reference geometry). THICK
    is the substrate thickness for mirrors or web thickness for lenses,
    in metres. Dates retain the supplied precision: YYYY, YYYY-MM, or
    YYYY-MM-DD. Use None for unavailable optional values.
    """

    OPTIC: str
    SURFACE_SHAPE: str = "unknown"
    FABRICATION_DATE: str | None = None
    RM: float | None = None
    RS: float | None = None
    THICK: float | None = None
    SUBSTRATE: str | None = None
    COATING: str | None = None
    FACILITY: str | None = None
    INSTRUMENT: str | None = None
    POLISHING: str | None = None
    SCAN_DATE: str | None = None
    USER_REFERENCE: str | None = None
    USER_ADDED_BY: str | None = None

    def __post_init__(self):
        if self.OPTIC not in OPTICS:
            raise ValueError(f"OPTIC must be one of {', '.join(OPTICS)}")
        if self.SURFACE_SHAPE not in SURFACE_SHAPES:
            raise ValueError(f"SURFACE_SHAPE must be one of {', '.join(SURFACE_SHAPES)}")

        for name in ("RM", "RS", "THICK"):
            value = getattr(self, name)
            if value is None:
                continue
            if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value):
                raise ValueError(f"{name} must be a finite number in metres")
            object.__setattr__(self, name, float(value))

        for name in ("FABRICATION_DATE", "SCAN_DATE"):
            value = getattr(self, name)
            if value is not None:
                _validate_date(value, name)

        for name in (
            "SUBSTRATE", "COATING", "FACILITY", "INSTRUMENT", "POLISHING",
            "USER_REFERENCE", "USER_ADDED_BY",
        ):
            value = getattr(self, name)
            if value is not None and (not isinstance(value, str) or "\0" in value):
                raise ValueError(f"{name} must be text without embedded null characters")


def _validate_date(value: str, name: str) -> None:
    message = f"{name} must be a valid date in YYYY, YYYY-MM, or YYYY-MM-DD format"
    if not isinstance(value, str) or not re.fullmatch(r"[0-9]{4}(?:-[0-9]{2}(?:-[0-9]{2})?)?", value):
        raise ValueError(message)
    year, month, day = (value.split("-") + ["01", "01"])[:3]
    try:
        date(int(year), int(month), int(day))
    except ValueError as error:
        raise ValueError(message) from error

# SPDX-License-Identifier: CECILL-2.1
# Copyright (c) 2026 ESRF - the European Synchrotron

"""Contributor metadata for DABAM2D profiles."""

from dataclasses import dataclass, fields
from datetime import date
from math import isfinite
from numbers import Real
import re

__all__ = ["DabamMetadata", "OPTICS", "SURFACE_SHAPES", "DATA_ORIGINS"]

#: Accepted optic types.
OPTICS = ("mirror", "lens", "CRL", "grating", "free-form", "unknown")
#: Accepted origins for measured and synthetic data.
DATA_ORIGINS = ("experimental", "synthetic", "hybrid")
#: Accepted nominal surface shapes.
SURFACE_SHAPES = (
    "plane", "sphere", "ellipsoid", "hyperboloid", "paraboloid", "toroid",
    "conic", "free-form", "unknown",
)


@dataclass(frozen=True, slots=True)
class DabamMetadata:
    """Store contributor metadata for one height map.

    Attributes
    ----------
    OPTIC : str or None
        Optic type. Defaults to "unknown".
    SURFACE_SHAPE : str or None
        Nominal surface shape. Defaults to "unknown".
    FABRICATION_DATE : str or None
        Fabrication date.
    RM, RS : float or None
        Nominal meridional and sagittal radii in metres, vertical and
        horizontal in the bounce-up geometry.
    THICK : float or None
        Mirror substrate or lens web thickness in metres.
    SUBSTRATE : str or None
        Substrate material.
    COATING : str or None
        Coating material or description.
    FACILITY : str or None
        Facility associated with the measurement.
    INSTRUMENT : str or None
        Measurement instrument.
    POLISHING : str or None
        Polishing method or description.
    SCAN_DATE : str or None
        Date of the measurement.
    USER_REFERENCE : str or None
        Reference supplied by the contributor.
    USER_ADDED_BY : str or None
        Contributor who added the record.
    DATA_ORIGIN : str or None
        Experimental, synthetic or hybrid origin of the map.

    Notes
    -----
    Use None for unavailable values. Dates retain the supplied precision: YYYY,
    YYYY-MM or YYYY-MM-DD.
    """

    OPTIC: str | None = "unknown"
    SURFACE_SHAPE: str | None = "unknown"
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
    DATA_ORIGIN: str | None = None

    def __post_init__(self):
        for name, choices in (("OPTIC", OPTICS), ("SURFACE_SHAPE", SURFACE_SHAPES),
                              ("DATA_ORIGIN", DATA_ORIGINS)):
            value = getattr(self, name)
            if value is not None and value not in choices:
                raise ValueError(f"{name} must be one of {', '.join(choices)}")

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

    def is_empty(self) -> bool:
        """Check whether the record contains contributor information.

        Returns
        -------
        bool
            True if only missing fields, blank text or unknown optic and shape
            classifications remain.
        """
        for field in fields(self):
            value = getattr(self, field.name)
            if field.name in ("OPTIC", "SURFACE_SHAPE") and value == "unknown":
                continue
            if value is not None and (not isinstance(value, str) or value.strip()):
                return False
        return True


def _validate_date(value: str, name: str) -> None:
    message = f"{name} must be a valid date in YYYY, YYYY-MM, or YYYY-MM-DD format"
    if not isinstance(value, str) or not re.fullmatch(r"[0-9]{4}(?:-[0-9]{2}(?:-[0-9]{2})?)?", value):
        raise ValueError(message)
    year, month, day = (value.split("-") + ["01", "01"])[:3]
    try:
        date(int(year), int(month), int(day))
    except ValueError as error:
        raise ValueError(message) from error

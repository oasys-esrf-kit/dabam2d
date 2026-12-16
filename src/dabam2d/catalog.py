# SPDX-License-Identifier: CECILL-2.1
# Copyright (c) 2026 ESRF - the European Synchrotron

"""Build, load, and search DABAM2D catalogs."""

import json
from collections.abc import Mapping
from dataclasses import asdict
from datetime import datetime, timezone
from io import BytesIO
from math import isfinite
from numbers import Real
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import quote, urljoin
from urllib.request import urlopen

import h5py
import numpy as np

from .io import read_height_profile
from .metadata import DabamMetadata
from .processing import surface_gradients

__all__ = ["build_catalog", "load_catalog", "filter_catalog", "load_profile"]

_SUMMARY_NAME = "dabam2d-summary.json"
_FLAT_RADIUS = 1e6
_SUBSTRATE_ALIASES = {
    "aluminium": "al", "aluminum": "al", "silicon": "si",
    "beryllium": "be", "germanium": "ge", "diamond": "c*", "su8": "su-8",
}

_Bounds = tuple[float | None, float | None]


def build_catalog(folder: str | Path) -> dict[str, str | int | list[str]]:
    """Write dabam2d-summary.json into folder and return the scan statistics.

    Scan visible files directly in folder, excluding the summary itself.
    Record unsupported files and surface maps without contributor metadata.
    A malformed DABAM2D profile raises an error and preserves the existing
    summary. Relative profile paths allow the same catalog to be served over
    HTTPS or used locally. The returned and saved build_date is an ISO 8601
    UTC timestamp with second precision.
    """
    folder = Path(folder)
    profiles = []
    unsupported = []
    missing_metadata = []

    for path in sorted(folder.iterdir()):
        if path.name.startswith(".") or path.name == _SUMMARY_NAME or not path.is_file():
            continue
        if not h5py.is_hdf5(path):
            unsupported.append(path.name)
            continue
        with h5py.File(path, "r") as file:
            is_surface = "surface_file" in file
        if not is_surface:
            unsupported.append(path.name)
            continue

        surface = read_height_profile(path, center=False)
        metadata = surface["dabam"]
        if metadata is None:
            missing_metadata.append(path.name)
            continue

        x, y, z = (surface[key] for key in ("x", "y", "z"))
        slopes = surface_gradients(surface) if min(x.size, y.size) >= 2 else {}
        profiles.append({
            "id": path.name,
            "path": path.name,
            **asdict(metadata),
            "WIDTH": float(x[-1] - x[0]),
            "LENGTH": float(y[-1] - y[0]),
            "FOCUS_DIR": _focus_direction(metadata.RM, metadata.RS),
            "HEIGHT": _statistics(z),
            "SLOPE_X": _statistics(slopes.get("dzdx")),
            "SLOPE_Y": _statistics(slopes.get("dzdy")),
        })

    statistics = {
        "build_date": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "scanned": len(profiles) + len(missing_metadata) + len(unsupported),
        "catalogued": len(profiles),
        "missing_metadata": len(missing_metadata),
        "unsupported": len(unsupported),
        "missing_metadata_files": missing_metadata,
        "unsupported_files": unsupported,
    }
    summary = json.dumps(
        {"profiles": profiles, "statistics": statistics},
        indent=2, ensure_ascii=False, allow_nan=False,
    )
    with NamedTemporaryFile(dir=folder, prefix=".dabam2d-", delete=False) as temporary:
        pending = Path(temporary.name)
    try:
        pending.write_text(summary + "\n", encoding="utf-8")
        pending.replace(folder / _SUMMARY_NAME)
    finally:
        pending.unlink(missing_ok=True)
    return statistics


def load_catalog(source: str | Path) -> dict[str, object]:
    """Load a summary from a local JSON file, database folder, or HTTPS URL.

    The HTTPS URL must point to the summary JSON. Profile paths in the
    returned records remain relative to the summary.
    """
    try:
        if isinstance(source, str) and source.startswith("https://"):
            with urlopen(source, timeout=30) as response:
                catalog = json.load(response)
        else:
            path = Path(source)
            if path.is_dir():
                path = path / _SUMMARY_NAME
            with path.open(encoding="utf-8") as stream:
                catalog = json.load(stream)
        if not isinstance(catalog, dict):
            raise ValueError("catalog must be a JSON object")
        _profiles(catalog)
    except ValueError as error:
        raise ValueError(f"{source}: {error}") from error
    return catalog


def load_profile(
    source: str | Path, entry: Mapping[str, object]
) -> dict[str, np.ndarray | DabamMetadata | None]:
    """Read one DABAM2D entry relative to the source passed to load_catalog.

    The profile must sit beside the summary and contain contributor metadata.
    Preserve the stored coordinate origin. HTTPS downloads stay in memory.
    """
    name = entry.get("path")
    if (not isinstance(name, str) or not name or name.startswith(".")
            or any(char in name for char in "/\\:\x00")):
        raise ValueError("entry path must be a filename beside the catalog summary")

    if isinstance(source, str) and source.startswith("https://"):
        url = urljoin(source, quote(name, safe=""))
        with urlopen(url, timeout=30) as response:
            buffer = BytesIO(response.read())
        with buffer:
            profile = read_height_profile(buffer, center=False)
    else:
        path = Path(source)
        folder = path if path.is_dir() else path.parent
        path = folder / name
        if path.resolve().parent != folder.resolve():
            raise ValueError("profile must reside inside the catalog folder")
        profile = read_height_profile(path, center=False)

    if profile["dabam"] is None:
        raise ValueError(f"{name}: missing DABAM2D contributor metadata")
    return profile


def filter_catalog(
    catalog: Mapping[str, object],
    *,
    optic: str | None = None,
    surface_shape: str | None = None,
    substrate: str | None = None,
    rm: _Bounds | None = None,
    rs: _Bounds | None = None,
    width: _Bounds | None = None,
    length: _Bounds | None = None,
    height_rms: _Bounds | None = None,
) -> list[dict[str, object]]:
    """Return matching entries in catalog order without opening profile files.

    Text matches whole values, ignoring case and surrounding whitespace.
    Common aliases match official substrate labels. Each numeric range
    is an inclusive (minimum, maximum) pair in metres, with None for an
    open end. Radii are signed and the flat marker is excluded from active
    radius ranges. Unknown values fail active filters. All active filters
    must match.
    """
    text_filters = {
        key: _text_key(value, key)
        for key, value in (("OPTIC", optic), ("SURFACE_SHAPE", surface_shape),
                           ("SUBSTRATE", substrate))
        if value is not None
    }
    bounds = {
        key: _validate_bounds(key, value)
        for key, value in (("RM", rm), ("RS", rs), ("WIDTH", width),
                           ("LENGTH", length), ("HEIGHT_RMS", height_rms))
        if value is not None and value != (None, None)
    }
    return [
        profile for profile in _profiles(catalog)
        if all(_text_key(profile.get(key), key) == value for key, value in text_filters.items())
        and all(_matches_bounds(profile, key, limits) for key, limits in bounds.items())
    ]


def _profiles(catalog: Mapping[str, object]) -> list[dict[str, object]]:
    profiles = catalog.get("profiles")
    if not isinstance(profiles, list) or not all(isinstance(item, dict) for item in profiles):
        raise ValueError("catalog must contain a 'profiles' list of records")
    return profiles


def _text_key(value: object, key: str) -> str | None:
    if not isinstance(value, str):
        return None
    label = value.strip().casefold()
    return _SUBSTRATE_ALIASES.get(label, label) if key == "SUBSTRATE" else label


def _validate_bounds(key: str, bounds: _Bounds) -> _Bounds:
    if not isinstance(bounds, tuple) or len(bounds) != 2:
        raise ValueError(f"{key} requires a (minimum, maximum) tuple")
    lower, upper = bounds
    for bound in bounds:
        if bound is None:
            continue
        if isinstance(bound, bool) or not isinstance(bound, Real) or not isfinite(bound):
            raise ValueError(f"{key} bounds must be finite numbers or None")
        if key not in ("RM", "RS") and bound < 0:
            raise ValueError(f"{key} bounds must be nonnegative")
    if lower is not None and upper is not None and lower > upper:
        raise ValueError(f"{key} minimum must be less than or equal to its maximum")
    return bounds


def _matches_bounds(profile: Mapping[str, object], key: str, bounds: _Bounds) -> bool:
    if key == "HEIGHT_RMS":
        height = profile.get("HEIGHT")
        value = height.get("RMS") if isinstance(height, Mapping) else None
    else:
        value = profile.get(key)
    if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value):
        return False
    if key in ("RM", "RS") and value == _FLAT_RADIUS:
        return False
    lower, upper = bounds
    return (lower is None or value >= lower) and (upper is None or value <= upper)


def _focus_direction(rm: float | None, rs: float | None) -> str | None:
    if rm is None or rs is None:
        return None
    if rm == _FLAT_RADIUS:
        return "none" if rs == _FLAT_RADIUS else "hor"
    return "ver" if rs == _FLAT_RADIUS else "both"


def _statistics(values: np.ndarray | None) -> dict[str, float] | None:
    if values is None:
        return None
    finite = values[np.isfinite(values)]
    if not finite.size:
        return None
    low, high = np.percentile(finite, [1, 99])
    return {
        "PV": float(np.ptp(finite)),
        "RMS": float(np.std(finite)),
        "PV99_1": float(high - low),
    }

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
from tempfile import TemporaryDirectory
from urllib.parse import quote, urljoin
from urllib.request import urlopen

import h5py
import numpy as np

from dabam2d.io import read_height_profile
from dabam2d.metadata import DabamMetadata
from dabam2d.processing import surface_gradients

__all__ = ["build_catalog", "load_catalog", "filter_catalog", "load_profile"]

_SUMMARY_NAME = "dabam2d-summary.json"
_FLAT_RADIUS = 1e6
_SUBSTRATE_ALIASES = {
    "aluminium": "al", "aluminum": "al", "silicon": "si",
    "beryllium": "be", "germanium": "ge", "diamond": "c*", "su8": "su-8",
}

_Bounds = tuple[float | None, float | None]


def build_catalog(folder: str | Path) -> dict[str, str | int | list[str]]:
    """Write a catalog summary to dabam2d-summary.json.

    Parameters
    ----------
    folder : str or pathlib.Path
        Directory scanned for visible files. The summary itself is excluded.

    Returns
    -------
    dict
        Scan counts, filenames for unsupported files and profiles without
        metadata, and the UTC build timestamp in ISO 8601 format.

    Notes
    -----
    The summary uses relative profile paths for local and HTTPS access. A
    malformed profile leaves the previous summary intact.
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
    with TemporaryDirectory(dir=folder, prefix=".dabam2d-") as directory:
        pending = Path(directory) / _SUMMARY_NAME
        pending.write_text(summary + "\n", encoding="utf-8")
        pending.replace(folder / _SUMMARY_NAME)
    return statistics


def load_catalog(source: str | Path) -> dict[str, object]:
    """Load a DABAM2D catalog summary.

    Parameters
    ----------
    source : str or pathlib.Path
        Local summary file, folder containing it, or HTTPS URL to the JSON
        file.

    Returns
    -------
    dict
        Catalog with profile records and relative paths.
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
    """Load the height map described by a catalog entry.

    Parameters
    ----------
    source : str or pathlib.Path
        The catalog source passed to load_catalog.
    entry : mapping
        Profile record whose path names a file beside the summary.

    Returns
    -------
    dict
        Height map with its stored coordinate origin and contributor metadata.

    Notes
    -----
    HTTPS downloads are read in memory.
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
    data_origin: str | None = None,
) -> list[dict[str, object]]:
    """Filter a catalog without opening its profile files.

    Parameters
    ----------
    catalog : mapping
        Summary returned by load_catalog.
    optic, surface_shape, substrate : str, optional
        Whole-value matches, ignoring case and surrounding whitespace.
        Substrate aliases are accepted.
    rm, rs : tuple of float or None, optional
        Inclusive bounds for the signed meridional and sagittal radii, in
        metres. Flat markers are excluded when a radius filter is active.
    width, length, height_rms : tuple of float or None, optional
        Inclusive bounds for the X span, Y span and RMS height, respectively,
        in metres.
    data_origin : str, optional
        Match experimental, hybrid or synthetic data, ignoring case and
        surrounding whitespace.

    Returns
    -------
    list of dict
        Entries that pass all active filters, in catalog order.

    Notes
    -----
    Use None for an open bound. Unknown values fail the corresponding active
    filter.
    """
    text_filters = {
        key: _text_key(value, key)
        for key, value in (("OPTIC", optic), ("SURFACE_SHAPE", surface_shape),
                           ("SUBSTRATE", substrate), ("DATA_ORIGIN", data_origin))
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

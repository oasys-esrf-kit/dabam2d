# SPDX-License-Identifier: CECILL-2.1
# Copyright (c) 2026 ESRF - the European Synchrotron

"""Build a searchable JSON summary of a local DABAM2D collection."""

import json
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile

import h5py
import numpy as np

from .io import read_height_profile
from .processing import surface_gradients

__all__ = ["build_catalog"]

_SUMMARY_NAME = "dabam2d-summary.json"
_FLAT_RADIUS = 1e6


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

# DABAM2D

[![PyPI](https://img.shields.io/pypi/v/dabam2d.svg)](https://pypi.org/project/dabam2d/)
[![License: CeCILL-2.1](https://img.shields.io/badge/license-CeCILL--2.1-blue.svg)](https://opensource.org/licenses/CECILL-2.1)
[![DOI](https://zenodo.org/badge/github/347921660.svg)](https://doi.org/10.5281/zenodo.25301495)

DABAM2D is a Python library for two-dimensional X-ray optics metrology. It reads, processes, and visualizes maps of mirrors, lenses, compound refractive lenses (CRLs), and other optical elements. It writes OASYS-compatible HDF5 files and builds searchable catalogs of measured profiles.

The official DABAM2D dataset is hosted separately on [Hugging Face](https://huggingface.co/datasets/oasys-esrf-kit/dabam2d).

You can visualize HDF5 profiles in your browser with PaNOSC’s myHDF5 viewer. [Open the mirror example in myHDF5](https://myhdf5.hdfgroup.org/view?url=https://huggingface.co/datasets/oasys-esrf-kit/dabam2d/resolve/main/catalog/mirror-example.h5)

## Installation

DABAM2D requires Python 3.10 or later. Install the latest release from PyPI.

```bash
python -m pip install dabam2d
```

For development, run the following command from the root of a local checkout.

```bash
python -m pip install -e .
```

## Read and write a profile

`read_height_profile()` reads OASYS/DABAM2D HDF5, Zygo MetroPro DAT, Zygo Mx DATX, Zygo XYZ Format, Wyko OPD, Bruker OPDx, SRW tabulated 2D surfaces, and comma-separated XYZ triplets. For uncalibrated text input, supply the coordinate and height scale factors needed to convert to metres.

```python
from dabam2d.io import read_height_profile, write_height_profile
from dabam2d.metadata import DabamMetadata

surface = read_height_profile("measurement.h5", center=False)
print(surface["z"].shape, surface["dabam"])

metadata = DabamMetadata(
    OPTIC="mirror",
    SURFACE_SHAPE="toroid",
    SUBSTRATE="Si",
)
write_height_profile("catalog/mirror.h5", surface, dabam=metadata)
```

Create the output folder before writing. The writer also accepts maps without contributor metadata by omitting the `dabam` argument.

Writing a profile replaces any existing file at that path by default. Pass `overwrite=False` to protect an existing file. Published profiles and catalog summaries use the process umask to set file permissions.

Each profile file stores `X`, `Y`, and `Z` in metres under `/surface_file`. The array follows the OASYS convention `Z[j, i]` at `(X[i], Y[j])`, and missing samples are represented by NaN. By default, the reader centres the coordinate axes. Pass `center=False` to preserve the stored origin.

The optional `/metadata` group stores contributor fields as scalar datasets that can be inspected in an HDF5 viewer. The reader returns those fields as a `DabamMetadata` record under the `dabam` key, or `None` if the group is absent. `RM` and `RS` are the nominal meridional and sagittal radii in metres. In the DABAM2D bounce-up reference geometry, `RM` is vertical and `RS` is horizontal.

For analysis, the library includes surface gradients and slicing, spatial filtering and profile blending, polynomial fitting, power spectral density calculations, and plotting. You can also generate synthetic surfaces from Legendre, Chebyshev or circular Zernike modes, or generate random roughness with a prescribed RMS height, power spectral density slope and roll-off frequency.

`dabam2d.fitting.fit_fractal_surface()` estimates RMS height and the power spectral density slope from a measured map, along with the roll-off frequency when the data resolve it.

## Build and search a catalog

Store the profile HDF5 files together in a folder. The catalog builder produces a single `dabam2d-summary.json` containing relative profile paths, searchable contributor fields, and values calculated from each map. These include the X/Y spans, focus direction where known, and PV, RMS about the mean, and P99 minus P1 for the heights and gradients.

```python
from pathlib import Path

from dabam2d.catalog import build_catalog, filter_catalog, load_catalog, load_profile

folder = Path("catalog")
counts = build_catalog(folder)
catalog = load_catalog(folder)
matches = filter_catalog(catalog, optic="mirror", width=(0.05, None))

for entry in matches:
    print(entry["path"], entry["WIDTH"], entry["HEIGHT"])
    profile = load_profile(folder, entry)
```

For an existing catalog, pass the same folder, JSON path or HTTPS summary URL to both loaders. For example, to read a public mirror and explicitly save a local copy with its contributor metadata:

```python
from dabam2d.catalog import filter_catalog, load_catalog, load_profile
from dabam2d.io import write_height_profile

source = "https://huggingface.co/datasets/oasys-esrf-kit/dabam2d/resolve/main/catalog/dabam2d-summary.json"
catalog = load_catalog(source)
entry = filter_catalog(catalog, optic="mirror")[0]
profile = load_profile(source, entry)
write_height_profile("mirror.h5", profile, dabam=profile["dabam"])
```

Both downloads stay in memory. `load_profile()` expects a DABAM2D file beside the summary with embedded contributor metadata and preserves the stored coordinate origin.

Filtering reads the loaded summary. The profile files are opened only when selected by the caller. Filters cover optic, nominal shape, substrate, `RM`, `RS`, width, length, height RMS, and `data_origin` (experimental, hybrid, or synthetic). Numeric ranges are inclusive, use metres, and accept `None` for an open bound. The builder reports unsupported files and surface maps without contributor metadata in the scan statistics. Invalid profile metadata stops the rebuild and preserves the previous summary.

## OASYS and contributions

The HDF5 surface layout is compatible with OASYS surface readers. The example workspaces use the `OASYS2-ESRF-EXTENSIONS` add-on. Update their input paths to point to profiles available on your machine.

- Getting started ([`dabam2d-example-getting_started.ows`](oasys_workspaces/dabam2d-example-getting_started.ows))
- Lens example ([`dabam2d-example-lens.ows`](oasys_workspaces/dabam2d-example-lens.ows))

If you have metrology profiles to contribute, contact the project through the [issue tracker](https://github.com/oasys-esrf-kit/dabam2d/issues) to discuss the measurement, attribution, and permission to redistribute the data.

DABAM2D software is released under the [CeCILL 2.1 license](https://github.com/oasys-esrf-kit/dabam2d/blob/main/LICENSE). The published profiles and catalog use [CC BY-SA 4.0](https://huggingface.co/datasets/oasys-esrf-kit/dabam2d/blob/main/LICENSE).

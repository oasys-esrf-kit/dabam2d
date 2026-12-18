import unittest
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

import h5py
import numpy as np

from dabam2d.io import read_height_profile


class ReaderErrorTests(unittest.TestCase):
    def test_missing_hdf5_dataset_names_the_source_and_dataset(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "missing.h5"
            with h5py.File(path, "w") as file:
                file.create_group("surface_file")

            message = "missing HDF5 dataset /surface_file/X"
            with self.assertRaisesRegex(ValueError, rf"missing\.h5: {message}"):
                read_height_profile(path)
            with BytesIO(path.read_bytes()) as buffer:
                with self.assertRaisesRegex(ValueError, f"in-memory HDF5: {message}"):
                    read_height_profile(buffer)
                self.assertFalse(buffer.closed)

    def test_datx_errors_identify_unsupported_units(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "profile.datx"
            with h5py.File(path, "w") as file:
                surface = file.create_dataset("Data/Surface", data=np.zeros((2, 2)))
                surface.attrs["Unit"] = "unknown"
                calibration = file.create_group("Calibration")
                calibration.attrs["Data Context.Lateral Resolution:Value"] = 1.0
                calibration.attrs["Data Context.Lateral Resolution:Unit"] = "unknown"
                file.create_dataset("MetaData", data=np.array([
                    ("Measurement", "Surface", "Map"),
                    ("Map", "Path", surface.name),
                    ("Measurement", "Attributes", calibration.name),
                ], dtype="S32"))

            message = "unsupported Zygo DATX lateral resolution unit 'unknown'"
            with self.assertRaisesRegex(ValueError, rf"profile\.datx: {message}"):
                read_height_profile(path)

            with h5py.File(path, "r+") as file:
                file["Calibration"].attrs["Data Context.Lateral Resolution:Unit"] = "meters"
            message = "unsupported Zygo DATX height unit 'unknown'"
            with self.assertRaisesRegex(ValueError, rf"profile\.datx: {message}"):
                read_height_profile(path)

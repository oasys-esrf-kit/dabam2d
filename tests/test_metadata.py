from dataclasses import FrozenInstanceError, fields
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import h5py
import numpy as np

from dabam2d.io import read_height_profile, write_height_profile
from dabam2d.metadata import DabamMetadata


class MetadataTests(unittest.TestCase):
    def test_contributor_schema(self):
        self.assertEqual(
            {field.name for field in fields(DabamMetadata)},
            {
                "OPTIC", "SURFACE_SHAPE", "FABRICATION_DATE", "RM", "RS",
                "THICK", "SUBSTRATE", "COATING", "FACILITY", "INSTRUMENT",
                "POLISHING", "SCAN_DATE", "USER_REFERENCE", "USER_ADDED_BY", "DATA_ORIGIN",
            },
        )
        self.assertEqual(DabamMetadata().OPTIC, "unknown")
        self.assertTrue(DabamMetadata().is_empty())
        with self.assertRaisesRegex(ValueError, "DATA_ORIGIN"):
            DabamMetadata(DATA_ORIGIN="invalid")
        with self.assertRaises(TypeError):
            DabamMetadata(OPTIC="mirror", WIDTH=2.0)
        metadata = DabamMetadata(OPTIC="mirror")
        with self.assertRaises(FrozenInstanceError):
            metadata.OPTIC = "lens"

    def test_dates_preserve_precision_and_validate_calendar(self):
        for value in ("2024", "2024-02", "2024-02-29"):
            with self.subTest(value=value):
                self.assertEqual(DabamMetadata(OPTIC="lens", SCAN_DATE=value).SCAN_DATE, value)
        with self.assertRaisesRegex(ValueError, "FABRICATION_DATE"):
            DabamMetadata(OPTIC="lens", FABRICATION_DATE="2023-02-29")

    def test_writer_stores_only_supplied_metadata_alongside_surface(self):
        surface = {
            "x": np.array([0.0, 0.01, 0.02]),
            "y": np.array([0.0, 0.03]),
            "z": np.array([[0.0, 1e-9, 2e-9], [3e-9, np.nan, 4e-9]]),
        }
        metadata = DabamMetadata(OPTIC="mirror", RM=-12.0, FACILITY="Métrologie")
        with TemporaryDirectory() as directory:
            path = Path(directory) / "profile.h5"
            write_height_profile(path, surface, dabam=metadata)
            with h5py.File(path) as profile:
                self.assertEqual(
                    set(profile["metadata"]),
                    {"OPTIC", "SURFACE_SHAPE", "RM", "FACILITY"},
                )
                self.assertEqual(profile["metadata/FACILITY"].asstr()[()], "Métrologie")
            result = read_height_profile(path, center=False)
            for key, values in surface.items():
                np.testing.assert_array_equal(result[key], values)
            self.assertIsNone(result["meta"])
            self.assertEqual(result["dabam"], metadata)
            with self.assertRaises(TypeError):
                write_height_profile(path, surface, dabam={"OPTIC": "mirror"}, overwrite=True)
            with h5py.File(path) as profile:
                self.assertEqual(profile["metadata/RM"][()], -12.0)
            write_height_profile(path, surface, overwrite=True)
            with h5py.File(path) as profile:
                self.assertNotIn("metadata", profile)
            self.assertIsNone(read_height_profile(path)["dabam"])

    def test_reader_skips_unrecognized_metadata_fields(self):
        surface = {"x": [0.0, 1.0], "y": [0.0, 1.0], "z": np.zeros((2, 2))}
        record = DabamMetadata(OPTIC="mirror", SURFACE_SHAPE="plane")
        with TemporaryDirectory() as directory:
            path = Path(directory) / "profile.h5"
            write_height_profile(path, surface, dabam=record)
            with h5py.File(path, "r+") as profile:
                metadata = profile["metadata"]
                metadata.create_dataset("NEW_FIELD", data="test")
                metadata.create_group("FUTURE_GROUP")
            self.assertEqual(read_height_profile(path)["dabam"], record)

    def test_nullable_fields_and_data_origins(self):
        from dabam2d.catalog import build_catalog, load_catalog

        surface = dict(x=np.arange(3.), y=np.arange(3.), z=np.zeros((3, 3)))
        with TemporaryDirectory() as directory:
            path = Path(directory) / "profile.h5"
            for origin in ("synthetic", "experimental", "hybrid"):
                record = DabamMetadata(OPTIC=None, SURFACE_SHAPE=None, DATA_ORIGIN=origin, RM=0)
                write_height_profile(path, surface, dabam=record, overwrite=True)
                self.assertEqual(read_height_profile(path)["dabam"], record)
                build_catalog(directory)
                self.assertEqual(load_catalog(directory)["profiles"][0]["DATA_ORIGIN"], origin)
            write_height_profile(path, surface, dabam=DabamMetadata(), overwrite=True)
            with h5py.File(path) as profile:
                self.assertNotIn("metadata", profile)
            self.assertIsNone(read_height_profile(path)["dabam"])

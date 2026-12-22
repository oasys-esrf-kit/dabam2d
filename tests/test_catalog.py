import os
import sys
import unittest
from io import BytesIO
from pathlib import Path
from stat import S_IMODE
from subprocess import run
from tempfile import TemporaryDirectory
from unittest.mock import patch

import h5py
import numpy as np

from dabam2d.catalog import build_catalog, filter_catalog, load_catalog, load_profile
from dabam2d.io import read_height_profile, write_height_profile
from dabam2d.metadata import DabamMetadata


class CatalogFilterTests(unittest.TestCase):
    def test_data_origin(self):
        experimental = {"OPTIC": "mirror", "DATA_ORIGIN": "experimental"}
        hybrid = {"OPTIC": "mirror", "DATA_ORIGIN": "hybrid"}
        synthetic = {"OPTIC": "mirror", "DATA_ORIGIN": "synthetic"}
        lens = {"OPTIC": "lens", "DATA_ORIGIN": "synthetic"}
        unknown = {"OPTIC": "mirror", "DATA_ORIGIN": None}
        legacy = {"OPTIC": "mirror"}
        profiles = [experimental, hybrid, synthetic, lens, unknown, legacy]
        catalog = {"profiles": profiles}

        self.assertEqual(filter_catalog(catalog), profiles)
        self.assertEqual(filter_catalog(catalog, data_origin="experimental"), [experimental])
        self.assertEqual(filter_catalog(catalog, data_origin="hybrid"), [hybrid])
        self.assertEqual(filter_catalog(catalog, data_origin=" SYNTHETIC "), [synthetic, lens])
        self.assertEqual(filter_catalog(catalog, optic="mirror", data_origin="synthetic"), [synthetic])


class CatalogProfileTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.folder = Path(directory.name)
        self.path = self.folder / "mirror example.h5"
        self.surface = {"x": [1., 2., 3.], "y": [4., 5.],
                        "z": [[1., 2., np.nan], [3., 4., 5.]]}
        self.metadata = DabamMetadata(OPTIC="mirror", RM=-12., FACILITY="Métrologie")
        write_height_profile(self.path, self.surface, dabam=self.metadata)
        build_catalog(self.folder)
        self.summary = self.folder / "dabam2d-summary.json"
        self.url = "https://example.org/catalog/dabam2d-summary.json"

    def check_profile(self, profile):
        for key in "xyz":
            np.testing.assert_array_equal(profile[key], self.surface[key])
        self.assertEqual(profile["dabam"], self.metadata)
        self.assertIsNone(profile["meta"])

    def test_local_sources(self):
        for source in (self.folder, self.summary):
            entry, = filter_catalog(load_catalog(source), optic="mirror")
            self.check_profile(load_profile(source, entry))

    @patch("dabam2d.catalog.urlopen")
    def test_remote_round_trip(self, request):
        request.side_effect = [BytesIO(self.summary.read_bytes()), BytesIO(self.path.read_bytes())]
        entry, = filter_catalog(load_catalog(self.url), optic="mirror")
        profile = load_profile(self.url, entry)
        request.assert_called_with("https://example.org/catalog/mirror%20example.h5", timeout=30)
        self.check_profile(profile)
        saved = self.folder / "saved.h5"
        write_height_profile(saved, profile, dabam=profile["dabam"])
        self.check_profile(read_height_profile(saved, center=False))

    def test_missing_metadata(self):
        write_height_profile(self.path, self.surface)
        with self.assertRaisesRegex(ValueError, "metadata"):
            load_profile(self.folder, {"path": self.path.name})

    def test_build_with_unknown_metadata_fields(self):
        unknown_only = self.folder / "unknown only.h5"
        write_height_profile(unknown_only, self.surface)
        with h5py.File(unknown_only, "r+") as profile:
            profile.create_group("metadata").create_dataset("NEW_FIELD", data="test")
        with h5py.File(self.path, "r+") as profile:
            profile["metadata"].create_dataset("NEW_FIELD", data="test")

        stats = build_catalog(self.folder)

        self.assertEqual(stats["catalogued"], 1)
        self.assertEqual(stats["missing_metadata_files"], [unknown_only.name])
        entry, = filter_catalog(load_catalog(self.folder), optic="mirror")
        self.assertEqual(entry["path"], self.path.name)

    def test_malformed_known_metadata_preserves_summary(self):
        original = self.summary.read_bytes()
        with h5py.File(self.path, "r+") as profile:
            metadata = profile["metadata"]
            del metadata["RM"]
            metadata.create_dataset("RM", data=[-12.0])

        with self.assertRaisesRegex(ValueError, "/metadata/RM must be a scalar dataset"):
            build_catalog(self.folder)
        self.assertEqual(self.summary.read_bytes(), original)

    def test_explicit_no_overwrite_preserves_profile(self):
        with self.assertRaises(FileExistsError):
            write_height_profile(self.path, self.surface, overwrite=False)
        self.check_profile(read_height_profile(self.path, center=False))

    @unittest.skipUnless(os.name == "posix", "POSIX file permissions required")
    def test_published_files_follow_umask(self):
        script = """
from pathlib import Path
import sys
from dabam2d.catalog import build_catalog
from dabam2d.io import write_height_profile
from dabam2d.metadata import DabamMetadata

folder = Path(sys.argv[1])
surface = {"x": [0., 1.], "y": [0., 1.], "z": [[0., 1.], [2., 3.]]}
write_height_profile(folder / "profile.h5", surface, dabam=DabamMetadata(OPTIC="mirror"))
build_catalog(folder)
"""
        folder = self.folder / "umask"
        folder.mkdir()
        # Create with a restrictive umask, then replace with a typical one.
        for mask, expected in ((0o077, 0o600), (0o022, 0o644)):
            with self.subTest(mask=oct(mask)):
                run([sys.executable, "-c", script, str(folder)], check=True, umask=mask)
                self.assertEqual(S_IMODE((folder / "profile.h5").stat().st_mode), expected)
                self.assertEqual(S_IMODE((folder / self.summary.name).stat().st_mode), expected)
                self.assertEqual(load_catalog(folder)["profiles"][0]["id"], "profile.h5")

    def test_failed_write_preserves_profile(self):
        with patch("h5py.Group.create_dataset", side_effect=OSError("write failed")):
            with self.assertRaisesRegex(OSError, "write failed"):
                write_height_profile(self.path, self.surface)
        self.check_profile(read_height_profile(self.path, center=False))
        self.assertEqual(set(self.folder.iterdir()), {self.path, self.summary})

    def test_failed_write_preserves_catalog(self):
        original = self.summary.read_bytes()
        with patch.object(Path, "write_text", side_effect=OSError("write failed")):
            with self.assertRaisesRegex(OSError, "write failed"):
                build_catalog(self.folder)
        self.assertEqual(self.summary.read_bytes(), original)
        self.assertEqual(set(self.folder.iterdir()), {self.path, self.summary})

    @patch("dabam2d.catalog.urlopen")
    def test_invalid_paths(self, request):
        for source in (self.folder, self.url):
            for name in (None, "", "..", "../a.h5", "/a.h5", "https://other/a.h5"):
                with self.assertRaises(ValueError):
                    load_profile(source, {"path": name})
        request.assert_not_called()

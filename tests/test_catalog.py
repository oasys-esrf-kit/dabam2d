from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from dabam2d.catalog import build_catalog, filter_catalog, load_catalog, load_profile
from dabam2d.io import read_height_profile, write_height_profile
from dabam2d.metadata import DabamMetadata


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
        write_height_profile(self.path, self.surface, overwrite=True)
        with self.assertRaisesRegex(ValueError, "metadata"):
            load_profile(self.folder, {"path": self.path.name})

    @patch("dabam2d.catalog.urlopen")
    def test_invalid_paths(self, request):
        for source in (self.folder, self.url):
            for name in (None, "", "..", "../a.h5", "/a.h5", "https://other/a.h5"):
                with self.assertRaises(ValueError):
                    load_profile(source, {"path": name})
        request.assert_not_called()

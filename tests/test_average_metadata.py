from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from dabam2d.fitting import projection_mean, radial_mean
from dabam2d.io import read_height_profile, write_height_profile
from dabam2d.processing import subtract_minimum_height


class AverageMetadataTests(unittest.TestCase):
    def test_reader_initializes_metadata_to_none(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "surface.h5"
            axis = np.arange(3)
            write_height_profile(path, {"x": axis, "y": axis, "z": np.ones((3, 3))})
            surface = read_height_profile(path)
        self.assertIsNone(surface["meta"])
        self.assertEqual(radial_mean(surface)["meta"], {"average": "radial"})
        self.assertEqual(projection_mean(surface)["meta"], {"average": "projection_both"})
        self.assertIsNone(surface["meta"])

    def test_averages_copy_metadata_and_record_the_latest_average(self):
        axis = np.arange(3)
        source_meta = {"polynomial": "legendre", "instrument": "interferometer"}
        surface = {"x": axis, "y": axis, "z": np.ones((3, 3)), "meta": source_meta}
        radial = radial_mean(surface)
        projected = projection_mean(subtract_minimum_height(radial), axis="y")

        self.assertEqual(source_meta, {"polynomial": "legendre", "instrument": "interferometer"})
        self.assertEqual(radial["meta"], {**source_meta, "average": "radial"})
        self.assertEqual(projected["meta"], {**source_meta, "average": "projection_y"})

import inspect
import json
import unittest
from pathlib import Path

import cv2
import numpy as np

import methods
from examples import examples, grow, lowpass

ROOT = Path(__file__).parent


class ImageTests(unittest.TestCase):
    def test_notebook_functions_are_unchanged(self):
        for number, function in [("01", methods.equalize_hist),
                                 ("02", methods.create_gaussian_lowpass_filter),
                                 ("04", methods.region_growing)]:
            path = next((ROOT / "notebooks").glob(f"{number}-*.ipynb"))
            cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
            self.assertTrue(any(inspect.getsource(function).strip() in "".join(c["source"])
                                for c in cells if c["cell_type"] == "code"))

    def test_cumulative_histogram(self):
        image = np.array([[0, 0], [1, 2]], dtype=np.uint8)
        np.testing.assert_array_equal(methods.equalize_hist(image), [[127, 127], [191, 255]])

    def test_lowpass_keeps_constant_intensity(self):
        image = np.full((23, 32), 71, dtype=np.uint8)
        np.testing.assert_array_equal(lowpass(image, 3), image)

    def test_line_directions(self):
        image = np.zeros((31, 31), dtype=np.uint8)
        image[15, :] = image[:, 15] = 255
        horizontal, vertical = methods.line_openings(image)
        np.testing.assert_array_equal(horizontal, image * (np.indices(image.shape)[0] == 15))
        np.testing.assert_array_equal(vertical, horizontal.T)

    def test_growing_stops_at_gap(self):
        image = np.array([[82, 86, 100, 82]], dtype=np.uint8)
        np.testing.assert_array_equal(grow(image, (0, 0), 4), [[255, 255, 0, 0]])

    def test_gallery(self):
        for name, before, after in examples():
            with self.subTest(name=name):
                self.assertFalse(np.array_equal(before, after))
                for label, pixels in (("input", before), ("output", after)):
                    path = ROOT / "examples" / f"{name}-{label}.png"
                    saved = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
                    np.testing.assert_array_equal(pixels, saved)
                if name == "region":
                    self.assertTrue(after[:, :128].any())
                    self.assertFalse(after[:, 128:].any())


if __name__ == "__main__":
    unittest.main()

import unittest
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.integration import quality_summary, robustness_variants


class IntegrationTests(unittest.TestCase):
    def test_quality_summary_has_finite_values(self):
        image = np.full((96, 128, 3), 120, dtype=np.uint8)
        summary = quality_summary(image)
        self.assertEqual(set(summary), {"Parlaklık ortalaması", "Kontrast (std)", "Netlik (Laplacian varyansı)"})
        self.assertTrue(all(np.isfinite(v) for v in summary.values()))

    def test_robustness_variants_keep_rgb_shape_and_uint8(self):
        image = np.zeros((96, 128, 3), dtype=np.uint8)
        image[20:75, 35:90] = 180
        variants = list(robustness_variants(image))
        self.assertEqual(len(variants), 8)
        self.assertEqual(variants[0][0], "Orijinal")
        for _, variant in variants:
            self.assertEqual(variant.shape, image.shape)
            self.assertEqual(variant.dtype, np.uint8)

    def test_dark_variant_clips_low_pixels_instead_of_reflecting_them(self):
        image = np.full((16, 16, 3), 20, dtype=np.uint8)
        variants = dict(robustness_variants(image))
        self.assertTrue(np.all(variants["Karanlık"] == 0))


if __name__ == "__main__":
    unittest.main()

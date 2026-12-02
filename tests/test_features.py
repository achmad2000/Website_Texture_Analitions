"""Jalankan: python -m unittest discover -s tests (setelah requirements terpasang)."""
import unittest
import numpy as np
from src.features import feature_vector, patch_features, preprocess, subbands
from src.pipeline import all_test_samples, category_names


class TestFeatures(unittest.TestCase):
    def test_preprocess(self):
        rgb = np.full((64, 128, 3), 128, dtype=np.uint8)
        gray = preprocess(rgb)
        self.assertEqual(gray.shape, (256, 256))
        self.assertGreaterEqual(gray.min(), 0)
        self.assertLessEqual(gray.max(), 1)

    def test_energy_dimensions(self):
        rgb = np.full((128, 128, 3), 180, dtype=np.uint8)
        for level, count in [(1, 4), (2, 7)]:
            feat, energies = feature_vector(rgb, level=level)
            self.assertEqual(len(feat), count)
            self.assertEqual(len(energies), count)
            self.assertTrue(np.isfinite(feat).all())

    def test_patch_matrix(self):
        rgb = np.zeros((256, 256, 3), dtype=np.uint8)
        features = patch_features(rgb)
        self.assertEqual(features.shape, (64, 4))


if __name__ == "__main__":
    unittest.main()

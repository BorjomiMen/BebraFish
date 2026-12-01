"""Checks for the final 3D masks, their common IDs and the scoring region."""

import json
import unittest

import numpy as np

from volume_generator.article import PRESET, render_plane
from volume_generator.article_geometry import upper_tissue_distance


class ArticleVolumeTests(unittest.TestCase):
    def test_light_and_labels_follow_the_same_tissue_support(self):
        shape = (96, 112)
        y, x = np.indices(shape)
        z = np.arange(14.5, 15.75, 0.25)
        depths = np.array([5.0, 15.0, 25.0, 35.0])
        target = np.zeros(shape, dtype=np.uint32)
        target[8:-8, 24:80] = 77
        distances = np.stack([upper_tissue_distance(target)] * len(depths))
        wall = np.where(x < 12, -9.0, 7.0).astype(np.float32)
        walls = np.stack([wall] * len(depths))
        labels = np.zeros((len(z), *shape), dtype=np.uint32)
        labels[:, (y - 36) ** 2 + (x - 55) ** 2 < 7**2] = 17
        labels[0, (y - 62) ** 2 + (x - 55) ** 2 < 6**2] = 40
        labels[:, (y - 36) ** 2 + (x - 21) ** 2 < 5**2] = 26
        real = (10000 + (x % 9) * (y % 7)).astype(np.uint16)
        preset = json.loads(PRESET.read_text())

        image, masks, support, _, stats = render_plane(
            labels, z, 15.0, real, target, distances, walls, depths, 0, (0.315, 0.315), preset, 1
        )
        outside = distances[1] <= 0
        np.testing.assert_array_equal(image[outside], real[outside])
        self.assertFalse(masks[~support].any())
        self.assertTrue(np.all((masks == 17).any(axis=(1, 2))))
        self.assertEqual(stats['focal_somas'], 1)
        self.assertIn(26, stats['removed_focal_ids'])
        self.assertGreater(stats['offplane_fraction_before_local_adjustment'], 0.0)
        self.assertGreater(stats['min_jacobian'], 0.0)

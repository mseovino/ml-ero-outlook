"""Small WPC areas must not vanish on the half-degree grid."""
import unittest

import numpy as np
from shapely.geometry import MultiPolygon, box

from ero import grid
from ero.wpc import boxes_of


class WpcBoxes(unittest.TestCase):
    def test_small_area_between_centers_marks_one_land_box(self):
        m = boxes_of(box(-118.45, 34.1, -118.05, 34.4))
        self.assertEqual(m.sum(), 1)
        self.assertTrue(grid.land_mask()[m].all())

    def test_normal_area_is_unchanged(self):
        m = boxes_of(box(-119.1, 33.9, -117.9, 35.1))
        self.assertEqual(m.sum(), 9)

    def test_small_piece_next_to_a_large_one_is_kept(self):
        m = boxes_of(MultiPolygon([box(-119.1, 33.9, -117.9, 35.1), box(-90.4, 35.1, -90.1, 35.4)]))
        self.assertEqual(m.sum(), 10)

    def test_far_offshore_piece_marks_nothing(self):
        self.assertEqual(boxes_of(box(-124.9, 28.1, -124.6, 28.4)).sum(), 0)


if __name__ == "__main__":
    unittest.main()

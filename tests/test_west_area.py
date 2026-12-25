"""West Coast step: small Day 3 Moderates in northern California become Slights (VALIDATION 294).
    python -m unittest tests.test_west_area"""
import unittest
from unittest import mock

import numpy as np

from scripts import west_area as WA

with np.load(WA.FIT) as z:
    AREA = z["area"]


def grid(n, value=.45, areas=(2, 3), rest=.20):
    g = np.full(AREA.shape, rest)
    g.flat[np.flatnonzero(np.isin(AREA, areas))[:n]] = value
    return g


class SmallNorth(unittest.TestCase):
    def test_fewer_than_eight_become_slights(self):
        for n in (1, 7):
            g = grid(n)
            x, k = WA.small_north(g, AREA, 3)
            self.assertEqual(k, n)
            self.assertTrue((x[g == .45] == .399).all())
            self.assertTrue((x[g != .45] == g[g != .45]).all())

    def test_eight_or_more_stay(self):
        for n in (8, 20):
            x, k = WA.small_north(grid(n), AREA, 3)
            self.assertEqual((k, int((x == .45).sum())), (0, n))

    def test_the_two_areas_count_together(self):
        g = np.full(AREA.shape, .20)
        for a in (2, 3):
            g.flat[np.flatnonzero(AREA == a)[:4]] = .45
        self.assertEqual(WA.small_north(g, AREA, 3)[1], 0)

    def test_only_day_3(self):
        for d in (1, 2):
            self.assertEqual(WA.small_north(grid(5), AREA, d)[1], 0)

    def test_other_areas_and_highs_untouched(self):
        for a in (1, 4, 5, 6, 7):
            g = grid(3, areas=(a,))
            self.assertTrue((WA.small_north(g, AREA, 3)[0] == g).all())
        self.assertEqual(WA.small_north(grid(3, .75), AREA, 3)[1], 0)

    def test_stored_values_just_at_the_line(self):
        g = grid(3, np.float32(.40)).astype(np.float32)
        self.assertEqual(WA.small_north(g, AREA, 3)[1], 3)

    def test_missing_values_and_the_off_switch(self):
        g = grid(3)
        g[AREA == 0] = np.nan
        x, k = WA.small_north(g, AREA, 3)
        self.assertEqual(k, 3)
        self.assertTrue(np.isnan(x[AREA == 0]).all())
        with mock.patch.object(WA, "NORTH_MIN", 0):
            self.assertEqual(WA.small_north(g, AREA, 3)[1], 0)


if __name__ == "__main__":
    unittest.main()

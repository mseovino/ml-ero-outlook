"""The last checks of the live outlook (scripts/final_checks.py, VALIDATION.md 311).
    python -m unittest tests.test_final_checks"""
import unittest
from unittest import mock

import numpy as np

from scripts import final_checks as F

AT = lambda la, lo: (int(round((50 - la) * 2)), int(round((lo + 125) * 2)))
PHL, DHN, LAX, VA = AT(40, -75.5), AT(31, -85.5), AT(34, -118), AT(37.5, -78)
WINTER, SUMMER = 20261228, 20270715


def block(g, at, v, h=2, w=2):
    k = np.zeros(g.shape, bool)
    k[at[0]:at[0] + h, at[1]:at[1] + w] = True
    g[k & F.L] = v                                     # water stays without a value, as on the live maps
    return g


class FinalChecks(unittest.TestCase):
    def setUp(self):
        self.g = np.where(F.L, .1, np.nan).astype(np.float32)

    def run_it(self, g, valid=WINTER, raw=None, day=2, init="20261228"):
        return F.step(init, {day: g}, {} if raw is None else {day: raw}, {day: valid})

    def test_northeast_high_becomes_moderate(self):
        block(self.g, PHL, .76)
        n, pre, rec = self.run_it(self.g)
        k = np.nan_to_num(self.g) >= .70
        self.assertGreater(k.sum(), 0)
        self.assertTrue((n[2][k] == np.float32(.69)).all())
        np.testing.assert_array_equal(n[2][~k], self.g[~k])
        np.testing.assert_array_equal(pre[2], self.g)
        self.assertEqual(rec["2"]["high_to_moderate"], int(k.sum()))

    def test_highs_elsewhere_stay(self):
        for at in (DHN, LAX, VA):
            g = block(self.g.copy(), at, .8)
            n, pre, _ = self.run_it(g)
            np.testing.assert_array_equal(n[2], g)
            self.assertEqual(pre, {})

    def test_an_area_is_never_cut_at_the_border(self):
        i, j = AT(38.5, -78)
        for rows, gone in (((i - 3, i + 2), True), ((i - 1, i + 5), False)):      # four rows north and one south; two north and four south
            g = self.g.copy()
            g[rows[0]:rows[1], j:j + 2] = .8
            n, *_ = self.run_it(g)
            h = np.nan_to_num(g) >= .70
            self.assertEqual(set(np.unique(n[2][h]).tolist()), {float(np.float32(.69 if gone else .8))})

    def test_not_in_summer_nor_days_4_5_nor_older_runs(self):
        block(self.g, PHL, .8)
        for kw in (dict(valid=SUMMER), dict(day=4), dict(init="20261227")):
            n, pre, _ = self.run_it(self.g, **kw)
            np.testing.assert_array_equal(next(iter(n.values())), self.g)
            self.assertEqual(pre, {})

    def test_northern_california_keeps_the_18_best_places(self):
        g = np.where(F.NORTH, .45, self.g).astype(np.float32)
        block(g, LAX, .5)
        n, pre, rec = self.run_it(g)
        k = F.NORTH & (np.nan_to_num(n[2]) >= .40)
        self.assertEqual(int(k.sum()), 18)
        self.assertGreaterEqual(F.PLACE[k].min(), F.PLACE[F.NORTH & ~k].max() - 1e-9)
        self.assertTrue((n[2][F.NORTH & ~k] == np.float32(.399)).all())
        np.testing.assert_array_equal(n[2][~F.NORTH], g[~F.NORTH])
        np.testing.assert_array_equal(pre[2], g)
        self.assertEqual(rec["2"]["north_california_cut"], int(F.NORTH.sum()) - 18)
        for town, stays in ((AT(37.8, -122.3), True), (AT(38.6, -121.5), True), (AT(40.6, -122.4), False), (AT(39.7, -121.8), False)):
            self.assertEqual(bool(k[town]), stays)

    def test_northern_california_only_days_2_3_october_to_may(self):
        g = np.where(F.NORTH, .45, self.g).astype(np.float32)
        for kw in (dict(day=1), dict(day=4), dict(valid=SUMMER), dict(init="20261227")):
            n, pre, _ = self.run_it(g, **kw)
            np.testing.assert_array_equal(next(iter(n.values())), g)
            self.assertEqual(pre, {})

    def test_northern_california_small_areas_and_highs_stay(self):
        i = np.argwhere(F.NORTH)
        g = self.g.copy()
        g[tuple(i[:18].T)] = .45
        np.testing.assert_array_equal(self.run_it(g)[0][2], g)
        g[tuple(i.T)] = .45
        g[tuple(i[:20].T)] = .8                            # more Highs than the cap: they all stay, no Moderate does
        n = self.run_it(g)[0][2]
        self.assertTrue((n[tuple(i[:20].T)] == np.float32(.8)).all())
        self.assertTrue((n[tuple(i[20:].T)] == np.float32(.399)).all())

    def test_hold(self):
        block(self.g, PHL, .5, 3, 3)
        block(self.g, DHN, .5, 3, 3)
        raw = block(np.full(F.L.shape, .5), PHL, .39, 3, 3)
        n, pre, rec = self.run_it(self.g, raw=raw)
        k = np.nan_to_num(self.g) >= .40
        p = k & (raw < .4)
        self.assertGreater(p.sum(), 0)
        self.assertTrue((n[2][p] == np.float32(.399)).all())
        np.testing.assert_array_equal(n[2][~p], self.g[~p])
        np.testing.assert_array_equal(pre[2], self.g)
        self.assertEqual(rec["2"]["held_at_slight"], int(p.sum()))

    def test_hold_works_in_summer_but_not_on_the_west_coast(self):
        raw = np.full(F.L.shape, .39)
        block(self.g, DHN, .5, 3, 3)
        block(self.g, LAX, .5, 3, 3)
        n, *_ = self.run_it(self.g, raw=raw, valid=SUMMER)
        self.assertAlmostEqual(float(n[2][DHN]), .399, 5)
        k = F.COAST & (np.nan_to_num(self.g) >= .40)
        self.assertGreater(k.sum(), 0)
        np.testing.assert_array_equal(n[2][k], self.g[k])

    def test_hold_clears_what_it_leaves_too_small_and_nothing_else(self):
        block(self.g, DHN, .5, 3, 3)                       # nine boxes, eight of them held: one is left
        block(self.g, AT(34, -88), .5, 1, 2)               # two boxes that were small before stay as they were
        raw = block(np.full(F.L.shape, .5), DHN, .39, 3, 3)
        raw[DHN] = .5
        for valid, left in ((WINTER, 0), (SUMMER, 1)):
            n, *_ = self.run_it(self.g, raw=raw, valid=valid)
            i, j = DHN
            self.assertEqual(int((n[2][i:i + 3, j:j + 3] >= .40).sum()), left)
            self.assertEqual(int((n[2][AT(34, -88)[0], AT(34, -88)[1]:][:2] >= .40).sum()), 2)

    def test_a_held_high_becomes_a_slight(self):
        block(self.g, PHL, .8, 3, 3)
        n, *_ = self.run_it(self.g, raw=np.full(F.L.shape, .39))
        self.assertLess(float(n[2][PHL]), .40)

    def test_hold_switch(self):
        block(self.g, PHL, .5, 3, 3)
        with mock.patch.object(F, "HOLD", False):
            np.testing.assert_array_equal(self.run_it(self.g, raw=np.full(F.L.shape, .39))[0][2], self.g)

    def test_switch(self):
        block(self.g, PHL, .8)
        with mock.patch.object(F, "HIGH_NE", False):
            np.testing.assert_array_equal(self.run_it(self.g)[0][2], self.g)


if __name__ == "__main__":
    unittest.main()

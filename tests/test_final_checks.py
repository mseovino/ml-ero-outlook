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
    g[at[0]:at[0] + h, at[1]:at[1] + w] = v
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

    def test_hold_is_off_until_approved(self):
        self.assertFalse(F.HOLD)
        block(self.g, PHL, .5)
        n, *_ = self.run_it(self.g, raw=np.full(F.L.shape, .39))
        np.testing.assert_array_equal(n[2], self.g)

    def test_hold(self):
        block(self.g, PHL, .5)
        block(self.g, DHN, .5)
        raw = block(np.full(F.L.shape, .5), PHL, .39)
        with mock.patch.object(F, "HOLD", True):
            n, _, rec = self.run_it(self.g, raw=raw)
        self.assertAlmostEqual(float(n[2][PHL]), .399, 5)
        self.assertAlmostEqual(float(n[2][DHN]), .5, 5)
        self.assertGreater(rec["2"]["held_at_slight"], 0)

    def test_switch(self):
        block(self.g, PHL, .8)
        with mock.patch.object(F, "HIGH_NE", False):
            np.testing.assert_array_equal(self.run_it(self.g)[0][2], self.g)


if __name__ == "__main__":
    unittest.main()

"""REFS on cool-season Moderates (VALIDATION 301b): what it may change, when it runs, and what happens when it breaks.
    python -m unittest tests.test_refs_moderates"""
import unittest
from unittest import mock

import numpy as np

from scripts import live_refs as LR, refs_last as R, refs_moderates as RM

L = R.L


def maps(seed=0):
    r = np.random.default_rng(seed)
    g = np.where(L, r.uniform(0, .3, L.shape), np.nan).astype(np.float32)
    g[20:26, 88:94] = np.where(L[20:26, 88:94], .5, np.nan)          # a Moderate area
    g[30:32, 60:62] = .75                                             # a High of 4 boxes
    g[15, 50] = .45                                                   # one box alone
    return g


def odds(hot):
    s = np.zeros(L.shape)
    for a in hot:
        s[a] = 1
    return s


class RefsModerates(unittest.TestCase):
    def run_step(self, sig, on=True, valid=20261228, kind=None, **kw):
        g = maps()
        run = LR.RUNS[kind][2]
        with mock.patch.object(RM, "ON", on), mock.patch.object(LR, "signal", return_value=(sig, "refs", None, "test")), mock.patch.object(LR.OFF.__class__, "exists", lambda p: p.name != LR.OFF.name):
            sh, pre, rec = LR.step("20261227", {2: g}, {2: valid}, kind)
        return g, np.nan_to_num(sh[2]), rec["2"], run

    def test_off_is_the_live_map(self):
        s = odds([np.s_[28:34, 56:66]])
        off = self.run_step(s, on=False)
        self.assertNotIn("moderates", off[2])
        on = self.run_step(s)[1]
        low = (off[1] < .40) & (on < .40)
        np.testing.assert_array_equal(off[1][low], on[low])           # Marginals and Slights as the live step

    def test_what_changes(self):
        g, x, rec, _ = self.run_step(odds([np.s_[28:34, 56:66]]))
        a = np.nan_to_num(g)
        self.assertTrue((x[a >= .70] == a[a >= .70]).all())           # Highs stay
        self.assertFalse((x[a < .70] >= .70).any())                   # no new High
        self.assertLess(x[15, 50], .40)                               # a lone box goes
        self.assertIsInstance(rec["moderates"], dict)
        self.assertEqual(int(RM.small(x).sum()), 0)

    def test_season_and_updates(self):
        for kw in (dict(valid=20270701), dict(kind="u20")):
            self.assertNotIn("moderates", self.run_step(odds([]), **kw)[2])

    def test_failure_keeps_the_map(self):
        s = odds([np.s_[28:34, 56:66]])
        off = self.run_step(s, on=False)[1]
        for bad in (dict(side_effect=RuntimeError("x")), dict(side_effect=lambda d, v, o, n, *a: np.where(np.isfinite(n), .9, np.nan))):
            with mock.patch.object(RM, "step", **bad):
                g, x, rec, _ = self.run_step(s)
            np.testing.assert_array_equal(x, off)
            self.assertIsInstance(rec["moderates"], str)


if __name__ == "__main__":
    unittest.main()

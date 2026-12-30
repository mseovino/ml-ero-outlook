"""Snow overlay of the REFS layers (scripts/refs_layers.py): share of the precipitation that falls as snow."""
import unittest

import numpy as np

from scripts import refs_layers as R

SH = (R.NY, R.NX)


def types(hours, snow, rain, amount):
    g = lambda v: np.full(SH, v, np.float32)
    T = {k: {} for k in (*R.TYPES, "hour")}
    for h, s, r, a in zip(hours, snow, rain, amount):
        T["CSNOW"][h], T["CRAIN"][h], T["CFRZR"][h], T["CICEP"][h], T["hour"][h] = g(s), g(r), g(0), g(0), g(a)
    return T


class Snow(unittest.TestCase):
    def at(self, T, hours):
        return float(R.snow(T, hours)[100, 100])

    def test_share_among_wet_members(self):
        self.assertAlmostEqual(self.at(types([1], [30], [30], [5]), [1]), .5, 5)        # 40% of the members dry

    def test_weighted_by_amount(self):
        self.assertAlmostEqual(self.at(types([1, 2], [100, 0], [0, 100], [3, 9]), [1, 2]), .25, 5)

    def test_dry_is_no_value(self):
        self.assertTrue(np.isnan(self.at(types([1], [100], [0], [.1]), [1])))

    def test_missing_hour_or_field(self):
        T = types([1], [100], [0], [5])
        self.assertIsNone(R.snow(T, [1, 2]))
        self.assertIsNone(R.snow({}, [1]))
        del T["CICEP"]
        self.assertIsNone(R.snow(T, [1]))


if __name__ == "__main__":
    unittest.main()

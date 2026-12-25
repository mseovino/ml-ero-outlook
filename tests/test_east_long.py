"""The East long-record step (VALIDATION 281): when it runs, what it may change, and what happens without its inputs.
    python -m unittest tests.test_east_long"""
import unittest
from unittest import mock

import numpy as np

from scripts import east_long as EL, live_impact_overlay as LI

with np.load(EL.FIT) as z:
    F = {k: z[k] for k in z.files}
AREA = F["area"] > 0


def maps():
    """before the East step, after 187 / 189, hatch: Moderates in and outside the area, one High in it."""
    b = np.full(AREA.shape, .20, np.float32)
    i, j = np.nonzero(AREA)
    o, p = np.nonzero(~AREA)
    b[i[:40], j[:40]], b[o[:40], p[:40]], b[i[60], j[60]], b[i[61], j[61]] = .45, .45, .70, .80
    g = np.where((b >= .40) & (b < .69), np.float32(.39), b)
    return b, g, (b >= .40) & (g < .40)


class EastLong(unittest.TestCase):
    def test_when(self):
        self.assertTrue(EL.applies("20261225", 3, 20261227))
        for a in (("20261224", 3, 20261226), ("20261225", 2, 20261226), ("20261225", 4, 20261228), ("20270604", 3, 20270606), ("20270930", 3, 20271002)):
            self.assertEqual(EL.applies(*a), a[0] == "20270930", a)

    def run_step(self, lr):
        b, g, h = maps()
        with mock.patch.object(EL.WA, "load_inputs", return_value=(None, None, None)), mock.patch.object(EL, "chance", return_value=np.full(AREA.shape, lr)):
            return b, g, h, *LI.long_step("20261225", {2: g, 3: g}, {3: b}, {3: h}, {2: 20261226, 3: 20261227})

    def test_only_moderates_in_the_area(self):
        for lr, back in ((3., 40), (-9., 0)):
            b, g, h, sh, hatch, old, rec = self.run_step(lr)
            ch = sh[3] != g
            self.assertEqual((int(ch.sum()), int((ch & ~AREA).sum()), rec["now"], rec["moderates_before"]), (back, 0, back, 40))
            self.assertTrue(np.array_equal(sh[2], g) and np.array_equal(old[3], g))
            self.assertTrue(np.array_equal(hatch[3][~AREA], h[~AREA]) and int(hatch[3][AREA].sum()) == 40 - back)
            self.assertEqual(int((sh[3] >= .70 - 1e-6).sum()), 2)          # Highs stay, also one at exactly .70

    def test_failure_keeps_the_old_map(self):
        b, g, h = maps()
        with mock.patch.object(EL.WA, "load_inputs", side_effect=RuntimeError("no rain")):
            sh, hatch, old, rec = LI.long_step("20261225", {3: g}, {3: b}, {3: h}, {3: 20261227})
        self.assertTrue(np.array_equal(sh[3], g) and np.array_equal(hatch[3], h) and not old)
        self.assertEqual(LI.step_errors({"east_long": rec}), ["East long-record step: no rain"])


if __name__ == "__main__":
    unittest.main()

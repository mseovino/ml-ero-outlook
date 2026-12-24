"""A missing radar-rain file must not stop the overnight run (ero/mrms.antecedent).
    python -m unittest discover -s tests -v"""
import datetime as dt
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from ero import grid, mrms

DAY = dt.date(2026, 12, 24)


class RadarRain(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        p = mock.patch.object(mrms, "OUT", Path(t.name))
        p.start()
        self.addCleanup(p.stop)

    def check_missing(self, fetch, reason):
        with mock.patch.object(mrms, "_fetch", fetch):
            a, why = mrms.antecedent(DAY)
        self.assertIn(reason, why)
        self.assertEqual(sorted(a), ["q24_max", "q24_mean", "q72_max", "q72_mean"])
        for v in a.values():
            self.assertEqual(v.shape, (grid.NY, grid.NX))
            self.assertFalse(np.isfinite(v).any())
        self.assertFalse(mrms.ante_path(DAY).exists())     # nothing saved: a retry asks again

    def test_missing(self):
        self.check_missing(lambda *a: None, "missing q24")
        self.check_missing(mock.Mock(side_effect=OSError("no network")), "no network")

    def test_there(self):
        g = {f"{n}_{s}": np.ones((grid.NY, grid.NX), np.float32) for n in mrms.ANTE for s in ("mean", "max")}
        np.savez_compressed(mrms.ante_path(DAY), **g)
        a, why = mrms.antecedent(DAY)
        self.assertIsNone(why)
        self.assertTrue(all(np.array_equal(a[k], g[k]) for k in g))


if __name__ == "__main__":
    unittest.main()

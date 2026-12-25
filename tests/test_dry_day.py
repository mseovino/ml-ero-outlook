"""The dry-day step (scripts/dry_day.py, VALIDATION.md 295b).
    python -m unittest tests.test_dry_day"""
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from ero import grid
from scripts import dry_day as D

L = grid.land_mask()
AT = lambda la, lo: (int((50 - la) * 2), int((lo + 125) * 2))
NJ, TX, IL = AT(40.5, -74.5), AT(31.0, -100.0), AT(40.0, -89.0)


class Clear(unittest.TestCase):
    def setUp(self):
        self.g = np.full(L.shape, .02, np.float32)
        self.dry = np.zeros(L.shape)

    def test_dry_marginal_and_slight_go(self):
        self.g[NJ], self.g[IL] = .16, .05
        n, m = D.clear(self.g, self.dry)
        self.assertEqual(int(m.sum()), 2)
        self.assertLess(n[NJ], .05)
        self.assertLess(n[IL], .05)

    def test_west_moderate_and_small_values_stay(self):
        self.g[TX], self.g[NJ], self.g[IL] = .16, .45, .04
        n, m = D.clear(self.g, self.dry)
        self.assertFalse(m.any())
        np.testing.assert_array_equal(n, self.g)

    def test_rain_next_door_keeps_the_box(self):
        self.g[NJ] = .16
        for r, kept in ((.29, False), (.30, True)):
            h = self.dry.copy()
            h[NJ[0] - 1, NJ[1] - 1] = r
            self.assertEqual(bool(D.clear(self.g, D.wettest(self.dry, h, self.dry))[0][NJ] >= .05), kept)

    def test_each_model_counts_and_missing_land_is_wet(self):
        for k in range(3):
            for r in (1., np.nan):
                x = [self.dry.copy() for _ in range(3)]
                x[k][NJ] = r
                self.assertGreaterEqual(D.wettest(*x)[NJ], .3)
        self.assertEqual(D.wettest(self.dry, self.dry, np.full(L.shape, np.nan)).max(), 0)


class Step(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.root = Path(t.name)
        for f in ("sev5_inputs", "v20_inputs_live_2run", "v20_inputs_live_2run_u16", "out", "models"):
            (self.root / f).mkdir()
        z = np.zeros(L.shape)
        np.savez(self.root / "sev5_inputs" / "20261226.npz", **{"1_g5_mean24_in": z})
        np.savez(self.root / "v20_inputs_live_2run" / "20261226.npz", **{"1_hrrr_tot": z, "1_aifs_tot": z})
        w = z.copy()
        w[NJ] = 25.4
        np.savez(self.root / "v20_inputs_live_2run_u16" / "20261226.npz", **{"1_hrrr_tot": w, "1_aifs_tot": z})
        for a, b in ((D.C, self.root), ):
            p = mock.patch.object(a, "PROCESSED", b)
            p.start()
            self.addCleanup(p.stop)
        p = mock.patch.object(D, "OFF", self.root / "models" / "DRY_DAY_OFF")
        p.start()
        self.addCleanup(p.stop)
        g = np.full(L.shape, .02, np.float32)
        g[NJ] = .16
        self.sh = {1: g, 2: g.copy()}

    def go(self, init="20261226", valid=20261226, kind=None):
        return D.step(init, self.sh, {1: valid, 2: valid + 1}, kind, self.root / "out")

    def test_overnight_clears_day1_only(self):
        s, pre, wet, r = self.go()
        self.assertLess(s[1][NJ], .05)
        self.assertGreater(s[2][NJ], .15)
        self.assertGreater(pre[1][NJ], .15)
        self.assertEqual((r["applied"], r["slight_cleared"], r["marginal_cleared"]), (True, 1, 0))

    def test_update_uses_its_own_hrrr(self):
        s, _, _, r = self.go(kind="16z")
        self.assertGreater(s[1][NJ], .15)
        self.assertEqual((r["applied"], r["slight_cleared"]), (True, 0))

    def test_days23_update_untouched(self):
        self.assertEqual(self.go(kind="u20")[3], {})

    def test_reasons_to_leave_the_map(self):
        self.assertIn("start", self.go(init="20261225")[3]["reason"])
        self.assertIn("September", self.go(valid=20270701)[3]["reason"])
        (self.root / "out" / "meta_v20.json").write_text(json.dumps({"hrrr_missing_hours_by_run": {"00": 3, "18": 0}}))
        s, pre, _, r = self.go()
        self.assertIn("00Z", r["reason"])
        self.assertGreater(s[1][NJ], .15)
        (self.root / "out" / "meta_v20.json").write_text(json.dumps({"hrrr_missing_hours_by_run": {"00": 0, "18": 0, "06": 24}}))
        self.assertTrue(self.go()[3]["applied"])
        (self.root / "models" / "DRY_DAY_OFF").touch()
        self.assertIn("switched off", self.go()[3]["reason"])

    def test_no_rain_file_raises(self):
        (self.root / "sev5_inputs" / "20261226.npz").unlink()
        with self.assertRaises(OSError):
            self.go()


if __name__ == "__main__":
    unittest.main()

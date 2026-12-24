"""Stand-ins for a late 06Z AI run in the Days 2-3 update (forecaster 2026-12-24: do not wait for the AIGEFS).
    python -m unittest discover -s tests -v
Every download is a stub writing to a temporary folder; no network, archive or model is touched."""
import datetime as dt
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from scripts import live_update20 as U

INIT, I06 = dt.datetime(2026, 12, 25), dt.datetime(2026, 12, 25, 6)


class Feed:
    """One AI feed: `posted` = the lags (hours) that can be downloaded. Like the real ones it returns a saved file as it is."""
    def __init__(self, path, posted):
        self.path, self.posted, self.asked = path, set(posted), []

    def __call__(self, *a, lag=0, **k):
        if self.path.exists():
            return self.path
        self.asked.append(lag)
        if lag not in self.posted:
            raise RuntimeError("only 0 complete members")
        with open(self.path, "wb") as f:
            np.savez(f, lagged_from=f"{I06 - dt.timedelta(hours=lag):%Y%m%d%H}" if lag else "")
        return self.path


class Standins(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.d = Path(t.name)

    def fetch(self, clock, ag, ep, single, gefs=True):
        """fetch() at `clock` (HH, MM) UTC with the three AI feeds given."""
        from ero import aiens, aifs_single, gefs as G, gefs3
        ok = mock.Mock(return_value="x") if gefs else mock.Mock(side_effect=RuntimeError("f084 missing"))

        class Now(dt.datetime):
            @classmethod
            def now(cls, tz=None):
                return cls(2026, 12, 25, *clock, tzinfo=tz)
        with mock.patch.object(U.dt, "datetime", Now), mock.patch.object(G, "download_cycle", ok), \
                mock.patch.object(G, "download_extras", ok), mock.patch.object(gefs3, "download_operational_cycle", ok), \
                mock.patch.object(aiens, "path", lambda m, i: self.d / f"{m}.npz"), mock.patch.object(aiens, "download_aigefs", ag), \
                mock.patch.object(aiens, "download_ep", ep), mock.patch.object(aifs_single, "OUT", self.d), \
                mock.patch.object(aifs_single, "download", single):
            return U.fetch(Now(2026, 12, 25))

    def feeds(self, ag=(0,), ep=(0,), single=(0,)):
        return Feed(self.d / "aigefs.npz", ag), Feed(self.d / "aifsens_ep.npz", ep), Feed(self.d / "aifs_2026122506.npz", single)

    def test_all_fresh(self):
        st = self.fetch((16, 51), *self.feeds())
        self.assertEqual({k: st[k] for k in ("aigefs_06z", "aifsens_ep_06z", "aifs_single_06z")},
                         {"aigefs_06z": "ok", "aifsens_ep_06z": "ok", "aifs_single_06z": "ok"})

    def test_aigefs_does_not_wait(self):
        a, e, s = self.feeds(ag=(18, 24))
        st = self.fetch((16, 51), a, e, s)
        self.assertTrue(st["aigefs_06z"].startswith("lagged 18 h"), st)
        self.assertEqual(a.asked, [0, 6, 12, 18])      # newest first

    def test_aigefs_up_to_54_h(self):
        a, e, s = self.feeds(ag=(42, 54))
        self.assertTrue(self.fetch((16, 51), a, e, s)["aigefs_06z"].startswith("lagged 42 h"))
        self.assertEqual(a.asked, [0, 6, 12, 18, 24, 30, 36, 42])
        self.assertEqual(U._standin(a.path, I06), 42)

    def test_nothing_within_54_h_still_stops(self):
        for ag in ((), (60, 72)):
            self.assertTrue(self.fetch((18, 25), *self.feeds(ag=ag))["aigefs_06z"].startswith("FAILED"))

    def test_ecmwf_feeds_still_wait(self):
        for clock, want in (((16, 51), "FAILED"), ((17, 29), "FAILED"), ((17, 31), "lagged 12 h")):
            st = self.fetch(clock, *self.feeds(ep=(12,), single=(12,)))
            self.assertTrue(st["aifsens_ep_06z"].startswith(want), (clock, st))
            self.assertTrue(st["aifs_single_06z"].startswith(want), (clock, st))

    def test_retry_keeps_the_label(self):
        a, e, s = self.feeds(ag=(12,))
        self.assertTrue(self.fetch((16, 51), a, e, s, gefs=False)["gefs_12z"].startswith("FAILED"))
        st = self.fetch((17, 1), a, e, s)
        self.assertTrue(st["aigefs_06z"].startswith("lagged 12 h"), st)
        self.assertEqual(U._standin(a.path, I06), 12)
        self.assertEqual(sorted(p.name for p in self.d.iterdir()), ["aifs_2026122506.npz", "aifsens_ep.npz", "aigefs.npz"])

    def test_retry_takes_the_fresh_run(self):
        a, e, s = self.feeds(ag=(12,))
        self.fetch((16, 51), a, e, s, gefs=False)
        a.posted.add(0)
        self.assertEqual(self.fetch((17, 1), a, e, s)["aigefs_06z"], "ok")
        self.assertEqual(U._standin(a.path, I06), 0)
        self.assertFalse(list(self.d.glob("*.standin")))


if __name__ == "__main__":
    unittest.main()

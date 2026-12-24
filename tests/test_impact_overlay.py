"""Which run the impact step works on when no date is given (scripts/live_impact_overlay.py).
    python -m unittest discover -s tests -v"""
import datetime as dt
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from scripts import build_dryness, live_impact_overlay as LI

TODAY = f"{dt.datetime.now(dt.timezone.utc):%Y%m%d}"
OLD = f"{dt.datetime.now(dt.timezone.utc) - dt.timedelta(days=1):%Y%m%d}"


class Pick(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.t = Path(t.name)
        (self.t / "live").mkdir()
        self.w = mock.Mock(return_value=[])
        for p in (mock.patch.object(LI, "LIVE", self.t / "live"), mock.patch.object(LI, "UPD", self.t / "updates"), mock.patch.object(LI, "write", self.w),
                  mock.patch.object(build_dryness, "dryness_for", lambda d: {"d30": None}), mock.patch.object(LI.C, "PROCESSED", self.t / "none")):
            p.start()
            self.addCleanup(p.stop)

    def run_with(self, *args):
        self.w.reset_mock()
        with mock.patch.object(sys, "argv", ["x", *args]):
            LI.main()
        return [c.args[0] for c in self.w.call_args_list]

    def upd(self, s, kind):
        p = self.t / "updates" / f"{s}_{kind}"
        p.mkdir(parents=True)
        (p / "meta_update.json").write_text(json.dumps({"status": "ok"}))

    def test_overnight(self):
        (self.t / "live" / OLD).mkdir()
        self.assertEqual(self.run_with(), [])                 # tonight's run failed: yesterday's map stays
        self.assertEqual(self.run_with(OLD), [OLD])           # on request it is redone
        (self.t / "live" / TODAY).mkdir()
        self.assertEqual(self.run_with(), [TODAY])

    def test_updates(self):
        self.assertEqual(self.run_with("update", "u20"), [])  # no update of any day
        for k in ("16z", "u20"):
            self.upd(OLD, k)
            self.assertEqual(self.run_with("update", k), [])
            self.assertEqual(self.run_with("update", k, OLD), [OLD])
            self.upd(TODAY, k)
            self.assertEqual(self.run_with("update", k), [TODAY])


if __name__ == "__main__":
    unittest.main()

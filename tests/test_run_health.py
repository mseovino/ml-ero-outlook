"""Run-health routing (2026-11-09 audit fixes). Standard library only:
    python -m unittest discover -s tests -v
Everything runs in a temporary folder; no archive, model or network is touched."""
import datetime as dt
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from scripts import live_archive, run_health as RH

OK = {"v2.0": "ok", "Model B (v2.0 base)": "ok", "v1.2": "ok"}
INIT = dt.datetime(2026, 11, 8)


class Status(unittest.TestCase):
    def test_complete(self):
        self.assertEqual(RH.status(OK, []), "COMPLETE")

    def test_warning_degrades(self):
        self.assertEqual(RH.status(OK, ["Day 1: something"]), "DEGRADED")

    def test_optional_failure_degrades(self):
        self.assertEqual(RH.status({**OK, "v1.2": "failed: x"}, []), "DEGRADED")

    def test_switched_off_is_not_a_failure(self):
        self.assertEqual(RH.status({**OK, "shadow": "skipped (switched off)"}, []), "COMPLETE")

    def test_required_failure_or_absence_is_invalid(self):
        self.assertEqual(RH.status({**OK, "v2.0": "failed: x"}, []), "INVALID")
        self.assertEqual(RH.status({"v2.0": "ok"}, []), "INVALID")


class Finalize(unittest.TestCase):
    def run_finalize(self, v20=None, mb=None, ai=None, comp=OK):
        with tempfile.TemporaryDirectory() as d:
            tmp, out = Path(d) / "tmp", Path(d) / "out"
            tmp.mkdir()
            (tmp / "meta.json").write_text("{}")
            if v20 is not None:
                (tmp / "meta_v20.json").write_text(json.dumps(v20))
            if mb is not None:
                (tmp / "meta_modelb20.json").write_text(json.dumps(mb))
            with mock.patch.object(RH, "save_latest"), mock.patch.object(RH, "enforce", return_value=False):
                live_archive.finalize(INIT, tmp, out, "t", dict(comp), ai or {}, [])
            return json.loads((out / "meta.json").read_text())["health"]

    def test_clean_run(self):
        h = self.run_finalize(v20={"input_warnings": []}, mb={"input_warnings": []}, ai={"aifs": "ok", "aigefs": "ok"})
        self.assertEqual((h["status"], h["warnings"]), ("COMPLETE", []))

    def test_v20_input_warning(self):
        h = self.run_finalize(v20={"input_warnings": ["Day 2: ECMWF missing"]})
        self.assertEqual(h["status"], "DEGRADED")
        self.assertIn("Day 2: ECMWF missing", h["warnings"])

    def test_legacy_warning_key_alone(self):  # a meta written by older code: only "warning"
        h = self.run_finalize(v20={"warning": "18Z/00Z HRRR incomplete; Stage A inputs degraded"})
        self.assertEqual(h["status"], "DEGRADED")
        self.assertEqual(len(h["warnings"]), 1)

    def test_hrrr_warning_not_listed_twice(self):  # current code writes both keys
        w = "18Z/00Z HRRR incomplete; Stage A inputs degraded"
        h = self.run_finalize(v20={"warning": w, "input_warnings": [f"Day 1: {w} (missing hours by run {{'00': 3}})"]})
        self.assertEqual(h["status"], "DEGRADED")
        self.assertEqual(len(h["warnings"]), 1)

    def test_modelb_warning(self):
        h = self.run_finalize(v20={}, mb={"input_warnings": ["Day 1: low-CAPE rule not applied (no ingredient file)"]})
        self.assertEqual(h["status"], "DEGRADED")
        self.assertEqual(len(h["warnings"]), 1)

    def test_ai_note(self):
        h = self.run_finalize(ai={"aifs": "ok", "aigefs": "12 of 31 members"})
        self.assertEqual(h["status"], "DEGRADED")
        self.assertEqual(h["warnings"], ["aigefs: 12 of 31 members"])

    def test_invalid_is_not_promoted(self):
        with tempfile.TemporaryDirectory() as d:
            tmp, out = Path(d) / "tmp", Path(d) / "out"
            tmp.mkdir()
            (tmp / "meta.json").write_text("{}")
            with mock.patch.object(RH, "save_latest"), mock.patch.object(live_archive.C, "OUTPUT", Path(d)):
                with self.assertRaises(RuntimeError):
                    live_archive.finalize(INIT, tmp, out, "t", {"v2.0": "failed: x"}, {}, [])
            self.assertFalse(out.exists())
            self.assertTrue((Path(d) / "failed_runs" / "20261108-t" / "meta.json").exists())


if __name__ == "__main__":
    unittest.main()

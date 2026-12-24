"""Restoring the saved state and the laptop's corrected reruns (scripts/cloud_state.py), and which archived runs are redone.
    python -m unittest discover -s tests -v
Everything runs in a temporary folder."""
import json
import tarfile
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from scripts import cloud_state as CS, live_impact_overlay as LI, shadow_hindcast as SH

FILES = {"output/live/20261129/meta_impactov.json": json.dumps({"written": "old"}), "output/live/20261129/day3_impactov.npz": "old",
         "output/live/20261129/day3_modelb20_fixed.npz": "old", "output/live/20261021/day1_impactov.npz": "old", "output/note.txt": "old"}


class Fixes(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.root, src = Path(t.name) / "root", Path(t.name) / "src"
        self.tar = Path(t.name) / "fixes.tar.gz"
        for n, x in FILES.items():
            (src / n).parent.mkdir(parents=True, exist_ok=True)
            (src / n).write_text(x)
        with tarfile.open(self.tar, "w:gz") as a:
            for n in FILES:
                a.add(src / n, arcname=n)
        self.root.mkdir()

    def saved(self, meta):
        p = self.root / "output/live/20261129"
        p.mkdir(parents=True)
        (p / "meta_impactov.json").write_text(meta)
        (p / "day3_impactov.npz").write_text("corrected")
        CS.unpack(self.tar, self.root, CS.corrected_already(self.root))
        return {n: (self.root / n).read_text() for n in FILES}

    def test_corrected_run_is_kept(self):
        got = self.saved(json.dumps({"wetness_corrected": True}))
        self.assertEqual(got["output/live/20261129/day3_impactov.npz"], "corrected")
        self.assertTrue(json.loads(got["output/live/20261129/meta_impactov.json"])["wetness_corrected"])
        for n in list(FILES)[2:]:      # everything else in the release still comes in
            self.assertEqual(got[n], "old", n)

    def test_uncorrected_or_unreadable_run_is_replaced(self):
        for i, meta in enumerate((json.dumps({"written": "x"}), "{broken")):
            with self.subTest(meta):
                self.root = self.root.parent / f"root{i}"
                self.root.mkdir()
                self.assertEqual(self.saved(meta)["output/live/20261129/day3_impactov.npz"], "old")

    def test_empty_folder(self):
        CS.unpack(self.tar, self.root, CS.corrected_already(self.root))
        self.assertEqual(len([p for p in self.root.rglob("*") if p.is_file()]), len(FILES))


class Redo(unittest.TestCase):
    """shadow_hindcast.run(): a corrected run is redone only while the correction is missing or one of its steps failed."""
    def redone(self, meta):
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            p = t / "live" / "20261129"
            p.mkdir(parents=True)
            np.savez(p / "day1_modelb20.npz", prob=np.zeros(2))
            np.savez(p / "day1_impactov.npz", prob=np.zeros(2))
            np.savez(t / "in.npz", **{"20261129_d30": np.zeros(2)})
            (t / "model.json").write_text("{}")
            import hashlib
            (p / "meta_impactov.json").write_text(json.dumps({"model_sha256": hashlib.sha256(b"{}").hexdigest(), **meta}))
            from scripts import impact_overlay
            with mock.patch.object(SH, "LIVE", t / "live"), mock.patch.object(SH, "INPUTS", t / "in.npz"), mock.patch.object(SH, "RESTEP", {}), \
                    mock.patch.object(impact_overlay, "MODEL", t / "model.json"), mock.patch.object(LI, "write") as w:
                real = np.load
                with mock.patch.object(np, "load", lambda f, *a, **k: _Eager(real(f, *a, **k))):
                    SH.run()
                return w.call_count

    def test_redo(self):
        self.assertEqual(self.redone({}), 1)
        self.assertEqual(self.redone({"wetness_corrected": True, "west_area": {"error": "no file"}}), 1)
        self.assertEqual(self.redone({"wetness_corrected": True, "west_area": {"applied": False, "reason": "before the start date"}}), 0)


class _Eager:
    """An npz read at once, so that Windows can remove the temporary folder."""
    def __init__(self, z):
        self.d, self.files = {k: z[k] for k in z.files}, z.files
        z.close()

    def __getitem__(self, k):
        return self.d[k]


if __name__ == "__main__":
    unittest.main()

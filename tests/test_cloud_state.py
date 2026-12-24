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


class Site(unittest.TestCase):
    """What gets published when part of the page build failed."""
    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.view, self.out = Path(t.name) / "output" / "viewer", Path(t.name) / "site"
        (self.view / "map").mkdir(parents=True)
        p = mock.patch.object(CS.C, "OUTPUT", Path(t.name) / "output")
        p.start()
        self.addCleanup(p.stop)

    def build(self, runs=2, page=True, classic=True):
        if runs is not None:
            (self.view / "map" / "inits.json").write_text(json.dumps({"runs": list(range(runs))}))
        if page:
            (self.view / "map" / "index.html").write_text("map")
        if classic:
            (self.view / "classic.html").write_text("old viewer")

    def test_whole(self):
        self.build()
        CS.site(self.out)
        self.assertEqual(sorted(p.relative_to(self.out).as_posix() for p in self.out.rglob("*") if p.is_file()),
                         [".nojekyll", "classic.html", "index.html", "map/index.html", "map/inits.json"])

    def test_old_viewer_failed(self):
        self.build(classic=False)
        CS.site(self.out)
        self.assertTrue((self.out / "map" / "index.html").is_file())
        self.assertFalse((self.out / "classic.html").exists())

    def test_no_map_nothing_published(self):
        for k in ({"runs": None}, {"runs": 0}, {"page": False}):
            for early in (False, True):
                with self.subTest(k, early=early):
                    for f in (self.view / "map").iterdir():
                        f.unlink()
                    self.build(**k)
                    self.assertRaises(SystemExit, CS.site, self.out, early)
                    self.assertFalse(self.out.exists())


class Export(unittest.TestCase):
    def test_one_bad_run(self):
        """The other runs are written, and the exit code says that something failed."""
        from scripts import map_export as ME
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            for s in ("20261222", "20261223", "20261224"):
                (t / "live" / s).mkdir(parents=True)
                (t / "live" / s / "day1_modelb20.npz").write_text("")

            def export(s):
                if s == "20261223":
                    raise ValueError("test: a damaged run")
                return {"days": {"1": {}}}, False
            with mock.patch.object(ME, "LIVE", t / "live"), mock.patch.object(ME, "EARLY", t / "none"), mock.patch.object(ME, "OUT", t / "map"), \
                    mock.patch.object(ME, "export_cached", export), mock.patch.object(ME, "run_health", lambda s: None), mock.patch.object(ME.traceback, "print_exc"):
                with self.assertRaises(SystemExit) as e:
                    ME.main()
            self.assertIn("20261223", str(e.exception))
            self.assertEqual([r["init"] for r in json.loads((t / "map" / "inits.json").read_text())["runs"]], ["20261224", "20261222"])
            self.assertTrue((t / "map" / "index.html").is_file())


class _Eager:
    """An npz read at once, so that Windows can remove the temporary folder."""
    def __init__(self, z):
        self.d, self.files = {k: z[k] for k in z.files}, z.files
        z.close()

    def __getitem__(self, k):
        return self.d[k]


if __name__ == "__main__":
    unittest.main()

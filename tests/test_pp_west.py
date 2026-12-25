"""PP v5.5, western rules (VALIDATION 293).
    python -m unittest tests.test_pp_west"""
import datetime as dt
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from ero import grid
from scripts import pp_live, pp_west
from scripts.s124_pp import pp_v5

L = grid.land_mask()
Z = np.zeros_like(L)


def spot(lat, lon, r=0):
    """Boxes within r boxes of a point."""
    i, j = np.unravel_index(np.argmin((grid.LAT2D - lat) ** 2 + (grid.LON2D - lon) ** 2), L.shape)
    g = Z.copy()
    g[max(i - r, 0):i + r + 1, max(j - r, 0):j + r + 1] = True
    return g & L


def run(warned, serious=Z, **k):
    return pp_v5(warned | serious, warned | serious, Z, Z, serious, serious, **k)[1]


class PPWest(unittest.TestCase):
    def test_lone_rescue_in_the_west_is_no_moderate(self):
        w, s = spot(32.25, -111, 1), spot(32.25, -111)
        assert (run(w, s) >= 3).any()                                   # v5.4
        assert not (run(w, s, firm=Z, areal=Z) >= 3).any()              # v5.5: nothing else near it
        assert (run(w, s, firm=s, areal=Z) >= 3).any()                  # a second report, or one that describes several rescues

    def test_east_does_not_change(self):
        w, s = spot(36, -90, 1), spot(36, -90)
        assert (run(w, s) == run(w, s, firm=Z, areal=Z)).all()

    def test_very_widespread_warnings_make_a_moderate_in_the_west_only(self):
        west, east = spot(34, -111, 5), spot(34, -90, 5)
        assert not (run(west) >= 3).any() and (run(west, firm=Z, areal=Z) >= 3).any()
        assert (run(east) == run(east, firm=Z, areal=Z)).all()      # the East has its own density rule since v5.1

    def test_areal_warnings_draw_a_slight_but_no_moderate(self):
        c = run(Z, firm=Z, areal=spot(47, -122.5, 4) & pp_west.PNW)
        assert (c == 2).any() and not (c >= 3).any()

    def test_firm_reports(self):
        one, many = "One individual rescued on Alamo Wash.", "Multiple water rescues along the Rio Ruidoso."
        assert not pp_west.firm([32.2], [-111.0], [one]).any()
        assert pp_west.firm([33.3], [-105.6], [many]).any()
        assert pp_west.firm([32.2, 32.3], [-111.0, -111.1], [one, one]).any()
        assert not pp_west.firm([32.2, 32.2], [-111.0, -111.0], [one, one]).any()     # the same event reported twice
        assert not pp_west.firm([], [], []).any()

    def test_rebuild_is_saved_in_parts_newest_first(self):
        today, asked = dt.datetime.now(dt.timezone.utc).date(), []

        def build(days):
            asked.append(days)
            if len(asked) == 2:
                raise RuntimeError("IEM does not answer")
            return {v: dict(cat=np.zeros(L.shape, np.uint8), status="final", source="final", pp_version=pp_live.PP_VERSION) for v in days}

        with tempfile.TemporaryDirectory() as t, mock.patch.multiple(pp_live, OUT=Path(t), ARCHIVE_START=today - dt.timedelta(days=40), build=build, keep_s137_inputs=lambda: None,
                                                                    log_d45=lambda *a: None):
            with self.assertRaises(RuntimeError):
                pp_live.main()
            assert len(list(Path(t).glob("*.npz"))) == pp_live.CHUNK and min(asked[0]) > max(asked[1])
            pp_live.main()
            assert max(asked[2]) == max(asked[1])                       # the next run goes on where this one stopped


if __name__ == "__main__":
    unittest.main()

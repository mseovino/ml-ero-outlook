"""Deploy section 36c: add the cool-season West low-rate map (full-data fit on truth v2w, lower only, Oct-May) to the
live models/lowrate_cal.json (scripts/live_modelb.lowrate applies "seasonal" maps after the regional ones).
    V2A_TAG=2run python -m scripts.deploy_s36c
"""
import os

os.environ.setdefault("V2A_TAG", "2run")

import datetime as dt
import hashlib
import json

import numpy as np

from ero import config as C

COOL = [10, 11, 12, 1, 2, 3, 4, 5]


def main():
    from scripts.early_detect import CACHE
    from scripts.lowrate_cal import fit_map, regime
    from scripts.ne_analogs import frame
    from scripts.truth_v2w_cool import REPORT
    from scripts.truth_v2w_maps import truth_labels
    assert "VERDICT: adopt the cool-season West map" in REPORT.read_text(encoding="utf-8"), "section 36c did not adopt"
    fr = frame()
    yw, _ = truth_labels("ufvs_v2w_masked", np.load(CACHE))
    fr["label"] = yw[fr.k.values]
    maps = {}
    for day in (1, 2, 3):
        d = fr[(fr.day == day) & (fr.p_v20 >= 0.05) & (fr.region == "WEST") & fr.month.isin(COOL)]
        d = d[regime(day, d).to_numpy()]
        maps[str(day)] = list(fit_map(d.p_v20.values, d.label.values, d.valid.values))
    mp = C.MODELS / "lowrate_cal.json"
    cfg = json.loads(mp.read_text())
    cfg["seasonal"] = {"WEST": {"months": COOL, "maps": maps, "truth": "ufvs_v2w_masked", "section": "36c",
                                "deployed_utc": dt.datetime.now(dt.timezone.utc).isoformat()}}
    mp.write_text(json.dumps(cfg, indent=1))
    print(f"deployed 36c WEST Oct-May maps {maps} -> {mp} sha256 {hashlib.sha256(mp.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()

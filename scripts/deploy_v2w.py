"""Deploy the section 36b winner: full-data low-rate maps over the unchanged live v2.0 -> models/lowrate_cal.json with
"live": true (scripts/live_modelb.py applies it to the live v2.0, Days 1-3). Runs only if section 36b adopted one.
(a) R-all maps fitted with truth-v2w labels; (b) R-east maps (East labels are the same in both truths).
    V2A_TAG=2run python -m scripts.deploy_v2w
"""
import os

os.environ.setdefault("V2A_TAG", "2run")

import datetime as dt
import hashlib
import json
import re

from ero import config as C


def main():
    from scripts.early_detect import CACHE
    from scripts.lowrate_cal import CANDS, K, full_maps
    from scripts.ne_analogs import frame
    from scripts.truth_v2w_maps import REPORT, truth_labels
    import numpy as np
    m = re.search(r"VERDICT: adopt (a: R-all v2w|b: R-east)", REPORT.read_text(encoding="utf-8"))
    assert m, "section 36b did not adopt a candidate"
    name = "R-all" if m.group(1).startswith("a") else "R-east"
    fr = frame()
    if name == "R-all":
        yw, _ = truth_labels("ufvs_v2w_masked", np.load(CACHE))
        fr["label"] = yw[fr.k.values]
    maps = full_maps(fr)
    mp = C.MODELS / "lowrate_cal.json"
    mp.write_text(json.dumps({"candidate": name, "groups": list(CANDS[name]), "lower_only": name == "R-east",
                              "maps": maps, "K": K, "truth": "ufvs_v2w_masked" if name == "R-all" else "ufvs_v2_masked",
                              "section": "36b", "deployed_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
                              "live": True}, indent=1))
    print(f"deployed {name} -> {mp} sha256 {hashlib.sha256(mp.read_bytes()).hexdigest()}")
    print("maps: " + "; ".join(f"{k} {a:+.2f},{b:.2f}" for k, (a, b) in maps.items() if k.split('_')[1] in CANDS[name]))


if __name__ == "__main__":
    main()

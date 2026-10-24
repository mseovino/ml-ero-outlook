"""Corrected reruns of archived live runs, for display only (the archive itself is never modified, and live scoring
keeps using what was issued). Each entry names an init and the reason; for that init the Model B first-guess
pipeline is rerun with the current code from the archived v1.2 / v2.0 grids for every base present (first guess and
the dryness / ECMWF shadows), and saved next to the originals as day{N}_modelb{sfx}_fixed.npz/.png plus
meta_modelb{sfx}_fixed.json (with the reason). The viewer shows a _fixed file in place of the original, labelled.
Runs in the cloud workflow before the viewer; entries already applied are skipped.
    python -m scripts.live_fixes
"""
import datetime as dt
import json
import shutil
import tempfile
from pathlib import Path

from ero import config as C

LIVE = C.OUTPUT / "live"
FIXES = {
    # applied on the laptop (full rebuild) and shipped through the "fixes" release; the cloud only skips it
    "20261021": "corrected rerun: NOAA's AIGEFS 00Z run was not produced and the AIFS ENS arrived late; rebuilt with the "
                "AIFS ENS 00Z and AIGEFS 18Z (previous run, shifted) plus the 2026-10-21 fixes",
    "20261024": "corrected rerun: the first live HFA run built without its GEFS inputs (a setup step was missing in the live code; fixed 2026-10-24) - HRRR-vs-GEFS placement and forecast-antecedent inputs were zero",
}
BASES = {"v20": "20", "v20d": "20d", "v20ec": "20ec", "v20ens": "20ens"}


def apply(init_s, reason):
    from scripts.live_modelb import run
    src = LIVE / init_s
    if not src.exists():
        return f"{init_s}: not archived here"
    done = []
    for base, sfx in BASES.items():
        if not (src / f"day1_{base}.npz").exists() or (src / f"meta_modelb{sfx}_fixed.json").exists():
            continue
        with tempfile.TemporaryDirectory() as t:
            run(dt.datetime.strptime(init_s, "%Y%m%d"), Path(t), v12_dir=src, v20_dir=src, base=base)
            for f in Path(t).glob(f"day*_modelb{sfx}.*"):
                shutil.copy2(f, src / f"{f.stem}_fixed{f.suffix}")
            meta = json.loads((Path(t) / f"meta_modelb{sfx}.json").read_text())
        meta["fix_reason"] = reason
        meta["fix_applied_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()
        (src / f"meta_modelb{sfx}_fixed.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
        done.append(base)
    return f"{init_s}: fixed {done or 'nothing new'}"


def main():
    for init_s, reason in FIXES.items():
        try:
            print(apply(init_s, reason), flush=True)
        except Exception as e:
            print(f"{init_s}: FAILED {e}", flush=True)


if __name__ == "__main__":
    main()

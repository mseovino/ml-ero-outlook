"""Pack / unpack what the nightly pipeline needs between runs (GitHub Actions; see .github/workflows/nightly.yml).

Static bundle (changes only when a model is deployed): models/ and six small fixed inputs.
Rolling state (carried night to night): past live runs and shadows, the daily Stage IV cell archive (dryness), the
UFVS / FFW / precipitation-type files the scoring and viewer reuse, WPC cycle grids, and the last few HREF captures.
Inventory from a traced run plus a from-scratch rerun of 2026-10-18 that reproduced all 135 output arrays exactly.

    python -m scripts.cloud_state pack-static OUT.tar.gz
    python -m scripts.cloud_state pack-state OUT.tar.gz
    python -m scripts.cloud_state unpack IN.tar.gz
    python -m scripts.cloud_state unpack-fixes IN.tar.gz   # laptop reruns; keeps runs corrected in the cloud since then
    python -m scripts.cloud_state site OUTDIR        # the map, the older image viewer and its images, for the public site
"""
import datetime as dt
import json
import re
import shutil
import sys
import tarfile
from pathlib import Path

from ero import config as C

ROOT = C.ROOT
STATIC_FILES = ["data/processed/atlas14_100yr.npz", "data/processed/landmask.npy", "data/processed/state_grid.npz",
                "data/processed/wpc_ero_d15.npz", "data/processed/stage4/ari5_empirical_forward_fit20240531.npz",
                "data/processed/stage4/hrap_latlon.npz", "data/processed/urban_frac.npz",  # urban: section 56
                "data/processed/cpc_soil_clim.npz",  # CPC soil moisture climatology: section 97 shadow
                "data/processed/st4_q2_filled.npz"]  # 2-yr daily Stage IV cell-mean: section 117 relative QPF
STATIC_DIRS = ["models"]
STATE_FILES = ["data/processed/st4_cell_daily.npz", "data/processed/stage4_quarantine.log"]
STATE_DIRS = ["output/live", "output/modelb_shadow", "output/impact_shadow", "data/raw/ufvs", "data/raw/ufvs_prelim",
              "data/processed/ffw_live", "data/processed/wpc_cycles", "output/updates",
              "data/processed/pp_live",  # practically perfect ERO per finished day (scripts/pp_live.py; display only)
              "data/processed/stage4/quarantine"]  # quarantined Stage IV files (rare, kept for diagnosis)
RECENT_DIRS = {"data/processed/ptype": 21, "data/processed/href": 3, "data/processed/refs": 3, "data/processed/rrfs": 4,  # only files dated within N days
               # the 00Z run's per-run inputs, so a later same-day update (scripts/live_update.py) can reuse them
               **{d: 2 for d in ("data/gefs", "data/ai", "data/processed/sev5_inputs", "data/processed/gefs_refcst_ingr", "data/processed/ingr_inputs",
                                 "data/processed/d45_inputs", "data/processed/v14_live", "data/processed/ffg",
                                 "data/processed/aifs_single", "data/processed/mrms",
                                 "data/processed/dryness",
                                 "data/processed/v2a_live_2run", "data/processed/hrrr_live")},
               "data/processed/v20_inputs_live_2run": 400,  # ~0.3 MB/run; QPF / FFG ratios for the 2027-03-31 re-check (VALIDATION 174b)
               "data/processed/stage4": 10}  # Stage A antecedent (D-2..D-4) + practically perfect rain check (pp_live, final at +6 d)
DATE = re.compile(r"(20\d{6})")


def _recent(path, days):
    m = DATE.search(path.name)
    return m is None or dt.datetime.strptime(m.group(1), "%Y%m%d").date() >= dt.date.today() - dt.timedelta(days=days)


def _files(files, dirs, recent=None):
    out = [ROOT / f for f in files if (ROOT / f).is_file()]
    for d in dirs:
        out += [p for p in (ROOT / d).rglob("*") if p.is_file() and ".partial" not in p.as_posix()]
    for d, days in (recent or {}).items():
        out += [p for p in (ROOT / d).glob("*") if p.is_file() and _recent(p, days)]
    out += [p for p in (ROOT / "output" / "viewer").glob("*/wpc08z.npz")] if dirs is STATE_DIRS else []
    return sorted(set(out))


def pack(out, files):
    with tarfile.open(out, "w:gz") as t:
        for p in files:
            t.add(p, arcname=p.relative_to(ROOT).as_posix())
    print(f"packed {len(files)} files, {Path(out).stat().st_size / 1e6:.1f} MB -> {out}")


def unpack(src, root=ROOT, skip=lambda name: False):
    with tarfile.open(src) as t:
        m = [x for x in t.getmembers() if not skip(x.name)]
        t.extractall(root, members=m, filter="data")  # "data" filter refuses absolute paths, .. and links outside ROOT
        left = len(t.getmembers()) - len(m)
    print(f"unpacked {len(m)} files from {src}" + (f"; {left} kept as saved" if left else ""))


def corrected_already(root=ROOT):
    """Test for the fixes release: True for the impact files of an archived run whose saved copy already has the correction
    of scripts/shadow_hindcast.py (the release holds the files from before it)."""
    done = set()
    for f in (root / "output" / "live").glob("*/meta_impactov.json"):
        try:
            if json.loads(f.read_text(encoding="utf-8")).get("wetness_corrected"):
                done.add(f.parent.name)
        except (OSError, ValueError):
            pass
    def skip(name):
        p = name.replace("\\", "/").removeprefix("./").split("/")
        return len(p) == 4 and p[:2] == ["output", "live"] and p[2] in done and "impactov" in p[3]
    return skip


# the site's front page: straight to the interactive map (2026-12-23; before, the image viewer was the front page)
FRONT = ('<!doctype html><html lang="en"><head><meta charset="utf-8"><title>Excessive Rainfall First Guess</title>'
         '<meta http-equiv="refresh" content="0; url=map/"><script>location.replace("map/" + location.hash)</script></head>'
         '<body><a href="map/">Excessive Rainfall First Guess</a></body></html>')


def site(outdir, map_only=False):
    """Copy the viewer page and every image it references into outdir (public site).
    map_only (the early run, which builds no viewer): outdir already holds the published site; only map/ is replaced."""
    view = C.OUTPUT / "viewer"
    try:
        n = len(json.loads((view / "map" / "inits.json").read_text(encoding="utf-8"))["runs"])
    except (OSError, ValueError, KeyError):
        n = 0
    if not n or not (view / "map" / "index.html").is_file():
        raise SystemExit("site: no map was built; nothing published, the site stays as it is")
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    if map_only:
        _site_map(view / "map", out)
        print(f"site: map only -> {out} (viewer page kept from the published site)")
        return
    f = view / "classic.html"   # the older image viewer; the site itself is map/, and goes out without it if it failed
    html = f.read_text(encoding="utf-8") if f.is_file() else ""
    refs = sorted(set(re.findall(r'"(\d{8}/[^"]+\.png)"', html)) | set(re.findall(r'(?:src|href)="([\w./-]+\.png)"', html)))
    n = 0
    for r in refs:
        if (view / r).is_file():
            (out / r).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(view / r, out / r)
            n += 1
    if html:
        (out / "classic.html").write_text(html, encoding="utf-8")
    (out / "index.html").write_text(FRONT, encoding="utf-8")
    _site_map(view / "map", out)
    (out / ".nojekyll").write_text("")
    print(f"site: map/ + classic.html + {n} of {len(refs)} referenced images -> {out}")


def _site_map(mp, out):
    """Interactive map (scripts/map_export.py): page + per-run JSON."""
    if (mp / "index.html").is_file():
        (out / "map").mkdir(exist_ok=True)
        for f in [mp / "index.html", *mp.glob("*.json")]:
            if f.is_file():
                shutil.copy2(f, out / "map" / f.name)


def prune(names, newest=14):
    """State snapshots that may be deleted: all but the newest 14 and the first one of every week (Monday to Sunday, UTC).
    Until 2026-12-24 only the newest 14 were kept, about a day and a half of the only complete archive."""
    out, weeks = [], set()
    old = sorted(n for n in names if n.startswith("state-"))[:-newest]
    for n in old:
        try:
            wk = dt.datetime.strptime(n[6:14], "%Y%m%d").isocalendar()[:2]
        except ValueError:
            continue   # not a name this rule knows: leave it alone
        if wk in weeks:
            out.append(n)
        weeks.add(wk)
    return out


if __name__ == "__main__":
    if sys.argv[1:] == ["prune-list"]:   # names on stdin, names to delete on stdout
        print("\n".join(prune(sys.stdin.read().split())))
        raise SystemExit
    cmd, arg = sys.argv[1], sys.argv[2]
    if cmd == "pack-static":
        pack(arg, _files(STATIC_FILES, STATIC_DIRS))
    elif cmd == "pack-state":
        pack(arg, _files(STATE_FILES, STATE_DIRS, RECENT_DIRS))
    elif cmd == "unpack":
        unpack(arg)
    elif cmd == "unpack-fixes":   # after the state: files of runs corrected since then stay
        unpack(arg, skip=corrected_already())
    elif cmd == "site":
        site(arg)
    elif cmd == "site-map":
        site(arg, map_only=True)
    else:
        raise SystemExit(__doc__)

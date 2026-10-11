"""Fill the days missing from WPC's vday1 UFVS GeoJSON with the identical vday2-5 copies WPC also publishes.

Validation (scripts/check_vday_copies.py): on 30 dates with vday1 files, the vday2 copy was byte-identical 30/30,
vday3 29/30, vday4 29/29, vday5 28/30; the few bad copies (e.g. north-south flipped grids) put their ST4 exceedances
over little Stage IV rain. Rule per missing date and layer: take the content that the most vday2-5 copies agree on
(ties -> lowest vday); then require the ST4 layers' Stage IV plausibility score >= 25 mm (mean 24-h Stage IV under
the observed cells), else reject the date. Writes the chosen files into data/raw/ufvs/ (only where vday1 is absent,
never overwriting) and a provenance record data/raw/ufvs/filled_from_vday.json.
"""
import datetime as dt
import hashlib
import json
from collections import Counter

import numpy as np

from ero import config as C, ufvs
from scripts.check_vday_copies import fetch, raster, st4_score

MIN_ST4_MM = 25.0


def recover_date(d):
    """Apply the rule to one date (only layers whose vday1 file is absent). Returns a provenance dict."""
    s = d.isoformat()
    chosen = {}
    for layer in ufvs.LAYERS:
        if (ufvs.RAW_DIR / f"{layer}_{d:%Y%m%d}.geojson").exists():
            continue
        copies = {k: fetch(layer, d, k) for k in (2, 3, 4, 5)}
        copies = {k: p for k, p in copies.items() if p is not None}
        if not copies:
            continue
        h = {k: hashlib.sha256(p.read_bytes()).hexdigest() for k, p in copies.items()}
        top, votes = Counter(h.values()).most_common(1)[0]
        k = min(kk for kk, hh in h.items() if hh == top)
        chosen[layer] = (k, copies[k], votes, len(copies))
    if not chosen:
        print(f"{s}: no copies", flush=True)
        return {"status": "no copies found"}
    st4_paths = {L: chosen[L][1] for L in ("ST4gFFG", "ST4gARI") if L in chosen}
    obs = raster(st4_paths)
    score = st4_score(obs, d) if obs.any() else np.nan
    if obs.any() and not (score >= MIN_ST4_MM):
        print(f"{s}: REJECTED (Stage IV score {score:.1f} mm)", flush=True)
        return {"status": f"rejected: ST4 plausibility {score:.1f} mm < {MIN_ST4_MM}",
                "layers": {L: {"vday": k, "agree": f"{v}/{n}"} for L, (k, _, v, n) in chosen.items()}}
    for L, (k, p, v, n) in chosen.items():
        (ufvs.RAW_DIR / f"{L}_{d:%Y%m%d}.geojson").write_bytes(p.read_bytes())
    print(f"{s}: filled ({', '.join(f'{L} v{k} {v}/{n}' for L, (k, _, v, n) in chosen.items())}; "
          f"Stage IV score {score:.1f} mm)", flush=True)
    return {"status": "filled", "st4_score_mm": None if np.isnan(score) else round(score, 1),
            "layers": {L: {"vday": k, "agree": f"{v}/{n}"} for L, (k, _, v, n) in chosen.items()}}


def record(d, info):
    """Append one date's provenance to data/raw/ufvs/filled_from_vday.json."""
    f = ufvs.RAW_DIR / "filled_from_vday.json"
    prov = json.loads(f.read_text()) if f.exists() else {}
    prov[d.isoformat()] = info
    f.write_text(json.dumps(prov, indent=1), encoding="utf-8")


def main():
    missing = [ln.split(",")[0] for ln in (C.OUTPUT / "ufvs_missing_dates.csv").read_text().splitlines()[1:]]
    prov = {}
    for s in missing:
        prov[s] = recover_date(dt.date.fromisoformat(s))
    (ufvs.RAW_DIR / "filled_from_vday.json").write_text(json.dumps(prov, indent=1), encoding="utf-8")
    st = Counter(v["status"].split(":")[0] for v in prov.values())
    print("\nsummary:", dict(st))


if __name__ == "__main__":
    main()

"""Runtime / publication record of one live Days 2-3 afternoon update (T1+Q, sections 87/87b): reads only the archived
update (output/updates/<D>_u20) and, optionally, the published map JSON, and rechecks independently of the run's own
asserts: Q ran before doctrine, Q table hash, doctrine / HIGH gate invariants, and that the public fg_u20 grid and
category outlines are exactly what the archived probabilities give. Writes nothing.
    python -m scripts.u20_record YYYY-MM-DD [published_map.json]
"""
import datetime as dt
import hashlib
import json
import sys

import numpy as np

from ero import config as C, grid


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main(d, map_json=None):
    from scripts import live_update20 as U
    s = f"{d:%Y%m%d}"
    out = U.UPD / f"{s}_u20"
    mu = json.loads((out / "meta_update.json").read_text())
    mb = json.loads((out / "meta_modelb20.json").read_text())
    L = grid.land_mask()
    ok = True
    print(f"Afternoon update record, init {s} ({out.relative_to(C.ROOT)})")
    print(f"meta_update: status {mu.get('status')}; max_prob {mu.get('max_prob')}; invariants {mu.get('invariants')}")
    qs, ql = mu.get("qmap_sha256"), sha(U.QMAP)
    print(f"Q table: meta qmap_sha256 {qs}; {U.QMAP.relative_to(C.ROOT)} here {ql}: {'match' if qs == ql else 'MISMATCH'}")
    ok &= mu.get("status") == "ok" and qs == ql
    for k in sorted(mu):
        if k not in ("max_prob", "invariants", "status", "qmap_sha256"):
            print(f"  meta {k}: {str(mu[k])[:200]}")
    probs = {}
    for day in (2, 3):
        f = out / f"day{day}_modelb20.npz"
        z = np.load(f)
        prob, cat, capped = z["prob"], z["cat"], z["capped"].astype(bool)
        probs[day] = prob
        md = mb["days"][str(day)]
        q_order = "Q (" in (md["lowrate_map"] or "") and (md["doctrine_gate"] or "").startswith("G-conv")
        v = {"governed_above_0.39": int((capped & L & (prob > 0.39 + 1e-6)).sum()),
             "high_category_mismatch": int(((prob >= 0.70) != (cat == 4))[L].sum()),
             "high_not_gated": int((L & (prob >= 0.70)).sum()) - md["modelb_high_cells"],
             "high_while_ineligible": 0 if md["high_eligible"] else int((L & (prob >= 0.70)).sum())}
        rec = (mu.get("invariants") or {}).get(str(day))
        same = rec is not None and v.items() >= rec.items()
        ok &= q_order and not any(v.values()) and same
        print(f"day {day}: {f.name} sha256 {sha(f)}")
        print(f"  low-rate/Q: {md['lowrate_map']}\n  doctrine: {md['doctrine_gate']}")
        print(f"  order low-rate -> Q -> doctrine: {q_order}; recheck {v}; equals the run's own record: {same}")
        print(f"  max {float(prob[L].max()):.3f}; governed cells {int((capped & L).sum())}; categories "
              + ", ".join(f"{n} {int(((cat == c) & L).sum())}" for c, n in ((1, "MRGL"), (2, "SLGT"), (3, "MDT"), (4, "HIGH"))))
    if map_json:
        from scripts import map_export as M
        D = json.load(open(map_json, encoding="utf-8"))
        print(f"published map {map_json}: init {D.get('init', s)}, sha256 {hashlib.sha256(open(map_json, 'rb').read()).hexdigest()}")
        for day in (2, 3):
            pub = D["days"][str(day)]["fields"].get("fg_u20")
            if pub is None:
                print(f"  day {day}: no fg_u20 field published")
                ok = False
                continue
            mine = M.field("fg_u20", np.where(L, probs[day].astype(float), np.nan))
            g_eq = pub["grid"] == mine["grid"]
            lines = M.lines(np.where(L, probs[day].astype(float), 0.0))
            l_eq = json.loads(json.dumps(lines)) == pub.get("lines")
            ok &= g_eq and l_eq
            byc = {c: sum(1 for x in pub.get("lines", []) if x["properties"]["cat"] == c) for c in (1, 2, 3, 4)}
            print(f"  day {day}: published grid == archived probabilities: {g_eq}; published outlines == outlines of the "
                  f"archived probabilities: {l_eq}; outline features by category {byc}")
    print(f"RECORD {s}: {'PASS' if ok else 'FAIL'}")


if __name__ == "__main__":
    main(dt.date.fromisoformat(sys.argv[1]), sys.argv[2] if len(sys.argv) > 2 else None)

"""Section 190: does wet ground separate Pacific Northwest cool-season PP SLGT+ cases? GEFSv12 reforecast control, Day 3, Oct-May 2007-2019,
vs PP v5-hist (inputs pulled by scripts/s189_soil_gate.py pull).
    python -m scripts.s190_pnw_soil"""
import glob
import json

import numpy as np


def region():
    m = json.load(open("models/impact_overlay.json"))
    land = np.array(m["cell_region"], object).reshape(m["grid"]).astype(str) != ""
    i, j = np.indices(land.shape)
    return land & (50 - .5 * i >= 45) & (-125 + .5 * j <= -120)


def table():
    R, z = region(), np.load("data/processed/pp_v5hist.npz")
    PD, F = dict(zip(map(str, z["dates"]), z["cat"])), {}
    for f in sorted(glob.glob("data/processed/s189_refcst/*.npz")):
        with np.load(f) as q:
            for k in q.files:
                d, n = k.split("_")
                if n != "cape":
                    F.setdefault(d, {})[n] = q[k]
    V = sorted(d for d, x in F.items() if "soil" in x and "apcp" in x and d in PD)
    S = np.stack([F[d]["soil"] for d in V])
    Q = {p: np.nanpercentile(S, p, axis=0) for p in (60, 70, 80)}
    A = []
    for d in V:
        x, pp = F[d], np.where(PD[d] > 4, 0, PD[d])
        k = R & (x["apcp"] / 25.4 >= 1.0) & np.isfinite(x["soil"]) & np.isfinite(Q[70])
        if k.any():
            y, mo = int(d[:4]), int(d[4:6])
            A.append(np.column_stack([np.full(k.sum(), int(d)), np.full(k.sum(), y + (mo >= 10)), np.full(k.sum(), mo), x["apcp"][k] / 25.4, pp[k]]
                                     + [x["soil"][k] >= Q[p][k] for p in (60, 70, 80)]))
    print("days", len(V), "region cells", R.sum(), "no soil", int((R & np.isnan(Q[70])).sum()))
    return np.concatenate(A)


def main():
    A = table()

    def one(lab, q, col=6, cat=2, boot=False):
        B = A[q]
        w, h = B[:, col] == 1, B[:, 4] >= cat
        a, b = h[~w].mean() if (~w).any() else np.nan, h[w].mean() if w.any() else np.nan
        s = f"{lab:34s} not wet {a:6.2%} of {(~w).sum():5d} | wet {b:6.2%} of {w.sum():5d} | ratio {a / b if b else np.nan:.2f} | hits on wet {h[w].sum()}/{h.sum()} = {h[w].sum() / max(h.sum(), 1):.0%} | storm days with hits {len(np.unique(B[h, 0]))}"
        if boot:
            ys, r = np.unique(B[:, 1]), []
            n = np.array([[(~w & (B[:, 1] == y)).sum(), (h & ~w & (B[:, 1] == y)).sum(), (w & (B[:, 1] == y)).sum(), (h & w & (B[:, 1] == y)).sum()] for y in ys])
            for sd in (0, 1):
                g = np.random.default_rng(sd)
                t = np.array([n[g.integers(0, len(ys), len(ys))].sum(0) for _ in range(2000)], float)
                x = (t[:, 1] / t[:, 0]) / np.where(t[:, 3] > 0, t[:, 3] / t[:, 2], np.nan)
                r.append(np.nanpercentile(x, 97.5))
            k = n[(n[:, 1] + n[:, 3]) > 0]
            low = (k[:, 1] / np.maximum(k[:, 0], 1) < k[:, 3] / np.maximum(k[:, 2], 1)).sum()
            s += f"\n    upper bounds {r[0]:.2f} / {r[1]:.2f}; not-wet lower in {low} of {len(k)} seasons with hits"
            s += "\n    per season (year ending): " + " ".join(f"{int(y)}:{c[1]}/{c[0]} v {c[3]}/{c[2]}" for y, c in zip(ys, n) if c[1] + c[3])
        print(s)
    al = np.ones(len(A), bool)
    one("PRIMARY SLGT+, 70th pct", al, boot=True)
    one("MRGL+, 70th", al, cat=1, boot=True)
    one("SLGT+, 60th", al, 5)
    one("SLGT+, 80th", al, 7)
    one("SLGT+, 70th, rain >= 1.5 in", A[:, 3] >= 1.5)
    one("SLGT+, 70th, rain >= 3 in", A[:, 3] >= 3)
    one("SLGT+, 70th, Oct-Dec", A[:, 2] >= 10)
    one("SLGT+, 70th, Jan-May", A[:, 2] <= 5)


if __name__ == "__main__":
    main()

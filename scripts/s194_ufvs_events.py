"""Section 194: the West Days 4-5 change against UFVS and event by event (VALIDATION.md 194).
    python -m scripts.s194_ufvs_events pull DIR 20261014 20261028   (parts, then:)
    python -m scripts.s194_ufvs_events DIR"""
import datetime as dt
import glob
import sys

import numpy as np
from scipy import ndimage as ndi

from scripts.s193_slight_line import COOL, load

ST = np.ones((3, 3))


def pull(D, a, b):
    """UFVS (full, frozen-precipitation mask) for valid days a..b (YYYYMMDD) -> DIR/ufvs_<a>.npz; run parts side by side."""
    from ero import ufvs
    from scripts.score_live import truths
    a, b = (dt.datetime.strptime(x, "%Y%m%d").date() for x in (a, b))
    ufvs.download(a, b, workers=4)
    o = {}
    for k in range((b - a).days + 1):
        v = a + dt.timedelta(days=k)
        t = truths(v)
        if t is not None:
            o[f"{v:%Y%m%d}"] = np.asarray(t[0]).astype(np.uint8)
    np.savez_compressed(f"{D}/ufvs_{a:%Y%m%d}.npz", **o)
    print(a, b, len(o), "days")


def ufvs_this_season(D):
    o = {}
    for f in glob.glob(f"{D}/ufvs_2026*.npz"):
        with np.load(f) as z:
            o.update({int(k): z[k] for k in z.files})
    return o


def main(D):
    F, P, F2, P2, REG = load(D)
    W = REG["Pacific rest"] | REG["WEST other"]
    pnw = (np.load(f"{D}/live_45.npz")["land"]) & ~np.any(list(REG.values()), 0)
    q = np.load("data/processed/s188_preds.npz")
    U = {}
    for v in np.unique(q["v"]):
        s = q["v"] == v
        g = np.full(W.size, np.nan)
        g[q["cell"][s]] = q["yo"][s]
        U[int(v)] = g.reshape(W.shape)
    U2 = ufvs_this_season(D)
    print("UFVS days this season", len(U2))
    ok = {1: [], 2: [], 3: []}
    for lab, f, p, u in (("last season", {k: v for k, v in F.items() if k[0] // 100 % 100 in COOL}, P, U), ("this season", F2, P2, U2)):
        add, rel, E = [], {}, []
        for k in sorted(k for k in f if k[1] in (4, 5)):
            g, y = f[k], (p[k[0]] >= 2) & (p[k[0]] <= 4) & W
            h = np.where(W & (g >= .05) & (g < .40), np.clip(g * 1.5, .05, .39), g)
            a, b = (g >= .15) & W, (h >= .15) & W
            if k[0] in u:
                add.append((k[0], u[k[0]][b & ~a]))
                for r, R in list(REG.items()) + [("PNW", pnw)]:
                    for n, m in (("SLGT", (g >= .15) & (g < .395)), ("MDT+", g >= .395)):
                        rel.setdefault((r, n), []).append(u[k[0]][m & R])
            if max(a.sum(), b.sum(), y.sum()) >= 8:
                Y = ndi.binary_dilation(y, ST, 2)

                def nc(x):
                    hit, miss = (x & Y).sum(), (y & ~ndi.binary_dilation(x, ST, 2)).sum()
                    return hit / max(x.sum() + miss, 1)
                E.append((k, nc(a), nc(b), a.sum() < 8 and b.sum() >= 8 and not (b & Y).any(), (b & Y).sum() > (a & Y).sum()))
        z = np.concatenate([x for _, x in add])
        by = [np.nanmean(x) for _, x in add if np.isfinite(x).sum() >= 5]
        fr = np.nanmean(z)
        e = np.array([x[1:] for x in E], float)
        up, dn = (e[:, 1] > e[:, 0] + 1e-9).sum(), (e[:, 1] < e[:, 0] - 1e-9).sum()
        print(f"\n{lab}: added SLGT cells {np.isfinite(z).sum()}, UFVS observed {fr:.1%} (mean over {len(by)} grids {np.mean(by):.1%})")
        print(f"  events (day x lead) {len(E)}: neighbourhood CSI better in {up}, worse in {dn}, mean {e[:, 0].mean():.3f}->{e[:, 1].mean():.3f}; new false areas {e[:, 2].sum():.0f}, events gaining hits {e[:, 3].sum():.0f}")
        dd = sorted({x[0][0] for x in E})
        dv = np.array([np.mean([x[2] - x[1] for x in E if x[0][0] == v]) for v in dd])
        print(f"  counted once per valid day: {len(dd)} days, better {(dv > 1e-9).sum()}, worse {(dv < -1e-9).sum()}")
        print("  UFVS observed, Days 4-5 now: " + "; ".join(f"{r} {n} {np.nanmean(np.concatenate(x)):.0%} (n{np.concatenate(x).size})" for (r, n), x in rel.items() if np.concatenate(x).size >= 20))
        ok[1].append(bool(fr >= .15))
        ok[2].append(bool(up > dn and e[:, 1].mean() > e[:, 0].mean()))
        ok[3].append(bool(e[:, 2].sum() <= e[:, 3].sum()))
    print("\ncriteria (last, this season):", ok, "->", "PASS" if all(all(x) for x in ok.values()) else "FAIL")


if __name__ == "__main__":
    pull(*sys.argv[2:5]) if sys.argv[1] == "pull" else main(sys.argv[1])

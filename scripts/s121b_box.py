"""Section 121.2: SoCal-interior D2b regime on Sample B (section 89 Step 2 machinery, unchanged; VALIDATION.md 121.2).
    python -m scripts.s121b_box regions   -> output/s121b_box.txt   (argv 'regions' = s89b's FFW-read guard)
"""
import json

import numpy as np

from ero import config as C, grid
from scripts import s89b as B

OUTF = C.OUTPUT / "s121b_box.txt"
lines = []


def log(s=""):
    print(s, flush=True)
    lines.append(s)


def ratio(m, G, N, blk, band, f, q, w, nboot=5000):
    mm = m & (G | N)
    ub, bi = np.unique(blk[mm], return_inverse=True)
    cols = []
    for b in range(3):
        for grp in (G, N):
            k = (grp & (band == b))[mm]
            cols += [np.bincount(bi[k], weights=f[mm][k], minlength=len(ub)), np.bincount(bi[k], weights=q[mm][k], minlength=len(ub))]
    M = np.column_stack(cols)

    def st(s):
        s = s.reshape(3, 4)
        with np.errstate(all="ignore"):
            return (w @ (s[:, 0] / s[:, 1])) / (w @ (s[:, 2] / s[:, 3]))
    rng = np.random.default_rng(8902)
    bs = [st(np.bincount(rng.integers(0, len(ub), len(ub)), minlength=len(ub)) @ M) for _ in range(nboot)]
    gev = [len(np.unique(blk[m & G & (band == b) & (f > 0)])) for b in range(3)]
    gbl = [len(np.unique(blk[m & G & (band == b)])) for b in range(3)]
    return st(M.sum(0)), np.nanpercentile(bs, 5), np.nanpercentile(bs, 95), gbl, gev


def main():
    t = B.frame(with_ffw=True)
    z = np.load(B.OUT / "groups.npz")
    G, N, blk, q = z["G"], z["N"], z["blk"], z["q"].astype(float)
    assert len(G) == len(t)
    w = np.array(json.load(open(B.OUT / "weights_b8.json"))["weights"])
    f = np.nan_to_num(t.ffw.to_numpy(float))
    band = np.digitize(q, [0.25, 0.40])
    reg = grid.region_of(t.lat.values, t.lon.values)
    west = np.isin(reg, ["PCST", "SW", "ROCK"]) & (t.lon.values >= -117.0)
    box = west & (t.lat.values >= 32.5) & (t.lat.values <= 37.0) & (t.lon.values <= -114.5)
    log("Section 121.2 SoCal interior (32.5-37N, 117-114.5W) on Sample B, section 89 Step 2 machinery")
    w0 = ratio(np.isin(reg, ["PCST", "SW", "ROCK"]), G, N, blk, band, f, q, w)
    log(f"  WEST (89 addendum check, should be .208): {w0[0]:.3f} [{w0[1]:.3f}, {w0[2]:.3f}]")
    for nm, m in (("SoCal interior box", box), ("rest of WEST east of 117W", west & ~box)):
        r, lo, hi, gbl, gev = ratio(m, G, N, blk, band, f, q, w)
        log(f"  {nm}: ratio {r:.3f} (90% {lo:.3f} to {hi:.3f}); G rows {int((m & G).sum())}, N rows {int((m & N).sum())}, "
            f"G events {int(f[m & G].sum())}; G blocks per band {gbl}, with FFW {gev}")
        if nm.startswith("SoCal"):
            if sum(gev) < 10:
                rd = "inconclusive (support)"
            elif hi < 0.70:
                rd = "premise holds in the SoCal interior"
            elif r >= 0.70 or lo >= 0.50:
                rd = "candidate exception (doctrine question)"
            else:
                rd = "inconclusive"
            log(f"    reading: {rd}")
        for b in (2,):
            g, n = m & G & (band == b), m & N & (band == b)
            log(f"    score >= .40: G {int(g.sum())} rows, O/E {f[g].sum() / max(q[g].sum(), 1e-9):.3f} ({int(f[g].sum())} FFW); "
                f"N {int(n.sum())} rows, O/E {f[n].sum() / max(q[n].sum(), 1e-9):.3f} ({int(f[n].sum())} FFW)")
    OUTF.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

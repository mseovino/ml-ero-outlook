import datetime as dt, numpy as np, pandas as pd
from ero import grid, stack
from scripts.ne_analogs import frame
L, O = grid.LAT2D, grid.LON2D
df = frame()
ld = lambda f: (lambda z: dict(zip(z["dates"].tolist(), z["obs"].astype(bool))))(np.load(f))
FULL, FFG, REP = ld("data/processed/ufvs_v2_masked.npz"), ld("data/processed/ufvs_ffg_masked.npz"), ld("data/processed/ufvs_reports.npz")
d1 = df[df.day == 1].copy()
lat, lon = L[d1.iy, d1.ix], O[d1.iy, d1.ix]
inter = (lon >= -115) & (lon <= -104) & (lat >= 36) & (lat <= 44)
cool = d1.month.isin([10, 11, 12, 1, 2, 3, 4, 5])
def lab(D, q):
    out = np.zeros(len(q), bool)
    for v, idx in q.groupby("valid").indices.items():
        if v in D: out[idx] = D[v][q.iy.values[idx], q.ix.values[idx]]
    return out
for nm, sel in (("interior West Oct-May", inter & cool), ("interior West Jun-Sep", inter & ~cool)):
    q = d1[sel].copy()
    q["ffg"], q["rep"] = lab(FFG, q), lab(REP, q)
    q["ari_only"] = (q.label == 1) & ~q.ffg & ~q.rep
    hit = q[q.label == 1]
    print(f"{nm}: cells {len(q)}, verified {len(hit)} ({q.label.mean():.3f}); of verified: reports {hit.rep.mean():.2f}, "
          f"ST4>FFG {hit.ffg.mean():.2f}, ARI-only (no FFG, no report) {hit.ari_only.mean():.2f}")
    alt = q.label.astype(bool) & ~q.ari_only
    for lo in (0.12, 0.25):
        m = (q.p_v20 >= lo) & (q.p_v20 < lo + 0.13 if lo == .12 else q.p_v20 < 1)
        print(f"   v2.0 {lo:.2f}+ band: n {m.sum()} v2.0 {q.p_v20[m].mean():.3f} obs full {q.label[m].mean():.3f} obs without ARI-only {alt[m].mean():.3f}")
    low = (q.p_v20 >= .12) & (q.p_hrrr < .10) & (q.cape_max < 100)
    print(f"   today-like (v2.0>=12%, Stage A<10%, CAPE<100): n {low.sum()} days {q[low].valid.nunique()} v2.0 {q.p_v20[low].mean():.3f} "
          f"obs full {q.label[low].mean():.3f} without ARI-only {alt[low].mean():.3f}")
    if "Oct" in nm:
        # snow check at verified cells: GEFS-control ptype inputs of the Day-1 run
        rows = []
        for v, idx in hit.groupby("valid").indices.items():
            init = dt.datetime.strptime(str(v), "%Y%m%d")
            f = stack.ptype_fields(init, 1)
            h = hit.iloc[idx]
            for _, r in h.iterrows():
                rows.append(dict(kind="ARI-only" if r.ari_only else ("report" if r.rep else "FFG"),
                                 fzl=f["ptype_fzl_agl_km"][r.iy, r.ix], t2w=f["ptype_t2w"][r.iy, r.ix],
                                 frozen=f["ptype_frozen"][r.iy, r.ix]))
        s = pd.DataFrame(rows)
        print("   verified cells by kind: freezing level AGL km (median), share fzl < 0.5 km, T2w C (median), share frozen flag")
        for k, g in s.groupby("kind"):
            print(f"      {k:9s} n {len(g):4d}: fzl {g.fzl.median():.2f}, fzl<0.5km {np.mean(g.fzl < 0.5):.0%}, t2w {g.t2w.median():.1f}, frozen {g.frozen.mean():.0%}")

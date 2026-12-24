"""Section 58 promised descriptive replay: 2026-10-28 Days 4-5 (and Days 1-3 G-conv) with the PW-anomaly exemption."""
import sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))
import datetime as dt, json
import numpy as np
from ero import config as C, grid

if __name__ == "__main__":
    from scripts import gar58, live_modelb as LM
    from scripts.build_d45_inputs import OUT as D45_DIR
    from scripts.fit_v12r import group_of
    ii = 20261028
    init = dt.datetime(2026, 10, 28)
    an = gar58.pw_anomaly([ii])[ii]
    print("anomaly finite by day:", [float(np.isfinite(an[d]).mean()) for d in range(5)])
    L = grid.land_mask()
    grp = group_of(grid.LAT2D, grid.LON2D)
    sw = (grid.LAT2D > 31) & (grid.LAT2D < 38.5) & (grid.LON2D > -115) & (grid.LON2D < -106) & L
    z = np.load(D45_DIR / f"{ii}.npz")
    cfg = json.loads(LM.D45.read_text())
    from scripts.lowrate_cal import apply_map
    for day in (4, 5):
        pa = np.load(f"output/live/20261028/day{day}_v12.npz")["prob"].astype(np.float32)
        fin = np.load(f"output/live/20261028/day{day}_modelb20.npz")["prob"]
        cape = z[f"{day}_cape_max"].astype(float)
        rate = np.fmax(z[f"{day}_ag_peak6"].astype(float), z[f"{day}_gf_peak6"].astype(float))
        a, b = cfg["w_maps"][str(day)]
        with np.errstate(invalid="ignore"):
            mw = (grp == "WEST") & (pa >= 0.05) & np.isfinite(cape) & (cape < 500)
        pw = np.where(mw, apply_map(pa, a, b, True), pa)
        pac = (grp == "WEST") & (grid.LON2D < -117)
        A = an[day - 1]
        res = {}
        for name, thr in (("current", None), ("X2", 2.0), ("X15", 1.5)):
            ex = np.zeros_like(pac) if thr is None else (np.isfinite(A) & (A >= thr))
            with np.errstate(invalid="ignore"):
                m = (pw >= 0.15) & np.isfinite(cape) & (cape < 50) & np.isfinite(rate) & (rate < 1.0) & ~pac & ~ex
            res[name] = (np.where(m, 0.14, pw), int(m.sum()))
        d = np.abs(res["current"][0] - fin)[L]
        print(f"Day {day}: replayed current vs live first guess max |diff| {d.max():.3f} ({int((d > 1e-6).sum())} cells; small-area rule)")
        s = sw & (pw >= 0.15)
        print(f"  SW box cells >= 15% after W: {int(s.sum())}; PW anomaly there {np.nanmin(A[s]) if s.any() else np.nan:.1f} to {np.nanmax(A[s]) if s.any() else np.nan:.1f} sd; "
              f"CAPE {np.nanmin(cape[s]) if s.any() else np.nan:.0f}-{np.nanmax(cape[s]) if s.any() else np.nan:.0f}; peak 6-h {np.nanmin(rate[s]) if s.any() else np.nan:.2f}-{np.nanmax(rate[s]) if s.any() else np.nan:.2f} in")
        print(f"  SW box v1.2 max {pa[sw].max():.2f}, after W max {pw[sw].max():.2f}; SW anomaly max {np.nanmax(A[sw]):.1f} sd")
        for name, (o, n) in res.items():
            print(f"  {name:8s}: G capped {n} cells; SW box max {o[sw].max():.2f}, cells >= 15% {int((o[sw] >= 0.15).sum())}, >= 25% {int((o[sw] >= 0.25).sum())}")

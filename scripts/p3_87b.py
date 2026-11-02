"""Section 87b P3: live invariants of T1 -> Q -> doctrine on a real afternoon run (rules: VALIDATION.md section 87b).

Runs the unchanged live_modelb pipeline on copies of a local afternoon update's Days 2-3 grids three ways - without Q
(must reproduce the archived update exactly), with Q (live order, via update20.q_lowrate) and with Q plus two forced
cells - and checks the doctrine / HIGH gate invariants. Writes only under data/processed/p3_87b/.
    V2A_TAG=2run python -m scripts.p3_87b [YYYY-MM-DD]   -> output/p3_87b.txt
"""
import os

os.environ.setdefault("V2A_TAG", "2run")

import datetime as dt
import json
import shutil
import sys

import numpy as np

from ero import config as C, grid

REPORT = C.OUTPUT / "p3_87b.txt"
WORK = C.PROCESSED / "p3_87b"
lines = []


def log(s):
    print(s, flush=True)
    lines.append(s)


def main(init):
    from scripts import live_modelb, ne_fix
    from scripts import live_update20 as U
    s = f"{init:%Y%m%d}"
    src, archive = U.UPD / f"{s}_u20", U.LIVE / s
    log(f"Section 87b P3: live invariants, afternoon update {s} (scripts/p3_87b.py; rules in VALIDATION.md section 87b).")
    log(f"Q tables {U.QMAP.name}: {len(json.loads(U.QMAP.read_text())['tables'])} (day, region, season) groups")
    L = grid.land_mask()
    orig_lr = live_modelb.lowrate
    forced = {}

    def build(name, lr):
        d = WORK / f"{s}_{name}"
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True)
        for day in (2, 3):
            shutil.copy2(src / f"day{day}_v20.npz", d / f"day{day}_v20.npz")
        saved = live_modelb.V20_INPUTS, live_modelb.LOWRATE, ne_fix.OUT_DIR, live_modelb.lowrate
        live_modelb.V20_INPUTS, live_modelb.LOWRATE, ne_fix.OUT_DIR = U.V20_U, U.MAPS, U.INGR_U  # as live_update20.run
        live_modelb.lowrate = lr
        try:
            meta = live_modelb.run(init, d, v12_dir=archive, v20_dir=d, base="v20")
        finally:
            live_modelb.V20_INPUTS, live_modelb.LOWRATE, ne_fix.OUT_DIR, live_modelb.lowrate = saved
        return d, meta

    # 1. harness = live: no Q reproduces the archived afternoon update
    d0, _ = build("noq", orig_lr)
    same = True
    for day in (2, 3):
        a, b = np.load(d0 / f"day{day}_modelb20.npz"), np.load(src / f"day{day}_modelb20.npz")
        for k in ("prob", "cat", "precap", "capped"):
            eq = np.array_equal(a[k], b[k], equal_nan=True)
            same &= eq
            if not eq:
                log(f"  day {day} {k}: differs from the archived update (max |diff| {np.nanmax(np.abs(a[k].astype(float) - b[k].astype(float))):.4f})")
    log(f"1. harness without Q reproduces the archived update exactly: {same}")

    def regime(day, sev, tau, elig, pre):
        """Doctrine regime cells whatever their probability, minus HIGH candidates before doctrine (Q's output)."""
        keep = []
        live_modelb.V20_INPUTS, live_modelb.LOWRATE, ne_fix.OUT_DIR = U.V20_U, U.MAPS, U.INGR_U
        try:
            live_modelb.doctrine(init, day, np.full((grid.NY, grid.NX), 0.2, np.float32), sev, tau, False, keep)
        finally:
            live_modelb.V20_INPUTS, live_modelb.LOWRATE, ne_fix.OUT_DIR = saved0
        ex = elig & (tau is not None) & (np.nan_to_num(sev) >= (tau if tau is not None else 9)) & (pre >= 0.40)
        return keep[1] & ~ex
    saved0 = live_modelb.V20_INPUTS, live_modelb.LOWRATE, ne_fix.OUT_DIR

    def check(d, meta, tag):
        ok = True
        for day in (2, 3):
            z = np.load(d / f"day{day}_modelb20.npz")
            prob, cat, sev, pre = z["prob"], z["cat"], z["severity"], z["precap"]
            tau = None if np.isnan(z["tau"]) else float(z["tau"])
            md = meta["days"][str(day)]
            elig = bool(md["high_eligible"])
            reg = regime(day, sev, tau, elig, pre) & L
            v1 = int((reg & (prob > 0.39 + 1e-6)).sum())
            v2 = int(((prob >= 0.70) != (cat == 4))[L].sum())
            v3 = int((L & (prob >= 0.70)).sum()) - md["modelb_high_cells"]
            v4 = 0 if (elig and tau is not None) else int((L & (prob >= 0.70)).sum())
            order = "Q (" in (md["lowrate_map"] or "") and (md["doctrine_gate"] or "").startswith("G-conv")
            log(f"  {tag} day {day}: regime cells {int(reg.sum())} (governed {int(z['capped'][L].sum())}); regime cells above "
                f"0.39 {v1}; prob >= .70 vs HIGH category mismatches {v2}; >= .70 cells not kept by the HIGH gate {v3}; "
                f">= .70 while HIGH-ineligible {v4}; max {float(prob[L].max()):.2f}, Moderate cells {int(((cat == 3) & L).sum())}"
                + ("" if tag == "noq" else f"; order low-rate -> Q -> doctrine: {order}")
                + f"\n      low-rate/Q: {md['lowrate_map']}\n      doctrine: {md['doctrine_gate']}")
            ok &= v1 == 0 and v2 == 0 and v3 == 0 and v4 == 0 and (tag == "noq" or order)
        return ok

    dq, mq = build("q", U.q_lowrate(orig_lr))
    ok_q = check(dq, mq, "Q")
    log(f"2. invariants with Q (live order): {'hold' if ok_q else 'VIOLATED'}")
    for day in (2, 3):
        a, b = np.load(d0 / f"day{day}_modelb20.npz"), np.load(dq / f"day{day}_modelb20.npz")
        ca, cb = a["cat"][L], b["cat"][L]
        log(f"  day {day} categories without -> with Q: " + ", ".join(
            f"{n} {int((ca == c).sum())}->{int((cb == c).sum())}" for c, n in ((1, "MRGL"), (2, "SLGT"), (3, "MDT"), (4, "HIGH"))))

    # 3. synthetic: a regime cell forced to 0.60 and a non-regime, non-HIGH cell forced to 0.80 before doctrine
    def pick(day):
        z = np.load(dq / f"day{day}_modelb20.npz")
        sev, pre = z["severity"], z["precap"]
        tau = None if np.isnan(z["tau"]) else float(z["tau"])
        elig = bool(mq["days"][str(day)]["high_eligible"])
        lowsev = L & (np.nan_to_num(sev) < (tau if (tau is not None and elig) else 9))  # never a HIGH candidate
        reg = regime(day, sev, tau, elig, np.zeros_like(pre)) & lowsev
        lowsev &= ~regime(day, sev, tau, elig, np.zeros_like(pre))
        iy, ix = np.argwhere(reg)[len(np.argwhere(reg)) // 2]
        far = lowsev & (np.hypot(grid.LAT2D - grid.LAT2D[iy, ix], grid.LON2D - grid.LON2D[iy, ix]) > 5)
        jy, jx = np.argwhere(far)[len(np.argwhere(far)) // 2]
        return (int(iy), int(ix)), (int(jy), int(jx))
    for day in (2, 3):
        forced[day] = pick(day)

    def forcing(f):
        def g(init_, day, pa, maps=None):
            p, info = f(init_, day, pa, maps)
            if day in forced:
                (a, b), (c, e) = forced[day]
                p = p.copy()
                p[a, b], p[c, e] = 0.60, 0.80
            return p, info
        return g
    ds, ms = build("synth", forcing(U.q_lowrate(orig_lr)))
    ok_s = True
    for day in (2, 3):
        z = np.load(ds / f"day{day}_modelb20.npz")
        (a, b), (c, e) = forced[day]
        r1, r2 = float(z["prob"][a, b]), float(z["prob"][c, e])
        good = abs(r1 - 0.39) < 1e-6 and abs(r2 - 0.69) < 1e-6
        ok_s &= good
        log(f"3. synthetic day {day}: regime cell ({grid.LAT2D[a, b]:.2f}N {-grid.LON2D[a, b]:.2f}W) forced 0.60 -> {r1:.2f} "
            f"(expect 0.39); non-regime cell ({grid.LAT2D[c, e]:.2f}N {-grid.LON2D[c, e]:.2f}W) forced 0.80 -> {r2:.2f} "
            f"(expect 0.69): {'ok' if good else 'FAIL'}")
    ok_s &= check(ds, ms, "synth")
    log(f"\nP3 {s}: {'PASS' if same and ok_q and ok_s else 'FAIL'} (harness reproduces live: {same}; invariants with Q: {ok_q}; "
        f"synthetic: {ok_s})")
    REPORT.write_text(REPORT.read_text(encoding="utf-8") + "\n" + "\n".join(lines) + "\n" if REPORT.exists() else "\n".join(lines) + "\n",
                      encoding="utf-8")


if __name__ == "__main__":
    d = dt.date.fromisoformat(sys.argv[1]) if len(sys.argv) > 1 else dt.date(2026, 10, 31)
    main(dt.datetime.combine(d, dt.time(0)))

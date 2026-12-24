"""Section 251g: do river levels before the storm tell the real Oregon / Washington Slights apart? (VALIDATION.md 251g). Research only.
    python -m scripts.s251g_river pull            USGS daily mean flow OR / WA / CA 2007-2026 -> data/processed/s251g/flow_<state>_<year>.npz
    S251_DIR=s251d V2A_TAG=2run python -m scripts.s251g_river test 1    one lead -> output/s251g_1.txt"""
import datetime as dt
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from ero import config as C

D = C.PROCESSED / "s251g"
UA = {"User-Agent": "ero-briefing-client", "Accept-Encoding": "gzip"}
ST = ("or", "wa", "ca")


def get(url, tries=4):
    import time

    import requests
    for k in range(tries):
        try:
            r = requests.get(url, headers=UA, timeout=240)
            if r.status_code == 200:
                return r.text
            if r.status_code == 404:
                return ""
        except requests.RequestException:
            pass
        time.sleep(5 * 2 ** k)
    return None


def sites(st):
    p = D / f"sites_{st}.npz"
    if not p.exists():
        t = get(f"https://waterservices.usgs.gov/nwis/site/?format=rdb&stateCd={st}&siteType=ST&hasDataTypeCd=dv&parameterCd=00060&siteOutput=expanded&siteStatus=all")
        L = [l.split("\t") for l in t.splitlines() if l and not l.startswith("#")]
        h, r = L[0], [x for x in L[2:] if len(x) == len(L[0])]
        c = {n: h.index(n) for n in ("site_no", "dec_lat_va", "dec_long_va", "drain_area_va")}
        r = [x for x in r if all(x[c[n]].strip() for n in c)]
        r = [x for x in r if 10 <= float(x[c["drain_area_va"]]) <= 2000]
        np.savez(p, site=np.array([x[c["site_no"]] for x in r]), lat=np.array([float(x[c["dec_lat_va"]]) for x in r]), lon=np.array([float(x[c["dec_long_va"]]) for x in r]))
    return dict(np.load(p))


def one(a):
    st, y = a
    p = D / f"flow_{st}_{y}.npz"
    if p.exists():
        return st, y, "exists"
    S = {s: k for k, s in enumerate(sites(st)["site"])}
    d0, d1 = dt.date(y, 1, 1), min(dt.date(y, 12, 31), dt.date(2026, 12, 22))
    t = get(f"https://waterservices.usgs.gov/nwis/dv/?format=rdb&stateCd={st}&parameterCd=00060&statCd=00003&startDT={d0}&endDT={d1}&siteType=ST&siteStatus=all")
    if t is None:
        return st, y, "FAILED"
    q = np.full((len(S), (d1 - d0).days + 1), np.nan, np.float32)
    for l in t.splitlines():
        if l.startswith("USGS\t"):
            f = l.split("\t")
            k = S.get(f[1])
            if k is None:
                continue
            for x in f[3::2]:                      # one flow column per time series; the first number counts
                try:
                    q[k, (dt.date.fromisoformat(f[2]) - d0).days] = float(x)
                    break
                except ValueError:
                    pass
    np.savez_compressed(p, q=q, day0=d0.toordinal())
    return st, y, f"{int(np.isfinite(q).any(1).sum())} gauges, {len(t) / 1e6:.0f} MB read"


def pull():
    D.mkdir(parents=True, exist_ok=True)
    for st in ST:
        print(st, len(sites(st)["site"]), "gauges with 10-2000 square miles", flush=True)
    J = [(st, y) for y in range(2007, 2027) for st in ST]
    with ThreadPoolExecutor(4) as ex:
        for r in ex.map(one, J):
            print(*r, flush=True)
    print("== done", flush=True)


def load():
    """lat, lon, log flow [gauge, day] over all states, and the first day's ordinal."""
    la, lo, Q = [], [], []
    d0, n = dt.date(2007, 1, 1).toordinal(), (dt.date(2026, 12, 31) - dt.date(2007, 1, 1)).days + 1
    for st in ST:
        s = sites(st)
        q = np.full((len(s["site"]), n), np.nan, np.float32)
        for y in range(2007, 2027):
            with np.load(D / f"flow_{st}_{y}.npz") as z:
                k = int(z["day0"]) - d0
                q[:, k:k + z["q"].shape[1]] = z["q"]
        la.append(s["lat"]), lo.append(s["lon"]), Q.append(q)
    Q = np.log(np.maximum(np.concatenate(Q), .1))
    return np.concatenate(la), np.concatenate(lo), Q, d0


def boxes(cells, days):
    """{(day ordinal, cell): (mean percentile, share above the 90th percentile, mean one-day change)}; gauges with 5+ of the 13 years 2007-2019."""
    from ero import grid
    la, lo, Q, d0 = load()
    base = dt.date(2019, 12, 31).toordinal() - d0 + 1
    doy = np.array([dt.date.fromordinal(d0 + k).timetuple().tm_yday for k in range(Q.shape[1])])
    good = np.isfinite(Q[:, :base]).sum(1) >= 5 * 365
    la, lo, Q = la[good], lo[good], Q[good]
    P = np.full((len(la), len(days)), np.nan, np.float32)
    for k, x in enumerate(days):
        j = x - d0
        w = np.abs((doy[:base] - doy[j] + 182) % 365 - 182) <= 15
        c = Q[:, :base][:, w]
        n = np.isfinite(c).sum(1)
        P[:, k] = np.where(np.isfinite(Q[:, j]) & (n >= 100), ((c < Q[:, [j]]).sum(1) + .5 * (c == Q[:, [j]]).sum(1)) / np.maximum(n, 1), np.nan)
    ch = np.stack([Q[:, x - d0] - Q[:, x - d0 - 1] for x in days], 1)
    g, b = grid.to_xyz(la, lo), grid.to_xyz(grid.LAT2D.ravel()[cells], grid.LON2D.ravel()[cells])
    near = np.linalg.norm(g[None] - b[:, None], axis=2) <= 2 * np.sin(75 / grid.R_EARTH_KM / 2)
    out = np.full((len(cells), len(days), 3), np.nan, np.float32)
    for c in range(len(cells)):
        m = near[c]
        if m.any():
            p, h = P[m], ch[m]
            ok = np.isfinite(p).sum(0) >= 2
            with np.errstate(invalid="ignore"):
                out[c, :, 0] = np.where(ok, np.nanmean(p, 0), np.nan)
                out[c, :, 1] = np.where(ok, np.nanmean(np.where(np.isfinite(p), p >= .9, np.nan), 0), np.nan)
                out[c, :, 2] = np.where(ok, np.nanmean(h, 0), np.nan)
    print(f"{len(la)} gauges used; boxes with gauges {int(np.isfinite(out[:, :, 0]).any(1).sum())} of {len(cells)}", flush=True)
    return out


def test(d):
    import warnings
    warnings.simplefilter("ignore", RuntimeWarning)
    from scipy import ndimage as ndi
    from sklearn.metrics import roc_auc_score as auc

    import scripts.s251_package as K
    import scripts.s251_west_coast as W
    out = []
    say = lambda s: (print(s, flush=True), out.append(s))
    v, i, a, X, c, y, P = K.rows(d)
    m = (X[:, 1] >= .5) & (a > 0)
    v, i, a, X = v[m], i[m], a[m], X[m]
    n2 = {int(x): ndi.maximum_filter(P[int(x)] >= 2, 3).ravel() for x in np.unique(v)}
    y = np.array([n2[int(x)][j] for x, j in zip(v, i)])
    o = np.array([dt.date(x // 10000, x // 100 % 100, x % 100).toordinal() for x in v]) - d          # last full day before the 00Z run
    cells, ci = np.unique(i, return_inverse=True)
    days, di = np.unique(o, return_inverse=True)
    E = boxes(cells, days)[ci, di]
    np.savez_compressed(D / f"rows_{d}.npz", v=v, i=i, a=a, y=y, E=E)
    ses = np.where(v // 100 % 100 >= 10, v // 10000, v // 10000 - 1)
    sg = lambda x: 1 / (1 + np.exp(-x))
    for lab, g in (("Oregon / Washington", a >= 6), ("California (information)", a <= 5)):
        Z, tr, te = W.design(X[g], a[g], K.FULL, True), v[g] < 20200101, (v[g] >= 20210901) & (v[g] < 20250601)
        yy, s = y[g], ses[g]
        p = {}
        for n, z in (("without rivers", Z), ("with rivers", np.column_stack([Z, E[g]]))):
            f = W.Logit().fit(z[tr], yy[tr])
            p[n] = f.lin(z)
            if n == "with rivers":
                w = f.f.coef_[0]
                say(f"Day {d} {lab}: weights mean percentile {w[-3]:+.2f}, share above 90th {w[-2]:+.2f}, one-day change {w[-1]:+.2f}")
        say(f"  train {tr.sum()} (real {int(yy[tr].sum())}), test {te.sum()} (real {int(yy[te].sum())}), no gauge {np.isnan(E[g][:, 0]).mean():.2f}")
        for n in p:
            say(f"  {n:15s} AUC {auc(yy[te], p[n][te]):.3f} Brier {np.mean((sg(p[n][te]) - yy[te]) ** 2):.5f} by winter " + " ".join(f"{k}: {auc(yy[s == k], p[n][s == k]):.3f}" for k in np.unique(s[te]) if 0 < yy[s == k].sum() < (s == k).sum()))
        e = E[g][te, 0]
        q = [(l, (e >= l) & (e < h)) for l, h in ((0, .25), (.25, .5), (.5, .75), (.75, .9), (.9, 1.01))]
        say("  share real by mean percentile (0 / 25 / 50 / 75 / 90+), test winters: " + " ".join(f"{100 * yy[te][k].mean():.1f}% of {k.sum()}" for _, k in q if k.any()))
    (C.OUTPUT / f"s251g_{d}.txt").write_text("\n".join(out) + "\n", encoding="utf-8")


def fit_live():
    """Arm N of the rule: weights and bars into scripts/west_area.npz, the scored maps into data/processed/s251g/maps_N.npz (for s251g_parity)."""
    rule(save=True)


def rule(save=False):
    import warnings
    warnings.simplefilter("ignore", RuntimeWarning)
    from scipy import ndimage as ndi

    import scripts.s251_package as K
    import scripts.s251_west_coast as W
    from scripts.s200_score import truth
    out = []
    say = lambda s="": (print(s, flush=True), out.append(s))
    z, UR = np.load(W.D / "package.npz"), truth()[1]
    maps = {**W._bases(), **W._falls()[0]}
    T, CUT, PAR = {}, {}, {}
    for d in (1, 2, 3):
        v, i, a, X, c, _, P = K.rows(d)
        wet = X[:, 1] >= .5
        m = (a >= 6) & (wet | (v >= 20251001))
        v, i, a, X, wet = v[m], i[m], a[m], X[m], wet[m]
        n2 = {int(x): ndi.maximum_filter(P[int(x)] >= 2, 3).ravel() for x in np.unique(v)}
        y = np.array([n2[int(x)][j] for x, j in zip(v, i)])
        o = np.array([dt.date(x // 10000, x // 100 % 100, x % 100).toordinal() for x in v]) - d
        cells, ci = np.unique(i, return_inverse=True)
        days, di = np.unique(o, return_inverse=True)
        E = boxes(cells, days)[ci, di]
        tr = (v < 20250601) & wet
        cal, fin = np.full(len(v), np.nan), np.full(len(v), np.nan)
        for x in np.unique(v[v >= 20251001]):
            if (int(x), d) in maps and f"MH_{x}_{d}" in z.files:
                r = np.flatnonzero(v == x)
                cal[r], fin[r] = W.lgt(maps[int(x), d][1].ravel()[i[r]]), z[f"MH_{x}_{d}"].ravel()[i[r]]
        win = (v >= 20251001) & (v <= 20260531) & np.isfinite(cal)
        sl = (fin >= .15 - 1e-6) & (fin < .40 - 1e-6)
        u = np.array([bool(UR[int(x)].flat[j]) if int(x) in UR else False for x, j in zip(v, i)])
        for arm in ("N", "R"):
            L = np.zeros(len(v))
            for cols in K.VERS:
                Z = W.design(X, a, cols, True)
                if arm == "R":
                    Z = np.column_stack([Z, E])
                f = W.Logit().fit(Z[tr], y[tr])
                L += f.lin(Z) / 2
                if arm == "N":
                    PAR[f"ow_{d}_{K.VERS.index(cols)}"] = np.concatenate([f.m, f.s, f.f.coef_[0], f.f.intercept_])
            b = win & wet
            s = ((cal - cal[b].mean()) / cal[b].std() + (L - L[b].mean()) / L[b].std()) / 2
            for keep in (.8, .7, .9):
                bar = np.quantile(s[win & sl], 1 - keep)
                if keep == .8 and arm == "N":
                    PAR[f"ow_bar_{d}"] = np.array([cal[b].mean(), cal[b].std(), L[b].mean(), L[b].std(), bar])
                if keep == .8:
                    CUT[arm, d] = v[sl & (s < bar)], i[sl & (s < bar)]
                for lab, w in (("last winter", win), ("this fall", v >= 20261014)):
                    for x in np.unique(v[w & sl]):
                        k = w & sl & (v == x)
                        g = k & (s >= bar)
                        q = T.setdefault((arm, keep, lab), {})
                        q[int(x), d] = [int(k.sum()), int((k & y).sum()), int((k & u).sum()), int(g.sum()), int((g & y).sum()), int((g & u).sum())]
    for lab in ("last winter", "this fall"):
        for keep in (.8, .7, .9):
            for arm in ("N", "R"):
                q = np.array(list(T[arm, keep, lab].values()))
                t = q.sum(0)
                lost = [f"{x}D{d}" for (x, d), r in sorted(T[arm, keep, lab].items()) if r[1] >= 5 and r[4] == 0]
                say(f"{lab}, keep {keep:.0%}, {arm}: Slight boxes {t[0]} -> {t[3]} | false {t[0] - t[1]} -> {t[3] - t[4]} ({100 * ((t[3] - t[4]) / max(t[0] - t[1], 1) - 1):+.0f}%) | right {t[1]} -> {t[4]} ({100 * (t[4] / max(t[1], 1) - 1):+.0f}%) | verified by UFVS + reports {t[2]} -> {t[5]} | storm days lost: {lost or 'none'}")
    say("\nday lead: Slight boxes / right, now -> N -> R (keep 80%)")
    for lab in ("last winter", "this fall"):
        for k in sorted(T["N", .8, lab]):
            n, r = T["N", .8, lab][k], T["R", .8, lab][k]
            say(f"  {k[0]} D{k[1]}: {n[0]}/{n[1]} -> {n[3]}/{n[4]} -> {r[3]}/{r[4]}")
    from scripts.s225_scorecard import card          # the fixed scorecard, whole country
    U, UR, FW = truth()
    t, (_, PF) = np.load(W.D / "truth.npz"), W._falls()
    PP = {**{int(x): g for x, g in zip(t["dates"], t["cat"]) if x < 20261014}, **PF}
    A = {tuple(map(int, k.split("_")[1:])): z[k].astype(float) for k in z.files if k.startswith("MH_")}
    for arm in ("N", "R"):
        B = {k: g.copy() for k, g in A.items()}
        for d in (1, 2, 3):
            for x, j in zip(*CUT[arm, d]):
                B[int(x), d].flat[j] = .149
        if save and arm == "N":
            from scripts import west_area as WA
            with np.load(WA.FIT) as q:
                old = {k: q[k] for k in q.files if not k.startswith("ow_")}
            np.savez_compressed(WA.FIT, **old, **PAR)
            np.savez_compressed(D / "maps_N.npz", **{f"N_{x}_{d}": g.astype(np.float64) for (x, d), g in B.items()})
            print("saved", sorted(PAR), len(B), "maps", flush=True)
            return
        for lab, lo, hi in (("last winter", 20251001, 20260531), ("this fall", 20261014, 20261219)):
            f, o2 = (lambda m: {k: g for k, g in m.items() if lo <= k[0] <= hi and k[0] in PP and k[0] in UR}), []
            card(f"{arm} against the live map, {lab}, whole country, Days 1-3", f(A), f(B), PP, UR, FW, o2)
            for q in o2:
                say(q)
    (C.OUTPUT / "s251g_rule.txt").write_text("\n".join(out) + "\n", encoding="utf-8")


if __name__ == "__main__":
    {"pull": pull, "test": lambda d: test(int(d)), "rule": rule, "fit_live": fit_live}[sys.argv[1]](*sys.argv[2:])
